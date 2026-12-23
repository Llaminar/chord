# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact stateful prefill (WY Tensor-Core GDN + tiled online-softmax Full-Attn) and 1-token decode kernels."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.reasoning_anatomy.dyadic_ops import run_dyadic_prefill_v80, run_dyadic_step_v80
from chord_v80.reasoning_anatomy.types import unwrap_attn_mixer_v80


def _safe_l2_norm(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + float(eps))


def _apply_partial_rope_step(x: Tensor, rotary_dim: int, rope_theta: float, positions: Tensor) -> Tensor:
    """Apply partial RoPE to ``x [B, 1, H, D]`` at per-batch ``positions [B]`` (zero dynamic shapes)."""
    if rotary_dim <= 0:
        return x
    dev = x.device
    orig_dt = x.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=work_dt) / float(rotary_dim))
    )
    angles = positions.to(device=dev, dtype=work_dt).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).view(-1, 1, 1, half)
    sin = torch.sin(angles).view(-1, 1, 1, half)
    x_rot = x[..., :rotary_dim].to(dtype=work_dt)
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    out_rot = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(dtype=orig_dt)
    if rotary_dim == int(x.shape[-1]):
        return out_rot
    return torch.cat((out_rot, x[..., rotary_dim:]), dim=-1)


def _apply_partial_rope_seq(x: Tensor, rotary_dim: int, rope_theta: float, positions: Tensor) -> Tensor:
    """Apply partial RoPE to ``x [B, T, H, D]`` at per-token ``positions [B, T]``."""
    if rotary_dim <= 0:
        return x
    dev = x.device
    orig_dt = x.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=work_dt) / float(rotary_dim))
    )
    angles = positions.to(device=dev, dtype=work_dt).unsqueeze(-1) * inv_freq.view(1, 1, half)
    cos = torch.cos(angles).unsqueeze(2)
    sin = torch.sin(angles).unsqueeze(2)
    x_rot = x[..., :rotary_dim].to(dtype=work_dt)
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    out_rot = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(dtype=orig_dt)
    if rotary_dim == int(x.shape[-1]):
        return out_rot
    return torch.cat((out_rot, x[..., rotary_dim:]), dim=-1)


@torch.no_grad()
def _vectorized_causal_conv1d_prefill(
    conv1d: nn.Conv1d,
    qkv_pre: Tensor,
    conv_state: Tensor,
    mask: Tensor | None,
) -> Tensor:
    """1-launch vectorized depthwise causal ``conv1d`` supporting both unpadded and left-padded batches."""
    bsz, seqlen, qkv_dim = int(qkv_pre.shape[0]), int(qkv_pre.shape[1]), int(qkv_pre.shape[2])
    dev = qkv_pre.device
    orig_dt = qkv_pre.dtype
    k_sz = int(conv_state.shape[2])
    w_conv = conv1d.weight.to(device=dev, dtype=orig_dt)
    b_conv = None if conv1d.bias is None else conv1d.bias.to(device=dev, dtype=orig_dt)

    if mask is None:
        cat_full = torch.cat((conv_state, qkv_pre.transpose(1, 2)), dim=-1)  # [B, qkv_dim, T + K]
        conv_in = cat_full[:, :, 1:]  # [B, qkv_dim, T + K - 1]
        out = F.conv1d(conv_in, w_conv, b_conv, groups=qkv_dim).transpose(1, 2)
        conv_state.copy_(cat_full[:, :, -k_sz:])
        return out

    # Left-padded batches (all False precede all True): shift active suffix left, 1 F.conv1d, shift back!
    n_act = mask.to(dtype=torch.int64).sum(dim=1)  # [B]
    pad = seqlen - n_act  # [B]
    t_ar = torch.arange(seqlen, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, T]
    src_idx = (t_ar + pad.unsqueeze(1)).clamp(0, max(0, seqlen - 1))
    qkv_left = qkv_pre.gather(1, src_idx.unsqueeze(-1).expand(bsz, seqlen, qkv_dim))

    cat_full = torch.cat((conv_state, qkv_left.transpose(1, 2)), dim=-1)  # [B, qkv_dim, T + K]
    conv_left = F.conv1d(cat_full[:, :, 1:], w_conv, b_conv, groups=qkv_dim).transpose(1, 2)

    dst_idx = (t_ar - pad.unsqueeze(1)).clamp(0, max(0, seqlen - 1))
    out_aligned = conv_left.gather(1, dst_idx.unsqueeze(-1).expand(bsz, seqlen, qkv_dim))
    out = torch.where(mask.unsqueeze(-1), out_aligned, torch.zeros_like(out_aligned))

    k_ar = torch.arange(k_sz, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, K]
    st_idx = (n_act.unsqueeze(1) + k_ar).clamp(0, seqlen + k_sz - 1)  # [B, K]
    new_st = cat_full.gather(2, st_idx.unsqueeze(1).expand(bsz, qkv_dim, k_sz))
    conv_state.copy_(new_st)
    return out


@torch.no_grad()
def _invert_unit_lower_tri_v80(m_strict_lower: Tensor) -> Tensor:
    """Exact ``O(log C)`` block-recursive FP64 inverse ``(I + M)^{-1}`` for strictly lower ``[..., C, C]``."""
    c = int(m_strict_lower.shape[-1])
    if c <= 1:
        return torch.ones_like(m_strict_lower)
    orig_dt = m_strict_lower.dtype
    dev = m_strict_lower.device
    lead = m_strict_lower.shape[:-2]
    c_pad = 1 << (c - 1).bit_length()
    m64 = m_strict_lower.to(dtype=torch.float64)
    m_pad = m64 if c_pad == c else F.pad(m64, (0, c_pad - c, 0, c_pad - c))

    inv_blk = torch.ones((*lead, c_pad, 1, 1), device=dev, dtype=torch.float64)
    s = 1
    while s < c_pad:
        n_pair = c_pad // (2 * s)
        inv_pair = inv_blk.reshape(*lead, n_pair, 2, s, s)
        inv11 = inv_pair[..., 0, :, :]
        inv22 = inv_pair[..., 1, :, :]
        blk_2x2 = torch.diagonal(
            m_pad.reshape(*lead, n_pair, 2, s, n_pair, 2, s), dim1=-6, dim2=-3
        ).movedim(-1, -5)
        l21 = blk_2x2[..., 1, :, 0, :]
        inv21 = -torch.matmul(inv22, torch.matmul(l21, inv11))
        z_blk = torch.zeros_like(inv11)
        inv_blk = torch.cat((torch.cat((inv11, z_blk), dim=-1), torch.cat((inv21, inv22), dim=-1)), dim=-2)
        s *= 2
    return inv_blk.squeeze(-3)[..., :c, :c].to(dtype=orig_dt)


@torch.no_grad()
def prefill_gdn_mixer_v80(
    mixer: nn.Module,
    xn: Tensor,
    gdn_state: Tensor,
    conv_state: Tensor,
    mask: Tensor | None,
) -> Tensor:
    """Batched Level-3 Tensor-Core WY GDN prefill matching sequential ``step_gdn_mixer_v80`` to FP64 machine eps."""
    bsz, seqlen, _ = xn.shape
    dev = xn.device
    orig_dt = xn.dtype
    eff_mask = torch.ones((bsz, seqlen), device=dev, dtype=torch.bool) if mask is None else mask

    qkv_pre = mixer.in_proj_qkv(xn)
    z = mixer.in_proj_z(xn).view(bsz, seqlen, int(mixer.num_v_heads), int(mixer.head_v_dim))
    qkv = F.silu(_vectorized_causal_conv1d_prefill(mixer.conv1d, qkv_pre, conv_state, mask))

    k_dim, v_dim = int(mixer.key_dim), int(mixer.value_dim)
    n_k, n_v = int(mixer.num_k_heads), int(mixer.num_v_heads)
    d_k, d_v = int(mixer.head_k_dim), int(mixer.head_v_dim)
    q_flat, k_flat, v_flat = torch.split(qkv, (k_dim, k_dim, v_dim), dim=-1)
    work_dt = gdn_state.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        xw = xn.to(dtype=work_dt)
        a_proj = F.linear(
            xw,
            mixer.in_proj_a.weight.to(device=dev, dtype=work_dt),
            None if mixer.in_proj_a.bias is None else mixer.in_proj_a.bias.to(device=dev, dtype=work_dt),
        )
        log_a = -torch.exp(mixer.A_log.to(device=dev, dtype=work_dt)) * F.softplus(
            a_proj + mixer.dt_bias.to(device=dev, dtype=work_dt)
        )
        b_proj = F.linear(
            xw,
            mixer.in_proj_b.weight.to(device=dev, dtype=work_dt),
            None if mixer.in_proj_b.bias is None else mixer.in_proj_b.bias.to(device=dev, dtype=work_dt),
        )
        beta = torch.sigmoid(b_proj)

        qw = _safe_l2_norm(q_flat.view(bsz, seqlen, n_k, d_k).to(dtype=work_dt), 1.0e-6) * (1.0 / math.sqrt(float(d_k)))
        kw = _safe_l2_norm(k_flat.view(bsz, seqlen, n_k, d_k).to(dtype=work_dt), 1.0e-6)
        vw = v_flat.view(bsz, seqlen, n_v, d_v).to(dtype=work_dt)
        rep = n_v // n_k
        if rep > 1:
            qw = qw.repeat_interleave(rep, dim=2)
            kw = kw.repeat_interleave(rep, dim=2)

        chunk_sz = 64
        r_chunks: list[Tensor] = []
        s_cur = gdn_state
        for c0 in range(0, seqlen, chunk_sz):
            c1 = min(c0 + chunk_sz, seqlen)
            clen = c1 - c0
            qc = qw[:, c0:c1].permute(0, 2, 1, 3)
            kc = kw[:, c0:c1].permute(0, 2, 1, 3)
            vc = vw[:, c0:c1].permute(0, 2, 1, 3)
            mc = eff_mask[:, c0:c1].unsqueeze(1)
            la_raw = log_a[:, c0:c1].permute(0, 2, 1)
            bt_raw = beta[:, c0:c1].permute(0, 2, 1)
            log_ac = torch.where(mc, la_raw, torch.zeros_like(la_raw))
            bc = torch.where(mc, bt_raw, torch.zeros_like(bt_raw))
            gc = torch.cumsum(log_ac, dim=-1)

            tril_inc = torch.tril(torch.ones((clen, clen), device=dev, dtype=torch.bool))
            tril_strict = torch.tril(torch.ones((clen, clen), device=dev, dtype=torch.bool), diagonal=-1)
            g_diff = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp_max(0.0)
            decay_inc = torch.where(
                tril_inc, torch.exp(torch.where(tril_inc, g_diff, torch.zeros_like(g_diff))), torch.zeros_like(g_diff)
            )
            decay_strict = torch.where(tril_strict, decay_inc, torch.zeros_like(decay_inc))

            kk = torch.matmul(kc, kc.transpose(-1, -2))
            m_mat = bc.unsqueeze(-1) * decay_strict * kk
            inv = _invert_unit_lower_tri_v80(m_mat)

            exp_g = torch.exp(gc)
            s_k = torch.matmul(kc, s_cur.transpose(-1, -2))
            rhs = bc.unsqueeze(-1) * (vc - exp_g.unsqueeze(-1) * s_k)
            u_c = torch.matmul(inv, rhs)

            qk_dec = torch.matmul(qc, kc.transpose(-1, -2)) * decay_inc
            r_c = exp_g.unsqueeze(-1) * torch.matmul(qc, s_cur.transpose(-1, -2)) + torch.matmul(qk_dec, u_c)
            r_chunks.append(r_c.permute(0, 2, 1, 3).to(dtype=orig_dt))

            g_end = gc[:, :, -1:]
            u_dec = u_c * torch.exp((g_end - gc).clamp_max(0.0)).unsqueeze(-1)
            s_cur = torch.exp(g_end).unsqueeze(-1) * s_cur + torch.matmul(u_dec.transpose(-1, -2), kc)

        gdn_state.copy_(s_cur)
        r_post = torch.cat(r_chunks, dim=1)
    out = mixer.out_proj(mixer.norm(r_post, z).reshape(bsz, seqlen, v_dim))
    if mask is not None:
        out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
    return out


@torch.no_grad()
def prefill_full_attn_mixer_v80(
    mixer: nn.Module,
    xn: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    seq_pos: Tensor,
    kv_valid: Tensor,
    mask: Tensor | None,
    *,
    q_block_size: int = 64,
    k_block_size: int = 256,
    host_max_pos: int = 0,
) -> Tensor:
    """Tiled online-softmax Tensor-Core Full-Attn or exact Dyadic prefill (ZERO quadratic alloc, `B02`/`B06`)."""
    dyadic_attn = getattr(mixer, "dyadic_attn", None)
    mixer = unwrap_attn_mixer_v80(mixer)
    bsz, seqlen, _ = xn.shape
    dev = xn.device
    orig_dt = xn.dtype
    n_q, n_kv, d_h = int(mixer.num_q_heads), int(mixer.num_kv_heads), int(mixer.head_dim)
    t_max = int(k_cache.shape[2])
    eff_mask = torch.ones((bsz, seqlen), device=dev, dtype=torch.bool) if mask is None else mask

    qg = mixer.q_proj(xn).view(bsz, seqlen, n_q, d_h * 2)
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = mixer.k_proj(xn).view(bsz, seqlen, n_kv, d_h)
    v_raw = mixer.v_proj(xn).view(bsz, seqlen, n_kv, d_h)

    q = mixer.q_norm(q_raw)
    k = mixer.k_norm(k_raw)
    tok_pos = (seq_pos.unsqueeze(1) + eff_mask.to(dtype=torch.int64).cumsum(dim=1) - 1).clamp(0, t_max - 1)
    q = _apply_partial_rope_seq(q, int(mixer.rotary_dim), float(mixer.rope_theta), tok_pos)
    k = _apply_partial_rope_seq(k, int(mixer.rotary_dim), float(mixer.rope_theta), tok_pos)

    # Vectorized 1-launch KV cache scatter (zero Python token loop, zero index collision via scratch slot t_max!)
    k_t = k.permute(0, 2, 1, 3)  # [B, H_kv, T, D]
    v_t = v_raw.permute(0, 2, 1, 3)
    if mask is None:
        idx_4d = tok_pos.view(bsz, 1, seqlen, 1).expand(bsz, n_kv, seqlen, d_h)
        k_cache.scatter_(2, idx_4d, k_t)
        v_cache.scatter_(2, idx_4d, v_t)
    else:
        pos_safe_ext = torch.where(eff_mask, tok_pos, torch.full_like(tok_pos, t_max))
        idx_ext = pos_safe_ext.view(bsz, 1, seqlen, 1).expand(bsz, n_kv, seqlen, d_h)
        pad_slot = torch.zeros((bsz, n_kv, 1, d_h), device=dev, dtype=k_cache.dtype)
        k_ext = torch.cat((k_cache, pad_slot), dim=2)
        v_ext = torch.cat((v_cache, pad_slot), dim=2)
        k_ext.scatter_(2, idx_ext, k_t)
        v_ext.scatter_(2, idx_ext, v_t)
        k_cache.copy_(k_ext[:, :, :t_max, :])
        v_cache.copy_(v_ext[:, :, :t_max, :])

    # Exact Dyadic grouped-paged dispatch when mixer is _Qwen35LiveDyadicMixerV73 (`B02`)!
    if dyadic_attn is not None:
        out_h = run_dyadic_prefill_v80(dyadic_attn, q, k, v_raw, k_cache, v_cache, tok_pos, mask, host_max_pos)
        out = mixer.o_proj((out_h * torch.sigmoid(gate)).reshape(bsz, seqlen, n_q * d_h))
        if mask is not None:
            out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
        return out

    # Tiled online-softmax attention over [q_blk, k_blk] blocks (<= 16 MiB peak scores, zero quadratic mask!)
    rep = n_q // n_kv
    q_heads = q.permute(0, 2, 1, 3)  # [B, H_q, T, D]
    scale = 1.0 / math.sqrt(float(d_h))
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    new_end = seq_pos.unsqueeze(1) + eff_mask.to(dtype=torch.int64).sum(dim=1, keepdim=True)  # [B, 1]
    out_chunks: list[Tensor] = []

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for q0 in range(0, seqlen, max(1, int(q_block_size))):
            q1 = min(q0 + max(1, int(q_block_size)), seqlen)
            q_len = q1 - q0
            qh_blk = q_heads[:, :, q0:q1, :].to(dtype=work_dt)
            tp_blk = tok_pos[:, q0:q1].unsqueeze(-1)  # [B, q_len, 1]
            m_blk = eff_mask[:, q0:q1].unsqueeze(-1)  # [B, q_len, 1]

            m_run = torch.full((bsz, n_q, q_len, 1), -torch.inf, device=dev, dtype=work_dt)
            l_run = torch.zeros((bsz, n_q, q_len, 1), device=dev, dtype=work_dt)
            o_run = torch.zeros((bsz, n_q, q_len, d_h), device=dev, dtype=work_dt)

            for k0 in range(0, t_max, max(1, int(k_block_size))):
                k1 = min(k0 + max(1, int(k_block_size)), t_max)
                k_ar = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, k1 - k0)
                in_new = (k_ar >= seq_pos.view(bsz, 1, 1)) & (k_ar <= tp_blk) & (k_ar < new_end.unsqueeze(-1))
                vis_blk = (kv_valid[:, k0:k1].unsqueeze(1) | (in_new & m_blk)).unsqueeze(1)  # [B, 1, q_len, k_blk]

                kb = k_cache[:, :, k0:k1, :]
                vb = v_cache[:, :, k0:k1, :]
                if rep > 1:
                    kb = kb.repeat_interleave(rep, dim=1)
                    vb = vb.repeat_interleave(rep, dim=1)
                scores = torch.matmul(qh_blk, kb.to(dtype=work_dt).transpose(-1, -2)) * scale
                scores = scores.masked_fill(~vis_blk, -torch.inf)

                blk_max = scores.amax(dim=-1, keepdim=True)
                new_m = torch.maximum(m_run, blk_max)
                has_prev = torch.isfinite(m_run)
                alpha = torch.where(has_prev, torch.exp((m_run - new_m).clamp_max(0.0)), torch.zeros_like(m_run))
                p_exp = torch.where(vis_blk, torch.exp((scores - new_m).clamp_max(0.0)), torch.zeros_like(scores))
                l_run = l_run * alpha + p_exp.sum(dim=-1, keepdim=True)
                o_run = o_run * alpha + torch.matmul(p_exp, vb.to(dtype=work_dt))
                m_run = new_m

            has_any = l_run > 0.0
            o_norm = torch.where(has_any, o_run / l_run.clamp_min(1e-300), torch.zeros_like(o_run))
            o_norm = torch.where(m_blk.unsqueeze(1), o_norm, torch.zeros_like(o_norm))
            out_chunks.append(o_norm.to(dtype=orig_dt).permute(0, 2, 1, 3))

    out_h = torch.cat(out_chunks, dim=1)
    out = mixer.o_proj((out_h * torch.sigmoid(gate)).reshape(bsz, seqlen, n_q * d_h))
    if mask is not None:
        out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
    return out


@torch.no_grad()
def step_gdn_mixer_v80(
    mixer: nn.Module,
    x_step: Tensor,
    gdn_state: Tensor,
    conv_state: Tensor,
    *,
    active_mask: Tensor | None = None,
) -> Tensor:
    """Exact 1-token stateful Gated DeltaNet step matching ``QwenGatedDeltaNetMixer`` to FP64 machine eps."""
    bsz = int(x_step.shape[0])
    dev = x_step.device
    orig_dt = x_step.dtype
    qkv_pre = mixer.in_proj_qkv(x_step).squeeze(1)

    act_3d = (
        torch.ones((bsz, 1, 1), device=dev, dtype=torch.bool)
        if active_mask is None
        else active_mask.to(device=dev, dtype=torch.bool).view(bsz, 1, 1)
    )
    shifted = torch.cat((conv_state[:, :, 1:], qkv_pre.unsqueeze(-1)), dim=-1)
    conv_new = torch.where(act_3d, shifted, conv_state)
    conv_state.copy_(conv_new)

    w_conv = mixer.conv1d.weight.squeeze(1).to(device=dev, dtype=orig_dt)
    qkv_conv = (conv_new * w_conv.unsqueeze(0)).sum(dim=-1)
    if mixer.conv1d.bias is not None:
        qkv_conv = qkv_conv + mixer.conv1d.bias.to(device=dev, dtype=orig_dt).unsqueeze(0)
    qkv = F.silu(qkv_conv)

    k_dim, v_dim = int(mixer.key_dim), int(mixer.value_dim)
    n_k, n_v = int(mixer.num_k_heads), int(mixer.num_v_heads)
    d_k, d_v = int(mixer.head_k_dim), int(mixer.head_v_dim)
    q_flat, k_flat, v_flat = torch.split(qkv, (k_dim, k_dim, v_dim), dim=-1)
    q = q_flat.view(bsz, n_k, d_k)
    k = k_flat.view(bsz, n_k, d_k)
    v = v_flat.view(bsz, n_v, d_v)
    z = mixer.in_proj_z(x_step).view(bsz, 1, n_v, d_v)

    work_dt = gdn_state.dtype
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        xw = x_step.squeeze(1).to(dtype=work_dt)
        a_proj = F.linear(
            xw,
            mixer.in_proj_a.weight.to(device=dev, dtype=work_dt),
            None if mixer.in_proj_a.bias is None else mixer.in_proj_a.bias.to(device=dev, dtype=work_dt),
        )
        a_in = a_proj + mixer.dt_bias.to(device=dev, dtype=work_dt)
        a = torch.exp(-torch.exp(mixer.A_log.to(device=dev, dtype=work_dt)) * F.softplus(a_in))
        b_proj = F.linear(
            xw,
            mixer.in_proj_b.weight.to(device=dev, dtype=work_dt),
            None if mixer.in_proj_b.bias is None else mixer.in_proj_b.bias.to(device=dev, dtype=work_dt),
        )
        beta = torch.sigmoid(b_proj)

        qw = _safe_l2_norm(q.to(dtype=work_dt), 1.0e-6) * (1.0 / math.sqrt(float(d_k)))
        kw = _safe_l2_norm(k.to(dtype=work_dt), 1.0e-6)
        vw = v.to(dtype=work_dt)
        rep = n_v // n_k
        if rep > 1:
            qw = qw.repeat_interleave(rep, dim=1)
            kw = kw.repeat_interleave(rep, dim=1)

        b_vec = torch.einsum("bhvk,bhk->bhv", gdn_state, kw)
        s_cand = a[..., None, None] * (
            gdn_state - beta[..., None, None] * b_vec.unsqueeze(-1) * kw.unsqueeze(-2)
        ) + beta[..., None, None] * vw.unsqueeze(-1) * kw.unsqueeze(-2)
        s_next = torch.where(act_3d.unsqueeze(-1), s_cand, gdn_state)
        gdn_state.copy_(s_next)
        r_post = torch.einsum("bhvk,bhk->bhv", s_next, qw).to(dtype=orig_dt).unsqueeze(1)

    return mixer.out_proj(mixer.norm(r_post, z).reshape(bsz, 1, v_dim))


@torch.no_grad()
def step_full_attn_mixer_v80(
    mixer: nn.Module,
    x_step: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    seq_pos: Tensor,
    kv_valid: Tensor,
    *,
    active_mask: Tensor | None = None,
    return_attn_weights: bool = False,
    t_lim: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Exact 1-token stateful Gated Full-Attn or Dyadic step (100% ``CUDAGraph``-capturable, `B02`)."""
    dyadic_attn = getattr(mixer, "dyadic_attn", None)
    mixer = unwrap_attn_mixer_v80(mixer)
    bsz = int(x_step.shape[0])
    dev = x_step.device
    orig_dt = x_step.dtype
    n_q, n_kv, d_h = int(mixer.num_q_heads), int(mixer.num_kv_heads), int(mixer.head_dim)
    t_max = int(k_cache.shape[2])

    qg = mixer.q_proj(x_step).view(bsz, 1, n_q, d_h * 2)
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = mixer.k_proj(x_step).view(bsz, 1, n_kv, d_h)
    v_raw = mixer.v_proj(x_step).view(bsz, 1, n_kv, d_h)

    q = mixer.q_norm(q_raw)
    k = mixer.k_norm(k_raw)
    pos_safe = seq_pos.clamp(0, t_max - 1)
    q = _apply_partial_rope_step(q, int(mixer.rotary_dim), float(mixer.rope_theta), pos_safe)
    k = _apply_partial_rope_step(k, int(mixer.rotary_dim), float(mixer.rope_theta), pos_safe)

    k_ins = k.permute(0, 2, 1, 3)
    v_ins = v_raw.permute(0, 2, 1, 3)
    idx_4d = pos_safe.view(bsz, 1, 1, 1).expand(bsz, n_kv, 1, d_h)
    if active_mask is not None:
        act_4d = active_mask.to(device=dev, dtype=torch.bool).view(bsz, 1, 1, 1)
        k_ins = torch.where(act_4d, k_ins, k_cache.gather(2, idx_4d))
        v_ins = torch.where(act_4d, v_ins, v_cache.gather(2, idx_4d))
    k_cache.scatter_(2, idx_4d, k_ins)
    v_cache.scatter_(2, idx_4d, v_ins)

    cur_slot = torch.zeros((bsz, t_max), device=dev, dtype=torch.bool)
    cur_val = (
        torch.ones((bsz, 1), device=dev, dtype=torch.bool)
        if active_mask is None
        else active_mask.to(device=dev, dtype=torch.bool).view(bsz, 1)
    )
    cur_slot.scatter_(1, pos_safe.view(bsz, 1), cur_val)
    vis = kv_valid | cur_slot

    if dyadic_attn is not None:
        if return_attn_weights:
            out_h, attn_w_d = run_dyadic_step_v80(
                dyadic_attn, q, k_cache, v_cache, pos_safe, t_lim=t_lim, kv_vis=vis, return_attn_weights=True
            )
            return mixer.o_proj((out_h * torch.sigmoid(gate)).reshape(bsz, 1, n_q * d_h)), attn_w_d
        out_h = run_dyadic_step_v80(dyadic_attn, q, k_cache, v_cache, pos_safe, t_lim=t_lim, kv_vis=vis)
        return mixer.o_proj((out_h * torch.sigmoid(gate)).reshape(bsz, 1, n_q * d_h))

    rep = n_q // n_kv
    k_full = k_cache.repeat_interleave(rep, dim=1) if rep > 1 else k_cache
    v_full = v_cache.repeat_interleave(rep, dim=1) if rep > 1 else v_cache

    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        qh = q.permute(0, 2, 1, 3).to(dtype=work_dt)
        kh = k_full.to(dtype=work_dt)
        vh = v_full.to(dtype=work_dt)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * (1.0 / math.sqrt(float(d_h)))
        vis_4d = vis.view(bsz, 1, 1, t_max)
        scores = scores.masked_fill(~vis_4d, -torch.inf)
        has_any = vis_4d.any(dim=-1, keepdim=True)
        scores_safe = torch.where(has_any, scores, torch.zeros_like(scores))
        attn_w = torch.where(has_any, torch.softmax(scores_safe, dim=-1), torch.zeros_like(scores_safe))
        out_h = torch.matmul(attn_w, vh).to(dtype=orig_dt).permute(0, 2, 1, 3)

    out = mixer.o_proj((out_h * torch.sigmoid(gate)).reshape(bsz, 1, n_q * d_h))
    if return_attn_weights:
        return out, attn_w.squeeze(2)
    return out
