# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Dispatchers for Fused Tensor-Core Shared-Basis MTP + Indirect-Gather Vocab-Sliced LM Projection."""

from __future__ import annotations

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.triton_batch_invariant_ops import triton_bi_linear_v80
from chord_v80.dense_bridge_decode.triton_mtp_src import _load_triton_mtp_module_v80, can_use_triton_mtp_v80

__all__ = [
    "triton_mtp_predict_hidden_all_v80",
    "triton_mtp_sliced_logits_all_v80",
]


@torch.no_grad()
def triton_mtp_predict_hidden_all_v80(
    h: Tensor,
    basis_u: Tensor,
    projectors_b: Tensor,
    *,
    num_horizons: int | None = None,
    use_triton: bool = True,
) -> Tensor:
    """Compute all ``gamma`` horizons ``H_pred[b, k] = h[b] + U (B_k feat(h[b]))`` loading ``U`` ONCE."""
    if h.ndim not in (1, 2):
        raise ValueError(f"h must be 1D [d] or 2D [B, d], got {tuple(h.shape)}")
    squeeze_b = h.ndim == 1
    h_2d = h.unsqueeze(0) if squeeze_b else h
    b_sz, d_model = int(h_2d.size(0)), int(h_2d.size(1))
    if projectors_b.ndim != 3:
        raise ValueError(f"projectors_b must be 3D [G, R, feat_n], got {tuple(projectors_b.shape)}")
    g_tot, rank_r, feat_n = (int(projectors_b.size(i)) for i in range(3))
    gamma = g_tot if num_horizons is None else int(num_horizons)
    if gamma < 1 or gamma > g_tot:
        raise ValueError(f"num_horizons must be in [1, {g_tot}], got {gamma}")
    if tuple(basis_u.shape) != (d_model, rank_r):
        raise ValueError(f"basis_u shape {tuple(basis_u.shape)} != {(d_model, rank_r)}")
    if feat_n > d_model:
        raise ValueError(f"feat_dim_n ({feat_n}) > d_model ({d_model})")
    if b_sz == 0 or d_model == 0:
        empty = torch.empty((b_sz, gamma, d_model), device=h.device, dtype=h.dtype)
        return empty[0] if squeeze_b else empty

    b_sub = projectors_b[:gamma]
    feat = h_2d[:, :feat_n].to(dtype=b_sub.dtype)
    # Single batched BI projection across all gamma horizons (0 per-horizon Python launch loop, bit-identical!).
    low = triton_bi_linear_v80(
        feat, b_sub.reshape(gamma * rank_r, feat_n), use_triton=use_triton
    ).reshape(b_sz, gamma, rank_r)

    if use_triton and rank_r > 0 and can_use_triton_mtp_v80(h_2d, basis_u, basis_u):
        mod = _load_triton_mtp_module_v80()
        if mod is not None:
            u_c = basis_u.to(dtype=low.dtype).contiguous()
            h_c = h_2d.contiguous()
            low_c = low.contiguous()
            h_pred = torch.empty((b_sz, gamma, d_model), device=h_c.device, dtype=h_c.dtype)
            block_g, block_d, block_r = 16, 32, 16
            grid = (b_sz, (d_model + block_d - 1) // block_d, (gamma + block_g - 1) // block_g)
            mod._triton_mtp_shared_u_kernel[grid](
                h_c, low_c, u_c, h_pred,
                gamma, rank_r, d_model,
                BLOCK_G=block_g, BLOCK_D=block_d, BLOCK_R=block_r,
                USE_IEEE=(low_c.dtype == torch.float32),
                num_warps=4, num_stages=2, enable_fp_fusion=False, maxnreg=128,
            )
            return h_pred[0] if squeeze_b else h_pred

    u_t = basis_u.to(dtype=low.dtype).transpose(0, 1)
    delta = torch.matmul(low, u_t)
    h_pred = h_2d.unsqueeze(1) + delta.to(dtype=h_2d.dtype)
    return h_pred[0] if squeeze_b else h_pred


@torch.no_grad()
def triton_mtp_sliced_logits_all_v80(
    h: Tensor,
    basis_u: Tensor,
    projectors_b: Tensor,
    lm_weight: Tensor,
    support_indices: Tensor,
    *,
    lm_bias: Tensor | None = None,
    support_valid: Tensor | None = None,
    num_horizons: int | None = None,
    use_triton: bool = True,
) -> tuple[Tensor, Tensor]:
    """Compute ``(H_pred [B, gamma, d], Z_sub [B, gamma, C])`` with ZERO ``[C, d]`` HBM materialization."""
    if h.ndim not in (1, 2):
        raise ValueError(f"h must be 1D [d] or 2D [B, d], got {tuple(h.shape)}")
    squeeze_b = h.ndim == 1
    h_2d = h.unsqueeze(0) if squeeze_b else h
    b_sz, d_model = int(h_2d.size(0)), int(h_2d.size(1))
    if lm_weight.ndim != 2:
        raise ValueError(f"lm_weight must be 2D [V, d], got {tuple(lm_weight.shape)}")
    v_size, w_d = int(lm_weight.size(0)), int(lm_weight.size(1))
    if w_d != d_model:
        raise ValueError(f"lm_weight dim {w_d} != d_model {d_model}")

    shared_idx = support_indices.ndim == 1
    if shared_idx:
        c_cap = int(support_indices.size(0))
    elif support_indices.ndim == 2 and int(support_indices.size(0)) == b_sz:
        c_cap = int(support_indices.size(1))
    else:
        raise ValueError(f"support_indices must be [C] or [B, C], got {tuple(support_indices.shape)}")

    if lm_bias is not None and (lm_bias.ndim != 1 or int(lm_bias.size(0)) != v_size):
        raise ValueError(f"lm_bias shape {tuple(lm_bias.shape)} != ({v_size},)")

    shared_val = True
    if support_valid is not None:
        if support_valid.ndim == 1 and int(support_valid.size(0)) == c_cap:
            shared_val = True
        elif support_valid.ndim == 2 and tuple(support_valid.shape) == (b_sz, c_cap):
            shared_val = False
        else:
            raise ValueError(f"support_valid must be [{c_cap}] or [{b_sz}, {c_cap}], got {tuple(support_valid.shape)}")

    h_pred = triton_mtp_predict_hidden_all_v80(
        h_2d, basis_u, projectors_b, num_horizons=num_horizons, use_triton=use_triton
    )
    gamma = int(h_pred.size(1))
    if b_sz == 0 or c_cap == 0:
        z_empty = torch.empty((b_sz, gamma, c_cap), device=h_pred.device, dtype=torch.float32)
        return (h_pred[0], z_empty[0]) if squeeze_b else (h_pred, z_empty)
    if v_size == 0:
        z_ninf = torch.full((b_sz, gamma, c_cap), -float("inf"), device=h_pred.device, dtype=torch.float32)
        return (h_pred[0], z_ninf[0]) if squeeze_b else (h_pred, z_ninf)

    if use_triton and d_model > 0 and can_use_triton_mtp_v80(h_pred, basis_u, lm_weight):
        mod = _load_triton_mtp_module_v80()
        if mod is not None:
            hp_c = h_pred.contiguous()
            w_c = lm_weight.contiguous()
            idx_c = support_indices.to(device=hp_c.device, dtype=torch.int64).contiguous()
            has_bias = lm_bias is not None
            b_c = lm_bias.to(device=hp_c.device).contiguous() if lm_bias is not None else w_c
            has_val = support_valid is not None
            sv_c = (
                support_valid.to(device=hp_c.device, dtype=torch.bool).to(torch.int8).contiguous()
                if support_valid is not None
                else idx_c
            )
            z_out = torch.empty((b_sz, gamma, c_cap), device=hp_c.device, dtype=torch.float32)
            block_g, block_c, block_d = 16, 32, 32
            use_ieee = hp_c.dtype == torch.float32
            grid = (b_sz, (c_cap + block_c - 1) // block_c, (gamma + block_g - 1) // block_g)
            mod._triton_indirect_vocab_gemm_kernel[grid](
                hp_c, w_c, b_c, idx_c, sv_c, z_out,
                gamma, d_model, c_cap, v_size,
                HAS_BIAS=has_bias, HAS_VALID=has_val, SHARED_IDX=shared_idx, SHARED_VAL=shared_val,
                BLOCK_G=block_g, BLOCK_C=block_c, BLOCK_D=block_d,
                USE_IEEE=use_ieee,
                num_warps=4, num_stages=1 if use_ieee else 2, enable_fp_fusion=False, maxnreg=128,
            )
            return (h_pred[0], z_out[0]) if squeeze_b else (h_pred, z_out)

    idx_2d = support_indices.unsqueeze(0).expand(b_sz, c_cap) if shared_idx else support_indices
    idx_i64 = idx_2d.to(device=h_pred.device, dtype=torch.int64)
    in_v = (idx_i64 >= 0) & (idx_i64 < v_size)
    if support_valid is not None:
        sv_2d = support_valid.unsqueeze(0).expand(b_sz, c_cap) if support_valid.ndim == 1 else support_valid
        tok_ok = in_v & sv_2d.to(device=h_pred.device, dtype=torch.bool)
    else:
        tok_ok = in_v
    idx_safe = torch.where(tok_ok, idx_i64, torch.zeros_like(idx_i64))
    w_sub = lm_weight.index_select(0, idx_safe.reshape(-1)).reshape(b_sz, c_cap, d_model).to(dtype=h_pred.dtype)
    z_out = torch.matmul(h_pred, w_sub.transpose(-1, -2)).to(torch.float32)
    if lm_bias is not None:
        b_sub = lm_bias.index_select(0, idx_safe.reshape(-1)).reshape(b_sz, 1, c_cap).to(torch.float32)
        z_out = z_out + b_sub
    z_out = torch.where(tok_ok.unsqueeze(1), z_out, torch.full_like(z_out, -float("inf")))
    return (h_pred[0], z_out[0]) if squeeze_b else (h_pred, z_out)
