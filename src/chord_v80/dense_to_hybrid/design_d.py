# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact Rank-P (P in {1, 2, 3}) WY-Fused Design-D attention operator (§0.3, §1.10, §2.6)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.triton_design_d import (
    _GLOBAL_CUDA_GRAPH_CACHE,
    can_use_triton_design_d_v80,
    triton_design_d_recurrence_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    _no_autocast_ctx,
    _validate_int_strict,
    compute_doc_starts_device_v80,
)


def _fixed_rank_direction_transform(k: Tensor, p_idx: int) -> Tensor:
    """Parity-preserving zero-parameter orthogonal direction transform ``R_p(k)`` for rank-``P`` Design-D (§2.6).

    - ``p_idx == 0``: identity ``R_0 = I``.
    - ``p_idx == 1``: fixed signed adjacent-pair permutation ``R_1`` (``[-k_1, k_0, -k_3, k_2, ...]``).
    - ``p_idx == 2``: fixed orthogonal 45-degree split-half rotary-pair mixing transform ``R_2``.
    """
    if p_idx == 0:
        return k
    d = int(k.size(-1))
    if p_idx == 1:
        if d < 2:
            return -k
        even_d = (d // 2) * 2
        kp = k[..., :even_d].reshape(*k.shape[:-1], even_d // 2, 2)
        rot = torch.stack((-kp[..., 1], kp[..., 0]), dim=-1).reshape(*k.shape[:-1], even_d)
        if even_d < d:
            return torch.cat((rot, -k[..., even_d:]), dim=-1)
        return rot
    if p_idx == 2:
        if d < 2:
            return k
        half = d // 2
        inv_s2 = 1.0 / math.sqrt(2.0)
        a = k[..., :half]
        b = k[..., half : 2 * half]
        m0 = (a + b) * inv_s2
        m1 = (-a + b) * inv_s2
        if 2 * half < d:
            return torch.cat((m0, m1, k[..., 2 * half :]), dim=-1)
        return torch.cat((m0, m1), dim=-1)
    raise ValueError(f"Unsupported rank transform index p_idx={p_idx}; expected 0, 1, or 2")


def wy_fused_physical_delta_step_v80(
    state_x: Tensor,   # [..., M_val, D] incoming decayed state X
    k_sub: Tensor,     # [..., P, D] subwrite keys (P in {1, 2, 3})
    v_sub: Tensor,     # [..., P, M_val] subwrite target values
    beta_sub: Tensor,  # [..., P] subwrite step sizes (beta=0 -> exact identity!)
) -> Tensor:
    """Exact closed-form register-level Rank-``P`` (``P in {1,2,3}``) WY-fused delta update (§1.10, ``#666`` pure).

    Computes ``S_P = X + sum_{p=0}^{P-1} w_p k_p^T`` solving ``(I + G) W = U`` in closed form with
    ZERO ``linalg_*`` calls, matching sequential ``S_i = S_{i-1} + beta_i (v_i - S_{i-1} k_i) k_i^T``
    algebraically identically. Setting ``beta_p = 0`` produces an exact identity write (``Theorem 8``).
    """
    p_rank = int(k_sub.size(-2))
    if p_rank not in (1, 2, 3):
        raise ValueError(f"wy_fused_physical_delta_step_v80 supports P in (1, 2, 3), got P={p_rank}")
    with _no_autocast_ctx(state_x.device):
        work_dt = torch.float64 if state_x.dtype == torch.float64 else torch.float32
        x_w = state_x.to(dtype=work_dt)
        k_w = k_sub.to(dtype=work_dt)
        v_w = v_sub.to(dtype=work_dt)
        b_w = beta_sub.to(dtype=work_dt)

        k0 = k_w[..., 0, :]
        b0 = b_w[..., 0:1]
        u0 = b0 * (v_w[..., 0, :] - torch.einsum("...md,...d->...m", x_w, k0))
        w0 = u0
        if p_rank == 1:
            return (x_w + torch.einsum("...m,...d->...md", w0, k0)).to(dtype=state_x.dtype)

        k1 = k_w[..., 1, :]
        b1 = b_w[..., 1:2]
        u1 = b1 * (v_w[..., 1, :] - torch.einsum("...md,...d->...m", x_w, k1))
        g10 = b1 * (k1 * k0).sum(dim=-1, keepdim=True)
        w1 = u1 - g10 * u0
        if p_rank == 2:
            out = x_w + torch.einsum("...m,...d->...md", w0, k0) + torch.einsum("...m,...d->...md", w1, k1)
            return out.to(dtype=state_x.dtype)

        k2 = k_w[..., 2, :]
        b2 = b_w[..., 2:3]
        u2 = b2 * (v_w[..., 2, :] - torch.einsum("...md,...d->...m", x_w, k2))
        g20 = b2 * (k2 * k0).sum(dim=-1, keepdim=True)
        g21 = b2 * (k2 * k1).sum(dim=-1, keepdim=True)
        w2 = u2 - g20 * u0 - g21 * w1
        out = (
            x_w
            + torch.einsum("...m,...d->...md", w0, k0)
            + torch.einsum("...m,...d->...md", w1, k1)
            + torch.einsum("...m,...d->...md", w2, k2)
        )
        return out.to(dtype=state_x.dtype)


@dataclass
class DesignDRankPParamsV80:
    """Calibrated per-KV-group / per-query-head parameters for Rank-``P`` Design-D (§0.3, §2.6)."""

    window_size: int            # W >= 0 (W=0 is explicit pure-recurrent ablation `pure_delta`)
    sink_tokens: int            # S >= 0
    write_rank: int             # P in {1, 2, 3}
    decay_lambda: Tensor        # [H_kv] FP32/FP64 (> 0)
    beta0: Tensor               # [H_kv] FP32/FP64 (incumbent Design-D rank-1 beta)
    gamma_extra: Tensor         # [H_kv, 2] FP32/FP64 (identity-paddable physical corrections p=1,2)
    target_scale_extra: Tensor  # [H_kv, 2] FP32/FP64 (default 1.0)
    s_y: Tensor                 # [H_kv, G_rep] output slope
    s_z: Tensor                 # [H_kv, G_rep] partition slope
    b_z: Tensor                 # [H_kv, G_rep] partition bias
    key_norm_eps: float = 1e-6
    s_z2: Tensor | None = None  # Optional [H_kv, G_rep] >= 0 2nd-order cumulant scale (`DHI04`)
    include_trace_cumulant: bool = False  # True -> clean B[-1,:] + 4-byte scalar trace tau_t (`DHI05`)


def make_default_design_d_params_v80(
    h_kv: int,
    g_rep: int,
    *,
    window_size: int = 32,
    sink_tokens: int = 4,
    write_rank: int = 1,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    key_norm_eps: float = 1e-6,
    include_trace_cumulant: bool = False,
) -> DesignDRankPParamsV80:
    """Construct canonical identity-padded Design-D parameters on ``device`` (ZERO CPU tensors ``#666``)."""
    _validate_int_strict(window_size, "window_size", min_val=0)
    _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    work_dt = torch.float64 if dtype == torch.float64 else torch.float32
    lam_init = math.sqrt((2.0**-14) * math.log(2.0))
    s_z2_init = torch.zeros((h_kv, g_rep), device=device, dtype=work_dt) if include_trace_cumulant else None
    return DesignDRankPParamsV80(
        window_size=window_size,
        sink_tokens=sink_tokens,
        write_rank=write_rank,
        decay_lambda=torch.full((h_kv,), lam_init, device=device, dtype=work_dt),
        beta0=torch.zeros((h_kv,), device=device, dtype=work_dt),
        gamma_extra=torch.zeros((h_kv, 2), device=device, dtype=work_dt),
        target_scale_extra=torch.ones((h_kv, 2), device=device, dtype=work_dt),
        s_y=torch.ones((h_kv, g_rep), device=device, dtype=work_dt),
        s_z=torch.ones((h_kv, g_rep), device=device, dtype=work_dt),
        b_z=torch.zeros((h_kv, g_rep), device=device, dtype=work_dt),
        key_norm_eps=key_norm_eps,
        s_z2=s_z2_init,
        include_trace_cumulant=bool(include_trace_cumulant),
    )


def design_d_rank_p_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    params: DesignDRankPParamsV80,
    *,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    init_state_b: Tensor | None = None,
    init_state_u: Tensor | None = None,
    init_state_j: Tensor | None = None,
    init_state_tau: Tensor | None = None,
    init_doc_id: Tensor | None = None,
    query_tile: int = 64,
    key_tile: int = 128,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Exact pure-GPU Rank-``P`` (``P in {1,2,3}``) WY-fused Design-D attention (§0.3, §1.10, §2.6, ``#666`` pure).

    - Preserves incumbent rank-1 Design-D bit-for-bit when ``gamma_extra == 0`` (``Theorem 8``).
    - Supports explicit empty-local ``W=0`` pure-recurrent ablation (``pure_delta``).
    - Isolates document boundaries (``doc_ids``) and nonfinite future keys cleanly on device.
    - Returns ``(output [B, T, H_q, D], final_state)`` where ``final_state`` is ``(B, U, J)`` when
      ``params.include_trace_cumulant=False`` and ``(B, U, J, tau)`` when ``include_trace_cumulant=True`` (``B04``).
    """
    del key_tile  # Retained in signature for API parity with tiled kernels.
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv, d_v = int(k.size(2)), int(v.size(3))
    if (
        int(k.size(0)) != bsz
        or int(k.size(1)) != t_len
        or int(v.size(0)) != bsz
        or int(v.size(1)) != t_len
        or k.device != q.device
        or v.device != q.device
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("Shape mismatch (or device/dtype mismatch) across q, k, v")
    if int(k.size(3)) != d_k or int(v.size(2)) != h_kv or d_v != d_k or h_q % h_kv != 0:
        raise ValueError("Head geometry mismatch for Design-D attention (requires d_v == d_k and H_q % H_kv == 0)")
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    g_rep = h_q // h_kv
    w_sz = _validate_int_strict(params.window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(params.sink_tokens, "sink_tokens", min_val=0)
    p_rank = _validate_int_strict(params.write_rank, "write_rank", min_val=1, max_val=3)
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    has_init = (
        init_state_b is not None
        or init_state_u is not None
        or init_state_j is not None
        or init_state_tau is not None
    )
    if init_state_b is not None and tuple(init_state_b.shape) != (bsz, h_kv, d_k + 1, d_k):
        raise ValueError(f"init_state_b shape {tuple(init_state_b.shape)} != ({bsz}, {h_kv}, {d_k + 1}, {d_k})")
    if init_state_u is not None and tuple(init_state_u.shape) != (bsz, h_kv, d_k + 1):
        raise ValueError(f"init_state_u shape {tuple(init_state_u.shape)} != ({bsz}, {h_kv}, {d_k + 1})")
    if init_state_j is not None and tuple(init_state_j.shape) != (bsz, h_kv, d_k + 1):
        raise ValueError(f"init_state_j shape {tuple(init_state_j.shape)} != ({bsz}, {h_kv}, {d_k + 1})")
    if init_state_tau is not None and tuple(init_state_tau.shape) != (bsz, h_kv, 1):
        raise ValueError(f"init_state_tau shape {tuple(init_state_tau.shape)} != ({bsz}, {h_kv}, 1)")
    if has_init and t_len > 0 and (w_sz > 0 or s_tok > 0):
        raise ValueError(
            "Recurrent init_state_* continuation without local/sink KV ring carry requires "
            f"window_size=0 and sink_tokens=0 (got W={w_sz}, S={s_tok})"
        )
    if has_init and t_len > 0 and doc_ids is not None:
        if init_doc_id is None:
            raise ValueError(
                "doc_ids with init_state_* continuation requires init_doc_id [B] to detect chunk-boundary doc resets"
            )
        if tuple(init_doc_id.shape) != (bsz,) or init_doc_id.device != dev:
            raise ValueError(f"init_doc_id shape/device mismatch: {tuple(init_doc_id.shape)} vs ({bsz},)")

    if t_len == 0:
        z_b = torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
        z_u = torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
        b0 = z_b if init_state_b is None else init_state_b.to(dtype=work_dt)
        u0 = z_u if init_state_u is None else init_state_u.to(dtype=work_dt)
        j0 = z_u.clone() if init_state_j is None else init_state_j.to(dtype=work_dt)
        empty_out = torch.empty((bsz, 0, h_q, d_k), device=dev, dtype=orig_dt)
        if bool(params.include_trace_cumulant):
            tau0 = (
                torch.zeros((bsz, h_kv, 1), device=dev, dtype=work_dt)
                if init_state_tau is None
                else init_state_tau.to(device=dev, dtype=work_dt)
            )
            return empty_out, (b0, u0, j0, tau0)
        return empty_out, (b0, u0, j0)

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)

        lam = params.decay_lambda.to(device=dev, dtype=work_dt).view(1, h_kv)
        alpha = torch.exp(-lam)
        beta0 = params.beta0.to(device=dev, dtype=work_dt).view(1, h_kv)
        gamma_ex = params.gamma_extra.to(device=dev, dtype=work_dt).view(1, h_kv, 2)
        tscale_ex = params.target_scale_extra.to(device=dev, dtype=work_dt).view(1, h_kv, 2)
        s_y = params.s_y.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1, 1)
        s_z = params.s_z.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1)
        b_z = params.b_z.to(device=dev, dtype=work_dt).view(1, h_kv, g_rep, 1)
        use_cumulant = bool(params.include_trace_cumulant)
        s_z2 = (
            torch.zeros((1, h_kv, g_rep), device=dev, dtype=work_dt)
            if params.s_z2 is None
            else params.s_z2.to(device=dev, dtype=work_dt).clamp_min(0.0).view(1, h_kv, g_rep)
        )

        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            if tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev:
                raise ValueError(
                    f"key_valid_mask shape/device mismatch: {tuple(key_valid_mask.shape)} vs ({bsz}, {t_len})"
                )
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))

        q_tile_raw = _validate_int_strict(query_tile, "query_tile", min_val=1)
        q_tile_eff = min(q_tile_raw, max(1, t_len - 1)) if t_len > 1 else 1
        has_exact_branch = (w_sz > 0) or (s_tok > 0)
        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None:
            if has_init and init_doc_id is not None:
                is_new_doc[:, 0] = doc_ids[:, 0] != init_doc_id.to(dtype=doc_ids.dtype)
            if t_len > 1:
                is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]

        def _compute_exact_branch(
            qs: Tensor, ks_in: Tensor, vs_in: Tensor, kf_in: Tensor, ss_in: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            ye = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
            lze = torch.full((bsz, h_kv, g_rep, t_len), float("-inf"), device=dev, dtype=work_dt)
            hze = torch.zeros((bsz, h_kv, g_rep, t_len), device=dev, dtype=torch.bool)
            if not has_exact_branch:
                return ye, lze, hze
            for q0 in range(0, t_len, q_tile_eff):
                q1 = min(t_len, q0 + q_tile_eff)
                ql = q1 - q0
                q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
                ss_q = ss_in[:, q0:q1].view(bsz, 1, 1, ql, 1)
                q_sub = qs[:, :, :, q0:q1, :]

                m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
                z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
                o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)

                if w_sz > 0:
                    w_ar = torch.arange(w_sz, device=dev, dtype=torch.int64).view(1, 1, 1, 1, w_sz)
                    loc_pos = q_pos - (w_sz - 1) + w_ar
                    loc_vis = (loc_pos >= ss_q) & (loc_pos <= q_pos)
                    loc_safe = loc_pos.clamp(min=0, max=t_len - 1).expand(bsz, 1, 1, ql, w_sz)
                    l_flat = loc_safe.reshape(bsz, 1, ql * w_sz, 1)
                    kl = ks_in.gather(2, l_flat.expand(bsz, h_kv, ql * w_sz, d_k)).view(
                        bsz, h_kv, 1, ql, w_sz, d_k
                    )
                    vl = vs_in.gather(2, l_flat.expand(bsz, h_kv, ql * w_sz, d_k)).view(
                        bsz, h_kv, 1, ql, w_sz, d_k
                    )
                    kf_l = kf_in.gather(
                        2, loc_safe.reshape(bsz, 1, ql * w_sz).expand(bsz, h_kv, ql * w_sz)
                    ).view(bsz, h_kv, 1, ql, w_sz)
                    lv_g = (loc_vis & kf_l).expand(bsz, h_kv, g_rep, ql, w_sz)
                    sc_l = (
                        torch.einsum("bhgqd,bhgqwd->bhgqw", q_sub, kl.expand(-1, -1, g_rep, -1, -1, -1))
                        * inv_sqrt_d
                    )
                    sc_l_ok = lv_g & torch.isfinite(sc_l)
                    sc_l_neg = torch.where(sc_l_ok, sc_l, torch.full_like(sc_l, float("-inf")))
                    ha = sc_l_ok.any(dim=-1, keepdim=True)
                    mb = sc_l_neg.amax(dim=-1, keepdim=True)
                    mb_s = torch.where(ha & torch.isfinite(mb), mb, torch.zeros_like(mb))
                    wl = torch.where(sc_l_ok, torch.exp(sc_l_neg - mb_s), torch.zeros_like(sc_l))
                    m_c = torch.where(ha, mb_s, m_c)
                    z_c = torch.where(ha, wl.sum(dim=-1, keepdim=True), z_c)
                    o_c = torch.where(
                        ha,
                        torch.einsum("bhgqw,bhgqwd->bhgqd", wl, vl.expand(-1, -1, g_rep, -1, -1, -1)),
                        o_c,
                    )

                if s_tok > 0:
                    s_ar = torch.arange(s_tok, device=dev, dtype=torch.int64).view(1, 1, 1, 1, s_tok)
                    snk_pos = ss_q + s_ar
                    snk_vis = (snk_pos <= q_pos) & ((q_pos - snk_pos) >= w_sz)
                    snk_safe = snk_pos.clamp(min=0, max=t_len - 1)
                    s_flat = snk_safe.reshape(bsz, 1, ql * s_tok, 1)
                    ks = ks_in.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(
                        bsz, h_kv, 1, ql, s_tok, d_k
                    )
                    vs = vs_in.gather(2, s_flat.expand(bsz, h_kv, ql * s_tok, d_k)).view(
                        bsz, h_kv, 1, ql, s_tok, d_k
                    )
                    kf_s = kf_in.gather(
                        2, snk_safe.reshape(bsz, 1, ql * s_tok).expand(bsz, h_kv, ql * s_tok)
                    ).view(bsz, h_kv, 1, ql, s_tok)
                    sv_g = (snk_vis & kf_s).expand(bsz, h_kv, g_rep, ql, s_tok)
                    sc_s = (
                        torch.einsum("bhgqd,bhgqsd->bhgqs", q_sub, ks.expand(-1, -1, g_rep, -1, -1, -1))
                        * inv_sqrt_d
                    )
                    sc_s_ok = sv_g & torch.isfinite(sc_s)
                    sc_s_neg = torch.where(sc_s_ok, sc_s, torch.full_like(sc_s, float("-inf")))
                    ha_s = sc_s_ok.any(dim=-1, keepdim=True)
                    mb_s = sc_s_neg.amax(dim=-1, keepdim=True)
                    has_cur = z_c > 0.0
                    m_new = torch.where(has_cur & ha_s, torch.maximum(m_c, mb_s), torch.where(ha_s, mb_s, m_c))
                    m_new_s = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                    ac = torch.where(has_cur, torch.exp(m_c - m_new_s), torch.zeros_like(m_c))
                    ws = torch.where(sc_s_ok, torch.exp(sc_s_neg - m_new_s), torch.zeros_like(sc_s))
                    z_c = ac * z_c + ws.sum(dim=-1, keepdim=True)
                    o_c = ac * o_c + torch.einsum("bhgqs,bhgqsd->bhgqd", ws, vs.expand(-1, -1, g_rep, -1, -1, -1))
                    m_c = m_new_s

                z_sq = z_c.squeeze(-1)
                hz = z_sq > 0.0
                ye[:, :, :, q0:q1, :] = torch.where(
                    hz.unsqueeze(-1), o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c)
                )
                lze[:, :, :, q0:q1] = torch.where(
                    hz,
                    m_c.squeeze(-1) + torch.log(z_sq.clamp_min(1e-38)),
                    torch.full_like(z_sq, float("-inf")),
                )
                hze[:, :, :, q0:q1] = hz
            return ye, lze, hze

        def _combine_branches(
            ye: Tensor, lze: Tensor, hze: Tensor, rh: Tensor, lr: Tensor, hr: Tensor
        ) -> Tensor:
            hr_g = hr.expand(bsz, h_kv, g_rep, t_len)
            if has_exact_branch:
                both = hze & hr_g
                rho_hat = torch.where(
                    both,
                    torch.sigmoid(lr - lze),
                    torch.where(hr_g, torch.ones_like(lr), torch.zeros_like(lr)),
                )
                return (1.0 - rho_hat.unsqueeze(-1)) * ye + rho_hat.unsqueeze(-1) * rh
            return torch.where(hr_g.unsqueeze(-1), rh, torch.zeros_like(rh))

        # Branch 1 + Branch 2: Full-operator 1-replay CUDA Graph on real CUDA (`#1294`)
        if can_use_triton_design_d_v80(q):

            def _triton_full_step(
                qs: Tensor, ks_in: Tensor, vs_in: Tensor, kf_in: Tensor, ss_in: Tensor, nd_in: Tensor,
                lam_in: Tensor, b0_in: Tensor, gam_in: Tensor, tsc_in: Tensor,
                sy_in: Tensor, sz_in: Tensor, bz_in: Tensor, sz2_in: Tensor,
            ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
                ye, lze, hze = _compute_exact_branch(qs, ks_in, vs_in, kf_in, ss_in)
                gv_t, g1_t, mu_t, cc_t, sk_t, bo_t, uo_t, jo_t, to_t = triton_design_d_recurrence_v80(
                    qs, ks_in, vs_in, kf_in, ss_in, nd_in, lam_in, b0_in, gam_in, tsc_in,
                    window_size=w_sz, sink_tokens=s_tok, write_rank=p_rank, use_cumulant=use_cumulant,
                    inv_sqrt_d=inv_sqrt_d, key_norm_eps=params.key_norm_eps,
                    init_state_b=init_state_b, init_state_u=init_state_u,
                    init_state_j=init_state_j, init_state_tau=init_state_tau,
                    save_state=True, use_cuda_graph=has_init,
                )
                gv_a, g1_a = gv_t[:, 0], g1_t[:, 0]
                mu_a, cc_a = mu_t[:, 0].unsqueeze(2), cc_t[:, 0].unsqueeze(2)
                hr_a = cc_a > 1e-12
                rh_raw = mu_a + sy_in * (gv_a - mu_a * g1_a.unsqueeze(-1))
                lr_raw = torch.log(cc_a.clamp_min(1e-12)) + bz_in + sz_in * g1_a
                if use_cumulant:
                    q_sq = ((qs * inv_sqrt_d) ** 2).sum(dim=-1)
                    lr_raw = lr_raw + 0.5 * sz2_in.unsqueeze(-1) * (sk_t[:, 0].unsqueeze(2) / float(d_k)) * q_sq
                rh_a = torch.where(hr_a.unsqueeze(-1), rh_raw, torch.zeros_like(rh_raw))
                lr_a = torch.where(hr_a, lr_raw, torch.full_like(lr_raw, float("-inf")))
                yc = _combine_branches(ye, lze, hze, rh_a, lr_a, hr_a)
                return yc, bo_t[:, 0], uo_t[:, 0], jo_t[:, 0], to_t[:, 0]

            g_key = (
                "dd_full", str(dev), bsz, h_kv, g_rep, t_len, d_k, w_sz, s_tok,
                p_rank, use_cumulant, q_tile_eff, float(inv_sqrt_d), float(params.key_norm_eps),
            )
            g_inputs = (
                q_safe, k_safe, v_safe, k_fin, seg_start, is_new_doc,
                lam, beta0, gamma_ex, tscale_ex, s_y, s_z, b_z, s_z2,
            )
            y_comb, b_st, u_st, j_st, tau_st = _GLOBAL_CUDA_GRAPH_CACHE.run_or_capture(
                g_key,
                g_inputs,
                _triton_full_step,
                enable_graph=not has_init,
            )
            out = y_comb.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)
            return (out, (b_st, u_st, j_st, tau_st)) if use_cumulant else (out, (b_st, u_st, j_st))

        y_exact, log_ze, has_ze = _compute_exact_branch(q_safe, k_safe, v_safe, k_fin, seg_start)
        b_st = (
            torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=work_dt)
            if init_state_b is None
            else init_state_b.to(device=dev, dtype=work_dt).clone()
        )
        u_st = (
            torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
            if init_state_u is None
            else init_state_u.to(device=dev, dtype=work_dt).clone()
        )
        j_st = (
            torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=work_dt)
            if init_state_j is None
            else init_state_j.to(device=dev, dtype=work_dt).clone()
        )
        tau_st = (
            torch.zeros((bsz, h_kv, 1), device=dev, dtype=work_dt)
            if init_state_tau is None
            else init_state_tau.to(device=dev, dtype=work_dt).clone()
        )

        ones_col = torch.ones((bsz, h_kv, 1), device=dev, dtype=work_dt)
        r_hat_all = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
        l_rem_all = torch.full((bsz, h_kv, g_rep, t_len), float("-inf"), device=dev, dtype=work_dt)
        has_rem_all = torch.zeros((bsz, h_kv, 1, t_len), device=dev, dtype=torch.bool)

        a_b = alpha.unsqueeze(-1).unsqueeze(-1)
        a_u = alpha.unsqueeze(-1)
        b0_u = beta0.unsqueeze(-1)
        lam_u = lam.unsqueeze(-1).unsqueeze(-1)

        for t in range(t_len):
            rst = is_new_doc[:, t].view(bsz, 1, 1)
            rst_b = rst.unsqueeze(-1)
            b_st = torch.where(rst_b, torch.zeros_like(b_st), b_st)
            u_st = torch.where(rst, torch.zeros_like(u_st), u_st)
            j_st = torch.where(rst, torch.zeros_like(j_st), j_st)
            if use_cumulant:
                tau_st = torch.where(rst, torch.zeros_like(tau_st), tau_st)

            j_ev = t - w_sz
            if j_ev >= 0:
                do_ev = (j_ev >= (seg_start[:, t] + s_tok)).view(bsz, 1) & k_fin[:, :, j_ev]
                do_u = do_ev.unsqueeze(-1)
                do_b = do_u.unsqueeze(-1)

                kj = k_safe[:, :, j_ev, :]
                vj = v_safe[:, :, j_ev, :]
                vbar = torch.cat((vj, ones_col), dim=-1)
                k_sq = (kj * kj).sum(dim=-1, keepdim=True)
                d_norm = torch.sqrt(k_sq + params.key_norm_eps)
                u0_vec = kj / d_norm

                u_new = a_u * u_st + vbar
                j_new = a_u * (j_st + u_st)
                if use_cumulant:
                    tau_new = a_u * tau_st + k_sq
                    b_mom_new = a_u * b_st[:, :, -1, :] + kj
                bu0 = torch.einsum("bhmd,bhd->bhm", b_st, u0_vec)
                b_step0 = a_b * (
                    b_st - b0_u.unsqueeze(-1) * torch.einsum("bhm,bhd->bhmd", bu0, u0_vec)
                ) + torch.einsum("bhm,bhd->bhmd", vbar, kj)

                if p_rank >= 2:
                    k1_raw = _fixed_rank_direction_transform(kj, 1)
                    u1_vec = k1_raw / torch.sqrt((k1_raw * k1_raw).sum(dim=-1, keepdim=True) + params.key_norm_eps)
                    v1_tgt = vbar * tscale_ex[:, :, 0:1]
                    if p_rank == 2:
                        b_step_p = wy_fused_physical_delta_step_v80(
                            b_step0,
                            u1_vec.unsqueeze(-2),
                            v1_tgt.unsqueeze(-2),
                            gamma_ex[:, :, 0:1],
                        )
                    else:
                        k2_raw = _fixed_rank_direction_transform(kj, 2)
                        u2_vec = k2_raw / torch.sqrt(
                            (k2_raw * k2_raw).sum(dim=-1, keepdim=True) + params.key_norm_eps
                        )
                        v2_tgt = vbar * tscale_ex[:, :, 1:2]
                        b_step_p = wy_fused_physical_delta_step_v80(
                            b_step0,
                            torch.stack((u1_vec, u2_vec), dim=-2),
                            torch.stack((v1_tgt, v2_tgt), dim=-2),
                            gamma_ex[:, :, 0:2],
                        )
                else:
                    b_step_p = b_step0

                if use_cumulant:
                    # Keep moment channel B[-1, :] strictly linear EMA so kBar = B[-1,:]/c satisfies DHI05!
                    b_step_p = torch.cat((b_step_p[:, :, :-1, :], b_mom_new.unsqueeze(-2)), dim=-2)
                    tau_st = torch.where(do_u, tau_new, tau_st)
                b_st = torch.where(do_b, b_step_p, b_st)
                u_st = torch.where(do_u, u_new, u_st)
                j_st = torch.where(do_u, j_new, j_st)

            c_cnt = u_st[:, :, -1:]
            has_r = c_cnt > 1e-12
            c_safe = c_cnt.clamp_min(1e-12)
            mu = u_st[:, :, :-1] / c_safe
            qt = q_safe[:, :, :, t, :] * inv_sqrt_d
            bq = torch.einsum("bhmd,bhgd->bhgm", b_st, qt)
            g_vec = (bq + lam_u * j_st.unsqueeze(2)) / c_safe.unsqueeze(2)
            g_v = g_vec[:, :, :, :-1]
            g_1 = g_vec[:, :, :, -1:]
            mu_e = mu.unsqueeze(2)
            r_hat = mu_e + s_y.squeeze(3) * (g_v - mu_e * g_1)
            l_rem = (
                torch.log(c_safe).unsqueeze(2).squeeze(-1)
                + b_z.squeeze(-1)
                + s_z.squeeze(-1) * g_1.squeeze(-1)
            )
            if use_cumulant:
                k_bar = b_st[:, :, -1, :] / c_safe
                sigma_k_sq = (tau_st / c_safe - (k_bar * k_bar).sum(dim=-1, keepdim=True)).clamp_min(0.0)
                q_scaled_sq = (qt * qt).sum(dim=-1)
                var_logit_iso = (sigma_k_sq / float(d_k)) * q_scaled_sq
                l_rem = l_rem + 0.5 * s_z2 * var_logit_iso
            r_hat_all[:, :, :, t, :] = torch.where(has_r.unsqueeze(2), r_hat, torch.zeros_like(r_hat))
            l_rem_all[:, :, :, t] = torch.where(has_r, l_rem, torch.full_like(l_rem, float("-inf")))
            has_rem_all[:, :, :, t] = has_r

        y_comb = _combine_branches(y_exact, log_ze, has_ze, r_hat_all, l_rem_all, has_rem_all)
        out = y_comb.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)
        return (out, (b_st, u_st, j_st, tau_st)) if use_cumulant else (out, (b_st, u_st, j_st))
