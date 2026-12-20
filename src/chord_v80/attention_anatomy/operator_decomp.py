# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 Dense Attention Operator Decomposition, Smooth-Tail Spectrum & Multi-Decoy Geometry (`#1396`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.counterfactuals import (
    _topk_remote_peak_component_gpu_v80,
    causal_design_d_smooth_state_gpu_v80,
)
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.jacobi import jacobi_eigh_f64


@dataclass(frozen=True)
class GqaAttnLayerRefV80:
    """Reference to one dense GQA attention block (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``)."""

    layer_idx: int
    layer: nn.Module
    self_attn: nn.Module
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float = 1_000_000.0
    q_norm: nn.Module | None = None
    k_norm: nn.Module | None = None


def _extract_rope_theta_v80(obj: Any, default: float = 1_000_000.0) -> float:
    """Extract `rope_theta` supporting Transformers 5.27+ `rope_parameters` dict (`N03`) and legacy attrs."""
    if obj is None:
        return default
    rp = getattr(obj, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        return float(rp["rope_theta"])
    rs = getattr(obj, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_theta") is not None:
        return float(rs["rope_theta"])
    val = getattr(obj, "rope_theta", None)
    return float(val) if val is not None else default


def discover_gqa_attention_layers_v80(model: nn.Module) -> list[GqaAttnLayerRefV80]:
    """Discover all dense GQA attention blocks in decoder layer order (`Qwen2.5` / `Llama`)."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None or not isinstance(layers, (nn.ModuleList, list, tuple)):
        raise ValueError("Model does not expose a decoder `layers` ModuleList")
    cfg = getattr(model, "config", None)
    cfg_hq = getattr(cfg, "num_attention_heads", None)
    cfg_hkv = getattr(cfg, "num_key_value_heads", None)
    cfg_hd = getattr(cfg, "head_dim", None)
    cfg_theta = _extract_rope_theta_v80(cfg, 1_000_000.0)

    found: list[GqaAttnLayerRefV80] = []
    for idx, layer in enumerate(layers):
        sa = getattr(layer, "self_attn", None)
        if sa is None:
            continue
        qp, kp, vp, op = (getattr(sa, n, None) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        if not all(isinstance(p, nn.Linear) for p in (qp, kp, vp, op)):
            continue
        hq = int(getattr(sa, "num_heads", cfg_hq or 0))
        hkv = int(getattr(sa, "num_key_value_heads", cfg_hkv or hq))
        hd = int(getattr(sa, "head_dim", cfg_hd or (int(qp.out_features) // max(1, hq))))
        if hq <= 0 or hkv <= 0 or hd <= 0 or int(qp.out_features) != hq * hd or int(kp.out_features) != hkv * hd:
            continue
        theta = _extract_rope_theta_v80(sa, cfg_theta)
        found.append(
            GqaAttnLayerRefV80(
                layer_idx=idx, layer=layer, self_attn=sa,
                q_proj=qp, k_proj=kp, v_proj=vp, o_proj=op,
                num_q_heads=hq, num_kv_heads=hkv, head_dim=hd,
                rope_theta=theta, q_norm=getattr(sa, "q_norm", None), k_norm=getattr(sa, "k_norm", None),
            )
        )
    if not found:
        raise ValueError("No dense GQA self_attn blocks (q_proj/k_proj/v_proj/o_proj) found in model")
    return found


def build_rope_cos_sin_v80(
    seq_len: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    rope_theta: float = 1_000_000.0,
) -> tuple[Tensor, Tensor]:
    """Build standard Neox/Qwen2.5 half-split RoPE `(cos, sin)` tables `[1, 1, T, D]` on device."""
    half = head_dim // 2
    idx = torch.arange(0, half, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (float(rope_theta) ** (2.0 * idx / float(head_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :].to(dtype), emb.sin()[None, None, :, :].to(dtype)


def apply_rotary_half_v80(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply standard half-split RoPE ``x * cos + rotate_half(x) * sin`` on ``[B, H, T, D]``."""
    half = int(x.size(-1)) // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    c = cos.unsqueeze(1) if cos.ndim == 3 else cos
    s = sin.unsqueeze(1) if sin.ndim == 3 else sin
    return (x * c.to(dtype=x.dtype, device=x.device)) + (rot * s.to(dtype=x.dtype, device=x.device))


@torch.no_grad()
def compute_topk_remote_mass_tiled_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    lse_all: Tensor,    # [B, H_q, T]
    *,
    sink_len: int = 4,
    local_window: int = 64,
    ks: Sequence[int] = (1, 4, 8, 16, 32),
    q_block: int = 64,
) -> tuple[dict[int, Tensor], Tensor]:
    """Streamed `q_block` tiled remote `TopK` mass with smallest-index tie-break (`B02`, ZERO `[B,H,T,T]`!)."""
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_sorted = sorted({int(v) for v in ks if int(v) >= 1})
    if not k_sorted:
        raise ValueError("ks must contain at least one positive integer")
    k_max = k_sorted[-1]
    k_cap = min(k_max, max(1, t_len - 1)) if t_len > 1 else 1
    k_exp = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k

    topk_mass = {kv: torch.zeros((b_sz, h_q, t_len), device=dev, dtype=acc_dt) for kv in k_sorted}
    top_idx_out = torch.full((b_sz, h_q, t_len, k_cap), -1, device=dev, dtype=torch.int64)
    neg_inf = -1.0e30
    qb_step = min(int(q_block), max(1, t_len - 1)) if t_len > 1 else 1

    for q0 in range(0, t_len, qb_step):
        q1 = min(t_len, q0 + qb_step)
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_start = (q_pos - local_window + 1).clamp_min(sink_len)
        q_blk = q[:, :, q0:q1, :].to(acc_dt)
        k_blk = k_exp[:, :, :q1, :].to(acc_dt)
        k_pos = torch.arange(0, q1, device=dev, dtype=torch.int64)
        sc = torch.matmul(q_blk, k_blk.transpose(-1, -2)) * scale_f
        rem_2d = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] >= sink_len)
        rem_2d = rem_2d & (k_pos[None, :] < loc_start[:, None])
        sc_rem = torch.where(rem_2d[None, None, :, :], sc, torch.full_like(sc, neg_inf))
        k_eff = min(k_cap, q1)
        # Stable descending argsort guarantees deterministic smallest-index tie-breaking matching Triton kernel (`B02`)!
        idxs = torch.argsort(sc_rem, dim=-1, descending=True, stable=True)[..., :k_eff]
        vals = torch.gather(sc_rem, -1, idxs)
        valid = vals > (-1.0e29)
        p_raw = torch.exp(
            (vals.to(torch.float64) - lse_all[:, :, q0:q1].to(torch.float64).unsqueeze(-1)).clamp_max(0.0)
        ).to(acc_dt)
        probs = torch.where(valid, p_raw, torch.zeros_like(vals))
        csum = torch.cumsum(probs, dim=-1)
        for kv in k_sorted:
            topk_mass[kv][:, :, q0:q1] = csum[..., min(kv, k_eff) - 1]
        top_idx_out[:, :, q0:q1, :k_eff] = torch.where(valid, idxs, torch.full_like(idxs, -1))
    return topk_mass, top_idx_out


def _gram_effective_ranks_f64_v80(
    gram: Tensor, idx_ar: Tensor, d_h: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact Ozaki FP64 `jacobi_eigh_f64` effective ranks returning device `ok` flag for batched sync (`B04`/`B15`)."""
    g_sym = 0.5 * (gram + gram.t())
    evals, _, ok, _, _ = jacobi_eigh_f64(g_sym)
    pos = evals.clamp_min(0.0)
    tot = pos.sum()
    is_zero = tot <= 1e-24
    p = pos / tot.clamp_min(1e-30)
    csum = torch.cumsum(p, dim=0)
    d_full = torch.full_like(idx_ar, float(d_h))
    z0 = torch.zeros((), device=gram.device, dtype=torch.float64)
    r90 = torch.where(is_zero, z0, torch.where(csum >= 0.90, idx_ar, d_full).min())
    r95 = torch.where(is_zero, z0, torch.where(csum >= 0.95, idx_ar, d_full).min())
    r99 = torch.where(is_zero, z0, torch.where(csum >= 0.99, idx_ar, d_full).min())
    ent = (-(p * torch.log(p.clamp_min(1e-30))).sum()).clamp_min(0.0)
    s_rank = torch.where(is_zero, z0, torch.exp(ent))
    return r90, r95, r99, s_rank, ok.to(device=gram.device, dtype=torch.bool)


@torch.no_grad()
def compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
    o_smooth: Tensor,   # [B, H_q, T, D]
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    v: Tensor,          # [B, H_kv, T, D]
    *,
    m_smooth: Tensor | None = None,
    lse_all: Tensor | None = None,
    sink_len: int = 4,
    local_window: int = 64,
    tau_peak: float = 0.01,
    query_peak_indices: Tensor | None = None,
    ranks: Sequence[int] = (1, 2, 3),
    return_dp1_norm: bool = False,
) -> Any:
    """Ozaki FP64 Gram effective ranks (output + KV outer-product, `B04`) + strictly causal Design-D fit (`B05`)."""
    _b, h_q, t_len, d_h = (int(o_smooth.size(0)), int(o_smooth.size(1)), int(o_smooth.size(2)), int(o_smooth.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = o_smooth.device
    o_f64 = o_smooth.to(torch.float64)
    k_exp = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float64)
    v_exp = (v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v).to(torch.float64)

    rank90, rank95, rank99, spec_ent_rank = (torch.zeros((h_q,), device=dev, dtype=torch.float64) for _ in range(4))
    kv_r90, kv_r95, kv_r99, kv_srank = (torch.zeros((h_q,), device=dev, dtype=torch.float64) for _ in range(4))
    idx_ar = torch.arange(1, d_h + 1, device=dev, dtype=torch.float64)
    rem_k_mask = (torch.arange(t_len, device=dev, dtype=torch.int64) >= sink_len).to(torch.float64)[None, :, None]

    all_ok = torch.ones((), device=dev, dtype=torch.bool)
    for h in range(h_q):
        oh = o_f64[:, h, :, :].reshape(-1, d_h)
        r90, r95, r99, sr, ok_o = _gram_effective_ranks_f64_v80(torch.matmul(oh.t(), oh), idx_ar, d_h)
        rank90[h], rank95[h], rank99[h], spec_ent_rank[h] = r90, r95, r99, sr

        # KV outer-product state spectrum S_KV = (1/T) sum_{j>=S} k_j v_j^T (`B04`)
        kh = (k_exp[:, h, :, :] * rem_k_mask).reshape(-1, d_h)
        vh = (v_exp[:, h, :, :] * rem_k_mask).reshape(-1, d_h)
        s_kv = torch.matmul(kh.t(), vh) / max(1.0, float(kh.size(0)))
        kr90, kr95, kr99, ksr, ok_k = _gram_effective_ranks_f64_v80(torch.matmul(s_kv.t(), s_kv), idx_ar, d_h)
        kv_r90[h], kv_r95[h], kv_r99[h], kv_srank[h] = kr90, kr95, kr99, ksr
        all_ok = all_ok & ok_o & ok_k
    if not _is_fake_mode_active() and not bool(all_ok.item()):
        raise RuntimeError("jacobi_eigh_f64 failed on smooth-tail output or KV-state Gram")

    # Strictly causal Rank-P WY/DeltaProduct Design-D residual on I_smooth (ZERO future-token leakage, `B05`!)
    o_norm = o_f64.square().sum(dim=(0, 2, 3)).sqrt().clamp_min(1e-12)
    ms_w = (
        torch.ones((int(o_smooth.size(0)), h_q, t_len), device=dev, dtype=torch.float64)
        if m_smooth is None
        else m_smooth.to(torch.float64)
    )
    out: dict[str, Tensor] = {
        "rank90": rank90, "rank95": rank95, "rank99": rank99, "spectral_entropy_rank": spec_ent_rank,
        "kv_state_rank90": kv_r90, "kv_state_rank95": kv_r95, "kv_state_rank99": kv_r99,
        "kv_state_spectral_entropy_rank": kv_srank,
    }
    dp1_norm: Tensor | None = None
    for p_rank in ranks:
        pr = int(p_rank)
        dp = causal_design_d_smooth_state_gpu_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, rank_p=pr,
            lse_all=lse_all, tau_peak=tau_peak, query_peak_indices=query_peak_indices,
        )
        if pr == 1:
            dp1_norm = dp["dp_state_norm_causal"]
        pred = ms_w.unsqueeze(-1) * dp["r_hat"].to(torch.float64)
        res_n = (o_f64 - pred).square().sum(dim=(0, 2, 3)).sqrt()
        out[f"dp_rank{pr}_rel_l2"] = res_n / o_norm
    return (out, dp1_norm) if return_dp1_norm else out


@torch.no_grad()
def compute_addressing_factorization_gpu_v80(
    q: Tensor,          # [B, H_q, T, D]
    k: Tensor,          # [B, H_kv, T, D]
    input_ids: Tensor,  # [B, T]
    idx1_rem: Tensor,   # [B, H_q, T]
    s1_rem: Tensor,     # [B, H_q, T]
    *,
    embed_weight: Tensor | None = None,  # optional [V, D_model] for embedding-cosine content match (`B03`)
) -> dict[str, Tensor]:
    """Quantify Position/RoPE-pairs vs Content-Match (token+embed) vs Induction (n=1,2,3) purely on GPU (`B03`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    valid = idx1_rem >= 0
    safe_idx = idx1_rem.clamp(min=0, max=max(0, t_len - 1))
    t_pos = torch.arange(t_len, device=dev, dtype=torch.int64)[None, None, :]
    vf = valid.to(torch.float64)
    v_cnt = vf.sum(dim=(0, 2)).clamp_min(1.0)

    dist_log = torch.log1p((t_pos - safe_idx).clamp_min(0).to(torch.float64))
    s64 = torch.where(valid, s1_rem.to(torch.float64), torch.zeros_like(vf))
    mx = (dist_log * vf).sum(dim=(0, 2), keepdim=True) / v_cnt[None, :, None]
    my = (s64 * vf).sum(dim=(0, 2), keepdim=True) / v_cnt[None, :, None]
    dx, dy = (dist_log - mx) * vf, (s64 - my) * vf
    cov = (dx * dy).sum(dim=(0, 2))
    vx = (dx * dx).sum(dim=(0, 2)).clamp_min(1e-18)
    vy = (dy * dy).sum(dim=(0, 2)).clamp_min(1e-18)
    pos_r2 = ((cov * cov) / (vx * vy)).clamp(0.0, 1.0)

    # B03 FIX: Qwen2/Neox half-split RoPE pairs coordinate i with i + D/2 at frequency theta^(-2i/D)!
    k_exp = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
    k_sel = torch.gather(k_exp, 2, safe_idx.unsqueeze(-1).expand(-1, -1, -1, d_h))
    prod = q.to(torch.float64) * k_sel.to(torch.float64)
    half = d_h // 2
    pair_abs = (prod[..., :half] + prod[..., half:]).abs()  # [B, H_q, T, D/2] frequency-ordered pairs!
    q_half = max(1, half // 2)
    hi_freq = pair_abs[..., :q_half].sum(dim=-1)
    lo_freq = pair_abs[..., q_half:].sum(dim=-1)
    hi_rat = hi_freq / (hi_freq + lo_freq).clamp_min(1e-12)
    rope_hi_share = torch.where(valid, hi_rat, torch.zeros_like(vf)).sum(dim=(0, 2)) / v_cnt

    ids_exp = input_ids[:, None, :].expand(b_sz, h_q, t_len)
    x_j = torch.gather(ids_exp, 2, safe_idx)
    content_rate = (valid & (x_j == ids_exp)).to(torch.float64).sum(dim=(0, 2)) / v_cnt

    if embed_weight is not None:
        # B16 FIX: Look up ONLY [B, T] tokens in native dtype, cast [B, T, D_m] (<60 MB at 7B!), and tile query gather!
        e_seq = F.embedding(input_ids.to(embed_weight.device), embed_weight).to(device=dev, dtype=torch.float32)
        e_u = e_seq / e_seq.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        emb_cos_acc = torch.zeros((h_q,), device=dev, dtype=torch.float64)
        t_step = min(64, max(1, t_len - 1)) if t_len > 1 else 1
        b_ar = torch.arange(b_sz, device=dev, dtype=torch.int64)[:, None, None]
        for t0 in range(0, t_len, t_step):
            t1 = min(t_len, t0 + t_step)
            e_j_blk = e_u[b_ar, safe_idx[:, :, t0:t1]]  # [B, H_q, tb, D_m] (<26 MB at 7B!)
            cos_blk = (e_u[:, None, t0:t1, :] * e_j_blk).sum(dim=-1).to(torch.float64)
            emb_cos_acc += torch.where(valid[:, :, t0:t1], cos_blk, torch.zeros_like(cos_blk)).sum(dim=(0, 2))
        content_emb_cos = emb_cos_acc / v_cnt
    else:
        content_emb_cos = torch.zeros((h_q,), device=dev, dtype=torch.float64)

    # Induction prefix-match n=1, n=2, and n=3 (`B03`)
    x_jm1 = torch.gather(ids_exp, 2, (safe_idx - 1).clamp_min(0))
    ind1 = valid & (idx1_rem >= 1) & (x_jm1 == ids_exp)
    x_jm2 = torch.gather(ids_exp, 2, (safe_idx - 2).clamp_min(0))
    x_tm1 = torch.gather(ids_exp, 2, (t_pos - 1).clamp_min(0).expand(b_sz, h_q, t_len))
    ind2 = ind1 & (idx1_rem >= 2) & (t_pos >= 1) & (x_jm2 == x_tm1)
    x_jm3 = torch.gather(ids_exp, 2, (safe_idx - 3).clamp_min(0))
    x_tm2 = torch.gather(ids_exp, 2, (t_pos - 2).clamp_min(0).expand(b_sz, h_q, t_len))
    ind3 = ind2 & (idx1_rem >= 3) & (t_pos >= 2) & (x_jm3 == x_tm2)

    return {
        "pos_dist_r2": pos_r2,
        "rope_high_freq_share": rope_hi_share,
        "content_exact_match_rate": content_rate,
        "content_embed_cos_mean": content_emb_cos,
        "induction_n1_rate": ind1.to(torch.float64).sum(dim=(0, 2)) / v_cnt,
        "induction_n2_rate": ind2.to(torch.float64).sum(dim=(0, 2)) / v_cnt,
        "induction_n3_rate": ind3.to(torch.float64).sum(dim=(0, 2)) / v_cnt,
    }


@torch.no_grad()
def compute_multidecoy_geometry_gpu_v80(
    q: Tensor,              # [B, H_q, T, D]
    k: Tensor,              # [B, H_kv, T, D]
    lse_all: Tensor,        # [B, H_q, T]
    *,
    query_pos: int,
    needle_pos: int,
    decoy_positions: Tensor | Sequence[int],
    page_size: int = 16,
) -> dict[str, Tensor]:
    """Measure needle vs ALL decoys mass, background mass, full decoy-page box slack & key cosine on GPU (`B03`)."""
    _b, h_q, t_len, d_h = (int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3)))
    g_rep = h_q // int(k.size(1))
    dev = q.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    k_exp = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k

    _ = lse_all  # signature retained; compute exact single-row FP64 LSE over [0..query_pos] so p_needle+p_dec <= 1.0!
    q_vec = q[:, :, query_pos, :].to(torch.float64)
    m64 = torch.full((_b, h_q), -1.0e300, device=dev, dtype=torch.float64)
    l64 = torch.zeros((_b, h_q), device=dev, dtype=torch.float64)
    q_end = min(t_len, int(query_pos) + 1)
    for k0 in range(0, q_end, 512):
        k_blk = k_exp[:, :, k0 : min(q_end, k0 + 512), :].to(torch.float64)
        sc_b = (q_vec.unsqueeze(2) * k_blk).sum(dim=-1) * scale_f
        nm = torch.maximum(m64, sc_b.max(dim=-1).values)
        l64 = l64 * torch.exp((m64 - nm).clamp_max(0.0)) + torch.exp((sc_b - nm.unsqueeze(-1)).clamp_max(0.0)).sum(
            dim=-1
        )
        m64 = nm
    lse_q = m64 + torch.log(l64.clamp_min(1e-300))
    needle_valid = 0 <= int(needle_pos) < q_end
    n_safe = max(0, min(int(needle_pos), max(0, q_end - 1)))
    k_needle = k_exp[:, :, n_safe, :].to(torch.float64)
    s_needle = (q_vec * k_needle).sum(dim=-1) * scale_f
    p_needle = torch.exp((s_needle - lse_q).clamp_max(0.0)) if needle_valid else torch.zeros_like(lse_q)

    p0 = (n_safe // page_size) * page_size
    p1 = min(q_end, p0 + page_size)
    k_page = k_exp[:, :, p0:p1, :].to(torch.float64)
    kn_min, kn_max = k_page.min(dim=2).values, k_page.max(dim=2).values
    ub_box_needle = torch.maximum(q_vec * kn_min, q_vec * kn_max).sum(dim=-1) * scale_f
    true_max_needle = (q_vec.unsqueeze(2) * k_page).sum(dim=-1).max(dim=2).values * scale_f
    needle_box_slack = (ub_box_needle - true_max_needle).clamp_min(0.0) if needle_valid else torch.zeros_like(lse_q)

    if isinstance(decoy_positions, Tensor):
        d_idx = decoy_positions.to(device=dev, dtype=torch.int64).reshape(-1)
        has_dec = int(d_idx.numel()) > 0
    else:
        d_pos_list = [int(p) for p in decoy_positions if 0 <= int(p) < q_end]
        has_dec = len(d_pos_list) > 0
        if has_dec:
            d_idx = (
                torch.arange(len(d_pos_list), device=dev, dtype=torch.int64).clamp_max(max(0, q_end - 1))
                if _is_fake_mode_active()
                else torch.tensor(d_pos_list, device=dev, dtype=torch.int64)
            )
        else:
            d_idx = torch.empty((0,), device=dev, dtype=torch.int64)

    if has_dec:
        d_valid = (d_idx >= 0) & (d_idx < q_end)
        d_safe = d_idx.clamp(0, max(0, q_end - 1))
        dv_bh = d_valid.view(1, 1, -1)
        dv_cnt = d_valid.to(torch.float64).sum().clamp_min(1.0)
        has_any_d = d_valid.any()
        k_dec = k_exp.index_select(2, d_safe).to(torch.float64)
        s_dec = (q_vec.unsqueeze(2) * k_dec).sum(dim=-1) * scale_f
        p_dec = torch.where(dv_bh, torch.exp((s_dec - lse_q.unsqueeze(-1)).clamp_max(0.0)), torch.zeros_like(s_dec))
        p_dec_sum = p_dec.sum(dim=-1)
        s_dec_m = torch.where(dv_bh, s_dec, torch.full_like(s_dec, -1.0e30))
        margin_vs_decoy = torch.where(has_any_d, s_needle - s_dec_m.max(dim=-1).values, torch.zeros_like(s_needle))
        kn_u = k_needle / k_needle.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        kd_u = k_dec / k_dec.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        cos_nd = (kn_u.unsqueeze(2) * kd_u).sum(dim=-1)
        cos_mean = torch.where(dv_bh, cos_nd, torch.zeros_like(cos_nd)).sum(dim=-1) / dv_cnt
        cos_max = torch.where(
            has_any_d,
            torch.where(dv_bh, cos_nd, torch.full_like(cos_nd, -2.0)).max(dim=-1).values,
            torch.zeros_like(p_needle),
        )

        # Vectorized 16-token box-envelope slack across ALL causal decoy pages (zero Python loop over decoys!)
        n_dec = int(d_safe.numel())
        dp_starts = (d_safe // page_size) * page_size  # [N_dec]
        offs = torch.arange(page_size, device=dev, dtype=torch.int64)[None, :]  # [1, P]
        pg_pos = dp_starts[:, None] + offs  # [N_dec, P]
        pg_valid = (pg_pos < q_end) & d_valid[:, None]
        pg_safe = pg_pos.clamp(0, max(0, q_end - 1))
        kd_all = k_exp.index_select(2, pg_safe.reshape(-1)).to(torch.float64).reshape(
            int(q.size(0)), h_q, n_dec, page_size, d_h
        )
        m_pg = pg_valid[None, None, :, :, None]
        kd_min = torch.where(m_pg, kd_all, torch.full_like(kd_all, 1.0e30)).min(dim=3).values
        kd_max = torch.where(m_pg, kd_all, torch.full_like(kd_all, -1.0e30)).max(dim=3).values
        ub_d = torch.maximum(q_vec.unsqueeze(2) * kd_min, q_vec.unsqueeze(2) * kd_max).sum(dim=-1) * scale_f
        sc_d = (q_vec.unsqueeze(2).unsqueeze(3) * kd_all).sum(dim=-1) * scale_f
        tmax_d = torch.where(pg_valid[None, None, :, :], sc_d, torch.full_like(sc_d, -1.0e30)).max(dim=3).values
        slacks_d = torch.where(dv_bh, (ub_d - tmax_d).clamp_min(0.0), torch.zeros_like(ub_d))
        dec_slack_mean = slacks_d.sum(dim=-1) / dv_cnt
        dec_slack_min = torch.where(
            has_any_d,
            torch.where(dv_bh, slacks_d, torch.full_like(slacks_d, 1.0e30)).min(dim=-1).values,
            torch.zeros_like(p_needle),
        )
        dec_slack_max = torch.where(has_any_d, slacks_d.max(dim=-1).values, torch.zeros_like(p_needle))
    else:
        z_bh = torch.zeros_like(p_needle)
        p_dec_sum = margin_vs_decoy = cos_mean = cos_max = dec_slack_mean = dec_slack_min = dec_slack_max = z_bh

    bg_mass = (1.0 - p_needle - p_dec_sum).clamp_min(0.0)
    return {
        "needle_mass": p_needle.mean(dim=0),
        "decoy_total_mass": p_dec_sum.mean(dim=0),
        "background_mass": bg_mass.mean(dim=0),
        "needle_minus_max_decoy_score": margin_vs_decoy.mean(dim=0),
        "needle_page_box_slack": needle_box_slack.mean(dim=0),
        "decoy_page_box_slack": dec_slack_mean.mean(dim=0),
        "decoy_page_box_slack_min": dec_slack_min.mean(dim=0),
        "decoy_page_box_slack_max": dec_slack_max.mean(dim=0),
        "needle_decoy_key_cos_mean": cos_mean.mean(dim=0),
        "needle_decoy_key_cos_max": cos_max.mean(dim=0),
    }


@torch.no_grad()
def analyze_layer_stage1_gpu_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    input_ids: Tensor,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    tau_peak: float = 0.01,
    ks: Sequence[int] = (1, 4, 8, 16, 32),
    ranks: Sequence[int] = (1, 2, 3),
    embed_weight: Tensor | None = None,
    use_cuda_graph: bool = True,
) -> dict[str, Any]:
    """Run complete Stage 1 4-way decomposition, KV-group aggregates, smooth spectrum & addressing on one layer."""
    anat = attn_anatomy_4way_tiled_v80(
        q, k, v, sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, use_cuda_graph=use_cuda_graph
    )
    o_s, o_l, o_p, o_m = anat["o_sink"], anat["o_loc"], anat["o_peak"], anat["o_smooth"]
    o_tot_n = (o_s + o_l + o_p + o_m).square().sum(dim=-1).sqrt().clamp_min(1e-12)
    mass_cons_err = (anat["m_sink"] + anat["m_loc"] + anat["m_peak"] + anat["m_smooth"] - 1.0).abs().max()

    comps = {"sink": o_s, "loc": o_l, "peak": o_p, "smooth": o_m}
    out_energy = {name: (oc.square().sum(dim=-1).sqrt() / o_tot_n).mean(dim=(0, 2)) for name, oc in comps.items()}
    v_norms = v.to(torch.float64).square().sum(dim=-1).sqrt()
    s_eff = max(1, min(sink_len, int(v.size(2))))
    sink_v_ratio = v_norms[:, :, :s_eff].mean(dim=(0, 2)) / v_norms.mean(dim=(0, 2)).clamp_min(1e-12)

    pair_cos: dict[str, Tensor] = {}
    c_names = ("sink", "loc", "peak", "smooth")
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = comps[c_names[i]], comps[c_names[j]]
            na, nb = a.square().sum(dim=-1).sqrt().clamp_min(1e-12), b.square().sum(dim=-1).sqrt().clamp_min(1e-12)
            pair_cos[f"{c_names[i]}_{c_names[j]}"] = ((a * b).sum(dim=-1) / (na * nb)).mean(dim=(0, 2))

    ks_req = sorted({int(v) for v in ks if int(v) >= 1})
    if not ks_req:
        raise ValueError("ks must contain at least one positive integer")
    ks_all = sorted({*ks_req, 8})
    topk_all, top_idx_all = compute_topk_remote_mass_tiled_v80(
        q, k, anat["lse_all"], sink_len=sink_len, local_window=local_window, ks=ks_all
    )
    m_peak8 = topk_all[8]
    top_idx_8 = top_idx_all[..., : min(8, int(top_idx_all.size(-1)))]
    topk_mass = {kv: topk_all[kv] for kv in ks_req}
    top_idx = top_idx_all[..., : min(ks_req[-1], int(top_idx_all.size(-1)))]

    # B03: Exact remote top-2 score margin s_(1) - s_(2) via O(B*H*T*D) gather (ZERO matmul, ZERO [B,H,T,T]!)
    t_len_i, d_h_i = int(q.size(2)), int(q.size(3))
    g_rep = int(q.size(1)) // int(k.size(1))
    k_exp = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
    if int(top_idx_all.size(-1)) >= 2:
        i1, i2 = top_idx_all[..., 0], top_idx_all[..., 1]
        valid_12 = (i1 >= 0) & (i2 >= 0)
        k1 = torch.gather(k_exp, 2, i1.clamp(0, max(0, t_len_i - 1)).unsqueeze(-1).expand(-1, -1, -1, d_h_i))
        k2 = torch.gather(k_exp, 2, i2.clamp(0, max(0, t_len_i - 1)).unsqueeze(-1).expand(-1, -1, -1, d_h_i))
        dk = k1.to(torch.float64) - k2.to(torch.float64)
        d_sc = (q.to(torch.float64) * dk).sum(dim=-1) / math.sqrt(float(d_h_i))
        rem_top2_margin = torch.where(valid_12, d_sc.clamp_min(0.0), torch.zeros_like(d_sc))
    else:
        valid_12 = torch.zeros_like(anat["m_peak"], dtype=torch.bool)
        rem_top2_margin = torch.zeros_like(anat["m_peak"], dtype=torch.float64)

    # Unified exact top-8 smooth-tail complement (o_sm8, m_sm8) matching Stage 3a & 3c (`B05`/`B10`)!
    m_pk8_c, o_pk8_c, _ = _topk_remote_peak_component_gpu_v80(
        q, k, v, anat["lse_all"], sink_len=sink_len, local_window=local_window, peak_k=8
    )
    o_sm8 = (o_p + o_m) - o_pk8_c.to(o_m.dtype)
    m_sm8 = (anat["m_peak"] + anat["m_smooth"] - m_pk8_c.to(anat["m_smooth"].dtype)).clamp_min(0.0)
    spec, dp1_norm = compute_smooth_tail_spectrum_and_dp_fit_gpu_v80(
        o_sm8, q, k, v, m_smooth=m_sm8, lse_all=anat["lse_all"],
        sink_len=sink_len, local_window=local_window, tau_peak=tau_peak,
        query_peak_indices=top_idx_8, ranks=ranks, return_dp1_norm=True,
    )
    addr = compute_addressing_factorization_gpu_v80(
        q, k, input_ids, anat["idx1_rem"], anat["s1_rem"], embed_weight=embed_weight
    )
    # KV-group aggregated mass means [H_kv] (`B03`)
    h_kv = int(k.size(1))
    kv_group_mass = {
        nm: anat[f"m_{nm}"].to(torch.float64).mean(dim=(0, 2)).reshape(h_kv, g_rep).mean(dim=1)
        for nm in ("sink", "loc", "peak", "smooth")
    }
    return {
        "anatomy_tensors": anat,
        "mass_conservation_max_err": mass_cons_err,
        "output_energy_ratio": out_energy,
        "sink_value_norm_ratio": sink_v_ratio,
        "pairwise_output_cos": pair_cos,
        "topk_remote_mass": topk_mass,
        "topk_remote_indices": top_idx,
        "m_peak8": m_peak8,
        "remote_top2_margin": rem_top2_margin,
        "remote_top2_valid": valid_12,
        "smooth_spectrum": spec,
        "dp1_state_norm": dp1_norm,
        "addressing": addr,
        "kv_group_mass_mean": kv_group_mass,
    }
