# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strictly causal bounded O(1) archive attention and intra-layer KV-group split dispatcher (§1.3, §2.13)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.design_d import (
    DesignDRankPParamsV80,
    design_d_rank_p_attention_v80,
    make_default_design_d_params_v80,
)
from chord_v80.dense_to_hybrid.ledgers import GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.triton_archive import (
    can_use_triton_adaptive_bounded_v80,
    triton_adaptive_bounded_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    _import_sibling_module,
    _no_autocast_ctx,
    _validate_int_strict,
    compute_doc_starts_device_v80,
)


def adaptive_bounded_archive_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    *,
    archive_capacity: int = 1024,
    window_size: int = 256,
    sink_tokens: int = 4,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
) -> Tensor:
    """Strictly causal bounded ``O(1)``-cache retrieval archive (``adaptive_bounded`` §2.1, §2.13, ``#666`` pure).

    Maintains a strictly causal streaming archive of fixed capacity ``archive_capacity`` per KV group:
    ``w_eff = min(window_size, cap)`` recent exact tokens, ``s_eff = min(sink_tokens, cap - w_eff)`` exact
    document sinks, and ``rem_cap = max(0, cap - w_eff - s_eff)`` causal evicted-remote archive slots.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected 4D [B, T, H, D] q, k, v tensors")
    bsz, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if (
        int(k.size(0)) != bsz
        or int(k.size(1)) != t_len
        or int(v.size(0)) != bsz
        or int(v.size(1)) != t_len
        or h_q % h_kv != 0
        or int(v.size(2)) != h_kv
        or int(k.size(3)) != d_k
        or int(v.size(3)) != d_k
        or k.device != q.device
        or v.device != q.device
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError(
            "Head geometry mismatch (or seq/device/dtype mismatch) for adaptive_bounded_archive_attention_v80"
        )
    g_rep = h_q // h_kv
    dev = q.device
    orig_dt = q.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    inv_sqrt_d = 1.0 / math.sqrt(float(d_k))
    cap = _validate_int_strict(archive_capacity, "archive_capacity", min_val=1)
    w_sz = _validate_int_strict(window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    w_eff = min(w_sz, cap)
    s_eff = min(s_tok, max(0, cap - w_eff))
    rem_cap = max(0, cap - w_eff - s_eff)

    if t_len == 0:
        return torch.empty((bsz, 0, h_q, d_k), device=dev, dtype=orig_dt)
    if key_valid_mask is not None and (tuple(key_valid_mask.shape) != (bsz, t_len) or key_valid_mask.device != dev):
        raise ValueError(f"key_valid_mask shape/device mismatch: {tuple(key_valid_mask.shape)} vs ({bsz}, {t_len})")
    qt_v = _validate_int_strict(query_tile, "query_tile", min_val=1)

    with _no_autocast_ctx(dev):
        seg_start = compute_doc_starts_device_v80(bsz, t_len, dev, doc_ids)
        q_w = q.transpose(1, 2).contiguous().to(dtype=work_dt).view(bsz, h_kv, g_rep, t_len, d_k)
        k_w = k.transpose(1, 2).contiguous().to(dtype=work_dt)
        v_w = v.transpose(1, 2).contiguous().to(dtype=work_dt)

        q_safe = torch.where(torch.isfinite(q_w), q_w, torch.zeros_like(q_w))
        k_fin = torch.isfinite(k_w).all(dim=-1) & torch.isfinite(v_w).all(dim=-1)
        if key_valid_mask is not None:
            k_fin = k_fin & key_valid_mask.to(dtype=torch.bool).unsqueeze(1)
        k_safe = torch.where(k_fin.unsqueeze(-1), k_w, torch.zeros_like(k_w))
        v_safe = torch.where(k_fin.unsqueeze(-1), v_w, torch.zeros_like(v_w))

        # Exact mathematical fast-path: when T <= archive_capacity, no valid evicted key can ever be dropped.
        # Tiled exact causal softmax guarantees 0 [B,H,T,T] allocs + bit-exact NaN/odd-D/doc_ids parity (`B06`).
        if t_len <= cap:
            q_tile_eff = min(qt_v, max(1, t_len - 1)) if t_len > 1 else 1
            k_tile_eff = min(max(64, qt_v), max(1, t_len - 1)) if t_len > 1 else 1
            out_ex = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)
            for q0 in range(0, t_len, q_tile_eff):
                q1 = min(t_len, q0 + q_tile_eff)
                ql = q1 - q0
                q_sub = q_safe[:, :, :, q0:q1, :] * inv_sqrt_d
                q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64).view(1, 1, 1, ql, 1)
                ss_q = seg_start[:, q0:q1].view(bsz, 1, 1, ql, 1)
                m_c = torch.full((bsz, h_kv, g_rep, ql, 1), float("-inf"), device=dev, dtype=work_dt)
                z_c = torch.zeros((bsz, h_kv, g_rep, ql, 1), device=dev, dtype=work_dt)
                o_c = torch.zeros((bsz, h_kv, g_rep, ql, d_k), device=dev, dtype=work_dt)
                for k0 in range(0, q1, k_tile_eff):
                    k1 = min(q1, k0 + k_tile_eff)
                    kl = k1 - k0
                    k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64).view(1, 1, 1, 1, kl)
                    vis = (k_pos >= ss_q) & (k_pos <= q_pos) & k_fin[:, :, k0:k1].view(bsz, h_kv, 1, 1, kl)
                    sc = torch.einsum("bhgqd,bhkd->bhgqk", q_sub, k_safe[:, :, k0:k1, :])
                    ok = vis & torch.isfinite(sc)
                    sc_n = torch.where(ok, sc, torch.full_like(sc, float("-inf")))
                    ha = ok.any(dim=-1, keepdim=True)
                    mb = sc_n.amax(dim=-1, keepdim=True)
                    has_cur = z_c > 0.0
                    m_new = torch.where(has_cur & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                    m_new_s = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                    ac = torch.where(has_cur, torch.exp(m_c - m_new_s), torch.zeros_like(m_c))
                    wt = torch.where(ok, torch.exp(sc_n - m_new_s), torch.zeros_like(sc))
                    z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                    o_c = ac * o_c + torch.einsum("bhgqk,bhkd->bhgqd", wt, v_safe[:, :, k0:k1, :])
                    m_c = m_new_s
                out_ex[:, :, :, q0:q1, :] = torch.where(z_c > 0.0, o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c))
            return out_ex.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)
        k_sal = torch.where(
            k_fin,
            (k_safe * k_safe).sum(dim=-1),
            torch.full((bsz, h_kv, t_len), float("-inf"), device=dev, dtype=work_dt),
        )

        is_new_doc = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
        if doc_ids is not None and t_len > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]

        if can_use_triton_adaptive_bounded_v80(q, rem_cap):
            out = triton_adaptive_bounded_v80(
                q_safe,
                k_safe,
                v_safe,
                k_fin,
                k_sal,
                seg_start,
                is_new_doc,
                w_eff=w_eff,
                s_eff=s_eff,
                rem_cap=rem_cap,
                inv_sqrt_d=inv_sqrt_d,
            )
            return out.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)

        arc_k = torch.zeros((bsz, h_kv, rem_cap, d_k), device=dev, dtype=work_dt)
        arc_v = torch.zeros((bsz, h_kv, rem_cap, d_k), device=dev, dtype=work_dt)
        arc_sal = torch.full((bsz, h_kv, rem_cap), float("-inf"), device=dev, dtype=work_dt)
        arc_valid = torch.zeros((bsz, h_kv, rem_cap), device=dev, dtype=torch.bool)
        slot_idx = torch.arange(rem_cap, device=dev, dtype=torch.int64).view(1, 1, rem_cap)
        w_ar = torch.arange(w_eff, device=dev, dtype=torch.int64).view(1, 1, w_eff)
        s_ar = torch.arange(s_eff, device=dev, dtype=torch.int64).view(1, 1, s_eff)

        out = torch.zeros((bsz, h_kv, g_rep, t_len, d_k), device=dev, dtype=work_dt)

        for t in range(t_len):
            if rem_cap > 0:
                rst = is_new_doc[:, t].view(bsz, 1, 1)
                rst_d = rst.unsqueeze(-1)
                arc_k = torch.where(rst_d, torch.zeros_like(arc_k), arc_k)
                arc_v = torch.where(rst_d, torch.zeros_like(arc_v), arc_v)
                arc_sal = torch.where(rst, torch.full_like(arc_sal, float("-inf")), arc_sal)
                arc_valid = torch.where(rst, torch.zeros_like(arc_valid), arc_valid)

                j_ev = t - w_eff
                if j_ev >= 0:
                    do_ev = (j_ev >= (seg_start[:, t] + s_eff)).view(bsz, 1) & k_fin[:, :, j_ev]
                    sal_j = k_sal[:, :, j_ev]
                    min_idx = arc_sal.argmin(dim=-1)
                    min_sal = arc_sal.gather(2, min_idx.unsqueeze(-1)).squeeze(-1)
                    min_occ = arc_valid.gather(2, min_idx.unsqueeze(-1)).squeeze(-1)
                    do_rep = do_ev & ((~min_occ) | (sal_j > min_sal))
                    slot_m = (slot_idx == min_idx.unsqueeze(-1)) & do_rep.unsqueeze(-1)
                    arc_k = torch.where(slot_m.unsqueeze(-1), k_safe[:, :, j_ev : j_ev + 1, :], arc_k)
                    arc_v = torch.where(slot_m.unsqueeze(-1), v_safe[:, :, j_ev : j_ev + 1, :], arc_v)
                    arc_sal = torch.where(slot_m, sal_j.unsqueeze(-1), arc_sal)
                    arc_valid = arc_valid | slot_m

            qt = q_safe[:, :, :, t, :]
            ss_t = seg_start[:, t].view(bsz, 1, 1)
            m_c = torch.full((bsz, h_kv, g_rep, 1), float("-inf"), device=dev, dtype=work_dt)
            z_c = torch.zeros((bsz, h_kv, g_rep, 1), device=dev, dtype=work_dt)
            o_c = torch.zeros((bsz, h_kv, g_rep, d_k), device=dev, dtype=work_dt)

            if w_eff > 0:
                lp = (t - w_eff + 1) + w_ar
                lv = (lp >= ss_t) & (lp <= t)
                ls = lp.clamp(min=0, max=t_len - 1).expand(bsz, h_kv, w_eff)
                kl = k_safe.gather(2, ls.unsqueeze(-1).expand(bsz, h_kv, w_eff, d_k))
                vl = v_safe.gather(2, ls.unsqueeze(-1).expand(bsz, h_kv, w_eff, d_k))
                kfl = k_fin.gather(2, ls)
                lv_g = (lv & kfl).unsqueeze(2).expand(bsz, h_kv, g_rep, w_eff)
                sc = torch.einsum("bhgd,bhwd->bhgw", qt, kl) * inv_sqrt_d
                lv_g = lv_g & torch.isfinite(sc)
                sc_n = torch.where(lv_g, sc, torch.full_like(sc, float("-inf")))
                ha = lv_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                mb_s = torch.where(ha & torch.isfinite(mb), mb, torch.zeros_like(mb))
                wt = torch.where(lv_g, torch.exp(sc_n - mb_s), torch.zeros_like(sc))
                m_c = torch.where(ha, mb_s, m_c)
                z_c = torch.where(ha, wt.sum(dim=-1, keepdim=True), z_c)
                o_c = torch.where(ha, torch.einsum("bhgw,bhwd->bhgd", wt, vl), o_c)

            if s_eff > 0:
                sp = ss_t + s_ar
                sv = (sp <= t) & ((t - sp) >= w_eff)
                ss_i = sp.clamp(min=0, max=t_len - 1).expand(bsz, h_kv, s_eff)
                ks = k_safe.gather(2, ss_i.unsqueeze(-1).expand(bsz, h_kv, s_eff, d_k))
                vs = v_safe.gather(2, ss_i.unsqueeze(-1).expand(bsz, h_kv, s_eff, d_k))
                kfs = k_fin.gather(2, ss_i)
                sv_g = (sv & kfs).unsqueeze(2).expand(bsz, h_kv, g_rep, s_eff)
                sc = torch.einsum("bhgd,bhsd->bhgs", qt, ks) * inv_sqrt_d
                sv_g = sv_g & torch.isfinite(sc)
                sc_n = torch.where(sv_g, sc, torch.full_like(sc, float("-inf")))
                ha = sv_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(sv_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgs,bhsd->bhgd", wt, vs)
                m_c = mn_s

            if rem_cap > 0:
                av_g = arc_valid.unsqueeze(2).expand(bsz, h_kv, g_rep, rem_cap)
                sc = torch.einsum("bhgd,bhcd->bhgc", qt, arc_k) * inv_sqrt_d
                av_g = av_g & torch.isfinite(sc)
                sc_n = torch.where(av_g, sc, torch.full_like(sc, float("-inf")))
                ha = av_g.any(dim=-1, keepdim=True)
                mb = sc_n.amax(dim=-1, keepdim=True)
                hc = z_c > 0.0
                mn = torch.where(hc & ha, torch.maximum(m_c, mb), torch.where(ha, mb, m_c))
                mn_s = torch.where(torch.isfinite(mn), mn, torch.zeros_like(mn))
                ac = torch.where(hc, torch.exp(m_c - mn_s), torch.zeros_like(m_c))
                wt = torch.where(av_g, torch.exp(sc_n - mn_s), torch.zeros_like(sc))
                z_c = ac * z_c + wt.sum(dim=-1, keepdim=True)
                o_c = ac * o_c + torch.einsum("bhgc,bhcd->bhgd", wt, arc_v)
                m_c = mn_s

            out[:, :, :, t, :] = torch.where(z_c > 0.0, o_c / z_c.clamp_min(1e-38), torch.zeros_like(o_c))

        return out.reshape(bsz, h_q, t_len, d_k).transpose(1, 2).contiguous().to(dtype=orig_dt)


def intra_layer_group_split_attention_v80(
    q: Tensor,  # [B, T, H_q, D]
    k: Tensor,  # [B, T, H_kv, D]
    v: Tensor,  # [B, T, H_kv, D]
    group_specs: Sequence[GroupRoutingSpecV80],
    *,
    design_d_params_per_group: Sequence[DesignDRankPParamsV80 | None] | None = None,
    doc_ids: Tensor | None = None,
    key_valid_mask: Tensor | None = None,
    query_tile: int = 64,
) -> Tensor:
    """Exact intra-layer KV-group split attention (``sum_head_split``, ``strict_split``, §1.3 & §2.13, ``#666`` pure).

    Each KV group ``g in [0, H_kv)`` executes its own exact operator (``exact``, ``static_dyadic``,
    ``adaptive_full``, ``adaptive_bounded``, or ``design_d`` at its exact ``(W_g, S_g, P_g)``).
    """
    _, t_len, h_q, d_k = int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))
    h_kv = int(k.size(2))
    if len(group_specs) != h_kv or h_q % h_kv != 0:
        raise ValueError(f"Expected {h_kv} group_specs (H_q={h_q}, H_kv={h_kv}), got {len(group_specs)}")
    g_rep = h_q // h_kv
    dev = q.device
    q_tile_eff = min(_validate_int_strict(query_tile, "query_tile", min_val=1), max(1, t_len - 1)) if t_len > 1 else 1

    # Homogeneous Design-D batching: launch ONE batched kernel across all H_kv groups (`#1288`).
    if h_kv > 1 and all(s.op_mode == "design_d" for s in group_specs):
        s0 = group_specs[0]
        if all(
            s.window_size == s0.window_size and s.sink_tokens == s0.sink_tokens and s.write_rank == s0.write_rank
            for s in group_specs
        ):
            p_list: list[DesignDRankPParamsV80] = []
            for g_idx, spec in enumerate(group_specs):
                pg = None if design_d_params_per_group is None else design_d_params_per_group[g_idx]
                if pg is None:
                    pg = make_default_design_d_params_v80(
                        1,
                        g_rep,
                        window_size=spec.window_size,
                        sink_tokens=spec.sink_tokens,
                        write_rank=spec.write_rank,
                        device=dev,
                        dtype=q.dtype,
                    )
                elif (
                    pg.window_size != spec.window_size
                    or pg.sink_tokens != spec.sink_tokens
                    or pg.write_rank != spec.write_rank
                ):
                    raise ValueError(
                        f"Group {g_idx} Design-D params (W={pg.window_size}, S={pg.sink_tokens}, P={pg.write_rank}) "
                        f"!= spec (W={spec.window_size}, S={spec.sink_tokens}, P={spec.write_rank})"
                    )
                p_list.append(pg)
            inc0 = bool(p_list[0].include_trace_cumulant)
            if all(bool(p.include_trace_cumulant) == inc0 and p.key_norm_eps == p_list[0].key_norm_eps for p in p_list):
                batched_p = DesignDRankPParamsV80(
                    window_size=s0.window_size,
                    sink_tokens=s0.sink_tokens,
                    write_rank=s0.write_rank,
                    decay_lambda=torch.cat([p.decay_lambda for p in p_list], dim=0),
                    beta0=torch.cat([p.beta0 for p in p_list], dim=0),
                    gamma_extra=torch.cat([p.gamma_extra for p in p_list], dim=0),
                    target_scale_extra=torch.cat([p.target_scale_extra for p in p_list], dim=0),
                    s_y=torch.cat([p.s_y for p in p_list], dim=0),
                    s_z=torch.cat([p.s_z for p in p_list], dim=0),
                    b_z=torch.cat([p.b_z for p in p_list], dim=0),
                    key_norm_eps=p_list[0].key_norm_eps,
                    s_z2=(
                        torch.cat(
                            [
                                torch.zeros_like(p.s_z) if p.s_z2 is None else p.s_z2
                                for p in p_list
                            ],
                            dim=0,
                        )
                        if inc0
                        else None
                    ),
                    include_trace_cumulant=inc0,
                )
                out_b, _ = design_d_rank_p_attention_v80(
                    q, k, v, batched_p, doc_ids=doc_ids, key_valid_mask=key_valid_mask, query_tile=q_tile_eff
                )
                return out_b

    ad_mod: Any | None = None
    group_outs: list[Tensor] = []

    for g_idx, spec in enumerate(group_specs):
        qg = q[:, :, g_idx * g_rep : (g_idx + 1) * g_rep, :].contiguous()
        kg = k[:, :, g_idx : g_idx + 1, :].contiguous()
        vg = v[:, :, g_idx : g_idx + 1, :].contiguous()
        if spec.op_mode in ("exact", "static_dyadic", "adaptive_full"):
            if ad_mod is None:
                ad_mod = _import_sibling_module("adaptive_dyadic_retrieval_v80")
            rm_map = {
                "exact": "dense_exact",
                "static_dyadic": "fixed_dyadic_k9",
                "adaptive_full": "adaptive_envelope",
            }
            extra_b = spec.extra_page_budget if spec.op_mode == "adaptive_full" else 0
            cfg_ad = ad_mod.AdaptiveDyadicConfigV80(
                sink_tokens=spec.sink_tokens,
                window_size=max(1, spec.window_size),
                page_size=spec.page_size,
                extra_page_budget=extra_b,
                rotary_dim=min(spec.rotary_dim, d_k),
                query_chunk_size=q_tile_eff,
                routing_mode=rm_map[spec.op_mode],
                compute_certificates=False,
            )
            og, _ = ad_mod.adaptive_dyadic_attention_v80(
                qg, kg, vg, cfg_ad, doc_ids=doc_ids, key_valid_mask=key_valid_mask
            )
        elif spec.op_mode == "adaptive_bounded":
            og = adaptive_bounded_archive_attention_v80(
                qg,
                kg,
                vg,
                archive_capacity=spec.archive_capacity,
                window_size=spec.window_size,
                sink_tokens=spec.sink_tokens,
                doc_ids=doc_ids,
                key_valid_mask=key_valid_mask,
                query_tile=q_tile_eff,
            )
        elif spec.op_mode == "design_d":
            p_g = None if design_d_params_per_group is None else design_d_params_per_group[g_idx]
            if p_g is None:
                p_g = make_default_design_d_params_v80(
                    1,
                    g_rep,
                    window_size=spec.window_size,
                    sink_tokens=spec.sink_tokens,
                    write_rank=spec.write_rank,
                    device=dev,
                    dtype=torch.float64 if q.dtype == torch.float64 else torch.float32,
                )
            elif (
                p_g.window_size != spec.window_size
                or p_g.sink_tokens != spec.sink_tokens
                or p_g.write_rank != spec.write_rank
            ):
                raise ValueError(
                    f"Group {g_idx} Design-D param mismatch vs routing spec (`B06`): "
                    f"params(W={p_g.window_size}, S={p_g.sink_tokens}, P={p_g.write_rank}) != "
                    f"spec(W={spec.window_size}, S={spec.sink_tokens}, P={spec.write_rank})"
                )
            og, _ = design_d_rank_p_attention_v80(
                qg, kg, vg, p_g, doc_ids=doc_ids, key_valid_mask=key_valid_mask, query_tile=q_tile_eff
            )
        else:
            raise ValueError(f"Unknown op_mode={spec.op_mode!r}")
        group_outs.append(og)

    return torch.cat(group_outs, dim=2).contiguous()
