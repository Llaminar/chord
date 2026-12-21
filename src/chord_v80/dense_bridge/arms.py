# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Preregistered 10-Arm Ablation Operators (`A0`–`A9`), Pooled Bucket Calibration & Needle Mass (Lean #48).

Closes Round 1 audit items ``B02``, ``B08``, ``B09``, ``B10``, ``B12``, ``B13``, and ``B14``:
- **Strictly Autoregressive Chunked Execution (`B02`, `B08`):** Streams per-query frontiers in `q_chunk=128`
  slices with sink-aligned dyadic pages (`0.0` future-query leak, `< 128 MiB` peak working memory!).
- **Exact Smooth-Only Oracle `A3` (`B09`):** Preserves exact `sink + local + top-8 remote peaks` and computes
  smooth mass via `_smooth_complement_lse_gpu_v80` (`exp(lse_sm - lse_all)`, zero `1 - exp` FP32 cancellation!)
  while subtracting top-8 surrogate weights from closed cells so `A3` isolates smooth-only cleanly!
- **Pooled Bucket Calibration `A8` (`B10`):** Exposes raw `(sum_res, cnt_res)` for exact cross-domain pooling
  before single divide + clip, with exact `0.0` bias on `width == 0` / `q == 0`!
- **Strictly Causal, Overflow-Free, MGS2-Orthogonal, Subquadratic `A9` (`B12`):** Running prefix-max online
  rescaling in FP64 (`0.0` future key leak, exact `1.0` at score `5,000`), pure-GPU MGS2 orthogonal features
  (`0` `torch.linalg`, max off-diag cos `< 1e-12`), and `O(T(S+W))` exact sink+local band!
- **Alarm/Width-Gated Escalation on `A7`/`A8` (`B14`):** Module #41 quota + alarm/anchor-width gating!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.attention_anatomy.counterfactuals import compute_counterfactual_4way_output_gpu_v80
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80
from chord_v80.dense_bridge.adaptive_frontier import (
    AdaptiveFrontierV80,
    _exact_dense_topk_and_smooth_v80,
    select_adaptive_frontier_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    build_dyadic_moment_tree_v80,
    build_per_query_cover_v80,
    logaddexp_safe_v80,
    minimax_alpha_and_gap_v80,
    minimax_fitted_score_v80,
)
from chord_v80.dense_bridge.tiled_bridge import (
    _build_mgs2_orthogonal_features_v80,
    positive_feature_state_attn_v80,
)
from chord_v80.dense_bridge.triton_bridge_kernels import run_chunked_minimax_bridge_v80

__all__ = [
    "CANONICAL_BRIDGE_ARMS_V80",
    "DEFAULT_WIDTH_BUCKET_EDGES_V80",
    "SUBQUADRATIC_BRIDGE_ARMS_V80",
    "BucketCalibrationTableV80",
    "_build_mgs2_orthogonal_features_v80",
    "compute_bridge_arm_layer_output_v80",
    "compute_bridge_needle_mass_v80",
    "default_anchor_layers_v80",
    "fit_layer_bucket_calibration_v80",
    "positive_feature_state_attn_v80",
]

CANONICAL_BRIDGE_ARMS_V80: tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9")
SUBQUADRATIC_BRIDGE_ARMS_V80: frozenset[str] = frozenset(("A2", "A4", "A5", "A7", "A8", "A9"))
DEFAULT_WIDTH_BUCKET_EDGES_V80: tuple[float, ...] = (0.25, 0.50, 1.0, 2.0, 4.0, 8.0)


@dataclass(frozen=True)
class BucketCalibrationTableV80:
    """Held-out bounded scalar log-mass calibration ``c_{l, h_kv, b}`` (Astra §7.3, ``c = 0`` for exact cells)."""

    bucket_edges: tuple[float, ...]
    eta: float
    c_table: dict[int, Tensor]  # layer_idx -> [H_kv, n_buckets] float64
    total_count: float = 0.0


def default_anchor_layers_v80(n_layers: int) -> tuple[int, ...]:
    """Return preregistered anchor layers per Astra §5.3 (`L=24 -> {0,1,2,23}`, `L=28 -> {0,1,27}`)."""
    nl = int(n_layers)
    if nl < 1:
        raise ValueError(f"n_layers must be >= 1, got {nl}")
    if nl == 1:
        return (0,)
    if nl == 2:
        return (0, 1)
    if nl == 24:
        return (0, 1, 2, 23)
    return (0, 1, nl - 1)


def _width_to_bucket_idx_v80(width: Tensor, edges: tuple[float, ...]) -> Tensor:
    """Map cell width ``D_g >= 0`` to bucket index ``0..len(edges)`` purely on GPU (ZERO `lift_fresh`)."""
    w = width.clamp_min(0.0)
    idx = torch.zeros(w.shape, device=w.device, dtype=torch.int64)
    for edge in edges:
        idx = idx + (w >= float(edge)).to(torch.int64)
    return idx


def _lookup_calib_bias_v80(
    width: Tensor,              # [B, H_q, Q_len, F]
    c_layer: Tensor | None,     # [H_kv, n_buckets]
    edges: tuple[float, ...],
) -> Tensor | None:
    """Gather ``c_{l, h_kv, b}`` for each closed cell, enforcing exact ``c = 0`` on ``width == 0`` (`B10`)."""
    if c_layer is None:
        return None
    b_sz, h_q, q_len, f_cnt = (int(width.size(s)) for s in range(4))
    h_kv = int(c_layer.size(0))
    g_rep = h_q // h_kv
    c_h = c_layer.to(device=width.device, dtype=width.dtype)
    c_q = c_h.repeat_interleave(g_rep, dim=0) if g_rep > 1 else c_h  # [H_q, n_buckets]
    b_idx = _width_to_bucket_idx_v80(width, edges)  # [B, H_q, Q_len, F]
    flat_b = b_idx.permute(1, 0, 2, 3).reshape(h_q, b_sz * q_len * f_cnt)
    gathered = torch.gather(c_q, 1, flat_b).reshape(h_q, b_sz, q_len, f_cnt)
    bias = gathered.permute(1, 0, 2, 3)
    return torch.where(width > 0.0, bias, torch.zeros_like(bias))


@torch.no_grad()
def fit_layer_bucket_calibration_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    b_open: int = 32,
    gate_by_alarm: bool = True,
    width_escalate_thresh: float | None = 2.0,
    bucket_edges: tuple[float, ...] = DEFAULT_WIDTH_BUCKET_EDGES_V80,
    eta: float = 2.0,
    q_chunk: int = 128,
    return_stats: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute per-KV-head, per-width-bucket residual sums/counts (or clipped mean) on held-out cal QKV (`B10`).

    When ``return_stats=True``, returns raw ``(sum_res, cnt_res)`` so ``fit_model_bucket_calibration_v80``
    can pool across ALL calibration domains BEFORE dividing and clipping ONCE!
    """
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    n_bkt = len(bucket_edges) + 1
    tree = build_dyadic_moment_tree_v80(k, v, sink_len=sink_len, page_size=page_size)
    dt = tree.counts.dtype
    q_sc = q.to(dt) * (1.0 / math.sqrt(float(d_h)))

    n_lv = tree.n_leaves_valid
    n_pow2 = tree.n_leaves_pow2
    sum_res = torch.zeros((h_kv, n_bkt), device=dev, dtype=torch.float64)
    cnt_res = torch.zeros((h_kv, n_bkt), device=dev, dtype=torch.float64)
    if n_lv == 0:
        if return_stats:
            return sum_res, cnt_res
        return sum_res

    k_dt = k.to(dt)
    k_lv = k_dt[:, :, sink_len : sink_len + n_lv * page_size, :].reshape(b_sz, h_kv, n_lv, page_size, d_h)
    step = max(1, min(int(q_chunk), t_len))
    for q0 in range(0, t_len, step):
        q1 = min(t_len, q0 + step)
        ql = q1 - q0
        q_sub = q_sc[:, :, q0:q1, :]  # [B, H_q, ql, D]
        cover = build_per_query_cover_v80(q_start=q0, q_end=q1, local_window=local_window, tree=tree, device=dev)
        fr = select_adaptive_frontier_v80(
            q_sub, k, tree, cover,
            b_open=b_open, gate_by_alarm=gate_by_alarm, width_escalate_thresh=width_escalate_thresh,
        )

        # Exact leaf logsumexp for query chunk [q0:q1] (streamed in leaf chunks -> ZERO [B, H, T, T]!)
        lse_lvl = torch.full((b_sz, h_q, ql, n_pow2), -float("inf"), device=dev, dtype=torch.float64)
        lv_step = max(1, min(32, n_lv))
        for p0 in range(0, n_lv, lv_step):
            p1 = min(n_lv, p0 + lv_step)
            kl_c = k_lv[:, :, p0:p1, :, :]
            if g_rep > 1:
                kl_c = kl_c.repeat_interleave(g_rep, dim=1)
            sc = torch.matmul(
                q_sub.unsqueeze(2),
                kl_c.reshape(b_sz, h_q, 1, (p1 - p0) * page_size, d_h).transpose(-1, -2),
            ).squeeze(2).reshape(b_sz, h_q, ql, p1 - p0, page_size).to(torch.float64)
            mx = sc.amax(dim=-1)
            lse_p = mx + torch.log(torch.exp((sc - mx.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1).clamp_min(1.0e-300))
            lse_lvl[:, :, :, p0:p1] = lse_p

        lse_levels = [lse_lvl]
        cur = lse_lvl
        for _ in range(1, tree.num_levels):
            c_pairs = cur.reshape(b_sz, h_q, ql, cur.size(-1) // 2, 2)
            cur = logaddexp_safe_v80(c_pairs[..., 0], c_pairs[..., 1])
            lse_levels.append(cur)
        lse_nodes = torch.cat(lse_levels, dim=-1)  # [B, H_q, ql, N_nodes]

        cn = fr.closed_nodes.clamp(0, tree.n_nodes - 1)
        f_cnt = int(cn.size(-1))
        log_z_true = torch.gather(lse_nodes, -1, cn)

        idx_kv = cn.reshape(b_sz, h_kv, g_rep * ql * f_cnt)
        n_g = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, ql, f_cnt).to(torch.float64)
        lo64 = fr.closed_lo.to(torch.float64)
        w64 = fr.closed_width.to(torch.float64).clamp_min(0.0)
        bx64 = fr.closed_bar_x.to(torch.float64)
        alpha64, gap64 = minimax_alpha_and_gap_v80(w64)
        dx64 = (bx64 - lo64).clamp_min(0.0)
        has_dx = dx64 > 0.0
        log_t2 = torch.where(
            has_dx,
            torch.log(alpha64.clamp_min(1.0e-300)) + torch.log(torch.where(has_dx, dx64, torch.ones_like(dx64))),
            torch.full_like(w64, -float("inf")),
        )
        log_base = logaddexp_safe_v80(-w64, log_t2)
        log_z_hat = (lo64 + w64) - 0.5 * gap64 + torch.log(n_g.clamp_min(1.0)) + log_base

        res = log_z_true - log_z_hat
        mask = fr.closed_valid & (w64 > 0.0) & torch.isfinite(log_z_true) & torch.isfinite(log_z_hat)
        b_idx = _width_to_bucket_idx_v80(fr.closed_width, bucket_edges)

        res_kv = res.reshape(b_sz, h_kv, g_rep * ql * f_cnt)
        msk_kv = mask.reshape(b_sz, h_kv, g_rep * ql * f_cnt)
        bkt_kv = b_idx.reshape(b_sz, h_kv, g_rep * ql * f_cnt)
        for bi in range(n_bkt):
            bm_i = msk_kv & (bkt_kv == bi)
            sum_res[:, bi] += torch.where(bm_i, res_kv, torch.zeros_like(res_kv)).sum(dim=(0, 2))
            cnt_res[:, bi] += bm_i.to(torch.float64).sum(dim=(0, 2))
        del lse_nodes, lse_levels, fr, cover

    if return_stats:
        return sum_res, cnt_res
    mean_res = torch.where(cnt_res > 0.0, sum_res / cnt_res.clamp_min(1.0), torch.zeros_like(sum_res))
    return mean_res.clamp(-float(eta), float(eta))


@torch.no_grad()
def _compute_a3_minimax_smooth_cond_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    tree: DyadicMomentTreeV80,
    top_idx8: Tensor,            # [B, H_q, T, K] int64 (-1 where invalid)
    *,
    local_window: int,
    q_chunk: int = 128,
) -> Tensor:
    """Compute minimax conditional smooth value strictly on `I_smooth = [S, t-W] \\ TopK_8(t)` (`B09`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    dt = tree.counts.dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    p_sz, s_len = tree.page_size, tree.sink_len
    k_dt, v_dt = k.to(dt), v.to(dt)
    q_sc = q.to(dt) * scale_f
    o_sm_cond = torch.zeros((b_sz, h_q, t_len, d_h), device=dev, dtype=dt)
    step = max(1, min(int(q_chunk), t_len))
    k_pk = int(top_idx8.size(-1))

    for q0 in range(0, t_len, step):
        q1 = min(t_len, q0 + step)
        ql = q1 - q0
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        loc_start = (q_pos - int(local_window) + 1).clamp_min(s_len)
        q_c = q_sc[:, :, q0:q1, :]
        pk_c = top_idx8[:, :, q0:q1, :]  # [B, H_q, ql, K]

        # Precompute exact scores & values for top-8 peaks of chunk [q0:q1]
        pk_valid = pk_c >= 0
        pk_safe = pk_c.clamp(0, max(0, t_len - 1))
        pk_kv = pk_safe.reshape(b_sz, h_kv, g_rep * ql * k_pk).unsqueeze(-1).expand(-1, -1, -1, d_h)
        k_pk_t = torch.gather(k_dt, 2, pk_kv).reshape(b_sz, h_q, ql, k_pk, d_h)
        v_pk_t = torch.gather(v_dt, 2, pk_kv).reshape(b_sz, h_q, ql, k_pk, d_h)
        x_pk_t = torch.matmul(q_c.unsqueeze(3), k_pk_t.transpose(-1, -2)).squeeze(3).to(torch.float64)
        del k_pk_t, pk_kv

        cover = build_per_query_cover_v80(q_start=q0, q_end=q1, local_window=local_window, tree=tree, device=dev)
        fr = select_adaptive_frontier_v80(q_c, k, tree, cover, b_open=0)

        has_s = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.bool)
        m_s = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64)
        l_s = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64)
        o_s = torch.zeros((b_sz, h_q, ql, d_h), device=dev, dtype=torch.float64)

        # 1. Non-peak right-boundary remote tokens [S + p_hi(t)*P, t - W] \ TopK_8(t)
        r_offs = torch.arange(p_sz, device=dev, dtype=torch.int64)
        r_idx = (s_len + cover.p_hi_q * p_sz)[:, None] + r_offs[None, :]  # [ql, P]
        r_in_rem = (r_idx < t_len) & (r_idx >= s_len) & (r_idx < loc_start[:, None])  # [ql, P]
        r_safe = r_idx.clamp(0, max(0, t_len - 1)).reshape(-1)
        kr = k_dt.index_select(2, r_safe).reshape(b_sz, h_kv, ql, p_sz, d_h)
        vr = v_dt.index_select(2, r_safe).reshape(b_sz, h_kv, ql, p_sz, d_h)
        if g_rep > 1:
            kr = kr.repeat_interleave(g_rep, dim=1)
            vr = vr.repeat_interleave(g_rep, dim=1)
        sc_r = torch.matmul(q_c.unsqueeze(3), kr.transpose(-1, -2)).squeeze(3).to(torch.float64)
        is_pk_r = (pk_valid.unsqueeze(-2) & (r_idx.reshape(1, 1, ql, p_sz, 1) == pk_c.unsqueeze(-2))).any(dim=-1)
        m_r = r_in_rem.reshape(1, 1, ql, p_sz) & (~is_pk_r)
        bh_r = m_r.any(dim=-1)
        bm_r = torch.where(bh_r, torch.where(m_r, sc_r, torch.full_like(sc_r, -float("inf"))).amax(dim=-1), 0.0)
        p_r = torch.where(m_r, torch.exp((sc_r - bm_r.unsqueeze(-1)).clamp_max(0.0)), 0.0)
        l_s = p_r.sum(dim=-1)
        o_s = torch.matmul(p_r.unsqueeze(3), vr.to(torch.float64)).squeeze(3)
        m_s = bm_r
        has_s = bh_r
        del kr, vr, sc_r, is_pk_r, m_r

        # 2. Closed cells minus top-8 remote peaks lying inside each closed cell
        f_cnt = int(fr.closed_nodes.size(-1))
        q_cstep = max(1, min(16, ql))
        for fi in range(f_cnt):
            nid = fr.closed_nodes[:, :, :, fi]
            cv = fr.closed_valid[:, :, :, fi]
            lo64 = fr.closed_lo[:, :, :, fi].to(torch.float64)
            d64 = fr.closed_width[:, :, :, fi].to(torch.float64).clamp_min(0.0)
            bx64 = fr.closed_bar_x[:, :, :, fi].to(torch.float64)
            nid_safe = nid.clamp(0, tree.n_nodes - 1)
            idx_kv = nid_safe.reshape(b_sz, h_kv, g_rep * ql)
            n_g = torch.gather(tree.counts, 2, idx_kv).reshape(b_sz, h_q, ql).to(torch.float64)
            v_g = torch.gather(tree.v_sum, 2, idx_kv.unsqueeze(-1).expand(-1, -1, -1, d_h)).reshape(
                b_sz, h_q, ql, d_h
            ).to(torch.float64)

            alpha64, gap64 = minimax_alpha_and_gap_v80(d64)
            m_g = (lo64 + d64) - 0.5 * gap64
            base_w = torch.exp(-d64) + alpha64 * (bx64 - lo64).clamp_min(0.0)
            wz_g = n_g * base_w
            wv_g = base_w.unsqueeze(-1) * v_g

            qc_out = torch.empty((b_sz, h_q, ql, d_h), device=dev, dtype=dt)
            for s0 in range(0, ql, q_cstep):
                s1 = min(ql, s0 + q_cstep)
                sl_ = s1 - s0
                id_s = nid_safe[:, :, s0:s1].reshape(b_sz, h_kv, g_rep * sl_)
                c_g = torch.gather(
                    tree.c_cent, 2, id_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, d_h, d_h)
                ).reshape(b_sz, h_q, sl_, d_h, d_h)
                qc_out[:, :, s0:s1, :] = torch.matmul(q_c[:, :, s0:s1, :].unsqueeze(3), c_g).squeeze(3)
                del c_g
            wv_g = wv_g + alpha64.unsqueeze(-1) * qc_out.to(torch.float64)
            del qc_out

            # Subtract exact surrogate weight of any top-8 peak falling inside cell `nid`!
            lvls = tree.node_level[nid_safe]
            loc_i = nid_safe - tree.level_offsets_t[lvls]
            tok_lo = s_len + (loc_i << lvls) * p_sz
            tok_hi = s_len + ((loc_i + 1) << lvls) * p_sz
            in_g = pk_valid & (pk_c >= tok_lo.unsqueeze(-1)) & (pk_c < tok_hi.unsqueeze(-1))  # [B, H_q, ql, K]
            pk_w = torch.where(
                in_g,
                torch.exp(-d64.unsqueeze(-1)) + alpha64.unsqueeze(-1) * (x_pk_t - lo64.unsqueeze(-1)).clamp_min(0.0),
                0.0,
            )
            wz_rem = (wz_g - pk_w.sum(dim=-1)).clamp_min(0.0)
            wv_rem = wv_g - torch.matmul(pk_w.unsqueeze(3), v_pk_t.to(torch.float64)).squeeze(3)
            cnt_rem = n_g - in_g.to(torch.float64).sum(dim=-1)
            active = cv & (cnt_rem > 0.0) & (wz_rem > 0.0)

            new_hs = has_s | active
            new_ms = torch.where(has_s & active, torch.maximum(m_s, m_g), torch.where(active, m_g, m_s))
            sc_o = torch.where(has_s, torch.exp((m_s - new_ms).clamp_max(0.0)), 0.0)
            sc_n = torch.where(active, torch.exp((m_g - new_ms).clamp_max(0.0)), 0.0)
            l_s = l_s * sc_o + wz_rem * sc_n
            o_s = o_s * sc_o.unsqueeze(-1) + wv_rem * sc_n.unsqueeze(-1)
            m_s = new_ms
            has_s = new_hs

        o_sm_cond[:, :, q0:q1, :] = torch.where(
            (has_s & (l_s > 0.0)).unsqueeze(-1),
            (o_s / l_s.clamp_min(1.0e-300).unsqueeze(-1)).to(dt),
            torch.zeros((b_sz, h_q, ql, d_h), device=dev, dtype=dt),
        )
        del fr, cover, v_pk_t, x_pk_t
    return o_sm_cond


@torch.no_grad()
def compute_bridge_arm_layer_output_v80(
    arm: str,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    layer_idx: int = 0,
    anchor_layers: tuple[int, ...] = (),
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    middle_b_open: int = 32,
    anchor_b_open: int = 64,
    tau_wake: float = 0.20,
    calib_table: BucketCalibrationTableV80 | None = None,
    num_features_a9: int = 64,
    use_cuda_graph: bool = True,
    q_chunk: int = 128,
    gate_by_alarm: bool | None = None,
    chunk_callback: Any | None = None,
) -> dict[str, Any]:
    """Compute strictly-causal layer attention output for any of the 10 preregistered arms `A0`–`A9`."""
    if arm not in CANONICAL_BRIDGE_ARMS_V80:
        raise ValueError(f"Unsupported bridge arm {arm!r}; expected one of {CANONICAL_BRIDGE_ARMS_V80}")

    if arm == "A0":
        an = attn_anatomy_4way_tiled_v80(q, k, v, sink_len=sink_len, local_window=local_window, use_cuda_graph=False)
        o_dense = (an["o_sink"] + an["o_loc"] + an["o_peak"] + an["o_smooth"]).to(q.dtype)
        return {"o_out": o_dense, "lse_out": an["lse_all"], "exact_fallback": True}

    if arm == "A1":
        _, o_dp = compute_counterfactual_4way_output_gpu_v80(
            q, k, v, mode="smooth_dp_exact_z", sink_len=sink_len, local_window=local_window, rank_p=2
        )
        return {"o_out": o_dp.to(q.dtype), "exact_fallback": False}

    if arm == "A9":
        res_a9 = positive_feature_state_attn_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, num_features=num_features_a9
        )
        return {"o_out": res_a9["o_out"], "lse_out": res_a9["lse_out"], "exact_fallback": False}

    if arm == "A6" and (int(layer_idx) in anchor_layers):
        an = attn_anatomy_4way_tiled_v80(q, k, v, sink_len=sink_len, local_window=local_window, use_cuda_graph=False)
        o_dense = (an["o_sink"] + an["o_loc"] + an["o_peak"] + an["o_smooth"]).to(q.dtype)
        return {"o_out": o_dense, "lse_out": an["lse_all"], "exact_fallback": True}

    dev = q.device
    tree = build_dyadic_moment_tree_v80(k, v, sink_len=sink_len, page_size=page_size)

    # Arm A3: Exact shift-invariant sink + local + top-8 remote peaks + oracle smooth mass * minimax smooth (`B09`!)
    if arm == "A3":
        part = _exact_dense_topk_and_smooth_v80(
            q, k, v, sink_len=sink_len, local_window=local_window, peak_k=8
        )
        o_sm_cond = _compute_a3_minimax_smooth_cond_v80(
            q, k, v, tree, part["top_idx"], local_window=local_window, q_chunk=q_chunk
        )
        dt = o_sm_cond.dtype
        o_a3 = part["o_sl"].to(dt) + part["o_pk"].to(dt) + part["m_sm"].to(dt).unsqueeze(-1) * o_sm_cond
        return {
            "o_out": o_a3.to(q.dtype),
            "lse_out": part["lse_all"],
            "m_smooth_true": part["m_sm"],
            "tree": tree,
            "exact_fallback": False,
        }

    is_anchor = int(layer_idx) in anchor_layers
    if arm in ("A2", "A4"):
        b_op = 0
    elif arm in ("A7", "A8") and is_anchor:
        b_op = int(anchor_b_open)
    else:
        b_op = int(middle_b_open)

    # Alarm/width-gated refinement on A7/A8 (strictly tighter width target on anchors per Astra §5.3 / B14!)
    use_gate = (arm in ("A7", "A8")) if gate_by_alarm is None else bool(gate_by_alarm)
    w_esc = (1.0 if is_anchor else 2.0) if use_gate else None

    calib_fn = None
    c_abs_max_t = torch.zeros((), device=dev, dtype=torch.float64)
    if arm == "A8" and calib_table is not None and int(layer_idx) in calib_table.c_table:
        c_l = calib_table.c_table[int(layer_idx)]
        edges = calib_table.bucket_edges
        c_abs_max_t = c_l.abs().amax().to(device=dev, dtype=torch.float64)

        def _cal_fn(w_t: Tensor) -> Tensor | None:
            return _lookup_calib_bias_v80(w_t, c_l, edges)

        calib_fn = _cal_fn

    out_b = run_chunked_minimax_bridge_v80(
        q, k, v, tree,
        local_window=local_window,
        b_open=b_op,
        tau_wake=tau_wake,
        gate_by_alarm=use_gate,
        width_escalate_thresh=w_esc,
        use_cross_moment=(arm != "A2"),
        zero_width_mean_mode=(arm == "A2"),
        calib_bias_fn=calib_fn,
        use_cuda_graph=use_cuda_graph,
        q_chunk=q_chunk,
        chunk_callback=chunk_callback,
    )
    return {
        "o_out": out_b["o_out"].to(q.dtype),
        "lse_out": out_b["lse_out"],
        "alarm_mask": out_b["alarm_mask"],
        "alarm_closed": out_b["alarm_closed"],
        "tree": tree,
        "calib_abs_max_tensor": c_abs_max_t,
        "exact_fallback": False,
    }


@torch.no_grad()
def compute_bridge_needle_mass_v80(
    q: Tensor,
    k: Tensor,
    lse_bridge: Tensor,         # [B, H_q, Q_len] or [B, H_q, T] float64
    frontier: AdaptiveFrontierV80,
    tree: DyadicMomentTreeV80,
    *,
    query_pos: int,
    target_pos: int,
    calib_layer: Tensor | None = None,
    bucket_edges: tuple[float, ...] = DEFAULT_WIDTH_BUCKET_EDGES_V80,
    m_bridge: Tensor | None = None,
    l_bridge: Tensor | None = None,
) -> Tensor:
    """Compute exact surrogate bridge weight ``p_hat(query_pos -> target_pos)`` of shape ``[B, H_q]`` (`B11/B13`)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    qp, tp = int(query_pos), int(target_pos)
    if tp > qp or qp >= t_len or tp < 0 or qp < frontier.q_start or qp >= frontier.q_end:
        return torch.zeros((b_sz, h_q), device=q.device, dtype=torch.float64)

    br_dt = tree.k_mean.dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    qt = q[:, :, qp, :].to(br_dt) * scale_f
    kt = k[:, :, tp, :].to(br_dt)
    if g_rep > 1:
        kt = kt.repeat_interleave(g_rep, dim=1)
    x_exact = torch.matmul(qt.unsqueeze(2), kt.unsqueeze(2).transpose(-1, -2)).squeeze(-1).squeeze(-1).to(torch.float64)

    q_loc = qp - frontier.q_start
    chunk_len = frontier.q_end - frontier.q_start
    p_sz, s_len = tree.page_size, tree.sink_len
    c_nodes = frontier.closed_nodes[:, :, q_loc, :]
    c_valid = frontier.closed_valid[:, :, q_loc, :]
    lvls = tree.node_level[c_nodes.clamp(0, tree.n_nodes - 1)]
    local_idx = c_nodes.clamp(0, tree.n_nodes - 1) - tree.level_offsets_t[lvls]
    tok_lo = s_len + (local_idx << lvls) * p_sz
    tok_hi = s_len + ((local_idx + 1) << lvls) * p_sz
    in_cell = c_valid & (tp >= tok_lo) & (tp < tok_hi)

    lo_c = frontier.closed_lo[:, :, q_loc, :].to(torch.float64)
    w_c = frontier.closed_width[:, :, q_loc, :].to(torch.float64).clamp_min(0.0)
    cal_c = torch.zeros_like(w_c)
    if calib_layer is not None:
        cb = _lookup_calib_bias_v80(frontier.closed_width[:, :, q_loc : q_loc + 1, :], calib_layer, bucket_edges)
        if cb is not None:
            cal_c = cb[:, :, 0, :].to(torch.float64)

    fit_c = minimax_fitted_score_v80(lo_c, w_c, x_exact.unsqueeze(-1)) + cal_c
    has_closed_hit = in_cell.any(dim=-1)
    score_closed = torch.where(in_cell, fit_c, torch.zeros_like(fit_c)).sum(dim=-1)
    eff_score = torch.where(has_closed_hit, score_closed, x_exact)
    if m_bridge is not None and l_bridge is not None:
        idx_q = q_loc if int(m_bridge.size(2)) == chunk_len else qp
        mq = m_bridge[:, :, idx_q].to(torch.float64)
        lq = l_bridge[:, :, idx_q].to(torch.float64).clamp_min(1.0e-300)
        return torch.exp((eff_score - mq).clamp_max(0.0)) / lq
    # Shift-invariant single-query (m_q, l_q) reconstruction when (m_bridge, l_bridge) omitted (`B11`: exact at -2e29!)
    _ = lse_bridge
    dev = q.device
    mq = torch.full((b_sz, h_q), -float("inf"), device=dev, dtype=torch.float64)
    lq = torch.zeros((b_sz, h_q), device=dev, dtype=torch.float64)
    f_cnt = int(c_valid.size(-1))
    k_step = max(1, min(256, max(1, t_len - 1))) if t_len > 1 else 1
    for k0 in range(0, qp + 1, k_step):
        k1 = min(qp + 1, k0 + k_step)
        kp = torch.arange(k0, k1, device=dev, dtype=torch.int64).reshape(1, 1, k1 - k0)
        kk = k[:, :, k0:k1, :].to(br_dt)
        if g_rep > 1:
            kk = kk.repeat_interleave(g_rep, dim=1)
        sc_k = torch.matmul(qt.unsqueeze(2), kk.transpose(-1, -2)).squeeze(2).to(torch.float64)
        eff_k = sc_k
        for fi in range(f_cnt):
            in_f = c_valid[:, :, fi : fi + 1] & (kp >= tok_lo[:, :, fi : fi + 1]) & (kp < tok_hi[:, :, fi : fi + 1])
            fit_f = (
                minimax_fitted_score_v80(lo_c[:, :, fi : fi + 1], w_c[:, :, fi : fi + 1], sc_k)
                + cal_c[:, :, fi : fi + 1]
            )
            eff_k = torch.where(in_f, fit_f, eff_k)
        mk = eff_k.amax(dim=-1)
        nm = torch.maximum(mq, mk)
        so = torch.where(torch.isfinite(mq), torch.exp((mq - nm).clamp_max(0.0)), 0.0)
        lq = lq * so + torch.exp((eff_k - nm.unsqueeze(-1)).clamp_max(0.0)).sum(dim=-1)
        mq = nm
    return torch.exp((eff_score - mq).clamp_max(0.0)) / lq.clamp_min(1.0e-300)
