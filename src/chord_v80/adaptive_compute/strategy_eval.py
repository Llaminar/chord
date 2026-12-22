# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Per-Strategy Layer Evaluation, Routing TV, Needle Retention & Head Sensitivity Estimation.

Closes F08/F09/F10/F13/F14:
- Zero host syncs (``.item()``) inside ``_eval_chunked_layer_strategy_v80`` (FakeCUDA-pure across all 5 strategies!).
- Tracks full compute ledger: opened remote pages AND causal peeled-outlier register reads.
- Parses real ``dense_bridge/`` / ``attention_anatomy/corpus.py`` metadata (``needle_pos``, ``needle_start_pos``,
  ``needle_span``, ``hop2_pos``, ``hop2_start_pos``) AND per-example ``needle_positions`` into ``[B, T]`` masks,
  failing closed when retrieval metadata is missing (`F10`).
- Evaluates downstream needle retention against the TRUE dense trajectory ``(dq, dk)`` (`F10`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.adaptive_compute.basis_probes import power_iteration_pca_basis_v80
from chord_v80.adaptive_compute.global_allocator import (
    select_dual_threshold_frontier_v80,
    select_per_head_budget_frontier_v80,
)
from chord_v80.adaptive_compute.metadata_and_ledger import (
    _annotate_stage1d_ratios_v80,
    _check_monitor_v80,
    _extract_needle_mask_v80,
    _extract_needle_positions_v80,
    _normalize_needle_spec_v80,
    _pad_and_stack_hlt_pool,
)
from chord_v80.adaptive_compute.peel_and_priority import (
    _safe_l2_norm,
    build_peeled_cover_v80,
    build_peeled_dyadic_tree_v80,
    eval_peeled_bridge_attention_v80,
    select_priority_frontier_v80,
)
from chord_v80.adaptive_compute.rate_distortion import (
    _build_sampled_cover_v80,
    _eval_fitted_scores_on_tokens_v80,
    _exact_prefix_bounds_for_indices_v80,
    compute_head_geometry_drivers_v80,
)
from chord_v80.attention_anatomy.operator_decomp import GqaAttnLayerRefV80
from chord_v80.dense_bridge.diagnostics import (
    _forward_with_direct_attn_replacement_v80,
    _scalar_f64,
)

__all__ = [
    "ALLOC_STRATEGIES_V80",
    "_annotate_stage1d_ratios_v80",
    "_calibrate_heldout_layer_priors_v80",
    "_check_monitor_v80",
    "_compute_needle_mass_ratio_v80",
    "_compute_sampled_routing_tv_v80",
    "_eval_chunked_layer_strategy_v80",
    "_extract_needle_mask_v80",
    "_extract_needle_positions_v80",
    "_pad_and_stack_hlt_pool",
    "estimate_head_sensitivities_v80",
]

ALLOC_STRATEGIES_V80: tuple[str, ...] = (
    "uniform_P0",
    "uniform_P1",
    "uniform_P2",
    "unified_hub_hl",
    "unified_hub_hlt",
)


@torch.no_grad()
def _eval_chunked_layer_strategy_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    strategy: str,
    b_bar: int,
    m_out_p2: int,
    sink_len: int,
    local_window: int,
    page_size: int,
    q_chunk: int,
    b_per_head: Tensor | None = None,
    b_cap_hl: int | None = None,
    lambda_h: Tensor | None = None,
    mu_threshold: Tensor | None = None,
    tie_keep_frac: float | Tensor = 0.0,
    tie_ratio: tuple[Tensor, Tensor] | None = None,
    tie_offsets_out: list[Tensor] | None = None,
    hlt_b_cap: int = 128,
    z_ref: Tensor | None = None,
    outlier_tau: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Execute one layer under any of the 5 strategies with ZERO host syncs (FakeCUDA-pure!).

    Returns ``(o_out, realized_open_pages_tensor, register_reads_tensor, total_rows)``.
    """
    if strategy not in ALLOC_STRATEGIES_V80:
        raise ValueError(f"Unsupported strategy={strategy!r}; expected one of {ALLOC_STRATEGIES_V80}")
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    scale_f = 1.0 / math.sqrt(float(d_h))
    m_use = 0 if strategy in ("uniform_P0", "uniform_P1") else max(0, int(m_out_p2))
    p_mode = "P0" if strategy == "uniform_P0" else ("P1" if strategy == "uniform_P1" else "P2")
    tree = build_peeled_dyadic_tree_v80(
        k, v, sink_len=sink_len, page_size=page_size, m_out=m_use, z_ref=z_ref, outlier_tau=outlier_tau
    )

    o_out = torch.empty((b_sz, h_q, t_len, d_h), device=dev, dtype=q.dtype)
    realized_open_t = torch.zeros((), device=dev, dtype=torch.float64)
    reg_reads_t = torch.zeros((), device=dev, dtype=torch.float64)
    hlt_tie_off = torch.zeros((), device=dev, dtype=torch.int64)
    per_q_tie_start = (
        torch.zeros((t_len,), device=dev, dtype=torch.int64)
        if (tie_offsets_out is not None and strategy == "unified_hub_hlt")
        else None
    )
    total_rows = b_sz * h_q * t_len
    # Guarantee q_len < t_len when t_len > 1 so local_span == t_len NEVER materializes [B, H, T, T] (F13!)
    step_q = min(max(1, int(q_chunk)), max(1, t_len - 1)) if t_len > 1 else 1

    if strategy == "unified_hub_hl":
        if b_per_head is None or b_cap_hl is None:
            raise ValueError("strategy='unified_hub_hl' requires both b_per_head and host int b_cap_hl (F13)")
        hl_cap = max(0, int(b_cap_hl))
    elif strategy == "unified_hub_hlt":
        if lambda_h is None or mu_threshold is None:
            raise ValueError("strategy='unified_hub_hlt' requires both lambda_h and mu_threshold (F13)")
        hl_cap = max(0, int(b_bar))
    else:
        hl_cap = max(0, int(b_bar if b_cap_hl is None else b_cap_hl))

    ov_q = (
        (tree.outlier_valid.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.outlier_valid).unsqueeze(2)
        if tree.m_out > 0
        else None
    )
    op_q = (
        (tree.outlier_page.repeat_interleave(g_rep, dim=1) if g_rep > 1 else tree.outlier_page).unsqueeze(2)
        if tree.m_out > 0
        else None
    )

    for q0 in range(0, t_len, step_q):
        q1 = min(t_len, q0 + step_q)
        q_sl = q[:, :, q0:q1, :]
        q_sc = q_sl.to(torch.float64) * scale_f
        cov = build_peeled_cover_v80(q_start=q0, q_end=q1, local_window=local_window, tree=tree, device=dev)

        if strategy == "unified_hub_hl" and b_per_head is not None:
            fr, r_open = select_per_head_budget_frontier_v80(
                q_sc, k, tree, cov, b_open_per_head=b_per_head, b_cap=hl_cap, priority_mode="P2"
            )
            realized_open_t = realized_open_t + r_open.sum()
        elif strategy == "unified_hub_hlt" and lambda_h is not None and mu_threshold is not None:
            fr, r_open, leaf_sc = select_dual_threshold_frontier_v80(
                q_sc, k, tree, cov, lambda_h=lambda_h, mu_threshold=mu_threshold,
                b_cap=hlt_b_cap, priority_mode="P2", tie_keep_frac=tie_keep_frac,
                tie_ratio=tie_ratio, tie_rank_offset=hlt_tie_off,
            )
            realized_open_t = realized_open_t + r_open.sum()
            mu_c = mu_threshold.to(device=dev, dtype=torch.float64)
            is_lf = leaf_sc >= 0.0
            rem_c = (max(0, int(hlt_b_cap)) - (is_lf & (leaf_sc > mu_c)).to(torch.int64).sum(dim=-1)).clamp_min(0)
            n_eq_c = (is_lf & (leaf_sc == mu_c)).to(torch.int64).sum(dim=-1)
            elig_q = torch.minimum(n_eq_c, rem_c).sum(dim=(0, 1))
            if per_q_tie_start is not None:
                per_q_tie_start[q0:q1] = hlt_tie_off + torch.cumsum(elig_q, dim=0) - elig_q
            hlt_tie_off = hlt_tie_off + elig_q.sum()
        else:
            fr = select_priority_frontier_v80(q_sc, k, tree, cov, b_open=int(b_bar), priority_mode=p_mode)
            realized_open_t = realized_open_t + fr.open_valid.to(torch.float64).sum()

        if ov_q is not None and op_q is not None:
            q_len_c = q1 - q0
            in_rem = ov_q & (op_q >= 0) & (op_q < cov.p_hi_q.reshape(1, 1, q_len_c, 1))
            if int(fr.open_pages.size(-1)) > 0:
                eq_op = fr.open_pages.unsqueeze(-1) == op_q.unsqueeze(3)
                o_read = in_rem & (~(fr.open_valid.unsqueeze(-1) & eq_op).any(dim=3))
            else:
                o_read = in_rem
            reg_reads_t = reg_reads_t + o_read.to(torch.float64).sum()

        res = eval_peeled_bridge_attention_v80(
            q_sl, k, v, tree, cov, fr, use_cross_moment=True, check_finite_cert=False
        )
        o_out[:, :, q0:q1, :] = res["o_out"].to(q.dtype)  # type: ignore[union-attr]

    if tie_offsets_out is not None and per_q_tie_start is not None:
        tie_offsets_out.append(per_q_tie_start)
    return o_out, realized_open_t, reg_reads_t, total_rows


@torch.no_grad()
def _eval_strategy_fitted_probs_v80(
    q_sub: Tensor,
    k: Tensor,
    v: Tensor,
    q_idx: Tensor,
    *,
    strategy: str,
    b_bar: int,
    m_out_p2: int,
    sink_len: int,
    local_window: int,
    page_size: int,
    b_per_head: Tensor | None = None,
    b_cap_hl: int | None = None,
    lambda_h: Tensor | None = None,
    mu_threshold: Tensor | None = None,
    tie_keep_frac: float | Tensor = 0.0,
    tie_ratio: tuple[Tensor, Tensor] | None = None,
    hlt_tie_offsets: Tensor | None = None,
    hlt_b_cap: int = 128,
    z_ref: Tensor | None = None,
    outlier_tau: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute exact ``(p_dense_local, p_bridge)`` on ``q_idx`` rows (``[B, H_q, Q_s, T]``, zero ``[B, H, T, T]``)."""
    if strategy not in ALLOC_STRATEGIES_V80:
        raise ValueError(f"Unsupported strategy={strategy!r}; expected one of {ALLOC_STRATEGIES_V80}")
    _, h_q, q_s, d_h = (int(q_sub.size(s)) for s in range(4))
    h_kv, t_len = int(k.size(1)), int(k.size(2))
    g_rep = h_q // h_kv
    dev = q_sub.device
    k_pos = torch.arange(t_len, device=dev, dtype=torch.int64)
    causal = (k_pos[None, :] <= q_idx[:, None]).reshape(1, 1, q_s, t_len)
    q_sc = q_sub.to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
    k_e = (k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k).to(torch.float64)
    x_sc = torch.matmul(q_sc, k_e.transpose(-1, -2))
    p_dense = torch.softmax(torch.where(causal, x_sc, torch.full_like(x_sc, -float("inf"))), dim=-1)

    m_use = 0 if strategy in ("uniform_P0", "uniform_P1") else max(0, int(m_out_p2))
    p_mode = "P0" if strategy == "uniform_P0" else ("P1" if strategy == "uniform_P1" else "P2")
    tree = build_peeled_dyadic_tree_v80(
        k, v, sink_len=sink_len, page_size=page_size, m_out=m_use, z_ref=z_ref, outlier_tau=outlier_tau
    )
    cov = _build_sampled_cover_v80(q_idx, local_window=local_window, tree=tree)
    ex_b = _exact_prefix_bounds_for_indices_v80(q_sc, k, q_idx, cov)
    if strategy == "unified_hub_hl":
        if b_per_head is None or b_cap_hl is None:
            raise ValueError("strategy='unified_hub_hl' requires both b_per_head and host int b_cap_hl (F13)")
        fr, _ = select_per_head_budget_frontier_v80(
            q_sc, k, tree, cov, b_open_per_head=b_per_head,
            b_cap=max(0, int(b_cap_hl)), priority_mode="P2", q_positions=q_idx, exact_prefix_bounds=ex_b,
        )
    elif strategy == "unified_hub_hlt":
        if lambda_h is None or mu_threshold is None:
            raise ValueError("strategy='unified_hub_hlt' requires both lambda_h and mu_threshold (F13)")
        q_off: int | Tensor = hlt_tie_offsets.index_select(0, q_idx) if hlt_tie_offsets is not None else 0
        fr, _, _ = select_dual_threshold_frontier_v80(
            q_sc, k, tree, cov, lambda_h=lambda_h, mu_threshold=mu_threshold,
            b_cap=hlt_b_cap, priority_mode="P2", tie_keep_frac=tie_keep_frac,
            tie_ratio=tie_ratio, tie_rank_offset=q_off, q_positions=q_idx, exact_prefix_bounds=ex_b,
        )
    else:
        fr = select_priority_frontier_v80(
            q_sc, k, tree, cov, b_open=int(b_bar), priority_mode=p_mode, q_positions=q_idx, exact_prefix_bounds=ex_b
        )

    y_sc = _eval_fitted_scores_on_tokens_v80(x_sc, causal, tree, fr)
    p_br = torch.softmax(torch.where(causal, y_sc, torch.full_like(y_sc, -float("inf"))), dim=-1)
    return p_dense, p_br


@torch.no_grad()
def _compute_sampled_routing_tv_v80(
    dq: Tensor, dk: Tensor, bq: Tensor, bk: Tensor, bv: Tensor, *,
    strategy: str, b_bar: int, m_out_p2: int, sink_len: int, local_window: int, page_size: int,
    sample_q: int = 32, b_per_head: Tensor | None = None, b_cap_hl: int | None = None,
    lambda_h: Tensor | None = None, mu_threshold: Tensor | None = None,
    tie_keep_frac: float | Tensor = 0.0, tie_ratio: tuple[Tensor, Tensor] | None = None,
    hlt_tie_offsets: Tensor | None = None, hlt_b_cap: int = 128,
    z_ref: Tensor | None = None, outlier_tau: Tensor | None = None,
) -> float:
    """Exact dense-vs-peeled-bridge downstream routing TV on strictly sub-quadratic ``Q_s < T`` queries."""
    t_len, d_h, h_q, h_kv = int(dq.size(2)), int(dq.size(3)), int(dq.size(1)), int(dk.size(1))
    g_rep = h_q // h_kv
    dev = dq.device
    q_s = min(max(1, int(sample_q)), max(1, t_len - 1)) if t_len > 1 else 1
    if q_s == 1:
        q_idx = torch.full((1,), max(0, t_len - 1), device=dev, dtype=torch.int64)
    else:
        q_idx = torch.linspace(0, max(0, t_len - 1), steps=q_s, device=dev).round().to(torch.int64)
    k_pos = torch.arange(t_len, device=dev, dtype=torch.int64)
    causal = (k_pos[None, :] <= q_idx[:, None]).reshape(1, 1, q_s, t_len)
    dq_s = dq.index_select(2, q_idx).to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
    dk_e = (dk.repeat_interleave(g_rep, dim=1) if g_rep > 1 else dk).to(torch.float64)
    sc_d = torch.matmul(dq_s, dk_e.transpose(-1, -2))
    p_dense = torch.softmax(torch.where(causal, sc_d, torch.full_like(sc_d, -float("inf"))), dim=-1)
    _, p_br = _eval_strategy_fitted_probs_v80(
        bq.index_select(2, q_idx), bk, bv, q_idx, strategy=strategy, b_bar=b_bar, m_out_p2=m_out_p2,
        sink_len=sink_len, local_window=local_window, page_size=page_size,
        b_per_head=b_per_head, b_cap_hl=b_cap_hl, lambda_h=lambda_h, mu_threshold=mu_threshold,
        tie_keep_frac=tie_keep_frac, tie_ratio=tie_ratio, hlt_tie_offsets=hlt_tie_offsets,
        hlt_b_cap=hlt_b_cap, z_ref=z_ref, outlier_tau=outlier_tau,
    )
    return _scalar_f64((0.5 * (p_br - p_dense).abs().sum(dim=-1)).mean())


@torch.no_grad()
def _compute_needle_mass_ratio_v80(
    q: Tensor, k: Tensor, v: Tensor, needle_spec: Tensor, *,
    strategy: str, b_bar: int, m_out_p2: int, sink_len: int, local_window: int, page_size: int,
    dq: Tensor | None = None, dk: Tensor | None = None,
    b_per_head: Tensor | None = None, b_cap_hl: int | None = None,
    lambda_h: Tensor | None = None, mu_threshold: Tensor | None = None,
    tie_keep_frac: float | Tensor = 0.0, tie_ratio: tuple[Tensor, Tensor] | None = None,
    hlt_tie_offsets: Tensor | None = None, hlt_b_cap: int = 128,
    z_ref: Tensor | None = None, outlier_tau: Tensor | None = None,
) -> float:
    """Measure needle mass retention ``Q_bridge(needle) / P_dense(needle)`` against TRUE dense trajectory (F10)."""
    b_sz, h_q, t_len, d_h = (int(q.size(s)) for s in range(4))
    h_kv = int(k.size(1))
    g_rep = h_q // h_kv
    dev = q.device
    m4 = _normalize_needle_spec_v80(needle_spec, b_sz, t_len, dev).reshape(b_sz, 1, 1, t_len)

    q_idx = torch.full((1,), t_len - 1, device=dev, dtype=torch.int64)
    p_local, p_br = _eval_strategy_fitted_probs_v80(
        q[:, :, -1:, :], k, v, q_idx, strategy=strategy, b_bar=b_bar, m_out_p2=m_out_p2,
        sink_len=sink_len, local_window=local_window, page_size=page_size,
        b_per_head=b_per_head, b_cap_hl=b_cap_hl, lambda_h=lambda_h, mu_threshold=mu_threshold,
        tie_keep_frac=tie_keep_frac, tie_ratio=tie_ratio, hlt_tie_offsets=hlt_tie_offsets,
        hlt_b_cap=hlt_b_cap, z_ref=z_ref, outlier_tau=outlier_tau,
    )
    if dq is not None and dk is not None:
        dq_last = dq[:, :, -1:, :].to(torch.float64) * (1.0 / math.sqrt(float(d_h)))
        dk_e = (dk.repeat_interleave(g_rep, dim=1) if g_rep > 1 else dk).to(torch.float64)
        p_dense = torch.softmax(torch.matmul(dq_last, dk_e.transpose(-1, -2)), dim=-1)
    else:
        p_dense = p_local

    p_nd = torch.where(m4, p_dense, torch.zeros_like(p_dense)).sum(dim=-1)
    q_nd = torch.where(m4, p_br, torch.zeros_like(p_br)).sum(dim=-1)
    has_nd = p_nd > 1.0e-12
    ratio = torch.where(has_nd, q_nd / p_nd.clamp_min(1.0e-12), torch.zeros_like(p_nd))
    cnt_nd = has_nd.to(torch.float64).sum().clamp_min(1.0)
    return _scalar_f64(ratio.sum() / cnt_nd)


@torch.no_grad()
def estimate_head_sensitivities_v80(
    model: nn.Module,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    cal_batches: Mapping[str, Tensor],
) -> Tensor:
    """Zero-backprop empirical downstream head sensitivity ``lambda_{l,h}`` (`[L, H_q]`, mean-1 normalized)."""
    n_l = len(layer_refs)
    if n_l == 0:
        raise ValueError("Model has no discoverable GQA attention layers")
    if not cal_batches:
        raise ValueError("cal_batches must be non-empty (F11 fail-closed calibration)")
    h_q = int(layer_refs[0].num_q_heads)
    dev = next(model.parameters()).device

    wo_norms = torch.ones((n_l, h_q), device=dev, dtype=torch.float64)
    for li, ref in enumerate(layer_refs):
        w_o = ref.o_proj.weight.detach().to(device=dev, dtype=torch.float64)
        d_h = int(ref.head_dim)
        w_h = w_o.reshape(int(w_o.size(0)), h_q, d_h)
        wo_norms[li] = torch.sqrt(w_h.square().sum(dim=(0, 2)).clamp_min(1.0e-24))

    v_rms_acc = torch.zeros((n_l, h_q), device=dev, dtype=torch.float64)
    n_seen = 0

    def _make_cb(li: int) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
        def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
            del q_t, k_t
            g_rep = h_q // int(v_t.size(1))
            v64 = v_t.to(torch.float64)
            rms_kv = torch.sqrt(v64.square().mean(dim=(0, 2, 3)).clamp_min(1.0e-24))
            rms_q = rms_kv.repeat_interleave(g_rep) if g_rep > 1 else rms_kv
            v_rms_acc[li] = v_rms_acc[li] + rms_q
            return None
        return _cb

    specs = {ref.layer_idx: _make_cb(i) for i, ref in enumerate(layer_refs)}
    for ids in cal_batches.values():
        _ = _forward_with_direct_attn_replacement_v80(model, ids, layer_refs, specs)
        n_seen += 1

    v_rms = v_rms_acc / float(max(1, n_seen))
    depth_w = torch.linspace(1.25, 0.85, steps=n_l, device=dev, dtype=torch.float64).unsqueeze(1)
    lam = (wo_norms * v_rms * depth_w).clamp_min(1.0e-12)
    return lam / lam.mean().clamp_min(1.0e-12)


@torch.no_grad()
def _calibrate_heldout_layer_priors_v80(
    model: nn.Module,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    cal_batches: Mapping[str, Tensor],
    *,
    sink_len: int,
    page_size: int,
    outlier_z_thresh: float = 2.5,
) -> tuple[list[Tensor], list[Tensor], list[Tensor], dict[str, Tensor]]:
    """Calibrate held-out ``(z_ref_cal, outlier_tau_cal, pca_basis_cal, geom_kv)`` strictly on ``cal_batches``."""
    n_l = len(layer_refs)
    h_kv = int(layer_refs[0].num_kv_heads)
    d_h = int(layer_refs[0].head_dim)
    dev = next(model.parameters()).device

    z_acc = [torch.zeros((h_kv, d_h), device=dev, dtype=torch.float64) for _ in range(n_l)]
    tau_acc = [torch.zeros((h_kv,), device=dev, dtype=torch.float64) for _ in range(n_l)]
    pca_list: list[Tensor | None] = [None] * n_l
    geom_acc: dict[str, Tensor] = {
        k_g: torch.zeros((n_l, h_kv), device=dev, dtype=torch.float64)
        for k_g in ("r_eff", "kv_r90", "beta_holder", "d_eff_doubling", "m_outlier")
    }
    n_doms = 0
    for dom_idx, ids in enumerate(cal_batches.values()):
        def _make_cb(li: int, _first: bool = (dom_idx == 0)) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
            def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
                del q_t, v_t
                t_c = int(k_t.size(2))
                s_c = min(max(0, int(sink_len)), max(0, t_c - 1))
                k_rem = k_t[:, :, s_c:, :].to(torch.float64)
                z_m = k_rem.mean(dim=(0, 2))
                z_acc[li] = z_acc[li] + z_m
                dist = _safe_l2_norm(k_rem - z_m[None, :, None, :], dim=-1)
                tau_cur = dist.mean(dim=(0, 2)) + float(outlier_z_thresh) * dist.std(dim=(0, 2), unbiased=False)
                tau_acc[li] = tau_acc[li] + tau_cur
                if _first:
                    _, u_pca = power_iteration_pca_basis_v80(k_t, sink_len=sink_len)
                    pca_list[li] = u_pca
                drv = compute_head_geometry_drivers_v80(k_t, sink_len=sink_len, page_size=page_size)
                for k_g, val in drv.items():
                    geom_acc[k_g][li] = geom_acc[k_g][li] + val
                return None
            return _cb

        _ = _forward_with_direct_attn_replacement_v80(
            model, ids, layer_refs, {ref.layer_idx: _make_cb(i) for i, ref in enumerate(layer_refs)}
        )
        n_doms += 1

    inv_n = 1.0 / float(max(1, n_doms))
    z_cal = [z * inv_n for z in z_acc]
    tau_cal = [t * inv_n for t in tau_acc]
    pca_cal = [
        p if p is not None else torch.eye(d_h, device=dev, dtype=torch.float64).unsqueeze(0).expand(h_kv, d_h, d_h)
        for p in pca_list
    ]
    return z_cal, tau_cal, pca_cal, {k_g: t * inv_n for k_g, t in geom_acc.items()}
