# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 4 Direct-Replacement Hook, Streamed Dense-vs-Bridge Diagnostics & Non-Vacuous 11-Gate Evaluator (Lean #48)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.bridge_error import _extract_last_hidden_v80
from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    apply_rotary_half_v80,
    build_rope_cos_sin_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import (
    AdaptiveFrontierV80,
    _exact_dense_topk_and_smooth_v80,
)
from chord_v80.dense_bridge.arms import (
    DEFAULT_WIDTH_BUCKET_EDGES_V80,
    BucketCalibrationTableV80,
    compute_bridge_arm_layer_output_v80,
    compute_bridge_needle_mass_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    DyadicMomentTreeV80,
    PerQueryCoverV80,
    build_dyadic_moment_tree_v80,
    minimax_alpha_and_gap_v80,
    minimax_fitted_score_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "_evaluate_layer_bridge_diagnostics_v80",
    "_forward_with_direct_attn_replacement_v80",
    "_scalar_f64",
    "compute_dense_vs_bridge_routing_tv_chunk_v80",
    "evaluate_stage4_acceptance_gates_v80",
]

_OFFLINE_10_GATE_NAMES: tuple[str, ...] = (
    "calibrated_terminal_kl_le_0p10",
    "worst_domain_terminal_kl_le_0p20",
    "smooth_only_exact_norm_kl_lt_0p10",
    "normalizer_intervention_abs_delta_kl_le_0p02",
    "sound_geometric_alarm_fn_eq_0",
    "budget_truncated_kl_firing_leak_le_0p05",
    "mean_downstream_routing_tv_le_0p08",
    "multidecoy_needle_mass_ge_0p95_dense",
    "two_hop_needle_mass_ge_0p95_dense",
    "exact_cell_parity_ok",
)
_ALL_11_GATE_NAMES: tuple[str, ...] = _OFFLINE_10_GATE_NAMES + ("protected_free_generation_no_regression",)


def _scalar_f64(t: Tensor) -> float:
    if _is_fake_mode_active():
        return 0.0
    return float(t.detach().to("cpu", dtype=torch.float64).item())


@torch.no_grad()
def _forward_with_direct_attn_replacement_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    replace_specs: dict[int, Callable[[Tensor, Tensor, Tensor], Tensor | None]],
    *,
    capture_qkv_layers: Sequence[int] = (),
) -> tuple[Tensor, dict[int, tuple[Tensor, Tensor, Tensor]]]:
    """Run model forward replacing `o_proj` input with bridge `o_cf` (FP32 RoPE precision, `B14`)."""
    b_sz, t_len = int(input_ids.size(0)), int(input_ids.size(1))
    dev = input_ids.device
    saved_training = [(m, m.training) for m in model.modules()]
    capture_set = {int(i) for i in capture_qkv_layers}
    active_set = set(replace_specs.keys()) | capture_set
    captured_qkv: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    layer_cache: dict[int, dict[str, Tensor]] = {idx: {} for idx in active_set}
    rope_cache: dict[tuple[int, float], tuple[Tensor, Tensor]] = {}

    def _get_rope(d_h: int, theta: float, target_dt: torch.dtype) -> tuple[Tensor, Tensor]:
        rk = (d_h, theta)
        if rk not in rope_cache:
            # Always build RoPE inv_freq/cos/sin in FP32 to match `operator_decomp.py` (`B14`)!
            rope_cache[rk] = build_rope_cos_sin_v80(t_len, d_h, device=dev, dtype=torch.float32, rope_theta=theta)
        cos32, sin32 = rope_cache[rk]
        return cos32.to(target_dt), sin32.to(target_dt)

    try:
        model.eval()
        with ExitStack() as stack:
            for ref in layer_refs:
                li = ref.layer_idx
                if li not in active_set:
                    continue

                def _make_proj_hook(
                    layer_i: int, slot: str, n_heads: int, d_h: int, theta: float, norm_mod: nn.Module | None
                ) -> Callable[..., None]:
                    def _hook(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
                        t4 = out.reshape(b_sz, t_len, n_heads, d_h)
                        if norm_mod is not None:
                            t4 = norm_mod(t4)
                        t4 = t4.transpose(1, 2)
                        if slot in ("q", "k"):
                            cos, sin = _get_rope(d_h, theta, t4.dtype)
                            t4 = apply_rotary_half_v80(t4, cos, sin)
                        layer_cache[layer_i][slot] = t4
                    return _hook

                stack.callback(
                    ref.q_proj.register_forward_hook(
                        _make_proj_hook(li, "q", ref.num_q_heads, ref.head_dim, ref.rope_theta, ref.q_norm)
                    ).remove
                )
                stack.callback(
                    ref.k_proj.register_forward_hook(
                        _make_proj_hook(li, "k", ref.num_kv_heads, ref.head_dim, ref.rope_theta, ref.k_norm)
                    ).remove
                )
                stack.callback(
                    ref.v_proj.register_forward_hook(
                        _make_proj_hook(li, "v", ref.num_kv_heads, ref.head_dim, ref.rope_theta, None)
                    ).remove
                )

                def _make_o_pre_hook(layer_i: int, n_q: int, d_h: int) -> Callable[..., Any]:
                    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                        c = layer_cache[layer_i]
                        q_t, k_t, v_t = c["q"], c["k"], c["v"]
                        if layer_i in capture_set:
                            captured_qkv[layer_i] = (q_t.detach(), k_t.detach(), v_t.detach())
                        c.clear()
                        if layer_i not in replace_specs:
                            return None
                        o_cf = replace_specs[layer_i](q_t, k_t, v_t)
                        if o_cf is None:
                            return None
                        o_flat = o_cf.transpose(1, 2).reshape(b_sz, t_len, n_q * d_h).to(args[0].dtype)
                        return (o_flat,) + args[1:]
                    return _pre

                stack.callback(
                    ref.o_proj.register_forward_pre_hook(_make_o_pre_hook(li, ref.num_q_heads, ref.head_dim)).remove
                )

            h_out = _extract_last_hidden_v80(model, input_ids)
    finally:
        for m, was_tr in saved_training:
            m.train(was_tr)
    return h_out, captured_qkv


@torch.no_grad()
def compute_dense_vs_bridge_routing_tv_chunk_v80(
    q_ref_slice: Tensor,        # [B, H_q, Q_len, D] dense trajectory query slice
    k_ref: Tensor,              # [B, H_kv, T, D] dense trajectory full keys
    lse_ref_slice: Tensor,      # [B, H_q, Q_len] float64 dense trajectory LSE
    q_br_slice: Tensor,         # [B, H_q, Q_len, D] bridge trajectory query slice
    k_br: Tensor,               # [B, H_kv, T, D] bridge trajectory full keys
    lse_br_slice: Tensor,       # [B, H_q, Q_len] float64 bridge trajectory LSE
    frontier: AdaptiveFrontierV80,
    tree: DyadicMomentTreeV80,
    calib_bias_slice: Tensor | None = None,
    *,
    q_sub: int = 16,
    k_sub: int = 256,
) -> tuple[Tensor, Tensor]:
    """Streamed true dense-vs-bridge routing TV ``0.5 * sum_j |p_dense - p_bridge|`` (ZERO `[B,H,T,T]`, `B11`).

    Uses exact dense softmax for `(q_ref, k_ref)` vs ACTUAL bridge minimax surrogate distribution on closed cells
    `C_t` and exact weights on `E_exact ∪ O_t` for `(q_br, k_br)`! Returns `(tv_sum, tv_count)` scalar tensors.
    """
    b_sz, h_q, q_len, d_h = (int(q_ref_slice.size(s)) for s in range(4))
    h_kv, t_len = int(k_ref.size(1)), int(k_ref.size(2))
    g_rep = h_q // h_kv
    dev = q_ref_slice.device
    br_dt = tree.k_mean.dtype
    scale_f = 1.0 / math.sqrt(float(d_h))
    p_sz, s_len = tree.page_size, tree.sink_len

    tv_sum = torch.zeros((), device=dev, dtype=torch.float64)
    tv_cnt = torch.zeros((), device=dev, dtype=torch.float64)
    if q_len == 0 or t_len == 0:
        return tv_sum, tv_cnt

    # Precompute closed cell page intervals [p_lo, p_hi) for this chunk: [B, H_q, Q_len, F]
    cn = frontier.closed_nodes.clamp(0, tree.n_nodes - 1)
    lvls = tree.node_level[cn]
    loc_i = cn - tree.level_offsets_t[lvls]
    p_lo_all, p_hi_all = loc_i << lvls, (loc_i + 1) << lvls
    cal_all = (
        torch.zeros_like(frontier.closed_lo, dtype=torch.float64)
        if calib_bias_slice is None
        else calib_bias_slice.to(device=dev, dtype=torch.float64)
    )

    qs_step = max(1, min(int(q_sub), q_len))
    ks_step = max(1, min(int(k_sub), max(1, t_len - 1))) if t_len > 1 else 1
    for s0 in range(0, q_len, qs_step):
        s1 = min(q_len, s0 + qs_step)
        ql = s1 - s0
        q_pos = torch.arange(frontier.q_start + s0, frontier.q_start + s1, device=dev, dtype=torch.int64)
        max_k = min(t_len, frontier.q_start + s1)
        qr_s = q_ref_slice[:, :, s0:s1, :].to(torch.float64) * scale_f
        qb_s = q_br_slice[:, :, s0:s1, :].to(br_dt) * scale_f
        lr_s, lb_s = lse_ref_slice[:, :, s0:s1].to(torch.float64), lse_br_slice[:, :, s0:s1].to(torch.float64)
        cv_s = frontier.closed_valid[:, :, s0:s1, :]
        plo_s, phi_s = p_lo_all[:, :, s0:s1, :], p_hi_all[:, :, s0:s1, :]
        lo_s = frontier.closed_lo[:, :, s0:s1, :].to(torch.float64)
        w_s = frontier.closed_width[:, :, s0:s1, :].to(torch.float64).clamp_min(0.0)
        cal_s = cal_all[:, :, s0:s1, :]

        # 2-pass shift-invariant row-max normalization (`B11`: exact 0.0 TV even at -2e29, always in [0, 1]!)
        _ = (lr_s, lb_s)
        f_cnt = int(cv_s.size(-1))
        m_ref = torch.full((b_sz, h_q, ql), -float("inf"), device=dev, dtype=torch.float64)
        m_br = torch.full((b_sz, h_q, ql), -float("inf"), device=dev, dtype=torch.float64)
        z_ref = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64)
        z_br = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64)

        def _tile_scores(
            k0: int, k1: int, _qp: Tensor = q_pos, _ql: int = ql, _qr: Tensor = qr_s, _qb: Tensor = qb_s,
            _fc: int = f_cnt, _plo: Tensor = plo_s, _phi: Tensor = phi_s, _cv: Tensor = cv_s,
            _lo: Tensor = lo_s, _w: Tensor = w_s, _cal: Tensor = cal_s,
        ) -> tuple[Tensor, Tensor, Tensor]:
            kl = k1 - k0
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)
            causal = (k_pos[None, :] <= _qp[:, None]).reshape(1, 1, _ql, kl)
            kr_k, kb_k = k_ref[:, :, k0:k1, :].to(torch.float64), k_br[:, :, k0:k1, :].to(br_dt)
            if g_rep > 1:
                kr_k, kb_k = kr_k.repeat_interleave(g_rep, dim=1), kb_k.repeat_interleave(g_rep, dim=1)
            sc_ref = torch.matmul(_qr.unsqueeze(2), kr_k.unsqueeze(2).transpose(-1, -2)).squeeze(2)
            sc_br = torch.matmul(_qb.unsqueeze(2), kb_k.unsqueeze(2).transpose(-1, -2)).squeeze(2).to(torch.float64)
            p0 = max(0, (k0 - s_len) // p_sz)
            p1 = max(p0, (k1 - 1 - s_len) // p_sz + 1)
            n_p = p1 - p0
            if n_p == 0 or _fc == 0:
                return sc_ref, sc_br, causal
            pg = torch.arange(p0, p1, device=dev, dtype=torch.int64).reshape(1, 1, 1, 1, n_p)
            any_p = torch.zeros((b_sz, h_q, _ql, n_p), device=dev, dtype=torch.bool)
            lo_p = torch.zeros((b_sz, h_q, _ql, n_p), device=dev, dtype=torch.float64)
            w_p, cal_p = torch.zeros_like(lo_p), torch.zeros_like(lo_p)
            for f0 in range(0, _fc, 32):
                f1 = min(_fc, f0 + 32)
                in_b = (
                    _cv[:, :, :, f0:f1, None]
                    & (pg >= _plo[:, :, :, f0:f1, None])
                    & (pg < _phi[:, :, :, f0:f1, None])
                )
                hit_b = in_b.any(dim=3)
                idx_b = (f1 - f0 - 1) - in_b.flip(3).to(torch.uint8).argmax(dim=3)
                lo_p = torch.where(hit_b, torch.gather(_lo[:, :, :, f0:f1], 3, idx_b), lo_p)
                w_p = torch.where(hit_b, torch.gather(_w[:, :, :, f0:f1], 3, idx_b), w_p)
                cal_p = torch.where(hit_b, torch.gather(_cal[:, :, :, f0:f1], 3, idx_b), cal_p)
                any_p = any_p | hit_b
            ge_s = (k_pos >= s_len).reshape(1, 1, 1, kl)
            p_off = ((k_pos - s_len).clamp_min(0) // p_sz - p0).clamp(0, n_p - 1)
            any_k = ge_s & any_p.index_select(-1, p_off)
            fit_k = (
                minimax_fitted_score_v80(lo_p.index_select(-1, p_off), w_p.index_select(-1, p_off), sc_br)
                + cal_p.index_select(-1, p_off)
            )
            return sc_ref, torch.where(any_k, fit_k, sc_br), causal

        for k0 in range(0, max_k, ks_step):
            k1 = min(max_k, k0 + ks_step)
            sc_ref, eff_sc, causal = _tile_scores(k0, k1)
            bh = causal.any(dim=-1)
            ninf_t = torch.full_like(sc_ref, -float("inf"))
            mr_t = torch.where(bh, torch.where(causal, sc_ref, ninf_t).amax(dim=-1), -float("inf"))
            mb_t = torch.where(bh, torch.where(causal, eff_sc, ninf_t).amax(dim=-1), -float("inf"))
            nm_r, nm_b = torch.maximum(m_ref, mr_t), torch.maximum(m_br, mb_t)
            sc_or = torch.where(torch.isfinite(m_ref), torch.exp((m_ref - nm_r).clamp_max(0.0)), 0.0)
            sc_ob = torch.where(torch.isfinite(m_br), torch.exp((m_br - nm_b).clamp_max(0.0)), 0.0)
            z_ref = z_ref * sc_or + torch.where(
                causal, torch.exp((sc_ref - nm_r.unsqueeze(-1)).clamp_max(0.0)), 0.0
            ).sum(dim=-1)
            z_br = z_br * sc_ob + torch.where(
                causal, torch.exp((eff_sc - nm_b.unsqueeze(-1)).clamp_max(0.0)), 0.0
            ).sum(dim=-1)
            m_ref, m_br = nm_r, nm_b

        z_ref_s = z_ref.clamp_min(1.0e-300).unsqueeze(-1)
        z_br_s = z_br.clamp_min(1.0e-300).unsqueeze(-1)
        l1_acc = torch.zeros((b_sz, h_q, ql), device=dev, dtype=torch.float64)
        for k0 in range(0, max_k, ks_step):
            k1 = min(max_k, k0 + ks_step)
            sc_ref, eff_sc, causal = _tile_scores(k0, k1)
            p_dense = torch.where(causal, torch.exp((sc_ref - m_ref.unsqueeze(-1)).clamp_max(0.0)), 0.0) / z_ref_s
            p_bridge = torch.where(causal, torch.exp((eff_sc - m_br.unsqueeze(-1)).clamp_max(0.0)), 0.0) / z_br_s
            l1_acc = l1_acc + (p_dense - p_bridge).abs().sum(dim=-1)

        tv_sum = tv_sum + (0.5 * l1_acc).sum()
        tv_cnt = tv_cnt + float(b_sz * h_q * ql)
    return tv_sum, tv_cnt


@torch.no_grad()
def _evaluate_layer_bridge_diagnostics_v80(
    q_ref: Tensor, k_ref: Tensor, q_br: Tensor, k_br: Tensor, v_br: Tensor,
    *,
    arm: str, layer_idx: int, anchor_layers: tuple[int, ...],
    sink_len: int, local_window: int, page_size: int, middle_b_open: int, anchor_b_open: int,
    tau_wake: float, calib_table: BucketCalibrationTableV80 | None = None,
    token_kl: Tensor | None = None, retrieval_meta: Mapping[str, Any] | None = None, q_chunk: int = 128,
    compute_routing_tv: bool = True,
) -> dict[str, float]:
    """Streamed single-layer wake FN (=0), top-8 firing leak, true routing TV, certs & needle mass (`B04/B08/B11`)."""
    b_sz, h_q, t_len, d_h = (int(q_br.size(s)) for s in range(4))
    dev = q_br.device
    # Shift-invariant, zero-sentinel exact dense reference & bridge firing diagnostics (`B11`: exact even at -2e29!)
    part_ref = _exact_dense_topk_and_smooth_v80(
        q_ref, k_ref, v_br, sink_len=sink_len, local_window=local_window, peak_k=8
    )
    part_br = _exact_dense_topk_and_smooth_v80(
        q_br, k_br, v_br, sink_len=sink_len, local_window=local_window, peak_k=8
    )
    fire_true = (part_br["m_pk"] >= float(tau_wake)) & (part_br["h1_rem"] <= 2.0)
    top_idx8 = part_br["top_idx"]
    p_pk8 = part_br["p_pk"]
    h_kv = int(k_br.size(1))
    g_rep = h_q // h_kv
    scale_f = 1.0 / math.sqrt(float(d_h))

    if token_kl is not None:
        w_tok = token_kl.reshape(b_sz, 1, t_len).expand(b_sz, h_q, t_len).to(torch.float64).clamp_min(0.0)
    else:
        w_tok = torch.ones((b_sz, h_q, t_len), device=dev, dtype=torch.float64)

    acc_keys = (
        "alarm_fn", "fire_cnt", "wake_sum", "wake_cnt", "kl_miss", "kl_tot", "tv_sum", "tv_cnt",
        "eps_sum", "eps_max", "w_sum", "cell_cnt", "open_sum", "closed_sum", "q_cnt",
        "lse_max_err", "nm_bridge_sum", "nm_dense_sum",
    )
    acc: dict[str, Tensor] = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in acc_keys}

    # Resolve target positions for retrieval needle mass (handles both single-hop & two-hop!)
    ret_qp: int | None = None
    ret_targets: list[int] = []
    if retrieval_meta is not None and "query_pos" in retrieval_meta and "needle_pos" in retrieval_meta:
        qp_v, np_v = retrieval_meta["query_pos"], retrieval_meta["needle_pos"]
        if type(qp_v) is int and type(np_v) is int and 0 <= np_v < qp_v < t_len:
            ret_qp = qp_v
            ret_targets.append(np_v)
            h2_v = retrieval_meta.get("hop2_pos")
            if type(h2_v) is int and 0 <= h2_v < qp_v < t_len and h2_v != np_v:
                ret_targets.append(h2_v)

    c_layer = calib_table.c_table.get(int(layer_idx)) if (arm == "A8" and calib_table is not None) else None
    b_edges = calib_table.bucket_edges if calib_table is not None else DEFAULT_WIDTH_BUCKET_EDGES_V80
    tree_ref_holder: list[DyadicMomentTreeV80] = []

    def _on_chunk(
        q0: int,
        q1: int,
        _cover: PerQueryCoverV80,
        fr: AdaptiveFrontierV80,
        out_c: dict[str, Tensor],
        cal_b: Tensor | None,
    ) -> None:
        tree_t = tree_ref_holder[0]
        ft_c = fire_true[:, :, q0:q1]
        al_c = fr.alarm_mask
        acc["alarm_fn"] += (ft_c & (~al_c)).to(torch.float64).sum()
        acc["fire_cnt"] += ft_c.to(torch.float64).sum()
        acc["wake_sum"] += al_c.to(torch.float64).sum()
        acc["wake_cnt"] += float(al_c.numel())

        # Multi-peak top-8 firing leakage (`B11`): share of top-8 dense mass still trapped in closed cells!
        cn = fr.closed_nodes.clamp(0, tree_t.n_nodes - 1)
        lvls = tree_t.node_level[cn]
        loc_i = cn - tree_t.level_offsets_t[lvls]
        tlo = tree_t.sink_len + (loc_i << lvls) * tree_t.page_size   # [B, H_q, ql, F]
        thi = tree_t.sink_len + ((loc_i + 1) << lvls) * tree_t.page_size
        idx8_c = top_idx8[:, :, q0:q1, :]                             # [B, H_q, ql, K]
        p8_c = p_pk8[:, :, q0:q1, :]                                  # [B, H_q, ql, K]
        pk_in_closed = (
            fr.closed_valid.unsqueeze(-2)
            & (idx8_c.unsqueeze(-1) >= tlo.unsqueeze(-2))
            & (idx8_c.unsqueeze(-1) < thi.unsqueeze(-2))
        ).any(dim=-1) & (idx8_c >= 0)                                 # [B, H_q, ql, K]
        p8_tot = p8_c.sum(dim=-1).clamp_min(1.0e-300)
        missed_frac = torch.where(
            p8_c.sum(dim=-1) > 0.0, torch.where(pk_in_closed, p8_c, 0.0).sum(dim=-1) / p8_tot, 0.0
        )
        wt_c = w_tok[:, :, q0:q1]
        acc["kl_tot"] += (wt_c * ft_c.to(torch.float64)).sum()
        acc["kl_miss"] += (wt_c * ft_c.to(torch.float64) * missed_frac).sum()

        # True dense-vs-bridge routing TV on chunk [q0:q1] (`B11`, skipped when caller discards TV!)
        if compute_routing_tv:
            tv_s, tv_n = compute_dense_vs_bridge_routing_tv_chunk_v80(
                q_ref[:, :, q0:q1, :], k_ref, part_ref["lse_all"][:, :, q0:q1],
                q_br[:, :, q0:q1, :], k_br, out_c["lse_out"],
                fr, tree_t, calib_bias_slice=cal_b,
            )
            acc["tv_sum"] += tv_s
            acc["tv_cnt"] += tv_n

        # Chunked FP64 certificate widths (`B08`)
        w_cl = fr.closed_width.to(torch.float64).clamp_min(0.0)
        _, gap_cl = minimax_alpha_and_gap_v80(w_cl)
        eps_cl = 0.5 * gap_cl
        cv = fr.closed_valid
        acc["eps_sum"] += torch.where(cv, eps_cl, 0.0).sum()
        acc["eps_max"] = torch.maximum(acc["eps_max"], torch.where(cv, eps_cl, 0.0).amax())
        acc["w_sum"] += torch.where(cv, w_cl, 0.0).sum()
        acc["cell_cnt"] += cv.to(torch.float64).sum()
        acc["open_sum"] += fr.open_valid.to(torch.float64).sum()
        acc["closed_sum"] += cv.to(torch.float64).sum()
        acc["q_cnt"] += float(b_sz * h_q * (q1 - q0))
        lse_err_c = (out_c["lse_out"].to(torch.float64) - part_br["lse_all"][:, :, q0:q1]).abs().amax()
        acc["lse_max_err"] = torch.maximum(acc["lse_max_err"], lse_err_c)

        # Matched shift-invariant needle mass if query_pos lies inside [q0, q1) (`B04`, `B11`)
        if ret_qp is not None and q0 <= ret_qp < q1:
            for tp in ret_targets:
                k_tp_ref = k_ref[:, :, tp, :].to(torch.float64)
                if g_rep > 1:
                    k_tp_ref = k_tp_ref.repeat_interleave(g_rep, dim=1)
                sc_tp = (q_ref[:, :, ret_qp, :].to(torch.float64) * k_tp_ref).sum(dim=-1) * scale_f
                dense_nm = (
                    torch.exp((sc_tp - part_ref["m_all"][:, :, ret_qp]).clamp_max(0.0))
                    / part_ref["z_all"][:, :, ret_qp].clamp_min(1.0e-300)
                )
                bridge_nm = compute_bridge_needle_mass_v80(
                    q_br, k_br, out_c["lse_out"], fr, tree_t,
                    query_pos=ret_qp, target_pos=tp, calib_layer=c_layer, bucket_edges=b_edges,
                    m_bridge=out_c.get("m_out"), l_bridge=out_c.get("l_out"),
                )
                acc["nm_dense_sum"] += dense_nm.sum()
                acc["nm_bridge_sum"] += bridge_nm.sum()

    tree_ref_holder.append(build_dyadic_moment_tree_v80(k_br, v_br, sink_len=sink_len, page_size=page_size))
    b_res = compute_bridge_arm_layer_output_v80(
        arm, q_br, k_br, v_br,
        layer_idx=layer_idx, anchor_layers=anchor_layers,
        sink_len=sink_len, local_window=local_window, page_size=page_size,
        middle_b_open=middle_b_open, anchor_b_open=anchor_b_open,
        tau_wake=tau_wake, calib_table=calib_table,
        use_cuda_graph=False, q_chunk=q_chunk, chunk_callback=_on_chunk,
    )
    c_abs_max = _scalar_f64(b_res["calib_abs_max_tensor"]) if "calib_abs_max_tensor" in b_res else 0.0
    cell_denom = max(1.0, _scalar_f64(acc["cell_cnt"]))
    q_denom = max(1.0, _scalar_f64(acc["q_cnt"]))
    out: dict[str, float] = {
        "alarm_fn_count": _scalar_f64(acc["alarm_fn"]),
        "fire_count": _scalar_f64(acc["fire_cnt"]),
        "alarm_wake_rate": _scalar_f64(acc["wake_sum"]) / max(1.0, _scalar_f64(acc["wake_cnt"])),
        "budget_kl_fire_missed": _scalar_f64(acc["kl_miss"]),
        "budget_kl_fire_total": _scalar_f64(acc["kl_tot"]),
        "routing_tv_sum": _scalar_f64(acc["tv_sum"]),
        "routing_tv_count": _scalar_f64(acc["tv_cnt"]),
        "eps_mean": _scalar_f64(acc["eps_sum"]) / cell_denom,
        "eps_max": _scalar_f64(acc["eps_max"]),
        "eps_post_calib_max": _scalar_f64(acc["eps_max"]) + c_abs_max,
        "width_mean": _scalar_f64(acc["w_sum"]) / cell_denom,
        "open_pages_mean": _scalar_f64(acc["open_sum"]) / q_denom,
        "closed_cells_mean": _scalar_f64(acc["closed_sum"]) / q_denom,
        "lse_max_abs_err": _scalar_f64(acc["lse_max_err"]),
    }
    if ret_qp is not None and ret_targets:
        out["needle_mass_dense_sum"] = _scalar_f64(acc["nm_dense_sum"])
        out["needle_mass_bridge_sum"] = _scalar_f64(acc["nm_bridge_sum"])
    return out


def _finite_nonneg(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def _make_gate(val: Any, threshold: Any, *, evaluated: bool, passed: bool | None) -> dict[str, Any]:
    st = "unevaluated" if not evaluated else ("pass" if passed is True else "fail")
    return {
        "value": val, "threshold": threshold, "evaluated": bool(evaluated),
        "status": st, "pass": passed if evaluated else None,
    }


def evaluate_stage4_acceptance_gates_v80(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate all 11 falsifiable Stage 4 acceptance gates from Astra §7.4 with ZERO vacuous bypasses (`B03/B10`)."""
    arms = summary.get("arms", {})
    cfg = summary.get("config", {}) if isinstance(summary.get("config"), Mapping) else {}
    cal = summary.get("calibration", {})
    cal_cnt = _finite_nonneg(cal.get("total_count")) if isinstance(cal, Mapping) else None
    cal_disj_ok = summary.get("cal_eval_disjoint_verified") is True
    cal_fitted = (
        isinstance(cal, Mapping) and (cal.get("fitted") is True)
        and (cal_cnt is not None and cal_cnt > 0.0) and cal_disj_ok
    )
    diag = summary.get("diagnostics", {}) if isinstance(summary.get("diagnostics"), Mapping) else {}
    diag_is_a8 = diag.get("evaluated_arm") == "A8"
    closed_mean = _finite_nonneg(diag.get("closed_cells_mean"))
    has_closed_ev = closed_mean is not None and closed_mean > 0.0

    a3_rec = arms.get("A3") if isinstance(arms, Mapping) else None
    a4_rec = arms.get("A4") if isinstance(arms, Mapping) else None
    a8_rec = arms.get("A8") if isinstance(arms, Mapping) else None

    a3_mean = _finite_nonneg(a3_rec.get("mean_terminal_kl")) if isinstance(a3_rec, Mapping) else None
    a4_mean = _finite_nonneg(a4_rec.get("mean_terminal_kl")) if isinstance(a4_rec, Mapping) else None
    a8_valid_ev = cal_fitted and diag_is_a8 and has_closed_ev and isinstance(a8_rec, Mapping)
    a8_mean = _finite_nonneg(a8_rec.get("mean_terminal_kl")) if a8_valid_ev else None
    a8_worst = _finite_nonneg(a8_rec.get("worst_domain_terminal_kl")) if a8_valid_ev else None
    norm_delta = abs(a4_mean - a3_mean) if (a4_mean is not None and a3_mean is not None) else None

    alarm_fn = _finite_nonneg(diag.get("sound_alarm_fn_total"))
    fire_total = _finite_nonneg(diag.get("fire_total"))
    fire_leak = _finite_nonneg(diag.get("budget_truncated_kl_firing_leak"))
    kl_fire_tot = _finite_nonneg(diag.get("budget_kl_fire_total"))
    routing_tv = _finite_nonneg(diag.get("mean_downstream_routing_tv"))
    routing_tv_cnt = _finite_nonneg(diag.get("routing_tv_count"))
    md_ratio = _finite_nonneg(diag.get("multidecoy_needle_mass_ratio_vs_dense"))
    md_dense = _finite_nonneg(diag.get("multidecoy_needle_mass_dense_sum"))
    th_ratio = _finite_nonneg(diag.get("two_hop_needle_mass_ratio_vs_dense"))
    th_dense = _finite_nonneg(diag.get("two_hop_needle_mass_dense_sum"))
    th_eval_flag = (
        cal_disj_ok and (diag.get("two_hop_evaluated") is True)
        and (diag.get("two_hop_distinct_from_multidecoy") is True)
    )

    raw_parity = summary.get("exact_cell_parity_ok")
    parity_is_bool = type(raw_parity) is bool
    parity_val = raw_parity if parity_is_bool else None

    # Gate 11 MUST be backed by structured experiment-bound free_generation_evidence (`B03`: full config binding!)
    fg_ev = summary.get("free_generation_evidence")
    fg_d = _finite_nonneg(fg_ev.get("dense_pass_rate")) if isinstance(fg_ev, Mapping) else None
    fg_b = _finite_nonneg(fg_ev.get("bridge_pass_rate")) if isinstance(fg_ev, Mapping) else None
    fg_np = fg_ev.get("num_prompts") if isinstance(fg_ev, Mapping) else None
    fg_nr = fg_ev.get("no_regression") if isinstance(fg_ev, Mapping) else None
    fg_cfg_keys = ("seq_len", "sink_len", "local_window", "page_size", "middle_b_open", "anchor_b_open")
    fg_cfg_ok = isinstance(fg_ev, Mapping) and all(
        type(cfg.get(k)) is int and type(fg_ev.get(k)) is int and fg_ev.get(k) == cfg.get(k) for k in fg_cfg_keys
    )
    fg_eval = (
        fg_cfg_ok and diag_is_a8 and isinstance(fg_ev, Mapping) and fg_ev.get("evaluated_arm") == "A8"
        and type(fg_np) is int and fg_np >= 1 and type(fg_nr) is bool
        and fg_d is not None and fg_b is not None and fg_d <= 1.0 and fg_b <= 1.0
    )
    fg_pass = (
        (fg_nr is True) and (fg_b >= fg_d - 1.0e-12)
        if (fg_eval and fg_b is not None and fg_d is not None)
        else None
    )

    def _ev_le(v: float | None, thr: float, cond: bool = True) -> dict[str, Any]:
        ok = cond and v is not None
        return _make_gate(v, thr, evaluated=ok, passed=(ok and v <= thr) if v is not None else False)

    def _ev_ge(v: float | None, thr: float, cond: bool = True) -> dict[str, Any]:
        ok = cond and v is not None
        return _make_gate(v, thr, evaluated=ok, passed=(ok and v >= thr) if v is not None else False)

    a3_ok = a3_mean is not None
    gates: dict[str, Any] = {
        "calibrated_terminal_kl_le_0p10": _ev_le(a8_mean, 0.10),
        "worst_domain_terminal_kl_le_0p20": _ev_le(a8_worst, 0.20),
        "smooth_only_exact_norm_kl_lt_0p10": _make_gate(
            a3_mean, 0.10, evaluated=a3_ok, passed=(a3_mean < 0.10) if a3_mean is not None else False
        ),
        "normalizer_intervention_abs_delta_kl_le_0p02": _ev_le(norm_delta, 0.02),
        "sound_geometric_alarm_fn_eq_0": _ev_le(alarm_fn, 0.0, fire_total is not None and fire_total > 0.0),
        "budget_truncated_kl_firing_leak_le_0p05": _ev_le(
            fire_leak, 0.05, kl_fire_tot is not None and kl_fire_tot > 0.0
        ),
        "mean_downstream_routing_tv_le_0p08": _ev_le(
            routing_tv, 0.08, routing_tv_cnt is not None and routing_tv_cnt > 0.0
        ),
        "multidecoy_needle_mass_ge_0p95_dense": _ev_ge(md_ratio, 0.95, md_dense is not None and md_dense > 1.0e-12),
        "two_hop_needle_mass_ge_0p95_dense": _ev_ge(
            th_ratio, 0.95, th_eval_flag and th_dense is not None and th_dense > 1.0e-12
        ),
        "exact_cell_parity_ok": _make_gate(parity_val, True, evaluated=parity_is_bool, passed=(parity_val is True)),
        "protected_free_generation_no_regression": _make_gate(
            fg_pass if fg_eval else None, True, evaluated=fg_eval, passed=fg_pass
        ),
    }
    gates["offline_10_gates_passed"] = all(gates[k]["pass"] is True for k in _OFFLINE_10_GATE_NAMES)
    gates["unevaluated_gates"] = [k for k in _ALL_11_GATE_NAMES if not gates[k]["evaluated"]]
    gates["all_gates_passed"] = all(gates[k]["pass"] is True for k in _ALL_11_GATE_NAMES)
    return gates
