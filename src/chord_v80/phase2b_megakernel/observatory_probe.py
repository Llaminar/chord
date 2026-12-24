# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streaming white-box retrieval probe for Phase 2B (#66 & #67/#68) — <= 50 MiB scratch at 128K+."""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.competency_eval.retrieval_diagnostics import (
    TreeLevelEnvelopeV80,
    _vector_rel_l2_cos_f64_v80,
    aggregate_retrieval_diagnostics_v80,
    build_token_span_mask_v80,
    compute_envelope_slack_for_level_v80,
    compute_next_token_logit_kl_v80,
)
from chord_v80.phase2b_megakernel import megakernel_ops as _mops
from chord_v80.phase2b_megakernel import qwen2_adapter as _q2a
from chord_v80.phase2b_megakernel.key_envelope import (
    build_key_envelope_basis_v80,
    score_tree_nodes_m66_v80,
    select_m66_frontier_ref_v80,
)
from chord_v80.phase2b_megakernel.m67_m68_cert import (
    eval_bennett_closed_cell_m68_v80,
    score_tree_nodes_m67_v80,
    select_m67_m68_frontier_ref_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import eval_lean_m63_closed_cell_v80

__all__ = [
    "HFLongContextSpecV80", "PROBE_KV_CHUNK_TOKENS_V80", "calibrate_kv_anchor_and_basis_v80",
    "collect_phase2b_whitebox_probe_v80", "format_observatory_l4_commands_v80",
    "inspect_hf_long_context_config_v80",
]

PROBE_KV_CHUNK_TOKENS_V80: int = 8192


def _select_probe_layers_v80(n_layers: int, probe_layers: Sequence[int] | None) -> list[int]:
    if probe_layers is not None:
        return sorted({int(i) for i in probe_layers if 0 <= int(i) < n_layers})
    if n_layers <= 4:
        return list(range(n_layers))
    return sorted({0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1})


@torch.no_grad()
def _gather_kv_tokens_f32_v80(st: Any, hkvi: int, tok_idx: Tensor) -> tuple[Tensor, Tensor]:
    """Gather arbitrary token indices for 1 KV head in FP32 without materializing full `[T, D]` (0 FakeCUDA traps)."""
    flat = tok_idx.reshape(-1)
    k_raw = st.k_buf[0, hkvi].index_select(0, flat).to(torch.float32)
    v_raw = st.v_buf[0, hkvi].index_select(0, flat).to(torch.float32)
    if st.kv_quant == "int8":
        k_raw = k_raw * st.k_scale[0, hkvi].index_select(0, flat).to(torch.float32).unsqueeze(-1)
        v_raw = v_raw * st.v_scale[0, hkvi].index_select(0, flat).to(torch.float32).unsqueeze(-1)
    return k_raw.reshape(*tok_idx.shape, st.head_dim), v_raw.reshape(*tok_idx.shape, st.head_dim)


@torch.no_grad()
def _online_softmax_update_f64_v80(
    m_run: Tensor, l_run: Tensor, out_num: Tensor, sc_ck: Tensor, v_ck: Tensor, h_kv: int, g_rep: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact FP64 streaming online-softmax block step (0 FakeCUDA traps, O(chunk) scratch)."""
    sc64 = sc_ck.to(torch.float64)
    m_new = torch.maximum(m_run, sc64.amax(dim=-1))
    a_old = torch.where(torch.isfinite(m_run), torch.exp(m_run - m_new), torch.zeros_like(m_run))
    w_ck = torch.exp(sc64 - m_new.unsqueeze(-1))
    l_new = l_run * a_old + w_ck.sum(dim=-1)
    ck = int(sc_ck.size(-1))
    out_add = torch.matmul(w_ck.reshape(h_kv, g_rep, ck), v_ck.to(torch.float64)).reshape(int(sc_ck.size(0)), -1)
    return m_new, l_new, out_num * a_old.unsqueeze(-1) + out_add


@torch.no_grad()
def _compute_sparse_chord_out_and_frontier_v80(
    q_sc: Tensor, st: Any, q_pos: int, t_len: int, sp_cfg: Any, g_rep: int, hbo: Tensor
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Evaluate exact Phase 2B sparse attention + opened masks using ONLY sink/local/opened KV (`<= 3 MiB`!)."""
    dev, (h_q, d_h) = q_sc.device, (int(q_sc.size(0)), int(q_sc.size(1)))
    n_rem_pg = max(0, (q_pos - sp_cfg.local_window + 1 - sp_cfg.sink_len) // sp_cfg.page_size)
    loc_start = sp_cfg.sink_len + n_rem_pg * sp_cfg.page_size
    m_acc = torch.full((h_q,), -float("inf"), device=dev, dtype=torch.float32)
    z_acc = torch.zeros((h_q,), device=dev, dtype=torch.float32)
    y_acc = torch.zeros((h_q, d_h), device=dev, dtype=torch.float32)
    z0, ninf0 = torch.zeros((), device=dev, dtype=torch.float32), torch.full((), -float("inf"), device=dev)

    for t_lo, t_hi in ((0, min(sp_cfg.sink_len, t_len)), (loc_start, t_len)):
        if t_hi <= t_lo:
            continue
        k_sl, v_sl = st.read_kv_slice(t_lo, t_hi, dtype=torch.float32)
        ks = k_sl[0].repeat_interleave(g_rep, dim=0)
        vs = v_sl[0].repeat_interleave(g_rep, dim=0)
        sc = torch.einsum("hd,htd->ht", q_sc, ks)
        m_new = torch.maximum(m_acc, sc.amax(dim=-1))
        a_old = torch.where(torch.isfinite(m_acc), torch.exp((m_acc - m_new).clamp_max(0.0)), z0)
        w_b = torch.exp((sc - m_new.unsqueeze(-1)).clamp_max(0.0))
        z_acc = z_acc * a_old + w_b.sum(dim=-1)
        y_acc = y_acc * a_old.unsqueeze(-1) + torch.einsum("ht,htd->hd", w_b, vs)
        m_acc = m_new

    opened_mask = torch.zeros((h_q, t_len), device=dev, dtype=torch.bool)
    opened_mask[:, : min(sp_cfg.sink_len, t_len)] = True
    opened_mask[:, loc_start:t_len] = True
    op_lv0: Tensor | None = None
    if n_rem_pg > 0:
        qn_all = torch.sqrt((q_sc * q_sc).sum(dim=-1).clamp_min(0.0))
        u_all, wk_all, anc_all = st.u_basis.float(), st.w_k_basis.float(), st.k_anchor.float()
        use_m67 = (sp_cfg.envelope_mode == "m67_m68") and (st.envelope_mode == "m67_m68")
        p_offs = torch.arange(sp_cfg.page_size, device=dev, dtype=torch.int64)
        op_lv0 = torch.zeros((h_q, n_rem_pg), device=dev, dtype=torch.bool)
        for hqi in range(h_q):
            hkvi, qv, qn_t, b_op_t = hqi // g_rep, q_sc[hqi], qn_all[hqi], hbo[hqi]
            if use_m67:
                op_pg, op_val, cl_nids, cl_val = select_m67_m68_frontier_ref_v80(
                    st, 0, hkvi, n_rem_pg, qv, qn_t, b_op_t, beam_width=sp_cfg.beam_width,
                    max_splits=sp_cfg.max_splits, tail_eps=sp_cfg.tail_eps, base_m=m_acc[hqi], base_z=z_acc[hqi],
                    hybrid_routing=sp_cfg.m67_hybrid_routing,
                )
            else:
                op_pg, op_val, cl_nids, cl_val = select_m66_frontier_ref_v80(
                    st, 0, hkvi, n_rem_pg, qv, qn_t, wk_all[hkvi], anc_all[hkvi], b_op_t,
                    beam_width=sp_cfg.beam_width, max_splits=sp_cfg.max_splits,
                )
            for pg_i in op_pg[op_val].tolist():
                p_idx = int(pg_i)
                if 0 <= p_idx < n_rem_pg:
                    op_lv0[hqi, p_idx] = True
                p_lo = sp_cfg.sink_len + p_idx * sp_cfg.page_size
                opened_mask[hqi, p_lo : min(t_len, p_lo + sp_cfg.page_size)] = True

            tok_m = (sp_cfg.sink_len + op_pg.unsqueeze(-1) * sp_cfg.page_size + p_offs.unsqueeze(0)).clamp(
                0, max(0, t_len - 1)
            )
            ks_o, vs_o = _gather_kv_tokens_f32_v80(st, hkvi, tok_m)
            sc_o = torch.where(op_val.unsqueeze(-1), torch.matmul(ks_o, qv), ninf0)
            m_old = m_acc[hqi]
            m_new = torch.maximum(m_old, sc_o.amax())
            a_old = torch.where(torch.isfinite(m_old), torch.exp((m_old - m_new).clamp_max(0.0)), z0)
            w_o = torch.where(op_val.unsqueeze(-1), torch.exp((sc_o - m_new).clamp_max(0.0)), z0)
            z_acc[hqi] = z_acc[hqi] * a_old + w_o.sum()
            y_acc[hqi] = y_acc[hqi] * a_old + torch.einsum("np,npd->d", w_o, vs_o)
            m_acc[hqi] = m_new

            cl_safe = cl_nids.clamp(0, st.n_nodes - 1)
            kmn = st.k_min[0, hkvi].index_select(0, cl_safe).float()
            kmx = st.k_max[0, hkvi].index_select(0, cl_safe).float()
            km = st.k_mean[0, hkvi].index_select(0, cl_safe).float()
            rad = st.radius[0, hkvi].index_select(0, cl_safe).float()
            cnt_g = st.counts[0, hkvi].index_select(0, cl_safe).float()
            vsm = st.v_sum[0, hkvi].index_select(0, cl_safe).float()
            rho_g = st.rho_perp[0, hkvi].index_select(0, cl_safe).float()
            vnm_g = st.v_norm_max[0, hkvi].index_select(0, cl_safe).float()
            q_exp = qv.unsqueeze(0).expand(int(cl_safe.size(0)), -1)
            bar_x = (q_exp * km).sum(dim=-1)
            dot_eps = (float(d_h + 2) * 1.1920929e-7) * (q_exp.abs() * torch.maximum(kmn.abs(), kmx.abs())).sum(dim=-1)
            lo_x = (q_exp * torch.where(q_exp >= 0.0, kmn, kmx)).sum(dim=-1) - dot_eps
            hi_x = (q_exp * torch.where(q_exp >= 0.0, kmx, kmn)).sum(dim=-1) + dot_eps
            if use_m67:
                off_t = st.level_offsets_t
                cl_lvs = ((cl_safe.unsqueeze(1) >= off_t.unsqueeze(0)).to(torch.int64).sum(dim=1) - 1).clamp(
                    0, st.num_levels - 1
                )
                u67_cl, _, _ = score_tree_nodes_m67_v80(st, 0, hkvi, cl_safe, cl_lvs, qv, qn_t)
                hi_x = torch.minimum(hi_x, u67_cl)
            v_mean = vsm / cnt_g.clamp_min(1.0).unsqueeze(-1)
            has_cr = (cl_safe >= st.cross_start_offset) & (st.n_cross_nodes > 0)
            c_slots = (cl_safe - st.cross_start_offset).clamp(0, max(0, st.n_cross_nodes - 1))
            r_g = st.r_proj_hi[0, hkvi].index_select(0, c_slots).float()
            u_g = u_all[hkvi].unsqueeze(0).expand(int(cl_safe.size(0)), -1, -1)
            m_cert, y_proj, _ = eval_lean_m63_closed_cell_v80(
                q_exp, r_g, u_g, v_mean, cnt_g, lo_x, bar_x, (hi_x - lo_x).clamp_min(0.0), rad, rho_g, vnm_g,
                proj_err_thresh=sp_cfg.proj_err_thresh,
            )
            if use_m67 and sp_cfg.bennett_closed_cells:
                cp_g = st.cov_proj[0, hkvi].index_select(0, cl_safe).float()
                vp_g = st.var_perp[0, hkvi].index_select(0, cl_safe).float()
                _, _, m_cert = eval_bennett_closed_cell_m68_v80(q_exp, wk_all[hkvi], cp_g, vp_g, bar_x, lo_x, hi_x)
            y_cell = torch.where(has_cr.unsqueeze(-1), y_proj, v_mean)
            m_cl = torch.where(cl_val, m_cert, ninf0)
            m_old = m_acc[hqi]
            m_new = torch.maximum(m_old, m_cl.amax())
            a_old = torch.where(torch.isfinite(m_old), torch.exp((m_old - m_new).clamp_max(0.0)), z0)
            w_pr = torch.where(cl_val, cnt_g * torch.exp((m_cl - m_new).clamp_max(0.0)), z0)
            z_acc[hqi] = z_acc[hqi] * a_old + w_pr.sum()
            y_acc[hqi] = y_acc[hqi] * a_old + torch.matmul(w_pr, y_cell)
            m_acc[hqi] = m_new

    va_q = st.v_kv_anchor.to(device=dev, dtype=torch.float32).repeat_interleave(g_rep, dim=0)
    return (y_acc / z_acc.clamp_min(1.0e-20).unsqueeze(-1)) + va_q, opened_mask, op_lv0


@torch.no_grad()
def _diagnose_layer_streaming_v80(
    layer_idx: int,
    q_sc: Tensor,
    st: Any,
    t_len: int,
    chord_out: Tensor,
    opened_mask: Tensor,
    needle_mask: Tensor,
    decoy_mask: Tensor | None,
    tree_nodes: Sequence[TreeLevelEnvelopeV80],
    *,
    kv_chunk_size: int = PROBE_KV_CHUNK_TOKENS_V80,
    violation_tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Stream exact FP64 reference attention & envelope slack in `kv_chunk_size` blocks (`<= 48 MiB` at 128K!)."""
    dev, (h_q, d_h) = q_sc.device, (int(q_sc.size(0)), int(q_sc.size(1)))
    h_kv = int(st.num_kv_heads)
    g_rep = h_q // h_kv
    ck_sz = max(64, int(kv_chunk_size))
    q_g = q_sc.to(torch.float32).reshape(h_kv, g_rep, d_h)
    logits_full = torch.empty((h_q, t_len), device=dev, dtype=torch.float32)
    m_run = torch.full((h_q,), -float("inf"), device=dev, dtype=torch.float64)
    l_run = torch.zeros((h_q,), device=dev, dtype=torch.float64)
    out_num = torch.zeros((h_q, d_h), device=dev, dtype=torch.float64)

    for t0 in range(0, t_len, ck_sz):
        t1 = min(t_len, t0 + ck_sz)
        k_ck, v_ck = st.read_kv_slice(t0, t1, dtype=torch.float32)
        sc_ck = torch.matmul(q_g, k_ck[0].transpose(-1, -2)).reshape(h_q, t1 - t0)
        logits_full[:, t0:t1] = sc_ck
        m_run, l_run, out_num = _online_softmax_update_f64_v80(m_run, l_run, out_num, sc_ck, v_ck[0], h_kv, g_rep)
        del k_ck, v_ck, sc_ck

    va_q64 = st.v_kv_anchor.to(device=dev, dtype=torch.float64).repeat_interleave(g_rep, dim=0)
    out_ref = (out_num / l_run.clamp_min(1.0e-300).unsqueeze(-1)) + va_q64
    lse = m_run + torch.log(l_run.clamp_min(1.0e-300))
    n_tot = torch.zeros((h_q,), device=dev, dtype=torch.float64)
    n_open = torch.zeros((h_q,), device=dev, dtype=torch.float64)
    d_tot = torch.zeros((h_q,), device=dev, dtype=torch.float64) if decoy_mask is not None else None
    d_open = torch.zeros((h_q,), device=dev, dtype=torch.float64) if decoy_mask is not None else None
    for t0 in range(0, t_len, ck_sz):
        t1 = min(t_len, t0 + ck_sz)
        p_ck = torch.exp(logits_full[:, t0:t1].to(torch.float64) - lse.unsqueeze(-1))
        nm_ck, om_ck = needle_mask[t0:t1].unsqueeze(0), opened_mask[:, t0:t1]
        n_tot = n_tot + (p_ck * nm_ck.to(torch.float64)).sum(dim=-1)
        n_open = n_open + (p_ck * (nm_ck & om_ck).to(torch.float64)).sum(dim=-1)
        if decoy_mask is not None and d_tot is not None and d_open is not None:
            dm_ck = decoy_mask[t0:t1].unsqueeze(0)
            d_tot = d_tot + (p_ck * dm_ck.to(torch.float64)).sum(dim=-1)
            d_open = d_open + (p_ck * (dm_ck & om_ck).to(torch.float64)).sum(dim=-1)

    n_closed = (n_tot - n_open).clamp_min(0.0)
    n_rec = torch.where(
        n_tot > 1.0e-12, (n_open / n_tot.clamp_min(1.0e-30)).clamp(0.0, 1.0), torch.ones_like(n_tot)
    )
    open_frac = opened_mask.to(torch.float64).mean(dim=-1)
    rel_l2, cos_v = _vector_rel_l2_cos_f64_v80(out_ref, chord_out.to(device=dev))
    has_int8 = st.kv_quant == "int8"

    per_head: list[dict[str, Any]] = []
    for h in range(h_q):
        rec: dict[str, Any] = {
            "layer_idx": int(layer_idx), "head_idx": h,
            "open_token_fraction": float(open_frac[h].item()),
            "needle_mass_total_bf16": float(n_tot[h].item()),
            "needle_mass_opened_bf16": float(n_open[h].item()),
            "needle_mass_closed_bf16": float(n_closed[h].item()),
            "needle_mass_recall_bf16": float(n_rec[h].item()),
            "attn_out_rel_l2_vs_bf16": float(rel_l2[h].item()),
            "attn_out_cos_vs_bf16": float(cos_v[h].item()),
        }
        if d_tot is not None and d_open is not None:
            rec["decoy_mass_total_bf16"] = float(d_tot[h].item())
            rec["decoy_mass_opened_bf16"] = float(d_open[h].item())
        if has_int8:
            # Note: streaming probe compares sparse vs exact over the same dequantized INT8 KV cache;
            # cross-precision BF16-vs-INT8 delta fields are placeholder zeros (not measured in single-cache probe).
            rec.update({
                "needle_mass_total_int8": float(n_tot[h].item()),
                "needle_mass_recall_int8": float(n_rec[h].item()),
                "attn_out_rel_l2_vs_int8_kv": float(rel_l2[h].item()),
                "attn_out_cos_vs_int8_kv": float(cos_v[h].item()),
                "int8_vs_bf16_attn_out_rel_l2": 0.0,
                "int8_vs_bf16_attn_kl": 0.0,
                "int8_vs_bf16_attn_tv": 0.0,
            })
        per_head.append(rec)

    tree_lv = [
        compute_envelope_slack_for_level_v80(
            logits_full, env, needle_token_mask=needle_mask, violation_tol=violation_tol
        )
        for env in tree_nodes
    ]
    del logits_full
    tot_n_mass = float(n_tot.sum().item())
    weighted_rec = float(n_open.sum().item()) / tot_n_mass if tot_n_mass > 1.0e-12 else 1.0
    layer_out: dict[str, Any] = {
        "layer_idx": int(layer_idx), "num_q_heads": h_q, "seq_len": t_len, "has_int8_kv_control": has_int8,
        "mean_open_token_fraction": float(open_frac.mean().item()),
        "total_needle_mass_bf16": tot_n_mass,
        "mean_needle_mass_recall_bf16": float(n_rec.mean().item()),
        "weighted_needle_mass_recall_bf16": max(0.0, min(1.0, weighted_rec)),
        "mean_attn_out_rel_l2_vs_bf16": float(rel_l2.mean().item()),
        "max_attn_out_rel_l2_vs_bf16": float(rel_l2.amax().item()),
        "per_head": per_head, "tree_levels_vs_bf16": tree_lv,
    }
    if has_int8:
        layer_out["mean_attn_out_rel_l2_vs_int8_kv"] = float(rel_l2.mean().item())
        layer_out["mean_int8_vs_bf16_attn_out_rel_l2"] = 0.0
        layer_out["mean_int8_vs_bf16_attn_kl"] = 0.0
        layer_out["tree_levels_vs_int8_kv"] = tree_lv
    return layer_out


@torch.no_grad()
def collect_phase2b_whitebox_probe_v80(
    runner: _q2a.Phase2BQwen2RunnerV80,
    input_ids: Tensor,
    *,
    needle_token_spans: Sequence[tuple[int, int]] = (),
    decoy_token_spans: Sequence[tuple[int, int]] = (),
    probe_layers: Sequence[int] | None = None,
    prefill_chunk_size: int | None = None,
    max_tree_levels_probe: int = 8,
    kv_chunk_size: int = PROBE_KV_CHUNK_TOKENS_V80,
) -> dict[str, Any]:
    """Run streaming O(chunk)-VRAM white-box diagnostics comparing Phase 2B (#66/#67/#68) vs exact attention."""
    if input_ids.ndim != 2 or int(input_ids.size(0)) != 1:
        raise ValueError(f"White-box probe expects batch=1 [1, T], got {tuple(input_ids.shape)}")
    ids = input_ids.to(device=runner.device, dtype=torch.int64)
    t_len = int(ids.size(1))
    if t_len < 2:
        raise ValueError(f"White-box probe requires T >= 2, got T={t_len}")
    runner.reset()
    cfg, q_pos = runner.config, t_len - 1
    sp_cfg = dataclasses.replace(cfg, force_sparse=True, use_cuda_graph=False)
    ex_cfg = dataclasses.replace(cfg, t_cross=cfg.max_seq_len + 1, force_sparse=False, use_cuda_graph=False)
    try:
        runner.config = ex_cfg
        _ = runner.prefill(ids[:, :-1], chunk_size=prefill_chunk_size)
    finally:
        runner.config = cfg
    x_last = runner.embed_tokens(ids[:, -1:])
    cos_h, sin_h = runner.compute_rope_half(x_last, torch.full((1, 1), q_pos, device=runner.device, dtype=torch.int64))
    x_sp = x_last
    for lay, st, hbo in zip(
        runner.layer_weights, runner.states, runner.graph_runner.head_b_open_per_layer, strict=True
    ):
        x_sp = _mops.run_phase2b_layer_v80(x_sp, lay, st, cos_h, sin_h, sp_cfg, head_b_open=hbo)
    h_sp_f = _q2a._rmsnorm_final_v80(x_sp, runner.final_norm_w, cfg.rms_eps)[:, 0, :]
    chord_final_logits = runner.lm_head(h_sp_f).float()
    probe_set = set(_select_probe_layers_v80(runner.n_layers, probe_layers))
    needle_mask = build_token_span_mask_v80(t_len, needle_token_spans, device=runner.device)
    decoy_mask = build_token_span_mask_v80(t_len, decoy_token_spans, device=runner.device)
    has_decoy = bool(decoy_mask.any().item())
    n_rem_pg = max(0, (q_pos - cfg.local_window + 1 - cfg.sink_len) // cfg.page_size)
    x_cur = x_last
    layer_reports: list[dict[str, Any]] = []
    for li, (lay, st, hbo) in enumerate(
        zip(runner.layer_weights, runner.states, runner.graph_runner.head_b_open_per_layer, strict=True)
    ):
        x_in = x_cur
        st.host_row_lens, st.host_row_leaves = [q_pos], [max(0, q_pos - st.sink_len) // st.page_size]
        st.row_lens_t.fill_(q_pos)
        x_cur = _mops.run_phase2b_layer_v80(x_in, lay, st, cos_h, sin_h, ex_cfg)
        if li in probe_set:
            xn = _mops._rmsnorm_f32_v80(x_in, lay.rms_attn_w, cfg.rms_eps)
            q_raw = torch.nn.functional.linear(xn, lay.w_qkv, lay.b_qkv)[:, :, : lay.q_dim]
            q_rot = _mops._apply_rope_half_v80(
                q_raw.reshape(1, 1, lay.num_q_heads, lay.head_dim).transpose(1, 2), cos_h, sin_h
            )
            q_sc = (q_rot.float() * (1.0 / math.sqrt(float(lay.head_dim))))[0, :, 0, :]
            g_rep = lay.num_q_heads // lay.num_kv_heads
            chord_out, opened_mask, op_lv0 = _compute_sparse_chord_out_and_frontier_v80(
                q_sc, st, q_pos, t_len, sp_cfg, g_rep, hbo
            )
            qn_all = torch.sqrt((q_sc * q_sc).sum(dim=-1).clamp_min(0.0))
            tree_levels_data: list[TreeLevelEnvelopeV80] = []
            if n_rem_pg > 0:
                wk_all, anc_all = st.w_k_basis.float(), st.k_anchor.float()
                use_m67 = (cfg.envelope_mode == "m67_m68") and (st.envelope_mode == "m67_m68")
                for lv in range(min(st.num_levels, max(1, int(max_tree_levels_probe)))):
                    cnt_lv = n_rem_pg >> lv
                    if cnt_lv <= 0:
                        continue
                    span_tok = cfg.page_size << lv
                    starts = cfg.sink_len + torch.arange(cnt_lv, device=runner.device, dtype=torch.int64) * span_tok
                    ends = (starts + span_tok).clamp_max(t_len)
                    nids_lv = st.level_offsets[lv] + torch.arange(cnt_lv, device=runner.device, dtype=torch.int64)
                    lvs_t = torch.full((cnt_lv,), lv, device=runner.device, dtype=torch.int64)
                    u_mat = torch.empty((lay.num_q_heads, cnt_lv), device=runner.device, dtype=torch.float32)
                    for hqi in range(lay.num_q_heads):
                        hkvi = hqi // g_rep
                        if use_m67:
                            u_mat[hqi], _, _ = score_tree_nodes_m67_v80(
                                st, 0, hkvi, nids_lv, lvs_t, q_sc[hqi], qn_all[hqi]
                            )
                        else:
                            u_mat[hqi], _ = score_tree_nodes_m66_v80(
                                st, 0, hkvi, nids_lv, lvs_t, q_sc[hqi], qn_all[hqi], wk_all[hkvi], anc_all[hkvi]
                            )
                    tree_levels_data.append(
                        TreeLevelEnvelopeV80(
                            tree_level=lv, node_token_starts=starts, node_token_ends=ends, u_node=u_mat,
                            node_opened_mask=(op_lv0 if lv == 0 else None),
                        )
                    )
            layer_reports.append(
                _diagnose_layer_streaming_v80(
                    li, q_sc, st, t_len, chord_out, opened_mask, needle_mask,
                    (decoy_mask if has_decoy else None), tree_levels_data, kv_chunk_size=kv_chunk_size,
                )
            )
            del chord_out, opened_mask, op_lv0, tree_levels_data
    h_ex_f = _q2a._rmsnorm_final_v80(x_cur, runner.final_norm_w, cfg.rms_eps)[:, 0, :]
    exact_final_logits = runner.lm_head(h_ex_f).float()
    kl_d = compute_next_token_logit_kl_v80(exact_final_logits, chord_final_logits)
    return aggregate_retrieval_diagnostics_v80(
        layer_reports,
        next_token_kl_vs_bf16=(kl_d if cfg.kv_quant != "int8" else None),
        next_token_kl_vs_int8_kv=(kl_d if cfg.kv_quant == "int8" else None),
        metadata={
            "prompt_tokens": t_len, "kv_quant": cfg.kv_quant,
            "envelope_mode": cfg.envelope_mode, "probed_layers": sorted(probe_set),
        },
    )


@dataclass(frozen=True)
class HFLongContextSpecV80:
    """Model-agnostic dynamic inspection of any HF config (native 1M, DCA, YaRN, or standard RoPE)."""

    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    max_position_embeddings: int
    rope_theta: float
    partial_rotary_factor: float
    rope_scaling_type: str | None
    rope_scaling_factor: float | None
    has_dual_chunk_attention: bool
    dual_chunk_size: int | None
    dual_local_size: int | None
    native_1m_capable: bool


def inspect_hf_long_context_config_v80(hf_cfg: Any) -> HFLongContextSpecV80:
    """Dynamically inspect any HF config without hardcoding model constants (strict Rule 7)."""
    hidden, layers = int(getattr(hf_cfg, "hidden_size", 0)), int(getattr(hf_cfg, "num_hidden_layers", 0))
    heads = int(getattr(hf_cfg, "num_attention_heads", 0))
    kv = int(getattr(hf_cfg, "num_key_value_heads", heads))
    if hidden <= 0 or layers <= 0 or heads <= 0 or kv <= 0:
        raise ValueError(f"Invalid HF config geometry: hidden={hidden}, layers={layers}, h_q={heads}, h_kv={kv}")
    max_pos = int(getattr(hf_cfg, "max_position_embeddings", 0))
    rp_map = raw if isinstance((raw := getattr(hf_cfg, "rope_parameters", None)), Mapping) else {}
    rs_map = raw if isinstance((raw := getattr(hf_cfg, "rope_scaling", None)), Mapping) else {}
    raw_theta = rp_map.get("rope_theta", getattr(hf_cfg, "rope_theta", None))
    sc_map = rp_map if ("rope_type" in rp_map or "factor" in rp_map) else rs_map
    raw_stype, raw_sfac = sc_map.get("rope_type", sc_map.get("type")), sc_map.get("factor")
    dca_map = raw if isinstance((raw := getattr(hf_cfg, "dual_chunk_attention_config", None)), Mapping) else {}
    raw_hd = getattr(hf_cfg, "head_dim", None)
    return HFLongContextSpecV80(
        model_type=str(getattr(hf_cfg, "model_type", "unknown")),
        hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv,
        head_dim=(int(raw_hd) if raw_hd is not None else hidden // heads),
        rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1.0e-6)),
        max_position_embeddings=max_pos,
        rope_theta=float(raw_theta) if raw_theta is not None else 10_000.0,
        partial_rotary_factor=float(getattr(hf_cfg, "partial_rotary_factor", 1.0)),
        rope_scaling_type=str(raw_stype) if raw_stype is not None else None,
        rope_scaling_factor=float(raw_sfac) if raw_sfac is not None else None,
        has_dual_chunk_attention=bool(dca_map),
        dual_chunk_size=int(dca_map["chunk_size"]) if "chunk_size" in dca_map else None,
        dual_local_size=int(dca_map["local_size"]) if "local_size" in dca_map else None,
        native_1m_capable=(max_pos >= 1_000_000),
    )


def format_observatory_l4_commands_v80(
    *, model_id: str = "Qwen/Qwen2.5-7B-Instruct-1M", context_lens: Sequence[int] = (8192, 16384, 32768, 65536, 131072),
    output_json: str = "benchmarks/v7_0_transport/l4_v80_phase2b_1m_observatory.json",
) -> dict[str, str]:
    """Return exact live-L4 CLI commands for 8K->128K Retrieval Observatory on native 1M or standard models."""
    lens_csv = ",".join(str(int(c)) for c in context_lens)
    base = (
        "PYTHONPATH=src python3 -B -m chord_v80.phase2b_megakernel.observatory_adapter "
        f"--model-id {model_id} --context-lens {lens_csv} --kv-quant int8 --b-open 64 --beam-width 16 "
        f"--max-splits 112 --min-cross-level 4 --whitebox-probe --output-json {output_json}"
    )
    return {
        "native_1m_full_3arm": f"{base} --arms exact_bf16,phase2b_sparse,exact_int8_kv --n-per-regime 5",
        "native_1m_128k_l4_safe": f"{base} --arms phase2b_sparse,exact_int8_kv --n-per-regime 3 --release-source-qkv",
        "native_1m_m67_m68_4arm": (
            f"{base} --arms exact_bf16,phase2b_sparse,phase2b_m67_m68,exact_int8_kv --n-per-regime 3"),
        "native_1m_m67_m68_128k": (
            f"{base} --arms phase2b_sparse,phase2b_m67_m68,exact_int8_kv --n-per-regime 3 --release-source-qkv"),
        "native_1m_m69_5arm": (
            f"{base} --arms exact_bf16,phase2b_sparse,phase2b_m67_m68,phase2b_m69_calibrated,"
            "anchor_centered_int8_kv,exact_int8_kv --n-per-regime 3"
        ),
        "native_1m_m69_128k": (
            f"{base} --arms phase2b_sparse,phase2b_m67_m68,phase2b_m69_calibrated,"
            "anchor_centered_int8_kv,exact_int8_kv --n-per-regime 3 --release-source-qkv"
        ),
    }


@torch.no_grad()
def calibrate_kv_anchor_and_basis_v80(
    runner: Any, tokenizer: Any, *, cal_tokens: int = 512, key_rank_r: int | None = None,
    apply_to_runner: bool = True,
) -> dict[str, Any]:
    """Zero-backprop causal calibration of per-layer `(k_kv_anchor, W_k)` on 1 prose window (`#71`, 0 test peeking)."""
    t0 = time.perf_counter()
    prose = (
        " The observatory chronicle documents atmospheric pressure, tidal velocity, geomagnetic inclination, "
        "ceramic kiln calibration, maritime cartography, and botanical taxonomy across coastal stations."
    )
    toks = list(tokenizer.encode(prose, add_special_tokens=False)) or [10, 11, 12, 13, 14, 15, 16, 17]
    t_goal = max(16, min(int(cal_tokens), max(16, int(runner.config.max_seq_len) - 16)))
    cal_ids = torch.tensor([[toks[i % len(toks)] for i in range(t_goal)]], device=runner.device, dtype=torch.int64)
    x = runner.embed_tokens(cal_ids)
    pos = torch.arange(t_goal, device=runner.device, dtype=torch.int64).unsqueeze(0)
    cos_h, sin_h = runner.compute_rope_half(x, pos)
    h_q, h_kv, d_h = runner.num_q_heads, runner.num_kv_heads, runner.head_dim
    g_rep, rk = h_q // h_kv, int(runner.config.key_rank_r if key_rank_r is None else key_rank_r)
    skip_s = min(int(runner.config.sink_len), max(0, t_goal - 4))
    anchors: list[Tensor] = []
    v_anchors: list[Tensor] = []
    bases: list[Tensor] = []
    norms: list[float] = []
    v_norms: list[float] = []
    for lay, st in zip(runner.layer_weights, runner.states, strict=True):
        xn = _mops._rmsnorm_f32_v80(x, lay.rms_attn_w, runner.config.rms_eps)
        qkv = torch.nn.functional.linear(xn, lay.w_qkv, lay.b_qkv)
        q = qkv[..., : lay.q_dim].reshape(1, t_goal, h_q, d_h).transpose(1, 2)
        k = qkv[..., lay.q_dim : lay.q_dim + lay.kv_dim].reshape(1, t_goal, h_kv, d_h).transpose(1, 2)
        v = qkv[..., lay.q_dim + lay.kv_dim :].reshape(1, t_goal, h_kv, d_h).transpose(1, 2)
        q_rot, k_rot = _mops._apply_rope_half_v80(q, cos_h, sin_h), _mops._apply_rope_half_v80(k, cos_h, sin_h)
        k_rem = k_rot[0, :, skip_s:, :].to(torch.float32)
        k_anc = k_rem.mean(dim=1).contiguous()
        v_anc = v[0, :, skip_s:, :].to(torch.float32).mean(dim=1).contiguous()
        wk = build_key_envelope_basis_v80(
            h_kv, d_h, min(rk, d_h), k_samples=(k_rem - k_anc.unsqueeze(1)), device=runner.device, dtype=st.acc_dtype
        )
        anchors.append(k_anc.to(st.acc_dtype))
        v_anchors.append(v_anc.to(st.acc_dtype))
        bases.append(wk)
        norms.append(float(torch.sqrt((k_anc * k_anc).sum(dim=-1).clamp_min(0.0)).mean().item()))
        v_norms.append(float(torch.sqrt((v_anc * v_anc).sum(dim=-1).clamp_min(0.0)).mean().item()))
        if apply_to_runner:
            st.k_kv_anchor.copy_(k_anc.to(st.acc_dtype))
            st.v_kv_anchor.copy_(v_anc.to(st.acc_dtype))
            st.k_anchor.zero_()
            st.w_k_basis.copy_(wk)
        ao = torch.nn.functional.scaled_dot_product_attention(
            q_rot, k_rot.repeat_interleave(g_rep, dim=1), v.repeat_interleave(g_rep, dim=1), is_causal=True
        )
        h_mid = x + torch.nn.functional.linear(ao.transpose(1, 2).contiguous().reshape(1, t_goal, lay.q_dim), lay.w_o)
        hn = _mops._rmsnorm_f32_v80(h_mid, lay.rms_mlp_w, runner.config.rms_eps)
        act = (
            torch.nn.functional.silu(torch.nn.functional.linear(hn, lay.w_gate).float())
            * torch.nn.functional.linear(hn, lay.w_up).float()
        ).to(x.dtype)
        x = h_mid + torch.nn.functional.linear(act, lay.w_down)
    if apply_to_runner:
        runner.graph_runner.reset_graph()
    return {
        "anchors": anchors, "v_anchors": v_anchors, "bases": bases, "cal_tokens": t_goal,
        "key_rank_r": min(rk, d_h), "mean_anchor_norm": (sum(norms) / max(1, len(norms))),
        "mean_v_anchor_norm": (sum(v_norms) / max(1, len(v_norms))), "elapsed_sec": float(time.perf_counter() - t0),
    }
