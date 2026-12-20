# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1–3 Dense Attention Anatomy Observatory Runner & Live HF Pipeline (`#1396`)."""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.bridge_error import (
    _forward_with_layer_counterfactuals_v80,
    compute_counterfactual_4way_output_gpu_v80,
    compute_streamed_terminal_kl_v80,
    run_stage3_bridge_error_attribution_v80,
)
from chord_v80.attention_anatomy.corpus import (
    ATTENTION_ANATOMY_SCHEMA_V80,
    CANONICAL_ANATOMY_DOMAINS_V80,
    MiniDenseGqaModelV80,
    _mandatory_min_tokens_per_domain_v80,
    _resolve_preload_immutable_revision_v80,
    _resolve_strict_immutable_revision_v80,  # noqa: F401
    load_real_4domain_corpus_v80,
    run_self_test_v80,
    verify_global_16gram_disjointness_v80,
)
from chord_v80.attention_anatomy.counterfactuals import causal_design_d_smooth_state_gpu_v80
from chord_v80.attention_anatomy.dual_role import (
    _pool_microbatch_observatory_reports_v80,
    classify_4way_head_taxonomy_v80,
    compute_kl_weighted_fn_leak_gpu_v80,
    compute_online_query_gate_features_gpu_v80,
    compute_regime_firing_grid_gpu_v80,
    evaluate_query_gate_predictability_gpu_v80,
    summarize_conditional_firing_kl_gpu_v80,
)
from chord_v80.attention_anatomy.operator_decomp import (
    analyze_layer_stage1_gpu_v80,
    compute_multidecoy_geometry_gpu_v80,
    compute_topk_remote_mass_tiled_v80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

__all__ = [
    "ATTENTION_ANATOMY_SCHEMA_V80",
    "CANONICAL_ANATOMY_DOMAINS_V80",
    "MiniDenseGqaModelV80",
    "load_real_4domain_corpus_v80",
    "run_attention_anatomy_observatory_v80",
    "run_live_hf_attention_anatomy_v80",
    "run_self_test_v80",
    "run_smoke_v80",
    "verify_global_16gram_disjointness_v80",
]


def _t2list(x: Tensor) -> list[float]:
    if _is_fake_mode_active():
        return [0.0] * int(x.numel())
    return [float(v) for v in x.detach().to("cpu", dtype=torch.float64).reshape(-1).tolist()]


def _dist_summary_gpu_v80(x: Tensor) -> dict[str, list[float]]:
    """Pure-GPU per-head mean/p50/p95/p99 via `torch.sort` indexing (ZERO `lift_fresh`, ZERO fake bypass, `B15`)."""
    h_q = int(x.size(1))
    xf = x.to(torch.float64).transpose(0, 1).reshape(h_q, -1)
    n = int(xf.size(1))
    xs = torch.sort(xf, dim=1).values
    i50 = min(n - 1, max(0, int(round(0.50 * (n - 1)))))
    i95 = min(n - 1, max(0, int(round(0.95 * (n - 1)))))
    i99 = min(n - 1, max(0, int(round(0.99 * (n - 1)))))
    return {
        "mean": _t2list(xf.mean(dim=1)), "p50": _t2list(xs[:, i50]),
        "p95": _t2list(xs[:, i95]), "p99": _t2list(xs[:, i99]),
    }


def _serialize_tensor_map(m: Mapping[Any, Tensor]) -> dict[str, list[float]]:
    return {str(k): _t2list(v) for k, v in m.items()}


def _get_embed_weight_v80(model: nn.Module) -> Tensor | None:
    inner = getattr(model, "model", model)
    emb = getattr(inner, "embed_tokens", None)
    return emb.weight if isinstance(emb, nn.Embedding) else None


@torch.no_grad()
def run_attention_anatomy_observatory_v80(
    model: nn.Module,
    domain_batches: Mapping[str, Tensor],
    *,
    retrieval_meta: Mapping[str, Any] | None = None,
    sink_len: int = 4,
    sink_lens: Sequence[int] = (1, 4),
    local_window: int = 64,
    local_windows: Sequence[int] = (16, 64, 256),
    tau_peak: float = 0.01,
    tau_peaks: Sequence[float] = (0.01, 0.05),
    topk_grid: Sequence[int] = (1, 4, 8, 16, 32),
    dp_ranks: Sequence[int] = (1, 2, 3),
    b_open_grid: Sequence[int] = (4, 8, 16, 32),
    wake_rates: Sequence[float] = (0.01, 0.05, 0.10, 0.20),
    max_pair_sites: int = 8,
    top_cond_kl_heads: int = 16,
    layer_chunk: int = 4,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    run_stage3: bool = True,
    stage3_max_seq_len: int | None = None,
    monitor: Any | None = None,
    progress_label: str | None = None,
) -> dict[str, Any]:
    """Execute complete 7B-safe Stage 1 + Stage 2 (individual-head census) + Stage 3 Observatory."""
    t_obs0 = time.perf_counter()

    def _log_prog(stage: str) -> None:
        if progress_label is not None and not _is_fake_mode_active():
            dt_s = time.perf_counter() - t_obs0
            print(f"[AA] {progress_label} stage={stage} elapsed={dt_s:.1f}s", file=sys.stderr, flush=True)
    layer_refs = discover_gqa_attention_layers_v80(model)
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear):
        raise ValueError("Model must expose an `lm_head` nn.Linear module")
    embed_w = _get_embed_weight_v80(model)
    n_layers, h_q = len(layer_refs), layer_refs[0].num_q_heads
    dev = next(iter(domain_batches.values())).device
    dom_list = list(domain_batches.keys())

    stage1_out: dict[str, list[dict[str, Any]]] = {}
    stage2_per_dom: dict[str, list[dict[str, Any]]] = {}
    stage3_out: dict[str, Any] = {}
    fire_rates_by_dom, msink_loc_by_dom, msmooth_by_dom, h1rem_by_dom = (
        dict[str, Tensor](), dict[str, Tensor](), dict[str, Tensor](), dict[str, Tensor]()
    )
    mid_fire_cache, qg_pred_cache, h_dense_by_dom = (
        dict[tuple[str, int], Tensor](), dict[tuple[str, int], Tensor](), dict[str, Tensor]()
    )

    for dom, ids in domain_batches.items():
        t_dom = time.perf_counter()
        dom_s1: list[dict[str, Any]] = []
        dom_s2: list[dict[str, Any]] = []
        fr_l, sl_l, sm_l, hr_l = (torch.zeros((n_layers, h_q), device=dev, dtype=torch.float64) for _ in range(4))
        h_dense, _ = _forward_with_layer_counterfactuals_v80(model, ids, layer_refs, {})
        h_dense_by_dom[dom] = h_dense

        # B15: Chunk layer Q/K/V capture (`layer_chunk` layers per forward -> 4x fewer full-model forwards!)
        c_step = max(1, int(layer_chunk))
        for c0 in range(0, n_layers, c_step):
            chunk_refs = layer_refs[c0 : c0 + c_step]
            _, qkv_map = _forward_with_layer_counterfactuals_v80(
                model, ids, chunk_refs, {}, capture_qkv_layers=[r.layer_idx for r in chunk_refs]
            )
            for off, ref in enumerate(chunk_refs):
                li_pos = c0 + off
                q_t, k_t, v_t = qkv_map.pop(ref.layer_idx)
                s1 = analyze_layer_stage1_gpu_v80(
                    q_t, k_t, v_t, ids, sink_len=sink_len, local_window=local_window,
                    tau_peak=tau_peak, ks=topk_grid, ranks=dp_ranks, embed_weight=embed_w,
                )
                anat = s1["anatomy_tensors"]
                m_s_m = anat["m_sink"].to(torch.float64).mean(dim=(0, 2))
                m_l_m = anat["m_loc"].to(torch.float64).mean(dim=(0, 2))
                m_m_m = anat["m_smooth"].to(torch.float64).mean(dim=(0, 2))
                h1_r_m = anat["h1_rem"].to(torch.float64).mean(dim=(0, 2))

                # B03 + B16: Joint (W, k) 4-component distributions + S/tau sweeps (`use_cuda_graph=False` -> 1 slot!)
                win_sweep: dict[str, list[float]] = {}
                joint_wk: dict[str, dict[str, dict[str, list[float]]]] = {}
                for w_val in local_windows:
                    wi = int(w_val)
                    if wi == int(local_window):
                        aw, tk_w = anat, s1["topk_remote_mass"]
                    else:
                        aw = attn_anatomy_4way_tiled_v80(
                            q_t, k_t, v_t, sink_len=sink_len, local_window=wi, tau_peak=tau_peak, use_cuda_graph=False
                        )
                        tk_w, _ = compute_topk_remote_mass_tiled_v80(
                            q_t, k_t, aw["lse_all"], sink_len=sink_len, local_window=wi, ks=topk_grid
                        )
                    win_sweep[f"W{wi}_m_loc"] = _t2list(aw["m_loc"].to(torch.float64).mean(dim=(0, 2)))
                    ms_d, ml_d = _dist_summary_gpu_v80(aw["m_sink"]), _dist_summary_gpu_v80(aw["m_loc"])
                    for kv in sorted({int(v) for v in topk_grid if int(v) >= 1}):
                        m_pk_w = tk_w[kv]
                        m_sm_w = (1.0 - aw["m_sink"] - aw["m_loc"] - m_pk_w).clamp_min(0.0)
                        joint_wk[f"W{wi}_k{kv}"] = {
                            "sink": ms_d, "loc": ml_d,
                            "peak": _dist_summary_gpu_v80(m_pk_w), "smooth": _dist_summary_gpu_v80(m_sm_w),
                        }
                sink_sweep: dict[str, list[float]] = {}
                for s_val in sink_lens:
                    si = int(s_val)
                    if si == int(sink_len):
                        sink_sweep[f"S{si}_m_sink"] = _t2list(m_s_m)
                    else:
                        asnk = attn_anatomy_4way_tiled_v80(
                            q_t, k_t, v_t, sink_len=si, local_window=local_window,
                            tau_peak=tau_peak, use_cuda_graph=False,
                        )
                        sink_sweep[f"S{si}_m_sink"] = _t2list(asnk["m_sink"].to(torch.float64).mean(dim=(0, 2)))
                tau_sweep: dict[str, list[float]] = {}
                for t_val in tau_peaks:
                    if abs(float(t_val) - float(tau_peak)) < 1e-12:
                        tau_sweep[f"tau{t_val:.2f}_m_peak"] = _t2list(anat["m_peak"].to(torch.float64).mean(dim=(0, 2)))
                    else:
                        atau = attn_anatomy_4way_tiled_v80(
                            q_t, k_t, v_t, sink_len=sink_len, local_window=local_window,
                            tau_peak=float(t_val), use_cuda_graph=False,
                        )
                        tau_sweep[f"tau{t_val:.2f}_m_peak"] = _t2list(atau["m_peak"].to(torch.float64).mean(dim=(0, 2)))

                md_geom: dict[str, list[float]] | None = None
                if dom == "multi_decoy_retrieval" and retrieval_meta is not None:
                    d_pos_arg = retrieval_meta.get("decoy_positions_tensor", retrieval_meta["decoy_positions"])
                    md_raw = compute_multidecoy_geometry_gpu_v80(
                        q_t, k_t, anat["lse_all"],
                        query_pos=int(retrieval_meta["query_pos"]),
                        needle_pos=int(retrieval_meta["needle_pos"]),
                        decoy_positions=d_pos_arg,
                    )
                    md_geom = _serialize_tensor_map(md_raw)

                # B02 FIX: Stage 2 firing grid ALWAYS consumes exact remote top-8 peak mass `s1["m_peak8"]`!
                grid_res = compute_regime_firing_grid_gpu_v80(s1["m_peak8"], anat["h1_rem"])
                mid_fire = grid_res["m0.20_h2.0"]["fire_mask"]  # [B, H_q, T]
                mid_fire_cache[(dom, ref.layer_idx)] = mid_fire.detach()
                fr_l[li_pos], sl_l[li_pos], sm_l[li_pos], hr_l[li_pos] = (
                    grid_res["m0.20_h2.0"]["fire_rate"], m_s_m + m_l_m, m_m_m, h1_r_m,
                )

                # B08 / Rule 3 FIX: Reuse Stage 1's strictly causal `dp1_state_norm` (ZERO duplicate rank-1 pass!)
                dp1_norm = s1.get("dp1_state_norm")
                if dp1_norm is None:
                    dp1_norm = causal_design_d_smooth_state_gpu_v80(
                        q_t, k_t, v_t, sink_len=sink_len, local_window=local_window, rank_p=1
                    )["dp_state_norm_causal"]
                on_feats = compute_online_query_gate_features_gpu_v80(
                    q_t, k_t, sink_len=sink_len, local_window=local_window, dp_state_norm=dp1_norm
                )
                qg_res = evaluate_query_gate_predictability_gpu_v80(
                    q_t, on_feats["lse_loc"], on_feats["dp_state_norm"], on_feats["root_ub"], mid_fire
                )
                qg_pred_cache[(dom, ref.layer_idx)] = qg_res["pred_scores"].detach().to(torch.float32)

                vf_m = s1["remote_top2_valid"].to(torch.float64)
                m12_valid_mean = (s1["remote_top2_margin"] * vf_m).sum(dim=(0, 2)) / vf_m.sum(dim=(0, 2)).clamp_min(1.0)
                dom_s1.append({
                    "layer_idx": ref.layer_idx,
                    "mass_conservation_max_err": (
                        0.0 if _is_fake_mode_active() else float(s1["mass_conservation_max_err"].item())
                    ),
                    "mass_dist": {
                        c: _dist_summary_gpu_v80(anat[f"m_{c}"]) for c in ("sink", "loc", "peak", "smooth")
                    },
                    "joint_wk_mass_dist": joint_wk,
                    "remote_top2_margin_dist": _dist_summary_gpu_v80(s1["remote_top2_margin"]),
                    "remote_top2_margin_valid_mean": _t2list(m12_valid_mean),
                    "renyi_mean": {
                        k_r: _t2list(anat[k_r].to(torch.float64).mean(dim=(0, 2)))
                        for k_r in ("h1_all", "h2_all", "hinf_all", "h1_rem", "h2_rem", "hinf_rem")
                    },
                    "output_energy_ratio": _serialize_tensor_map(s1["output_energy_ratio"]),
                    "sink_value_norm_ratio": _t2list(s1["sink_value_norm_ratio"]),
                    "pairwise_output_cos": _serialize_tensor_map(s1["pairwise_output_cos"]),
                    "kv_group_mass_mean": _serialize_tensor_map(s1["kv_group_mass_mean"]),
                    "topk_remote_mass_mean": {
                        str(kv): _t2list(tv.to(torch.float64).mean(dim=(0, 2)))
                        for kv, tv in s1["topk_remote_mass"].items()
                    },
                    "smooth_spectrum": _serialize_tensor_map(s1["smooth_spectrum"]),
                    "addressing": _serialize_tensor_map(s1["addressing"]),
                    "local_window_sweep": win_sweep,
                    "sink_len_sweep": sink_sweep,
                    "tau_peak_sweep": tau_sweep,
                    "multidecoy_geometry": md_geom,
                })
                dom_s2.append({
                    "layer_idx": ref.layer_idx,
                    "firing_grid": {gk: _t2list(gv["fire_rate"]) for gk, gv in grid_res.items()},
                    "query_gate_auroc": _t2list(qg_res["auroc_per_head"]),
                    "query_gate_prauc": _t2list(qg_res["prauc_per_head"]),
                    "query_gate_fn_count_leak": _serialize_tensor_map(qg_res["fn_leak_by_wake"]),
                })
                del q_t, k_t, v_t, anat

        stage1_out[dom], stage2_per_dom[dom] = dom_s1, dom_s2
        fire_rates_by_dom[dom] = fr_l.reshape(-1)
        msink_loc_by_dom[dom] = sl_l.reshape(-1)
        msmooth_by_dom[dom] = sm_l.reshape(-1)
        h1rem_by_dom[dom] = hr_l.reshape(-1)
        if monitor is not None:
            monitor.record_step(f"stage1_stage2_{dom}", time.perf_counter() - t_dom)
        _log_prog(f"stage1_{dom}")

    # B06 + B08 + B15 FIX: Pure-GPU top-16 candidate-head ranking + exact top-8 KL + KL-weighted FN leak!
    t_s2_kl = time.perf_counter()
    max_fr_gpu = torch.stack([fire_rates_by_dom[d] for d in dom_list], dim=0).max(dim=0).values
    k_cand = min(int(top_cond_kl_heads), int(max_fr_gpu.numel()))
    top_flat_gpu = torch.argsort(max_fr_gpu, descending=True, stable=True)[:k_cand]
    top_flat_idx = list(range(k_cand)) if _is_fake_mode_active() else [int(x) for x in top_flat_gpu.cpu().tolist()]
    cand_heads = [(layer_refs[fi // h_q].layer_idx, fi % h_q) for fi in top_flat_idx]
    ref_by_idx = {r.layer_idx: r for r in layer_refs}

    indiv_cond_kl: dict[str, dict[str, dict[str, Any]]] = {}
    max_kl_ratio_by_head: dict[tuple[int, int], float] = {}
    for li, hi in cand_heads:
        h_key = f"L{li}_H{hi}"
        indiv_cond_kl[h_key] = {}
        ref = ref_by_idx[li]
        h_mask = torch.zeros((h_q,), device=dev, dtype=torch.bool)
        h_mask[hi] = True
        for dom in dom_list:
            ids = domain_batches[dom]
            h_nopk, _ = _forward_with_layer_counterfactuals_v80(
                model, ids, [ref], {
                    li: (lambda q, k, v, _hm=h_mask: compute_counterfactual_4way_output_gpu_v80(
                        q, k, v, mode="mask_peak_conditional",
                        sink_len=sink_len, local_window=local_window, tau_peak=tau_peak, head_mask=_hm,
                    ))
                },
            )
            kl_d = compute_streamed_terminal_kl_v80(
                h_dense_by_dom[dom], h_nopk, lm_head, chunk_v=chunk_v, token_chunk=token_chunk, need_per_token=True
            )
            kld_bt = kl_d["kld_per_token"].reshape(int(ids.size(0)), int(ids.size(1)))
            fm_h = mid_fire_cache[(dom, li)][:, hi, :]
            ckl: dict[str, Any] = dict(summarize_conditional_firing_kl_gpu_v80(kld_bt, fm_h))
            # B08: True KL-weighted out-of-sample false-negative leak on test half!
            n_tot_d = int(kld_bt.numel())
            n_tr_d = max(1, n_tot_d // 2)
            fn_kl, fn_missed, fn_tot_pos = compute_kl_weighted_fn_leak_gpu_v80(
                qg_pred_cache[(dom, li)][:, hi, :].reshape(-1)[n_tr_d:],
                fm_h.reshape(-1)[n_tr_d:],
                token_kl_1d=kld_bt.reshape(-1)[n_tr_d:],
                return_stats=True,
            )
            fake_now = _is_fake_mode_active()
            ckl["query_gate_fn_kl_leak"] = {
                wk: (0.0 if fake_now else float(wv.item())) for wk, wv in fn_kl.items()
            }
            ckl["query_gate_fn_kl_missed"] = {
                wk: (0.0 if fake_now else float(wv.item())) for wk, wv in fn_missed.items()
            }
            ckl["query_gate_fn_kl_total_pos"] = 0.0 if fake_now else float(fn_tot_pos.item())
            indiv_cond_kl[h_key][dom] = ckl
            max_kl_ratio_by_head[(li, hi)] = max(
                max_kl_ratio_by_head.get((li, hi), 0.0), float(ckl["firing_to_dormant_ratio"])
            )
    mid_fire_cache.clear()
    qg_pred_cache.clear()
    h_dense_by_dom.clear()
    if monitor is not None:
        monitor.record_step("stage2_top16_individual_head_kl", time.perf_counter() - t_s2_kl)
    _log_prog("stage2_top16")

    fr_cpu = {d: _t2list(fire_rates_by_dom[d]) for d in dom_list}
    sl_cpu = {d: _t2list(msink_loc_by_dom[d]) for d in dom_list}
    sm_cpu = {d: _t2list(msmooth_by_dom[d]) for d in dom_list}
    hr_cpu = {d: _t2list(h1rem_by_dom[d]) for d in dom_list}

    if run_stage3:
        for dom, ids in domain_batches.items():
            ids_s3 = ids if stage3_max_seq_len is None else ids[:, : min(int(ids.size(1)), int(stage3_max_seq_len))]
            stage3_out[dom] = run_stage3_bridge_error_attribution_v80(
                model, ids_s3, layer_refs, lm_head,
                sink_len=sink_len, local_window=local_window, tau_peak=tau_peak,
                ranks=dp_ranks, b_open_grid=b_open_grid, wake_rates=wake_rates,
                max_pair_sites=max_pair_sites, chunk_v=chunk_v, token_chunk=token_chunk, monitor=monitor,
            )
            _log_prog(f"stage3_{dom}")

    # B12: Optional separated Sweep 4a (competition across D decoys) + Sweep 4b (2-hop associative bridge)
    comp_sweep_out: dict[str, list[dict[str, Any]]] = {}
    two_hop_out: list[dict[str, Any]] | None = None
    if retrieval_meta is not None:
        def _eval_geom_batch(ids_p: Tensor, meta_p: Mapping[str, Any], pos_key: str) -> list[dict[str, Any]]:
            rows_g: list[dict[str, Any]] = []
            d_arg = meta_p.get("decoy_positions_tensor", meta_p["decoy_positions"])
            for c0 in range(0, n_layers, max(1, int(layer_chunk))):
                c_refs = layer_refs[c0 : c0 + max(1, int(layer_chunk))]
                _, qm = _forward_with_layer_counterfactuals_v80(
                    model, ids_p, c_refs, {}, capture_qkv_layers=[r.layer_idx for r in c_refs]
                )
                for ref in c_refs:
                    qr, kr, vr = qm.pop(ref.layer_idx)
                    an = attn_anatomy_4way_tiled_v80(
                        qr, kr, vr, sink_len=sink_len, local_window=local_window,
                        tau_peak=tau_peak, use_cuda_graph=False,
                    )
                    mg = compute_multidecoy_geometry_gpu_v80(
                        qr, kr, an["lse_all"], query_pos=int(meta_p["query_pos"]),
                        needle_pos=int(meta_p[pos_key]), decoy_positions=d_arg,
                    )
                    rows_g.append({"layer_idx": ref.layer_idx, **_serialize_tensor_map(mg)})
            return rows_g

        for dc_k, (ids_d, meta_d) in sorted(retrieval_meta.get("competition_sweeps", {}).items()):
            # B15 FIX: Reuse Stage 1's already-computed geometry when D matches primary retrieval batch!
            if (
                int(dc_k) == int(retrieval_meta.get("num_decoys", -1))
                and "multi_decoy_retrieval" in stage1_out
                and all(row.get("multidecoy_geometry") is not None for row in stage1_out["multi_decoy_retrieval"])
            ):
                comp_sweep_out[f"D{int(dc_k)}"] = [
                    {"layer_idx": row["layer_idx"], **row["multidecoy_geometry"]}
                    for row in stage1_out["multi_decoy_retrieval"]
                ]
            else:
                comp_sweep_out[f"D{int(dc_k)}"] = _eval_geom_batch(ids_d, meta_d, "needle_pos")
        if "two_hop_associative" in retrieval_meta:
            ids_2h, meta_2h = retrieval_meta["two_hop_associative"]
            two_hop_out = _eval_geom_batch(ids_2h, meta_2h, "hop2_pos")

    tax_counts = {
        "pure_sink_local": 0, "smooth_associative": 0, "persistent_sparse": 0, "dual_role": 0, "mixed_intermediate": 0
    }
    tax_heads: list[dict[str, Any]] = []
    for li_pos, ref in enumerate(layer_refs):
        for hi in range(h_q):
            flat_i = li_pos * h_q + hi
            d_stats = {
                d: {
                    "fire_rate": fr_cpu[d][flat_i], "m_sink": sl_cpu[d][flat_i],
                    "m_loc": 0.0, "m_smooth": sm_cpu[d][flat_i], "h1_rem": hr_cpu[d][flat_i],
                }
                for d in dom_list
            }
            cls_name = classify_4way_head_taxonomy_v80(
                d_stats, cond_kl_ratio=max_kl_ratio_by_head.get((ref.layer_idx, hi))
            )
            tax_counts[cls_name] += 1
            tax_heads.append({"layer_idx": ref.layer_idx, "head_idx": hi, "class": cls_name})

    return {
        "schema_version": ATTENTION_ANATOMY_SCHEMA_V80,
        "design_d_mode": "realizable_causal_all_remote_O_T",
        "num_layers": n_layers, "num_q_heads": h_q,
        "num_kv_heads": layer_refs[0].num_kv_heads, "head_dim": layer_refs[0].head_dim,
        "domains": dom_list,
        "stage1_operator_decomp": stage1_out,
        "multidecoy_competition_sweep": comp_sweep_out,
        "two_hop_associative_probe": two_hop_out,
        "stage2_dual_role": {
            "per_domain": stage2_per_dom,
            "top_individual_head_conditional_kl": indiv_cond_kl,
            "head_taxonomy": {"counts": tax_counts, "heads": tax_heads},
        },
        "stage3_bridge_error": stage3_out,
    }


def run_live_hf_attention_anatomy_v80(
    *,
    model_id: str,
    model_revision: str | None = None,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    seq_len: int = 1024,
    batch_size: int = 1,
    num_microbatches: int = 1,
    num_decoys: int = 32,
    decoy_sweep_counts: Sequence[int] | None = (0, 4, 8, 16, 32),
    min_tokens_per_domain: int | None = None,
    stage3_max_seq_len: int | None = None,
    corpus_jsonl: str | Path | None = None,
    output_path: str | Path | None = None,
    monitor_interval_s: float = 30.0,
    strict_stop_and_fix: bool = True,
) -> dict[str, Any]:
    """Live GPU HF dense attention anatomy run (Rule 1 CPU fail-closed, `B12` sequential `B=1` microbatches)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"Live HF attention anatomy requires physical CUDA GPU (AGENTS.md Rule 1); got device={device!r}"
        )
    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_str not in dt_map:
        raise ValueError(f"Unsupported dtype={dtype_str!r}; expected one of {sorted(dt_map)}")

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    # B13 / #1456 FIX: Pin 40-hex commit SHA BEFORE from_pretrained (rejects mutable `"main"` & unpinned None!)
    resolved_rev, preload_rev = _resolve_preload_immutable_revision_v80(model_id, model_revision)
    tok = AutoTokenizer.from_pretrained(model_id, revision=preload_rev)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=preload_rev, dtype=dt_map[dtype_str], attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    model_floor = _mandatory_min_tokens_per_domain_v80(model, batch_size, seq_len)
    req_tokens = model_floor if min_tokens_per_domain is None else max(model_floor, int(min_tokens_per_domain))
    batches, ret_meta, disj = load_real_4domain_corpus_v80(
        tok, seq_len=seq_len, batch_size=batch_size, num_microbatches=num_microbatches,
        num_decoys=num_decoys, decoy_sweep_counts=decoy_sweep_counts,
        min_tokens_per_domain=req_tokens, device=dev, corpus_jsonl=corpus_jsonl,
    )
    # B16 FIX: Enforce Flash/MemEfficient SDPA on physical CUDA so Qwen2 NEVER allocates [B,H,T,T]!
    sdpa_ctx: Any = nullcontext()
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend

        if next(model.parameters()).is_cuda:
            sdpa_ctx = torch.nn.attention.sdpa_kernel(
                [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            )
    mb_list = list(ret_meta.get("microbatches", [batches]))
    mb_reports: list[dict[str, Any]] = []
    with GPUMonitorThreadV80(
        interval_s=monitor_interval_s, low_gpu_util_threshold_pct=20.0, strict_stop_and_fix=strict_stop_and_fix
    ) as monitor:
        with sdpa_ctx:
            for mb_i, mb_batches in enumerate(mb_list):
                rm_i = ret_meta if mb_i == 0 else {
                    k: v for k, v in ret_meta.items() if k not in ("competition_sweeps", "two_hop_associative")
                }
                mb_reports.append(
                    run_attention_anatomy_observatory_v80(
                        model, mb_batches, retrieval_meta=rm_i, stage3_max_seq_len=stage3_max_seq_len,
                        monitor=monitor, progress_label=f"mb={mb_i + 1}/{len(mb_list)}",
                    )
                )
                if output_path is not None:
                    part = {
                        **_pool_microbatch_observatory_reports_v80(mb_reports), "partial_checkpoint": True,
                        "completed_microbatches": len(mb_reports), "total_microbatches": len(mb_list),
                        "model_id": model_id, "elapsed_s": time.perf_counter() - t0,
                    }
                    atomic_write_text(Path(f"{output_path}.partial.json"), dumps_strict_rfc8259(part))
        monitor.record_step("observatory_complete", time.perf_counter() - t0)
    obs = _pool_microbatch_observatory_reports_v80(mb_reports)
    elapsed_s = time.perf_counter() - t0
    pkg_dir = Path(__file__).resolve().parent
    facade_path = pkg_dir.parents[2] / "benchmarks" / "v7_0_transport" / "dense_attention_anatomy_v80.py"
    src_paths = sorted(pkg_dir.glob("*.py")) + ([facade_path] if facade_path.is_file() else [])
    prov = build_run_provenance_v80(
        source_paths=src_paths, model_id=model_id, model_revision=resolved_rev,
        dataset_splits=disj["split_hashes"],
        extra={"requested_model_revision": model_revision, "resolved_commit_hash": resolved_rev},
    )
    payload: dict[str, Any] = {
        **obs, "synthetic_verification_only": False, "model_id": model_id, "dtype": dtype_str,
        "seq_len": seq_len, "batch_size": batch_size, "num_microbatches": len(mb_reports),
        "tokens_per_domain_total": int(ret_meta.get("tokens_per_domain", batch_size * seq_len)),
        "min_tokens_per_domain_enforced": req_tokens,
        "microbatch_results": mb_reports[1:] if len(mb_reports) > 1 else [],
        "num_decoys": num_decoys, "corpus_disjointness": disj, "elapsed_s": elapsed_s,
        "gpu_telemetry": {
            "samples": list(monitor.samples), "step_timings": list(monitor.step_timings),
            "stop_and_fix_triggered": bool(monitor.stop_and_fix_triggered),
            "stop_and_fix_alerts": list(monitor.stop_and_fix_alerts),
        }, "run_provenance": prov,
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload


@torch.no_grad()
def run_smoke_v80(device: str = "cpu") -> dict[str, Any]:
    """End-to-end synthetic smoke test running Stages 1, 2 & 3 on `MiniDenseGqaModelV80`."""
    dev = torch.device(device)
    torch.manual_seed(7)
    model = MiniDenseGqaModelV80(vocab_size=256, d_model=128, num_heads=2, num_kv_heads=1, n_layers=3).to(dev)
    batches = {
        "prose": torch.arange(0, 64, device=dev, dtype=torch.int64).unsqueeze(0),
        "code": torch.arange(64, 128, device=dev, dtype=torch.int64).unsqueeze(0),
        "math": torch.arange(128, 192, device=dev, dtype=torch.int64).unsqueeze(0),
        "multi_decoy_retrieval": torch.arange(192, 256, device=dev, dtype=torch.int64).unsqueeze(0),
    }
    disj = verify_global_16gram_disjointness_v80(batches, ngram=16)
    ret_meta = {
        "query_pos": 63, "needle_pos": 10, "decoy_positions": [20, 30, 40],
        "decoy_positions_tensor": torch.tensor([20, 30, 40], device=dev, dtype=torch.int64), "num_decoys": 3,
    }
    obs = run_attention_anatomy_observatory_v80(
        model, batches, retrieval_meta=ret_meta,
        sink_len=4, sink_lens=(4,), local_window=8, local_windows=(8, 16), tau_peaks=(0.01,),
        topk_grid=(1, 4, 8), dp_ranks=(1, 2), b_open_grid=(2, 4), wake_rates=(0.05, 0.20),
        max_pair_sites=3, top_cond_kl_heads=4, chunk_v=64, token_chunk=32, run_stage3=True,
    )
    return {**obs, "synthetic_verification_only": True, "corpus_disjointness": disj, "smoke_passed": True}
