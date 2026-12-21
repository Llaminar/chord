# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 4 Preregistered 10-Arm (`A0`–`A9`) Dense->Chord Bridge Evaluation Orchestrator (Lean #48).

Closes Round 1 audit items ``B03``, ``B04``, ``B08``, ``B10``, ``B11``, and ``B14``:
- **Single-Pass Pooled Calibration (`B10`, `B14`):** Captures & accumulates raw `(sum_res, cnt_res)` per layer
  in ONE forward per calibration domain, pooling across ALL domains before dividing & clipping ONCE!
- **Enforced Cal/Eval 16-Gram Disjointness (`B10`):** Rejects overlapping or `< 16`-token calibration splits.
- **Genuine Dtype-Specific Exact-Cell Parity (`B03`):** Measures real exact-cell parity on target `(device, dtype)`
  BEFORE computing non-vacuous 11-gate acceptance verdicts.
- **Matched Dense vs Autonomous Bridge Trajectories (`B04`):** Runs BOTH dense and full autonomous bridge forwards
  on independent `multi_decoy_retrieval` AND `two_hop_associative` probes (ZERO fallback from two-hop to multi-decoy!).
- **Downstream-Only Routing TV + Bounded Graph Cache Lifecycle (`B08`, `B11`, `B14`):** Clears CUDA Graph cache
  between arms and in `finally:`, evaluates routing TV on non-zero downstream layers, and reports accurate
  batch-scaled `compact_tree_slots` + honest `subquadratic_all_layers` (`A2/A4/A5/A7/A8/A9` only)!
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.bridge_error import compute_streamed_terminal_kl_v80
from chord_v80.attention_anatomy.corpus import verify_global_16gram_disjointness_v80
from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import select_adaptive_frontier_v80
from chord_v80.dense_bridge.arms import (
    CANONICAL_BRIDGE_ARMS_V80,
    DEFAULT_WIDTH_BUCKET_EDGES_V80,
    SUBQUADRATIC_BRIDGE_ARMS_V80,
    BucketCalibrationTableV80,
    compute_bridge_arm_layer_output_v80,
    default_anchor_layers_v80,
    fit_layer_bucket_calibration_v80,
)
from chord_v80.dense_bridge.diagnostics import (
    _evaluate_layer_bridge_diagnostics_v80,
    _forward_with_direct_attn_replacement_v80,
    _scalar_f64,
    evaluate_stage4_acceptance_gates_v80,
)
from chord_v80.dense_bridge.minimax_math import (
    build_dyadic_moment_tree_v80,
    build_per_query_cover_v80,
    compact_tree_slots_v80,
    node_bytes_v80,
)
from chord_v80.dense_bridge.triton_bridge_kernels import (
    clear_bridge_cuda_graph_cache_v80,
    minimax_dyadic_bridge_attn_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active

__all__ = [
    "evaluate_stage4_acceptance_gates_v80",
    "fit_model_bucket_calibration_v80",
    "run_dense_bridge_ablation_v80",
    "verify_exact_cell_parity_v80",
]


@torch.no_grad()
def verify_exact_cell_parity_v80(
    *,
    device: torch.device,
    dtype: torch.dtype,
    d_head: int,
    page_size: int = 16,
) -> tuple[bool, float]:
    """Genuine dtype-specific exact-cell parity test (`alignedExact`, `B03`) run on target `(device, dtype)`."""
    if _is_fake_mode_active():
        return True, 0.0
    tol_map = {
        torch.bfloat16: 2.0e-2,
        torch.float16: 3.0e-3,
        torch.float32: 2.0e-5,
        torch.float64: 1.0e-12,
    }
    tol = tol_map.get(dtype, 2.0e-2)
    t_len = max(32, 4 * int(page_size))
    g = torch.Generator(device="cpu").manual_seed(20260848)
    q = (torch.randn((1, 2, t_len, int(d_head)), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=dtype
    )
    k0 = (torch.randn((1, 1, 1, int(d_head)), generator=g, dtype=torch.float32) * 0.25).to(device=device, dtype=dtype)
    k = k0.expand(1, 1, t_len, int(d_head)).contiguous()
    v = torch.randn((1, 1, t_len, int(d_head)), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)

    scale_f = 1.0 / math.sqrt(float(d_head))
    pos = torch.arange(t_len, device=device, dtype=torch.int64)
    sc = torch.matmul(q.to(torch.float64), k.repeat_interleave(2, dim=1).to(torch.float64).transpose(-1, -2)) * scale_f
    sc_m = torch.where((pos[None, :] <= pos[:, None])[None, None], sc, torch.full_like(sc, -float("inf")))
    o_dense = torch.matmul(torch.softmax(sc_m, dim=-1), v.repeat_interleave(2, dim=1).to(torch.float64))

    tree = build_dyadic_moment_tree_v80(k, v, sink_len=4, page_size=int(page_size))
    cover = build_per_query_cover_v80(q_start=0, q_end=t_len, local_window=8, tree=tree, device=device)
    fr = select_adaptive_frontier_v80(q.to(tree.counts.dtype) * scale_f, k, tree, cover, b_open=0)
    out = minimax_dyadic_bridge_attn_v80(
        q, k, v, tree, cover, fr, use_cross_moment=True, use_cuda_graph=False
    )
    max_err = _scalar_f64((out["o_out"].to(torch.float64) - o_dense).abs().amax())
    return bool(math.isfinite(max_err) and max_err <= tol), max_err


@torch.no_grad()
def fit_model_bucket_calibration_v80(
    model: nn.Module,
    layer_refs: Sequence[GqaAttnLayerRefV80],
    cal_batches: Mapping[str, Tensor],
    *,
    anchor_layers: tuple[int, ...],
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    middle_b_open: int = 32,
    anchor_b_open: int = 64,
    bucket_edges: tuple[float, ...] = DEFAULT_WIDTH_BUCKET_EDGES_V80,
    eta: float = 2.0,
    q_chunk: int = 128,
) -> BucketCalibrationTableV80:
    """Single-pass pooled scalar calibration ``c_{l,h,b} = clip(sum_res / cnt_res, -eta, eta)`` (`B10`, `B14`).

    Runs ONE model forward per calibration domain, freeing each layer's QKV immediately inside its `o_proj`
    pre-hook and pooling raw `(sum_res, cnt_res)` across ALL domains before dividing and clipping ONCE!
    """
    n_bkt = len(bucket_edges) + 1
    pooled_sum: dict[int, Tensor] = {}
    pooled_cnt: dict[int, Tensor] = {}

    def _make_cal_cb(layer_i: int) -> Callable[[Tensor, Tensor, Tensor], Tensor | None]:
        def _cb(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor | None:
            is_anc = layer_i in anchor_layers
            b_op = int(anchor_b_open) if is_anc else int(middle_b_open)
            w_esc = 1.0 if is_anc else 2.0
            stats = fit_layer_bucket_calibration_v80(
                q_t, k_t, v_t,
                sink_len=sink_len, local_window=local_window, page_size=page_size,
                b_open=b_op, gate_by_alarm=True, width_escalate_thresh=w_esc,
                bucket_edges=bucket_edges, eta=eta, q_chunk=q_chunk, return_stats=True,
            )
            s_dom, c_dom = stats  # type: ignore[misc]
            if layer_i not in pooled_sum:
                pooled_sum[layer_i] = torch.zeros((int(k_t.size(1)), n_bkt), device=q_t.device, dtype=torch.float64)
                pooled_cnt[layer_i] = torch.zeros_like(pooled_sum[layer_i])
            pooled_sum[layer_i] = pooled_sum[layer_i] + s_dom
            pooled_cnt[layer_i] = pooled_cnt[layer_i] + c_dom
            return None
        return _cb

    cal_specs = {ref.layer_idx: _make_cal_cb(ref.layer_idx) for ref in layer_refs}
    for ids in cal_batches.values():
        _ = _forward_with_direct_attn_replacement_v80(model, ids, layer_refs, cal_specs)

    c_table: dict[int, Tensor] = {}
    total_obs = 0.0
    for li, s_tot in pooled_sum.items():
        c_tot = pooled_cnt[li]
        total_obs += _scalar_f64(c_tot.sum())
        mean_r = torch.where(c_tot > 0.0, s_tot / c_tot.clamp_min(1.0), torch.zeros_like(s_tot))
        c_table[li] = mean_r.clamp(-float(eta), float(eta))
    return BucketCalibrationTableV80(
        bucket_edges=tuple(bucket_edges), eta=float(eta), c_table=c_table, total_count=total_obs
    )


def _select_diagnostic_layers_v80(n_layers: int) -> tuple[list[int], list[int]]:
    """Return `(diag_layers, downstream_tv_layers)` ensuring routing TV excludes layer 0 when `L > 1` (`B11`)."""
    if n_layers <= 1:
        return [0], [0]
    raw_ds = [max(1, n_layers // 4), max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers - 1]
    ds_layers = sorted({min(n_layers - 1, i) for i in raw_ds})
    diag_layers = sorted({0, *ds_layers})
    return diag_layers, ds_layers


@torch.no_grad()
def run_dense_bridge_ablation_v80(
    model: nn.Module,
    eval_batches: Mapping[str, Tensor],
    *,
    cal_batches: Mapping[str, Tensor] | None = None,
    retrieval_meta: Mapping[str, Any] | None = None,
    two_hop_batch: Tensor | None = None,
    two_hop_meta: Mapping[str, Any] | None = None,
    arms: Sequence[str] = CANONICAL_BRIDGE_ARMS_V80,
    sink_len: int = 4,
    local_window: int = 64,
    page_size: int = 16,
    middle_b_open: int = 32,
    anchor_b_open: int = 64,
    tau_wake: float = 0.20,
    bucket_edges: tuple[float, ...] = DEFAULT_WIDTH_BUCKET_EDGES_V80,
    calib_eta: float = 2.0,
    num_features_a9: int = 64,
    chunk_v: int = 4096,
    token_chunk: int = 512,
    q_chunk: int = 128,
    use_cuda_graph: bool = True,
    verify_cal_eval_disjoint: bool = True,
    free_generation_no_regression: bool | None = None,
    free_generation_evidence: Mapping[str, Any] | None = None,
    monitor: Any | None = None,
    progress_label: str | None = None,
) -> dict[str, Any]:
    """Execute full Stage 4 10-arm (`A0`–`A9`) ablation ladder with non-vacuous 11-gate acceptance (`B03/B04/B08`)."""
    t0_all = time.perf_counter()

    def _log(msg: str) -> None:
        if progress_label is not None and not _is_fake_mode_active():
            print(
                f"[DB] {progress_label} {msg} elapsed={time.perf_counter() - t0_all:.1f}s",
                file=sys.stderr, flush=True,
            )

    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")
    for _k, _v in (
        ("sink_len", sink_len), ("local_window", local_window), ("page_size", page_size),
        ("middle_b_open", middle_b_open), ("anchor_b_open", anchor_b_open),
    ):
        if type(_v) is not int:
            raise TypeError(f"{_k} must be exact int (not bool/float), got {type(_v).__name__}={_v!r} (`B03`)")
    layer_refs = discover_gqa_attention_layers_v80(model)
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear):
        raise ValueError("Model must expose an `lm_head` nn.Linear module")
    n_layers = len(layer_refs)
    anchor_layers = default_anchor_layers_v80(n_layers)
    d_head = layer_refs[0].head_dim
    h_kv = layer_refs[0].num_kv_heads
    arm_list = tuple(str(a) for a in arms)
    for a in arm_list:
        if a not in CANONICAL_BRIDGE_ARMS_V80:
            raise ValueError(f"Unsupported arm {a!r}")

    eval_lens = {dom: int(t.size(1)) for dom, t in eval_batches.items()}
    if len(set(eval_lens.values())) != 1:
        raise ValueError(f"All eval_batches must share uniform seq_len (`B03/B10`); got {eval_lens}")
    sample_ids = next(iter(eval_batches.values()))
    eval_bs, t_sample = int(sample_ids.size(0)), int(sample_ids.size(1))
    if isinstance(retrieval_meta, Mapping) and "query_pos" in retrieval_meta and "needle_pos" in retrieval_meta:
        np_r, qp_r = retrieval_meta.get("needle_pos"), retrieval_meta.get("query_pos")
        if type(np_r) is not int or type(qp_r) is not int or not (0 <= np_r < qp_r < t_sample):
            raise ValueError("retrieval_meta requires strict int positions 0 <= needle_pos < query_pos < T (`B04`)")

    # Validate independent two-hop probe mode, strict positions, flags, row-level & 16-gram distinctness (`B03/B04`)!
    if two_hop_batch is not None:
        if not isinstance(two_hop_meta, Mapping) or two_hop_meta.get("probe_mode") != "two_hop_associative":
            raise ValueError("two_hop_meta must specify probe_mode='two_hop_associative' (`B04`)")
        for flag_k in ("hops_separated", "all_spans_non_overlapping"):
            if flag_k in two_hop_meta and (type(two_hop_meta[flag_k]) is not bool or two_hop_meta[flag_k] is not True):
                raise ValueError(f"two_hop_meta[{flag_k!r}] must be bool True when present (`B04`)")
        t_2h = int(two_hop_batch.size(1))
        np_v, h2_v, qp_v = two_hop_meta.get("needle_pos"), two_hop_meta.get("hop2_pos"), two_hop_meta.get("query_pos")
        if (
            type(np_v) is not int or type(h2_v) is not int or type(qp_v) is not int
            or not (0 <= np_v < h2_v < qp_v < t_2h)
        ):
            raise ValueError(
                "two_hop_meta requires strict int positions 0 <= needle_pos < hop2_pos < query_pos < T (`B04`)"
            )
        if not _is_fake_mode_active():
            th_rows = [tuple(r) for r in two_hop_batch.detach().cpu().tolist()]
            for dom, eb in eval_batches.items():
                eb_rows = {tuple(r) for r in eb.detach().cpu().tolist()}
                if any(r in eb_rows for r in th_rows):
                    raise ValueError(f"two_hop_batch shares identical rows with eval_batches[{dom!r}] (`B04`)")
            if t_2h >= 16 and all(int(eb.size(1)) >= 16 for eb in eval_batches.values()):
                verify_global_16gram_disjointness_v80(
                    {**{f"eval_{d}": eb for d, eb in eval_batches.items()}, "probe_two_hop_associative": two_hop_batch}
                )

    # Enforce cal/eval (+ two-hop vs cal!) 16-gram disjointness inside observatory itself (`B10`)!
    cal_eval_disjoint_verified = False
    if cal_batches and verify_cal_eval_disjoint and not _is_fake_mode_active():
        disj_map: dict[str, Tensor] = {}
        cal_only_map: dict[str, Tensor] = {}
        for dom, t in eval_batches.items():
            if int(t.size(1)) < 16:
                raise ValueError(
                    f"eval split {dom!r} has seq_len={int(t.size(1))} < 16; cannot certify 16-gram disjointness"
                )
            disj_map[f"eval_{dom}"] = t
        for dom, t in cal_batches.items():
            if int(t.size(1)) < 16:
                raise ValueError(
                    f"cal split {dom!r} has seq_len={int(t.size(1))} < 16; cannot certify 16-gram disjointness"
                )
            disj_map[f"cal_{dom}"] = t
            cal_only_map[f"cal_{dom}"] = t
        verify_global_16gram_disjointness_v80(disj_map)
        if two_hop_batch is not None:
            if int(two_hop_batch.size(1)) < 16:
                raise ValueError(
                    f"two_hop split has seq_len={int(two_hop_batch.size(1))} < 16; cannot certify 16-gram disjointness"
                )
            verify_global_16gram_disjointness_v80({**cal_only_map, "probe_two_hop_associative": two_hop_batch})
        cal_eval_disjoint_verified = True

    model_dtype = next(model.parameters()).dtype
    model_dev = sample_ids.device

    # Genuine dtype-specific exact-cell parity verification BEFORE gate evaluation (`B03`)!
    parity_ok, parity_err = verify_exact_cell_parity_v80(
        device=model_dev, dtype=model_dtype, d_head=d_head, page_size=int(page_size)
    )

    diag_layers, ds_tv_layers = _select_diagnostic_layers_v80(n_layers)
    ds_tv_set = set(ds_tv_layers)

    calib_table: BucketCalibrationTableV80 | None = None
    calib_summary: dict[str, Any] = {"fitted": False, "total_count": 0.0, "max_abs_c": 0.0}
    try:
        if "A8" in arm_list and cal_batches:
            t_cal = time.perf_counter()
            calib_table = fit_model_bucket_calibration_v80(
                model, layer_refs, cal_batches,
                anchor_layers=anchor_layers, sink_len=sink_len, local_window=local_window,
                page_size=page_size, middle_b_open=middle_b_open, anchor_b_open=anchor_b_open,
                bucket_edges=bucket_edges, eta=calib_eta, q_chunk=q_chunk,
            )
            max_c = max((_scalar_f64(c.abs().amax()) for c in calib_table.c_table.values()), default=0.0)
            has_obs = bool(calib_table.total_count > 0.0)
            calib_summary = {
                "fitted": has_obs,
                "total_count": float(calib_table.total_count),
                "num_layers": len(calib_table.c_table),
                "bucket_edges": list(bucket_edges),
                "eta": float(calib_eta),
                "max_abs_c": max_c,
                "elapsed_s": time.perf_counter() - t_cal,
            }
            if not has_obs:
                calib_table = None
            _log(f"stage=calib_fit max_abs_c={max_c:.4f}")
            if monitor is not None and hasattr(monitor, "record_step"):
                monitor.record_step("stage4_calib_fit", time.perf_counter() - t_cal)

        # Dense reference forward on all eval domains (capturing only diagnostic layers)
        h_dense_by_dom: dict[str, Tensor] = {}
        qkv_dense_by_dom: dict[str, dict[int, tuple[Tensor, Tensor, Tensor]]] = {}
        for dom, ids in eval_batches.items():
            h_d, qkv_d = _forward_with_direct_attn_replacement_v80(
                model, ids, layer_refs, {}, capture_qkv_layers=diag_layers
            )
            h_dense_by_dom[dom] = h_d
            qkv_dense_by_dom[dom] = qkv_d
        _log(f"stage=dense_ref domains={len(eval_batches)}")

        def _make_arm_specs(arm_name: str, *, use_graph: bool) -> dict[int, Callable[[Tensor, Tensor, Tensor], Tensor]]:
            specs: dict[int, Callable[[Tensor, Tensor, Tensor], Tensor]] = {}
            for ref in layer_refs:
                li = ref.layer_idx
                if arm_name == "A6" and li in anchor_layers:
                    continue

                def _make_fn(
                    _li: int = li, _arm: str = arm_name, _ug: bool = use_graph
                ) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
                    def _fn(q_t: Tensor, k_t: Tensor, v_t: Tensor) -> Tensor:
                        res = compute_bridge_arm_layer_output_v80(
                            _arm, q_t, k_t, v_t,
                            layer_idx=_li, anchor_layers=anchor_layers,
                            sink_len=sink_len, local_window=local_window, page_size=page_size,
                            middle_b_open=middle_b_open, anchor_b_open=anchor_b_open,
                            tau_wake=tau_wake, calib_table=calib_table,
                            num_features_a9=num_features_a9, use_cuda_graph=_ug, q_chunk=q_chunk,
                        )
                        return res["o_out"]
                    return _fn

                specs[li] = _make_fn()
            return specs

        arms_out: dict[str, Any] = {}
        diag_arm = next((a for a in ("A8", "A7", "A5", "A4") if a in arm_list), None)
        diag_acc: dict[str, float] = {
            "sound_alarm_fn_total": 0.0,
            "fire_total": 0.0,
            "budget_kl_fire_missed_total": 0.0,
            "budget_kl_fire_total": 0.0,
            "tv_sum": 0.0,
            "tv_count": 0.0,
            "eps_mean_sum": 0.0,
            "eps_max": 0.0,
            "eps_post_calib_max": 0.0,
            "width_mean_sum": 0.0,
            "open_pages_mean_sum": 0.0,
            "closed_cells_mean_sum": 0.0,
            "lse_max_abs_err": 0.0,
            "layer_diag_count": 0.0,
            "md_dense_sum": 0.0,
            "md_bridge_sum": 0.0,
        }

        for arm in arm_list:
            t_arm = time.perf_counter()
            dom_kl: dict[str, float] = {}
            dom_lb: dict[str, float] = {}
            dom_ub: dict[str, float] = {}
            dom_elapsed: dict[str, float] = {}

            for dom, ids in eval_batches.items():
                t_d = time.perf_counter()
                if arm == "A0":
                    kl_r = compute_streamed_terminal_kl_v80(
                        h_dense_by_dom[dom], h_dense_by_dom[dom], lm_head, chunk_v=chunk_v, token_chunk=token_chunk
                    )
                    dom_kl[dom] = _scalar_f64(kl_r["kl_mean"])
                    dom_lb[dom] = _scalar_f64(kl_r["kl_ts_lb"])
                    dom_ub[dom] = _scalar_f64(kl_r["kl_ts_ub"])
                    dom_elapsed[dom] = time.perf_counter() - t_d
                    continue

                need_diag = arm == diag_arm
                specs = _make_arm_specs(arm, use_graph=use_cuda_graph)
                h_arm, qkv_arm = _forward_with_direct_attn_replacement_v80(
                    model, ids, layer_refs, specs, capture_qkv_layers=diag_layers if need_diag else ()
                )
                kl_r = compute_streamed_terminal_kl_v80(
                    h_dense_by_dom[dom], h_arm, lm_head,
                    chunk_v=chunk_v, token_chunk=token_chunk, need_per_token=need_diag,
                )
                dom_kl[dom] = _scalar_f64(kl_r["kl_mean"])
                dom_lb[dom] = _scalar_f64(kl_r["kl_ts_lb"])
                dom_ub[dom] = _scalar_f64(kl_r["kl_ts_ub"])
                dom_elapsed[dom] = time.perf_counter() - t_d

                if need_diag:
                    tok_kl = kl_r.get("kld_per_token")
                    ret_m = retrieval_meta if dom == "multi_decoy_retrieval" else None
                    for li in diag_layers:
                        q_r, k_r, _ = qkv_dense_by_dom[dom][li]
                        q_p, k_p, v_p = qkv_arm[li]
                        ld = _evaluate_layer_bridge_diagnostics_v80(
                            q_r, k_r, q_p, k_p, v_p,
                            arm=arm, layer_idx=li, anchor_layers=anchor_layers,
                            sink_len=sink_len, local_window=local_window, page_size=page_size,
                            middle_b_open=middle_b_open, anchor_b_open=anchor_b_open,
                            tau_wake=tau_wake, calib_table=calib_table,
                            token_kl=tok_kl, retrieval_meta=ret_m, q_chunk=q_chunk,
                            compute_routing_tv=(li in ds_tv_set),
                        )
                        if li in ds_tv_set:
                            diag_acc["tv_sum"] += ld["routing_tv_sum"]
                            diag_acc["tv_count"] += ld["routing_tv_count"]
                        diag_acc["sound_alarm_fn_total"] += ld["alarm_fn_count"]
                        diag_acc["fire_total"] += ld["fire_count"]
                        diag_acc["budget_kl_fire_missed_total"] += ld["budget_kl_fire_missed"]
                        diag_acc["budget_kl_fire_total"] += ld["budget_kl_fire_total"]
                        diag_acc["eps_mean_sum"] += ld["eps_mean"]
                        diag_acc["eps_max"] = max(diag_acc["eps_max"], ld["eps_max"])
                        diag_acc["eps_post_calib_max"] = max(diag_acc["eps_post_calib_max"], ld["eps_post_calib_max"])
                        diag_acc["width_mean_sum"] += ld["width_mean"]
                        diag_acc["open_pages_mean_sum"] += ld["open_pages_mean"]
                        diag_acc["closed_cells_mean_sum"] += ld["closed_cells_mean"]
                        diag_acc["lse_max_abs_err"] = max(diag_acc["lse_max_abs_err"], ld["lse_max_abs_err"])
                        diag_acc["layer_diag_count"] += 1.0
                        if "needle_mass_dense_sum" in ld:
                            diag_acc["md_dense_sum"] += ld["needle_mass_dense_sum"]
                            diag_acc["md_bridge_sum"] += ld["needle_mass_bridge_sum"]

            # Clear cached static graph buffers between arms (`B08`)!
            clear_bridge_cuda_graph_cache_v80()
            vals = list(dom_kl.values())
            arms_out[arm] = {
                "per_domain_terminal_kl": dom_kl,
                "per_domain_kl_lb": dom_lb,
                "per_domain_kl_ub": dom_ub,
                "per_domain_elapsed_s": dom_elapsed,
                "mean_terminal_kl": sum(vals) / float(max(1, len(vals))),
                "worst_domain_terminal_kl": max(vals) if vals else 0.0,
                "elapsed_s": time.perf_counter() - t_arm,
                "subquadratic_all_layers": arm in SUBQUADRATIC_BRIDGE_ARMS_V80,
            }
            _log(
                f"arm={arm} mean_kl={arms_out[arm]['mean_terminal_kl']:.5f} "
                f"worst={arms_out[arm]['worst_domain_terminal_kl']:.5f}"
            )
            if monitor is not None and hasattr(monitor, "record_step"):
                monitor.record_step(f"stage4_arm_{arm}", time.perf_counter() - t_arm)

        # Independent two-hop associative probe on MATCHED dense vs autonomous bridge trajectories (`B04`)!
        th_dense_sum, th_bridge_sum = 0.0, 0.0
        two_hop_evaluated = False
        if two_hop_batch is not None and two_hop_meta is not None and diag_arm is not None:
            two_hop_evaluated = True
            _, qkv_2h_dense = _forward_with_direct_attn_replacement_v80(
                model, two_hop_batch, layer_refs, {}, capture_qkv_layers=diag_layers
            )
            specs_2h = _make_arm_specs(diag_arm, use_graph=False)
            _, qkv_2h_bridge = _forward_with_direct_attn_replacement_v80(
                model, two_hop_batch, layer_refs, specs_2h, capture_qkv_layers=diag_layers
            )
            for li in diag_layers:
                q_2d, k_2d, _ = qkv_2h_dense[li]
                q_2b, k_2b, v_2b = qkv_2h_bridge[li]
                d2 = _evaluate_layer_bridge_diagnostics_v80(
                    q_2d, k_2d, q_2b, k_2b, v_2b,
                    arm=diag_arm, layer_idx=li, anchor_layers=anchor_layers,
                    sink_len=sink_len, local_window=local_window, page_size=page_size,
                    middle_b_open=middle_b_open, anchor_b_open=anchor_b_open,
                    tau_wake=tau_wake, calib_table=calib_table,
                    retrieval_meta=two_hop_meta, q_chunk=q_chunk, compute_routing_tv=False,
                )
                th_dense_sum += d2.get("needle_mass_dense_sum", 0.0)
                th_bridge_sum += d2.get("needle_mass_bridge_sum", 0.0)
    finally:
        clear_bridge_cuda_graph_cache_v80()

    n_ld = max(1.0, diag_acc["layer_diag_count"])
    md_ratio = diag_acc["md_bridge_sum"] / diag_acc["md_dense_sum"] if diag_acc["md_dense_sum"] > 1.0e-12 else None
    th_ratio = th_bridge_sum / th_dense_sum if (two_hop_evaluated and th_dense_sum > 1.0e-12) else None
    fire_leak = (
        diag_acc["budget_kl_fire_missed_total"] / diag_acc["budget_kl_fire_total"]
        if diag_acc["budget_kl_fire_total"] > 1.0e-12
        else None
    )
    routing_tv = diag_acc["tv_sum"] / diag_acc["tv_count"] if diag_acc["tv_count"] > 0.0 else None

    n_leaves_valid = max(0, t_sample - int(sink_len)) // int(page_size)
    n_pow2 = 1
    while n_pow2 < max(1, n_leaves_valid):
        n_pow2 *= 2
    padded_nodes = 2 * n_pow2 - 1
    compact_slots = compact_tree_slots_v80(n_leaves_valid)
    nb = node_bytes_v80(d_head)

    diagnostics: dict[str, Any] = {
        "evaluated_arm": diag_arm,
        "diagnostic_layers": diag_layers,
        "downstream_tv_layers": ds_tv_layers,
        "sound_alarm_fn_total": diag_acc["sound_alarm_fn_total"],
        "fire_total": diag_acc["fire_total"],
        "budget_kl_fire_total": diag_acc["budget_kl_fire_total"],
        "budget_truncated_kl_firing_leak": fire_leak,
        "routing_tv_count": diag_acc["tv_count"],
        "mean_downstream_routing_tv": routing_tv,
        "multidecoy_needle_mass_dense_sum": diag_acc["md_dense_sum"],
        "multidecoy_needle_mass_bridge_sum": diag_acc["md_bridge_sum"],
        "multidecoy_needle_mass_ratio_vs_dense": md_ratio,
        "two_hop_evaluated": two_hop_evaluated,
        "two_hop_distinct_from_multidecoy": two_hop_evaluated,
        "two_hop_needle_mass_dense_sum": th_dense_sum,
        "two_hop_needle_mass_bridge_sum": th_bridge_sum,
        "two_hop_needle_mass_ratio_vs_dense": th_ratio,
        "eps_mean": diag_acc["eps_mean_sum"] / n_ld,
        "eps_max": diag_acc["eps_max"],
        "eps_post_calib_max": diag_acc["eps_post_calib_max"],
        "width_mean": diag_acc["width_mean_sum"] / n_ld,
        "open_pages_mean": diag_acc["open_pages_mean_sum"] / n_ld,
        "closed_cells_mean": diag_acc["closed_cells_mean_sum"] / n_ld,
        "lse_max_abs_err": diag_acc["lse_max_abs_err"],
    }
    report: dict[str, Any] = {
        "config": {
            "eval_batch_size": eval_bs,
            "seq_len": t_sample,
            "sink_len": int(sink_len),
            "local_window": int(local_window),
            "page_size": int(page_size),
            "middle_b_open": int(middle_b_open),
            "anchor_b_open": int(anchor_b_open),
            "anchor_layers": list(anchor_layers),
            "tau_wake": float(tau_wake),
            "num_features_a9": int(num_features_a9),
            "q_chunk": int(q_chunk),
            "node_bytes": nb,
            "compact_tree_slots_per_layer": compact_slots,
            "padded_tree_nodes_per_layer": padded_nodes,
            "extra_bytes_per_layer": eval_bs * compact_slots * h_kv * nb,
            "padded_extra_bytes_per_layer": eval_bs * padded_nodes * h_kv * nb,
        },
        "calibration": {**calib_summary, "cal_eval_disjoint_verified": cal_eval_disjoint_verified},
        "cal_eval_disjoint_verified": cal_eval_disjoint_verified,
        "arms": arms_out,
        "diagnostics": diagnostics,
        "exact_cell_parity_ok": parity_ok,
        "exact_cell_parity_max_err": parity_err,
        "free_generation_no_regression": free_generation_no_regression,
        "free_generation_evidence": (
            dict(free_generation_evidence) if isinstance(free_generation_evidence, Mapping) else None
        ),
        "elapsed_s": time.perf_counter() - t0_all,
    }
    report["acceptance_gates"] = evaluate_stage4_acceptance_gates_v80(report)
    return report
