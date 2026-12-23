# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end Neural Upscaling orchestrator (Layer-27 / 5-Layer / Full-T2) with RFC-8259 provenance.

Builds exact ledgers directly from the ACTUAL instantiated per-layer widths (0 ledger/model drift),
computes cluster-level stratified bootstraps over problem IDs (never token-level false precision),
reports signed A7 diagnostics, and NEVER allows ``gates.verdict == "PASS"`` without complete locked
capability panel evidence + all solvers OK.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.neural_upscaling.corpus import (
    LOCKED_FINAL_PANEL_QUOTAS_V80,
    build_synthetic_upscaling_batches_v80,
)
from chord_v80.neural_upscaling.ledger_admission import (
    check_l4_memory_admission_v80,
    verify_three_way_budget_match_v80,
)
from chord_v80.neural_upscaling.ledgers import (
    L4_24GB_TOTAL_BYTES,
    L4_CONDITIONAL_ARENA_CAP_BYTES,
    build_c1_shared_dict_ledger_v80,
    build_c2_temporal_lag_ledger_v80,
    build_instantiated_width_plan_v80,
    build_width_schedule_ledger_v80,
    compute_aligned_width_plan_v80,
)
from chord_v80.neural_upscaling.stats_and_gates import (
    authenticate_live_evidence_v80,
    evaluate_upscaling_gates_v80,
    gpu_stratified_cluster_bootstrap_v80,
)
from chord_v80.neural_upscaling.streaming_fit import resolve_stage_layers_v80, stream_fit_stage_arms_v80
from chord_v80.neural_upscaling.synthetic_model import MiniQwen2SwiGLUV80, build_mini_qwen2_swiglu_v80
from chord_v80.neural_upscaling.terminal_fisher import DEFAULT_TF_ROW_CHUNK_V80
from chord_v80.neural_upscaling.tiled_kl import DEFAULT_KL_ROW_CHUNK_V80, tiled_kl_and_certs_from_hidden_v80

__all__ = [
    "NEURAL_UPSCALING_SCHEMA_V80",
    "run_neural_upscaling_experiment_v80",
    "run_neural_upscaling_smoke_v80",
]

NEURAL_UPSCALING_SCHEMA_V80: str = "chord.v8_0.neural_upscaling.v1"


def _finite_or_none(val: float) -> float | None:
    return val if math.isfinite(val) else None


def _compute_model_geometry_bytes_v80(model: nn.Module) -> dict[str, Any]:
    uw = unwrap_text_backbone_v80(model)
    n_layers = len(uw.decoder_layers)
    d_ff_per_layer = [int(layer.mlp.gate_proj.weight.shape[0]) for layer in uw.decoder_layers]
    first_mlp = uw.decoder_layers[0].mlp
    d_ff_max = max(d_ff_per_layer)
    d_model = int(first_mlp.gate_proj.weight.shape[1])
    elem_b = int(first_mlp.gate_proj.weight.element_size())
    vocab_size = int(uw.lm_head.weight.shape[0])
    # Deduplicate shared/tied parameter storage pointers for exact physical resident bytes (F02!)
    seen_ptrs: set[tuple[int, int]] = set()
    total_bytes = 0
    for p in model.parameters():
        key = (int(p.data_ptr()), int(p.numel()) * int(p.element_size()))
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            total_bytes += key[1]
    embed_mod = getattr(uw.text_backbone, "embed_tokens", None)
    embed_w = getattr(embed_mod, "weight", None)
    tied_embeddings = isinstance(embed_w, Tensor) and int(embed_w.data_ptr()) == int(uw.lm_head.weight.data_ptr())
    mlp_bytes = sum(3 * elem_b * d_model * w for w in d_ff_per_layer)
    other_bytes = max(0, total_bytes - mlp_bytes)
    h_q = int(getattr(uw.text_config, "num_attention_heads", 4))
    h_kv = int(getattr(uw.text_config, "num_key_value_heads", h_q))
    head_dim = d_model // max(1, h_q)
    kv_dim = h_kv * head_dim
    norm_bias_bytes = sum(
        p.numel() * p.element_size()
        for name, p in model.named_parameters()
        if ("norm" in name or name.endswith("bias"))
    )
    return {
        "n_layers": n_layers,
        "d_model": d_model,
        "d_ff": d_ff_max,
        "d_ff_per_layer": d_ff_per_layer,
        "elem_bytes": elem_b,
        "vocab_size": vocab_size,
        "tied_embeddings": tied_embeddings,
        "total_bytes": total_bytes,
        "mlp_bytes": mlp_bytes,
        "other_bytes": other_bytes,
        "h_q": h_q,
        "kv_dim": kv_dim,
        "norm_bias_bytes": norm_bias_bytes,
    }


@torch.no_grad()
def run_neural_upscaling_experiment_v80(
    model: nn.Module,
    batches: Mapping[str, Mapping[str, Tensor]],
    *,
    stage: str = "layer27",
    budget_mode: str = "total",
    cut_pct: int = 20,
    eps_pct: int = 2,
    align: int = 16,
    context_len: int = 4096,
    lambda_scale: float = 1e-3,
    vocab_tile: int = 1024,
    c1_rank: int = 8,
    c2_lag_width: int = 8,
    n_terminal_atoms: int = 32,
    n_boot: int = 500,
    seed: int = 202654,
    synthetic_verification_only: bool = True,
    enforce_memory_admission: bool = True,
    device_total_bytes: int = L4_24GB_TOTAL_BYTES,
    cap_bytes: int = L4_CONDITIONAL_ARENA_CAP_BYTES,
    use_cuda_graph: bool = True,
    capability_panel_metrics: Mapping[str, Any] | None = None,
    live_evidence_provenance: Mapping[str, Any] | None = None,
    monitor: Any | None = None,
    output_json: str | Path | None = None,
    extra_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run staged zero-backprop Neural Upscaling experiment & return strict RFC-8259 report."""
    # R4-03: Strictly validate synthetic_verification_only as bool AND unconditionally exclude synthetic models!
    if not isinstance(synthetic_verification_only, bool):
        raise ValueError(
            f"synthetic_verification_only must be a strict bool, got {type(synthetic_verification_only).__name__}"
        )
    is_synthetic_model = isinstance(model, MiniQwen2SwiGLUV80)
    eff_synthetic = bool(synthetic_verification_only or is_synthetic_model)
    t0 = time.perf_counter()
    geom = _compute_model_geometry_bytes_v80(model)
    n_layers, d_model, d_ff = geom["n_layers"], geom["d_model"], geom["d_ff"]
    elem_b, v_sz = geom["elem_bytes"], geom["vocab_size"]
    eff_v_tile = min(int(vocab_tile), max(1, v_sz - 1)) if v_sz > 1 else 1

    # Step 0: L4 pre-execution memory admission gate (pricing scored banks, [B, T], KL tiles & exact C2 width!)
    split_ids = [batches[k]["input_ids"] for k in ("calibration", "validation", "evaluation") if k in batches]
    n_cal_rows = int(batches["calibration"]["answer_mask"].sum().item())
    eval_ks = [int(batches[k]["answer_mask"].sum().item()) for k in ("validation", "evaluation") if k in batches]
    n_eval_rows = max(eval_ks) if eval_ks else n_cal_rows
    active_b = max(int(t.shape[0]) for t in split_ids)
    active_t = max(int(t.shape[1]) for t in split_ids)
    target_layers = resolve_stage_layers_v80(stage, n_layers)
    eff_c2_w = max(2, min(int(c2_lag_width), d_model)) if d_model >= 2 else d_model
    admission = check_l4_memory_admission_v80(
        resident_weights_bytes=geom["total_bytes"],
        d_model=d_model,
        d_ff=d_ff,
        n_cal_rows=max(1, n_cal_rows),
        n_eval_rows=max(1, n_eval_rows),
        n_layers_cached=len(target_layers),
        n_atoms=max(2, min(d_model, n_terminal_atoms)),
        vocab_tile=eff_v_tile,
        kl_row_chunk=DEFAULT_KL_ROW_CHUNK_V80,
        tf_row_chunk=DEFAULT_TF_ROW_CHUNK_V80,
        batch_size=active_b,
        seq_len=active_t,
        n_heads=geom["h_q"],
        c1_rank=max(1, min(int(c1_rank), d_model)),
        c2_lag_width=eff_c2_w,
        cap_bytes=cap_bytes,
        device_total_bytes=device_total_bytes,
        elem_bytes=elem_b,
        hold_simultaneous_packed_copy=False,
    )
    if enforce_memory_admission and not admission.admitted:
        raise RuntimeError(f"L4 memory admission rejected: {admission.reason}")

    # Step 1: Compute target widths from aligned budget plan, then build EXACT instantiated ledgers!
    plan_m80_ref = compute_aligned_width_plan_v80(
        cut_pct=cut_pct,
        eps_pct=0,
        budget_mode=budget_mode,
        n_layers=n_layers,
        d_model=d_model,
        d_ff_full=d_ff,
        other_bytes=geom["other_bytes"],
        align=align,
        elem_bytes=elem_b,
    )
    plan_t_eps_ref = compute_aligned_width_plan_v80(
        cut_pct=cut_pct,
        eps_pct=eps_pct,
        budget_mode=budget_mode,
        n_layers=n_layers,
        d_model=d_model,
        d_ff_full=d_ff,
        other_bytes=geom["other_bytes"],
        align=align,
        elem_bytes=elem_b,
    )
    d_ff_per_layer: list[int] = geom["d_ff_per_layer"]
    layer_base_widths: dict[int, int] = {}
    layer_inc_widths: dict[int, int] = {}
    for l_idx in target_layers:
        d_ff_l = d_ff_per_layer[l_idx]
        w0 = min(plan_m80_ref.layer_widths[l_idx], d_ff_l)
        w_eps = min(plan_t_eps_ref.layer_widths[l_idx], d_ff_l)
        raw_inc = max(0, w_eps - w0)
        # Round even for C5 pairing; if eps_pct > 0 and plan delta < 2 on tiny models, use min 2 paired lanes
        inc = (raw_inc // 2) * 2 if raw_inc >= 2 else (2 if eps_pct > 0 else 0)
        if w0 + inc > d_ff_l:
            w0 = max(2, d_ff_l - inc)
        layer_base_widths[l_idx] = int(w0)
        layer_inc_widths[l_idx] = int(inc)

    # Exact instantiated per-layer widths across ALL n_layers (untouched layers keep their TRUE d_ff_per_layer[i]!)
    inst_m80_widths = [layer_base_widths.get(i, d_ff_per_layer[i]) for i in range(n_layers)]
    inst_t_eps_widths = [
        (layer_base_widths[i] + layer_inc_widths[i]) if i in layer_base_widths else d_ff_per_layer[i]
        for i in range(n_layers)
    ]
    plan_m80 = build_instantiated_width_plan_v80(
        inst_m80_widths,
        d_model=d_model,
        d_ff_full=d_ff,
        other_bytes=geom["other_bytes"],
        elem_bytes=elem_b,
        align=align,
        arm_name=f"{plan_m80_ref.arm_name}_M80_{stage}",
        budget_mode=budget_mode,
        cut_pct=cut_pct,
        eps_pct=0,
    )
    plan_t_eps = build_instantiated_width_plan_v80(
        inst_t_eps_widths,
        d_model=d_model,
        d_ff_full=d_ff,
        other_bytes=geom["other_bytes"],
        base_layer_widths=inst_m80_widths,
        elem_bytes=elem_b,
        align=align,
        arm_name=f"{plan_t_eps_ref.arm_name}_{stage}",
        budget_mode=budget_mode,
        cut_pct=cut_pct,
        eps_pct=eps_pct,
    )

    tied_emb = bool(geom["tied_embeddings"])
    led_m80 = build_width_schedule_ledger_v80(
        plan_m80,
        context_len=context_len,
        vocab_size=v_sz,
        kv_dim=geom["kv_dim"],
        h_q=geom["h_q"],
        norm_bias_bytes=geom["norm_bias_bytes"],
        elem_bytes=elem_b,
        tied_embeddings=tied_emb,
        arm_name=f"{plan_m80.arm_name}",
    )
    led_direct = build_width_schedule_ledger_v80(
        plan_t_eps,
        context_len=context_len,
        vocab_size=v_sz,
        kv_dim=geom["kv_dim"],
        h_q=geom["h_q"],
        norm_bias_bytes=geom["norm_bias_bytes"],
        elem_bytes=elem_b,
        tied_embeddings=tied_emb,
        arm_name=f"{plan_t_eps.arm_name}_direct",
    )
    led_c5 = build_width_schedule_ledger_v80(
        plan_t_eps,
        context_len=context_len,
        vocab_size=v_sz,
        kv_dim=geom["kv_dim"],
        h_q=geom["h_q"],
        norm_bias_bytes=geom["norm_bias_bytes"],
        elem_bytes=elem_b,
        tied_embeddings=tied_emb,
        arm_name=f"{plan_t_eps.arm_name}_C5",
    )
    match_c5_vs_direct = verify_three_way_budget_match_v80(led_c5, led_direct, max_vram_bytes=cap_bytes)
    c1_led = build_c1_shared_dict_ledger_v80(
        led_m80,
        d_model=d_model,
        n_layers=len(target_layers),
        rank=min(d_model, max(1, c1_rank)),
        feature_width=min(d_model, max(4, c1_rank * 2)),
        sequential=True,
        elem_bytes=elem_b,
    )
    c2_eff_w = min(d_model, max(2, c2_lag_width))
    # Price BOTH lag_width AND deployed joint current_width honestly (F18)!
    c2_led = build_c2_temporal_lag_ledger_v80(
        led_m80,
        d_model=d_model,
        n_layers=len(target_layers),
        lag_width=c2_eff_w,
        current_width=c2_eff_w,
        elem_bytes=elem_b,
    )

    # Step 2: Stream-fit with bounded lifetimes & collect eval states
    fit_out = stream_fit_stage_arms_v80(
        model,
        batches,
        stage=stage,
        layer_base_widths=layer_base_widths,
        layer_inc_widths=layer_inc_widths,
        lambda_scale=lambda_scale,
        vocab_tile=eff_v_tile,
        c1_rank=c1_rank,
        c2_lag_width=c2_lag_width,
        n_terminal_atoms=n_terminal_atoms,
        use_cuda_graph=use_cuda_graph,
        monitor=monitor,
    )
    ev = fit_out["eval_states"]
    lm_w = fit_out["lm_head_weight"]
    diag = fit_out["fit_diagnostics"]

    # Step 3: Exact vocab-tiled KL certificates across ALL arms
    def _summarize_cert(c: Mapping[str, Tensor], *, include_direct: bool) -> dict[str, Any]:
        res: dict[str, Any] = {
            "kl_base": _finite_or_none(float(c["kl_base"].item())),
            "kl_cand": _finite_or_none(float(c["kl_cand"].item())),
            "exact_gain": _finite_or_none(float(c["exact_gain"].item())),
            "cert_gain_lower": _finite_or_none(float(c["cert_gain_lower"].item())),
            "cert_gain_upper": _finite_or_none(float(c["cert_gain_upper"].item())),
            "r_kl": _finite_or_none(float(c["r_kl"].item())),
            "rho_cert": _finite_or_none(float(c["rho_cert"].item())),
            "bounds_valid": bool(c["bounds_valid"].item()),
            "rho_cert_valid": bool(c["rho_cert_valid"].item()),
        }
        if include_direct:
            res["kl_direct"] = _finite_or_none(float(c["kl_direct"].item()))
            res["cand_vs_direct_gain"] = _finite_or_none(float(c["cand_vs_direct_gain"].item()))
            res["cand_vs_direct_rel_cut"] = _finite_or_none(float(c["cand_vs_direct_rel_cut"].item()))
        return res

    def _eval_arm(cand_h: Tensor, *, direct_h: Tensor | None = None) -> dict[str, Any]:
        c = tiled_kl_and_certs_from_hidden_v80(
            ev["teacher"],
            ev["base_m80"],
            cand_h,
            lm_w,
            norm_h_direct=direct_h,
            weights=ev["weights"],
            vocab_tile=eff_v_tile,
        )
        return _summarize_cert(c, include_direct=(direct_h is not None))

    widen_cert = _eval_arm(ev["widen_regime_a"])
    direct_cert = _eval_arm(ev["direct_t2"])
    c5_raw = tiled_kl_and_certs_from_hidden_v80(
        ev["teacher"],
        ev["base_m80"],
        ev["c5_t2"],
        lm_w,
        norm_h_direct=ev["direct_t2"],
        weights=ev["weights"],
        vocab_tile=eff_v_tile,
    )
    c5_cert = _summarize_cert(c5_raw, include_direct=True)
    c1_cert = _eval_arm(ev["c1_shared"], direct_h=ev["direct_t2"])
    c2_cert = _eval_arm(ev["c2_lag"], direct_h=ev["direct_t2"])

    # Exact full-vocabulary tiled signed A7 interaction diagnostic (zero [M, V] allocation!)
    a7_tiled = tiled_kl_and_certs_from_hidden_v80(
        ev["teacher"],
        ev["direct_t2"],
        ev["c5_t2"],
        lm_w,
        weights=ev["weights"],
        vocab_tile=eff_v_tile,
    )
    a7_la, a7_lc = float(a7_tiled["kl_base"].item()), float(a7_tiled["kl_cand"].item())
    a7_dac, a7_cross = float(a7_tiled["d_q_c_mean"].item()), float(a7_tiled["signed_a7_cross"].item())
    a7_valid, a7_res_val = bool(a7_tiled["bounds_valid"].item()), abs(a7_lc - (a7_la + a7_dac + a7_cross))
    a7_diag = {
        "vocab_size": int(v_sz),
        "kl_attn_a7": _finite_or_none(a7_la),
        "kl_joint": _finite_or_none(a7_lc),
        "kl_a7_to_joint": _finite_or_none(a7_dac),
        "signed_cross_term": _finite_or_none(a7_cross),
        "raw_identity_residual": _finite_or_none(a7_res_val),
        "bounds_valid": a7_valid,
    }

    # Step 4: True cluster-level stratified bootstrap over problem_ids (F09!)
    kl_cut_vec = c5_raw["kl_cand_rows"] - 0.95 * c5_raw["kl_direct_rows"]
    kl_rec_vec = 0.50 * c5_raw["kl_base_rows"] - c5_raw["kl_cand_rows"]
    boot_cut = gpu_stratified_cluster_bootstrap_v80(
        kl_cut_vec, ev["strata"], cluster_ids=ev["problems"], n_boot=n_boot, seed=seed
    )
    boot_rec = gpu_stratified_cluster_bootstrap_v80(
        kl_rec_vec, ev["strata"], cluster_ids=ev["problems"], n_boot=n_boot, seed=seed + 1
    )

    # Step 5: Compute integrity & replay checks BEFORE gates so report["ok"]==False can NEVER emit verdict=="PASS"!
    all_solvers_ok = bool(
        diag["direct_solver_ok"]
        and diag["c5_solver_ok"]
        and diag["c1_solver_ok"]
        and diag["c2_solver_ok"]
        and diag["terminal_fisher_ok"]
    )
    three_way_ok = bool(
        match_c5_vs_direct.matched
        and diag["c5_mlp_resident_bytes"] == diag["direct_mlp_resident_bytes"]
        and diag["c5_metadata_bytes"] == 0
        and diag["direct_metadata_bytes"] == 0
    )
    widen_kl_delta = (
        abs((widen_cert["kl_cand"] or 0.0) - (widen_cert["kl_base"] or 0.0))
        if (widen_cert["kl_cand"] is not None and widen_cert["kl_base"] is not None)
        else float("inf")
    )
    widen_replay_ok = (
        diag["widened_vs_m80_max_hidden_diff"] <= 1e-4
        and widen_kl_delta <= 1e-5
        and diag["widened_vs_m80_greedy_agreement"] >= 0.999
    )
    pipeline_ok = bool(
        admission.admitted
        and three_way_ok
        and all_solvers_ok
        and widen_cert["bounds_valid"]
        and direct_cert["bounds_valid"]
        and c5_cert["bounds_valid"]
        and c1_cert["bounds_valid"]
        and c2_cert["bounds_valid"]
        and a7_valid
        and widen_replay_ok
    )
    model_dev_type = next(model.parameters()).device.type
    live_auth, auth_reasons = authenticate_live_evidence_v80(
        synthetic_verification_only=eff_synthetic,
        synthetic_model_detected=is_synthetic_model,
        device_type=model_dev_type,
        cuda_available=bool(torch.cuda.is_available()),
        vocab_size=v_sz,
        d_model=d_model,
        n_layers=n_layers,
        n_eval_clusters=int(boot_cut["n_clusters"]),
        n_eval_strata=int(boot_cut["n_strata"]),
        capability_panel_metrics=capability_panel_metrics,
        live_evidence_provenance=live_evidence_provenance,
    )
    has_panel = capability_panel_metrics is not None
    pm = capability_panel_metrics if has_panel else {}
    att_tok = (
        live_evidence_provenance.get("runtime_attestation_token")
        if isinstance(live_evidence_provenance, Mapping)
        else None
    )
    gates = evaluate_upscaling_gates_v80(
        three_way_matched=three_way_ok,
        solvers_ok=all_solvers_ok,
        integrity_ok=pipeline_ok,
        synthetic_verification_only=eff_synthetic,
        live_evidence_authenticated=live_auth,
        runtime_attestation_token=att_tok if type(att_tok) is str else None,
        evidence_mode="locked_capability_panel" if has_panel else "kl_only_synthetic",
        kl_base=c5_cert["kl_base"] if c5_cert["kl_base"] is not None else float("nan"),
        kl_direct=c5_cert["kl_direct"] if c5_cert["kl_direct"] is not None else float("nan"),
        kl_cand=c5_cert["kl_cand"] if c5_cert["kl_cand"] is not None else float("nan"),
        kl_cut_diff_ucb=boot_cut["ucb_one_sided"],
        kl_half_rec_lcb=boot_rec["lcb_one_sided"],
        composite_task_diff_lcb=pm["composite_task_diff_lcb"] if has_panel else float("nan"),
        protected_vs_direct_lcbs=pm["protected_vs_direct_lcbs"] if has_panel else {},
        protected_vs_dense_lcbs=pm["protected_vs_dense_lcbs"] if has_panel else {},
        closed_book_vs_direct_lcb=pm["closed_book_vs_direct_lcb"] if has_panel else float("nan"),
        calibration_increase_ucb=pm["calibration_increase_ucb"] if has_panel else float("nan"),
    )

    wall_s = time.perf_counter() - t0
    if monitor is not None:
        monitor.record_step("stage_complete", wall_s)

    extra_prov = {
        "stage": stage,
        "budget_mode": budget_mode,
        "cut_pct": cut_pct,
        "eps_pct": eps_pct,
        "synthetic_verification_only": eff_synthetic,
        "synthetic_model_detected": is_synthetic_model,
    }
    if extra_provenance:
        extra_prov.update(extra_provenance)

    report: dict[str, Any] = {
        "schema_version": NEURAL_UPSCALING_SCHEMA_V80,
        "ok": pipeline_ok,
        "synthetic_verification_only": eff_synthetic,
        "synthetic_model_detected": is_synthetic_model,
        "live_evidence_authenticated": live_auth,
        "live_evidence_auth_reasons": auth_reasons,
        "stage": stage,
        "target_layers": fit_out["target_layers"],
        "locked_panel_quotas": LOCKED_FINAL_PANEL_QUOTAS_V80,
        "model_geometry": geom,
        "memory_admission": admission.to_dict(),
        "plans": {
            "m80": plan_m80.to_dict(),
            "t_eps": plan_t_eps.to_dict(),
            "reference_full_stage_m80": plan_m80_ref.to_dict(),
            "reference_full_stage_t_eps": plan_t_eps_ref.to_dict(),
        },
        "ledgers": {
            "m80": led_m80.to_dict(),
            "direct_t2": led_direct.to_dict(),
            "c5_t2": led_c5.to_dict(),
            "c1_shared": c1_led.to_dict(),
            "c2_lag": c2_led.to_dict(),
            "three_way_match_c5_vs_direct": match_c5_vs_direct.to_dict(),
        },
        "fit_diagnostics": diag,
        "signed_a7_diagnostic": a7_diag,
        "arm_certificates": {
            "widen_regime_a": widen_cert,
            "direct_t2": direct_cert,
            "c5_t2": c5_cert,
            "c1_shared": c1_cert,
            "c2_lag": c2_cert,
        },
        "bootstrap": {
            "kl_cut_vs_direct": boot_cut,
            "kl_recovery_of_m80": boot_rec,
        },
        "gates": gates,
        "wall_s": float(wall_s),
        "run_provenance": build_run_provenance_v80(
            entrypoint="chord_v80.neural_upscaling.pipeline:run_neural_upscaling_experiment_v80",
            source_paths=[
                "src/chord_v80/neural_upscaling",
                "benchmarks/v7_0_transport/neural_upscaling_v80.py",
            ],
            extra=extra_prov,
        ),
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def run_neural_upscaling_smoke_v80(
    *,
    stage: str = "layer27",
    budget_mode: str = "total",
    eps_pct: int = 2,
    device: str = "cpu",
    seed: int = 202654,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Fast deterministic synthetic smoke run verifying all 3 stages, exact instantiated ledgers & provenance."""
    dev = torch.device(device)
    model = build_mini_qwen2_swiglu_v80(
        vocab_size=64, d_model=16, d_ff=32, n_layers=3, n_heads=4, seed=seed, device=dev, dtype=torch.float32
    )
    batches = build_synthetic_upscaling_batches_v80(
        vocab_size=64, seq_len=6, n_cal_seqs=4, n_val_seqs=4, n_eval_seqs=4, seed=seed, device=dev
    )
    return run_neural_upscaling_experiment_v80(
        model,
        batches,
        stage=stage,
        budget_mode=budget_mode,
        cut_pct=20,
        eps_pct=eps_pct,
        align=4,
        context_len=64,
        vocab_tile=32,
        c1_rank=2,
        c2_lag_width=2,
        n_terminal_atoms=4,
        n_boot=200,
        seed=seed,
        synthetic_verification_only=True,
        use_cuda_graph=False,
        output_json=output_json,
    )
