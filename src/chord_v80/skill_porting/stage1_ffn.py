# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 — Multi-layer zero-backprop protected FFN down-projection grafting."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.skill_porting.backbone import (
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    get_lm_head_weights_v73,
    match_relative_layer_indices_v73,
)
from chord_v80.skill_porting.batched_decode import capture_endpoint_batched_v80
from chord_v80.skill_porting.chunked_eval import evaluate_full_vocab_ppl_fast_v80
from chord_v80.skill_porting.config import RealCodePortConfigV73, load_v73_transport_deps


def export_stage1_ffn_report_v73(raw_stage1: Mapping[str, Any]) -> dict[str, Any]:
    """Single post-stage host readout converting pure-device Stage 1 summary tensors into a
    strict RFC-8259 JSON-serializable report dict (``B02``: zero ``.item()`` inside numerical loops!)."""
    layer_pairs: Sequence[tuple[int, int]] = raw_stage1["layer_pairs"]
    if len(layer_pairs) == 0:
        hdr0 = (
            float(raw_stage1["header_summary"][0].detach().to("cpu").item())
            if "header_summary" in raw_stage1
            else 1.0
        )
        return {
            "layers_attempted": 0,
            "layers_accepted": 0,
            "baseline_ok": bool(hdr0 >= 0.5),
            "orig_val_base_ppl": None,
            "final_val_base_ppl": None,
            "final_val_code_kl": None,
            "layer_reports": [],
        }
    hdr = [float(x) for x in raw_stage1["header_summary"].detach().to("cpu").tolist()]
    rows = raw_stage1["layer_summary"].detach().to("cpu").tolist()
    dev_str = str(raw_stage1["device"])

    def _opt_f(v: float) -> float | None:
        return float(v) if math.isfinite(float(v)) else None

    layer_reports: list[dict[str, Any]] = []
    n_acc = 0
    for (l_b, l_a), row in zip(layer_pairs, rows, strict=True):
        acc = bool(row[0] >= 0.5)
        if acc:
            n_acc += 1
        layer_reports.append(
            {
                "target_layer": int(l_b),
                "source_layer": int(l_a),
                "accepted": acc,
                "align_ok": bool(row[1] >= 0.5),
                "align_residual": _opt_f(row[2]),
                "best_base_lambda": _opt_f(row[3]) if acc else None,
                "best_alpha": _opt_f(row[4]) if acc else None,
                "ffn_skill_mse": _opt_f(row[5]) if acc else None,
                "val_code_kl_before": _opt_f(row[6]),
                "val_code_kl_after": _opt_f(row[7]),
                "val_base_kl_vs_orig": _opt_f(row[8]) if acc else None,
                "val_base_ppl_before": _opt_f(row[9]),
                "val_base_ppl_after": _opt_f(row[10]),
                "device": dev_str,
            }
        )
    return {
        "layers_attempted": len(layer_pairs),
        "layers_accepted": n_acc,
        "baseline_ok": bool(hdr[0] >= 0.5),
        "orig_val_base_ppl": _opt_f(hdr[1]),
        "final_val_base_ppl": _opt_f(hdr[2]),
        "final_val_code_kl": _opt_f(hdr[3]),
        "layer_reports": layer_reports,
    }


def _validate_prompt_batches(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    label: str,
    int_dtypes: tuple[torch.dtype, ...],
) -> int:
    tot = 0
    for idx, pair in enumerate(batches):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{label}[{idx}] must be a (input_ids, attention_mask) pair")
        inp, mask = pair
        if (
            not isinstance(inp, torch.Tensor)
            or inp.ndim != 2
            or int(inp.shape[0]) < 1
            or int(inp.shape[1]) < 1
            or inp.dtype not in int_dtypes
        ):
            raise ValueError(
                f"{label}[{idx}] input_ids must be integer 2D [B>=1, T>=1], "
                f"got shape={getattr(inp, 'shape', None)}, dtype={getattr(inp, 'dtype', None)}"
            )
        if mask is not None and (not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(inp.shape)):
            raise ValueError(f"{label}[{idx}] attention_mask shape must match input_ids {tuple(inp.shape)}")
        tot += int(inp.shape[0])
    return tot


@torch.no_grad()
def graft_multilayer_ffn_protected_v73(
    source_model: nn.Module,
    target_model: nn.Module,
    *,
    source_fit_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    target_fit_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    n_skill_fit: int,
    target_val_prompts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    source_val_event_logits: torch.Tensor,
    n_skill_val: int,
    target_val_base_ppl_batches: Sequence[torch.Tensor],
    source_event_ids: torch.Tensor,
    target_event_ids: torch.Tensor,
    cfg: RealCodePortConfigV73,
    sync_report: bool = True,
) -> dict[str, Any]:
    """Stage 1 — Multi-layer zero-backprop protected FFN down-projection grafting across the
    top ``cfg.num_graft_layers`` target layers matched to relative source depths."""
    usp73, _ = load_v73_transport_deps()
    w_a, _ = get_lm_head_weights_v73(source_model)
    w_b, _ = get_lm_head_weights_v73(target_model)
    src_layers = get_decoder_layers_v73(source_model)
    tgt_layers = get_decoder_layers_v73(target_model)
    v_a, v_b = int(w_a.shape[0]), int(w_b.shape[0])
    cfg.validate(
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        target_hidden_size=int(w_b.shape[1]),
        target_num_layers=len(tgt_layers),
    )
    if len(source_fit_prompts) == 0 or len(target_fit_prompts) == 0 or len(target_val_prompts) == 0:
        raise ValueError("source_fit_prompts, target_fit_prompts, and target_val_prompts must be non-empty")
    if len(target_val_base_ppl_batches) == 0:
        raise ValueError("target_val_base_ppl_batches must be non-empty")

    n_src_fit_obs = _validate_prompt_batches(source_fit_prompts, "source_fit_prompts", usp73._INT_DTYPES)
    n_fit_obs = _validate_prompt_batches(target_fit_prompts, "target_fit_prompts", usp73._INT_DTYPES)
    n_val_obs = _validate_prompt_batches(target_val_prompts, "target_val_prompts", usp73._INT_DTYPES)
    for idx, seq in enumerate(target_val_base_ppl_batches):
        if (
            not isinstance(seq, torch.Tensor)
            or seq.ndim != 2
            or int(seq.shape[0]) < 1
            or int(seq.shape[1]) < 2
            or seq.dtype not in usp73._INT_DTYPES
        ):
            raise ValueError(
                f"target_val_base_ppl_batches[{idx}] must be integer 2D [B>=1, T>=2], "
                f"got shape={getattr(seq, 'shape', None)}, dtype={getattr(seq, 'dtype', None)}"
            )
    if n_fit_obs != n_src_fit_obs or n_fit_obs < 2:
        raise ValueError(
            f"Fit prompt observation counts must match and be >= 2, got src={n_src_fit_obs}, tgt={n_fit_obs}"
        )
    if n_val_obs < 2:
        raise ValueError(f"Validation prompt observation count must be >= 2, got {n_val_obs}")
    usp73._check_int(n_skill_fit, "n_skill_fit", min_val=1, max_val=n_fit_obs - 1)
    usp73._check_int(n_skill_val, "n_skill_val", min_val=1, max_val=n_val_obs - 1)
    if (
        source_val_event_logits.ndim != 2
        or int(source_val_event_logits.shape[0]) < n_skill_val
        or int(source_val_event_logits.shape[1]) != cfg.k_shared_code_tokens + 1
    ):
        raise ValueError(
            f"source_val_event_logits must have shape [N>={n_skill_val}, {cfg.k_shared_code_tokens + 1}], "
            f"got {tuple(source_val_event_logits.shape)}"
        )
    dev = w_b.device
    _, src_ev_ok = usp73._validate_event_ids_device(
        source_event_ids.to(device=w_a.device), vocab_size=v_a, require_strictly_lt_v_minus_1=True
    )
    _, tgt_ev_ok = usp73._validate_event_ids_device(
        target_event_ids.to(device=dev), vocab_size=v_b, require_strictly_lt_v_minus_1=True
    )
    if (
        int(source_event_ids.shape[0]) != cfg.k_shared_code_tokens
        or int(target_event_ids.shape[0]) != cfg.k_shared_code_tokens
    ):
        raise ValueError(
            f"source_event_ids ({int(source_event_ids.shape[0])}) and target_event_ids "
            f"({int(target_event_ids.shape[0])}) must both have length cfg.k_shared_code_tokens "
            f"({cfg.k_shared_code_tokens})"
        )
    ev_both_ok_t = src_ev_ok.to(device=dev) & tgt_ev_ok.to(device=dev)

    layer_pairs = match_relative_layer_indices_v73(len(src_layers), len(tgt_layers), cfg.num_graft_layers)
    if len(layer_pairs) == 0:
        zero_s = torch.zeros((), device=dev, dtype=torch.float64)
        empty_raw = {
            "layer_pairs": [],
            "header_summary": torch.stack([ev_both_ok_t.to(torch.float64), zero_s, zero_s, zero_s]),
            "layer_summary": torch.zeros((0, 11), device=dev, dtype=torch.float64),
            "device": str(dev),
        }
        return export_stage1_ffn_report_v73(empty_raw) if sync_report else empty_raw

    # Capture source activations ONCE across all matched source layers (batched B=32, #1424)
    src_layer_idxs = [l_a for _, l_a in layer_pairs]
    src_cap = capture_endpoint_batched_v80(
        source_model,
        source_fit_prompts,
        source_event_ids,
        src_layer_idxs,
        capture_ffn_inputs=False,
        vocab_chunk_size=cfg.vocab_chunk_size,
        batch_size=32,
    )

    # Pure-device baseline target validation event logits & fast batched base prose full-vocab PPL
    tgt_val_orig = capture_endpoint_batched_v80(
        target_model, target_val_prompts, target_event_ids, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=32
    )
    orig_val_base_logits = tgt_val_orig["event_logits"][n_skill_val:].clone()
    orig_base_ppl_res = evaluate_full_vocab_ppl_fast_v80(
        target_model,
        target_val_base_ppl_batches,
        vocab_chunk_size=cfg.vocab_chunk_size,
        context_chunk_size=cfg.context_chunk_size,
    )
    orig_base_ppl_t = orig_base_ppl_res["ppl"]
    cur_val_sk_t = usp73.score_event_logits_f64(
        source_val_event_logits[:n_skill_val], tgt_val_orig["event_logits"][:n_skill_val]
    )["kl"]
    orig_base_ok_t = (
        ev_both_ok_t
        & orig_base_ppl_res["ok"]
        & torch.isfinite(orig_base_ppl_t)
        & (orig_base_ppl_t > 0.0)
        & torch.isfinite(cur_val_sk_t)
    )
    cur_val_ppl_t = orig_base_ppl_t.clone()
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    zero_s = torch.zeros((), device=dev, dtype=torch.float64)

    sorted_lams = tuple(sorted(float(x) for x in cfg.ffn_base_lambda_grid))
    sorted_alphas = tuple(sorted(float(x) for x in cfg.ffn_alpha_grid))
    layer_summary_rows: list[torch.Tensor] = []

    for l_b, l_a in layer_pairs:
        tgt_cap = capture_endpoint_batched_v80(
            target_model,
            target_fit_prompts,
            target_event_ids,
            [l_b],
            capture_ffn_inputs=True,
            vocab_chunk_size=cfg.vocab_chunk_size,
            batch_size=32,
        )
        xa_res = src_cap["layer_residuals"][l_a]
        ra_out = src_cap["ffn_outputs"][l_a]
        xb_res = tgt_cap["layer_residuals"][l_b]
        hb_ffn = tgt_cap["ffn_inputs"][l_b]
        rb_out = tgt_cap["ffn_outputs"][l_b]

        w_align, ok_align, align_res = usp73._device_ridge_solve(
            xa_res, xb_res, cfg.ffn_ridge_rho, tol=cfg.solve_tol
        )
        ra_aligned_skill = ra_out[:n_skill_fit].to(torch.float64) @ w_align.to(torch.float64)
        dr_full_skill = ra_aligned_skill - rb_out[:n_skill_fit].to(torch.float64)

        down_proj = get_ffn_down_proj_v73(tgt_layers[l_b])
        w_backup = down_proj.weight.detach().clone()
        # R3-04: Detached shadow projection + functional forward hook so `down_proj.weight` is
        # NEVER mutated during candidate sweeps (`_version` stays 0 on rejection/exception/bad event IDs!)
        shadow_proj = nn.Linear(
            int(down_proj.weight.shape[1]),
            int(down_proj.weight.shape[0]),
            bias=(down_proj.bias is not None),
            device=dev,
            dtype=down_proj.weight.dtype,
        )
        if down_proj.bias is not None and shadow_proj.bias is not None:
            shadow_proj.bias.copy_(down_proj.bias.detach())

        best_w = w_backup.clone()
        layer_acc = torch.zeros((), device=dev, dtype=torch.bool)
        best_kl = cur_val_sk_t.clone()
        best_base_kl = nan_s.clone()
        best_base_ppl = cur_val_ppl_t.clone()
        best_lam = nan_s.clone()
        best_alpha = nan_s.clone()
        best_mse = nan_s.clone()
        kl_before = cur_val_sk_t.clone()
        ppl_before = cur_val_ppl_t.clone()

        trial_w_box: list[torch.Tensor] = [w_backup]

        def _shadow_trial_hook(
            mod: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: Any,
            *,
            _box: list[torch.Tensor] = trial_w_box,
        ) -> Any:
            return F.linear(inputs[0], _box[0], getattr(mod, "bias", None))

        trial_handle = down_proj.register_forward_hook(_shadow_trial_hook)
        try:
            for lam in sorted_lams:
                lam_t = torch.full((), lam, device=dev, dtype=torch.float64)
                for alpha_s in sorted_alphas:
                    alpha_t = torch.full((), alpha_s, device=dev, dtype=torch.float64)
                    shadow_proj.weight.copy_(w_backup)
                    g_rep = usp73.graft_into_ffn_down_v73(
                        shadow_proj,
                        hb_ffn,
                        alpha_s * dr_full_skill,
                        n_skill_fit,
                        base_lambda=lam,
                        solve_reg=cfg.ffn_solve_reg,
                        solve_tol=cfg.solve_tol,
                    )
                    w_trial = torch.where(
                        orig_base_ok_t & ok_align & (g_rep["ok"] >= 0.5),
                        shadow_proj.weight.detach(),
                        w_backup,
                    )
                    trial_w_box[0] = w_trial
                    val_cap = capture_endpoint_batched_v80(
                        target_model,
                        target_val_prompts,
                        target_event_ids,
                        [],
                        vocab_chunk_size=cfg.vocab_chunk_size,
                        batch_size=32,
                    )
                    sc_sk = usp73.score_event_logits_f64(
                        source_val_event_logits[:n_skill_val], val_cap["event_logits"][:n_skill_val]
                    )
                    sc_ba = usp73.score_event_logits_f64(
                        orig_val_base_logits, val_cap["event_logits"][n_skill_val:]
                    )
                    ppl_res = evaluate_full_vocab_ppl_fast_v80(
                        target_model,
                        target_val_base_ppl_batches,
                        vocab_chunk_size=cfg.vocab_chunk_size,
                        context_chunk_size=cfg.context_chunk_size,
                    )
                    cand_sk = sc_sk["kl"]
                    cand_ba = sc_ba["kl"]
                    cand_ppl = ppl_res["ppl"]
                    cand_drop = cur_val_sk_t - cand_sk
                    if cfg.min_layer_kl_drop > 0.0:
                        drop_ok = (cand_drop >= float(cfg.min_layer_kl_drop)) & (cand_sk < cur_val_sk_t)
                    else:
                        drop_ok = cand_drop >= 0.0
                    if cfg.max_layer_base_kl == 0.0:
                        ba_ok = (cand_ba == 0.0) & (sc_ba["shift_equivalent"] >= 0.5)
                    else:
                        ba_ok = cand_ba <= float(cfg.max_layer_base_kl)

                    cand_ok = (
                        orig_base_ok_t
                        & ok_align
                        & (g_rep["ok"] >= 0.5)
                        & torch.isfinite(cand_sk)
                        & torch.isfinite(cand_ba)
                        & ppl_res["ok"]
                        & torch.isfinite(cand_ppl)
                        & drop_ok
                        & ba_ok
                        & (cand_ppl <= orig_base_ppl_t * (1.0 + float(cfg.max_base_ppl_rel_increase)))
                    )
                    is_better = cand_ok & (cand_sk < best_kl)
                    best_w = torch.where(is_better, w_trial, best_w)
                    layer_acc = layer_acc | is_better
                    best_kl = torch.where(is_better, cand_sk, best_kl)
                    best_base_kl = torch.where(is_better, cand_ba, best_base_kl)
                    best_base_ppl = torch.where(is_better, cand_ppl, best_base_ppl)
                    best_lam = torch.where(is_better, lam_t, best_lam)
                    best_alpha = torch.where(is_better, alpha_t, best_alpha)
                    best_mse = torch.where(is_better, g_rep["skill_mse"], best_mse)
        finally:
            trial_handle.remove()

        # R3-04: Atomic commit ONLY after trial sweep finishes without exception;
        # in sync_report=True mode skip `.copy_` when rejected so `down_proj.weight._version` stays untouched!
        if sync_report:
            if bool(layer_acc.item()):
                down_proj.weight.copy_(best_w)
        else:
            down_proj.weight.copy_(torch.where(layer_acc, best_w, w_backup))
        cur_val_sk_t = torch.where(layer_acc, best_kl, cur_val_sk_t)
        cur_val_ppl_t = torch.where(layer_acc, best_base_ppl, cur_val_ppl_t)

        layer_summary_rows.append(
            torch.stack(
                [
                    layer_acc.to(torch.float64),
                    ok_align.to(torch.float64),
                    align_res,
                    torch.where(layer_acc, best_lam, nan_s),
                    torch.where(layer_acc, best_alpha, nan_s),
                    torch.where(layer_acc, best_mse, nan_s),
                    kl_before,
                    cur_val_sk_t,
                    torch.where(layer_acc, best_base_kl, zero_s),
                    ppl_before,
                    cur_val_ppl_t,
                ]
            )
        )

    raw_out = {
        "layer_pairs": list(layer_pairs),
        "header_summary": torch.stack(
            [orig_base_ok_t.to(torch.float64), orig_base_ppl_t, cur_val_ppl_t, cur_val_sk_t]
        ),
        "layer_summary": torch.stack(layer_summary_rows, dim=0),
        "device": str(dev),
    }
    return export_stage1_ffn_report_v73(raw_out) if sync_report else raw_out
