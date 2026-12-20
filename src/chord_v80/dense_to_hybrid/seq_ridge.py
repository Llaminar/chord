# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Sequential layer-by-layer two-stage protected ridge (`W_o` + `W_down`, `DHI08`–`DHI10`, `#666` pure)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.hf_wrapper import (
    IntraLayerSplitHFAttentionWrapperV80,
    _extract_model_final_hidden_v80,
    _resolve_hf_layers_v80,
    patch_hf_model_dense_to_hybrid_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid.kl_interactions import streamed_terminal_kl_from_hidden_v80
from chord_v80.dense_to_hybrid.ledgers import GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.post_conversion import sequential_eta_adaptive_protected_ridge_v80
from chord_v80.dense_to_hybrid.retrieval_eval import evaluate_protected_em_gpu_v80
from chord_v80.dense_to_hybrid.validators import (
    _DEFAULT_ETA_GRID,
    _DEFAULT_MU_GRID,
    _no_autocast_ctx,
    _validate_bool_strict,
    _validate_float_strict,
    _validate_int_strict,
)


@dataclass
class LayerTeacherTargetsV80:
    """Teacher per-layer residual and projection outputs captured before hybrid patching."""

    y_o: Tensor
    h_mid: Tensor
    y_down: Tensor | None
    h_out: Tensor


def _get_o_proj_module_v80(layer: nn.Module) -> nn.Module:
    attn = layer.self_attn
    if isinstance(attn, IntraLayerSplitHFAttentionWrapperV80):
        attn = attn.orig_attn
    return attn.o_proj


def _get_down_proj_module_v80(layer: nn.Module) -> nn.Module | None:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None
    return getattr(mlp, "down_proj", None)


def _select_masked_rows_v80(mat: Tensor, mask_flat: Tensor | None) -> Tensor:
    """Static-shape zero-masking (``B11``: ZERO ``aten.nonzero`` dynamic indexing!)."""
    if mask_flat is None:
        return mat
    if int(mask_flat.numel()) != int(mat.size(0)):
        raise ValueError(f"mask_flat len ({int(mask_flat.numel())}) != mat rows ({int(mat.size(0))})")
    return mat * mask_flat.to(device=mat.device, dtype=mat.dtype).unsqueeze(-1)


@torch.no_grad()
def build_protected_subspace_b_gpu_v80(
    prot_val_ids: Tensor,
    prot_pred_mask: Tensor,
    lm_head_w: Tensor,
    *,
    max_dirs: int = 8,
) -> Tensor:
    """Pure-GPU static-shape extractor for protected readout directions ``B [K, D]`` (``B07``/``DHI10``)."""
    k_max = _validate_int_strict(max_dirs, "max_dirs", min_val=1, max_val=64)
    if prot_val_ids.ndim != 2 or tuple(prot_pred_mask.shape) != tuple(prot_val_ids.shape):
        raise ValueError("prot_val_ids and prot_pred_mask must be matching 2D [B, T] tensors")
    dev = prot_val_ids.device
    with _no_autocast_ctx(dev):
        if int(prot_val_ids.size(1)) <= 1:
            return torch.zeros((1, int(lm_head_w.size(1))), device=dev, dtype=lm_head_w.dtype)
        pm_flat = prot_pred_mask[:, :-1].reshape(-1).to(device=dev, dtype=torch.float32)
        tgt_flat = prot_val_ids[:, 1:].reshape(-1).to(device=dev, dtype=torch.int64)
        k_eff = min(k_max, int(pm_flat.numel()))
        vals, idxs = torch.topk(pm_flat, k=k_eff, largest=True, sorted=True)
        tok_ids = tgt_flat.gather(0, idxs)
        b_rows = lm_head_w.index_select(0, tok_ids) * vals.unsqueeze(-1).to(dtype=lm_head_w.dtype)
        return b_rows


@torch.no_grad()
def capture_teacher_layer_targets_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    token_mask: Tensor | None = None,
    max_layers: int | None = None,
    query_tile: int = 64,
) -> tuple[list[LayerTeacherTargetsV80], Tensor]:
    """Capture teacher `(y_o, h_mid, y_down, h_out)` using tiled exact attention (``B12``: ZERO `[B,H,T,T]`)."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    n_l = (
        len(layers)
        if max_layers is None
        else min(len(layers), _validate_int_strict(max_layers, "max_layers", min_val=1))
    )
    q_tile = _validate_int_strict(query_tile, "query_tile", min_val=1)
    mask_flat = None if token_mask is None else token_mask.reshape(-1).to(device=input_ids.device, dtype=torch.bool)

    already_wrapped = isinstance(layers[0].self_attn, IntraLayerSplitHFAttentionWrapperV80)
    did_temp_patch = False
    if not already_wrapped:
        a0 = layers[0].self_attn
        hd = int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
        n_kv = int(a0.k_proj.out_features) // hd
        ex_spec = GroupRoutingSpecV80(op_mode="exact", window_size=64, sink_tokens=4, page_size=16, rotary_dim=hd)
        patch_hf_model_dense_to_hybrid_v80(
            model, [[ex_spec for _ in range(n_kv)] for _ in range(len(layers))], query_tile=q_tile
        )
        did_temp_patch = True

    h_in_map: dict[int, Tensor] = {}
    y_o_map: dict[int, Tensor] = {}
    y_d_map: dict[int, Tensor] = {}
    h_out_map: dict[int, Tensor] = {}
    handles: list[Any] = []

    def _reg_layer_hooks(l_idx: int, layer: nn.Module) -> None:
        def _pre_layer(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs: Tensor = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            h_in_map[l_idx] = _select_masked_rows_v80(hs.detach().reshape(-1, int(hs.size(-1))), mask_flat)

        def _post_layer(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            hs: Tensor = out[0] if isinstance(out, tuple) else out
            h_out_map[l_idx] = _select_masked_rows_v80(hs.detach().reshape(-1, int(hs.size(-1))), mask_flat)

        def _post_o(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> None:
            y_o_map[l_idx] = _select_masked_rows_v80(out.detach().reshape(-1, int(out.size(-1))), mask_flat)

        handles.append(layer.register_forward_pre_hook(_pre_layer, with_kwargs=True))
        handles.append(layer.register_forward_hook(_post_layer))
        handles.append(_get_o_proj_module_v80(layer).register_forward_hook(_post_o))
        down_mod = _get_down_proj_module_v80(layer)
        if down_mod is not None:

            def _post_d(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> None:
                y_d_map[l_idx] = _select_masked_rows_v80(out.detach().reshape(-1, int(out.size(-1))), mask_flat)

            handles.append(down_mod.register_forward_hook(_post_d))

    try:
        for l_idx in range(n_l):
            _reg_layer_hooks(l_idx, layers[l_idx])
        try:
            out = text_mod(input_ids=input_ids, use_cache=False)
            h_final = out.last_hidden_state.detach().reshape(-1, int(out.last_hidden_state.size(-1))).contiguous()
        finally:
            for h in handles:
                h.remove()
    finally:
        if did_temp_patch:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    targets: list[LayerTeacherTargetsV80] = []
    for l_idx in range(n_l):
        y_o = y_o_map[l_idx]
        targets.append(
            LayerTeacherTargetsV80(
                y_o=y_o,
                h_mid=h_in_map[l_idx] + y_o,
                y_down=y_d_map.get(l_idx),
                h_out=h_out_map[l_idx],
            )
        )
    return targets, h_final


@torch.no_grad()
def _capture_single_layer_stage_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_idx: int,
    stage: str,
    *,
    token_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Capture `(x_proj_in, y_proj_out, h_stage_out)` for one layer stage (`o_proj` or `down_proj`)."""
    text_mod, layers = _resolve_hf_layers_v80(model)
    layer = layers[layer_idx]
    mask_flat = None if token_mask is None else token_mask.reshape(-1).to(device=input_ids.device, dtype=torch.bool)

    rec: dict[str, Tensor] = {}
    handles: list[Any] = []

    if stage == "o_proj":
        proj_mod = _get_o_proj_module_v80(layer)

        def _pre_l(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs: Tensor = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            rec["h_in"] = _select_masked_rows_v80(hs.detach().reshape(-1, int(hs.size(-1))), mask_flat)

        def _hook_o(_mod: nn.Module, inp: tuple[Any, ...], out: Tensor) -> None:
            x0: Tensor = inp[0]
            rec["x"] = _select_masked_rows_v80(x0.detach().reshape(-1, int(x0.size(-1))), mask_flat)
            rec["y"] = _select_masked_rows_v80(out.detach().reshape(-1, int(out.size(-1))), mask_flat)

        handles.append(layer.register_forward_pre_hook(_pre_l, with_kwargs=True))
        handles.append(proj_mod.register_forward_hook(_hook_o))
    elif stage == "down_proj":
        proj_mod = _get_down_proj_module_v80(layer)
        if proj_mod is None:
            raise ValueError(f"Layer {layer_idx} has no mlp.down_proj module")

        def _hook_d(_mod: nn.Module, inp: tuple[Any, ...], out: Tensor) -> None:
            x0: Tensor = inp[0]
            rec["x"] = _select_masked_rows_v80(x0.detach().reshape(-1, int(x0.size(-1))), mask_flat)
            rec["y"] = _select_masked_rows_v80(out.detach().reshape(-1, int(out.size(-1))), mask_flat)

        def _post_l(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            hs: Tensor = out[0] if isinstance(out, tuple) else out
            rec["h_out"] = _select_masked_rows_v80(hs.detach().reshape(-1, int(hs.size(-1))), mask_flat)

        handles.append(proj_mod.register_forward_hook(_hook_d))
        handles.append(layer.register_forward_hook(_post_l))
    else:
        raise ValueError(f"Unsupported ridge stage={stage!r}; expected 'o_proj' or 'down_proj'")

    try:
        text_mod(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    h_stage = (rec["h_in"] + rec["y"]) if stage == "o_proj" else rec["h_out"]
    return rec["x"], rec["y"], h_stage


def snapshot_two_stage_ridge_weights_v80(model: nn.Module) -> list[tuple[Tensor, Tensor | None]]:
    """Snapshot original `(o_proj.weight, mlp.down_proj.weight)` across all layers for rollback safety."""
    _, layers = _resolve_hf_layers_v80(model)
    snap: list[tuple[Tensor, Tensor | None]] = []
    for layer in layers:
        w_o = _get_o_proj_module_v80(layer).weight.detach().clone()
        down_mod = _get_down_proj_module_v80(layer)
        w_d = None if down_mod is None else down_mod.weight.detach().clone()
        snap.append((w_o, w_d))
    return snap


@torch.no_grad()
def restore_two_stage_ridge_weights_v80(
    model: nn.Module,
    snapshot: Sequence[tuple[Tensor, Tensor | None]],
) -> None:
    """Restore `(o_proj.weight, mlp.down_proj.weight)` from ``snapshot`` cleanly in place."""
    _, layers = _resolve_hf_layers_v80(model)
    if len(snapshot) != len(layers):
        raise ValueError(f"Snapshot len ({len(snapshot)}) != model layer count ({len(layers)})")
    for layer, (w_o, w_d) in zip(layers, snapshot, strict=True):
        _get_o_proj_module_v80(layer).weight.data.copy_(w_o)
        down_mod = _get_down_proj_module_v80(layer)
        if down_mod is not None and w_d is not None:
            down_mod.weight.data.copy_(w_d)


@torch.no_grad()
def run_sequential_two_stage_protected_ridge_gpu_v80(
    model: nn.Module,
    cal_train_ids: Tensor,
    cal_val_ids: Tensor,
    *,
    teacher_train_targets: Sequence[LayerTeacherTargetsV80],
    teacher_val_targets: Sequence[LayerTeacherTargetsV80],
    h_teacher_val: Tensor,
    prot_val_ids: Tensor | None = None,
    prot_pred_mask: Tensor | None = None,
    teacher_prot_targets: Sequence[LayerTeacherTargetsV80] | None = None,
    h_teacher_prot: Tensor | None = None,
    protected_b: Tensor | None = None,
    protected_leak_tol: float | None = None,
    eta_grid: Sequence[float] = _DEFAULT_ETA_GRID,
    mu_grid: Sequence[float] = _DEFAULT_MU_GRID,
    apply_w_o: bool = True,
    apply_w_down: bool = True,
    protected_kl_tol: float = 0.0,
    vocab_chunk_size: int = 8192,
    max_layers: int | None = None,
) -> dict[str, Tensor]:
    """100% pure-GPU sequential two-stage protected ridge (``B07``/``B08``/``B10``/``B11``/``B12``, ZERO host syncs).

    - Projects BOTH ``W_o^(l)`` and ``W_down^(l)`` into the nullspace of ``protected_b`` (`DHI10`: `B P = 0`).
    - Applies branchless device-side layer acceptance and coupled end-to-end rollback gating on
      `cal_val` KL + protected KL + protected span EM + protected token EM (ZERO `.item()` syncs!).
    - Restores ALL layer weights atomically on ANY exception (`B10`).
    """
    _, layers = _resolve_hf_layers_v80(model)
    n_l = (
        len(layers)
        if max_layers is None
        else min(len(layers), _validate_int_strict(max_layers, "max_layers", min_val=1))
    )
    do_wo = _validate_bool_strict(apply_w_o, "apply_w_o")
    do_wd = _validate_bool_strict(apply_w_down, "apply_w_down")
    ptol = _validate_float_strict(protected_kl_tol, "protected_kl_tol", min_val=0.0)
    v_chk = _validate_int_strict(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    if len(teacher_train_targets) < n_l or len(teacher_val_targets) < n_l:
        raise ValueError("Teacher target lists shorter than layer count")
    has_prot_args = (
        prot_val_ids is not None
        and prot_pred_mask is not None
        and teacher_prot_targets is not None
        and h_teacher_prot is not None
    )

    lm_head_w = model.get_output_embeddings().weight.detach()
    dev = cal_train_ids.device
    w0_dt = _get_o_proj_module_v80(layers[0]).weight.dtype
    eff_leak_tol = (
        _validate_float_strict(protected_leak_tol, "protected_leak_tol", min_val=0.0)
        if protected_leak_tol is not None
        else (1e-6 if w0_dt in (torch.float32, torch.float64) else 5e-2)
    )
    b_sub = (
        protected_b.to(device=dev)
        if protected_b is not None
        else (
            build_protected_subspace_b_gpu_v80(prot_val_ids, prot_pred_mask, lm_head_w)  # type: ignore[arg-type]
            if has_prot_args
            else None
        )
    )

    weight_snapshot = snapshot_two_stage_ridge_weights_v80(model)
    try:
        with _no_autocast_ctx(dev):
            h_val_before = _extract_model_final_hidden_v80(model, cal_val_ids)
            kl_val_before_t, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher_val, h_val_before, lm_head_w, vocab_chunk_size=v_chk
            )
            zero_f = torch.zeros((), device=dev, dtype=torch.float64)
            if has_prot_args:
                has_prot_t = prot_pred_mask.any()  # type: ignore[union-attr]
                tok_em_b, span_em_b, prot_kl_b = evaluate_protected_em_gpu_v80(
                    model,
                    prot_val_ids,  # type: ignore[arg-type]
                    prot_pred_mask,  # type: ignore[arg-type]
                    h_teacher=h_teacher_prot,  # type: ignore[arg-type]
                    vocab_chunk_size=v_chk,
                )
            else:
                has_prot_t = torch.zeros((), device=dev, dtype=torch.bool)
                tok_em_b, span_em_b, prot_kl_b = zero_f, zero_f, zero_f

            n_wo_acc_t = torch.zeros((), device=dev, dtype=torch.int64)
            n_wd_acc_t = torch.zeros((), device=dev, dtype=torch.int64)

            for l_idx in range(n_l):
                layer = layers[l_idx]
                t_tr = teacher_train_targets[l_idx]
                t_va = teacher_val_targets[l_idx]
                t_pr = teacher_prot_targets[l_idx] if has_prot_args and teacher_prot_targets is not None else None

                if do_wo:
                    o_mod = _get_o_proj_module_v80(layer)
                    x_tr, y_tr, hm_tr = _capture_single_layer_stage_v80(model, cal_train_ids, l_idx, "o_proj")
                    x_va, y_va, hm_va = _capture_single_layer_stage_v80(model, cal_val_ids, l_idx, "o_proj")
                    e1_tr = t_tr.y_o - y_tr
                    d1_tr = (t_tr.h_mid - hm_tr) - e1_tr
                    e1_va = t_va.y_o - y_va
                    d1_va = (t_va.h_mid - hm_va) - e1_va

                    px_va: Tensor | None = None
                    pe_va: Tensor | None = None
                    pd_va: Tensor | None = None
                    if has_prot_args and t_pr is not None:
                        px_va, py_va, phm_va = _capture_single_layer_stage_v80(
                            model, prot_val_ids, l_idx, "o_proj", token_mask=prot_pred_mask  # type: ignore[arg-type]
                        )
                        pe_va = t_pr.y_o - py_va
                        pd_va = (t_pr.h_mid - phm_va) - pe_va

                    w_new, _, _, b_sq, a_sq = sequential_eta_adaptive_protected_ridge_v80(
                        x_tr,
                        o_mod.weight.detach(),
                        e1_tr,
                        d1_tr,
                        eta_grid=eta_grid,
                        mu_grid=mu_grid,
                        protected_b=b_sub,
                        protected_leak_tol=eff_leak_tol,
                        x_val=x_va,
                        e_val=e1_va,
                        d_val=d1_va,
                        protected_x_val=px_va,
                        protected_e_val=pe_va,
                        protected_d_val=pd_va,
                    )
                    acc_o = torch.isfinite(a_sq) & (a_sq < b_sq)
                    o_mod.weight.data.copy_(torch.where(acc_o, w_new, o_mod.weight.detach()))
                    n_wo_acc_t = n_wo_acc_t + acc_o.to(dtype=torch.int64)

                down_mod = _get_down_proj_module_v80(layer)
                if do_wd and down_mod is not None and t_tr.y_down is not None and t_va.y_down is not None:
                    xd_tr, yd_tr, ho_tr = _capture_single_layer_stage_v80(model, cal_train_ids, l_idx, "down_proj")
                    xd_va, yd_va, ho_va = _capture_single_layer_stage_v80(model, cal_val_ids, l_idx, "down_proj")
                    e2_tr = t_tr.y_down - yd_tr
                    d2_tr = (t_tr.h_out - ho_tr) - e2_tr
                    e2_va = t_va.y_down - yd_va
                    d2_va = (t_va.h_out - ho_va) - e2_va

                    pxd_va: Tensor | None = None
                    ped_va: Tensor | None = None
                    pdd_va: Tensor | None = None
                    if has_prot_args and t_pr is not None and t_pr.y_down is not None:
                        pxd_va, pyd_va, pho_va = _capture_single_layer_stage_v80(
                            model, prot_val_ids, l_idx, "down_proj", token_mask=prot_pred_mask  # type: ignore[arg-type]
                        )
                        ped_va = t_pr.y_down - pyd_va
                        pdd_va = (t_pr.h_out - pho_va) - ped_va

                    wd_new, _, _, bd_sq, ad_sq = sequential_eta_adaptive_protected_ridge_v80(
                        xd_tr,
                        down_mod.weight.detach(),
                        e2_tr,
                        d2_tr,
                        eta_grid=eta_grid,
                        mu_grid=mu_grid,
                        protected_b=b_sub,
                        protected_leak_tol=eff_leak_tol,
                        x_val=xd_va,
                        e_val=e2_va,
                        d_val=d2_va,
                        protected_x_val=pxd_va,
                        protected_e_val=ped_va,
                        protected_d_val=pdd_va,
                    )
                    acc_d = torch.isfinite(ad_sq) & (ad_sq < bd_sq)
                    down_mod.weight.data.copy_(torch.where(acc_d, wd_new, down_mod.weight.detach()))
                    n_wd_acc_t = n_wd_acc_t + acc_d.to(dtype=torch.int64)

            h_val_after = _extract_model_final_hidden_v80(model, cal_val_ids)
            kl_val_after_t, _ = streamed_terminal_kl_from_hidden_v80(
                h_teacher_val, h_val_after, lm_head_w, vocab_chunk_size=v_chk
            )
            if has_prot_args:
                tok_em_a, span_em_a, prot_kl_a = evaluate_protected_em_gpu_v80(
                    model,
                    prot_val_ids,  # type: ignore[arg-type]
                    prot_pred_mask,  # type: ignore[arg-type]
                    h_teacher=h_teacher_prot,  # type: ignore[arg-type]
                    vocab_chunk_size=v_chk,
                )
            else:
                tok_em_a, span_em_a, prot_kl_a = zero_f, zero_f, zero_f

            prot_ok_t = (~has_prot_t) | (
                torch.isfinite(prot_kl_a)
                & (prot_kl_a <= prot_kl_b + ptol)
                & (span_em_a >= span_em_b)
                & (tok_em_a >= tok_em_b)
            )
            acc_glob_t = torch.isfinite(kl_val_after_t) & (kl_val_after_t < kl_val_before_t) & prot_ok_t

            for layer, (w_o_snap, w_d_snap) in zip(layers, weight_snapshot, strict=True):
                o_m = _get_o_proj_module_v80(layer)
                o_m.weight.data.copy_(torch.where(acc_glob_t, o_m.weight.detach(), w_o_snap))
                d_m = _get_down_proj_module_v80(layer)
                if d_m is not None and w_d_snap is not None:
                    d_m.weight.data.copy_(torch.where(acc_glob_t, d_m.weight.detach(), w_d_snap))

            return {
                "global_accepted": acc_glob_t,
                "kl_val_before": kl_val_before_t,
                "kl_val_after_candidate": kl_val_after_t,
                "kl_val_final": torch.where(acc_glob_t, kl_val_after_t, kl_val_before_t),
                "protected_kl_before": prot_kl_b,
                "protected_kl_after_candidate": prot_kl_a,
                "protected_kl_final": torch.where(acc_glob_t, prot_kl_a, prot_kl_b),
                "protected_span_em_before": span_em_b,
                "protected_span_em_after": torch.where(acc_glob_t, span_em_a, span_em_b),
                "protected_token_em_before": tok_em_b,
                "protected_token_em_after": torch.where(acc_glob_t, tok_em_a, tok_em_b),
                "n_w_o_accepted": n_wo_acc_t,
                "n_w_down_accepted": n_wd_acc_t,
            }
    except Exception:
        restore_two_stage_ridge_weights_v80(model, weight_snapshot)
        raise


@torch.no_grad()
def run_sequential_two_stage_protected_ridge_v80(
    model: nn.Module,
    cal_train_ids: Tensor,
    cal_val_ids: Tensor,
    *,
    teacher_train_targets: Sequence[LayerTeacherTargetsV80],
    teacher_val_targets: Sequence[LayerTeacherTargetsV80],
    h_teacher_val: Tensor,
    prot_val_ids: Tensor | None = None,
    prot_pred_mask: Tensor | None = None,
    teacher_prot_targets: Sequence[LayerTeacherTargetsV80] | None = None,
    h_teacher_prot: Tensor | None = None,
    protected_b: Tensor | None = None,
    protected_leak_tol: float | None = None,
    eta_grid: Sequence[float] = _DEFAULT_ETA_GRID,
    mu_grid: Sequence[float] = _DEFAULT_MU_GRID,
    apply_w_o: bool = True,
    apply_w_down: bool = True,
    protected_kl_tol: float = 0.0,
    vocab_chunk_size: int = 8192,
    max_layers: int | None = None,
) -> dict[str, Any]:
    """Host-boundary JSON wrapper for ``run_sequential_two_stage_protected_ridge_gpu_v80``."""
    _, layers = _resolve_hf_layers_v80(model)
    n_l = (
        len(layers)
        if max_layers is None
        else min(len(layers), _validate_int_strict(max_layers, "max_layers", min_val=1))
    )
    gpu_res = run_sequential_two_stage_protected_ridge_gpu_v80(
        model,
        cal_train_ids,
        cal_val_ids,
        teacher_train_targets=teacher_train_targets,
        teacher_val_targets=teacher_val_targets,
        h_teacher_val=h_teacher_val,
        prot_val_ids=prot_val_ids,
        prot_pred_mask=prot_pred_mask,
        teacher_prot_targets=teacher_prot_targets,
        h_teacher_prot=h_teacher_prot,
        protected_b=protected_b,
        protected_leak_tol=protected_leak_tol,
        eta_grid=eta_grid,
        mu_grid=mu_grid,
        apply_w_o=apply_w_o,
        apply_w_down=apply_w_down,
        protected_kl_tol=protected_kl_tol,
        vocab_chunk_size=vocab_chunk_size,
        max_layers=max_layers,
    )
    return {
        "executed": True,
        "global_accepted": bool(gpu_res["global_accepted"].item()),
        "kl_val_before": float(gpu_res["kl_val_before"].item()),
        "kl_val_after_candidate": float(gpu_res["kl_val_after_candidate"].item()),
        "kl_val_final": float(gpu_res["kl_val_final"].item()),
        "protected_kl_before": float(gpu_res["protected_kl_before"].item()),
        "protected_kl_after_candidate": float(gpu_res["protected_kl_after_candidate"].item()),
        "protected_kl_final": float(gpu_res["protected_kl_final"].item()),
        "protected_span_em_before": float(gpu_res["protected_span_em_before"].item()),
        "protected_span_em_after": float(gpu_res["protected_span_em_after"].item()),
        "protected_token_em_before": float(gpu_res["protected_token_em_before"].item()),
        "protected_token_em_after": float(gpu_res["protected_token_em_after"].item()),
        "n_layers_processed": n_l,
        "n_w_o_accepted": int(gpu_res["n_w_o_accepted"].item()),
        "n_w_down_accepted": int(gpu_res["n_w_down_accepted"].item()),
    }
