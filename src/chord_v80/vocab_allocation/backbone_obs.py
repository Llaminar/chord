# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-GPU zero-backprop SwiGLU FFN Group-OBS backbone compiler (`VAS01`/`VAS02`/`VAS09`).

Fixes Round 1 Astra `B05`, `B06`, `B11`, and `B12`:
- Base-decoder-only calibration (`model.model(...)`, never invoking `lm_head` -> zero `[M, V]` logits!).
- FP32 activation Gram accumulation (`x.float().T @ x.float()`, preventing BF16 non-SPD corruption!).
- Geometric ridge escalation + fail-closed error on non-SPD (never silent identity or zero fallback!).
- Lossless snapshot/restore preserving original `nn.Parameter` instances, `requires_grad`, and `training` mode.
- Pure-GPU global saliency ranking via `torch.argsort` + `torch.topk` (zero CPU sort / zero `lift_fresh`!).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.solvers import _pure_spd_cholesky_solve_device_f64
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.vocab_allocation.ledgers import _check_float, _check_int


@dataclass(frozen=True)
class SwiGluLayerRefV80:
    """Reference to one SwiGLU FFN block (``gate_proj``, ``up_proj``, ``down_proj``)."""

    layer_idx: int
    mlp: nn.Module
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear
    intermediate_size: int
    hidden_size: int


@dataclass
class BackboneSnapshotV80:
    """Lossless snapshot retaining direct module refs, original ``nn.Parameter`` objects, and training flags."""

    submodule_training: list[tuple[nn.Module, bool]]
    layer_records: list[
        tuple[
            nn.Linear,
            nn.Parameter,
            nn.Parameter | None,
            nn.Linear,
            nn.Parameter,
            nn.Parameter | None,
            nn.Linear,
            nn.Parameter,
            nn.Parameter | None,
        ]
    ]


def discover_swiglu_mlps_v80(model: nn.Module) -> list[SwiGluLayerRefV80]:
    """Discover all SwiGLU FFN blocks (``gate_proj``/``up_proj``/``down_proj``) in decoder layer order."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None or not isinstance(layers, (nn.ModuleList, list, tuple)):
        raise ValueError("Model does not expose a decoder `layers` ModuleList")
    found: list[SwiGluLayerRefV80] = []
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gp = getattr(mlp, "gate_proj", None)
        up = getattr(mlp, "up_proj", None)
        dp = getattr(mlp, "down_proj", None)
        if isinstance(gp, nn.Linear) and isinstance(up, nn.Linear) and isinstance(dp, nn.Linear):
            inter = int(dp.in_features)
            hid = int(dp.out_features)
            if int(gp.out_features) == inter and int(up.out_features) == inter:
                found.append(
                    SwiGluLayerRefV80(
                        layer_idx=idx,
                        mlp=mlp,
                        gate_proj=gp,
                        up_proj=up,
                        down_proj=dp,
                        intermediate_size=inter,
                        hidden_size=hid,
                    )
                )
    if not found:
        raise ValueError("No SwiGLU MLP blocks (gate_proj/up_proj/down_proj) found in model")
    return found


def snapshot_swiglu_backbone_v80(model: nn.Module) -> BackboneSnapshotV80:
    """Capture direct module refs, original ``nn.Parameter`` instances, and per-submodule ``training`` flags (`B06`)."""
    refs = discover_swiglu_mlps_v80(model)
    records = [
        (
            ref.gate_proj,
            ref.gate_proj.weight,
            ref.gate_proj.bias,
            ref.up_proj,
            ref.up_proj.weight,
            ref.up_proj.bias,
            ref.down_proj,
            ref.down_proj.weight,
            ref.down_proj.bias,
        )
        for ref in refs
    ]
    sub_train = [(sub, bool(sub.training)) for sub in model.modules()]
    return BackboneSnapshotV80(submodule_training=sub_train, layer_records=records)


def restore_swiglu_backbone_v80(model: nn.Module, snapshot: BackboneSnapshotV80) -> None:
    """Atomically restore original ``nn.Parameter`` instances, shapes, and per-submodule ``training`` flags (`B06`)."""
    _ = model
    for gp, gw, gb, up, uw, ub, dp, dw, db in snapshot.layer_records:
        gp.weight = gw
        gp.out_features = int(gw.size(0))
        gp.bias = gb
        up.weight = uw
        up.out_features = int(uw.size(0))
        up.bias = ub
        dp.weight = dw
        dp.in_features = int(dw.size(1))
        dp.bias = db
    for sub, was_tr in snapshot.submodule_training:
        sub.train(was_tr)


@torch.no_grad()
def collect_swiglu_grams_gpu_v80(
    model: nn.Module,
    cal_batches: Sequence[Tensor],
    *,
    max_tokens_per_layer: int | None = None,
) -> dict[int, Tensor]:
    """Collect exact FP32 ``H_l = X_l^T X_l / N`` activation Grams via base decoder only (ZERO ``lm_head``!)."""
    if not cal_batches:
        raise ValueError("cal_batches must be non-empty")
    refs = discover_swiglu_mlps_v80(model)
    dev = refs[0].down_proj.weight.device
    grams: dict[int, Tensor] = {
        r.layer_idx: torch.zeros((r.intermediate_size, r.intermediate_size), device=dev, dtype=torch.float32)
        for r in refs
    }
    tok_counts: dict[int, int] = {r.layer_idx: 0 for r in refs}
    cap = None if max_tokens_per_layer is None else _check_int(max_tokens_per_layer, "max_tokens_per_layer", min_val=1)
    handles: list[Any] = []

    def _make_hook(l_idx: int) -> Any:
        def _pre_hook(_mod: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            if cap is not None and tok_counts[l_idx] >= cap:
                return
            x = inputs[0].detach()
            x2d = x.reshape(-1, int(x.size(-1)))
            if cap is not None and tok_counts[l_idx] + int(x2d.size(0)) > cap:
                x2d = x2d[: cap - tok_counts[l_idx]]
            if int(x2d.size(0)) == 0:
                return
            # B05: always promote to FP32 BEFORE Gram matmul to preserve exact SPD conditioning!
            x_f32 = x2d.to(torch.float32)
            g_blk = torch.matmul(x_f32.t(), x_f32)
            grams[l_idx].add_(g_blk)
            tok_counts[l_idx] += int(x_f32.size(0))

        return _pre_hook

    for r in refs:
        handles.append(r.down_proj.register_forward_pre_hook(_make_hook(r.layer_idx)))
    # B12: invoke base decoder directly so lm_head NEVER materializes [B*T, V] during calibration!
    decoder = getattr(model, "model", model)
    try:
        for batch in cal_batches:
            b_dev = batch if batch.device == dev else batch.to(dev)
            _ = decoder(input_ids=b_dev, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    out: dict[int, Tensor] = {}
    for r in refs:
        n_t = max(1, tok_counts[r.layer_idx])
        g_norm = grams[r.layer_idx] / float(n_t)
        out[r.layer_idx] = 0.5 * (g_norm + g_norm.t())
    return out


def _solve_spd_failclosed_f64(
    a_mat: Tensor,
    rhs: Tensor,
    *,
    ridge_scale: Tensor,
    base_ridge: float,
    context: str,
) -> Tensor:
    """Pure-GPU SPD Cholesky solve with geometric ridge escalation; fails closed if non-SPD (`B05`)."""
    n = int(a_mat.size(-1))
    eye_n = torch.eye(n, device=a_mat.device, dtype=torch.float64)
    if a_mat.ndim == 3:
        eye_n = eye_n.unsqueeze(0)
    if _is_fake_mode_active():
        a_reg = a_mat + (base_ridge * ridge_scale) * eye_n
        sol, _ = _pure_spd_cholesky_solve_device_f64(a_reg, rhs)
        return sol

    for step in range(5):
        lam = base_ridge * (10.0**step)
        a_reg = a_mat + (lam * ridge_scale) * eye_n
        sol, ok = _pure_spd_cholesky_solve_device_f64(a_reg, rhs)
        if bool(ok.all().item()) and bool(torch.isfinite(sol).all().item()):
            return sol
    raise RuntimeError(f"Group-OBS SPD Cholesky failed after ridge escalation in {context}")


@torch.no_grad()
def compute_group_obs_saliencies_gpu_v80(
    weight_down: Tensor,   # [D, I]
    gram: Tensor,          # [I, I]
    *,
    group_size: int = 128,
    ridge_frac: float = 1e-2,
) -> tuple[Tensor, Tensor]:
    """Compute exact per-group OBS saliencies ``[G]`` and regularized ``H^{-1}`` ``[I, I]`` purely on GPU."""
    if weight_down.ndim != 2 or gram.ndim != 2:
        raise ValueError("weight_down and gram must be 2D tensors")
    inter = int(weight_down.size(1))
    if tuple(gram.shape) != (inter, inter):
        raise ValueError(f"gram shape {tuple(gram.shape)} != {(inter, inter)}")
    g_sz = _check_int(group_size, "group_size", min_val=1, max_val=inter)
    if inter % g_sz != 0:
        raise ValueError(f"intermediate_size={inter} must be divisible by group_size={g_sz}")
    rf = _check_float(ridge_frac, "ridge_frac", min_val=1e-12, max_val=10.0)

    dev = weight_down.device
    g64 = gram.to(device=dev, dtype=torch.float64)
    h_f64 = 0.5 * (g64 + g64.t())
    diag_mean = torch.diagonal(h_f64).mean().clamp_min(1e-6)
    eye_i = torch.eye(inter, device=dev, dtype=torch.float64)
    h_inv = _solve_spd_failclosed_f64(
        h_f64, eye_i, ridge_scale=diag_mean, base_ridge=rf, context="H_inv"
    )
    h_inv = 0.5 * (h_inv + h_inv.t())

    n_groups = inter // g_sz
    w_f64 = weight_down.to(device=dev, dtype=torch.float64)
    idx_base = torch.arange(inter, device=dev, dtype=torch.int64).reshape(n_groups, g_sz)
    b_blocks = h_inv[idx_base.unsqueeze(2), idx_base.unsqueeze(1)]
    w_blocks = w_f64.t().reshape(n_groups, g_sz, -1)
    # Exact un-ridged solve on already-SPD diagonal block B_g of H^{-1}; escalate only on near-singularity
    z_blocks, ok_g = _pure_spd_cholesky_solve_device_f64(b_blocks, w_blocks)
    if not _is_fake_mode_active() and not (bool(ok_g.all().item()) and bool(torch.isfinite(z_blocks).all().item())):
        b_scale = torch.diagonal(b_blocks, dim1=-2, dim2=-1).mean().clamp_min(1e-12)
        z_blocks = _solve_spd_failclosed_f64(
            b_blocks, w_blocks, ridge_scale=b_scale, base_ridge=1e-12, context="B_g"
        )
    saliencies = 0.5 * (w_blocks * z_blocks).sum(dim=(-2, -1)).clamp_min(0.0)
    return saliencies, h_inv


@torch.no_grad()
def apply_layer_group_obs_prune_gpu_v80(
    ref: SwiGluLayerRefV80,
    h_inv: Tensor,             # [I, I] FP64
    prune_group_ids: Tensor,   # [K_g] int64 unique
    *,
    group_size: int = 128,
) -> dict[str, Any]:
    """Prune ``prune_group_ids`` in one SwiGLU layer with exact closed-form OBS weight compensation."""
    inter = ref.intermediate_size
    g_sz = _check_int(group_size, "group_size", min_val=1, max_val=inter)
    n_groups = inter // g_sz
    k_g = int(prune_group_ids.numel())
    if k_g == 0:
        return {"layer_idx": ref.layer_idx, "pruned_groups": 0, "pruned_params": 0, "obs_compensation_norm": 0.0}
    if k_g >= n_groups:
        raise ValueError(f"Layer {ref.layer_idx}: cannot prune all {n_groups} groups")

    dev = ref.down_proj.weight.device
    dt = ref.down_proj.weight.dtype
    g_flags = torch.zeros((n_groups,), device=dev, dtype=torch.bool)
    g_flags.index_fill_(0, prune_group_ids.to(device=dev, dtype=torch.int64), True)
    ch_prune_mask = g_flags.repeat_interleave(g_sz)
    n_prune = k_g * g_sz
    n_keep = inter - n_prune
    order = torch.argsort(ch_prune_mask.to(torch.int64), descending=False, stable=True)
    keep_idx = order[:n_keep]
    prune_idx = order[n_keep:]

    w_f64 = ref.down_proj.weight.detach().to(device=dev, dtype=torch.float64)
    h_pp = h_inv.index_select(0, prune_idx).index_select(1, prune_idx)
    h_pk = h_inv.index_select(0, prune_idx).index_select(1, keep_idx)
    w_p = w_f64.index_select(1, prune_idx)
    y_t, ok = _pure_spd_cholesky_solve_device_f64(h_pp, w_p.t())
    if not _is_fake_mode_active() and not (bool(ok.all().item()) and bool(torch.isfinite(y_t).all().item())):
        p_scale = torch.diagonal(h_pp).mean().clamp_min(1e-12)
        y_t = _solve_spd_failclosed_f64(h_pp, w_p.t(), ridge_scale=p_scale, base_ridge=1e-12, context="H_pp")
    delta_k = -torch.matmul(y_t.t(), h_pk)
    w_k_new = w_f64.index_select(1, keep_idx) + delta_k

    # Assign fresh sliced Parameters (never mutating original snapshot Parameters in-place!)
    gw_k = ref.gate_proj.weight.detach().index_select(0, keep_idx).contiguous()
    ref.gate_proj.weight = nn.Parameter(gw_k, requires_grad=False)
    ref.gate_proj.out_features = n_keep
    if ref.gate_proj.bias is not None:
        gb_k = ref.gate_proj.bias.detach().index_select(0, keep_idx).contiguous()
        ref.gate_proj.bias = nn.Parameter(gb_k, requires_grad=False)
    uw_k = ref.up_proj.weight.detach().index_select(0, keep_idx).contiguous()
    ref.up_proj.weight = nn.Parameter(uw_k, requires_grad=False)
    ref.up_proj.out_features = n_keep
    if ref.up_proj.bias is not None:
        ub_k = ref.up_proj.bias.detach().index_select(0, keep_idx).contiguous()
        ref.up_proj.bias = nn.Parameter(ub_k, requires_grad=False)
    ref.down_proj.weight = nn.Parameter(w_k_new.to(dtype=dt).contiguous(), requires_grad=False)
    ref.down_proj.in_features = n_keep

    comp_norm = 0.0 if _is_fake_mode_active() else float((delta_k * delta_k).sum().sqrt().item())
    return {
        "layer_idx": ref.layer_idx,
        "pruned_groups": k_g,
        "pruned_channels": n_prune,
        "kept_channels": n_keep,
        "pruned_params": 3 * ref.hidden_size * n_prune,
        "obs_compensation_norm": comp_norm,
    }


@torch.no_grad()
def rank_global_group_obs_gpu_v80(
    refs: Sequence[SwiGluLayerRefV80],
    grams: dict[int, Tensor],
    *,
    n_groups_prune: int,
    group_size: int = 128,
    ridge_frac: float = 1e-2,
    min_kept_groups_per_layer: int = 1,
) -> tuple[list[Tensor], dict[int, Tensor]]:
    """Pure-GPU global saliency ranking returning per-layer boolean prune masks (ZERO CPU sort / ZERO `lift_fresh`)."""
    n_p = _check_int(n_groups_prune, "n_groups_prune", min_val=0)
    min_keep = _check_int(min_kept_groups_per_layer, "min_kept_groups_per_layer", min_val=1)
    dev = refs[0].down_proj.weight.device
    masked_sals: list[Tensor] = []
    h_invs: dict[int, Tensor] = {}
    layer_sizes: list[int] = []
    max_prunable = 0

    for ref in refs:
        if ref.layer_idx not in grams:
            raise KeyError(f"Missing Gram matrix for layer {ref.layer_idx}")
        sal, h_inv = compute_group_obs_saliencies_gpu_v80(
            ref.down_proj.weight.detach(), grams[ref.layer_idx], group_size=group_size, ridge_frac=ridge_frac
        )
        h_invs[ref.layer_idx] = h_inv
        n_g = int(sal.numel())
        layer_sizes.append(n_g)
        cap_l = max(0, n_g - min_keep)
        max_prunable += cap_l
        # Protect top-min_keep largest-saliency groups in this layer purely on GPU via +inf masking
        keep_n = min(n_g, min_keep)
        desc_idx = torch.argsort(sal, descending=True, stable=True)
        inf_fill = torch.full((keep_n,), float("inf"), device=dev, dtype=torch.float64)
        masked_sals.append(sal.scatter(0, desc_idx[:keep_n], inf_fill))

    if n_p > max_prunable:
        raise ValueError(f"Requested n_groups_prune={n_p} > max_prunable={max_prunable}")

    all_sal = torch.cat(masked_sals, dim=0)
    global_mask = torch.zeros((int(all_sal.numel()),), device=dev, dtype=torch.bool)
    if n_p > 0:
        _, pick_idx = torch.topk(all_sal, k=n_p, largest=False, sorted=False)
        global_mask.index_fill_(0, pick_idx, True)

    per_layer_masks: list[Tensor] = []
    off = 0
    for n_g in layer_sizes:
        per_layer_masks.append(global_mask[off : off + n_g])
        off += n_g
    return per_layer_masks, h_invs


@torch.no_grad()
def compile_global_group_obs_backbone_v80(
    model: nn.Module,
    grams: dict[int, Tensor],
    *,
    n_groups_prune: int,
    group_size: int = 128,
    ridge_frac: float = 1e-2,
    min_kept_groups_per_layer: int = 1,
) -> dict[str, Any]:
    """Globally prune ``n_groups_prune`` SwiGLU FFN groups across all layers via pure-GPU Group-OBS."""
    n_p = _check_int(n_groups_prune, "n_groups_prune", min_val=0)
    refs = discover_swiglu_mlps_v80(model)
    if n_p == 0:
        return {"n_groups_pruned": 0, "group_size": group_size, "total_pruned_params": 0, "per_layer": []}

    layer_masks, h_invs = rank_global_group_obs_gpu_v80(
        refs, grams, n_groups_prune=n_p, group_size=group_size,
        ridge_frac=ridge_frac, min_kept_groups_per_layer=min_kept_groups_per_layer,
    )
    if _is_fake_mode_active():
        # Static-shape FakeCUDA path: avoid host-int layer counts while executing full OBS pruning math!
        rem = n_p
        per_layer_fake: list[dict[str, Any]] = []
        tot_p = 0
        for ref, m_l in zip(refs, layer_masks, strict=True):
            n_g = int(m_l.numel())
            cap_l = max(0, n_g - min_kept_groups_per_layer)
            k_l = min(rem, cap_l)
            rem -= k_l
            if k_l > 0:
                ord_g = torch.argsort(m_l.to(torch.int64), descending=True, stable=True)
                res = apply_layer_group_obs_prune_gpu_v80(
                    ref, h_invs[ref.layer_idx], ord_g[:k_l], group_size=group_size
                )
                per_layer_fake.append(res)
                tot_p += int(res["pruned_params"])
        return {
            "n_groups_pruned": n_p,
            "group_size": group_size,
            "total_pruned_params": tot_p,
            "per_layer": per_layer_fake,
        }

    # Physical GPU/CPU path: extract selected group IDs via argsort (zero nonzero, zero lift_fresh!)
    counts_cpu = torch.stack([m.to(torch.int64).sum() for m in layer_masks]).to("cpu").tolist()
    per_layer: list[dict[str, Any]] = []
    total_params = 0
    picked = 0
    for ref, m_l, k_l_raw in zip(refs, layer_masks, counts_cpu, strict=True):
        k_l = int(k_l_raw)
        if k_l == 0:
            continue
        ord_g = torch.argsort(m_l.to(torch.int64), descending=True, stable=True)
        g_t = ord_g[:k_l]
        res = apply_layer_group_obs_prune_gpu_v80(ref, h_invs[ref.layer_idx], g_t, group_size=group_size)
        per_layer.append(res)
        total_params += int(res["pruned_params"])
        picked += k_l
    return {
        "n_groups_pruned": picked,
        "group_size": group_size,
        "total_pruned_params": total_params,
        "per_layer": per_layer,
    }
