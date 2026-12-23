# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1 — Zero-runtime-FLOP Offline Sylvester Value-Hadamard (Modules #49/#50) + Chord A7 Bridge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.operator_decomp import (
    GqaAttnLayerRefV80,
    discover_gqa_attention_layers_v80,
)
from chord_v80.dense_bridge_decode import (
    BridgeDecodeConfigV80,
    TranspiledQwen2ChordWrapperV80,
    transpile_qwen2_to_chord_bridge_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.citations import lean_theorem
from chord_v80.transpile_recipe.runtime_guard import (
    _assert_unique_target_paths_v80,
    _spans_overlap_v80,
    _tensor_byte_span_v80,
    _tensor_storage_key_v80,
)

__all__ = [
    "OfflineValueHadamardHandleV80",
    "Stage1BridgeHandleV80",
    "ValueHadamardReportV80",
    "apply_offline_value_hadamard_v80",
    "build_sylvester_hadamard_v80",
    "compose_hadamard_and_chord_bridge_v80",
    "default_hadamard_verify_tol_v80",
    "verify_h128_spike_bound_v80",
]


def _is_power_of_two(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1 and (n & (n - 1)) == 0


def default_hadamard_verify_tol_v80(dtype: torch.dtype) -> float:
    """Dtype-aware post-cast stored-weight ``offlineReadout`` tolerance."""
    if dtype == torch.float64:
        return 1e-10
    if dtype == torch.float32:
        return 1e-4
    if dtype == torch.float16:
        return 5e-3
    return 2e-2


@lean_theorem("Chord.V80.DecodeRegimeOptimization.sylvester_orth")
@torch.no_grad()
def build_sylvester_hadamard_v80(
    dim: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Build exact normalized Sylvester Hadamard ``H_D`` (``H^T H = I``, ``|H_{ij}| = 1/sqrt(D)``).

    Pure device tensor construction using Kronecker doubling; zero NumPy, zero host syncs, zero scalar-slice writes.
    """
    if not _is_power_of_two(dim):
        raise ValueError(f"Sylvester Hadamard dimension must be a power of 2 >= 1, got {dim!r}")
    dev = torch.device(device)
    h = torch.ones((1, 1), device=dev, dtype=torch.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    cur = 1
    while cur < dim:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0) * inv_sqrt2
        cur *= 2
    return h.to(dtype=dtype)


@lean_theorem("Chord.V80.DecodeRegimeOptimization.H128_spike")
@torch.no_grad()
def verify_h128_spike_bound_v80(
    *,
    spike_numerator: float = 46375.0,
    spike_bound: float = 4100.0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Verify Module #50 ``H128_orth``, ``H128_flat``, and ``H128_spike`` (`|H128 (46375 e_j)|_inf < 4100`)."""
    h128 = build_sylvester_hadamard_v80(128, device=device, dtype=torch.float64)
    eye = torch.eye(128, device=h128.device, dtype=torch.float64)
    orth_err = (h128.transpose(0, 1) @ h128 - eye).abs().amax()
    flat_err = (h128.abs() - (1.0 / math.sqrt(128.0))).abs().amax()
    spike_peak = (h128.abs() * float(spike_numerator)).amax()
    if _is_fake_mode_active():
        return {
            "fake_mode": True,
            "dim": 128,
            "orth_err_tensor": orth_err,
            "flat_err_tensor": flat_err,
            "spike_peak_tensor": spike_peak,
        }
    orth_val = float(orth_err.item())
    flat_val = float(flat_err.item())
    peak_val = float(spike_peak.item())
    return {
        "fake_mode": False,
        "dim": 128,
        "orth_err_linf": orth_val,
        "flat_err_linf": flat_val,
        "spike_peak": peak_val,
        "spike_bound": float(spike_bound),
        "passed": (orth_val < 1e-13) and (flat_val < 1e-15) and (peak_val < float(spike_bound)),
    }


@dataclass(frozen=True)
class ValueHadamardReportV80:
    """Verification report for offline Value-Hadamard absorption (post-cast stored weights & FP64 pre-cast)."""

    n_layers: int
    head_dim: int
    orth_err_linf: float
    offline_readout_max_err: float
    fp64_precast_readout_max_err: float
    pre_v_row_max_peak: float
    post_v_row_max_peak: float
    peak_compression_ratio: float
    verify_tol_used: float
    applied: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers, "head_dim": self.head_dim, "orth_err_linf": self.orth_err_linf,
            "offline_readout_max_err": self.offline_readout_max_err,
            "fp64_precast_readout_max_err": self.fp64_precast_readout_max_err,
            "pre_v_row_max_peak": self.pre_v_row_max_peak, "post_v_row_max_peak": self.post_v_row_max_peak,
            "peak_compression_ratio": self.peak_compression_ratio,
            "verify_tol_used": self.verify_tol_used, "applied": self.applied,
        }


def _discover_full_gqa_layers_v80(model: nn.Module) -> list[GqaAttnLayerRefV80]:
    layer_refs = discover_gqa_attention_layers_v80(model)
    m_layers = getattr(getattr(model, "model", model), "layers", None)
    if m_layers is not None and len(layer_refs) != len(m_layers):
        raise ValueError(
            f"Partial attention-layer discovery: discovered {len(layer_refs)} GQA layers "
            f"out of {len(m_layers)} model layers; refusing partial Value-Hadamard"
        )
    return layer_refs


def _bias_kind_v80(mod: nn.Module) -> str:
    """Distinguish registered tensor bias, registered None slot, plain None attr, and absent attr."""
    if "bias" in mod._parameters:
        return "param_tensor" if isinstance(mod._parameters["bias"], Tensor) else "param_none"
    if "bias" in mod.__dict__ and mod.__dict__["bias"] is None:
        return "attr_none"
    return "absent"


@dataclass(frozen=True)
class _LayerVOSnapshot:
    v_weight: Tensor
    v_weight_param: nn.Parameter
    v_weight_req_grad: bool
    v_bias: Tensor | None
    v_bias_param: nn.Parameter | None
    v_bias_req_grad: bool
    v_bias_kind: str
    o_weight: Tensor
    o_weight_param: nn.Parameter
    o_weight_req_grad: bool


@torch.no_grad()
def _validate_no_shared_hadamard_storage_v80(
    model: nn.Module,
    layer_refs: list[GqaAttnLayerRefV80],
) -> None:
    """Fail closed BEFORE any mutation if Hadamard targets alias each other or any non-target tensor."""
    target_slots: set[tuple[int, str]] = set()
    target_mod_ids: set[int] = set()
    target_storages: set[tuple[str, int]] = set()
    target_spans: list[tuple[str, int, int]] = []
    for idx, ref in enumerate(layer_refs):
        targets: list[tuple[nn.Module, str, Tensor]] = [
            (ref.v_proj, "weight", ref.v_proj.weight),
            (ref.o_proj, "weight", ref.o_proj.weight),
        ]
        v_bias_t = getattr(ref.v_proj, "bias", None)
        if isinstance(v_bias_t, Tensor):
            if "bias" not in ref.v_proj._parameters or ref.v_proj._parameters["bias"] is not v_bias_t:
                raise ValueError(f"Unregistered non-Parameter v_proj.bias on layer {idx}; refusing Value-Hadamard")
            targets.append((ref.v_proj, "bias", v_bias_t))
        for mod, attr, t in targets:
            slot = (id(mod), attr)
            if slot in target_slots:
                raise ValueError(f"Shared Value-Hadamard target module/attr at layer {idx} ({attr}); refusing rotation")
            sk, sp = _tensor_storage_key_v80(t), _tensor_byte_span_v80(t)
            if sk in target_storages or _spans_overlap_v80(sp, target_spans):
                raise ValueError(f"Shared parameter storage across Value-Hadamard targets at layer {idx} ({attr})")
            target_slots.add(slot)
            target_mod_ids.add(id(mod))
            target_storages.add(sk)
            if sp is not None:
                target_spans.append(sp)

    def _aliases_target(t: Tensor) -> bool:
        return _tensor_storage_key_v80(t) in target_storages or _spans_overlap_v80(
            _tensor_byte_span_v80(t), target_spans
        )

    # Check non-target attention roles (incl. whole-module cross-role aliases k_proj=v_proj, q_proj=o_proj)!
    for idx, ref in enumerate(layer_refs):
        for name, mod in (("q_proj", ref.q_proj), ("k_proj", ref.k_proj)):
            if id(mod) in target_mod_ids:
                raise ValueError(f"Value-Hadamard target module aliased to non-target role layer {idx} {name}")
        for name, mod in (("q_proj", ref.q_proj), ("k_proj", ref.k_proj), ("o_proj", ref.o_proj)):
            for attr in ("weight", "bias"):
                t = getattr(mod, attr, None)
                if isinstance(t, Tensor) and (id(mod), attr) not in target_slots and _aliases_target(t):
                    raise ValueError(f"Value-Hadamard target shares storage with layer {idx} {name}.{attr}")
    # Count distinct root-to-target DAG paths (catches shared ancestors & cycles!) + check non-target aliases!
    _assert_unique_target_paths_v80(model, target_mod_ids)
    seen_mods: set[int] = set()
    stack: list[nn.Module] = [model]
    while stack:
        mod = stack.pop()
        mid = id(mod)
        if mid in seen_mods:
            continue
        seen_mods.add(mid)
        for attr, p in mod._parameters.items():
            if p is not None and (mid, attr) not in target_slots and _aliases_target(p):
                raise ValueError(f"Value-Hadamard target shares storage with non-target parameter '{attr}'")
        for attr, b in mod._buffers.items():
            if b is not None and _aliases_target(b):
                raise ValueError(f"Value-Hadamard target shares storage with buffer '{attr}'")
        for ch in mod._modules.values():
            if ch is not None:
                stack.append(ch)


def _restore_param_slot_v80(
    mod: nn.Module,
    attr: str,
    param: nn.Parameter,
    data: Tensor,
    req_grad: bool,
) -> None:
    if getattr(mod, attr, None) is not param:
        if attr in mod.__dict__:
            delattr(mod, attr)
        mod._buffers.pop(attr, None)
        mod.register_parameter(attr, param)
    param.copy_(data.to(param.device, param.dtype))
    param.requires_grad_(req_grad)


@torch.no_grad()
def _restore_layer_snapshots_v80(
    layer_refs: list[GqaAttnLayerRefV80],
    snapshots: list[_LayerVOSnapshot],
) -> None:
    first_err: Exception | None = None
    for ref, snap in zip(layer_refs, snapshots, strict=True):
        try:
            _restore_param_slot_v80(ref.v_proj, "weight", snap.v_weight_param, snap.v_weight, snap.v_weight_req_grad)
        except Exception as exc:
            first_err = exc if first_err is None else first_err
        try:
            if snap.v_bias_kind == "param_tensor" and snap.v_bias is not None and snap.v_bias_param is not None:
                _restore_param_slot_v80(ref.v_proj, "bias", snap.v_bias_param, snap.v_bias, snap.v_bias_req_grad)
            elif snap.v_bias_kind == "param_none":
                if "bias" not in ref.v_proj._parameters or ref.v_proj._parameters["bias"] is not None:
                    ref.v_proj.__dict__.pop("bias", None)
                    ref.v_proj.register_parameter("bias", None)
            elif snap.v_bias_kind == "attr_none":
                ref.v_proj._parameters.pop("bias", None)
                ref.v_proj.__dict__["bias"] = None
            elif "bias" in ref.v_proj._parameters or "bias" in ref.v_proj.__dict__:
                ref.v_proj._parameters.pop("bias", None)
                ref.v_proj.__dict__.pop("bias", None)
        except Exception as exc:
            first_err = exc if first_err is None else first_err
        try:
            _restore_param_slot_v80(ref.o_proj, "weight", snap.o_weight_param, snap.o_weight, snap.o_weight_req_grad)
        except Exception as exc:
            first_err = exc if first_err is None else first_err
    if first_err is not None:
        raise first_err


@torch.no_grad()
def _full_column_readout_err_v80(
    w_o_old: Tensor, w_v_old: Tensor, w_o_new: Tensor, w_v_new: Tensor,
    b_v_old: Tensor | None, b_v_new: Tensor | None, *, g_rep: int, col_block: int = 64,
) -> Tensor:
    """Exact full-column, all-head ``offlineReadout`` max-abs discrepancy (chunked in column blocks for VRAM safety)."""
    d_model = int(w_v_old.shape[2])
    max_err = torch.zeros((), device=w_v_old.device, dtype=torch.float64)
    for c0 in range(0, d_model, col_block):
        c1 = min(d_model, c0 + col_block)
        vo_blk = w_v_old[:, :, c0:c1].repeat_interleave(g_rep, dim=0)
        vn_blk = w_v_new[:, :, c0:c1].repeat_interleave(g_rep, dim=0)
        out_old = torch.einsum("mhi,hic->mhc", w_o_old, vo_blk)
        out_new = torch.einsum("mhi,hic->mhc", w_o_new, vn_blk)
        max_err = torch.maximum(max_err, (out_new - out_old).abs().amax())
    if b_v_old is not None and b_v_new is not None:
        bo_old = torch.einsum("mhi,hi->mh", w_o_old, b_v_old.repeat_interleave(g_rep, dim=0))
        bo_new = torch.einsum("mhi,hi->mh", w_o_new, b_v_new.repeat_interleave(g_rep, dim=0))
        max_err = torch.maximum(max_err, (bo_new - bo_old).abs().amax())
    return max_err


@torch.no_grad()
def _rotate_and_measure_layer_vo_v80(
    ref: GqaAttnLayerRefV80, h_mat: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Rotate one GQA layer's ``v_proj`` / ``o_proj`` in FP64, store in layer dtype, and verify post-cast readout."""
    h_t = h_mat.transpose(0, 1)
    d_head, h_kv, h_q = ref.head_dim, ref.num_kv_heads, ref.num_q_heads
    g_rep, d_model = h_q // h_kv, int(ref.v_proj.weight.shape[1])
    v_dtype, o_dtype = ref.v_proj.weight.dtype, ref.o_proj.weight.dtype

    # Always .clone() so FP64 parameters NEVER alias storage across in-place rotation!
    w_v_old = ref.v_proj.weight.detach().to(torch.float64).clone().view(h_kv, d_head, d_model)
    w_o_old = ref.o_proj.weight.detach().to(torch.float64).clone().view(d_model, h_q, d_head)
    v_bias_t = getattr(ref.v_proj, "bias", None)
    b_v_old = v_bias_t.detach().to(torch.float64).clone().view(h_kv, d_head) if isinstance(v_bias_t, Tensor) else None
    pre_peak = w_v_old.abs().amax()

    w_v_fp64 = torch.einsum("ij,hjd->hid", h_mat, w_v_old)
    w_o_fp64 = torch.einsum("mhi,ij->mhj", w_o_old, h_t)
    b_v_fp64 = torch.einsum("ij,hj->hi", h_mat, b_v_old) if b_v_old is not None else None

    fp64_err = _full_column_readout_err_v80(w_o_old, w_v_old, w_o_fp64, w_v_fp64, b_v_old, b_v_fp64, g_rep=g_rep)

    # Store rotated weights into the model's actual parameter dtypes
    ref.v_proj.weight.copy_(w_v_fp64.reshape(h_kv * d_head, d_model).to(dtype=v_dtype))
    if isinstance(v_bias_t, Tensor) and b_v_fp64 is not None:
        v_bias_t.copy_(b_v_fp64.reshape(h_kv * d_head).to(dtype=v_bias_t.dtype))
    ref.o_proj.weight.copy_(w_o_fp64.reshape(d_model, h_q * d_head).to(dtype=o_dtype))

    # Measure TRUE post-cast stored-weight readout discrepancy across ALL heads & ALL columns!
    w_v_stored = ref.v_proj.weight.detach().to(torch.float64).view(h_kv, d_head, d_model)
    w_o_stored = ref.o_proj.weight.detach().to(torch.float64).view(d_model, h_q, d_head)
    b_v_stored = v_bias_t.detach().to(torch.float64).view(h_kv, d_head) if isinstance(v_bias_t, Tensor) else None
    post_peak = w_v_stored.abs().amax()
    stored_err = _full_column_readout_err_v80(
        w_o_old, w_v_old, w_o_stored, w_v_stored, b_v_old, b_v_stored, g_rep=g_rep
    )
    return stored_err, fp64_err, pre_peak, post_peak


class OfflineValueHadamardHandleV80:
    """Exact-snapshot reversible handle for Module #49/#50 offline Value-Hadamard weight absorption."""

    def __init__(
        self, model: nn.Module, layer_refs: list[GqaAttnLayerRefV80],
        snapshots: list[_LayerVOSnapshot], h_mat: Tensor, report: ValueHadamardReportV80,
    ) -> None:
        self.model, self.layer_refs, self._snapshots = model, layer_refs, snapshots
        self.h_mat, self.report, self._active = h_mat, report, True

    @property
    def active(self) -> bool:
        return self._active

    @torch.no_grad()
    def restore(self) -> None:
        """Restore exact original weights bit-for-bit from saved snapshots (idempotent)."""
        if not self._active:
            return
        _restore_layer_snapshots_v80(self.layer_refs, self._snapshots)
        self._active = False
        if getattr(self.model, "_chord_hadamard_handle", None) is self:
            delattr(self.model, "_chord_hadamard_handle")

    def __enter__(self) -> OfflineValueHadamardHandleV80:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()


@lean_theorem("Chord.V80.BridgeTailTightening.offlineReadout")
@torch.no_grad()
def apply_offline_value_hadamard_v80(
    model: nn.Module,
    *,
    verify_tol: float | None = None,
) -> OfflineValueHadamardHandleV80:
    """Transactionally apply Module #49/#50 offline Value-Hadamard to every GQA layer with post-cast verification."""
    if getattr(model, "_chord_hadamard_handle", None) is not None:
        raise ValueError("Model already has an active OfflineValueHadamardHandleV80")
    if verify_tol is not None and (
        isinstance(verify_tol, bool) or not math.isfinite(float(verify_tol)) or float(verify_tol) <= 0.0
    ):
        raise ValueError(f"verify_tol must be finite > 0, got {verify_tol!r}")

    layer_refs = _discover_full_gqa_layers_v80(model)
    head_dim = layer_refs[0].head_dim
    if not _is_power_of_two(head_dim):
        raise ValueError(f"Offline Sylvester Value-Hadamard requires power-of-2 head_dim, got {head_dim}")
    for ref in layer_refs:
        if ref.head_dim != head_dim:
            raise ValueError(f"Inconsistent head_dim across layers: {ref.head_dim} != {head_dim}")
    _validate_no_shared_hadamard_storage_v80(model, layer_refs)

    dev0 = layer_refs[0].v_proj.weight.device
    tol_used = (
        default_hadamard_verify_tol_v80(layer_refs[0].v_proj.weight.dtype)
        if verify_tol is None
        else float(verify_tol)
    )

    # Validate finiteness on ALL layers and snapshot exact original parameters BEFORE mutating anything!
    all_fin = torch.ones((), device=dev0, dtype=torch.bool)
    snapshots: list[_LayerVOSnapshot] = []
    for ref in layer_refs:
        vw = ref.v_proj.weight.detach()
        ow = ref.o_proj.weight.detach()
        vb_param = getattr(ref.v_proj, "bias", None)
        vb = vb_param.detach() if isinstance(vb_param, Tensor) else None
        ob_param = getattr(ref.o_proj, "bias", None)
        ob = ob_param.detach() if isinstance(ob_param, Tensor) else None
        all_fin = all_fin & torch.isfinite(vw).all().to(device=dev0) & torch.isfinite(ow).all().to(device=dev0)
        if vb is not None:
            all_fin = all_fin & torch.isfinite(vb).all().to(device=dev0)
        if ob is not None:
            all_fin = all_fin & torch.isfinite(ob).all().to(device=dev0)
        snapshots.append(
            _LayerVOSnapshot(
                v_weight=vw.clone(), v_weight_param=ref.v_proj.weight,
                v_weight_req_grad=bool(ref.v_proj.weight.requires_grad),
                v_bias=(vb.clone() if vb is not None else None),
                v_bias_param=(vb_param if isinstance(vb_param, nn.Parameter) else None),
                v_bias_req_grad=(bool(vb_param.requires_grad) if isinstance(vb_param, Tensor) else False),
                v_bias_kind=_bias_kind_v80(ref.v_proj),
                o_weight=ow.clone(), o_weight_param=ref.o_proj.weight,
                o_weight_req_grad=bool(ref.o_proj.weight.requires_grad),
            )
        )
    if (not _is_fake_mode_active()) and (not bool(all_fin.item())):
        raise ValueError("Non-finite weights detected in v_proj/o_proj; refusing offline Value-Hadamard")

    h_mat = build_sylvester_hadamard_v80(head_dim, device=dev0, dtype=torch.float64)
    eye = torch.eye(head_dim, device=dev0, dtype=torch.float64)
    orth_err_t = (h_mat.transpose(0, 1) @ h_mat - eye).abs().amax()

    max_stored_err = torch.zeros((), device=dev0, dtype=torch.float64)
    max_fp64_err = torch.zeros((), device=dev0, dtype=torch.float64)
    max_pre = torch.zeros((), device=dev0, dtype=torch.float64)
    max_post = torch.zeros((), device=dev0, dtype=torch.float64)
    try:
        for ref in layer_refs:
            h_dev = h_mat if ref.v_proj.weight.device == dev0 else h_mat.to(device=ref.v_proj.weight.device)
            _, fp_err, pre_p, post_p = _rotate_and_measure_layer_vo_v80(ref, h_dev)
            max_fp64_err = torch.maximum(max_fp64_err, fp_err.to(device=dev0))
            max_pre = torch.maximum(max_pre, pre_p.to(device=dev0))
            max_post = torch.maximum(max_post, post_p.to(device=dev0))
        # Independently revalidate ALL original-to-final W_O W_V products AFTER all layers finish!
        for ref, snap in zip(layer_refs, snapshots, strict=True):
            vw_cur = getattr(ref.v_proj, "weight", None)
            ow_cur = getattr(ref.o_proj, "weight", None)
            vb_cur = getattr(ref.v_proj, "bias", None)
            if not (isinstance(vw_cur, Tensor) and isinstance(ow_cur, Tensor)):
                raise RuntimeError("v_proj.weight or o_proj.weight removed unexpectedly during offline Value-Hadamard")
            if _bias_kind_v80(ref.v_proj) != snap.v_bias_kind:
                raise RuntimeError("v_proj.bias registration changed unexpectedly during offline Value-Hadamard")
            d_model = int(vw_cur.shape[1])
            h_kv, h_q = ref.num_kv_heads, ref.num_q_heads
            g_rep = h_q // h_kv
            v_dev, o_dev = vw_cur.device, ow_cur.device
            w_v_orig = snap.v_weight.to(device=v_dev, dtype=torch.float64).view(h_kv, head_dim, d_model)
            w_o_orig = snap.o_weight.to(device=o_dev, dtype=torch.float64).view(d_model, h_q, head_dim)
            b_v_orig = (
                snap.v_bias.to(device=vb_cur.device, dtype=torch.float64).view(h_kv, head_dim)
                if (snap.v_bias is not None and isinstance(vb_cur, Tensor))
                else None
            )
            w_v_fin = vw_cur.detach().to(torch.float64).view(h_kv, head_dim, d_model)
            w_o_fin = ow_cur.detach().to(torch.float64).view(d_model, h_q, head_dim)
            b_v_fin = (
                vb_cur.detach().to(torch.float64).view(h_kv, head_dim)
                if (isinstance(vb_cur, Tensor) and b_v_orig is not None)
                else None
            )
            fin_err = _full_column_readout_err_v80(w_o_orig, w_v_orig, w_o_fin, w_v_fin, b_v_orig, b_v_fin, g_rep=g_rep)
            max_stored_err = torch.maximum(max_stored_err, fin_err.to(device=dev0))

        if _is_fake_mode_active():
            report = ValueHadamardReportV80(
                len(layer_refs), head_dim, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, tol_used, True,
            )
        else:
            metrics = torch.stack((orth_err_t, max_stored_err, max_fp64_err, max_pre, max_post)).to("cpu").tolist()
            orth_val, st_val, fp_val, pre_val, post_val = (float(x) for x in metrics)
            if (not math.isfinite(st_val)) or (not math.isfinite(fp_val)) or (st_val > tol_used):
                raise RuntimeError(
                    f"Offline Value-Hadamard stored readout error {st_val:.3e} exceeded verify_tol={tol_used:.3e}"
                )
            ratio = (pre_val / post_val) if post_val > 0.0 else 1.0
            report = ValueHadamardReportV80(
                len(layer_refs), head_dim, orth_val, st_val, fp_val, pre_val, post_val, ratio, tol_used, True,
            )
        handle = OfflineValueHadamardHandleV80(model, layer_refs, snapshots, h_mat, report)
        model._chord_hadamard_handle = handle  # type: ignore[assignment]
        return handle
    except Exception:
        try:
            _restore_layer_snapshots_v80(layer_refs, snapshots)
        except Exception:
            rec_rep = ValueHadamardReportV80(
                len(layer_refs), head_dim, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, tol_used, False,
            )
            rec_hdl = OfflineValueHadamardHandleV80(model, layer_refs, snapshots, h_mat, rec_rep)
            model._chord_hadamard_handle = rec_hdl  # type: ignore[assignment]
            raise
        if getattr(model, "_chord_hadamard_handle", None) is not None:
            delattr(model, "_chord_hadamard_handle")
        raise


class Stage1BridgeHandleV80:
    """Unified reversible handle composing Offline Value-Hadamard + Chord A7 Minimax Dyadic Bridge."""

    def __init__(
        self, model: nn.Module, hadamard_handle: OfflineValueHadamardHandleV80 | None,
        bridge_wrapper: TranspiledQwen2ChordWrapperV80,
    ) -> None:
        self.model, self.hadamard_handle = model, hadamard_handle
        self.bridge_wrapper, self._active = bridge_wrapper, True

    @property
    def active(self) -> bool:
        return self._active

    def restore(self) -> None:
        """Restore Chord bridge first, then restore exact original weights from Hadamard snapshots (idempotent)."""
        if not self._active:
            return
        self.bridge_wrapper.restore()
        if self.hadamard_handle is not None:
            self.hadamard_handle.restore()
        self._active = False

    def __enter__(self) -> Stage1BridgeHandleV80:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()


def compose_hadamard_and_chord_bridge_v80(
    model: nn.Module,
    bridge_config: BridgeDecodeConfigV80 | None = None,
    *,
    apply_hadamard: bool = True,
    hadamard_verify_tol: float | None = None,
) -> Stage1BridgeHandleV80:
    """Transactionally apply Stage 1 offline Value-Hadamard + Chord A7 bridge with full partial-install rollback."""
    cfg = BridgeDecodeConfigV80() if bridge_config is None else bridge_config
    layer_refs = _discover_full_gqa_layers_v80(model)
    inner = getattr(model, "model", model)
    orig_attn_fwds = [ref.self_attn.forward for ref in layer_refs]
    orig_inner_fwd = getattr(inner, "forward", None)
    had_wrapper = getattr(model, "_chord_bridge_wrapper", None)

    hadamard_handle: OfflineValueHadamardHandleV80 | None = None
    if apply_hadamard:
        hadamard_handle = apply_offline_value_hadamard_v80(model, verify_tol=hadamard_verify_tol)
    try:
        wrapper = transpile_qwen2_to_chord_bridge_v80(model, config=cfg)
        return Stage1BridgeHandleV80(model, hadamard_handle, wrapper)
    except Exception:
        for ref, orig_f in zip(layer_refs, orig_attn_fwds, strict=True):
            ref.self_attn.forward = orig_f
        if orig_inner_fwd is not None:
            inner.forward = orig_inner_fwd
        if had_wrapper is None and hasattr(model, "_chord_bridge_wrapper"):
            delattr(model, "_chord_bridge_wrapper")
        if hadamard_handle is not None:
            hadamard_handle.restore()
        raise
