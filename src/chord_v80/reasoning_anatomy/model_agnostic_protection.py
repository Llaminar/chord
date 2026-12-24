# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Model-agnostic Lean #70/#72 reasoning protection: blind 0..L-1 discovery & Bit-Plane SwiGLU FFN.

Zero hardcoded layer indices, zero model names, zero ``torch.linalg.*`` calls:
  1. ``discover_layer_reasoning_sensitivity_v80`` dynamically inspects all ``0..L-1`` layers of ANY
     HuggingFace causal LM or Chord hybrid model, combines Lean ``#70`` ``1 / margin^2``-weighted pruning
     loss with prose-vs-reasoning FP64 Grassmann subspace orthogonality, and solves the exact Lean ``#72``
     KKT per-layer budget allocation ``b_l*``.
  2. ``apply_bitplane_swiglu_ffn_v80`` applies zero-amputation Split-Nibble Bit-Plane SwiGLU
     (``W8 = 16*q_hi + q_lo``, ``100%`` neuron support, ``0`` deleted neurons) across ALL ``0..L-1`` FFN
     layers or any KKT-selected high-sensitivity subset (with exact rollback via context manager).
  3. ``build_kkt_protected_hybrid_view_v80`` builds a zero-copy pointer-shared view protecting any
     dynamically discovered ``protected_layers`` without assuming where reasoning sits.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.qwen25_7b_moe_transpile.bitplane_swiglu import (
    BitPlaneSwiGLUConfigV80,
    BitPlaneSwiGLULayerV80,
    compute_bitplane_swiglu_ledger_v80,
)
from chord_v80.reasoning_anatomy.causal_patching import PointerSharedHybridViewV80
from chord_v80.reasoning_anatomy.model_agnostic_kkt import (
    CausalFFNLayerRefV80,
    _is_hybrid_model_v80,
    _resolve_lm_head_and_vocab_v80,
    accumulate_layer_sensitivity_stats_gpu_v80,
    compute_chunked_top2_margins_v80,
    compute_layer_pruning_sensitivity_gpu_v80,
    compute_margin_weights_m70_v80,
    extract_causal_ffn_layers_v80,
    solve_kkt_layer_ffn_budget_m72_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.types import (
    HybridLayerRefV80,
    extract_hybrid_layers_v80,
    resolve_vocab_components_v80,
)

__all__ = [
    "CausalFFNLayerRefV80",
    "ModelAgnosticBitPlaneHandleV80",
    "accumulate_layer_sensitivity_stats_gpu_v80",
    "apply_bitplane_swiglu_ffn_v80",
    "build_kkt_protected_hybrid_view_v80",
    "compute_chunked_top2_margins_v80",
    "compute_layer_pruning_sensitivity_gpu_v80",
    "compute_margin_weights_m70_v80",
    "discover_layer_reasoning_sensitivity_v80",
    "extract_causal_ffn_layers_v80",
    "solve_kkt_layer_ffn_budget_m72_v80",
]


def _pack_token_batches_v80(
    sequences: Sequence[Sequence[int]],
    *,
    batch_size: int,
    pad_id: int,
    device: torch.device,
) -> list[tuple[Tensor, Tensor]]:
    if not sequences:
        raise ValueError("sequences must be non-empty")
    out: list[tuple[Tensor, Tensor]] = []
    bsz = max(1, int(batch_size))
    for b0 in range(0, len(sequences), bsz):
        chunk = [list(map(int, s)) for s in sequences[b0 : b0 + bsz]]
        max_l = max(len(s) for s in chunk)
        if max_l < 1:
            raise ValueError("All input token sequences must have length >= 1")
        ids_rows = [[pad_id] * (max_l - len(s)) + s for s in chunk]
        mask_rows = [[False] * (max_l - len(s)) + [True] * len(s) for s in chunk]
        out.append(
            (
                torch.tensor(ids_rows, device=device, dtype=torch.int64),
                torch.tensor(mask_rows, device=device, dtype=torch.bool),
            )
        )
    return out


@torch.no_grad()
def _forward_backbone_hidden_any_v80(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor,
    *,
    final_norm: nn.Module,
    max_seq_len: int,
    vocab_chunk_size: int,
) -> Tensor:
    """Run one forward pass on ANY hybrid or HF causal LM returning post-``final_norm`` hidden states ``[B, T, d]``."""
    if _is_hybrid_model_v80(model):
        dec = StatefulHybridDecoderV80(
            model,
            max_seq_len=max(max_seq_len, int(input_ids.shape[1]) + 8),
            vocab_chunk_size=vocab_chunk_size,
            use_cuda_graph=False,
        )
        p0 = next(model.parameters())
        cache = dec.allocate_cache(int(input_ids.shape[0]), device=input_ids.device, dtype=p0.dtype)
        return dec.prefill(input_ids, cache, attention_mask=attention_mask)

    captured: list[Tensor] = []

    def _fn_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        captured.append(out[0] if isinstance(out, tuple) else out)

    h = final_norm.register_forward_hook(_fn_hook)
    try:
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except TypeError:
            model(input_ids)
    finally:
        h.remove()
    if not captured:
        raise RuntimeError("final_norm forward hook did not fire during causal LM forward pass")
    return captured[-1]


@torch.no_grad()
def discover_layer_reasoning_sensitivity_v80(
    model: nn.Module,
    prose_sequences: Sequence[Sequence[int]],
    reasoning_sequences: Sequence[Sequence[int]],
    *,
    target_mean_keep_frac: float = 0.75,
    min_keep_frac: float = 0.50,
    max_keep_frac: float = 1.0,
    probe_prune_keep_frac: float = 0.6667,
    grassmann_k: int = 64,
    gamma_floor: float = 0.25,
    max_weight_ratio: float = 64.0,
    alpha_orth: float = 0.5,
    batch_size: int = 4,
    vocab_chunk_size: int = 16384,
    pad_token_id: int = 0,
    max_protected_layers: int | None = None,
    width_granularity: int = 1,
) -> dict[str, Any]:
    """Blindly discover ``0..L-1`` reasoning layers & solve Lean ``#72`` KKT budget (ZERO hardcoded indices)."""
    refs = extract_causal_ffn_layers_v80(model)
    n_l = len(refs)
    lm_head, vocab_size, final_norm = _resolve_lm_head_and_vocab_v80(model)
    dev = refs[0].gate_proj.weight.device
    prose_batches = _pack_token_batches_v80(prose_sequences, batch_size=batch_size, pad_id=pad_token_id, device=dev)
    reason_batches = _pack_token_batches_v80(
        reasoning_sequences, batch_size=batch_size, pad_id=pad_token_id, device=dev
    )
    max_seq = max(max(int(b[0].shape[1]) for b in prose_batches), max(int(b[0].shape[1]) for b in reason_batches)) + 8

    # Pass 1: Lean #70 1/margin^2 weights on reasoning tokens (ZERO [M, V] allocation!)
    reason_weights: list[Tensor] = []
    mean_gamma_vals: list[float] = []
    for ids_r, mask_r in reason_batches:
        h_post = _forward_backbone_hidden_any_v80(
            model, ids_r, mask_r, final_norm=final_norm, max_seq_len=max_seq, vocab_chunk_size=vocab_chunk_size
        )
        bsz_r, t_r, d_r = int(h_post.shape[0]), int(h_post.shape[1]), int(h_post.shape[2])
        gammas = compute_chunked_top2_margins_v80(
            lm_head, h_post.reshape(bsz_r * t_r, d_r), vocab_size=vocab_size, vocab_chunk_size=vocab_chunk_size
        ).reshape(bsz_r, t_r)
        reason_weights.append(
            compute_margin_weights_m70_v80(
                gammas, valid_mask=mask_r, gamma_floor=gamma_floor, max_weight_ratio=max_weight_ratio
            )
        )
        m_f = mask_r.to(dtype=torch.float64)
        mean_gamma_vals.append(float(((gammas * m_f).sum() / m_f.sum().clamp_min(1.0)).item()))

    # Pass 2: Stream FP64 [d, d] Grams & [d_ff] SwiGLU energies across ALL 0..L-1 layers
    g_prose = [torch.zeros((r.d_model, r.d_model), device=dev, dtype=torch.float64) for r in refs]
    g_reason = [torch.zeros((r.d_model, r.d_model), device=dev, dtype=torch.float64) for r in refs]
    e_prose = [torch.zeros((r.d_ff,), device=dev, dtype=torch.float64) for r in refs]
    e_reason = [torch.zeros((r.d_ff,), device=dev, dtype=torch.float64) for r in refs]
    state: dict[str, Any] = {"weights": None, "grams": g_prose, "energies": e_prose}

    def _make_pre_hook(idx: int, r_ref: CausalFFNLayerRefV80) -> Any:
        def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            accumulate_layer_sensitivity_stats_gpu_v80(
                inp[0],
                r_ref.gate_proj,
                r_ref.up_proj,
                state["weights"],
                state["grams"][idx],
                state["energies"][idx],
            )
        return _pre_hook

    hooks = [ref.mlp_module.register_forward_pre_hook(_make_pre_hook(li, ref)) for li, ref in enumerate(refs)]
    try:
        for ids_p, mask_p in prose_batches:
            state["weights"] = mask_p.to(dtype=torch.float64)
            _forward_backbone_hidden_any_v80(
                model, ids_p, mask_p, final_norm=final_norm, max_seq_len=max_seq, vocab_chunk_size=vocab_chunk_size
            )
        state["grams"], state["energies"] = g_reason, e_reason
        for (ids_r, mask_r), w_r in zip(reason_batches, reason_weights, strict=True):
            state["weights"] = w_r
            _forward_backbone_hidden_any_v80(
                model, ids_r, mask_r, final_norm=final_norm, max_seq_len=max_seq, vocab_chunk_size=vocab_chunk_size
            )
    finally:
        for h in hooks:
            h.remove()

    per_layer: list[dict[str, Any]] = []
    sens_list: list[float] = []
    costs_list: list[float] = []
    ffn_dims: list[int] = []
    for li, ref in enumerate(refs):
        met = compute_layer_pruning_sensitivity_gpu_v80(
            g_prose[li], g_reason[li], e_prose[li], e_reason[li], ref.down_proj.weight,
            keep_frac=probe_prune_keep_frac, grassmann_k=grassmann_k, alpha_orth=alpha_orth,
        )
        s_val = float(met["sensitivity_s"].item())
        sens_list.append(s_val)
        costs_list.append(float(3 * ref.d_model * ref.d_ff))
        ffn_dims.append(int(ref.d_ff))
        per_layer.append(
            {
                "layer_idx": li, "kind": ref.kind, "d_model": ref.d_model, "d_ff": ref.d_ff,
                "grassmann_overlap": round(float(met["grassmann_overlap"].item()), 6),
                "subspace_orthogonality": round(float(met["subspace_orthogonality"].item()), 6),
                "pruning_error_ratio": round(float(met["pruning_error_ratio"].item()), 6),
                "weighted_ffn_energy": float(met["weighted_ffn_energy"].item()),
                "combined_orth_pruning_risk": round(float(met["combined_orth_pruning_risk"].item()), 6),
                "sensitivity_s": s_val,
            }
        )
        g_prose[li] = torch.empty((0,), device=dev)
        g_reason[li] = torch.empty((0,), device=dev)

    kkt = solve_kkt_layer_ffn_budget_m72_v80(
        sens_list, costs_list, target_mean_keep_frac=target_mean_keep_frac,
        min_keep_frac=min_keep_frac, max_keep_frac=max_keep_frac,
        ffn_dims=ffn_dims, width_granularity=width_granularity,
    )
    ranked = list(kkt["ranked_layers_desc"])
    if max_protected_layers is not None:
        protected = sorted(ranked[: max(1, min(n_l, int(max_protected_layers)))])
    else:
        protected = list(kkt["protected_layers"])
    prot_set = set(protected)
    for li, row in enumerate(per_layer):
        row["kkt_keep_frac"] = float(kkt["keep_fracs"][li])
        row["kkt_ffn_dim"] = int(kkt["kkt_ffn_dims"][li])
        row["protected"] = li in prot_set

    return {
        "n_layers": n_l, "grassmann_k": int(min(grassmann_k, refs[0].d_model)),
        "alpha_orth": float(alpha_orth), "gamma_floor": float(gamma_floor),
        "mean_reasoning_margin_gamma": float(sum(mean_gamma_vals) / max(1, len(mean_gamma_vals))),
        "kkt_allocation": kkt, "ranked_layers_desc": ranked,
        "protected_layers": protected, "per_layer": per_layer,
    }


class ModelAgnosticBitPlaneHandleV80:
    """Context-managed handle for zero-amputation Bit-Plane SwiGLU (all ``0..L-1`` or KKT-selected layers)."""

    def __init__(
        self,
        *,
        cfg: BitPlaneSwiGLUConfigV80,
        layers: dict[int, BitPlaneSwiGLULayerV80],
        orig_mlps: dict[int, tuple[nn.Module, nn.Module, torch.device]],
        total_model_layers: int,
        max_bitplane_recon_err: float,
        ledger: Mapping[str, float],
        view_backup: tuple[PointerSharedHybridViewV80, tuple[HybridLayerRefV80, ...]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.layers = layers
        self._orig_mlps = orig_mlps
        self.total_model_layers = int(total_model_layers)
        self.max_bitplane_recon_err = float(max_bitplane_recon_err)
        self.ledger = dict(ledger)
        self._view_backup = view_backup
        self._restored = False

    @property
    def converted_layer_indices(self) -> list[int]:
        return sorted(self.layers.keys())

    def dispatch_counts(self) -> dict[str, int]:
        out = {"triton_batched": 0, "triton_prefill": 0, "pytorch": 0}
        for lyr in self.layers.values():
            cnt = lyr.dispatch_counts()
            for k in out:
                out[k] += cnt[k]
        return out

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_model_layers": self.total_model_layers,
            "converted_layers": len(self.layers),
            "converted_layer_indices": self.converted_layer_indices,
            "mode": "all_layers" if len(self.layers) == self.total_model_layers else "kkt_hybrid_subset",
            "rank_preserved_fraction": 1.0,
            "deleted_neurons": 0,
            "scheme": self.cfg.scheme,
            "selector": self.cfg.selector,
            "active_frac": float(self.cfg.active_frac),
            "group_size": int(self.cfg.group_size),
            "max_bitplane_recon_err": self.max_bitplane_recon_err,
            "dispatch_counts": self.dispatch_counts(),
            "ledger": dict(self.ledger),
        }

    def restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        fake = _is_fake_mode_active()
        if self._view_backup is not None:
            view_obj, orig_tuple = self._view_backup
            view_obj.hybrid_layers = orig_tuple
            self._view_backup = None
        for li, (lmod, omlp, orig_dev) in self._orig_mlps.items():
            if lmod is not None:
                lmod.mlp = nn.Identity()
            self.layers.pop(li, None)
            if not fake and orig_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            omlp.to(device=orig_dev)
            if lmod is not None:
                lmod.mlp = omlp
        self._orig_mlps.clear()
        if not fake:
            gc.collect()

    def __enter__(self) -> ModelAgnosticBitPlaneHandleV80:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.restore()


@torch.no_grad()
def apply_bitplane_swiglu_ffn_v80(
    model: nn.Module,
    *,
    cfg: BitPlaneSwiGLUConfigV80 | None = None,
    layer_indices: Sequence[int] | None = None,
) -> ModelAgnosticBitPlaneHandleV80:
    """Apply zero-amputation ``W8 = 16*q_hi + q_lo`` Bit-Plane SwiGLU to ALL ``0..L-1`` or KKT-selected FFN layers."""
    c = cfg if cfg is not None else BitPlaneSwiGLUConfigV80(scheme="full_int8", active_frac=0.50)
    c.validate()
    refs = extract_causal_ffn_layers_v80(model)
    n_tot = len(refs)
    if layer_indices is None:
        target_set = set(range(n_tot))
    else:
        target_set = {int(i) for i in layer_indices}
        bad = sorted(i for i in target_set if i < 0 or i >= n_tot)
        if bad or not target_set:
            raise ValueError(f"Invalid layer_indices={sorted(target_set)} for {n_tot}-layer model")

    fake = _is_fake_mode_active()
    seen_ptrs: set[int] = set()
    tot_params = 0
    for p in model.parameters():
        ptr = 0 if fake else p.data_ptr()
        if fake or ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            tot_params += int(p.numel())

    selected_refs = [r for r in refs if r.layer_idx in target_set]
    conv_mlp_params = sum(3 * r.d_model * r.d_ff for r in selected_refs)
    non_conv_params = max(0, tot_params - conv_mlp_params)
    is_view = isinstance(model, PointerSharedHybridViewV80)
    view_backup = (model, tuple(model.hybrid_layers)) if is_view else None

    layers: dict[int, BitPlaneSwiGLULayerV80] = {}
    orig_mlps: dict[int, tuple[Any, nn.Module, torch.device]] = {}
    max_recon = 0.0
    try:
        for ref in selected_refs:
            mlp = ref.mlp_module
            orig_dev = ref.gate_proj.weight.device
            bp = BitPlaneSwiGLULayerV80(
                ref.gate_proj.weight.detach(), ref.up_proj.weight.detach(), ref.down_proj.weight.detach(), cfg=c
            )
            max_recon = max(max_recon, bp.max_bitplane_recon_err)
            if c.restore_backup_device == "cpu" and not fake and not is_view:
                mlp.to(device="cpu")
            if not is_view:
                ref.layer_module.mlp = bp
            layers[ref.layer_idx] = bp
            orig_mlps[ref.layer_idx] = (None if is_view else ref.layer_module, mlp, orig_dev)
        if is_view:
            model.hybrid_layers = tuple(
                HybridLayerRefV80(
                    layer_idx=hl.layer_idx, macro_idx=hl.macro_idx, kind=hl.kind,
                    module=hl.module, input_norm=hl.input_norm, mixer=hl.mixer,
                    post_attn_norm=hl.post_attn_norm,
                    mlp=layers[hl.layer_idx] if hl.layer_idx in layers else hl.mlp,
                )
                for hl in model.hybrid_layers
            )
    except Exception:
        if view_backup is not None:
            view_backup[0].hybrid_layers = view_backup[1]
        for lmod, omlp, orig_dev in orig_mlps.values():
            omlp.to(device=orig_dev)
            if lmod is not None:
                lmod.mlp = omlp
        raise

    d_m_eff = selected_refs[0].d_model
    d_ff_eff = max(1, int(round(sum(r.d_ff for r in selected_refs) / len(selected_refs))))
    ledger = compute_bitplane_swiglu_ledger_v80(
        num_layers=len(selected_refs), d_model=d_m_eff, d_ff=d_ff_eff,
        non_swiglu_params=non_conv_params, active_frac=c.active_frac,
    )
    return ModelAgnosticBitPlaneHandleV80(
        cfg=c, layers=layers, orig_mlps=orig_mlps, total_model_layers=n_tot,
        max_bitplane_recon_err=max_recon, ledger=ledger, view_backup=view_backup,
    )


def build_kkt_protected_hybrid_view_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    protected_layers: Sequence[int],
    *,
    arm_name: str = "S_KKT_Protected",
) -> PointerSharedHybridViewV80:
    """Zero-copy pointer-shared view protecting any dynamically discovered ``protected_layers`` (0 hardcoded bands!)."""
    t_layers = extract_hybrid_layers_v80(teacher_model)
    s_layers = extract_hybrid_layers_v80(student_model)
    if len(t_layers) != len(s_layers):
        raise ValueError(f"Teacher layers ({len(t_layers)}) != Student layers ({len(s_layers)})")
    n_l = len(t_layers)
    prot_set = {int(i) for i in protected_layers}
    bad = sorted(i for i in prot_set if i < 0 or i >= n_l)
    if bad:
        raise ValueError(f"protected_layers contains out-of-range indices {bad} for {n_l}-layer model")
    s_emb, s_fn, s_head, _, _ = resolve_vocab_components_v80(student_model)
    composed = tuple(
        HybridLayerRefV80(
            layer_idx=tl.layer_idx, macro_idx=tl.macro_idx, kind=tl.kind,
            module=sl.module, input_norm=sl.input_norm, mixer=sl.mixer,
            post_attn_norm=tl.post_attn_norm if tl.layer_idx in prot_set else sl.post_attn_norm,
            mlp=tl.mlp if tl.layer_idx in prot_set else sl.mlp,
        )
        for tl, sl in zip(t_layers, s_layers, strict=True)
    )
    return PointerSharedHybridViewV80(
        embed_tokens=s_emb, final_norm=s_fn, lm_head=s_head, hybrid_layers=composed, arm_name=arm_name
    )
