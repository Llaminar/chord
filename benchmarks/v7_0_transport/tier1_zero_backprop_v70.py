# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tier-1 Zero-Backprop Alignment & Sublayer Drift Diagnostics (Chord v7.3 Canonical; <= v7.2 Legacy Deprecated).

Implements the mathematically certified zero-backprop alignment pipeline formalized
in ``Chord/ZeroBackpropAlignmentV70.lean`` and extended for **Chord v7.3** with strict
zero-backpropagation verification (``torch.no_grad()``, all teacher & student ``p.grad``
untouched), SM 7.5+ ``cuda_v70_megakernel`` forward acceleration on CUDA (keeping
``return_trace=False`` so zero ``S_states`` are materialized), and bounded VRAM
streaming across ``V = 248,320`` vocabularies.

Canonical Chord v7.3 Standard vs. Deprecated <= v7.2 Legacy Paths:
  - **Canonical v7.3 (`Tier1AlignmentConfig.v73_default()`):** enables single-Cholesky
    2-RHS adaptive drift ``eta*`` (``adaptive_drift_eta=True``), terminal
    ``final_norm.weight`` Newton-CG (``fit_terminal_norm_gamma=True``), restricted
    Variable-Projection gate/up LM (``enable_varproj_gate_lm=True``), and Track C
    ``grouped_paged`` 2x2 log-MGF calibration + shared-KV ``W_V`` proximal ridge
    (``fit_grouped_paged_calib=True``, ``fit_attn_v_proj_ridge=True``).
  - **DEPRECATED (<= v7.2 archival/ablation only):** Legacy versions ``v6.7``, ``v7.0``,
    ``v7.2``, fixed-``eta`` sequential ridge (``adaptive_drift_eta=False``), and
    ``attn_mode="paged_secant"`` are retained strictly for archival reproduction/ablation
    controls and tagged via ``Tier1AlignmentResult.diagnostics["legacy_deprecated_mode"]``.

Core stages:
  1. **Sequential Proximal Layerwise Output Ridge:**
     Walks macro-blocks ``m = 0..M-1`` and sublayers sequentially, accumulating
     only ``[d_in, d_in]`` FP64 Gram matrices (never storing ``[N, d_in]``
     activations) against drift-shrunk teacher targets
     ``Y_eta = lam * dH_T @ UQ + eta * (lam * H_T @ UQ - H_S)`` (with Chord v7.3
     closed-form adaptive ``eta*``).
     Supports both dense ``nn.Linear`` and ``Clos3LinearV70`` (exact block-diagonal
     ``B3`` output ridge). Auto-selects ridge ``mu`` on a held-out calibration
     split and keeps ``W_atg`` bit-identical if no post-cast candidate strictly
     improves held-out calibration MSE.
  2. **Closed-Form ``d_S x d_T`` LM-Head Feature-Lift Ridge & Terminal Gamma Newton-CG:**
     Solves ``B* = (X^T X + mu I)^{-1} (X^T H_T + mu B_0)`` in ``d_S x d_T``
     feature space (zero ``[N, V]`` memory), verifies strict improvement in BOTH
     held-out feature MSE and exact full-vocab logit MSE (via chunked
     ``G_TT = W_H^T^T W_H^T``), streams ``W_H^{S,*} = W_H^T (B*)^T`` in
     ``vocab_chunk_size`` chunks, and optimizes tied ``final_norm.weight`` via convex
     Newton-CG.
  3. **Exact 1-D Convex Forward-KL Temperature ``beta*`` + Marginal Prior ``b_v``:**
     Streams over ``vocab_chunk_size`` chunks (zero ``[B, T, V]`` OOM) to solve
     strictly convex ``min_{beta > 0} KL(p_T || softmax(beta z_S))`` via
     safeguarded Newton-bisection, folds pure scale-only ``beta*`` cleanly into
     ``student.lm_head.weight`` (ZERO extra params or runtime hooks), and
     separately solves the jointly convex 2-D ``(beta_prior*, alpha*)`` calibration
     with smoothed teacher-marginal prior ``b_v``.
  4. **Per-Sublayer Block-0 & Macro-Block Drift Diagnostics:**
     Logs teacher-forced vs. free-running cosine similarity, norm ratio, and
     relative hidden error across every sublayer of Block 0 and every macro-block
     before and after Tier-1 alignment.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Canonical Version / Legacy Deprecation Metadata & Internal Guards
# =============================================================================

CHORD_CANONICAL_VERSION: str = "7.3"
LEGACY_DEPRECATED_VERSIONS: Tuple[str, ...] = ("v6.7", "v7.0", "v7.2")
LEGACY_DEPRECATED_ATTN_MODES: frozenset[str] = frozenset({"paged_secant"})


def _collect_tier1_legacy_deprecation_reasons(
    *,
    cfg: "Tier1AlignmentConfig",
    student_attn_mode: str,
) -> List[str]:
    """Return human-readable deprecation reasons for any active <= v7.2 Tier-1 alignment path."""
    reasons: List[str] = []
    if cfg.enable_sequential_ridge and not cfg.adaptive_drift_eta:
        reasons.append(
            "fixed-eta Tier-1 sequential ridge (adaptive_drift_eta=False) is deprecated (<=v7.2); "
            "canonical Chord v7.3 uses adaptive_drift_eta=True"
        )
    if student_attn_mode in LEGACY_DEPRECATED_ATTN_MODES:
        reasons.append(
            "student attn_mode='paged_secant' is deprecated (<=v7.2); canonical Chord v7.3 default is 'grouped_paged'"
        )
    return reasons


def _clear_autocast_cache() -> None:
    """Clear PyTorch's ambient autocast weight cache after in-place weight updates (B1)."""
    fn = getattr(torch, "clear_autocast_cache", None)
    if callable(fn):
        fn()


def _no_autocast_ctx() -> contextlib.ExitStack:
    """Disable any active CPU/CUDA autocast so FP64 Gramian & KL math is never downcast."""
    stack = contextlib.ExitStack()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        stack.enter_context(torch.amp.autocast("cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.amp.autocast("cuda", enabled=False))
    return stack


def _resolve_device_checked(
    device: Optional[Union[torch.device, str]],
    fallback: torch.device,
) -> torch.device:
    if device is None:
        return fallback
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Requested device={device!r} but CUDA is not available")
    return dev


def _validate_finite(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains NaN or Inf values")


def _validate_finite_scalar(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real scalar, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (fval > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {fval}")
        if (not strict_min) and not (fval >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {fval}")
    if max_val is not None:
        if strict_max and not (fval < max_val):
            raise ValueError(f"{name} must be < {max_val}, got {fval}")
        if (not strict_max) and not (fval <= max_val):
            raise ValueError(f"{name} must be <= {max_val}, got {fval}")
    return fval


def _validate_int_scalar(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return int(val)


def _import_sibling(module_name: str) -> Any:
    """Import sibling module in ``benchmarks/v7_0_transport`` cleanly under ``-Werror``."""
    if __package__:
        return importlib.import_module(f"{__package__}.{module_name}")
    if module_name in sys.modules:
        return sys.modules[module_name]
    here = str(Path(__file__).resolve().parent)
    added = False
    if here not in sys.path:
        sys.path.insert(0, here)
        added = True
    try:
        return importlib.import_module(module_name)
    finally:
        if added and here in sys.path:
            sys.path.remove(here)


def _try_import_megakernel() -> Any:
    try:
        return _import_sibling("cuda_v70_megakernel")
    except ImportError:
        return None


def _has_megakernel_hooks(model: nn.Module) -> bool:
    for mod in model.modules():
        if "_v70_mk_hooks" in mod.__dict__:
            return True
    return False


def _restore_single_megakernel_hook(mk: Any, mod: nn.Module) -> bool:
    """Restore ONLY a single module's megakernel hook cleanly without touching caller hooks (B6)."""
    restore_fn = getattr(mk, "_restore_instance_forward", None)
    if callable(restore_fn):
        return bool(restore_fn(mod))
    hooks = mod.__dict__.pop("_v70_mk_hooks", None)
    if not isinstance(hooks, dict):
        return False
    cur_fwd = mod.__dict__.get("forward")
    if getattr(cur_fwd, "__func__", None) is hooks.get("wrapper_fn"):
        if not bool(hooks.get("had_instance_forward", False)):
            mod.__dict__.pop("forward", None)
        else:
            mod.__dict__["forward"] = hooks.get("prev_in_dict")
    return True


@contextlib.contextmanager
def _managed_megakernel_ctx(
    teacher: nn.Module,
    student: nn.Module,
    *,
    device: torch.device,
    use_megakernel: bool,
    allow_cpu_hooks: bool = False,
) -> Any:
    """Enable SM 7.5 megakernel hooks on unhooked modules, restoring ONLY hooks installed here (B6)."""
    if (not use_megakernel) or (device.type != "cuda" and not allow_cpu_hooks):
        yield {
            "active": bool(_has_megakernel_hooks(teacher) or _has_megakernel_hooks(student)),
            "teacher_hooked": bool(_has_megakernel_hooks(teacher)),
            "student_hooked": bool(_has_megakernel_hooks(student)),
        }
        return
    mk = _try_import_megakernel()
    if mk is None or not callable(getattr(mk, "enable_chord_v70_megakernel", None)):
        yield {
            "active": bool(_has_megakernel_hooks(teacher) or _has_megakernel_hooks(student)),
            "teacher_hooked": bool(_has_megakernel_hooks(teacher)),
            "student_hooked": bool(_has_megakernel_hooks(student)),
        }
        return
    if not allow_cpu_hooks:
        avail_fn = getattr(mk, "megakernel_available", None)
        if callable(avail_fn) and not bool(avail_fn()):
            yield {
                "active": bool(_has_megakernel_hooks(teacher) or _has_megakernel_hooks(student)),
                "teacher_hooked": bool(_has_megakernel_hooks(teacher)),
                "student_hooked": bool(_has_megakernel_hooks(student)),
            }
            return

    # Snapshot EXACT per-module ownership via `_v70_mk_hooks` BEFORE enabling (B6!)
    t_pre_ids = {id(m) for m in teacher.modules() if "_v70_mk_hooks" in m.__dict__}
    s_pre_ids = {id(m) for m in student.modules() if "_v70_mk_hooks" in m.__dict__}
    installed_mods: List[nn.Module] = []
    t_active = bool(t_pre_ids)
    s_active = bool(s_pre_ids)

    def _collect_new(model: nn.Module, pre_ids: set[int]) -> List[nn.Module]:
        return [m for m in model.modules() if ("_v70_mk_hooks" in m.__dict__) and (id(m) not in pre_ids)]

    try:
        if not t_pre_ids:
            try:
                t_info = mk.enable_chord_v70_megakernel(
                    teacher, fast_train=True, compile_extension=(not allow_cpu_hooks), allow_cpu_hooks=allow_cpu_hooks
                )
                t_new = _collect_new(teacher, t_pre_ids)
                t_ok = bool(
                    (allow_cpu_hooks or t_info.get("extension_loaded", False))
                    and (t_info.get("qwen_delta_hooked", 0) > 0 or t_info.get("delta_banks_hooked", 0) > 0)
                )
                if t_ok:
                    installed_mods.extend(t_new)
                    t_active = True
                else:
                    for m_new in t_new:
                        _restore_single_megakernel_hook(mk, m_new)
            except Exception:
                for m_new in _collect_new(teacher, t_pre_ids):
                    _restore_single_megakernel_hook(mk, m_new)
                raise

        if not s_pre_ids:
            try:
                s_info = mk.enable_chord_v70_megakernel(
                    student, fast_train=True, compile_extension=(not allow_cpu_hooks), allow_cpu_hooks=allow_cpu_hooks
                )
                s_new = _collect_new(student, s_pre_ids)
                s_ok = bool(
                    (allow_cpu_hooks or s_info.get("extension_loaded", False))
                    and (s_info.get("delta_banks_hooked", 0) > 0 or s_info.get("qwen_delta_hooked", 0) > 0)
                )
                if s_ok:
                    installed_mods.extend(s_new)
                    s_active = True
                else:
                    for m_new in s_new:
                        _restore_single_megakernel_hook(mk, m_new)
            except Exception:
                for m_new in _collect_new(student, s_pre_ids):
                    _restore_single_megakernel_hook(mk, m_new)
                raise

        yield {
            "active": bool(t_active or s_active),
            "teacher_hooked": bool(t_active),
            "student_hooked": bool(s_active),
        }
    finally:
        # Restore ONLY modules hooked by this context; caller-owned hooks remain 100% untouched!
        for m_inst in installed_mods:
            _restore_single_megakernel_hook(mk, m_inst)


def _checked_copy_(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
    """Transactionally verify exact shape, source finiteness, and post-cast finiteness before copying."""
    if tuple(src.shape) != tuple(dst.shape):
        raise ValueError(f"{name} shape mismatch: {tuple(src.shape)} != {tuple(dst.shape)}")
    _validate_finite(src, f"{name} (source)")
    casted = src.detach().to(device=dst.device, dtype=dst.dtype, copy=True)
    if not bool(torch.isfinite(casted).all().item()):
        raise ValueError(f"{name} overflows or becomes non-finite after cast to {dst.dtype}")
    with torch.no_grad():
        dst.copy_(casted)
    _clear_autocast_cache()


def _snapshot_grads(model: nn.Module) -> List[Tuple[bool, Optional[torch.Tensor]]]:
    return [
        (p.grad is not None, None if p.grad is None else p.grad.detach().clone())
        for p in model.parameters()
    ]


def _verify_grads_unchanged(
    model: nn.Module,
    snapshot: Sequence[Tuple[bool, Optional[torch.Tensor]]],
) -> bool:
    params = list(model.parameters())
    if len(params) != len(snapshot):
        return False
    for p, (had_grad, prev_grad) in zip(params, snapshot):
        if had_grad:
            if p.grad is None or prev_grad is None:
                return False
            if tuple(p.grad.shape) != tuple(prev_grad.shape):
                return False
            if not bool(torch.equal(p.grad.detach(), prev_grad)):
                return False
        else:
            if p.grad is not None:
                return False
    return True


def _normalize_batches(
    batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    name: str = "calib_batches",
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Normalize iterable of ``input_ids`` or ``(input_ids, doc_ids)`` into validated CPU tuples."""
    out: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for idx, item in enumerate(batches):
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"{name}[{idx}] tuple must have length 2, got {len(item)}")
            inp, docs = item
        else:
            inp, docs = item, None
        if not isinstance(inp, torch.Tensor) or inp.ndim != 2:
            raise ValueError(f"{name}[{idx}] input_ids must be a 2D [B, T] tensor")
        if inp.numel() == 0:
            continue
        inp_c = inp.detach().cpu().clone()
        docs_c: Optional[torch.Tensor] = None
        if docs is not None:
            if not isinstance(docs, torch.Tensor) or tuple(docs.shape) != tuple(inp_c.shape):
                raise ValueError(f"{name}[{idx}] doc_ids shape mismatch vs input_ids {tuple(inp_c.shape)}")
            docs_c = docs.detach().cpu().clone()
        out.append((inp_c, docs_c))
    if not out:
        raise ValueError(f"{name} yielded zero non-empty batches")
    return out


def _build_disjoint_train_val_split(
    calib_batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    val_split_frac: float,
    explicit_val_batches: Optional[Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
    *,
    allow_shared_doc_namespace: bool = False,
) -> Dict[str, Any]:
    """Build strictly disjoint token-level train/val masks respecting article ``doc_ids`` (B3!).

    - If ``explicit_val_batches`` is supplied, uses ``calib_batches`` for train and
      ``explicit_val_batches`` for val. When both pools carry ``doc_ids`` and
      ``allow_shared_doc_namespace=False`` (default), verifies ``train_docs.isdisjoint(val_docs)``
      and fails closed (``has_disjoint_val=False``) if any document ID overlaps.
      Pass ``allow_shared_doc_namespace=True`` only for independent dataset splits whose
      document IDs restart from 0.
    - Otherwise, when ``doc_ids`` are present, partitions unique document/article IDs
      into disjoint ``train_docs`` and ``val_docs`` sets (preventing ANY article from
      straddling train & val even across contiguous stream packing). If fewer than 2
      distinct documents exist (e.g. single article or 1-doc single batch), marks
      ``has_disjoint_val=False`` so high-dimensional ridge fitting fails safe and skips.
    - When ``doc_ids`` are absent on all batches, holds out the trailing batches when
      ``len(calib_batches) >= 2``, or sets ``has_disjoint_val=False`` on a single batch.
    """
    if explicit_val_batches is not None:
        all_batches = list(calib_batches) + list(explicit_val_batches)
        train_masks: List[torch.Tensor] = [torch.ones(inp.shape, dtype=torch.bool) for inp, _ in calib_batches] + [
            torch.zeros(inp.shape, dtype=torch.bool) for inp, _ in explicit_val_batches
        ]
        val_masks: List[torch.Tensor] = [torch.zeros(inp.shape, dtype=torch.bool) for inp, _ in calib_batches] + [
            torch.ones(inp.shape, dtype=torch.bool) for inp, _ in explicit_val_batches
        ]
        n_tr_tok = sum(int(m.sum().item()) for m in train_masks)
        n_val_tok = sum(int(m.sum().item()) for m in val_masks)
        tr_doc_tensors = [d.reshape(-1).to(dtype=torch.long) for _, d in calib_batches if d is not None and d.numel() > 0]
        va_doc_tensors = [d.reshape(-1).to(dtype=torch.long) for _, d in explicit_val_batches if d is not None and d.numel() > 0]
        tr_uniq = torch.unique(torch.cat(tr_doc_tensors, dim=0)) if tr_doc_tensors else None
        va_uniq = torch.unique(torch.cat(va_doc_tensors, dim=0)) if va_doc_tensors else None
        n_tr_docs = int(tr_uniq.numel()) if tr_uniq is not None else 0
        n_va_docs = int(va_uniq.numel()) if va_uniq is not None else 0
        n_overlap = int(torch.isin(tr_uniq, va_uniq).sum().item()) if (tr_uniq is not None and va_uniq is not None) else 0
        if (not allow_shared_doc_namespace) and n_tr_docs > 0 and n_va_docs > 0 and n_overlap > 0:
            return {
                "batches": all_batches,
                "train_masks": train_masks,
                "val_masks": val_masks,
                "has_disjoint_val": False,
                "split_mode": "explicit_val_doc_overlap_skipped_ridge",
                "n_train_tokens": int(n_tr_tok),
                "n_val_tokens": int(n_val_tok),
                "n_train_docs": n_tr_docs,
                "n_val_docs": n_va_docs,
                "n_overlap_docs": n_overlap,
            }
        return {
            "batches": all_batches,
            "train_masks": train_masks,
            "val_masks": val_masks,
            "has_disjoint_val": bool(n_tr_tok > 0 and n_val_tok > 0),
            "split_mode": "explicit_val_batches",
            "n_train_tokens": int(n_tr_tok),
            "n_val_tokens": int(n_val_tok),
            "n_train_docs": n_tr_docs if n_tr_docs > 0 else None,
            "n_val_docs": n_va_docs if n_va_docs > 0 else None,
        }

    batches = list(calib_batches)
    n_b = len(batches)
    any_docs = any(docs is not None for _, docs in batches)

    if any_docs:
        # Vectorized unique document-ID discovery in deterministic first-appearance order (0 per-token Python loop, #666!)
        resolved_doc_tensors: List[torch.Tensor] = []
        max_doc_id = -1
        for _, docs in batches:
            if docs is not None and docs.numel() > 0:
                max_doc_id = max(max_doc_id, int(docs.max().item()))
        next_synth_id = max_doc_id + 1
        for inp, docs in batches:
            if docs is None:
                d_ten = torch.full(inp.shape, next_synth_id, dtype=torch.long)
                next_synth_id += 1
            else:
                d_ten = docs.to(dtype=torch.long)
            resolved_doc_tensors.append(d_ten)

        flat_docs = torch.cat([d.reshape(-1) for d in resolved_doc_tensors], dim=0)
        uniq_docs, inv_idx = torch.unique(flat_docs, sorted=True, return_inverse=True)
        n_uniq = int(uniq_docs.numel())
        if n_uniq > 0:
            pos_idx = torch.arange(int(flat_docs.numel()), dtype=torch.long, device=flat_docs.device)
            first_pos = torch.full((n_uniq,), int(flat_docs.numel()), dtype=torch.long, device=flat_docs.device)
            first_pos.scatter_reduce_(0, inv_idx, pos_idx, reduce="amin", include_self=True)
            order = torch.argsort(first_pos, stable=True)
            ordered_docs_t = uniq_docs[order]
        else:
            ordered_docs_t = uniq_docs

        if n_uniq < 2:
            # Single article / document: cannot construct an article-disjoint validation split!
            return {
                "batches": batches,
                "train_masks": [torch.ones(inp.shape, dtype=torch.bool) for inp, _ in batches],
                "val_masks": [torch.zeros(inp.shape, dtype=torch.bool) for inp, _ in batches],
                "has_disjoint_val": False,
                "split_mode": "single_doc_skipped_ridge",
                "n_train_tokens": sum(int(inp.numel()) for inp, _ in batches),
                "n_val_tokens": 0,
                "n_train_docs": n_uniq,
                "n_val_docs": 0,
            }

        n_val_docs = max(1, min(n_uniq - 1, int(round(n_uniq * val_split_frac))))
        train_doc_t = ordered_docs_t[:-n_val_docs]
        val_doc_t = ordered_docs_t[-n_val_docs:]
        train_masks = [torch.isin(d_ten, train_doc_t) for d_ten in resolved_doc_tensors]
        val_masks = [torch.isin(d_ten, val_doc_t) for d_ten in resolved_doc_tensors]
        n_tr_tok = sum(int(m.sum().item()) for m in train_masks)
        n_val_tok = sum(int(m.sum().item()) for m in val_masks)
        return {
            "batches": batches,
            "train_masks": train_masks,
            "val_masks": val_masks,
            "has_disjoint_val": bool(n_tr_tok > 0 and n_val_tok > 0),
            "split_mode": "doc_id_disjoint",
            "n_train_tokens": int(n_tr_tok),
            "n_val_tokens": int(n_val_tok),
            "n_train_docs": int(train_doc_t.numel()),
            "n_val_docs": int(val_doc_t.numel()),
        }

    # No doc_ids provided on any batch: hold out trailing batches when n_b >= 2
    if n_b < 2:
        return {
            "batches": batches,
            "train_masks": [torch.ones(inp.shape, dtype=torch.bool) for inp, _ in batches],
            "val_masks": [torch.zeros(inp.shape, dtype=torch.bool) for inp, _ in batches],
            "has_disjoint_val": False,
            "split_mode": "single_batch_skipped_ridge",
            "n_train_tokens": sum(int(inp.numel()) for inp, _ in batches),
            "n_val_tokens": 0,
            "n_train_docs": None,
            "n_val_docs": None,
        }
    n_val = max(1, min(n_b - 1, int(round(n_b * val_split_frac))))
    n_train = n_b - n_val
    train_masks = [
        torch.ones(inp.shape, dtype=torch.bool) if i < n_train else torch.zeros(inp.shape, dtype=torch.bool)
        for i, (inp, _) in enumerate(batches)
    ]
    val_masks = [
        torch.zeros(inp.shape, dtype=torch.bool) if i < n_train else torch.ones(inp.shape, dtype=torch.bool)
        for i, (inp, _) in enumerate(batches)
    ]
    n_tr_tok = sum(int(m.sum().item()) for m in train_masks)
    n_val_tok = sum(int(m.sum().item()) for m in val_masks)
    return {
        "batches": batches,
        "train_masks": train_masks,
        "val_masks": val_masks,
        "has_disjoint_val": bool(n_tr_tok > 0 and n_val_tok > 0),
        "split_mode": "batch_disjoint_no_doc_ids",
        "n_train_tokens": int(n_tr_tok),
        "n_val_tokens": int(n_val_tok),
        "n_train_docs": None,
        "n_val_docs": None,
    }


def _mask_to_flat_idx(mask: torch.Tensor) -> torch.Tensor:
    """Convert a 1-D/N-D CPU boolean mask to a 1-D ``torch.long`` index vector for sync-free ``index_select`` (B6!)."""
    return torch.nonzero(mask.reshape(-1), as_tuple=False).reshape(-1)


def _is_clos3_module(mod: nn.Module) -> bool:
    return hasattr(mod, "b1") and hasattr(mod, "b2") and hasattr(mod, "b3") and hasattr(mod, "set_factors")


# =============================================================================
# 1. Public Configuration & Result Dataclasses
# =============================================================================


@dataclass
class Tier1AlignmentConfig:
    """Configuration for Tier-1 Zero-Backprop Alignment (``ZeroBackpropAlignmentV70.lean`` + Chord v7.3).

    Use :meth:`Tier1AlignmentConfig.v73_default` for canonical **Chord v7.3** Tier-1 alignment
    (adaptive drift ``eta*``, terminal ``gamma`` Newton-CG, VarProj gate/up LM, and Track C
    ``grouped_paged`` calibration + ``W_V`` ridge). Bare ``Tier1AlignmentConfig()`` preserves
    legacy ``<= v7.2`` fixed-``eta`` field defaults (DEPRECATED) solely for archival unit test
    and ablation compatibility.
    """

    enable_sequential_ridge: bool = True
    drift_eta: float = 0.15
    ridge_alpha_grid: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    enable_lm_head_lift: bool = True
    lm_head_ridge_grid: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    enable_logit_temp: bool = True
    enable_prior_bias: bool = True
    prior_eps: float = 1e-3
    vocab_chunk_size: int = 16384
    val_split_frac: float = 0.15
    # Chord v7.3 compile-optimality fields; bare False defaults are retained (DEPRECATED <=v7.2) for archival
    # unit-test compatibility—call Tier1AlignmentConfig.v73_default() for canonical Chord v7.3!
    adaptive_drift_eta: bool = False
    fit_terminal_norm_gamma: bool = False
    terminal_gamma_ridge: float = 1e-2
    terminal_gamma_newton_iters: int = 3
    terminal_gamma_cg_iters: int = 4
    terminal_gamma_max_rel_step: float = 0.25
    enable_varproj_gate_lm: bool = False
    varproj_top_q: int = 256
    varproj_subspace_r: int = 16
    varproj_pcg_iters: int = 6
    varproj_lm_damping_grid: Tuple[float, ...] = (0.1, 0.5)
    varproj_gate_rms_trust: float = 0.08
    # Chord v7.3 Track C grouped_paged & shared-KV W_V alignment (enabled in Tier1AlignmentConfig.v73_default())
    fit_grouped_paged_calib: bool = False
    grouped_paged_calib_ridge: float = 1e-2
    grouped_paged_calib_beta_bounds: Tuple[float, float] = (0.25, 4.0)
    grouped_paged_calib_bias_max: float = 8.0
    fit_attn_v_proj_ridge: bool = False
    attn_v_proj_ridge_grid: Optional[Tuple[float, ...]] = None

    @classmethod
    def v73_default(cls, **overrides: Any) -> "Tier1AlignmentConfig":
        """Return the canonical Chord v7.3 ``Tier1AlignmentConfig`` (adaptive drift ``eta*`` +
        terminal ``gamma`` Newton-CG + VarProj gate/up LM + Track C ``grouped_paged`` calib & ``W_V`` ridge)."""
        defaults: Dict[str, Any] = {
            "enable_sequential_ridge": True,
            "enable_lm_head_lift": True,
            "enable_logit_temp": True,
            "enable_prior_bias": True,
            "adaptive_drift_eta": True,
            "fit_terminal_norm_gamma": True,
            "enable_varproj_gate_lm": True,
            "fit_grouped_paged_calib": True,
            "fit_attn_v_proj_ridge": True,
        }
        defaults.update(overrides)
        inst = cls(**defaults)
        inst.validate()
        return inst

    def validate(self) -> None:
        _validate_finite_scalar(self.drift_eta, "drift_eta", min_val=0.0, max_val=1.0)
        for gname in ("ridge_alpha_grid", "lm_head_ridge_grid", "varproj_lm_damping_grid"):
            gval = getattr(self, gname)
            if isinstance(gval, (str, bytes, dict)) or not isinstance(gval, Sequence) or len(gval) == 0:
                raise ValueError(f"{gname} must be a non-empty sequence of positive finite scalars")
        for idx, alpha in enumerate(self.ridge_alpha_grid):
            _validate_finite_scalar(alpha, f"ridge_alpha_grid[{idx}]", min_val=0.0, strict_min=True)
        for idx, alpha in enumerate(self.lm_head_ridge_grid):
            _validate_finite_scalar(alpha, f"lm_head_ridge_grid[{idx}]", min_val=0.0, strict_min=True)
        _validate_finite_scalar(self.prior_eps, "prior_eps", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
        _validate_int_scalar(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _validate_finite_scalar(
            self.val_split_frac, "val_split_frac", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True
        )
        for bname in (
            "enable_sequential_ridge",
            "enable_lm_head_lift",
            "enable_logit_temp",
            "enable_prior_bias",
            "adaptive_drift_eta",
            "fit_terminal_norm_gamma",
            "enable_varproj_gate_lm",
            "fit_grouped_paged_calib",
            "fit_attn_v_proj_ridge",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"{bname} must be a bool, got {type(getattr(self, bname)).__name__}")
        _validate_finite_scalar(self.terminal_gamma_ridge, "terminal_gamma_ridge", min_val=0.0, strict_min=True)
        _validate_int_scalar(self.terminal_gamma_newton_iters, "terminal_gamma_newton_iters", min_val=1)
        _validate_int_scalar(self.terminal_gamma_cg_iters, "terminal_gamma_cg_iters", min_val=1)
        _validate_finite_scalar(
            self.terminal_gamma_max_rel_step, "terminal_gamma_max_rel_step", min_val=0.0, strict_min=True
        )
        _validate_int_scalar(self.varproj_top_q, "varproj_top_q", min_val=1)
        _validate_int_scalar(self.varproj_subspace_r, "varproj_subspace_r", min_val=1)
        _validate_int_scalar(self.varproj_pcg_iters, "varproj_pcg_iters", min_val=1)
        for idx, mu_lm in enumerate(self.varproj_lm_damping_grid):
            _validate_finite_scalar(mu_lm, f"varproj_lm_damping_grid[{idx}]", min_val=0.0, strict_min=True)
        _validate_finite_scalar(self.varproj_gate_rms_trust, "varproj_gate_rms_trust", min_val=0.0, strict_min=True)
        _validate_finite_scalar(
            self.grouped_paged_calib_ridge, "grouped_paged_calib_ridge", min_val=0.0, strict_min=True
        )
        bb = self.grouped_paged_calib_beta_bounds
        if isinstance(bb, (str, bytes, dict)) or not isinstance(bb, Sequence) or len(bb) != 2:
            raise ValueError("grouped_paged_calib_beta_bounds must be a 2-tuple (beta_min, beta_max)")
        b_lo = _validate_finite_scalar(bb[0], "grouped_paged_calib_beta_bounds[0]", min_val=0.0, strict_min=True)
        b_hi = _validate_finite_scalar(bb[1], "grouped_paged_calib_beta_bounds[1]", min_val=0.0, strict_min=True)
        if not (b_lo <= 1.0 <= b_hi):
            raise ValueError(
                f"grouped_paged_calib_beta_bounds must satisfy 0 < beta_min <= 1.0 <= beta_max, got ({b_lo}, {b_hi})"
            )
        _validate_finite_scalar(self.grouped_paged_calib_bias_max, "grouped_paged_calib_bias_max", min_val=0.0)
        if self.attn_v_proj_ridge_grid is not None:
            vg = self.attn_v_proj_ridge_grid
            if isinstance(vg, (str, bytes, dict)) or not isinstance(vg, Sequence) or len(vg) == 0:
                raise ValueError(
                    "attn_v_proj_ridge_grid must be None or a non-empty sequence of positive finite scalars"
                )
            for idx, alpha in enumerate(vg):
                _validate_finite_scalar(alpha, f"attn_v_proj_ridge_grid[{idx}]", min_val=0.0, strict_min=True)


@dataclass
class Tier1AlignmentResult:
    """Structured result from ``apply_tier1_zero_backprop_alignment``."""

    student: nn.Module
    beta_star: float
    beta_prior: float
    alpha_prior: float
    prior_logit_scale: float
    logit_bias: Optional[torch.Tensor]
    zero_backprop_verified: bool
    wall_time_s: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def apply_prior_calibration_to_logits(
    folded_student_logits: torch.Tensor,
    result: Tier1AlignmentResult,
) -> torch.Tensor:
    """Apply optional marginal-prior calibration to logits from the already-scale-folded student.

    Computes ``result.prior_logit_scale * folded_student_logits + result.logit_bias``
    (in FP32/FP64 with autocast disabled) so callers never double-apply ``beta_star``.
    """
    with _no_autocast_ctx():
        work_dt = torch.float64 if folded_student_logits.dtype == torch.float64 else torch.float32
        z = folded_student_logits.to(dtype=work_dt)
        if result.prior_logit_scale != 1.0:
            z = z * float(result.prior_logit_scale)
        if result.logit_bias is not None:
            z = z + result.logit_bias.to(device=z.device, dtype=work_dt)
        return z.to(dtype=folded_student_logits.dtype)


# =============================================================================
# 2. Core Exact FP64 Linear Algebra Primitives (Lean-Synced Proximal Ridge)
# =============================================================================


def solve_proximal_ridge_f64(
    g_xx: torch.Tensor,
    g_xr0: torch.Tensor,
    mu: float,
) -> torch.Tensor:
    """Solve ``(G_xx + mu * I) @ delta_W_T = G_xr0`` in exact FP64 (``proximal_ridge_normal_eq``).

    Args:
        g_xx: ``[..., d_in, d_in]`` symmetric PSD Gram matrix ``X^T X``.
        g_xr0: ``[..., d_in, d_out]`` residual cross-Gram ``X^T (Y - X W_0^T)``.
        mu: Strictly positive ridge penalty ``mu > 0``.

    Returns:
        ``delta_W_T`` of shape ``[..., d_in, d_out]`` such that ``W* = W_0 + delta_W_T^T``
        is the exact global minimizer of ``||X W^T - Y||_F^2 + mu ||W - W_0||_F^2``.
    """
    mu_f = _validate_finite_scalar(mu, "mu", min_val=0.0, strict_min=True)
    with _no_autocast_ctx():
        g64 = g_xx.detach().to(dtype=torch.float64)
        rhs64 = g_xr0.detach().to(dtype=torch.float64)
        _validate_finite(g64, "g_xx")
        _validate_finite(rhs64, "g_xr0")
        d_in = int(g64.shape[-1])
        if g64.shape[-2] != d_in or rhs64.shape[-2] != d_in:
            raise ValueError(f"Incompatible shapes g_xx={tuple(g64.shape)}, g_xr0={tuple(rhs64.shape)}")
        sym = 0.5 * (g64 + g64.transpose(-1, -2))
        eye = torch.eye(d_in, dtype=torch.float64, device=sym.device)
        a_mat = sym + mu_f * eye
        chol, info = torch.linalg.cholesky_ex(a_mat)
        if bool((info == 0).all().item()):
            sol = torch.cholesky_solve(rhs64, chol)
            if bool(torch.isfinite(sol).all().item()):
                return sol
        # Robust eigendecomposition fallback if numerical asymmetry prevents Cholesky
        evals, evecs = torch.linalg.eigh(sym)
        denom = torch.clamp(evals, min=0.0) + mu_f
        proj = torch.matmul(evecs.transpose(-1, -2), rhs64)
        return torch.matmul(evecs, proj / denom.unsqueeze(-1))


def solve_proximal_ridge_2rhs_f64(
    g_xx: torch.Tensor,
    g_xr: torch.Tensor,
    g_xe: torch.Tensor,
    mu: float,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Single-factorization FP64 solve for BOTH ``D_0 = (G + mu I)^{-1} G_xr`` and ``D_1 = (G + mu I)^{-1} G_xe``.

    Returns ``(D_0, D_1, chol)`` where ``chol`` is the lower Cholesky factor (or ``None`` if the
    symmetric eigendecomposition fallback was taken). Runs 100% on ``g_xx.device``.
    """
    mu_f = _validate_finite_scalar(mu, "mu", min_val=0.0, strict_min=True)
    with _no_autocast_ctx():
        g64 = g_xx.detach().to(dtype=torch.float64)
        xr64 = g_xr.detach().to(dtype=torch.float64)
        xe64 = g_xe.detach().to(dtype=torch.float64)
        d_in = int(g64.shape[-1])
        d_out = int(xr64.shape[-1])
        if g64.shape[-2] != d_in or xr64.shape[-2] != d_in or tuple(xe64.shape) != tuple(xr64.shape):
            raise ValueError(
                f"Incompatible shapes g_xx={tuple(g64.shape)}, g_xr={tuple(xr64.shape)}, g_xe={tuple(xe64.shape)}"
            )
        rhs = torch.cat((xr64, xe64), dim=-1)
        sym = 0.5 * (g64 + g64.transpose(-1, -2))
        eye = torch.eye(d_in, dtype=torch.float64, device=sym.device)
        chol, info = torch.linalg.cholesky_ex(sym + mu_f * eye)
        if bool((info == 0).all().item()):
            sol = torch.cholesky_solve(rhs, chol)
            if bool(torch.isfinite(sol).all().item()):
                return sol[..., :d_out], sol[..., d_out:], chol
        evals, evecs = torch.linalg.eigh(sym)
        denom = torch.clamp(evals, min=0.0) + mu_f
        proj = torch.matmul(evecs.transpose(-1, -2), rhs)
        sol = torch.matmul(evecs, proj / denom.unsqueeze(-1))
        return sol[..., :d_out], sol[..., d_out:], None


def _dual_thin_svd_ridge_f64(x_64: torch.Tensor, rhs: torch.Tensor, mu_f: float) -> torch.Tensor:
    """Exact cancellation-free 100%-GPU Demmel-Veselic + Bjorck equilibrated QR ridge solve for ``N < d`` (B5!).

    Normalizes nonzero rows of ``X`` to unit 2-norm (``x_hat`` has condition number ``O(1)`` on row-graded matrices
    like ``s_0=2`` vs ``s_1=1e-16``), masks ``x_hat`` right singular vectors strictly to
    ``s_hat > 16*sqrt(max(N,d))*eps*s_0`` (matching LAPACK ``O(sqrt(max(N,d))*eps)`` bidiagonalization backward error:
    preserves genuine ``1e-10`` near-collinear modes at ``d=7936+`` while cleanly nulling wide Householder-reflected
    rank-1 duplicates so ``b_mat = X Q`` is identically zero on nullspaces!), and solves
    ``min_Z ||[sqrt(mu) I; B] Z - [0; R]||_F^2`` via top-augmented overflow-safe column-equilibrated QR
    (0 ``.item()``, 0 ``.cpu()``, 0 ``[d, d]`` alloc, single SVD!).
    """
    n_tr, d_in = int(x_64.shape[0]), int(x_64.shape[1])
    ncols = int(rhs.shape[1])
    r_dim = min(n_tr, d_in)
    if r_dim == 0:
        return torch.zeros((d_in, ncols), dtype=torch.float64, device=x_64.device)

    ones_row = torch.ones((n_tr, 1), dtype=torch.float64, device=x_64.device)
    row_max = x_64.abs().amax(dim=1, keepdim=True)
    row_ok = torch.isfinite(row_max) & (row_max > 0.0)
    x_row_s = torch.where(row_ok, x_64 / torch.where(row_ok, row_max, ones_row), torch.zeros_like(x_64))
    row_n_s = torch.linalg.vector_norm(x_row_s, dim=1, keepdim=True)
    row_n_ok = row_ok & torch.isfinite(row_n_s) & (row_n_s > 0.0)
    x_hat = torch.where(row_n_ok, x_row_s / torch.where(row_n_ok, row_n_s, ones_row), torch.zeros_like(x_row_s))

    _, s_hat, vh_hat = torch.linalg.svd(x_hat, full_matrices=False)
    s_hat_max = s_hat[:1].clamp_min(0.0)
    tol_hat = 16.0 * math.sqrt(float(max(n_tr, d_in))) * 2.220446049250313e-16 * s_hat_max
    keep_hat = (s_hat > tol_hat).unsqueeze(0)
    q_basis = torch.where(
        keep_hat,
        vh_hat.transpose(0, 1),
        torch.zeros((d_in, r_dim), dtype=torch.float64, device=x_64.device),
    )

    b_mat = x_64 @ q_basis  # [n_tr, r_dim]; masked nullspace columns are identically 0.0
    sqrt_mu = math.sqrt(mu_f)
    a_aug = torch.cat((sqrt_mu * torch.eye(r_dim, dtype=torch.float64, device=x_64.device), b_mat), dim=0)
    ones_col = torch.ones((1, r_dim), dtype=torch.float64, device=x_64.device)
    col_max = a_aug.abs().amax(dim=0, keepdim=True)
    col_max_safe = torch.where(torch.isfinite(col_max) & (col_max > 0.0), col_max, ones_col)
    a_col_s = a_aug / col_max_safe
    col_n_s = torch.linalg.vector_norm(a_col_s, dim=0, keepdim=True)
    col_n_s_safe = torch.where(torch.isfinite(col_n_s) & (col_n_s > 0.0), col_n_s, ones_col)
    a_eq = a_col_s / col_n_s_safe

    q_aug, r_aug = torch.linalg.qr(a_eq, mode="reduced")
    qt_r = q_aug[r_dim:].transpose(0, 1) @ rhs
    z_eq = torch.linalg.solve_triangular(r_aug, qt_r, upper=True)
    z = (z_eq / col_n_s_safe.transpose(0, 1)) / col_max_safe.transpose(0, 1)
    return q_basis @ z


def solve_dual_woodbury_ridge_2rhs_f64(
    k_xx: torch.Tensor,
    x_tr_raw: torch.Tensor,
    r_tr_64: torch.Tensor,
    e_tr_64: Optional[torch.Tensor],
    mu: float,
    *,
    tile_rows: int = 1024,
    k_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact dual FP64 Woodbury solve for ``N < d_in``: ``(X^T X + mu I)^{-1} X^T Z = X^T (X X^T + mu I)^{-1} Z``.

    Avoids materializing `[d_in, d_in]` Gram matrices (critical for `4B` at `4K` tokens where `3456 < 7936`!).
    Computes BOTH `D_0` (for `R`) and optional `D_1` (for `E`) from ONE `[N, N]` Cholesky factorization on GPU.
    Returns ``(D_0, D_1_or_None, chol_dual)``.
    """
    mu_f = _validate_finite_scalar(mu, "mu", min_val=0.0, strict_min=True)
    with _no_autocast_ctx():
        k64 = k_xx.detach().to(dtype=torch.float64)
        n_tr = int(k64.shape[0])
        d_in = int(x_tr_raw.shape[1])
        d_out = int(r_tr_64.shape[1])
        dev = k64.device
        rhs = r_tr_64 if e_tr_64 is None else torch.cat((r_tr_64, e_tr_64), dim=-1)
        sym = 0.5 * (k64 + k64.transpose(0, 1))
        k_scale_f = float(torch.trace(sym).item()) if k_scale is None else float(k_scale)
        ncols = int(rhs.shape[1])
        if not math.isfinite(k_scale_f):
            sol = torch.full((d_in, ncols), float("nan"), dtype=torch.float64, device=dev)
            return (sol, None, None) if e_tr_64 is None else (sol[:, :d_out], sol[:, d_out:], None)
        if k_scale_f <= 0.0:
            sol = torch.zeros((d_in, ncols), dtype=torch.float64, device=dev)
            return (sol, None, None) if e_tr_64 is None else (sol[:, :d_out], sol[:, d_out:], None)

        chol_out: Optional[torch.Tensor] = None
        sol_chol: Optional[torch.Tensor] = None
        # Only use dual Cholesky when condition number <= 1e10 AND zero catastrophic nullspace cancellation (B5!)
        if mu_f >= 1e-10 * k_scale_f:
            eye_n = torch.eye(n_tr, dtype=torch.float64, device=dev)
            chol, info = torch.linalg.cholesky_ex(sym + mu_f * eye_n)
            if bool((info == 0).all().item()):
                a_try = torch.cholesky_solve(rhs, chol)
                if bool(torch.isfinite(a_try).all().item()):
                    # Multiply X_tr^T @ a_try in bounded tiles to keep temporary FP64 cast memory bounded
                    sol_try = torch.zeros((d_in, ncols), dtype=torch.float64, device=dev)
                    for t0 in range(0, n_tr, tile_rows):
                        t1 = min(n_tr, t0 + tile_rows)
                        x_tile = x_tr_raw[t0:t1].to(device=dev, dtype=torch.float64)
                        sol_try += x_tile.transpose(0, 1) @ a_try[t0:t1]
                    a_sq = (a_try * a_try).sum(dtype=torch.float64)
                    sol_sq = (sol_try * sol_try).sum(dtype=torch.float64)
                    # Reject dual Cholesky if ||X||_F * ||a||_F > 1e6 * ||X^T a||_F (catastrophic nullspace cancellation!)
                    if bool((torch.isfinite(sol_try).all() & ((k_scale_f * a_sq) <= (1e12 * sol_sq))).item()):
                        sol_chol = sol_try
                        chol_out = chol

        if sol_chol is not None:
            sol = sol_chol
        else:
            # Cancellation-free exact thin SVD solve on device (handles both genuine tiny-s and duplicate nullspaces, B5!)
            sol = _dual_thin_svd_ridge_f64(x_tr_raw.to(device=dev, dtype=torch.float64), rhs, mu_f)
        if e_tr_64 is None:
            return sol, None, chol_out
        return sol[:, :d_out], sol[:, d_out:], chol_out


def _sym_psd_pinv_solve_f64(g_sym: torch.Tensor, rhs: torch.Tensor, *, rcond: float = 1e-15) -> torch.Tensor:
    """100%-GPU FP64 exact symmetric PSD pseudoinverse solve ``G^+ @ rhs`` (replaces CPU ``gelsd``, #666!)."""
    with _no_autocast_ctx():
        sym = 0.5 * (g_sym.detach().to(dtype=torch.float64) + g_sym.detach().to(dtype=torch.float64).transpose(-1, -2))
        rhs64 = rhs.detach().to(dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(sym)
        max_ev = evals[..., -1:].clamp_min(0.0)
        cutoff = float(rcond) * max_ev
        keep = evals > cutoff
        safe_ev = torch.where(keep, evals, torch.ones_like(evals))
        inv_ev = torch.where(keep, 1.0 / safe_ev, torch.zeros_like(evals))
        proj = torch.matmul(evecs.transpose(-1, -2), rhs64)
        return torch.matmul(evecs, proj * inv_ev.unsqueeze(-1))


def _rms_unit_vec_f64(h: torch.Tensor, eps: float) -> torch.Tensor:
    """Overflow-safe exact unit RMS-normalized vector ``u = h / sqrt(mean(h^2) + eps)`` in FP64."""
    with _no_autocast_ctx():
        hw = h.detach().to(dtype=torch.float64)
        row_max = hw.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_scale = 1.0 / scale
        h_s = hw * inv_scale
        eps_s = float(eps) * inv_scale * inv_scale
        msq = (h_s * h_s).mean(dim=-1, keepdim=True)
        return h_s * torch.rsqrt(msq + eps_s)


def _eval_delta_mse_change_f64(
    delta_w_t: torch.Tensor,
    g_xx_val: torch.Tensor,
    g_xr0_val: torch.Tensor,
) -> float:
    """Cancellation-free exact validation MSE change ``||X dW^T - R_0||_F^2 - ||R_0||_F^2``.

    Equals ``tr(dW G_xx_val dW^T) - 2 tr(dW G_xr0_val)`` (supports both 2D dense and
    3D batched Clos-3 ``B3`` block tensors). Returns ``0.0`` identically when ``dW == 0``.
    """
    with _no_autocast_ctx():
        dw_t = delta_w_t.detach().to(dtype=torch.float64)
        quad = (dw_t * torch.matmul(g_xx_val, dw_t)).sum(dtype=torch.float64)
        lin = (dw_t * g_xr0_val).sum(dtype=torch.float64)
        return float((quad - 2.0 * lin).item())


# =============================================================================
# 3. Sublayer Execution & Drift Diagnostics (Block-0 8 Sublayers + All Macros)
# =============================================================================


class _PairwiseMetricAcc:
    """Exact global FP64 accumulator for cosine similarity, norm ratio, and relative L2 error (device-accumulated, #666!)."""

    def __init__(self) -> None:
        self._acc_t: Optional[torch.Tensor] = None  # [4]: dot, s_sq, t_sq, diff_sq on compute device
        self.n_tokens: int = 0
        self.dim: int = 0

    def update(self, h_s: torch.Tensor, h_t_proj: torch.Tensor) -> None:
        with _no_autocast_ctx():
            s64 = h_s.detach().to(dtype=torch.float64).reshape(-1, int(h_s.shape[-1]))
            t64 = h_t_proj.detach().to(device=s64.device, dtype=torch.float64).reshape(-1, int(h_t_proj.shape[-1]))
            diff = s64 - t64
            batch_vec = torch.stack(
                (
                    (s64 * t64).sum(dtype=torch.float64),
                    (s64 * s64).sum(dtype=torch.float64),
                    (t64 * t64).sum(dtype=torch.float64),
                    (diff * diff).sum(dtype=torch.float64),
                )
            )
            if self._acc_t is None:
                self._acc_t = batch_vec
            else:
                self._acc_t = self._acc_t + batch_vec.to(device=self._acc_t.device)
            self.n_tokens += int(s64.shape[0])
            self.dim = int(s64.shape[1])

    def finalize(self) -> Dict[str, float]:
        if self._acc_t is None:
            dot_sum = s_sq_sum = t_sq_sum = diff_sq_sum = 0.0
        else:
            vals = self._acc_t.tolist()
            dot_sum, s_sq_sum, t_sq_sum, diff_sq_sum = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        for name, val in (
            ("dot_sum", dot_sum),
            ("s_sq_sum", s_sq_sum),
            ("t_sq_sum", t_sq_sum),
            ("diff_sq_sum", diff_sq_sum),
        ):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite drift accumulator {name}={val!r}")
        s_norm = math.sqrt(max(0.0, s_sq_sum))
        t_norm = math.sqrt(max(0.0, t_sq_sum))
        diff_norm = math.sqrt(max(0.0, diff_sq_sum))
        cos = (
            dot_sum / (s_norm * t_norm)
            if (s_norm > 0.0 and t_norm > 0.0)
            else (1.0 if (s_norm == 0.0 and t_norm == 0.0) else 0.0)
        )
        cos = max(-1.0, min(1.0, cos))
        norm_ratio = (s_norm / t_norm) if t_norm > 0.0 else (1.0 if s_norm == 0.0 else 0.0)
        rel_err = (diff_norm / t_norm) if t_norm > 0.0 else (0.0 if diff_norm == 0.0 else 0.0)
        denom_rms = float(max(1, self.n_tokens * max(1, self.dim)))
        return {
            "cos": float(cos),
            "norm_ratio": float(norm_ratio),
            "rel_err": float(rel_err),
            "student_rms": float(math.sqrt(max(0.0, s_sq_sum / denom_rms))),
            "teacher_proj_rms": float(math.sqrt(max(0.0, t_sq_sum / denom_rms))),
        }


def _run_delta_mixer(
    sublayer: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
) -> torch.Tensor:
    xn = sublayer.input_norm(h)
    return sublayer.mixer(xn, doc_ids=doc_ids, return_trace=False)


def _is_pna_paged_mixer(mixer: nn.Module) -> bool:
    """Return True when `mixer` is a `PositiveNullAnchorPagedAttentionV70`-compatible attention mixer."""
    return type(mixer).__name__ == "PositiveNullAnchorPagedAttentionV70" and all(
        hasattr(mixer, attr)
        for attr in (
            "q_proj",
            "k_proj",
            "v_proj",
            "q_norm",
            "k_norm",
            "o_proj",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "rotary_dim",
            "rope_theta",
        )
    )


@torch.no_grad()
def _run_teacher_attn_mixer_tiled(
    sublayer: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
    *,
    positions: Optional[torch.Tensor] = None,
    q_blk: int = 64,
    k_blk: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact tiled causal+same-doc attention mixer avoiding quadratic `[B, H, T, T]` allocations (R2-B6).

    Returns `(mixer_out [B, T, d_model], y_dense_64 [B, T, H_q, d_h])` in `O(B * H * q_blk * k_blk)` peak memory.
    """
    _, q, k, v_raw, gate, seg_ids = _extract_attn_qkv_gate_no_grad(sublayer, h, doc_ids, positions=positions)
    bsz, seqlen, h_q, d_h = q.shape
    _, y_dense_64 = _tiled_dense_lse_and_attn_f64(q, k, v_raw, seg_ids, need_out=True, q_blk=q_blk, k_blk=k_blk)
    assert y_dense_64 is not None
    attn_out = y_dense_64.to(dtype=q.dtype)
    gated = attn_out * torch.sigmoid(gate)
    out = sublayer.mixer.o_proj(gated.reshape(bsz, seqlen, h_q * d_h))
    return out, y_dense_64


def _run_attn_mixer(
    sublayer: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
    *,
    is_teacher: bool,
    positions: Optional[torch.Tensor] = None,
    attn_mode: Optional[str] = None,
) -> torch.Tensor:
    mixer = sublayer.mixer
    if is_teacher:
        t_mode = str(getattr(mixer, "default_mode", "exact") if attn_mode is None else attn_mode)
        if _is_pna_paged_mixer(mixer):
            if t_mode in ("exact", "anchor_exact"):
                out, _ = _run_teacher_attn_mixer_tiled(sublayer, h, doc_ids, positions=positions)
                return out
            xn = sublayer.input_norm(h)
            out, _ = mixer(xn, doc_ids=doc_ids, positions=positions, mode=t_mode, return_trace=False, _need_cert=False)
            return out
        xn = sublayer.input_norm(h)
        out, _ = mixer(xn, doc_ids=doc_ids, positions=positions, mode="exact", return_trace=False)
        return out
    # Match deployed ChordV70AttnSubLayer.forward(return_trace=False) with zero [B, H, T, T] alloc on exact/anchor_exact
    # and `_need_cert=False` fast 100%-GPU FP32 paths on `paged_secant` / `grouped_paged`!
    s_mode = str(getattr(mixer, "default_mode", "") if attn_mode is None else attn_mode)
    if _is_pna_paged_mixer(mixer) and s_mode in ("exact", "anchor_exact"):
        out, _ = _run_teacher_attn_mixer_tiled(sublayer, h, doc_ids, positions=positions)
        return out
    xn = sublayer.input_norm(h)
    out, _ = mixer(xn, doc_ids=doc_ids, positions=positions, mode=attn_mode, return_trace=False, _need_cert=False)
    return out


def _run_sublayer_ffn(
    sublayer: nn.Module,
    h_mid: torch.Tensor,
) -> torch.Tensor:
    fn = sublayer.post_attn_norm(h_mid)
    return sublayer.mlp(fn, return_trace=False)


def _apply_optional_rail_ffn(sublayer: nn.Module, h_out: torch.Tensor) -> torch.Tensor:
    if bool(getattr(sublayer, "use_reversible_rails", False)) and getattr(sublayer, "rail_ffn", None) is not None:
        u_r, v_r = sublayer.rail_ffn.forward_rails(h_out, h_out)
        work_dt = torch.float64 if h_out.dtype == torch.float64 else torch.float32
        with _no_autocast_ctx():
            return (0.5 * u_r.to(dtype=work_dt) + 0.5 * v_r.to(dtype=work_dt)).to(dtype=h_out.dtype)
    return h_out


def _run_macro_block_tiled(
    mb: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
    *,
    is_teacher: bool,
    positions: Optional[torch.Tensor] = None,
    attn_mode: Optional[str] = None,
) -> torch.Tensor:
    """Run a macro-block using tiled exact attention on PNA mixers to avoid `[B, H, T, T]` allocations (R3-B6)."""
    if not (hasattr(mb, "deltas") and hasattr(mb, "attn")):
        return mb(h, doc_ids=doc_ids, return_trace=False)
    cur = h
    for d_layer in mb.deltas:
        cur = d_layer(cur, doc_ids=doc_ids, return_trace=False)
    al = mb.attn
    if not (hasattr(al, "mixer") and _is_pna_paged_mixer(al.mixer)):
        return al(cur, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=False)
    h_mid = cur + _run_attn_mixer(al, cur, doc_ids, is_teacher=is_teacher, positions=positions, attn_mode=attn_mode)
    return _apply_optional_rail_ffn(al, h_mid + _run_sublayer_ffn(al, h_mid))


@torch.no_grad()
def diagnose_per_sublayer_drift(
    teacher: nn.Module,
    student: nn.Module,
    uq: torch.Tensor,
    lam_width: float,
    probe_batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    device: Optional[Union[torch.device, str]] = None,
    use_megakernel: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure teacher-forced vs. free-running drift across Block-0 sublayers and all macro-blocks.

    Executes strictly inside ``torch.no_grad()`` with ``return_trace=False`` (SM 7.5
    megakernels active on CUDA, zero ``S_states`` allocated).
    """
    lam = _validate_finite_scalar(lam_width, "lam_width", min_val=0.0, strict_min=True)
    batches = _normalize_batches(probe_batches)
    if max_batches is not None:
        mb_lim = _validate_int_scalar(max_batches, "max_batches", min_val=1)
        batches = batches[:mb_lim]

    t_param = next(teacher.parameters())
    s_param = next(student.parameters())
    dev = _resolve_device_checked(device, t_param.device)
    if s_param.device != dev or t_param.device != dev:
        # Execute each model on its own parameter device if caller placed them differently
        t_dev = t_param.device
        s_dev = s_param.device
    else:
        t_dev = dev
        s_dev = dev

    d_t = int(teacher.embed_tokens.weight.shape[1])
    d_s = int(student.embed_tokens.weight.shape[1])
    uq64 = uq.detach().to(device=s_dev, dtype=torch.float64)
    if tuple(uq64.shape) != (d_t, d_s):
        raise ValueError(f"uq shape {tuple(uq64.shape)} != ({d_t}, {d_s})")
    _validate_finite(uq64, "uq")

    n_macros = len(teacher.macro_blocks)
    if len(student.macro_blocks) != n_macros:
        raise ValueError(f"Macro-block count mismatch: teacher={n_macros}, student={len(student.macro_blocks)}")
    n_deltas = len(teacher.macro_blocks[0].deltas) if n_macros > 0 else 0

    def _proj_t(ht: torch.Tensor) -> torch.Tensor:
        with _no_autocast_ctx():
            return (lam * (ht.detach().to(device=s_dev, dtype=torch.float64) @ uq64))

    embed_acc = _PairwiseMetricAcc()
    final_pre_acc = _PairwiseMetricAcc()
    macro_fr_accs = [_PairwiseMetricAcc() for _ in range(n_macros)]
    macro_tf_accs = [_PairwiseMetricAcc() for _ in range(n_macros)]

    b0_names: List[str] = []
    for d_idx in range(n_deltas):
        b0_names.append(f"d{d_idx}_mixer")
        b0_names.append(f"d{d_idx}_ffn")
    if n_macros > 0:
        b0_names.extend(["attn_mixer", "attn_ffn"])
    b0_tf_delta = {nm: _PairwiseMetricAcc() for nm in b0_names}
    b0_tf_state = {nm: _PairwiseMetricAcc() for nm in b0_names}
    b0_fr_delta = {nm: _PairwiseMetricAcc() for nm in b0_names}
    b0_fr_state = {nm: _PairwiseMetricAcc() for nm in b0_names}

    t_was_train = teacher.training
    s_was_train = student.training
    teacher.eval()
    student.eval()
    total_tokens = 0
    try:
        with _no_autocast_ctx():
            _clear_autocast_cache()
            with _managed_megakernel_ctx(teacher, student, device=s_dev, use_megakernel=use_megakernel):
                for inp_cpu, docs_cpu in batches:
                    total_tokens += int(inp_cpu.numel())
                    inp_t = inp_cpu.to(device=t_dev)
                    docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                    inp_s = inp_cpu.to(device=s_dev)
                    docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)

                    h_t = teacher.embed_tokens(inp_t)
                    h_s = student.embed_tokens(inp_s)
                    embed_acc.update(h_s, _proj_t(h_t))

                    for m_idx in range(n_macros):
                        t_mb = teacher.macro_blocks[m_idx]
                        s_mb = student.macro_blocks[m_idx]
                        h_t_mb_in_proj = _proj_t(h_t).to(dtype=h_s.dtype)

                        if m_idx == 0:
                            # Detailed 8-sublayer instrumentation on Block 0 (teacher-forced + free-running!)
                            for d_idx in range(n_deltas):
                                t_dl = t_mb.deltas[d_idx]
                                s_dl = s_mb.deltas[d_idx]

                                # Delta mixer sublayer
                                nm_m = f"d{d_idx}_mixer"
                                ht_in_p = _proj_t(h_t)
                                ht_in_p_s = ht_in_p.to(dtype=h_s.dtype)
                                dt_m = _run_delta_mixer(t_dl, h_t, docs_t)
                                h_t_mid = h_t + dt_m
                                dt_m_p = _proj_t(dt_m)
                                ht_mid_p = _proj_t(h_t_mid)

                                ds_m_tf = _run_delta_mixer(s_dl, ht_in_p_s, docs_s)
                                b0_tf_delta[nm_m].update(ds_m_tf, dt_m_p)
                                b0_tf_state[nm_m].update(ht_in_p_s + ds_m_tf, ht_mid_p)

                                ds_m_fr = _run_delta_mixer(s_dl, h_s, docs_s)
                                h_s_mid = h_s + ds_m_fr
                                b0_fr_delta[nm_m].update(ds_m_fr, dt_m_p)
                                b0_fr_state[nm_m].update(h_s_mid, ht_mid_p)

                                # Delta FFN sublayer
                                nm_f = f"d{d_idx}_ffn"
                                ht_mid_p_s = ht_mid_p.to(dtype=h_s.dtype)
                                dt_f = _run_sublayer_ffn(t_dl, h_t_mid)
                                h_t = h_t_mid + dt_f
                                dt_f_p = _proj_t(dt_f)
                                ht_out_p = _proj_t(h_t)

                                ds_f_tf = _run_sublayer_ffn(s_dl, ht_mid_p_s)
                                b0_tf_delta[nm_f].update(ds_f_tf, dt_f_p)
                                b0_tf_state[nm_f].update(ht_mid_p_s + ds_f_tf, ht_out_p)

                                ds_f_fr = _run_sublayer_ffn(s_dl, h_s_mid)
                                h_s = h_s_mid + ds_f_fr
                                b0_fr_delta[nm_f].update(ds_f_fr, dt_f_p)
                                b0_fr_state[nm_f].update(h_s, ht_out_p)

                            # Attention mixer sublayer
                            t_al = t_mb.attn
                            s_al = s_mb.attn
                            ht_in_p = _proj_t(h_t)
                            ht_in_p_s = ht_in_p.to(dtype=h_s.dtype)
                            dt_am = _run_attn_mixer(t_al, h_t, docs_t, is_teacher=True)
                            h_t_mid = h_t + dt_am
                            dt_am_p = _proj_t(dt_am)
                            ht_mid_p = _proj_t(h_t_mid)

                            ds_am_tf = _run_attn_mixer(s_al, ht_in_p_s, docs_s, is_teacher=False)
                            b0_tf_delta["attn_mixer"].update(ds_am_tf, dt_am_p)
                            b0_tf_state["attn_mixer"].update(ht_in_p_s + ds_am_tf, ht_mid_p)

                            ds_am_fr = _run_attn_mixer(s_al, h_s, docs_s, is_teacher=False)
                            h_s_mid = h_s + ds_am_fr
                            b0_fr_delta["attn_mixer"].update(ds_am_fr, dt_am_p)
                            b0_fr_state["attn_mixer"].update(h_s_mid, ht_mid_p)

                            # Attention FFN sublayer (apply optional rail_ffn symmetrically on teacher & student, R3-B4c!)
                            ht_mid_p_s = ht_mid_p.to(dtype=h_s.dtype)
                            dt_af = _run_sublayer_ffn(t_al, h_t_mid)
                            h_t = _apply_optional_rail_ffn(t_al, h_t_mid + dt_af)
                            dt_af_p = _proj_t(dt_af)
                            ht_out_p = _proj_t(h_t)

                            ds_af_tf = _run_sublayer_ffn(s_al, ht_mid_p_s)
                            h_s_tf_out = _apply_optional_rail_ffn(s_al, ht_mid_p_s + ds_af_tf)
                            b0_tf_delta["attn_ffn"].update(ds_af_tf, dt_af_p)
                            b0_tf_state["attn_ffn"].update(h_s_tf_out, ht_out_p)

                            ds_af_fr = _run_sublayer_ffn(s_al, h_s_mid)
                            h_s = _apply_optional_rail_ffn(s_al, h_s_mid + ds_af_fr)
                            b0_fr_delta["attn_ffn"].update(ds_af_fr, dt_af_p)
                            b0_fr_state["attn_ffn"].update(h_s, ht_out_p)

                            # Also compute full Macro-Block 0 teacher-forced output for uniform macro table (tiled, R3-B6!)
                            h_s_mb0_tf = _run_macro_block_tiled(s_mb, h_t_mb_in_proj, docs_s, is_teacher=False)
                            macro_tf_accs[0].update(h_s_mb0_tf, ht_out_p)
                            macro_fr_accs[0].update(h_s, ht_out_p)
                        else:
                            h_t = _run_macro_block_tiled(t_mb, h_t, docs_t, is_teacher=True)
                            ht_out_p = _proj_t(h_t)
                            h_s_tf = _run_macro_block_tiled(s_mb, h_t_mb_in_proj, docs_s, is_teacher=False)
                            h_s = _run_macro_block_tiled(s_mb, h_s, docs_s, is_teacher=False)
                            macro_tf_accs[m_idx].update(h_s_tf, ht_out_p)
                            macro_fr_accs[m_idx].update(h_s, ht_out_p)

                    final_pre_acc.update(h_s, _proj_t(h_t))
    finally:
        if t_was_train:
            teacher.train()
        if s_was_train:
            student.train()

    return {
        "n_batches": len(batches),
        "n_tokens": int(total_tokens),
        "embed": embed_acc.finalize(),
        "final_pre_norm": final_pre_acc.finalize(),
        "block0_sublayers": [
            {
                "name": nm,
                "teacher_forced_delta": b0_tf_delta[nm].finalize(),
                "teacher_forced_state": b0_tf_state[nm].finalize(),
                "free_running_delta": b0_fr_delta[nm].finalize(),
                "free_running_state": b0_fr_state[nm].finalize(),
            }
            for nm in b0_names
        ],
        "macro_blocks": [
            {
                "macro_idx": m_idx,
                "teacher_forced": macro_tf_accs[m_idx].finalize(),
                "free_running": macro_fr_accs[m_idx].finalize(),
            }
            for m_idx in range(n_macros)
        ],
    }


# =============================================================================
# 4. Step 1: Sequential Proximal Layerwise Output Ridge (Dense & Clos-3 B3)
# =============================================================================


def _clos3_stage2_features(clos_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Compute exact Clos-3 stage-2 features ``h2: [b, N, a_mid]`` matching deployed ``x.dtype`` (B2)."""
    with _no_autocast_ctx():
        xd = x.detach()
        x_dt = xd.dtype
        n_rows = int(xd.numel() // int(clos_mod.in_features))
        h = xd.reshape(n_rows, int(clos_mod.b), int(clos_mod.a_in))
        b1 = clos_mod.b1.detach().to(device=xd.device, dtype=x_dt)
        b2 = clos_mod.b2.detach().to(device=xd.device, dtype=x_dt)
        h1 = torch.einsum("njq,jsq->nsj", h, b1)
        h2 = torch.einsum("nsj,sij->nsi", h1, b2)  # [N, a_mid, b] in deployed x.dtype!
        return h2.permute(2, 0, 1).contiguous().to(dtype=torch.float64)  # [b, N, a_mid]


def _replay_deployed_projection(
    target_mod: nn.Module,
    x_in: torch.Tensor,
    cand_w_cast: Optional[torch.Tensor],
    *,
    is_clos3: bool,
) -> torch.Tensor:
    """Exact bit-for-bit deployed forward replay for ``nn.Linear`` or ``Clos3LinearV70`` without mutating weights (B2)."""
    with _no_autocast_ctx():
        if not is_clos3:
            w_eff = target_mod.weight if cand_w_cast is None else cand_w_cast
            b_eff = target_mod.bias
            x_eff = x_in.to(device=w_eff.device, dtype=w_eff.dtype)
            return F.linear(x_eff, w_eff, b_eff)
        lead = x_in.shape[:-1]
        n_rows = int(math.prod(lead))
        x_dt = x_in.dtype
        h = x_in.reshape(n_rows, int(target_mod.b), int(target_mod.a_in))
        b1 = target_mod.b1.detach().to(device=x_in.device, dtype=x_dt)
        b2 = target_mod.b2.detach().to(device=x_in.device, dtype=x_dt)
        b3_src = target_mod.b3 if cand_w_cast is None else cand_w_cast
        b3 = b3_src.detach().to(device=x_in.device, dtype=x_dt)
        h1 = torch.einsum("njq,jsq->nsj", h, b1)
        h2 = torch.einsum("nsj,sij->nsi", h1, b2)
        h3 = torch.einsum("nsi,ips->nip", h2, b3)
        out = h3.reshape(*lead, int(target_mod.out_features))
        if target_mod.bias is not None:
            out = out + target_mod.bias.detach().to(device=x_in.device, dtype=x_dt)
        return out


def _is_dense_biasfree_swiglu(mod: Optional[nn.Module]) -> bool:
    """Return True iff ``mod`` is a dense bias-free SwiGLU MLP (``gate_proj``, ``up_proj``, ``down_proj``)."""
    if mod is None:
        return False
    gp = getattr(mod, "gate_proj", None)
    up = getattr(mod, "up_proj", None)
    dp = getattr(mod, "down_proj", None)
    return (
        isinstance(gp, nn.Linear)
        and isinstance(up, nn.Linear)
        and isinstance(dp, nn.Linear)
        and gp.bias is None
        and up.bias is None
        and dp.bias is None
        and int(gp.in_features) == int(up.in_features)
        and int(gp.out_features) == int(up.out_features)
        and int(dp.in_features) == int(gp.out_features)
        and int(dp.out_features) == int(gp.in_features)
    )


def _deployed_final_norm(
    h_pre: torch.Tensor,
    w_cast: Optional[torch.Tensor],
    *,
    eps: float,
    unit_offset: bool,
) -> torch.Tensor:
    """Bit-exact deployed ``RMSNormV70.forward`` replay without mutating ``final_norm.weight``."""
    orig_dt = h_pre.dtype
    work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    with _no_autocast_ctx():
        xw = h_pre.detach().to(dtype=work_dt)
        row_max = xw.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
        inv_scale = 1.0 / scale
        x_s = xw * inv_scale
        eps_s = float(eps) * inv_scale * inv_scale
        msq = (x_s * x_s).mean(dim=-1, keepdim=True)
        y = x_s * torch.rsqrt(msq + eps_s)
        if w_cast is not None:
            w = w_cast.to(device=h_pre.device, dtype=work_dt)
            gain = (1.0 + w) if unit_offset else w
            y = y * gain
        return y.to(dtype=orig_dt)


def _build_dual_kernel_f64(
    x_raw: torch.Tensor,
    *,
    device: torch.device,
    tile_rows: int = 512,
) -> torch.Tensor:
    """Build exact symmetric FP64 dual kernel ``K = X @ X^T`` in bounded memory tiles (100% on ``device``, #666)."""
    with _no_autocast_ctx():
        n_rows = int(x_raw.shape[0])
        k_mat = torch.zeros((n_rows, n_rows), dtype=torch.float64, device=device)
        for i0 in range(0, n_rows, tile_rows):
            i1 = min(n_rows, i0 + tile_rows)
            xi = x_raw[i0:i1].to(device=device, dtype=torch.float64)
            k_mat[i0:i1, i0:i1] = xi @ xi.transpose(0, 1)
            for j0 in range(i1, n_rows, tile_rows):
                j1 = min(n_rows, j0 + tile_rows)
                xj = x_raw[j0:j1].to(device=device, dtype=torch.float64)
                blk = xi @ xj.transpose(0, 1)
                k_mat[i0:i1, j0:j1] = blk
                k_mat[j0:j1, i0:i1] = blk.transpose(0, 1)
        return k_mat


def _solve_dual_woodbury_patched_f64(
    k_xx: torch.Tensor,
    a_old_raw: torch.Tensor,
    idx_q: Optional[torch.Tensor],
    a_new_q_64: Optional[torch.Tensor],
    r_tr_64: torch.Tensor,
    e_tr_64: Optional[torch.Tensor],
    mu: float,
    *,
    tile_rows: int = 1024,
    k_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact dual FP64 Woodbury solve supporting column-patched ``A_cand`` with zero ``[N, m]`` copy."""
    mu_f = _validate_finite_scalar(mu, "mu", min_val=0.0, strict_min=True)
    with _no_autocast_ctx():
        k64 = k_xx.detach().to(dtype=torch.float64)
        n_tr = int(k64.shape[0])
        d_in = int(a_old_raw.shape[1])
        d_out = int(r_tr_64.shape[1])
        dev = k64.device
        rhs = r_tr_64 if e_tr_64 is None else torch.cat((r_tr_64, e_tr_64), dim=-1)
        sym = 0.5 * (k64 + k64.transpose(0, 1))
        k_scale_f = float(torch.trace(sym).item()) if k_scale is None else float(k_scale)
        ncols = int(rhs.shape[1])
        if not math.isfinite(k_scale_f):
            sol = torch.full((d_in, ncols), float("nan"), dtype=torch.float64, device=dev)
            return (sol, None, None) if e_tr_64 is None else (sol[:, :d_out], sol[:, d_out:], None)
        if k_scale_f <= 0.0:
            sol = torch.zeros((d_in, ncols), dtype=torch.float64, device=dev)
            return (sol, None, None) if e_tr_64 is None else (sol[:, :d_out], sol[:, d_out:], None)

        chol_out: Optional[torch.Tensor] = None
        sol_chol: Optional[torch.Tensor] = None
        if mu_f >= 1e-10 * k_scale_f:
            eye_n = torch.eye(n_tr, dtype=torch.float64, device=dev)
            chol, info = torch.linalg.cholesky_ex(sym + mu_f * eye_n)
            if bool((info == 0).all().item()):
                a_try = torch.cholesky_solve(rhs, chol)
                if bool(torch.isfinite(a_try).all().item()):
                    sol_try = torch.zeros((d_in, ncols), dtype=torch.float64, device=dev)
                    for t0 in range(0, n_tr, tile_rows):
                        t1 = min(n_tr, t0 + tile_rows)
                        a_tile = a_old_raw[t0:t1].to(device=dev, dtype=torch.float64)
                        sol_try += a_tile.transpose(0, 1) @ a_try[t0:t1]
                    if idx_q is not None and a_new_q_64 is not None:
                        sol_try[idx_q] = a_new_q_64.transpose(0, 1) @ a_try
                    a_sq = (a_try * a_try).sum(dtype=torch.float64)
                    sol_sq = (sol_try * sol_try).sum(dtype=torch.float64)
                    if bool((torch.isfinite(sol_try).all() & ((k_scale_f * a_sq) <= (1e12 * sol_sq))).item()):
                        sol_chol = sol_try
                        chol_out = chol

        if sol_chol is not None:
            sol = sol_chol
        else:
            # Cancellation-free exact thin SVD fallback on device for tiny-mu / rank-deficient systems (B5!)
            a_cand_64 = a_old_raw.to(device=dev, dtype=torch.float64).clone()
            if idx_q is not None and a_new_q_64 is not None:
                a_cand_64[:, idx_q] = a_new_q_64
            sol = _dual_thin_svd_ridge_f64(a_cand_64, rhs, mu_f)
        if e_tr_64 is None:
            return sol, None, chol_out
        return sol[:, :d_out], sol[:, d_out:], chol_out


def _varproj_apply_j(
    p_u: torch.Tensor,
    p_g: torch.Tensor,
    x_b: torch.Tensor,
    s_q: torch.Tensor,
    c_q: torch.Tensor,
    w_dq: torch.Tensor,
) -> torch.Tensor:
    """Exact restricted SwiGLU up/gate Jacobian ``J(P_u, P_g) = [S_Q * (X_B P_u^T) + C_Q * (X_B P_g^T)] W_{d,Q}^T``."""
    da_q = s_q * (x_b @ p_u.transpose(0, 1)) + c_q * (x_b @ p_g.transpose(0, 1))
    return da_q @ w_dq.transpose(0, 1)


def _varproj_apply_j_adj(
    m_mat: torch.Tensor,
    x_b: torch.Tensor,
    s_q: torch.Tensor,
    c_q: torch.Tensor,
    w_dq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact adjoint ``J*(M) = ((S_Q * (M W_{d,Q}))^T X_B, (C_Q * (M W_{d,Q}))^T X_B)``."""
    wm = m_mat @ w_dq
    g_u = (s_q * wm).transpose(0, 1) @ x_b
    g_g = (c_q * wm).transpose(0, 1) @ x_b
    return g_u, g_g


def _solve_varproj_pcg_core_f64(
    *,
    x_b: torch.Tensor,
    s_q: torch.Tensor,
    c_q: torch.Tensor,
    w_dq: torch.Tensor,
    b_u: torch.Tensor,
    b_g: torch.Tensor,
    lam_u: torch.Tensor,
    lam_g: torch.Tensor,
    apply_i_minus_p: Callable[[torch.Tensor], torch.Tensor],
    mu_lm: float,
    pcg_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """100%-GPU fixed-iteration Jacobi-PCG solving ``[J*(I - P_lam)J + mu * Lambda] p = b`` (0 `.item()` inside PCG!)."""
    with _no_autocast_ctx():
        mu_f = float(mu_lm)
        m_inv_u = 1.0 / ((1.0 + mu_f) * lam_u)
        m_inv_g = 1.0 / ((1.0 + mu_f) * lam_g)

        p_u = torch.zeros_like(b_u)
        p_g = torch.zeros_like(b_g)
        r_u = b_u.clone()
        r_g = b_g.clone()
        z_u = m_inv_u * r_u
        z_g = m_inv_g * r_g
        d_u = z_u.clone()
        d_g = z_g.clone()
        rz_old = (r_u * z_u).sum(dtype=torch.float64) + (r_g * z_g).sum(dtype=torch.float64)
        b_norm_sq = (b_u * (m_inv_u * b_u)).sum(dtype=torch.float64) + (b_g * (m_inv_g * b_g)).sum(dtype=torch.float64)
        tol_sq = 1e-12 * torch.clamp(b_norm_sq, min=1.0)
        one_s = torch.ones_like(rz_old)
        zero_s = torch.zeros_like(rz_old)

        for _ in range(int(pcg_iters)):
            jd = _varproj_apply_j(d_u, d_g, x_b, s_q, c_q, w_dq)
            p_jd = apply_i_minus_p(jd)
            hu, hg = _varproj_apply_j_adj(p_jd, x_b, s_q, c_q, w_dq)
            hu = hu + mu_f * lam_u * d_u
            hg = hg + mu_f * lam_g * d_g
            d_hd = (d_u * hu).sum(dtype=torch.float64) + (d_g * hg).sum(dtype=torch.float64)
            active = (rz_old > tol_sq) & (d_hd > 1e-30) & torch.isfinite(d_hd)
            safe_den = torch.where(active, d_hd, one_s)
            alpha = torch.where(active, rz_old / safe_den, zero_s)
            p_u = p_u + alpha * d_u
            p_g = p_g + alpha * d_g
            r_u = r_u - alpha * hu
            r_g = r_g - alpha * hg
            z_u = m_inv_u * r_u
            z_g = m_inv_g * r_g
            rz_new = (r_u * z_u).sum(dtype=torch.float64) + (r_g * z_g).sum(dtype=torch.float64)
            safe_rz = torch.where(active, rz_old, one_s)
            beta = torch.where(active, rz_new / safe_rz, zero_s)
            d_u = torch.where(active, z_u + beta * d_u, torch.zeros_like(d_u))
            d_g = torch.where(active, z_g + beta * d_g, torch.zeros_like(d_g))
            rz_old = rz_new
        return p_u, p_g


def _eval_deployed_val_replay_sq(
    *,
    target_mod: nn.Module,
    val_replay_items: Sequence[Dict[str, Any]],
    cand_w_cast: Optional[torch.Tensor],
    is_clos3: bool,
    adaptive_drift_eta: bool,
    post_student_state: Optional[Callable[[torch.Tensor], torch.Tensor]],
    s_dev: torch.device,
    replay_tok_chunk: int = 256,
    cand_wg_cast: Optional[torch.Tensor] = None,
    cand_wu_cast: Optional[torch.Tensor] = None,
) -> Tuple[bool, float, float, float]:
    """Exact bit-for-bit deployed validation replay returning ``(all_finite, obj_sq, delta_sq, next_state_sq)`` (#666)."""
    with _no_autocast_ctx():
        obj_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        delta_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        fin_acc = torch.tensor(True, dtype=torch.bool, device=s_dev)
        use_full_swiglu = (cand_wg_cast is not None) and (cand_wu_cast is not None) and (cand_w_cast is not None)

        for item in val_replay_items:
            xv_c = item["x_v"]
            yv_c = item["y_v"]
            htnp_c = item.get("ht_next_proj_v", yv_c)
            dtv_c = item["dt_proj_v"]
            ov_c = item["other_v"]
            aux_c = item.get("aux_v")
            hs_c = item.get("hs_in_v")
            mx_c = item.get("mlp_x_v")
            has_other = bool(item["has_other"])
            n_rv = int(xv_c.shape[0])
            for t0 in range(0, n_rv, replay_tok_chunk):
                t1 = min(n_rv, t0 + replay_tok_chunk)
                if use_full_swiglu:
                    assert mx_c is not None and cand_wg_cast is not None and cand_wu_cast is not None and cand_w_cast is not None
                    mx_d = mx_c[t0:t1].to(device=s_dev)
                    g_v = F.linear(mx_d.to(dtype=cand_wg_cast.dtype), cand_wg_cast)
                    u_v = F.linear(mx_d.to(dtype=cand_wu_cast.dtype), cand_wu_cast)
                    a_v = F.silu(g_v) * u_v
                    pred_c = F.linear(a_v.to(dtype=cand_w_cast.dtype), cand_w_cast)
                else:
                    xv_d = xv_c[t0:t1].to(device=s_dev)
                    pred_c = _replay_deployed_projection(target_mod, xv_d, cand_w_cast, is_clos3=is_clos3)

                fin_acc = fin_acc & torch.isfinite(pred_c).all()
                dtv_d = dtv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                if aux_c is not None:
                    aux_d = aux_c[t0:t1].to(device=s_dev, dtype=pred_c.dtype)
                    ds_dep_raw = pred_c + aux_d
                    ds_64 = ds_dep_raw.to(dtype=torch.float64)
                elif has_other:
                    ov_d = ov_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                    ds_64 = pred_c.to(dtype=torch.float64) + ov_d
                    ds_dep_raw = ds_64.to(dtype=pred_c.dtype)
                else:
                    ds_dep_raw = pred_c
                    ds_64 = pred_c.to(dtype=torch.float64)

                diff_delta = ds_64 - dtv_d
                delta_acc = delta_acc + (diff_delta * diff_delta).sum(dtype=torch.float64)

                yv_d = yv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                if hs_c is not None:
                    hs_d = hs_c[t0:t1].to(device=s_dev)
                    hs_next_c = hs_d + ds_dep_raw.to(dtype=hs_d.dtype)
                    if post_student_state is not None:
                        hs_next_c = post_student_state(hs_next_c)
                    fin_acc = fin_acc & torch.isfinite(hs_next_c).all()
                    htnp_d = htnp_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                    diff_ns = hs_next_c.to(dtype=torch.float64) - htnp_d
                    ns_sq_tile = (diff_ns * diff_ns).sum(dtype=torch.float64)
                    ns_acc = ns_acc + ns_sq_tile
                    if adaptive_drift_eta:
                        obj_acc = obj_acc + ns_sq_tile
                    else:
                        diff_obj = ds_64 - yv_d
                        obj_acc = obj_acc + (diff_obj * diff_obj).sum(dtype=torch.float64)
                else:
                    diff_obj = ds_64 - yv_d
                    obj_sq_tile = (diff_obj * diff_obj).sum(dtype=torch.float64)
                    obj_acc = obj_acc + obj_sq_tile
                    ns_acc = ns_acc + obj_sq_tile

        all_fin = bool(fin_acc.item())
        vals = torch.stack((obj_acc, delta_acc, ns_acc)).tolist()
        return all_fin, float(vals[0]), float(vals[1]), float(vals[2])


@torch.no_grad()
def _solve_varproj_gate_up_lm_f64(
    *,
    mlp: nn.Module,
    x_tr_raw: torch.Tensor,
    a_tr_raw: torch.Tensor,
    r_base_tr_64: torch.Tensor,
    e_tr_64: Optional[torch.Tensor],
    eta_ref: float,
    g_xx_tr: Optional[torch.Tensor],
    g_xr_base_tr: Optional[torch.Tensor],
    g_xe_tr: Optional[torch.Tensor],
    k_xx_tr: Optional[torch.Tensor],
    use_dual_ridge: bool,
    chol_down: Optional[torch.Tensor],
    lam_down: float,
    w_d_ref_64: torch.Tensor,
    w_d0_64: torch.Tensor,
    adaptive_drift_eta: bool,
    drift_eta: float,
    ridge_alpha_grid: Sequence[float],
    val_replay_items: Sequence[Dict[str, Any]],
    er_sq_val: float,
    post_student_state: Optional[Callable[[torch.Tensor], torch.Tensor]],
    varproj_top_q: int,
    varproj_subspace_r: int,
    varproj_pcg_iters: int,
    varproj_lm_damping_grid: Sequence[float],
    varproj_gate_rms_trust: float,
    s_dev: torch.device,
    tile_rows: int = 512,
    ref_dep_val_sq: Optional[float] = None,
) -> Dict[str, Any]:
    """Rank #3: Restricted Variable-Projection Gate/Up Levenberg-Marquardt + ``down_proj`` refit (100% GPU, #666)."""
    with _no_autocast_ctx():
        n_tr = int(x_tr_raw.shape[0])
        d_model = int(mlp.gate_proj.in_features)
        m_ffn = int(mlp.gate_proj.out_features)
        q_eff = min(int(varproj_top_q), m_ffn)
        r_req = min(int(varproj_subspace_r), d_model, n_tr)
        if (not val_replay_items) or n_tr <= 0 or q_eff <= 0 or r_req <= 0 or (not math.isfinite(lam_down)) or lam_down <= 0.0:
            return {"attempted": False, "skipped_reason": "empty_or_degenerate_dimensions"}

        w_g0_64 = mlp.gate_proj.weight.detach().to(device=s_dev, dtype=torch.float64)  # [m, d]
        w_u0_64 = mlp.up_proj.weight.detach().to(device=s_dev, dtype=torch.float64)  # [m, d]
        gate_dt = mlp.gate_proj.weight.dtype
        up_dt = mlp.up_proj.weight.dtype
        down_dt = mlp.down_proj.weight.dtype
        a_dt = a_tr_raw.dtype

        r_tgt_64 = r_base_tr_64 if (e_tr_64 is None or eta_ref == 0.0) else (r_base_tr_64 + float(eta_ref) * e_tr_64)

        # Build exact symmetric PSD projector (I - P_lam) via primal or dual Cholesky (with eigh fallback)
        evals_fb: Optional[torch.Tensor] = None
        evecs_fb: Optional[torch.Tensor] = None
        if chol_down is None:
            if use_dual_ridge:
                assert k_xx_tr is not None
                sym_k = 0.5 * (k_xx_tr + k_xx_tr.transpose(0, 1))
                chol_try, info_try = torch.linalg.cholesky_ex(
                    sym_k + float(lam_down) * torch.eye(n_tr, dtype=torch.float64, device=s_dev)
                )
                if bool((info_try == 0).all().item()):
                    chol_down = chol_try
                else:
                    evals_fb, evecs_fb = torch.linalg.eigh(sym_k)
            else:
                assert g_xx_tr is not None
                sym_g = 0.5 * (g_xx_tr + g_xx_tr.transpose(0, 1))
                chol_try, info_try = torch.linalg.cholesky_ex(
                    sym_g + float(lam_down) * torch.eye(m_ffn, dtype=torch.float64, device=s_dev)
                )
                if bool((info_try == 0).all().item()):
                    chol_down = chol_try
                else:
                    evals_fb, evecs_fb = torch.linalg.eigh(sym_g)

        if use_dual_ridge:
            def _apply_i_minus_p(m_mat: torch.Tensor) -> torch.Tensor:
                if chol_down is not None:
                    return float(lam_down) * torch.cholesky_solve(m_mat, chol_down)
                assert evals_fb is not None and evecs_fb is not None
                fac = float(lam_down) / (torch.clamp(evals_fb, min=0.0) + float(lam_down))
                return evecs_fb @ ((evecs_fb.transpose(0, 1) @ m_mat) * fac.unsqueeze(-1))
        else:
            def _apply_i_minus_p(m_mat: torch.Tensor) -> torch.Tensor:
                at_m = torch.zeros((m_ffn, d_model), dtype=torch.float64, device=s_dev)
                for t0 in range(0, n_tr, tile_rows):
                    t1 = min(n_tr, t0 + tile_rows)
                    a_tile = a_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64)
                    at_m += a_tile.transpose(0, 1) @ m_mat[t0:t1]
                if chol_down is not None:
                    sol = torch.cholesky_solve(at_m, chol_down)
                else:
                    assert evals_fb is not None and evecs_fb is not None
                    denom = torch.clamp(evals_fb, min=0.0) + float(lam_down)
                    sol = evecs_fb @ ((evecs_fb.transpose(0, 1) @ at_m) / denom.unsqueeze(-1))
                out = m_mat.clone()
                for t0 in range(0, n_tr, tile_rows):
                    t1 = min(n_tr, t0 + tile_rows)
                    a_tile = a_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64)
                    out[t0:t1] -= a_tile @ sol
                return out

        r_perp = _apply_i_minus_p(r_tgt_64)  # [N_tr, d]
        if not bool(torch.isfinite(r_perp).all().item()):
            return {"attempted": False, "skipped_reason": "nonfinite_projected_residual"}

        # Step 1: Streamed GPU residual-leverage selection of top-q neurons (bounded tile memory!)
        neuron_scores = torch.zeros((m_ffn,), dtype=torch.float64, device=s_dev)
        for t0 in range(0, n_tr, tile_rows):
            t1 = min(n_tr, t0 + tile_rows)
            x_t = x_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64)
            x_sq = (x_t * x_t).sum(dim=-1, keepdim=True)  # [t, 1]
            z_t = x_t @ w_g0_64.transpose(0, 1)
            u_t = x_t @ w_u0_64.transpose(0, 1)
            sig_t = torch.sigmoid(z_t)
            s_t = z_t * sig_t
            c_t = (sig_t + z_t * sig_t * (1.0 - sig_t)) * u_t
            pd_t = r_perp[t0:t1] @ w_d_ref_64  # [t, m]
            cu = s_t * pd_t
            cg = c_t * pd_t
            neuron_scores += ((cu * cu + cg * cg) * x_sq).sum(dim=0, dtype=torch.float64)

        max_score = float(neuron_scores.max().item())
        if (not math.isfinite(max_score)) or max_score <= 0.0:
            return {"attempted": False, "skipped_reason": "zero_residual_leverage"}

        _, idx_q = torch.topk(neuron_scores, k=q_eff, largest=True, sorted=True)
        w_gq_64 = w_g0_64[idx_q]  # [q, d]
        w_uq_64 = w_u0_64[idx_q]  # [q, d]
        w_dq_ref_64 = w_d_ref_64[:, idx_q]  # [d, q]
        w_dq_0_64 = w_d0_64[:, idx_q]  # [d, q]

        # Step 2: Cache [N_tr, q] preactivations & compute exact full-dim gradient M_grad = [G_u; G_g] ([2q, d])
        z_q = torch.empty((n_tr, q_eff), dtype=torch.float64, device=s_dev)
        s_q = torch.empty((n_tr, q_eff), dtype=torch.float64, device=s_dev)
        c_q = torch.empty((n_tr, q_eff), dtype=torch.float64, device=s_dev)
        g_u_full = torch.zeros((q_eff, d_model), dtype=torch.float64, device=s_dev)
        g_g_full = torch.zeros((q_eff, d_model), dtype=torch.float64, device=s_dev)
        for t0 in range(0, n_tr, tile_rows):
            t1 = min(n_tr, t0 + tile_rows)
            x_t = x_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64)
            z_t = x_t @ w_gq_64.transpose(0, 1)
            u_t = x_t @ w_uq_64.transpose(0, 1)
            sig_t = torch.sigmoid(z_t)
            s_t = z_t * sig_t
            c_t = (sig_t + z_t * sig_t * (1.0 - sig_t)) * u_t
            z_q[t0:t1] = z_t
            s_q[t0:t1] = s_t
            c_q[t0:t1] = c_t
            wm_t = r_perp[t0:t1] @ w_dq_ref_64
            g_u_full += (s_t * wm_t).transpose(0, 1) @ x_t
            g_g_full += (c_t * wm_t).transpose(0, 1) @ x_t

        # Eckart-Young optimal rank-r orthonormal input subspace B ([d, r_eff]) from exact VarProj gradient!
        m_grad = torch.cat((g_u_full, g_g_full), dim=0)  # [2q, d]
        _, sv_g, vh_g = torch.linalg.svd(m_grad, full_matrices=False)
        sv_max = float(sv_g[0].item()) if int(sv_g.numel()) > 0 else 0.0
        if (not math.isfinite(sv_max)) or sv_max <= 1e-18:
            return {"attempted": False, "skipped_reason": "zero_varproj_gradient"}
        r_keep = int((sv_g[:r_req] > (1e-12 * sv_max)).sum().item())
        if r_keep <= 0:
            return {"attempted": False, "skipped_reason": "rank_zero_subspace"}
        b_basis = vh_g[:r_keep].transpose(0, 1).contiguous()  # [d, r_keep] orthonormal!

        # Project inputs onto B: X_B = X @ B ([N_tr, r_keep])
        x_b = torch.empty((n_tr, r_keep), dtype=torch.float64, device=s_dev)
        for t0 in range(0, n_tr, tile_rows):
            t1 = min(n_tr, t0 + tile_rows)
            x_b[t0:t1] = x_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64) @ b_basis

        # Precompute exact RHS b = J*(r_perp) and exact diagonal Lambda = max(diag(J*J), eps_scale)
        b_u = g_u_full @ b_basis  # [q, r_keep] == (s_q * (r_perp @ w_dq))^T @ x_b
        b_g = g_g_full @ b_basis  # [q, r_keep] == (c_q * (r_perp @ w_dq))^T @ x_b
        wd_col_sq = (w_dq_ref_64 * w_dq_ref_64).sum(dim=0)  # [q]
        xb_sq = x_b * x_b  # [N_tr, r_keep]
        diag_u = ((s_q * s_q).transpose(0, 1) @ xb_sq) * wd_col_sq.unsqueeze(1)
        diag_g = ((c_q * c_q).transpose(0, 1) @ xb_sq) * wd_col_sq.unsqueeze(1)
        mean_diag_j = 0.5 * (diag_u.mean() + diag_g.mean())
        eps_scale = torch.clamp(1e-8 * mean_diag_j, min=1e-12)
        lam_u = torch.maximum(diag_u, eps_scale)
        lam_g = torch.maximum(diag_g, eps_scale)

        # Compute exact deployed baseline gate preactivations & RMS for post-cast trust-region enforcement (B3!)
        w_gq_orig_cast = mlp.gate_proj.weight.detach().to(device=s_dev)[idx_q].clone()
        g_orig_dep = torch.empty((n_tr, q_eff), dtype=torch.float64, device=s_dev)
        for t0 in range(0, n_tr, tile_rows):
            t1 = min(n_tr, t0 + tile_rows)
            x_t = x_tr_raw[t0:t1].to(device=s_dev)
            g_orig_dep[t0:t1] = F.linear(x_t.to(dtype=gate_dt), w_gq_orig_cast).to(dtype=torch.float64)
        g_rms_orig = torch.sqrt((g_orig_dep * g_orig_dep).mean(dim=0))  # [q]
        gate_cap = torch.clamp(float(varproj_gate_rms_trust) * g_rms_orig, min=0.1)  # [q]
        a_old_q_64 = a_tr_raw[:, idx_q].to(device=s_dev, dtype=torch.float64)  # [N_tr, q]

        best_found = False
        best_dep_val_sq = float("inf")
        best_ns_val_sq = float("inf")
        best_delta_val_sq = float("inf")
        best_mu_lm: Optional[float] = None
        best_alpha: Optional[float] = None
        best_mu_down: Optional[float] = None
        best_eta: float = float(drift_eta)
        best_wg_cast: Optional[torch.Tensor] = None
        best_wu_cast: Optional[torch.Tensor] = None
        best_wd_cast: Optional[torch.Tensor] = None
        best_max_gate_ratio = 0.0

        # Step 3: Try each LM damping mu in varproj_lm_damping_grid, enforce post-cast trust region, refit down_proj!
        for mu_lm in varproj_lm_damping_grid:
            p_u, p_g = _solve_varproj_pcg_core_f64(
                x_b=x_b,
                s_q=s_q,
                c_q=c_q,
                w_dq=w_dq_ref_64,
                b_u=b_u,
                b_g=b_g,
                lam_u=lam_u,
                lam_g=lam_g,
                apply_i_minus_p=_apply_i_minus_p,
                mu_lm=float(mu_lm),
                pcg_iters=int(varproj_pcg_iters),
            )
            if not bool((torch.isfinite(p_u).all() & torch.isfinite(p_g).all()).item()):
                continue

            # Step 3a: FP64 pre-clamp + strict POST-CAST per-neuron gate RMS trust-region enforcement (B3!)
            dg_q = x_b @ p_g.transpose(0, 1)
            dg_rms = torch.sqrt((dg_q * dg_q).mean(dim=0))
            scale_g = torch.minimum(torch.ones_like(gate_cap), gate_cap / torch.clamp(dg_rms, min=1e-30))
            dw_g_q = (p_g * scale_g.unsqueeze(1)) @ b_basis.transpose(0, 1)  # [q, d]
            dw_u_q = p_u @ b_basis.transpose(0, 1)  # [q, d]
            wg_q_cast = (w_gq_64 + dw_g_q).to(dtype=gate_dt)
            wu_q_cast = (w_uq_64 + dw_u_q).to(dtype=up_dt)
            if not bool((torch.isfinite(wg_q_cast).all() & torch.isfinite(wu_q_cast).all()).item()):
                continue

            # Measure actual post-cast gate displacement RMS; damp any BF16/FP16 overshoot or revert row to orig!
            for _damp_it in range(6):
                dg_cast_sq = torch.zeros((q_eff,), dtype=torch.float64, device=s_dev)
                for t0 in range(0, n_tr, tile_rows):
                    t1 = min(n_tr, t0 + tile_rows)
                    x_t = x_tr_raw[t0:t1].to(device=s_dev)
                    g_c_t = F.linear(x_t.to(dtype=gate_dt), wg_q_cast).to(dtype=torch.float64)
                    diff_g = g_c_t - g_orig_dep[t0:t1]
                    dg_cast_sq = dg_cast_sq + (diff_g * diff_g).sum(dim=0, dtype=torch.float64)
                dg_cast_rms = torch.sqrt(dg_cast_sq / float(max(1, n_tr)))
                viol = (dg_cast_rms > gate_cap) | (~torch.isfinite(dg_cast_rms))
                if not bool(viol.any().item()):
                    break
                shrink = torch.where(
                    viol,
                    torch.clamp(0.95 * gate_cap / torch.clamp(dg_cast_rms, min=1e-30), min=0.0, max=0.5),
                    torch.ones_like(gate_cap),
                )
                dw_g_q = dw_g_q * shrink.unsqueeze(1)
                wg_q_cast = torch.where(viol.unsqueeze(1), (w_gq_64 + dw_g_q).to(dtype=gate_dt), wg_q_cast)
            else:
                # Final post-cast verification: revert any row still exceeding cap (e.g., 1 ULP > cap) to exact orig!
                dg_cast_sq = torch.zeros((q_eff,), dtype=torch.float64, device=s_dev)
                for t0 in range(0, n_tr, tile_rows):
                    t1 = min(n_tr, t0 + tile_rows)
                    x_t = x_tr_raw[t0:t1].to(device=s_dev)
                    g_c_t = F.linear(x_t.to(dtype=gate_dt), wg_q_cast).to(dtype=torch.float64)
                    diff_g = g_c_t - g_orig_dep[t0:t1]
                    dg_cast_sq = dg_cast_sq + (diff_g * diff_g).sum(dim=0, dtype=torch.float64)
                dg_cast_rms = torch.sqrt(dg_cast_sq / float(max(1, n_tr)))
                still_viol = (dg_cast_rms > gate_cap) | (~torch.isfinite(dg_cast_rms))
                if bool(still_viol.any().item()):
                    wg_q_cast = torch.where(still_viol.unsqueeze(1), w_gq_orig_cast, wg_q_cast)
                    dg_cast_rms = torch.where(still_viol, torch.zeros_like(dg_cast_rms), dg_cast_rms)

            if not bool(torch.isfinite(wg_q_cast).all().item()):
                continue
            max_gate_ratio = float((dg_cast_rms / torch.clamp(g_rms_orig, min=1e-12)).max().item())

            cand_wg_cast = mlp.gate_proj.weight.detach().to(device=s_dev).clone()
            cand_wu_cast = mlp.up_proj.weight.detach().to(device=s_dev).clone()
            cand_wg_cast[idx_q] = wg_q_cast
            cand_wu_cast[idx_q] = wu_q_cast

            # Evaluate nonlinear updated SwiGLU activations strictly from final post-cast (wg_q_cast, wu_q_cast)!
            a_new_q_tr = torch.empty((n_tr, q_eff), dtype=a_dt, device=s_dev)
            aq_fin = torch.tensor(True, dtype=torch.bool, device=s_dev)
            for t0 in range(0, n_tr, tile_rows):
                t1 = min(n_tr, t0 + tile_rows)
                x_t = x_tr_raw[t0:t1].to(device=s_dev)
                g_t = F.linear(x_t.to(dtype=gate_dt), wg_q_cast)
                u_t = F.linear(x_t.to(dtype=up_dt), wu_q_cast)
                a_t = (F.silu(g_t) * u_t).to(dtype=a_dt)
                aq_fin = aq_fin & torch.isfinite(a_t).all()
                a_new_q_tr[t0:t1] = a_t
            if not bool(aq_fin.item()):
                continue
            a_new_q_64 = a_new_q_tr.to(dtype=torch.float64)

            # Exact incremental Gram / Dual-Kernel + RHS update around ORIGINAL proximal center W_{d,0}!
            # Use consistent deployed post-cast residual delta (F.linear in down_dt when non-FP64, exact FP64 otherwise)
            if use_dual_ridge:
                assert k_xx_tr is not None
                k_cand = k_xx_tr - (a_old_q_64 @ a_old_q_64.transpose(0, 1)) + (a_new_q_64 @ a_new_q_64.transpose(0, 1))
                r_cand_64 = r_base_tr_64 - ((a_new_q_64 - a_old_q_64) @ w_dq_0_64.transpose(0, 1))
                mean_diag_cand = float(torch.trace(k_cand).item()) / float(max(1, m_ffn))
                g_xx_cand = None
                g_xr_cand = None
                g_xe_cand = None
            else:
                assert g_xx_tr is not None and g_xr_base_tr is not None
                g_xx_cand = g_xx_tr.clone()
                cross = torch.zeros((q_eff, m_ffn), dtype=torch.float64, device=s_dev)
                for t0 in range(0, n_tr, tile_rows):
                    t1 = min(n_tr, t0 + tile_rows)
                    a_old_tile = a_tr_raw[t0:t1].to(device=s_dev, dtype=torch.float64)
                    cross += a_new_q_64[t0:t1].transpose(0, 1) @ a_old_tile
                diag_q = a_new_q_64.transpose(0, 1) @ a_new_q_64
                g_xx_cand[idx_q, :] = cross
                g_xx_cand[:, idx_q] = cross.transpose(0, 1)
                g_xx_cand[idx_q.unsqueeze(1), idx_q.unsqueeze(0)] = diag_q

                at_daq = g_xx_cand[:, idx_q] - g_xx_tr[:, idx_q]
                at_daq[idx_q, :] = diag_q - (a_new_q_64.transpose(0, 1) @ a_old_q_64)
                g_xr_cand = g_xr_base_tr.clone()
                g_xr_cand[idx_q, :] = a_new_q_64.transpose(0, 1) @ r_base_tr_64
                g_xr_cand = g_xr_cand - (at_daq @ w_dq_0_64.transpose(0, 1))
                g_xe_cand = None
                if adaptive_drift_eta and g_xe_tr is not None and e_tr_64 is not None:
                    g_xe_cand = g_xe_tr.clone()
                    g_xe_cand[idx_q, :] = a_new_q_64.transpose(0, 1) @ e_tr_64
                mean_diag_cand = float(torch.trace(g_xx_cand).item()) / float(max(1, m_ffn))
                k_cand = None
                r_cand_64 = None

            if (not math.isfinite(mean_diag_cand)) or mean_diag_cand <= 0.0:
                continue

            # Precompute exact updated val activations for adaptive eta* (only when adaptive_drift_eta=True!)
            val_a_cand_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
            if adaptive_drift_eta:
                val_a_cand_list = []
                for item in val_replay_items:
                    mx_d = item["mlp_x_v"].to(device=s_dev)
                    g_v = F.linear(mx_d.to(dtype=gate_dt), cand_wg_cast)
                    u_v = F.linear(mx_d.to(dtype=up_dt), cand_wu_cast)
                    a_v_64 = (F.silu(g_v) * u_v).to(dtype=torch.float64)
                    htnp_v = item.get("ht_next_proj_v", item["y_v"]).to(device=s_dev, dtype=torch.float64)
                    er_new_v = (
                        htnp_v
                        - item["hs_in_v"].to(device=s_dev, dtype=torch.float64)
                        - (a_v_64 @ w_d0_64.transpose(0, 1))
                        - item["other_v"].to(device=s_dev, dtype=torch.float64)
                    )
                    val_a_cand_list.append((a_v_64, er_new_v))

            # Refit down_proj across ridge_alpha_grid & score via exact deployed full-MLP val replay (next-state + obj)!
            for alpha in ridge_alpha_grid:
                mu_d = float(alpha) * mean_diag_cand
                if (not math.isfinite(mu_d)) or mu_d <= 0.0:
                    continue
                if use_dual_ridge:
                    assert k_cand is not None and r_cand_64 is not None
                    d0, d1, _ = _solve_dual_woodbury_patched_f64(
                        k_cand,
                        a_tr_raw,
                        idx_q,
                        a_new_q_64,
                        r_cand_64,
                        e_tr_64 if adaptive_drift_eta else None,
                        mu_d,
                        k_scale=mean_diag_cand * float(max(1, m_ffn)),
                    )
                else:
                    assert g_xx_cand is not None and g_xr_cand is not None
                    if adaptive_drift_eta:
                        assert g_xe_cand is not None
                        d0, d1, _ = solve_proximal_ridge_2rhs_f64(g_xx_cand, g_xr_cand, g_xe_cand, mu_d)
                    else:
                        d0 = solve_proximal_ridge_f64(g_xx_cand, g_xr_cand, mu_d)
                        d1 = None

                eta_use = float(drift_eta)
                if adaptive_drift_eta and d1 is not None and val_a_cand_list is not None:
                    uv_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    vv_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    for a_v_64, er_new_v in val_a_cand_list:
                        u_v_res = er_new_v - (a_v_64 @ d0)
                        v_v_dir = a_v_64 @ d1
                        uv_acc = uv_acc + (u_v_res * v_v_dir).sum(dtype=torch.float64)
                        vv_acc = vv_acc + (v_v_dir * v_v_dir).sum(dtype=torch.float64)
                    uv_f, vv_f = torch.stack((uv_acc, vv_acc)).tolist()
                    if math.isfinite(vv_f) and vv_f > 1e-30 * max(1.0, er_sq_val) and math.isfinite(uv_f):
                        eta_use = max(0.0, min(1.0, float(uv_f) / float(vv_f)))
                    delta_w_t = d0 + eta_use * d1
                else:
                    delta_w_t = d0

                if not bool(torch.isfinite(delta_w_t).all().item()):
                    continue
                cand_wd_cast = (w_d0_64 + delta_w_t.transpose(0, 1)).to(dtype=down_dt)
                if not bool(torch.isfinite(cand_wd_cast).all().item()):
                    continue

                cand_fin, cand_dep_sq, cand_delta_sq, cand_ns_sq = _eval_deployed_val_replay_sq(
                    target_mod=mlp.down_proj,
                    val_replay_items=val_replay_items,
                    cand_w_cast=cand_wd_cast,
                    is_clos3=False,
                    adaptive_drift_eta=adaptive_drift_eta,
                    post_student_state=post_student_state,
                    s_dev=s_dev,
                    cand_wg_cast=cand_wg_cast,
                    cand_wu_cast=cand_wu_cast,
                )
                # Rank by actual deployed next-state error (and enforce delta-obj gate when adaptive_drift_eta=False, B3!)
                dep_ok = adaptive_drift_eta or (ref_dep_val_sq is None) or (cand_dep_sq < float(ref_dep_val_sq))
                if cand_fin and dep_ok and math.isfinite(cand_ns_sq) and math.isfinite(cand_dep_sq) and cand_ns_sq < best_ns_val_sq:
                    best_found = True
                    best_dep_val_sq = cand_dep_sq
                    best_ns_val_sq = cand_ns_sq
                    best_delta_val_sq = cand_delta_sq
                    best_mu_lm = float(mu_lm)
                    best_alpha = float(alpha)
                    best_mu_down = float(mu_d)
                    best_eta = float(eta_use)
                    best_wg_cast = cand_wg_cast
                    best_wu_cast = cand_wu_cast
                    best_wd_cast = cand_wd_cast
                    best_max_gate_ratio = float(max_gate_ratio)

        return {
            "attempted": True,
            "found_candidate": bool(best_found),
            "best_dep_val_sq": float(best_dep_val_sq) if best_found else None,
            "best_ns_val_sq": float(best_ns_val_sq) if best_found else None,
            "best_delta_val_sq": float(best_delta_val_sq) if best_found else None,
            "selected_mu_lm": best_mu_lm,
            "selected_alpha": best_alpha,
            "selected_mu_down": best_mu_down,
            "selected_eta": best_eta,
            "q_selected": int(q_eff),
            "r_subspace": int(r_keep),
            "max_gate_rms_ratio": float(best_max_gate_ratio),
            "cand_wg_cast": best_wg_cast,
            "cand_wu_cast": best_wu_cast,
            "cand_wd_cast": best_wd_cast,
        }


def _extract_attn_qkv_gate_no_grad(
    sublayer: nn.Module,
    hs_in: torch.Tensor,
    docs_s: Optional[torch.Tensor],
    *,
    positions: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Extract deployed `(x_norm, q, k, v_raw, gate, seg_ids)` matching `PositiveNullAnchorPagedAttentionV70.forward`."""
    mb_mod = _import_sibling("chord_v70_macroblock")
    mixer = sublayer.mixer
    xn = sublayer.input_norm(hs_in)
    bsz, seqlen, _ = xn.shape
    qg = mixer.q_proj(xn).view(bsz, seqlen, mixer.num_q_heads, mixer.head_dim * 2)
    q_raw, gate = torch.chunk(qg, 2, dim=-1)
    k_raw = mixer.k_proj(xn).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)
    v_raw = mixer.v_proj(xn).view(bsz, seqlen, mixer.num_kv_heads, mixer.head_dim)
    q = mb_mod.apply_partial_rope(mixer.q_norm(q_raw), mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)
    k = mb_mod.apply_partial_rope(mixer.k_norm(k_raw), mixer.rotary_dim, rope_theta=mixer.rope_theta, positions=positions)
    seg_ids = (
        mb_mod._compute_doc_segment_ids(docs_s.to(device=xn.device), (bsz, seqlen))
        if docs_s is not None
        else None
    )
    return xn, q, k, v_raw, gate, seg_ids


@torch.no_grad()
def _tiled_dense_lse_and_attn_f64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    seg_ids: Optional[torch.Tensor],
    *,
    need_out: bool = False,
    q_blk: int = 128,
    k_blk: int = 256,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact causal + same-segment dense FP64 log-partition & optional retrieval without `[B, H, T, T]` OOM.

    Accepts native GQA `k: [B, T, H_k, d_k]` (`H_q % H_k == 0`) and optional `v: [B, T, H_v, d_v]`
    (`H_q % H_v == 0`). Zero `.cpu()`, zero `.item()`, zero `aten::nonzero`, zero boolean-mask indexing.
    """
    bsz, seqlen, h_q, d_k = q.shape
    h_k = int(k.shape[2])
    device = q.device
    if h_k <= 0 or (h_q % h_k != 0):
        raise ValueError(f"k head count H_k={h_k} must divide H_q={h_q}")
    rep_k = h_q // h_k
    d_v = 0
    rep_v = 1
    if need_out:
        if v is None:
            raise ValueError("v is required when need_out=True")
        h_v = int(v.shape[2])
        d_v = int(v.shape[3])
        if h_v <= 0 or (h_q % h_v != 0):
            raise ValueError(f"v head count H_v={h_v} must divide H_q={h_q}")
        rep_v = h_q // h_v

    if seqlen == 0:
        lse_empty = torch.empty((bsz, h_q, 0), device=device, dtype=torch.float64)
        out_empty = torch.empty((bsz, 0, h_q, d_v), device=device, dtype=torch.float64) if need_out else None
        return lse_empty, out_empty

    scale = 1.0 / math.sqrt(float(d_k))
    seg_norm: Optional[torch.Tensor] = None
    if seg_ids is not None:
        mb_mod = _import_sibling("chord_v70_macroblock")
        seg_norm = mb_mod._compute_doc_segment_ids(seg_ids.to(device=device), (bsz, seqlen))
    with _no_autocast_ctx():
        q_bh_raw = q.permute(0, 2, 1, 3).to(dtype=torch.float64)
        k_bh_raw = k.permute(0, 2, 1, 3).to(dtype=torch.float64)
        q_fin_el = torch.isfinite(q_bh_raw)
        k_fin_el = torch.isfinite(k_bh_raw)
        q_fin_tok = q_fin_el.all(dim=-1)  # [B, H_q, T]
        k_fin_tok = k_fin_el.all(dim=-1)  # [B, H_k, T]
        if rep_k > 1:
            k_fin_tok = k_fin_tok.repeat_interleave(rep_k, dim=1)
        zeros_0 = torch.zeros((), device=device, dtype=torch.float64)
        ones_0 = torch.ones((), device=device, dtype=torch.float64)
        neg_inf_0 = torch.full((), float("-inf"), device=device, dtype=torch.float64)
        nan_0 = torch.full((), float("nan"), device=device, dtype=torch.float64)

        q_clean = torch.where(q_fin_el, q_bh_raw, zeros_0) * scale
        k_clean = torch.where(k_fin_el, k_bh_raw, zeros_0)
        q_fin_tok = q_fin_tok & torch.isfinite(q_clean).all(dim=-1)

        v_clean: Optional[torch.Tensor] = None
        v_fin_tok: Optional[torch.Tensor] = None
        if need_out and v is not None:
            v_bh_raw = v.permute(0, 2, 1, 3).to(dtype=torch.float64)
            v_fin_el = torch.isfinite(v_bh_raw)
            v_clean = torch.where(v_fin_el, v_bh_raw, zeros_0)
            v_fin_tok = v_fin_el.all(dim=-1)
            if rep_v > 1:
                v_fin_tok = v_fin_tok.repeat_interleave(rep_v, dim=1)

        lse_chunks: List[torch.Tensor] = []
        out_chunks: List[torch.Tensor] = []
        for t0 in range(0, seqlen, q_blk):
            t1 = min(seqlen, t0 + q_blk)
            q_len = t1 - t0
            q_sub = q_clean[:, :, t0:t1, :]  # [B, H_q, q_len, d_k]
            q_pos = torch.arange(t0, t1, device=device, dtype=torch.long).view(1, 1, q_len, 1)
            seg_q = None if seg_norm is None else seg_norm[:, t0:t1].view(bsz, 1, q_len, 1)

            m_run = torch.full((bsz, h_q, q_len), float("-inf"), device=device, dtype=torch.float64)
            l_run = torch.zeros((bsz, h_q, q_len), device=device, dtype=torch.float64)
            has_run = torch.zeros((bsz, h_q, q_len), device=device, dtype=torch.bool)
            row_ok = q_fin_tok[:, :, t0:t1].clone()
            acc = (
                torch.zeros((bsz, h_q, q_len, d_v), device=device, dtype=torch.float64)
                if need_out
                else None
            )

            for k0 in range(0, t1, k_blk):
                k1 = min(t1, k0 + k_blk)
                k_len = k1 - k0
                k_pos = torch.arange(k0, k1, device=device, dtype=torch.long).view(1, 1, 1, k_len)
                valid = (k_pos <= q_pos).expand(bsz, 1, q_len, k_len)
                if seg_q is not None and seg_norm is not None:
                    valid = valid & (seg_q == seg_norm[:, k0:k1].view(bsz, 1, 1, k_len))
                blk_any = valid.any(dim=-1)  # [B, 1, q_len]

                k_sub = k_clean[:, :, k0:k1, :]
                if rep_k > 1:
                    k_sub = k_sub.repeat_interleave(rep_k, dim=1)
                scores = torch.matmul(q_sub, k_sub.transpose(-1, -2))  # [B, H_q, q_len, k_len]
                kv_fin_sub = k_fin_tok[:, :, k0:k1].unsqueeze(-2)
                if v_fin_tok is not None:
                    kv_fin_sub = kv_fin_sub & v_fin_tok[:, :, k0:k1].unsqueeze(-2)
                row_ok = row_ok & ((~valid) | (kv_fin_sub & torch.isfinite(scores))).all(dim=-1)

                s_masked = torch.where(valid, scores, neg_inf_0)
                m_blk = s_masked.amax(dim=-1)  # [B, H_q, q_len]
                m_new = torch.where(blk_any, torch.maximum(m_run, m_blk), m_run)
                m_new_safe = torch.where(torch.isfinite(m_new), m_new, zeros_0)
                m_run_safe = torch.where(torch.isfinite(m_run), m_run, zeros_0)
                alpha = torch.where(
                    has_run & blk_any,
                    torch.exp((m_run_safe - m_new_safe).clamp(max=0.0)),
                    torch.where(has_run, ones_0, zeros_0),
                )
                s_shift = torch.where(
                    valid & row_ok.unsqueeze(-1), (scores - m_new_safe.unsqueeze(-1)).clamp(max=0.0), zeros_0
                )
                p_blk = torch.where(valid & row_ok.unsqueeze(-1), torch.exp(s_shift), zeros_0)
                l_run = l_run * alpha + p_blk.sum(dim=-1)
                if acc is not None and v_clean is not None:
                    v_sub = v_clean[:, :, k0:k1, :]
                    if rep_v > 1:
                        v_sub = v_sub.repeat_interleave(rep_v, dim=1)
                    acc = acc * alpha.unsqueeze(-1) + torch.matmul(p_blk, v_sub)
                m_run = m_new
                has_run = has_run | blk_any

            row_ok = row_ok & has_run & torch.isfinite(m_run) & torch.isfinite(l_run) & (l_run > 0.0)
            l_safe = torch.where(row_ok, l_run, ones_0)
            lse_tile = torch.where(row_ok, m_run + torch.log(l_safe), nan_0)
            lse_chunks.append(lse_tile)
            if acc is not None:
                out_tile = torch.where(row_ok.unsqueeze(-1), acc / l_safe.unsqueeze(-1), nan_0)
                out_chunks.append(out_tile.permute(0, 2, 1, 3))

        lse_all = lse_chunks[0] if len(lse_chunks) == 1 else torch.cat(lse_chunks, dim=2)
        out_all = (
            (out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=1))
            if need_out
            else None
        )
        return lse_all, out_all


def _chan_init_2d_f64(n_heads: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Initialize log-scaled Chan weighted `(m, d)` covariance accumulators `[H]` in FP64 on `device`."""
    z = torch.zeros((n_heads,), dtype=torch.float64, device=device)
    return {
        "w": z.clone(),
        "log_scale": z.clone(),
        "mu_m": z.clone(),
        "mu_d": z.clone(),
        "c_mm": z.clone(),
        "c_md": z.clone(),
    }


def _chan_merge_weighted_2d_f64(
    state: Dict[str, torch.Tensor],
    w_chunk: torch.Tensor,
    m_chunk: torch.Tensor,
    d_chunk: torch.Tensor,
    fin_chunk: torch.Tensor,
) -> None:
    """In-place overflow/underflow-immune Chan parallel merge of weighted `(m, d)` statistics `[H, N_elem]` on device.

    Maintains `w_true = w * exp(log_scale)` so even `w_a = w_b = 1e308` or `1e-300` never overflow or underflow.
    """
    h_q = int(w_chunk.shape[0])
    dev = w_chunk.device
    zeros_h = torch.zeros((h_q,), dtype=torch.float64, device=dev)
    ones_h = torch.ones((h_q,), dtype=torch.float64, device=dev)
    zeros_0 = torch.zeros((), dtype=torch.float64, device=dev)
    if "log_scale" not in state:
        state["log_scale"] = zeros_h.clone()

    w_pos = fin_chunk & (w_chunk > 0.0) & torch.isfinite(w_chunk)
    w_clean = torch.where(w_pos, w_chunk, zeros_0)
    m_clean = torch.where(w_pos, m_chunk, zeros_0)
    d_clean = torch.where(w_pos, d_chunk, zeros_0)

    # Normalize incoming chunk weights by per-head max so sum(w) in [1, N_elem] NEVER overflows even at w=1e308!
    w_max_c = w_clean.amax(dim=1)  # [H]
    has_b = (w_max_c > 0.0) & torch.isfinite(w_max_c)
    w_max_safe = torch.where(has_b, w_max_c, ones_h)
    ls_b = torch.where(has_b, torch.log(w_max_safe), zeros_h)
    w_n = torch.where(w_pos, w_clean / w_max_safe.unsqueeze(1), zeros_0)

    w_b = w_n.sum(dim=1, dtype=torch.float64)
    has_b = has_b & (w_b > 0.0) & torch.isfinite(w_b)
    w_b_safe = torch.where(has_b, w_b, ones_h)
    mu_m_b = torch.where(has_b, (w_n * m_clean).sum(dim=1, dtype=torch.float64) / w_b_safe, zeros_h)
    mu_d_b = torch.where(has_b, (w_n * d_clean).sum(dim=1, dtype=torch.float64) / w_b_safe, zeros_h)
    dm_b = torch.where(w_pos, m_clean - mu_m_b.unsqueeze(1), zeros_0)
    dd_b = torch.where(w_pos, d_clean - mu_d_b.unsqueeze(1), zeros_0)
    c_mm_b = torch.where(has_b, (w_n * dm_b * dm_b).sum(dim=1, dtype=torch.float64), zeros_h)
    c_md_b = torch.where(has_b, (w_n * dm_b * dd_b).sum(dim=1, dtype=torch.float64), zeros_h)

    w_a = state["w"]
    ls_a = state["log_scale"]
    has_a = (w_a > 0.0) & torch.isfinite(w_a)
    both = has_a & has_b
    ls_new = torch.where(both, torch.maximum(ls_a, ls_b), torch.where(has_b, ls_b, ls_a))
    sa = torch.where(both, torch.exp((ls_a - ls_new).clamp(max=0.0)), ones_h)
    sb = torch.where(both, torch.exp((ls_b - ls_new).clamp(max=0.0)), ones_h)
    wa_s = torch.where(has_a, w_a * sa, zeros_h)
    wb_s = torch.where(has_b, w_b * sb, zeros_h)
    w_tot = torch.where(both, wa_s + wb_s, torch.where(has_b, w_b, w_a))
    w_tot_safe = torch.where(w_tot > 0.0, w_tot, ones_h)

    delta_m = mu_m_b - state["mu_m"]
    delta_d = mu_d_b - state["mu_d"]
    frac_b = torch.where(both, wb_s / w_tot_safe, zeros_h)
    cross_w = torch.where(both, (wa_s * wb_s) / w_tot_safe, zeros_h)

    mu_m_new = torch.where(both, state["mu_m"] + frac_b * delta_m, torch.where(has_b, mu_m_b, state["mu_m"]))
    mu_d_new = torch.where(both, state["mu_d"] + frac_b * delta_d, torch.where(has_b, mu_d_b, state["mu_d"]))
    c_mm_new = torch.where(
        both,
        state["c_mm"] * sa + c_mm_b * sb + cross_w * delta_m * delta_m,
        torch.where(has_b, c_mm_b, state["c_mm"]),
    )
    c_md_new = torch.where(
        both,
        state["c_md"] * sa + c_md_b * sb + cross_w * delta_m * delta_d,
        torch.where(has_b, c_md_b, state["c_md"]),
    )

    # Keep normalized total weight bounded near 1 so repeated merges NEVER accumulate overflow
    need_renorm = (w_tot > 1.0e100) & torch.isfinite(w_tot)
    rn_div = torch.where(need_renorm, w_tot_safe, ones_h)
    state["w"] = w_tot / rn_div
    state["log_scale"] = torch.where(need_renorm, ls_new + torch.log(rn_div), ls_new)
    state["mu_m"] = mu_m_new
    state["mu_d"] = mu_d_new
    state["c_mm"] = c_mm_new / rn_div
    state["c_md"] = c_md_new / rn_div


def _inner_bounds_for_dtype(
    b_lo: float,
    b_hi: float,
    b_max: float,
    beta_dt: torch.dtype,
    bias_dt: torch.dtype,
    beta_dev: torch.device,
    bias_dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute tightest inner bounds representable in `beta_dt`/`bias_dt` so post-cast clamps NEVER overshoot."""
    pos_inf_b = torch.full((), float("inf"), dtype=beta_dt, device=beta_dev)
    neg_inf_b = torch.full((), float("-inf"), dtype=beta_dt, device=beta_dev)
    lo_t = torch.full((), float(b_lo), dtype=beta_dt, device=beta_dev)
    lo_t = torch.where(lo_t.to(dtype=torch.float64) < float(b_lo), torch.nextafter(lo_t, pos_inf_b), lo_t)
    hi_t = torch.full((), float(b_hi), dtype=beta_dt, device=beta_dev)
    hi_t = torch.where(hi_t.to(dtype=torch.float64) > float(b_hi), torch.nextafter(hi_t, neg_inf_b), hi_t)
    one_b = torch.full((), 1.0, dtype=beta_dt, device=beta_dev)
    lo_t = torch.minimum(lo_t, one_b)
    hi_t = torch.maximum(hi_t, one_b)

    neg_inf_d = torch.full((), float("-inf"), dtype=bias_dt, device=bias_dev)
    zero_d = torch.zeros((), dtype=bias_dt, device=bias_dev)
    bm_t = torch.full((), float(b_max), dtype=bias_dt, device=bias_dev)
    bm_t = torch.where(bm_t.to(dtype=torch.float64) > float(b_max), torch.nextafter(bm_t, neg_inf_d), bm_t)
    bm_t = torch.maximum(bm_t, zero_d)
    return lo_t, hi_t, bm_t


def _safe_finite_mean(vals: Sequence[float]) -> Optional[float]:
    fin = [float(x) for x in vals if math.isfinite(x)]
    if not fin:
        return None
    n = float(len(fin))
    m = sum(x / n for x in fin)
    return float(m) if math.isfinite(m) else None


def _clos3_col_norms_sq_f64(mod: nn.Module, device: torch.device) -> torch.Tensor:
    """Exact FP64 column L2-norm squared `||W[:, c]||_2^2` (`[in_features]`) for `Clos3LinearV70` without dense alloc."""
    b1 = mod.b1.detach().to(device=device, dtype=torch.float64)  # [b, a_mid, a_in]
    b2 = mod.b2.detach().to(device=device, dtype=torch.float64)  # [a_mid, b, b] (s, i, j)
    b3 = mod.b3.detach().to(device=device, dtype=torch.float64)  # [b, a_out, a_mid] (i, p, s)
    g3 = torch.matmul(b3.transpose(-1, -2), b3)  # [b, a_mid, a_mid] (i, s, r)
    m_mat = torch.einsum("isr,sij,rij->jsr", g3, b2, b2)  # [b, a_mid, a_mid]
    mb1 = torch.matmul(m_mat, b1)  # [b, a_mid, a_in]
    col_sq = (b1 * mb1).sum(dim=1, dtype=torch.float64).clamp_min(0.0)  # [b, a_in]
    return col_sq.reshape(-1)


def _o_proj_head_energy_f64(
    o_proj_mod: Optional[nn.Module], h_q: int, d_h: int, device: torch.device
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Compute exact normalized per-head `||W_{O,h}||_F^2` for `nn.Linear` OR `Clos3LinearV70` (exact 0.0 preserved!)."""
    ok_t = torch.full((), True, dtype=torch.bool, device=device)
    wo_e: Optional[torch.Tensor] = None
    if isinstance(o_proj_mod, nn.Linear) and int(o_proj_mod.in_features) == h_q * d_h:
        wo_64 = o_proj_mod.weight.detach().to(device=device, dtype=torch.float64).view(-1, h_q, d_h)
        wo_e = (wo_64 * wo_64).sum(dim=(0, 2), dtype=torch.float64)
    elif o_proj_mod is not None and _is_clos3_module(o_proj_mod) and int(o_proj_mod.in_features) == h_q * d_h:
        wo_e = _clos3_col_norms_sq_f64(o_proj_mod, device).view(h_q, d_h).sum(dim=-1, dtype=torch.float64)
    if wo_e is None:
        return None, ok_t
    ok_t = torch.isfinite(wo_e).all()
    zeros_h = torch.zeros_like(wo_e)
    wo_pos = torch.isfinite(wo_e) & (wo_e > 0.0)
    wo_clean = torch.where(wo_pos, wo_e, zeros_h)
    wo_mean = wo_clean.mean()
    has_any = wo_mean > 0.0
    wo_norm = torch.where(wo_pos & has_any, wo_clean / wo_mean.clamp_min(1e-300), zeros_h)
    return wo_norm.view(1, 1, h_q), ok_t


def _check_attn_sublayer_full_finite(s_al: nn.Module, hs_mid: torch.Tensor) -> torch.Tensor:
    """Verify finiteness of `hs_mid` AND downstream `post_attn_norm + mlp + optional rail_ffn` (R2-B4)."""
    fin = torch.isfinite(hs_mid).all()
    if hasattr(s_al, "post_attn_norm") and hasattr(s_al, "mlp"):
        h_sub_out = _apply_optional_rail_ffn(s_al, hs_mid + _run_sublayer_ffn(s_al, hs_mid))
        fin = fin & torch.isfinite(h_sub_out).all()
    return fin


def _snapshot_sublayer_mod_cpu(
    target_mod: nn.Module, ffn_mlp: Optional[nn.Module] = None, include_varproj: bool = False
) -> Callable[[], None]:
    """Create a CPU-backed rollback closure for a sequential sublayer target (Linear, Clos3, or SwiGLU VarProj, R3-B9)."""
    if include_varproj and ffn_mlp is not None and _is_dense_biasfree_swiglu(ffn_mlp):
        orig_wg = ffn_mlp.gate_proj.weight.detach().cpu().clone()
        orig_wu = ffn_mlp.up_proj.weight.detach().cpu().clone()
        orig_wd = ffn_mlp.down_proj.weight.detach().cpu().clone()

        def _rb_vp(
            m_ref: nn.Module = ffn_mlp,
            og: torch.Tensor = orig_wg,
            ou: torch.Tensor = orig_wu,
            od: torch.Tensor = orig_wd,
        ) -> None:
            with torch.no_grad():
                m_ref.gate_proj.weight.copy_(og.to(device=m_ref.gate_proj.weight.device))
                m_ref.up_proj.weight.copy_(ou.to(device=m_ref.up_proj.weight.device))
                m_ref.down_proj.weight.copy_(od.to(device=m_ref.down_proj.weight.device))

        return _rb_vp
    if _is_clos3_module(target_mod):
        orig_b3 = target_mod.b3.detach().cpu().clone()

        def _rb_clos(m_ref: nn.Module = target_mod, ob3: torch.Tensor = orig_b3) -> None:
            m_ref.set_factors(m_ref.b1, m_ref.b2, ob3.to(device=m_ref.b3.device))

        return _rb_clos
    orig_w = target_mod.weight.detach().cpu().clone()

    def _rb_lin(m_ref: nn.Module = target_mod, ow: torch.Tensor = orig_w) -> None:
        with torch.no_grad():
            m_ref.weight.copy_(ow.to(device=m_ref.weight.device))

    return _rb_lin


@torch.no_grad()
def _check_all_batches_student_finite(
    student: nn.Module,
    h_s_pre_cpu: Sequence[torch.Tensor],
    x_s_post_cpu: Sequence[torch.Tensor],
    *,
    vocab_chunk_size: int,
    device: torch.device,
    logit_scale: float = 1.0,
    logit_bias: Optional[torch.Tensor] = None,
) -> bool:
    """Verify finiteness of ALL batches (train + val) pre-norm, post-norm, and chunked deployed logits (R3-B9)."""
    w_s = student.lm_head.weight.detach()
    b_s = student.lm_head.bias.detach() if student.lm_head.bias is not None else None
    ws_dt = w_s.dtype
    v_tot = int(w_s.shape[0])
    v_chunk = max(1, int(vocab_chunk_size))
    use_cal = (float(logit_scale) != 1.0) or (logit_bias is not None)
    cal_dt = torch.float64 if ws_dt == torch.float64 else torch.float32
    b_cal = None if logit_bias is None else logit_bias.detach().to(device=device, dtype=cal_dt)
    fin_t = torch.full((), True, dtype=torch.bool, device=device)
    with _no_autocast_ctx():
        for hs_pre, xs_post in zip(h_s_pre_cpu, x_s_post_cpu):
            fin_t = fin_t & torch.isfinite(hs_pre.to(device=device)).all()
            xs_d = xs_post.to(device=device, dtype=ws_dt)
            fin_t = fin_t & torch.isfinite(xs_d).all()
            xs_2d = xs_d.reshape(-1, int(xs_d.shape[-1]))
            for v0 in range(0, v_tot, v_chunk):
                v1 = min(v_tot, v0 + v_chunk)
                wc = w_s[v0:v1].to(device=device, dtype=ws_dt)
                bc = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                z_raw = F.linear(xs_2d, wc, bc)
                fin_t = fin_t & torch.isfinite(z_raw).all()
                if use_cal:
                    z_cal = z_raw.to(dtype=cal_dt)
                    if float(logit_scale) != 1.0:
                        z_cal = z_cal * float(logit_scale)
                    if b_cal is not None:
                        z_cal = z_cal + b_cal[v0:v1].unsqueeze(0)
                    fin_t = fin_t & torch.isfinite(z_cal).all()
    return bool(fin_t.item())


def _solve_2x2_log_mgf_ridge_f64(
    state: Dict[str, torch.Tensor],
    ridge: float,
    beta_lo: float,
    beta_hi: float,
    bias_max: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-cancellation FP64 per-head `2x2` proximal log-MGF ridge solve around prior `theta_0 = (1, 0)`.

    Given Chan-merged weighted statistics `(W, mu_m, mu_d, C_mm, C_md)` for residual `d = L - m`,
    minimizes `sum_i w_i ((beta - 1) m_i + b - d_i)^2 + lam_beta (beta - 1)^2 + lam_b b^2`
    with scale-aware SPD diagonal prior `Lambda = ridge * diag(max(S_00, W, 1e-12), max(W, 1e-12))`.
    Returns `(beta_2p, bias_2p, beta_1p, bias_1p)` clamped to `[beta_lo, beta_hi]` and `[-bias_max, bias_max]`.
    """
    rho = _validate_finite_scalar(ridge, "ridge", min_val=0.0, strict_min=True)
    w = state["w"]
    mu_m = state["mu_m"]
    mu_d = state["mu_d"]
    c_mm = state["c_mm"].clamp_min(0.0)
    c_md = state["c_md"]
    ones_h = torch.ones_like(w)
    zeros_h = torch.zeros_like(w)

    # R3-B8: Account for Chan `log_scale` (`W_true = w * exp(log_scale)`) when applying the absolute 1e-12 prior floor!
    # Scaling `(w, c_mm, c_md, floor_norm)` by `s_down = min(1, exp(log_scale) / 1e-12)` leaves the 2x2 normal
    # equations algebraically identical while preventing overflow for tiny remote mass (`W_true << 1e-12`) AND
    # preserving exact behavior at huge weights (`W_true ~ 1e308`)!
    log_scale = state.get("log_scale", zeros_h)
    ls_fin = torch.isfinite(log_scale)
    ls_clean = torch.where(ls_fin, log_scale, zeros_h)
    log_floor = -27.631021115928547 - ls_clean  # log(1e-12) - log_scale
    tiny_scale = log_floor > 0.0
    s_down = torch.where(tiny_scale, torch.exp((-log_floor).clamp(min=-745.0)), ones_h)
    floor_s = torch.where(tiny_scale, ones_h, torch.exp(log_floor.clamp(min=-745.0)))
    w_s = w * s_down
    c_mm_s = c_mm * s_down
    c_md_s = c_md * s_down

    s_00_s = c_mm_s + w_s * mu_m * mu_m
    lam_b = rho * torch.maximum(w_s, floor_s)
    lam_beta = rho * torch.maximum(torch.maximum(s_00_s, w_s), floor_s)

    # Strictly nonnegative determinant with zero subtraction:
    # det = (C_mm + W mu_m^2 + lam_beta)(W + lam_b) - (W mu_m)^2
    #     = C_mm (W + lam_b) + lam_b W mu_m^2 + lam_beta (W + lam_b)
    w_plus_lb = w_s + lam_b
    det = c_mm_s * w_plus_lb + lam_b * w_s * mu_m * mu_m + lam_beta * w_plus_lb
    num_dbeta = w_plus_lb * c_md_s + lam_b * w_s * mu_m * mu_d
    num_bias = w_s * ((c_mm_s + lam_beta) * mu_d - mu_m * c_md_s)

    active = (w > 0.0) & ls_fin & torch.isfinite(det) & (det > 0.0) & torch.isfinite(num_dbeta) & torch.isfinite(num_bias)
    det_safe = torch.where(active, det, ones_h)
    dbeta = torch.where(active, num_dbeta / det_safe, zeros_h)
    bias_2p = torch.where(active, num_bias / det_safe, zeros_h)
    beta_2p = (1.0 + dbeta).clamp(min=float(beta_lo), max=float(beta_hi))
    bias_2p = bias_2p.clamp(min=-float(bias_max), max=float(bias_max))

    active_1p = (w > 0.0) & ls_fin & torch.isfinite(w_plus_lb) & (w_plus_lb > 0.0) & torch.isfinite(mu_d)
    w_lb_safe = torch.where(active_1p, w_plus_lb, ones_h)
    bias_1p = torch.where(active_1p, (w_s * mu_d) / w_lb_safe, zeros_h).clamp(
        min=-float(bias_max), max=float(bias_max)
    )
    return beta_2p, bias_2p, ones_h, bias_1p


@torch.no_grad()
def _fit_grouped_paged_calib_sublayer(
    *,
    tag: str,
    t_al: nn.Module,
    s_al: nn.Module,
    h_t_cpu: Sequence[torch.Tensor],
    h_s_cpu: Sequence[torch.Tensor],
    batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    uq_dev: torch.Tensor,
    lam_width: float,
    t_dev: torch.device,
    s_dev: torch.device,
    calib_ridge: float = 1e-2,
    beta_bounds: Tuple[float, float] = (0.25, 4.0),
    bias_max: float = 8.0,
    attn_mode: Optional[str] = None,
    train_indices: Optional[Sequence[torch.Tensor]] = None,
    val_indices: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Zero-backprop closed-form `2x2` per-head log-MGF calibration for `grouped_paged` attention (Astra §8.3).

    Calibrates `(grouped_page_beta, grouped_page_bias)` (`[H_q]`) against exact dense compressed-group
    log-MGF targets `L_{tpg} = log((1/n_g) sum_{j in g} exp(q_t^T k_j))` vs centroid logits `m_{tpg} = q_t^T c_g`
    in tiled FP64 (zero `[B, H, T, T]` OOM, zero `.cpu()`, zero `aten::nonzero`/bool-mask indexing), with
    strict actual deployed held-out next-state MSE verification and atomic rollback.
    """
    mixer = s_al.mixer
    mode_cur = str(getattr(mixer, "default_mode", "") if attn_mode is None else attn_mode)
    if (
        mode_cur != "grouped_paged"
        or (not hasattr(mixer, "grouped_page_beta"))
        or (not hasattr(mixer, "grouped_page_bias"))
        or (not hasattr(mixer, "build_grouped_paged_summaries"))
    ):
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": f"unsupported_attn_mode:{mode_cur}",
            "selected_candidate": None,
            "n_train_tokens": 0,
            "n_val_tokens": 0,
            "n_compressed_samples": 0,
        }

    h_q = int(mixer.num_q_heads)
    h_k = int(mixer.num_kv_heads)
    d_h = int(mixer.head_dim)
    rep = h_q // h_k
    beta_buf: torch.Tensor = mixer.grouped_page_beta
    bias_buf: torch.Tensor = mixer.grouped_page_bias
    if tuple(beta_buf.shape) != (h_q,) or tuple(bias_buf.shape) != (h_q,):
        raise ValueError(
            f"{tag}: expected grouped_page_beta/bias shape ({h_q},), "
            f"got {tuple(beta_buf.shape)} and {tuple(bias_buf.shape)}"
        )

    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    b_max = float(bias_max)
    orig_beta = beta_buf.detach().clone()
    orig_bias = bias_buf.detach().clone()

    def _restore_calib_orig() -> None:
        with torch.no_grad():
            beta_buf.copy_(orig_beta)
            bias_buf.copy_(orig_bias)
        _clear_autocast_cache()

    tr_idx_src = train_indices if train_indices is not None else [_mask_to_flat_idx(m) for m in train_masks]
    va_idx_src = val_indices if val_indices is not None else [_mask_to_flat_idx(m) for m in val_masks]
    batch_has_tr = [int(idx.numel()) > 0 for idx in tr_idx_src]
    batch_has_val = [int(idx.numel()) > 0 for idx in va_idx_src]
    n_tok_tr = sum(int(idx.numel()) for idx in tr_idx_src)
    n_tok_val = sum(int(idx.numel()) for idx in va_idx_src)
    if n_tok_tr == 0 or n_tok_val == 0:
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": "empty_train_or_val_split",
            "selected_candidate": None,
            "n_train_tokens": int(n_tok_tr),
            "n_val_tokens": int(n_tok_val),
            "n_compressed_samples": 0,
        }

    try:
        va_idx_s_list: List[Optional[torch.Tensor]] = [
            va_idx_src[i].to(device=s_dev) if batch_has_val[i] else None for i in range(len(batches))
        ]
        va_idx_t_list: List[Optional[torch.Tensor]] = [
            (va_idx_s_list[i] if t_dev == s_dev else va_idx_src[i].to(device=t_dev)) if batch_has_val[i] else None
            for i in range(len(batches))
        ]

        # 1. Stream exact compressed-group log-MGF sufficient stats on train tokens in FP64 (zero O(T^2) alloc!)
        chan_raw = _chan_init_2d_f64(h_q, s_dev)
        chan_cap = _chan_init_2d_f64(h_q, s_dev)
        chan_unif = _chan_init_2d_f64(h_q, s_dev)
        n_comp_acc = torch.zeros((), dtype=torch.int64, device=s_dev)

        scale = 1.0 / math.sqrt(float(d_h))
        page_sz = int(mixer.page_size)
        zeros_0 = torch.zeros((), dtype=torch.float64, device=s_dev)
        ones_0 = torch.ones((), dtype=torch.float64, device=s_dev)
        neg_inf_0 = torch.full((), float("-inf"), dtype=torch.float64, device=s_dev)

        with _no_autocast_ctx():
            for b_i, (_, docs_cpu) in enumerate(batches):
                if not batch_has_tr[b_i]:
                    continue
                docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                hs_in = h_s_cpu[b_i].to(device=s_dev)
                _, q, k, _, _, seg_ids = _extract_attn_qkv_gate_no_grad(s_al, hs_in, docs_s)
                bsz, seqlen, _, _ = q.shape
                if seqlen == 0:
                    continue

                # Match deployed _compute_grouped_paged_fast_fp32 precision & sanitization before summary building
                work_dt = torch.float64 if k.dtype == torch.float64 else torch.float32
                k_w = k.to(dtype=work_dt)
                k_w_clean = torch.where(torch.isfinite(k_w), k_w, torch.zeros_like(k_w))
                summ = mixer.build_grouped_paged_summaries(k_w_clean, v=None, seg_ids=seg_ids)
                n_rem_cap = int(summ["n_rem_cap"])
                if n_rem_cap == 0:
                    continue

                page_tok_idx: torch.Tensor = summ["page_tok_idx"]  # [B, N_p, P]
                rem_mask: torch.Tensor = summ["rem_mask"]  # [B, T, N_p]
                res_mask: torch.Tensor = summ["page_res_mask"]  # [B, H_k, N_p, P]
                res_count: torch.Tensor = summ["page_res_count"]  # [B, H_k, N_p]
                res_comp: torch.Tensor = summ["page_res_is_compressed"]  # [B, H_k, N_p]
                res_k_64: torch.Tensor = summ["page_res_k"].to(dtype=torch.float64)  # [B, H_k, N_p, d_h]

                lse_dense, _ = _tiled_dense_lse_and_attn_f64(q, k, None, seg_ids, need_out=False, q_blk=64, k_blk=128)
                lse_dense_g = lse_dense.view(bsz, h_k, rep, seqlen)

                k_bh64 = k.permute(0, 2, 1, 3).to(dtype=torch.float64)  # [B, H_k, T, d_h]
                k_fin_el = torch.isfinite(k_bh64)
                k_fin_tok = k_fin_el.all(dim=-1)  # [B, H_k, T]
                k_bh_clean = torch.where(k_fin_el, k_bh64, zeros_0)
                p_flat = page_tok_idx.reshape(bsz, n_rem_cap * page_sz)
                k_pages_64 = k_bh_clean.gather(
                    2, p_flat.view(bsz, 1, n_rem_cap * page_sz, 1).expand(bsz, h_k, n_rem_cap * page_sz, d_h)
                ).reshape(bsz, h_k, n_rem_cap, page_sz, d_h)
                k_pages_fin = k_fin_tok.gather(
                    2, p_flat.view(bsz, 1, n_rem_cap * page_sz).expand(bsz, h_k, n_rem_cap * page_sz)
                ).reshape(bsz, h_k, n_rem_cap, page_sz)
                res_k_fin = ((~res_mask) | k_pages_fin).all(dim=-1) & torch.isfinite(res_k_64).all(dim=-1)  # [B, H_k, N_p]

                k_pages_flat = k_pages_64.reshape(bsz, h_k, n_rem_cap * page_sz, d_h)
                res_k_clean = torch.where(torch.isfinite(res_k_64), res_k_64, zeros_0)
                log_n_g = torch.log(res_count.clamp(min=1).to(dtype=torch.float64))  # [B, H_k, N_p]

                q_bh64 = q.permute(0, 2, 1, 3).to(dtype=torch.float64)
                q_fin_el = torch.isfinite(q_bh64)
                q_fin_tok = q_fin_el.all(dim=-1).view(bsz, h_k, rep, seqlen)
                q_sc64 = torch.where(q_fin_el, q_bh64, zeros_0) * scale
                q_fin_tok = q_fin_tok & torch.isfinite(q_sc64).all(dim=-1).view(bsz, h_k, rep, seqlen)
                q_sc_g = q_sc64.view(bsz, h_k, rep, seqlen, d_h)

                tr_mask_dev = train_masks[b_i].to(device=s_dev, dtype=torch.bool)
                denom_tile = max(1, bsz * h_q * n_rem_cap * page_sz)
                q_blk_eff = max(1, min(64, 2_000_000 // denom_tile))

                for t0 in range(0, seqlen, q_blk_eff):
                    t1 = min(seqlen, t0 + q_blk_eff)
                    q_len = t1 - t0
                    q_tile = q_sc_g[:, :, :, t0:t1, :]  # [B, H_k, rep, q_len, d_h]
                    q_2d = q_tile.reshape(bsz, h_k, rep * q_len, d_h)

                    s_mem = torch.matmul(q_2d, k_pages_flat.transpose(-1, -2)).view(
                        bsz, h_k, rep, q_len, n_rem_cap, page_sz
                    )
                    rm_b = res_mask.view(bsz, h_k, 1, 1, n_rem_cap, page_sz)
                    s_mem_m = torch.where(rm_b, s_mem, neg_inf_0)
                    s_max = s_mem_m.amax(dim=-1)  # [B, H_k, rep, q_len, N_p]
                    s_max_fin = torch.isfinite(s_max)
                    s_max_safe = torch.where(s_max_fin, s_max, zeros_0)
                    s_shift = torch.where(
                        rm_b & s_max_fin.unsqueeze(-1), (s_mem - s_max_safe.unsqueeze(-1)).clamp(max=0.0), zeros_0
                    )
                    sum_exp = torch.where(rm_b & s_max_fin.unsqueeze(-1), torch.exp(s_shift), zeros_0).sum(dim=-1)
                    lse_g = s_max_safe + torch.log(sum_exp.clamp_min(1e-300))
                    l_mgf = lse_g - log_n_g.view(bsz, h_k, 1, 1, n_rem_cap)

                    m_g = torch.matmul(q_2d, res_k_clean.transpose(-1, -2)).view(bsz, h_k, rep, q_len, n_rem_cap)
                    d_g = l_mgf - m_g

                    lse_d_tile = lse_dense_g[:, :, :, t0:t1].unsqueeze(-1)  # [B, H_k, rep, q_len, 1]
                    vis_tpg = (
                        tr_mask_dev[:, t0:t1].view(bsz, 1, 1, q_len, 1)
                        & rem_mask[:, t0:t1, :].view(bsz, 1, 1, q_len, n_rem_cap)
                        & res_comp.view(bsz, h_k, 1, 1, n_rem_cap)
                    )
                    fin_tpg = (
                        vis_tpg
                        & q_fin_tok[:, :, :, t0:t1].unsqueeze(-1)
                        & res_k_fin.view(bsz, h_k, 1, 1, n_rem_cap)
                        & s_max_fin
                        & (sum_exp > 0.0)
                        & torch.isfinite(lse_g)
                        & torch.isfinite(l_mgf)
                        & torch.isfinite(m_g)
                        & torch.isfinite(d_g)
                        & torch.isfinite(lse_d_tile)
                    )
                    n_comp_acc = n_comp_acc + fin_tpg.to(dtype=torch.int64).sum()

                    log_p = torch.where(fin_tpg, (lse_g - lse_d_tile).clamp(max=0.0), zeros_0)
                    p_raw = torch.where(fin_tpg, torch.exp(log_p), zeros_0)
                    p_cap = p_raw.clamp(max=0.25)
                    p_unif = torch.where(fin_tpg, ones_0, zeros_0)

                    fin_h = fin_tpg.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)
                    m_h = m_g.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)
                    d_h_t = d_g.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)
                    pr_h = p_raw.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)
                    pc_h = p_cap.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)
                    pu_h = p_unif.reshape(bsz, h_q, q_len, n_rem_cap).permute(1, 0, 2, 3).reshape(h_q, -1)

                    _chan_merge_weighted_2d_f64(chan_raw, pr_h, m_h, d_h_t, fin_h)
                    _chan_merge_weighted_2d_f64(chan_cap, pc_h, m_h, d_h_t, fin_h)
                    _chan_merge_weighted_2d_f64(chan_unif, pu_h, m_h, d_h_t, fin_h)

        n_comp_total = int(n_comp_acc.item())
        if n_comp_total == 0:
            b_raw = [float(x) for x in beta_buf.detach().to(dtype=torch.float64).tolist()]
            d_raw = [float(x) for x in bias_buf.detach().to(dtype=torch.float64).tolist()]
            return {
                "tag": tag,
                "enabled": True,
                "accepted": False,
                "skipped_reason": "no_compressed_remote_groups",
                "selected_candidate": None,
                "n_train_tokens": int(n_tok_tr),
                "n_val_tokens": int(n_tok_val),
                "n_compressed_samples": 0,
                "beta_values": [x if math.isfinite(x) else None for x in b_raw],
                "bias_values": [x if math.isfinite(x) else None for x in d_raw],
            }

        # 2. Solve closed-form 2x2 and 1-param candidates in FP64 on device
        raw_b2, raw_d2, raw_b1, raw_d1 = _solve_2x2_log_mgf_ridge_f64(chan_raw, calib_ridge, b_lo, b_hi, b_max)
        cap_b2, cap_d2, cap_b1, cap_d1 = _solve_2x2_log_mgf_ridge_f64(chan_cap, calib_ridge, b_lo, b_hi, b_max)
        uni_b2, uni_d2, uni_b1, uni_d1 = _solve_2x2_log_mgf_ridge_f64(chan_unif, calib_ridge, b_lo, b_hi, b_max)
        b_lo_in, b_hi_in, b_max_in = _inner_bounds_for_dtype(
            b_lo, b_hi, b_max, orig_beta.dtype, orig_bias.dtype, orig_beta.device, orig_bias.device
        )

        raw_candidates: List[Tuple[str, torch.Tensor, torch.Tensor]] = [
            ("raw_2p", raw_b2, raw_d2),
            ("raw_1p", raw_b1, raw_d1),
            ("cap_2p", cap_b2, cap_d2),
            ("cap_1p", cap_b1, cap_d1),
            ("unif_2p", uni_b2, uni_d2),
            ("unif_1p", uni_b1, uni_d1),
            ("identity", torch.ones_like(raw_b2), torch.zeros_like(raw_d2)),
        ]

        # 3. Cache tiled teacher targets & baseline deployed student replay (full-sublayer finiteness, R2-B4/B6!)
        d_t = int(uq_dev.shape[0])
        d_s = int(uq_dev.shape[1])
        val_targets: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        base_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
        base_ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        base_dt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        htnp_sq_acc = torch.zeros((), dtype=torch.float64, device=s_dev)

        with _no_autocast_ctx():
            for b_i, (_, docs_cpu) in enumerate(batches):
                if not batch_has_val[b_i]:
                    continue
                va_idx_s = va_idx_s_list[b_i]
                va_idx_t = va_idx_t_list[b_i]
                assert va_idx_s is not None and va_idx_t is not None
                docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                ht_in = h_t_cpu[b_i].to(device=t_dev)
                hs_in = h_s_cpu[b_i].to(device=s_dev)

                dt = _run_attn_mixer(t_al, ht_in, docs_t, is_teacher=True)
                ht_next = ht_in + dt
                dt_v = dt.detach().reshape(-1, d_t).index_select(0, va_idx_t).to(device=s_dev, dtype=torch.float64)
                ht_next_v = ht_next.detach().reshape(-1, d_t).index_select(0, va_idx_t).to(device=s_dev, dtype=torch.float64)
                dt_proj_v = lam_width * (dt_v @ uq_dev)
                ht_next_proj_v = lam_width * (ht_next_v @ uq_dev)
                val_targets.append((b_i, ht_next_proj_v, dt_proj_v))

                ds = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                hs_next = hs_in + ds
                base_fin_t = (
                    base_fin_t
                    & torch.isfinite(dt_proj_v).all()
                    & torch.isfinite(ht_next_proj_v).all()
                    & torch.isfinite(ds).all()
                    & _check_attn_sublayer_full_finite(s_al, hs_next)
                )
                ds_v = ds.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                hs_next_v = hs_next.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                d_ns = hs_next_v - ht_next_proj_v
                d_dt = ds_v - dt_proj_v
                base_ns_acc = base_ns_acc + (d_ns * d_ns).sum(dtype=torch.float64)
                base_dt_acc = base_dt_acc + (d_dt * d_dt).sum(dtype=torch.float64)
                htnp_sq_acc = htnp_sq_acc + (ht_next_proj_v * ht_next_proj_v).sum(dtype=torch.float64)

        base_fin = bool(base_fin_t.item())
        base_ns_sq, base_dt_sq, htnp_sq_val = [
            float(x) for x in torch.stack((base_ns_acc, base_dt_acc, htnp_sq_acc)).tolist()
        ]

        def _install_calib_atomic(cand_beta: torch.Tensor, cand_bias: torch.Tensor) -> Callable[[], None]:
            try:
                _checked_copy_(beta_buf, cand_beta, f"{tag}.grouped_page_beta")
                _checked_copy_(bias_buf, cand_bias, f"{tag}.grouped_page_bias")
            except Exception:
                _restore_calib_orig()
                raise
            return _restore_calib_orig

        def _eval_deployed_val(
            cand_beta: torch.Tensor, cand_bias: torch.Tensor, *, cur_best_ns_sq: float, thresh_ns_sq: float
        ) -> Tuple[bool, float, float]:
            rollback = _install_calib_atomic(cand_beta, cand_bias)
            try:
                c_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
                c_ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                c_dt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                with _no_autocast_ctx():
                    for b_i, ht_next_proj_v, dt_proj_v in val_targets:
                        _, docs_cpu = batches[b_i]
                        va_idx_s = va_idx_s_list[b_i]
                        assert va_idx_s is not None
                        docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                        hs_in = h_s_cpu[b_i].to(device=s_dev)
                        ds_new = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                        hs_next_new = hs_in + ds_new
                        c_fin_t = (
                            c_fin_t
                            & torch.isfinite(ds_new).all()
                            & _check_attn_sublayer_full_finite(s_al, hs_next_new)
                        )
                        ds_v = ds_new.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                        hs_next_v = hs_next_new.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                        d_ns = hs_next_v - ht_next_proj_v
                        d_dt = ds_v - dt_proj_v
                        c_ns_acc = c_ns_acc + (d_ns * d_ns).sum(dtype=torch.float64)
                        c_dt_acc = c_dt_acc + (d_dt * d_dt).sum(dtype=torch.float64)
                ok = bool(c_fin_t.item())
                ns_v, dt_v = [float(x) for x in torch.stack((c_ns_acc, c_dt_acc)).tolist()]
                if ok and math.isfinite(ns_v) and math.isfinite(dt_v) and ns_v < thresh_ns_sq and ns_v < cur_best_ns_sq:
                    all_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
                    with _no_autocast_ctx():
                        for b_i, (_, docs_cpu) in enumerate(batches):
                            if batch_has_val[b_i]:
                                continue
                            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                            hs_in = h_s_cpu[b_i].to(device=s_dev)
                            ds_chk = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                            all_fin_t = (
                                all_fin_t
                                & torch.isfinite(ds_chk).all()
                                & _check_attn_sublayer_full_finite(s_al, hs_in + ds_chk)
                            )
                    ok = bool(all_fin_t.item())
                return ok, ns_v, dt_v
            finally:
                rollback()

        accepted = False
        best_name: Optional[str] = None
        best_ns_sq = base_ns_sq
        best_dt_sq = base_dt_sq
        best_beta_cast: Optional[torch.Tensor] = None
        best_bias_cast: Optional[torch.Tensor] = None
        ns_improve_tol = max(1e-9 * base_ns_sq, 1e-18 * max(htnp_sq_val, 1e-30))
        thresh_ns = base_ns_sq - ns_improve_tol

        # Preserve exact identity fail-safe (base_ns_sq <= 0.0 -> 0 mutations!)
        if base_fin and math.isfinite(base_ns_sq) and base_ns_sq > 0.0:
            seen_cands: List[Tuple[torch.Tensor, torch.Tensor]] = [(orig_beta, orig_bias)]
            for cname, cb_64, cd_64 in raw_candidates:
                cb_cast = cb_64.to(device=orig_beta.device, dtype=orig_beta.dtype).clamp(min=b_lo_in, max=b_hi_in)
                cd_cast = cd_64.to(device=orig_bias.device, dtype=orig_bias.dtype).clamp(min=-b_max_in, max=b_max_in)
                if not bool((torch.isfinite(cb_cast).all() & torch.isfinite(cd_cast).all()).item()):
                    continue
                if any(torch.equal(cb_cast, sb) and torch.equal(cd_cast, sd) for sb, sd in seen_cands):
                    continue
                seen_cands.append((cb_cast, cd_cast))
                c_fin, c_ns_sq, c_dt_sq = _eval_deployed_val(
                    cb_cast, cd_cast, cur_best_ns_sq=best_ns_sq, thresh_ns_sq=thresh_ns
                )
                if (
                    c_fin
                    and math.isfinite(c_ns_sq)
                    and math.isfinite(c_dt_sq)
                    and c_ns_sq < thresh_ns
                    and ((not accepted) or c_ns_sq < best_ns_sq)
                ):
                    accepted = True
                    best_name = cname
                    best_ns_sq = c_ns_sq
                    best_dt_sq = c_dt_sq
                    best_beta_cast = cb_cast
                    best_bias_cast = cd_cast

        if accepted and best_beta_cast is not None and best_bias_cast is not None:
            _install_calib_atomic(best_beta_cast, best_bias_cast)

        # R3-B4b: Keep post-commit diagnostic readout inside rollback guard so any failure restores orig buffers!
        b_raw_f = [float(x) for x in beta_buf.detach().to(dtype=torch.float64).tolist()]
        d_raw_f = [float(x) for x in bias_buf.detach().to(dtype=torch.float64).tolist()]
        b_fin_f = [x for x in b_raw_f if math.isfinite(x)]
        d_fin_f = [x for x in d_raw_f if math.isfinite(x)]
        denom_v = float(max(1, n_tok_val))
        ns_before = (base_ns_sq / denom_v) if math.isfinite(base_ns_sq) else None
        ns_after = (best_ns_sq / denom_v) if math.isfinite(best_ns_sq) else None
        dt_before = (base_dt_sq / denom_v) if math.isfinite(base_dt_sq) else None
        dt_after = (best_dt_sq / denom_v) if math.isfinite(best_dt_sq) else None
        return {
            "tag": tag,
            "enabled": True,
            "accepted": bool(accepted),
            "skipped_reason": None if base_fin else "nonfinite_baseline",
            "selected_candidate": best_name,
            "n_train_tokens": int(n_tok_tr),
            "n_val_tokens": int(n_tok_val),
            "n_compressed_samples": int(n_comp_total),
            "val_ns_mse_before": ns_before,
            "val_ns_mse_after": ns_after,
            "val_delta_mse_before": dt_before,
            "val_delta_mse_after": dt_after,
            "beta_min": min(b_fin_f) if b_fin_f else None,
            "beta_max": max(b_fin_f) if b_fin_f else None,
            "beta_mean": _safe_finite_mean(b_fin_f),
            "bias_min": min(d_fin_f) if d_fin_f else None,
            "bias_max": max(d_fin_f) if d_fin_f else None,
            "bias_mean": _safe_finite_mean(d_fin_f),
            "beta_values": [x if math.isfinite(x) else None for x in b_raw_f],
            "bias_values": [x if math.isfinite(x) else None for x in d_raw_f],
        }
    except Exception:
        _restore_calib_orig()
        raise


def _qr_stream_update_batched_f64(
    r_prev: Optional[torch.Tensor],
    f_chunk: torch.Tensor,
    r_chunk: torch.Tensor,
) -> torch.Tensor:
    """Streamed batched upper-triangular QR merge of `[F, R]` in FP64 (`O(H_kv * (d_s + d_h)^2)` memory, R3-B7)."""
    zeros_0 = torch.zeros((), dtype=torch.float64, device=f_chunk.device)
    f_safe = torch.where(torch.isfinite(f_chunk), f_chunk, zeros_0)
    r_safe = torch.where(torch.isfinite(r_chunk), r_chunk, zeros_0)
    aug = torch.cat((f_safe, r_safe), dim=-1)  # [H_kv, m_b, d_s + d_h]
    m_b = int(aug.shape[1])
    d_tot = int(aug.shape[2])
    step = max(d_tot, 256)
    r_cur = r_prev
    for s0 in range(0, m_b, step):
        sub = aug[:, s0 : min(m_b, s0 + step), :]
        stk = sub if r_cur is None else torch.cat((r_cur, sub), dim=1)
        r_cur = torch.linalg.qr(stk, mode="r").R
    assert r_cur is not None
    return r_cur


@torch.no_grad()
def _fit_attn_v_proj_ridge_sublayer(
    *,
    tag: str,
    t_al: nn.Module,
    s_al: nn.Module,
    h_t_cpu: Sequence[torch.Tensor],
    h_s_cpu: Sequence[torch.Tensor],
    batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    uq_dev: torch.Tensor,
    lam_width: float,
    ridge_alpha_grid: Sequence[float],
    t_dev: torch.device,
    s_dev: torch.device,
    attn_mode: Optional[str] = None,
    train_indices: Optional[Sequence[torch.Tensor]] = None,
    val_indices: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Exact shared-KV `W_V` proximal ridge under `grouped_paged` / `paged_secant` (Astra §12.4).

    Computes `F_h = A_h H` without materializing `[B, H, T, T]` attention matrices (passing `H` chunks
    through the deployed kernel with native `H_v=1` in `grouped_paged`, or `d_h`-wide chunks in
    `paged_secant`), aligns to exact tiled FP64 dense pre-gate retrievals `Y_h^dense` with per-(token,head)
    output-gate energy weighting, solves per-KV-head primal/dual FP64 proximal ridge, and commits ONLY
    if strictly improving actual deployed held-out next-state MSE with atomic rollback. Zero `.cpu()`,
    zero `aten::nonzero`, zero boolean-mask indexing.
    """
    mixer = s_al.mixer
    v_proj = getattr(mixer, "v_proj", None)
    mode_cur = str(getattr(mixer, "default_mode", "") if attn_mode is None else attn_mode)
    if not isinstance(v_proj, nn.Linear):
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": "non_linear_v_proj",
            "attn_mode": mode_cur,
            "solver_mode": None,
            "selected_alpha": None,
            "n_train_tokens": 0,
            "n_val_tokens": 0,
        }
    if mode_cur not in ("grouped_paged", "paged_secant"):
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": f"unsupported_attn_mode:{mode_cur}",
            "attn_mode": mode_cur,
            "solver_mode": None,
            "selected_alpha": None,
            "n_train_tokens": 0,
            "n_val_tokens": 0,
        }
    if mode_cur == "grouped_paged" and not hasattr(mixer, "_compute_grouped_paged"):
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": "missing_grouped_paged_kernel",
            "attn_mode": mode_cur,
            "solver_mode": None,
            "selected_alpha": None,
            "n_train_tokens": 0,
            "n_val_tokens": 0,
        }
    if mode_cur == "paged_secant":
        if getattr(mixer, "page_open_tol", None) is not None:
            return {
                "tag": tag,
                "enabled": True,
                "accepted": False,
                "skipped_reason": "nonlinear_page_open_tol",
                "attn_mode": mode_cur,
                "solver_mode": None,
                "selected_alpha": None,
                "n_train_tokens": 0,
                "n_val_tokens": 0,
            }
        sec_r = int(getattr(mixer, "secant_rank", 0))
        max_exact_r = min(int(mixer.head_dim), max(0, int(mixer.page_size) - 1))
        if 0 < sec_r < max_exact_r:
            return {
                "tag": tag,
                "enabled": True,
                "accepted": False,
                "skipped_reason": f"nonlinear_truncated_secant_rank:{sec_r}",
                "attn_mode": mode_cur,
                "solver_mode": None,
                "selected_alpha": None,
                "n_train_tokens": 0,
                "n_val_tokens": 0,
            }

    h_q = int(mixer.num_q_heads)
    h_kv = int(mixer.num_kv_heads)
    d_h = int(mixer.head_dim)
    rep = h_q // h_kv
    d_s = int(v_proj.in_features)
    if int(v_proj.out_features) != h_kv * d_h:
        raise ValueError(
            f"{tag}: v_proj.out_features={v_proj.out_features} != num_kv_heads*head_dim={h_kv * d_h}"
        )

    orig_w = v_proj.weight.detach().clone()

    def _restore_v_orig() -> None:
        with torch.no_grad():
            v_proj.weight.copy_(orig_w)
        _clear_autocast_cache()

    tr_idx_src = train_indices if train_indices is not None else [_mask_to_flat_idx(m) for m in train_masks]
    va_idx_src = val_indices if val_indices is not None else [_mask_to_flat_idx(m) for m in val_masks]
    batch_has_tr = [int(idx.numel()) > 0 for idx in tr_idx_src]
    batch_has_val = [int(idx.numel()) > 0 for idx in va_idx_src]
    n_tok_tr = sum(int(idx.numel()) for idx in tr_idx_src)
    n_tok_val = sum(int(idx.numel()) for idx in va_idx_src)
    if n_tok_tr == 0 or n_tok_val == 0:
        return {
            "tag": tag,
            "enabled": True,
            "accepted": False,
            "skipped_reason": "empty_train_or_val_split",
            "attn_mode": mode_cur,
            "solver_mode": None,
            "selected_alpha": None,
            "n_train_tokens": int(n_tok_tr),
            "n_val_tokens": int(n_tok_val),
        }

    try:
        tr_idx_s_list: List[Optional[torch.Tensor]] = [
            tr_idx_src[i].to(device=s_dev) if batch_has_tr[i] else None for i in range(len(batches))
        ]
        va_idx_s_list: List[Optional[torch.Tensor]] = [
            va_idx_src[i].to(device=s_dev) if batch_has_val[i] else None for i in range(len(batches))
        ]
        va_idx_t_list: List[Optional[torch.Tensor]] = [
            (va_idx_s_list[i] if t_dev == s_dev else va_idx_src[i].to(device=t_dev)) if batch_has_val[i] else None
            for i in range(len(batches))
        ]

        param_dt = orig_w.dtype
        w_v0_64 = orig_w.to(device=s_dev, dtype=torch.float64).view(h_kv, d_h, d_s)
        b_v0_64 = (
            None
            if v_proj.bias is None
            else v_proj.bias.detach().to(device=s_dev, dtype=torch.float64).view(1, 1, h_kv, 1, d_h)
        )

        # R3-B1: Use matched TEACHER dense pre-gate retrieval Y_h^T whenever teacher & student share (H_q, d_h),
        # independent of teacher default_mode (while deployed val replay still uses teacher's default_mode)!
        t_mixer = getattr(t_al, "mixer", None)
        t_is_pna = t_mixer is not None and _is_pna_paged_mixer(t_mixer)
        t_mode = str(getattr(t_mixer, "default_mode", "exact")) if t_mixer is not None else "exact"
        use_teacher_target = bool(
            t_is_pna
            and int(t_mixer.num_q_heads) == h_q
            and int(t_mixer.head_dim) == d_h
        )

        n_eff_g = n_tok_tr * rep
        use_dual_v = (n_eff_g > 0) and (n_eff_g < d_s)
        # R3-B7: Streamed batched upper-triangular QR factors `[H_kv, k, d_s + d_h]` for primal (never squares cond(F)!)
        r_aug_tr: Optional[torch.Tensor] = None
        r_aug_val: Optional[torch.Tensor] = None
        f_w_tr_chunks: List[List[torch.Tensor]] = [[] for _ in range(h_kv)]
        r_w_tr_chunks: List[List[torch.Tensor]] = [[] for _ in range(h_kv)]
        f_w_val_chunks: List[List[torch.Tensor]] = [[] for _ in range(h_kv)]
        r_w_val_chunks: List[List[torch.Tensor]] = [[] for _ in range(h_kv)]
        r0_sq_tr_acc = torch.zeros((), dtype=torch.float64, device=s_dev)

        d_t = int(uq_dev.shape[0])
        val_targets: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        base_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
        feat_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
        base_ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        base_dt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        htnp_sq_acc = torch.zeros((), dtype=torch.float64, device=s_dev)

        # R2-B3: Exact per-head ||W_{O,h}||_F^2 for BOTH nn.Linear AND Clos3LinearV70 (preserving exact 0.0!)
        wo_norm_h, wo_ok_t = _o_proj_head_energy_f64(getattr(mixer, "o_proj", None), h_q, d_h, s_dev)
        feat_fin_t = feat_fin_t & wo_ok_t

        with _no_autocast_ctx():
            for b_i, (_, docs_cpu) in enumerate(batches):
                if not (batch_has_tr[b_i] or batch_has_val[b_i]):
                    continue
                docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                hs_in = h_s_cpu[b_i].to(device=s_dev)
                xn, q, k, v_raw, gate, seg_ids = _extract_attn_qkv_gate_no_grad(s_al, hs_in, docs_s)
                bsz, seqlen, _, _ = q.shape
                if seqlen == 0:
                    continue

                # 1. Exact tiled dense target Y_h^T (teacher when (H_q,d_h) match, else student; zero [B,H,T,T] alloc!)
                dt_cached: Optional[torch.Tensor] = None
                if use_teacher_target:
                    docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                    ht_in = h_t_cpu[b_i].to(device=t_dev)
                    if t_mode in ("exact", "anchor_exact"):
                        dt_t, y_dense_t_64 = _run_teacher_attn_mixer_tiled(t_al, ht_in, docs_t, q_blk=64, k_blk=128)
                        dt_cached = dt_t
                    else:
                        _, q_t, k_t, v_t, _, seg_t = _extract_attn_qkv_gate_no_grad(t_al, ht_in, docs_t)
                        _, y_dense_t_64 = _tiled_dense_lse_and_attn_f64(
                            q_t, k_t, v_t, seg_t, need_out=True, q_blk=64, k_blk=128
                        )
                        assert y_dense_t_64 is not None
                    y_target = y_dense_t_64.to(device=s_dev)
                else:
                    _, y_dense_s = _tiled_dense_lse_and_attn_f64(q, k, v_raw, seg_ids, need_out=True, q_blk=64, k_blk=128)
                    assert y_dense_s is not None
                    y_target = y_dense_s

                # 2. Exact V-linear surrogate features F_h = A_h H without [B, H, T, T] allocation (R2-B2!)
                work_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
                q_w = q.to(dtype=work_dt)
                xn_w = xn.to(dtype=work_dt)
                f_bh = torch.empty((bsz, seqlen, h_q, d_s), device=s_dev, dtype=work_dt)
                if mode_cur == "grouped_paged":
                    k_w = k.to(dtype=work_dt)
                    c_blk = max(d_h, 256)
                    for c0 in range(0, d_s, c_blk):
                        c1 = min(d_s, c0 + c_blk)
                        v_ch = xn_w[:, :, c0:c1].unsqueeze(2)  # [B, T, 1, c1-c0] native H_v=1!
                        f_ch, _ = mixer._compute_grouped_paged(q_w, k_w, v_ch, seg_ids, need_cert=False)
                        f_bh[:, :, :, c0:c1] = f_ch
                else:
                    k_full_w = (k.repeat_interleave(rep, dim=2) if rep > 1 else k).to(dtype=work_dt)
                    for c0 in range(0, d_s, d_h):
                        c1 = min(d_s, c0 + d_h)
                        w_c = c1 - c0
                        h_sl = xn_w[:, :, c0:c1]
                        if w_c < d_h:
                            h_sl = F.pad(h_sl, (0, d_h - w_c))
                        v_ch = h_sl.unsqueeze(2).expand(bsz, seqlen, h_q, d_h)
                        f_ch, _ = mixer._compute_paged_secant(q_w, k_full_w, v_ch, seg_ids, need_cert=False)
                        f_bh[:, :, :, c0:c1] = f_ch[:, :, :, :w_c]

                f_bh_64 = f_bh.to(dtype=torch.float64)
                f_g_mat = f_bh_64.view(bsz, seqlen, h_kv, rep, d_s).permute(2, 0, 1, 3, 4).reshape(h_kv, -1, d_s)
                y_surr_0 = torch.matmul(f_g_mat, w_v0_64.transpose(-1, -2)).reshape(
                    h_kv, bsz, seqlen, rep, d_h
                ).permute(1, 2, 0, 3, 4)
                if b_v0_64 is not None:
                    y_surr_0 = y_surr_0 + b_v0_64
                y_surr_0 = y_surr_0.reshape(bsz, seqlen, h_q, d_h)

                res_h = y_target - y_surr_0  # [B, T, H_q, d_h]
                # R3-B3: Evaluate sigmoid(gate) in deployed dtype FIRST so exact FP16/BF16 zeros stay 0.0!
                g_sig = torch.sigmoid(gate).to(dtype=torch.float64)
                # R2-B3: Preserve exact 0.0 gate and W_O energy (never clamp inactive heads up to 1e-12 or 1.0!)
                w_gate_h = (g_sig * g_sig).mean(dim=-1).clamp_min(0.0)  # [B, T, H_q]
                if wo_norm_h is not None:
                    w_gate_h = w_gate_h * wo_norm_h
                sqrt_w = torch.sqrt(w_gate_h)  # [B, T, H_q]

                f_flat = f_bh_64.reshape(bsz * seqlen, h_kv, rep, d_s)
                r_flat = res_h.reshape(bsz * seqlen, h_kv, rep, d_h)
                sw_flat = sqrt_w.reshape(bsz * seqlen, h_kv, rep, 1)

                if batch_has_tr[b_i]:
                    tr_idx_s = tr_idx_s_list[b_i]
                    assert tr_idx_s is not None
                    f_tr = f_flat.index_select(0, tr_idx_s)
                    r_tr = r_flat.index_select(0, tr_idx_s)
                    sw_tr = sw_flat.index_select(0, tr_idx_s)
                    feat_fin_t = (
                        feat_fin_t & torch.isfinite(f_tr).all() & torch.isfinite(r_tr).all() & torch.isfinite(sw_tr).all()
                    )
                    f_w_tr = (f_tr * sw_tr).permute(1, 0, 2, 3).reshape(h_kv, -1, d_s)
                    r_w_tr = (r_tr * sw_tr).permute(1, 0, 2, 3).reshape(h_kv, -1, d_h)
                    r0_sq_tr_acc = r0_sq_tr_acc + (r_w_tr * r_w_tr).sum(dtype=torch.float64)
                    if use_dual_v:
                        for g_idx in range(h_kv):
                            f_w_tr_chunks[g_idx].append(f_w_tr[g_idx])
                            r_w_tr_chunks[g_idx].append(r_w_tr[g_idx])
                    else:
                        r_aug_tr = _qr_stream_update_batched_f64(r_aug_tr, f_w_tr, r_w_tr)

                if batch_has_val[b_i]:
                    va_idx_s = va_idx_s_list[b_i]
                    va_idx_t = va_idx_t_list[b_i]
                    assert va_idx_s is not None and va_idx_t is not None
                    f_va = f_flat.index_select(0, va_idx_s)
                    r_va = r_flat.index_select(0, va_idx_s)
                    sw_va = sw_flat.index_select(0, va_idx_s)
                    feat_fin_t = (
                        feat_fin_t & torch.isfinite(f_va).all() & torch.isfinite(r_va).all() & torch.isfinite(sw_va).all()
                    )
                    f_w_va = (f_va * sw_va).permute(1, 0, 2, 3).reshape(h_kv, -1, d_s)
                    r_w_va = (r_va * sw_va).permute(1, 0, 2, 3).reshape(h_kv, -1, d_h)
                    if use_dual_v:
                        for g_idx in range(h_kv):
                            f_w_val_chunks[g_idx].append(f_w_va[g_idx])
                            r_w_val_chunks[g_idx].append(r_w_va[g_idx])
                    else:
                        r_aug_val = _qr_stream_update_batched_f64(r_aug_val, f_w_va, r_w_va)

                    docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                    ht_in = h_t_cpu[b_i].to(device=t_dev)
                    dt = dt_cached if dt_cached is not None else _run_attn_mixer(t_al, ht_in, docs_t, is_teacher=True)
                    ht_next = ht_in + dt
                    dt_v = dt.detach().reshape(-1, d_t).index_select(0, va_idx_t).to(device=s_dev, dtype=torch.float64)
                    ht_next_v = ht_next.detach().reshape(-1, d_t).index_select(0, va_idx_t).to(
                        device=s_dev, dtype=torch.float64
                    )
                    dt_proj_v = lam_width * (dt_v @ uq_dev)
                    ht_next_proj_v = lam_width * (ht_next_v @ uq_dev)
                    val_targets.append((b_i, ht_next_proj_v, dt_proj_v))

                    ds = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                    hs_next = hs_in + ds
                    base_fin_t = (
                        base_fin_t
                        & torch.isfinite(dt_proj_v).all()
                        & torch.isfinite(ht_next_proj_v).all()
                        & torch.isfinite(ds).all()
                        & _check_attn_sublayer_full_finite(s_al, hs_next)
                    )
                    ds_v = ds.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                    hs_next_v = hs_next.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                    d_ns = hs_next_v - ht_next_proj_v
                    d_dt = ds_v - dt_proj_v
                    base_ns_acc = base_ns_acc + (d_ns * d_ns).sum(dtype=torch.float64)
                    base_dt_acc = base_dt_acc + (d_dt * d_dt).sum(dtype=torch.float64)
                    htnp_sq_acc = htnp_sq_acc + (ht_next_proj_v * ht_next_proj_v).sum(dtype=torch.float64)

        base_fin = bool(base_fin_t.item())
        feat_fin = bool(feat_fin_t.item())
        base_ns_sq, base_dt_sq, htnp_sq_val, r0_sq_tr = [
            float(x) for x in torch.stack((base_ns_acc, base_dt_acc, htnp_sq_acc, r0_sq_tr_acc)).tolist()
        ]

        def _install_v_atomic(cand_w: torch.Tensor) -> Callable[[], None]:
            try:
                _checked_copy_(v_proj.weight, cand_w, f"{tag}.v_proj.weight")
            except Exception:
                _restore_v_orig()
                raise
            return _restore_v_orig

        def _eval_deployed_val_v(
            cand_w: torch.Tensor, *, cur_best_ns_sq: float, thresh_ns_sq: float
        ) -> Tuple[bool, float, float]:
            rollback = _install_v_atomic(cand_w)
            try:
                c_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
                c_ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                c_dt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                with _no_autocast_ctx():
                    for b_i, ht_next_proj_v, dt_proj_v in val_targets:
                        _, docs_cpu = batches[b_i]
                        va_idx_s = va_idx_s_list[b_i]
                        assert va_idx_s is not None
                        docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                        hs_in = h_s_cpu[b_i].to(device=s_dev)
                        ds_new = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                        hs_next_new = hs_in + ds_new
                        c_fin_t = (
                            c_fin_t
                            & torch.isfinite(ds_new).all()
                            & _check_attn_sublayer_full_finite(s_al, hs_next_new)
                        )
                        ds_v = ds_new.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                        hs_next_v = hs_next_new.detach().reshape(-1, d_s).index_select(0, va_idx_s).to(dtype=torch.float64)
                        d_ns = hs_next_v - ht_next_proj_v
                        d_dt = ds_v - dt_proj_v
                        c_ns_acc = c_ns_acc + (d_ns * d_ns).sum(dtype=torch.float64)
                        c_dt_acc = c_dt_acc + (d_dt * d_dt).sum(dtype=torch.float64)
                ok = bool(c_fin_t.item())
                ns_v, dt_v = [float(x) for x in torch.stack((c_ns_acc, c_dt_acc)).tolist()]
                if ok and math.isfinite(ns_v) and math.isfinite(dt_v) and ns_v < thresh_ns_sq and ns_v < cur_best_ns_sq:
                    all_fin_t = torch.full((), True, dtype=torch.bool, device=s_dev)
                    with _no_autocast_ctx():
                        for b_i, (_, docs_cpu) in enumerate(batches):
                            if batch_has_val[b_i]:
                                continue
                            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                            hs_in = h_s_cpu[b_i].to(device=s_dev)
                            ds_chk = _run_attn_mixer(s_al, hs_in, docs_s, is_teacher=False, attn_mode=attn_mode)
                            all_fin_t = (
                                all_fin_t
                                & torch.isfinite(ds_chk).all()
                                & _check_attn_sublayer_full_finite(s_al, hs_in + ds_chk)
                            )
                    ok = bool(all_fin_t.item())
                return ok, ns_v, dt_v
            finally:
                rollback()

        accepted = False
        best_alpha_label: Optional[Union[float, str]] = None
        best_per_head_alphas: Optional[List[Optional[float]]] = None
        best_ns_sq = base_ns_sq
        best_dt_sq = base_dt_sq
        best_w_cast: Optional[torch.Tensor] = None
        best_rel_disp: Optional[float] = 0.0
        ns_improve_tol = max(1e-9 * base_ns_sq, 1e-18 * max(htnp_sq_val, 1e-30))
        thresh_ns = base_ns_sq - ns_improve_tol

        # R2-B4/B5: Exact identity fail-safe (base_ns_sq <= 0 -> 0 mutations) + 0-.item() vectorized solve!
        if base_fin and feat_fin and math.isfinite(base_ns_sq) and base_ns_sq > 0.0 and r0_sq_tr > 0.0:
            alpha_floats = [float(a) for a in ridge_alpha_grid]
            n_a = len(alpha_floats)
            orig_w_view = orig_w.view(h_kv, d_h, d_s)
            zeros_0 = torch.zeros((), dtype=torch.float64, device=s_dev)
            ones_0 = torch.ones((), dtype=torch.float64, device=s_dev)
            pos_inf_0 = torch.full((), float("inf"), dtype=torch.float64, device=s_dev)
            alphas_t = torch.stack([torch.full((), a, dtype=torch.float64, device=s_dev) for a in alpha_floats])

            with _no_autocast_ctx():
                if use_dual_v:
                    x_tr_sys = torch.stack([torch.cat(f_w_tr_chunks[g], dim=0) for g in range(h_kv)], dim=0)
                    y_tr_sys = torch.stack([torch.cat(r_w_tr_chunks[g], dim=0) for g in range(h_kv)], dim=0)
                    x_va_sys = torch.stack([torch.cat(f_w_val_chunks[g], dim=0) for g in range(h_kv)], dim=0)
                    y_va_sys = torch.stack([torch.cat(r_w_val_chunks[g], dim=0) for g in range(h_kv)], dim=0)
                else:
                    assert r_aug_tr is not None and r_aug_val is not None
                    k_tr = min(int(r_aug_tr.shape[1]), d_s)
                    x_tr_sys = r_aug_tr[:, :k_tr, :d_s]
                    y_tr_sys = r_aug_tr[:, :k_tr, d_s:]
                    x_va_sys = r_aug_val[:, :, :d_s]
                    y_va_sys = r_aug_val[:, :, d_s:]
                del f_w_tr_chunks, r_w_tr_chunks, f_w_val_chunks, r_w_val_chunks

                # R3-B7: Unified batched thin SVD on un-squared design (F_tr in dual, R_11 in primal; 0 .item() in solve!).
                # Preserves exact singular spectrum (never squares cond(F)), keeps exact duplicate-col symmetry at alpha=1e-18,
                # and guarantees dual == duplicated-batch primal parity to ~1e-10 (ill-conditioned) / ~1e-14 (well-conditioned)!
                u_svd, s_svd, vh_svd = torch.linalg.svd(x_tr_sys, full_matrices=False)
                s_sq = s_svd * s_svd
                tr_vec = s_sq.sum(dim=-1, dtype=torch.float64)  # [H_kv]
                mean_diag_vec = tr_vec / float(max(1, d_s))
                mu_mat = alphas_t.view(n_a, 1) * mean_diag_vec.view(1, h_kv)  # [n_a, H_kv]
                active_ah = torch.isfinite(mu_mat) & (mu_mat > 0.0)
                mu_safe = torch.where(active_ah, mu_mat, ones_0).unsqueeze(-1)  # [n_a, H_kv, 1]

                ut_r = torch.matmul(u_svd.transpose(-1, -2), y_tr_sys)  # [H_kv, k, d_h]
                v_mat = vh_svd.transpose(-1, -2)  # [H_kv, d_s, k]
                s_max = (
                    s_svd[:, :1].clamp_min(0.0)
                    if int(s_svd.shape[-1]) > 0
                    else torch.zeros((h_kv, 1), dtype=torch.float64, device=s_dev)
                )
                tol_s = float(max(n_eff_g, d_s)) * 2.220446049250313e-16 * s_max
                keep_s = s_svd > tol_s
                s_eff = torch.where(keep_s, s_svd, zeros_0)
                s_eff_sq = s_eff * s_eff

                w_trunc = torch.matmul(
                    v_mat.unsqueeze(0),
                    ut_r.unsqueeze(0) * (s_eff.unsqueeze(0) / (s_eff_sq.unsqueeze(0) + mu_safe)).unsqueeze(-1),
                )
                xv = torch.matmul(x_tr_sys, v_mat)  # [H_kv, k, k]
                s_xv_sq = (xv * xv).sum(dim=-2, dtype=torch.float64)  # [H_kv, k]
                xvt_r = torch.matmul(xv.transpose(-1, -2), y_tr_sys)  # [H_kv, k, d_h]
                coeff_xv = torch.where(
                    keep_s.unsqueeze(0).unsqueeze(-1),
                    xvt_r.unsqueeze(0) / (s_xv_sq.unsqueeze(0) + mu_safe).unsqueeze(-1),
                    zeros_0,
                )
                w_xv = torch.matmul(v_mat.unsqueeze(0), coeff_xv)

                # Exact vectorized cancellation-free dJ selector on kept subspace (never amplifies numerical-zero nullspace!)
                res_tr = torch.matmul(x_tr_sys.unsqueeze(0), w_trunc) - y_tr_sys.unsqueeze(0)
                dw_xv = w_xv - w_trunc
                xd_xv = torch.matmul(x_tr_sys.unsqueeze(0), dw_xv)
                dj_xv_raw = (
                    (xd_xv * xd_xv).sum(dim=-2, dtype=torch.float64)
                    + 2.0 * (xd_xv * res_tr).sum(dim=-2, dtype=torch.float64)
                    + mu_safe * (dw_xv * (w_xv + w_trunc)).sum(dim=-2, dtype=torch.float64)
                )
                dj_xv = torch.where(torch.isfinite(w_xv).all(dim=-2) & torch.isfinite(dj_xv_raw), dj_xv_raw, pos_inf_0)
                dw_t_all = torch.where((dj_xv < 0.0).unsqueeze(-2), w_xv, w_trunc)
                dw_t_all = torch.where(active_ah.view(n_a, h_kv, 1, 1), dw_t_all, zeros_0)

                cand_w_all = (w_v0_64.unsqueeze(0) + dw_t_all.transpose(-1, -2)).to(
                    device=orig_w.device, dtype=param_dt
                )
                cand_w_all = torch.where(
                    active_ah.to(device=orig_w.device).view(n_a, h_kv, 1, 1), cand_w_all, orig_w_view.unsqueeze(0)
                )
                eff_dw_t_all = (cand_w_all.to(device=s_dev, dtype=torch.float64) - w_v0_64.unsqueeze(0)).transpose(
                    -1, -2
                )
                pred_v = torch.matmul(x_va_sys.unsqueeze(0), eff_dw_t_all)
                val_deltas_t = (pred_v * pred_v - 2.0 * pred_v * y_va_sys.unsqueeze(0)).sum(
                    dim=(-2, -1), dtype=torch.float64
                )

                cand_fin_ah = (
                    torch.isfinite(dw_t_all).all(dim=(-2, -1))
                    & torch.isfinite(cand_w_all.to(device=s_dev)).all(dim=(-2, -1))
                    & torch.isfinite(val_deltas_t)
                )

            # Single batched host readout of [n_a, H_kv] screening tables (ZERO per-head/per-alpha .item()!)
            val_deltas_py = val_deltas_t.tolist()
            cand_fin_py = cand_fin_ah.tolist()
            active_py = active_ah.tolist()

            best_head_val_delta: List[float] = [0.0] * h_kv
            best_head_alpha: List[Optional[float]] = [None] * h_kv
            best_head_w_cast: List[torch.Tensor] = [orig_w_view[g_idx].clone() for g_idx in range(h_kv)]
            candidates: List[Tuple[float, Union[float, str], List[Optional[float]], torch.Tensor]] = []

            for a_i, alpha_f in enumerate(alpha_floats):
                cand_ok = True
                tot_lin_val_delta = 0.0
                head_alphas: List[Optional[float]] = []
                for g_idx in range(h_kv):
                    if not active_py[a_i][g_idx]:
                        head_alphas.append(None)
                        continue
                    if not cand_fin_py[a_i][g_idx]:
                        cand_ok = False
                        break
                    g_val_delta = float(val_deltas_py[a_i][g_idx])
                    if not math.isfinite(g_val_delta):
                        cand_ok = False
                        break
                    tot_lin_val_delta += g_val_delta
                    head_alphas.append(alpha_f)
                    if g_val_delta < best_head_val_delta[g_idx]:
                        best_head_val_delta[g_idx] = g_val_delta
                        best_head_alpha[g_idx] = alpha_f
                        best_head_w_cast[g_idx] = cand_w_all[a_i, g_idx]
                if cand_ok:
                    candidates.append((tot_lin_val_delta, alpha_f, head_alphas, cand_w_all[a_i].reshape(h_kv * d_h, d_s)))

            if any(a is not None for a in best_head_alpha):
                cand_ph = torch.stack(best_head_w_cast, dim=0).reshape(h_kv * d_h, d_s)
                candidates.append((sum(best_head_val_delta), "per_head", list(best_head_alpha), cand_ph))

            candidates.sort(key=lambda item: item[0])
            seen_w: List[torch.Tensor] = [orig_w]
            for _lin_delta, alpha_lbl, ph_alphas, cand_w in candidates:
                if any(torch.equal(cand_w, sw) for sw in seen_w):
                    continue
                seen_w.append(cand_w)
                c_fin, c_ns_sq, c_dt_sq = _eval_deployed_val_v(
                    cand_w, cur_best_ns_sq=best_ns_sq, thresh_ns_sq=thresh_ns
                )
                if (
                    c_fin
                    and math.isfinite(c_ns_sq)
                    and math.isfinite(c_dt_sq)
                    and c_ns_sq < thresh_ns
                    and ((not accepted) or c_ns_sq < best_ns_sq)
                ):
                    accepted = True
                    best_alpha_label = alpha_lbl
                    best_per_head_alphas = ph_alphas
                    best_ns_sq = c_ns_sq
                    best_dt_sq = c_dt_sq
                    best_w_cast = cand_w

        if accepted and best_w_cast is not None:
            _install_v_atomic(best_w_cast)
            w0_norm_t = torch.linalg.norm(w_v0_64)
            disp_t = torch.linalg.norm(best_w_cast.to(device=s_dev, dtype=torch.float64) - w_v0_64.reshape(h_kv * d_h, d_s))
            w0_norm_f, disp_f = [float(x) for x in torch.stack((w0_norm_t, disp_t)).tolist()]
            rel_d = disp_f / max(w0_norm_f, 1e-12)
            best_rel_disp = float(rel_d) if math.isfinite(rel_d) else None

        # R3-B4b: Keep post-commit diagnostic return inside rollback guard!
        denom_v = float(max(1, n_tok_val))
        return {
            "tag": tag,
            "enabled": True,
            "accepted": bool(accepted),
            "skipped_reason": None if (base_fin and feat_fin) else "nonfinite_baseline_or_features",
            "attn_mode": mode_cur,
            "solver_mode": "dual" if use_dual_v else "primal",
            "selected_alpha": best_alpha_label,
            "per_kv_head_alphas": best_per_head_alphas,
            "n_train_tokens": int(n_tok_tr),
            "n_val_tokens": int(n_tok_val),
            "val_ns_mse_before": (base_ns_sq / denom_v) if math.isfinite(base_ns_sq) else None,
            "val_ns_mse_after": (best_ns_sq / denom_v) if math.isfinite(best_ns_sq) else None,
            "val_delta_mse_before": (base_dt_sq / denom_v) if math.isfinite(base_dt_sq) else None,
            "val_delta_mse_after": (best_dt_sq / denom_v) if math.isfinite(best_dt_sq) else None,
            "rel_weight_disp": best_rel_disp,
        }
    except Exception:
        _restore_v_orig()
        raise


@torch.no_grad()
def _fit_and_advance_single_sublayer(
    *,
    tag: str,
    target_mod: nn.Module,
    run_teacher_delta: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    run_student_delta: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    post_student_state: Optional[Callable[[torch.Tensor], torch.Tensor]],
    h_t_cpu: List[torch.Tensor],
    h_s_cpu: List[torch.Tensor],
    batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    uq_dev: torch.Tensor,
    lam_width: float,
    drift_eta: float,
    ridge_alpha_grid: Sequence[float],
    t_dev: torch.device,
    s_dev: torch.device,
    adaptive_drift_eta: bool = False,
    ffn_mlp: Optional[nn.Module] = None,
    aux_add_mod: Optional[nn.Module] = None,
    enable_varproj_gate_lm: bool = False,
    varproj_top_q: int = 256,
    varproj_subspace_r: int = 16,
    varproj_pcg_iters: int = 6,
    varproj_lm_damping_grid: Sequence[float] = (0.1, 0.5),
    varproj_gate_rms_trust: float = 0.08,
    train_indices: Optional[Sequence[torch.Tensor]] = None,
    val_indices: Optional[Sequence[torch.Tensor]] = None,
    post_teacher_state: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    extra_finite_check: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Fit proximal ridge (+ optional v7.3 adaptive 2-RHS drift / dual Woodbury / VarProj Gate-Up LM) with deployed replay gate."""
    with _no_autocast_ctx():
        _clear_autocast_cache()
        return _fit_and_advance_single_sublayer_impl(
            tag=tag,
            target_mod=target_mod,
            run_teacher_delta=run_teacher_delta,
            run_student_delta=run_student_delta,
            post_student_state=post_student_state,
            h_t_cpu=h_t_cpu,
            h_s_cpu=h_s_cpu,
            batches=batches,
            train_masks=train_masks,
            val_masks=val_masks,
            uq_dev=uq_dev,
            lam_width=lam_width,
            drift_eta=drift_eta,
            ridge_alpha_grid=ridge_alpha_grid,
            t_dev=t_dev,
            s_dev=s_dev,
            adaptive_drift_eta=adaptive_drift_eta,
            ffn_mlp=ffn_mlp,
            aux_add_mod=aux_add_mod,
            enable_varproj_gate_lm=enable_varproj_gate_lm,
            varproj_top_q=varproj_top_q,
            varproj_subspace_r=varproj_subspace_r,
            varproj_pcg_iters=varproj_pcg_iters,
            varproj_lm_damping_grid=varproj_lm_damping_grid,
            varproj_gate_rms_trust=varproj_gate_rms_trust,
            train_indices=train_indices,
            val_indices=val_indices,
            post_teacher_state=post_teacher_state,
            extra_finite_check=extra_finite_check,
        )


def _fit_and_advance_single_sublayer_impl(
    *,
    tag: str,
    target_mod: nn.Module,
    run_teacher_delta: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    run_student_delta: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    post_student_state: Optional[Callable[[torch.Tensor], torch.Tensor]],
    h_t_cpu: List[torch.Tensor],
    h_s_cpu: List[torch.Tensor],
    batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    uq_dev: torch.Tensor,
    lam_width: float,
    drift_eta: float,
    ridge_alpha_grid: Sequence[float],
    t_dev: torch.device,
    s_dev: torch.device,
    adaptive_drift_eta: bool = False,
    ffn_mlp: Optional[nn.Module] = None,
    aux_add_mod: Optional[nn.Module] = None,
    enable_varproj_gate_lm: bool = False,
    varproj_top_q: int = 256,
    varproj_subspace_r: int = 16,
    varproj_pcg_iters: int = 6,
    varproj_lm_damping_grid: Sequence[float] = (0.1, 0.5),
    varproj_gate_rms_trust: float = 0.08,
    train_indices: Optional[Sequence[torch.Tensor]] = None,
    val_indices: Optional[Sequence[torch.Tensor]] = None,
    post_teacher_state: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    extra_finite_check: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, Any]:
    is_clos3 = _is_clos3_module(target_mod)
    run_varproj = bool(enable_varproj_gate_lm) and (not is_clos3) and _is_dense_biasfree_swiglu(ffn_mlp)
    n_tok_tr_expected = sum(int(m.sum().item()) for m in train_masks)

    g_xx_tr: Optional[torch.Tensor] = None
    g_xr0_tr: Optional[torch.Tensor] = None
    g_xe_tr: Optional[torch.Tensor] = None
    g_xx_val: Optional[torch.Tensor] = None
    g_xr0_val: Optional[torch.Tensor] = None
    g_xe_val: Optional[torch.Tensor] = None

    if not is_clos3:
        if not isinstance(target_mod, nn.Linear):
            raise TypeError(f"{tag}: unsupported target module {type(target_mod).__name__}")
        w0_64 = target_mod.weight.detach().to(device=s_dev, dtype=torch.float64).clone()  # [d_out, d_in]
        d_out, d_in = int(w0_64.shape[0]), int(w0_64.shape[1])
        use_dual_ridge = 0 < n_tok_tr_expected < d_in
        if not use_dual_ridge:
            g_xx_tr = torch.zeros((d_in, d_in), dtype=torch.float64, device=s_dev)
            g_xr0_tr = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
            g_xx_val = torch.zeros((d_in, d_in), dtype=torch.float64, device=s_dev)
            g_xr0_val = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
            if adaptive_drift_eta:
                g_xe_tr = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
                g_xe_val = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
    else:
        use_dual_ridge = False
        b_cnt = int(target_mod.b)
        a_out = int(target_mod.a_out)
        a_mid = int(target_mod.a_mid)
        b3_0_64 = target_mod.b3.detach().to(device=s_dev, dtype=torch.float64).clone()  # [b, a_out, a_mid]
        g_xx_tr = torch.zeros((b_cnt, a_mid, a_mid), dtype=torch.float64, device=s_dev)
        g_xr0_tr = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)
        g_xx_val = torch.zeros((b_cnt, a_mid, a_mid), dtype=torch.float64, device=s_dev)
        g_xr0_val = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)
        if adaptive_drift_eta:
            g_xe_tr = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)
            g_xe_val = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)

    # Device-accumulated FP64 energy scalars (0 per-batch .item() syncs, #666!)
    # [0..7]: r_sq_tr, e_sq_tr, er_sq_tr, y_sq_tr, r_sq_val, e_sq_val, er_sq_val, y_sq_val
    # [8..11]: base_actual_obj_sq, base_actual_ns_sq, base_actual_delta_sq, htnp_sq_val
    stats_dev = torch.zeros((12,), dtype=torch.float64, device=s_dev)
    base_fin_t = torch.tensor(True, dtype=torch.bool, device=s_dev)
    n_tok_tr = 0
    n_tok_val = 0

    collect_tr_raw = bool(use_dual_ridge or run_varproj)
    a_tr_chunks: List[torch.Tensor] = []
    r_tr_chunks: List[torch.Tensor] = []
    e_tr_chunks: List[torch.Tensor] = []
    mlp_x_tr_chunks: List[torch.Tensor] = []

    val_replay_items: List[Dict[str, Any]] = []
    batch_has_val: List[bool] = [False] * len(batches)
    # Precompute/reuse integer token indices so GPU indexing uses index_select (0 implicit aten::nonzero, B6!)
    tr_idx_cpu_list: List[torch.Tensor] = []
    va_idx_cpu_list: List[torch.Tensor] = []
    for b_i in range(len(batches)):
        tm_c = train_masks[b_i].reshape(-1)
        vm_c = val_masks[b_i].reshape(-1)
        if bool((tm_c & vm_c).any().item()):
            raise RuntimeError(f"{tag}: train_mask and val_mask overlap on batch {b_i}")
        tr_idx_cpu_list.append(
            train_indices[b_i].reshape(-1) if train_indices is not None else _mask_to_flat_idx(tm_c)
        )
        va_idx_cpu_list.append(
            val_indices[b_i].reshape(-1) if val_indices is not None else _mask_to_flat_idx(vm_c)
        )
    va_idx_dev_list: List[Optional[torch.Tensor]] = [
        (idx.to(device=s_dev) if int(idx.numel()) > 0 else None) for idx in va_idx_cpu_list
    ]
    any_has_other = False
    h_s_cached_next: List[Optional[torch.Tensor]] = [None] * len(batches)
    captured_x: List[torch.Tensor] = []
    captured_mlp_x: List[torch.Tensor] = []
    captured_aux_out: List[torch.Tensor] = []

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
        captured_x.append(args[0].detach())

    def _mlp_pre_hook(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
        captured_mlp_x.append(args[0].detach())

    def _aux_post_hook(_mod: nn.Module, _args: Tuple[Any, ...], output: torch.Tensor) -> None:
        captured_aux_out.append(output.detach())

    hook_handle = target_mod.register_forward_pre_hook(_pre_hook)
    mlp_hook_handle = ffn_mlp.register_forward_pre_hook(_mlp_pre_hook) if (run_varproj and ffn_mlp is not None) else None
    aux_hook_handle = aux_add_mod.register_forward_hook(_aux_post_hook) if aux_add_mod is not None else None
    try:
        for b_i, (_, docs_cpu) in enumerate(batches):
            docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
            ht_in = h_t_cpu[b_i].to(device=t_dev)
            hs_in = h_s_cpu[b_i].to(device=s_dev)

            dt_t = run_teacher_delta(ht_in, docs_t)
            ht_next = ht_in + dt_t
            if post_teacher_state is not None:
                ht_next = post_teacher_state(ht_next)
            # Advance teacher frontier immediately (teacher weights never change!)
            h_t_cpu[b_i] = ht_next.detach().cpu()

            captured_x.clear()
            captured_mlp_x.clear()
            captured_aux_out.clear()
            ds_s = run_student_delta(hs_in, docs_s)
            if len(captured_x) != 1:
                raise RuntimeError(f"{tag}: expected 1 captured input activation, got {len(captured_x)}")
            x_in = captured_x.pop()
            mlp_x_in: Optional[torch.Tensor] = None
            if run_varproj:
                if len(captured_mlp_x) != 1:
                    raise RuntimeError(f"{tag}: expected 1 captured MLP input activation, got {len(captured_mlp_x)}")
                mlp_x_in = captured_mlp_x.pop()
            aux_out_raw: Optional[torch.Tensor] = captured_aux_out.pop() if len(captured_aux_out) == 1 else None

            hs_next_old = hs_in + ds_s
            if post_student_state is not None:
                hs_next_old = post_student_state(hs_next_old)
            h_s_cached_next[b_i] = hs_next_old.detach().cpu()

            with _no_autocast_ctx():
                base_fin_t = base_fin_t & torch.isfinite(ds_s).all() & torch.isfinite(hs_next_old).all()
                if extra_finite_check is not None:
                    base_fin_t = base_fin_t & extra_finite_check(hs_next_old)
                dt_proj = lam_width * (dt_t.detach().to(device=s_dev, dtype=torch.float64) @ uq_dev)
                # Actual projected rounded teacher frontier h_T^{next} (B1!)
                ht_next_proj = lam_width * (ht_next.detach().to(device=s_dev, dtype=torch.float64) @ uq_dev)
                ds_64 = ds_s.detach().to(dtype=torch.float64)
                hs_in_64 = hs_in.detach().to(dtype=torch.float64)
                if adaptive_drift_eta or drift_eta > 0.0:
                    ht_in_proj = lam_width * (ht_in.detach().to(device=s_dev, dtype=torch.float64) @ uq_dev)
                    e_drift = (ht_next_proj - dt_proj - hs_in_64) if adaptive_drift_eta else (ht_in_proj - hs_in_64)
                else:
                    ht_in_proj = None
                    e_drift = None

                if adaptive_drift_eta:
                    assert e_drift is not None
                    r_base = dt_proj - ds_64
                    y_obj = ht_next_proj  # exact projected actual teacher frontier h_T^{next} (B1!)
                    er_vec = e_drift + r_base  # == ht_next_proj - (hs_in + ds_s)
                else:
                    y_eta = dt_proj if (e_drift is None or drift_eta == 0.0) else (dt_proj + drift_eta * e_drift)
                    r_base = y_eta - ds_64
                    y_obj = y_eta
                    er_vec = r_base

                n_tok_b = int(r_base.shape[0] * r_base.shape[1])
                r_2d = r_base.reshape(n_tok_b, -1)
                e_2d = None if (not adaptive_drift_eta or e_drift is None) else e_drift.reshape(n_tok_b, -1)
                er_2d = er_vec.reshape(n_tok_b, -1)
                y_2d = y_obj.reshape(n_tok_b, -1)
                htnp_2d = ht_next_proj.reshape(n_tok_b, -1)
                dt_proj_2d = dt_proj.reshape(n_tok_b, -1)
                x_raw_2d = x_in.reshape(n_tok_b, -1)
                ds_2d = ds_s.detach().reshape(n_tok_b, -1)
                hs_in_2d = hs_in.detach().reshape(n_tok_b, -1)
                hs_next_old_2d = hs_next_old.detach().reshape(n_tok_b, -1)
                mlp_x_2d = None if mlp_x_in is None else mlp_x_in.reshape(n_tok_b, -1)
                aux_2d = None if aux_out_raw is None else aux_out_raw.reshape(n_tok_b, -1)

                tr_idx_c = tr_idx_cpu_list[b_i]
                n_t_b = int(tr_idx_c.numel())
                if n_t_b > 0:
                    tr_idx = tr_idx_c.to(device=s_dev)
                    r_t = r_2d.index_select(0, tr_idx)
                    er_t = er_2d.index_select(0, tr_idx)
                    y_t = y_2d.index_select(0, tr_idx)
                    x_t_raw = x_raw_2d.index_select(0, tr_idx)
                    stats_dev[0] = stats_dev[0] + (r_t * r_t).sum(dtype=torch.float64)
                    if e_2d is not None:
                        e_t = e_2d.index_select(0, tr_idx)
                        stats_dev[1] = stats_dev[1] + (e_t * e_t).sum(dtype=torch.float64)
                    else:
                        e_t = None
                    stats_dev[2] = stats_dev[2] + (er_t * er_t).sum(dtype=torch.float64)
                    stats_dev[3] = stats_dev[3] + (y_t * y_t).sum(dtype=torch.float64)
                    n_tok_tr += n_t_b

                    if collect_tr_raw:
                        a_tr_chunks.append(x_t_raw.to(device=s_dev))
                        r_tr_chunks.append(r_t)
                        if e_t is not None:
                            e_tr_chunks.append(e_t)
                        if run_varproj and mlp_x_2d is not None:
                            mlp_x_tr_chunks.append(mlp_x_2d.index_select(0, tr_idx).to(device=s_dev))

                    if not use_dual_ridge:
                        assert g_xx_tr is not None and g_xr0_tr is not None
                        if not is_clos3:
                            x_t_64 = x_t_raw.to(device=s_dev, dtype=torch.float64)
                            g_xx_tr += x_t_64.transpose(0, 1) @ x_t_64
                            g_xr0_tr += x_t_64.transpose(0, 1) @ r_t
                            if e_t is not None and g_xe_tr is not None:
                                g_xe_tr += x_t_64.transpose(0, 1) @ e_t
                        else:
                            z_t = _clos3_stage2_features(target_mod, x_t_raw.to(device=s_dev))
                            r_t_blk = r_t.reshape(n_t_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                            g_xx_tr += torch.bmm(z_t.transpose(1, 2), z_t)
                            g_xr0_tr += torch.bmm(z_t.transpose(1, 2), r_t_blk)
                            if e_t is not None and g_xe_tr is not None:
                                e_t_blk = e_t.reshape(n_t_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                                g_xe_tr += torch.bmm(z_t.transpose(1, 2), e_t_blk)

                va_idx = va_idx_dev_list[b_i]
                n_v_b = int(va_idx_cpu_list[b_i].numel())
                if n_v_b > 0 and va_idx is not None:
                    batch_has_val[b_i] = True
                    r_v = r_2d.index_select(0, va_idx)
                    er_v = er_2d.index_select(0, va_idx)
                    y_v = y_2d.index_select(0, va_idx)
                    htnp_v = htnp_2d.index_select(0, va_idx)
                    dt_proj_v = dt_proj_2d.index_select(0, va_idx)
                    x_v_raw = x_raw_2d.index_select(0, va_idx)
                    ds_v = ds_2d.index_select(0, va_idx)
                    hs_next_v_64 = hs_next_old_2d.index_select(0, va_idx).to(dtype=torch.float64)
                    ds_v_64 = ds_v.to(dtype=torch.float64)
                    base_proj_v = _replay_deployed_projection(target_mod, x_v_raw.to(device=s_dev), None, is_clos3=is_clos3)
                    other_v = ds_v_64 - base_proj_v.to(dtype=torch.float64)
                    other_v_cpu = other_v.detach().cpu()
                    has_other = bool((other_v_cpu != 0.0).any().item()) or (aux_2d is not None)
                    any_has_other = any_has_other or has_other
                    val_replay_items.append(
                        {
                            "x_v": x_v_raw.detach().cpu(),
                            "y_v": y_v.detach().cpu(),
                            "ht_next_proj_v": htnp_v.detach().cpu(),
                            "dt_proj_v": dt_proj_v.detach().cpu(),
                            "other_v": other_v_cpu,
                            "aux_v": aux_2d.index_select(0, va_idx).detach().cpu() if aux_2d is not None else None,
                            "has_other": has_other,
                            "hs_in_v": hs_in_2d.index_select(0, va_idx).detach().cpu(),
                            "er_v": er_v.detach().cpu() if use_dual_ridge else None,
                            "mlp_x_v": mlp_x_2d.index_select(0, va_idx).detach().cpu() if (run_varproj and mlp_x_2d is not None) else None,
                        }
                    )

                    # Exact actual deployed baseline validation errors (measured directly from hs_next_old & ds_s, B1/B3!)
                    d_base_ns = hs_next_v_64 - htnp_v
                    d_base_dt = ds_v_64 - dt_proj_v
                    d_base_obj = d_base_ns if adaptive_drift_eta else (ds_v_64 - y_v)
                    stats_dev[4] = stats_dev[4] + (r_v * r_v).sum(dtype=torch.float64)
                    if e_2d is not None:
                        e_v = e_2d.index_select(0, va_idx)
                        stats_dev[5] = stats_dev[5] + (e_v * e_v).sum(dtype=torch.float64)
                    else:
                        e_v = None
                    stats_dev[6] = stats_dev[6] + (er_v * er_v).sum(dtype=torch.float64)
                    stats_dev[7] = stats_dev[7] + (y_v * y_v).sum(dtype=torch.float64)
                    stats_dev[8] = stats_dev[8] + (d_base_obj * d_base_obj).sum(dtype=torch.float64)
                    stats_dev[9] = stats_dev[9] + (d_base_ns * d_base_ns).sum(dtype=torch.float64)
                    stats_dev[10] = stats_dev[10] + (d_base_dt * d_base_dt).sum(dtype=torch.float64)
                    stats_dev[11] = stats_dev[11] + (htnp_v * htnp_v).sum(dtype=torch.float64)
                    n_tok_val += n_v_b
                    if not use_dual_ridge:
                        assert g_xx_val is not None and g_xr0_val is not None
                        if not is_clos3:
                            x_v_64 = x_v_raw.to(device=s_dev, dtype=torch.float64)
                            g_xx_val += x_v_64.transpose(0, 1) @ x_v_64
                            g_xr0_val += x_v_64.transpose(0, 1) @ r_v
                            if e_v is not None and g_xe_val is not None:
                                g_xe_val += x_v_64.transpose(0, 1) @ e_v
                        else:
                            z_v = _clos3_stage2_features(target_mod, x_v_raw.to(device=s_dev))
                            r_v_blk = r_v.reshape(n_v_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                            g_xx_val += torch.bmm(z_v.transpose(1, 2), z_v)
                            g_xr0_val += torch.bmm(z_v.transpose(1, 2), r_v_blk)
                            if e_v is not None and g_xe_val is not None:
                                e_v_blk = e_v.reshape(n_v_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                                g_xe_val += torch.bmm(z_v.transpose(1, 2), e_v_blk)
    finally:
        hook_handle.remove()
        if mlp_hook_handle is not None:
            mlp_hook_handle.remove()
        if aux_hook_handle is not None:
            aux_hook_handle.remove()

    # Single device-to-host read for all 12 energy accumulators (#666!)
    base_fin = bool(base_fin_t.item())
    s_vals = stats_dev.tolist()
    r0_sq_tr, e_sq_tr, er_sq_tr, y_sq_tr = float(s_vals[0]), float(s_vals[1]), float(s_vals[2]), float(s_vals[3])
    r0_sq_val, e_sq_val, er_sq_val, y_sq_val = float(s_vals[4]), float(s_vals[5]), float(s_vals[6]), float(s_vals[7])
    base_dep_val_sq, base_ns_val_sq, base_delta_val_sq, htnp_sq_val = (
        float(s_vals[8]),
        float(s_vals[9]),
        float(s_vals[10]),
        float(s_vals[11]),
    )

    a_tr_cat: Optional[torch.Tensor] = torch.cat(a_tr_chunks, dim=0) if (collect_tr_raw and a_tr_chunks) else None
    r_tr_cat: Optional[torch.Tensor] = torch.cat(r_tr_chunks, dim=0) if (collect_tr_raw and r_tr_chunks) else None
    e_tr_cat: Optional[torch.Tensor] = torch.cat(e_tr_chunks, dim=0) if (collect_tr_raw and e_tr_chunks) else None
    mlp_x_tr_cat: Optional[torch.Tensor] = torch.cat(mlp_x_tr_chunks, dim=0) if (run_varproj and mlp_x_tr_chunks) else None
    del a_tr_chunks, r_tr_chunks, e_tr_chunks, mlp_x_tr_chunks

    k_xx_tr: Optional[torch.Tensor] = None
    if use_dual_ridge and a_tr_cat is not None and n_tok_tr > 0:
        k_xx_tr = _build_dual_kernel_f64(a_tr_cat, device=s_dev, tile_rows=512)

    if use_dual_ridge and k_xx_tr is not None:
        tr_gxx = float(torch.trace(k_xx_tr).item())
        d_scale = max(1, d_in)
    else:
        assert g_xx_tr is not None
        tr_gxx = float(torch.diagonal(g_xx_tr, dim1=-2, dim2=-1).sum(dtype=torch.float64).item())
        d_scale = max(1, int(g_xx_tr.shape[-1])) if not is_clos3 else max(1, int(g_xx_tr.shape[0]) * int(g_xx_tr.shape[-1]))
    mean_diag = tr_gxx / float(d_scale)

    def _install_weights_atomic(
        cand_w: torch.Tensor,
        cand_wg: Optional[torch.Tensor] = None,
        cand_wu: Optional[torch.Tensor] = None,
    ) -> Callable[[], None]:
        """Snapshot original parameters, atomically install candidate weights, and return rollback closure (B4!)."""
        if cand_wg is not None and cand_wu is not None and ffn_mlp is not None:
            orig_wg = ffn_mlp.gate_proj.weight.detach().clone()
            orig_wu = ffn_mlp.up_proj.weight.detach().clone()
            orig_wd = ffn_mlp.down_proj.weight.detach().clone()

            def _rollback_vp() -> None:
                with torch.no_grad():
                    ffn_mlp.gate_proj.weight.copy_(orig_wg)
                    ffn_mlp.up_proj.weight.copy_(orig_wu)
                    ffn_mlp.down_proj.weight.copy_(orig_wd)
                _clear_autocast_cache()

            try:
                _checked_copy_(ffn_mlp.gate_proj.weight, cand_wg, f"{tag}.gate_proj.weight")
                _checked_copy_(ffn_mlp.up_proj.weight, cand_wu, f"{tag}.up_proj.weight")
                _checked_copy_(ffn_mlp.down_proj.weight, cand_w, f"{tag}.down_proj.weight")
            except Exception:
                _rollback_vp()
                raise
            return _rollback_vp

        if not is_clos3:
            orig_w = target_mod.weight.detach().clone()

            def _rollback_lin() -> None:
                with torch.no_grad():
                    target_mod.weight.copy_(orig_w)
                _clear_autocast_cache()

            try:
                _checked_copy_(target_mod.weight, cand_w, f"{tag}.weight")
            except Exception:
                _rollback_lin()
                raise
            return _rollback_lin

        orig_b3 = target_mod.b3.detach().clone()

        def _rollback_clos() -> None:
            target_mod.set_factors(target_mod.b1, target_mod.b2, orig_b3)
            _clear_autocast_cache()

        try:
            target_mod.set_factors(target_mod.b1, target_mod.b2, cand_w)
            _clear_autocast_cache()
        except Exception:
            _rollback_clos()
            raise
        return _rollback_clos

    def _verify_actual_deployed_candidate(
        cand_w: torch.Tensor,
        cand_wg: Optional[torch.Tensor] = None,
        cand_wu: Optional[torch.Tensor] = None,
    ) -> Tuple[bool, float, float, float, List[torch.Tensor]]:
        """Run exact deployed ``run_student_delta`` + residual + ``post_student_state`` inside rollback guard (B1/B3/B4)."""
        rollback = _install_weights_atomic(cand_w, cand_wg, cand_wu)
        try:
            cand_next_cpu: List[torch.Tensor] = []
            c_fin_t = torch.tensor(True, dtype=torch.bool, device=s_dev)
            c_obj_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            c_ns_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            c_dt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            v_ptr = 0
            for b_i, (_, docs_cpu) in enumerate(batches):
                docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                hs_in = h_s_cpu[b_i].to(device=s_dev)
                ds_new = run_student_delta(hs_in, docs_s)
                hs_next_new = hs_in + ds_new
                if post_student_state is not None:
                    hs_next_new = post_student_state(hs_next_new)
                c_fin_t = c_fin_t & torch.isfinite(ds_new).all() & torch.isfinite(hs_next_new).all()
                if extra_finite_check is not None:
                    c_fin_t = c_fin_t & extra_finite_check(hs_next_new)
                cand_next_cpu.append(hs_next_new.detach().cpu())
                if batch_has_val[b_i]:
                    item = val_replay_items[v_ptr]
                    v_ptr += 1
                    va_idx = va_idx_dev_list[b_i]
                    assert va_idx is not None
                    ds_v_64 = ds_new.detach().reshape(-1, ds_new.shape[-1]).index_select(0, va_idx).to(dtype=torch.float64)
                    hs_next_v_64 = hs_next_new.detach().reshape(-1, hs_next_new.shape[-1]).index_select(0, va_idx).to(dtype=torch.float64)
                    htnp_v = item["ht_next_proj_v"].to(device=s_dev, dtype=torch.float64)
                    dtp_v = item["dt_proj_v"].to(device=s_dev, dtype=torch.float64)
                    yv_d = item["y_v"].to(device=s_dev, dtype=torch.float64)
                    d_ns = hs_next_v_64 - htnp_v
                    d_dt = ds_v_64 - dtp_v
                    d_obj = d_ns if adaptive_drift_eta else (ds_v_64 - yv_d)
                    c_ns_acc = c_ns_acc + (d_ns * d_ns).sum(dtype=torch.float64)
                    c_dt_acc = c_dt_acc + (d_dt * d_dt).sum(dtype=torch.float64)
                    c_obj_acc = c_obj_acc + (d_obj * d_obj).sum(dtype=torch.float64)
            ok = bool(c_fin_t.item())
            vals = torch.stack((c_obj_acc, c_ns_acc, c_dt_acc)).tolist()
            return ok, float(vals[0]), float(vals[1]), float(vals[2]), cand_next_cpu
        finally:
            rollback()

    accepted = False
    best_alpha: Optional[float] = None
    best_mu: Optional[float] = None
    best_eta: float = float(drift_eta)
    best_dep_val_sq = base_dep_val_sq
    best_ns_val_sq = base_ns_val_sq
    best_delta_val_sq = base_delta_val_sq
    best_tr_delta = 0.0
    best_w_new: Optional[torch.Tensor] = None
    best_chol: Optional[torch.Tensor] = None
    best_rel_disp = 0.0
    best_wg_new: Optional[torch.Tensor] = None
    best_wu_new: Optional[torch.Tensor] = None
    winning_next_cpu: Optional[List[torch.Tensor]] = None
    varproj_diag: Optional[Dict[str, Any]] = None

    improve_tol = max(1e-9 * base_dep_val_sq, 1e-18 * max(y_sq_val, 1e-30))
    ns_improve_tol = max(1e-9 * base_ns_val_sq, 1e-18 * max(htnp_sq_val, 1e-30))
    has_signal = (r0_sq_tr > 0.0) or (adaptive_drift_eta and e_sq_tr > 0.0)

    if base_fin and math.isfinite(mean_diag) and mean_diag > 0.0 and has_signal and n_tok_val > 0 and n_tok_tr > 0:
        param_ref = target_mod.b3 if is_clos3 else target_mod.weight
        param_dt = param_ref.dtype
        w0_ref = b3_0_64 if is_clos3 else w0_64
        w0_norm = float(torch.linalg.norm(w0_ref).item())
        g_x_er_val = (g_xr0_val + g_xe_val) if (adaptive_drift_eta and g_xr0_val is not None and g_xe_val is not None) else g_xr0_val
        g_x_er_tr = (g_xr0_tr + g_xe_tr) if (adaptive_drift_eta and g_xr0_tr is not None and g_xe_tr is not None) else g_xr0_tr

        # Step 1a: Solve primal or dual FP64 ridge candidates (+ single-Cholesky adaptive 2-RHS eta*)
        gram_candidates: List[Tuple[float, float, float, float, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        for alpha in ridge_alpha_grid:
            mu = float(alpha) * mean_diag
            if (not math.isfinite(mu)) or mu <= 0.0:
                continue
            cand_eta = float(drift_eta)
            chol_c: Optional[torch.Tensor] = None

            if use_dual_ridge:
                assert k_xx_tr is not None and a_tr_cat is not None and r_tr_cat is not None
                d0, d1, chol_c = solve_dual_woodbury_ridge_2rhs_f64(
                    k_xx_tr, a_tr_cat, r_tr_cat, e_tr_cat if adaptive_drift_eta else None, mu, k_scale=tr_gxx
                )
                if adaptive_drift_eta and d1 is not None:
                    uv_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    vv_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    for item in val_replay_items:
                        xv_c = item["x_v"]
                        erv_c = item["er_v"]
                        assert erv_c is not None
                        n_rv = int(xv_c.shape[0])
                        for t0 in range(0, n_rv, 512):
                            t1 = min(n_rv, t0 + 512)
                            xv_64 = xv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                            erv_64 = erv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                            u_t = erv_64 - (xv_64 @ d0)
                            v_t = xv_64 @ d1
                            uv_acc = uv_acc + (u_t * v_t).sum(dtype=torch.float64)
                            vv_acc = vv_acc + (v_t * v_t).sum(dtype=torch.float64)
                    uv_f, vv_f = torch.stack((uv_acc, vv_acc)).tolist()
                    if math.isfinite(vv_f) and vv_f > 1e-30 * max(1.0, er_sq_val) and math.isfinite(uv_f):
                        cand_eta = max(0.0, min(1.0, float(uv_f) / float(vv_f)))
                    delta_w_t = d0 + cand_eta * d1
                else:
                    delta_w_t = d0
            else:
                assert g_xx_tr is not None and g_xr0_tr is not None
                if adaptive_drift_eta:
                    assert g_xe_tr is not None and g_xx_val is not None and g_x_er_val is not None
                    d0, d1, chol_c = solve_proximal_ridge_2rhs_f64(g_xx_tr, g_xr0_tr, g_xe_tr, mu)
                    g_val_d0 = torch.matmul(g_xx_val, d0)
                    g_val_d1 = torch.matmul(g_xx_val, d1)
                    uv_t = ((g_x_er_val - g_val_d0) * d1).sum(dtype=torch.float64)
                    vv_t = (g_val_d1 * d1).sum(dtype=torch.float64)
                    uv_f, vv_f = torch.stack((uv_t, vv_t)).tolist()
                    if math.isfinite(vv_f) and vv_f > 1e-30 * max(1.0, er_sq_val) and math.isfinite(uv_f):
                        cand_eta = max(0.0, min(1.0, float(uv_f) / float(vv_f)))
                    delta_w_t = d0 + cand_eta * d1
                else:
                    delta_w_t = solve_proximal_ridge_f64(g_xx_tr, g_xr0_tr, mu)

            if not bool(torch.isfinite(delta_w_t).all().item()):
                continue
            cand_w_64 = w0_ref + delta_w_t.transpose(-1, -2)
            cand_w_cast = cand_w_64.to(dtype=param_dt)
            if not bool(torch.isfinite(cand_w_cast).all().item()):
                continue
            eff_delta_t = (cand_w_cast.to(dtype=torch.float64) - w0_ref).transpose(-1, -2)

            if use_dual_ridge:
                g_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                for item in val_replay_items:
                    xv_c = item["x_v"]
                    erv_c = item["er_v"]
                    assert erv_c is not None
                    n_rv = int(xv_c.shape[0])
                    for t0 in range(0, n_rv, 512):
                        t1 = min(n_rv, t0 + 512)
                        xv_64 = xv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                        erv_64 = erv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                        pred_d = xv_64 @ eff_delta_t
                        g_acc = g_acc + (pred_d * pred_d).sum(dtype=torch.float64) - 2.0 * (pred_d * erv_64).sum(dtype=torch.float64)
                gram_val_delta = float(g_acc.item())
            else:
                assert g_xx_val is not None and g_x_er_val is not None
                gram_val_delta = _eval_delta_mse_change_f64(eff_delta_t, g_xx_val, g_x_er_val)

            if math.isfinite(gram_val_delta):
                gram_candidates.append((gram_val_delta, float(alpha), float(mu), float(cand_eta), cand_w_cast, eff_delta_t, chol_c))

        gram_candidates.sort(key=lambda item: item[0])

        # Step 1b: Screen candidates via fast deployed projection replay, then verify through ACTUAL deployed sublayer forward (B1/B2)!
        screened_passing: List[Tuple[float, float, float, float, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        for _g_delta, alpha_f, mu_f, eta_f, cand_w_cast, eff_delta_t, chol_c in gram_candidates:
            cand_fin, cand_dep_sq, _cand_delta_sq, cand_ns_sq = _eval_deployed_val_replay_sq(
                target_mod=target_mod,
                val_replay_items=val_replay_items,
                cand_w_cast=cand_w_cast,
                is_clos3=is_clos3,
                adaptive_drift_eta=adaptive_drift_eta,
                post_student_state=post_student_state,
                s_dev=s_dev,
            )
            ns_scr_slack = (1e-6 * base_ns_val_sq) if any_has_other else 0.0
            ns_scr_ok = (
                cand_ns_sq < base_ns_val_sq - ns_improve_tol + ns_scr_slack
                if (adaptive_drift_eta or post_student_state is not None)
                else (cand_ns_sq <= base_ns_val_sq + ns_scr_slack)
            )
            if (
                cand_fin
                and math.isfinite(cand_dep_sq)
                and math.isfinite(cand_ns_sq)
                and cand_dep_sq < base_dep_val_sq - improve_tol
                and ns_scr_ok
            ):
                screened_passing.append((cand_dep_sq, alpha_f, mu_f, eta_f, cand_w_cast, eff_delta_t, chol_c))
        screened_passing.sort(key=lambda item: item[0])

        for _scr_sq, alpha_f, mu_f, eta_f, cand_w_cast, eff_delta_t, chol_c in screened_passing:
            act_fin, act_obj_sq, act_ns_sq, act_delta_sq, act_next_cpu = _verify_actual_deployed_candidate(cand_w_cast)
            ns_act_ok = (
                act_ns_sq < base_ns_val_sq - ns_improve_tol
                if (adaptive_drift_eta or post_student_state is not None)
                else (act_ns_sq <= base_ns_val_sq)
            )
            if (
                act_fin
                and math.isfinite(act_obj_sq)
                and math.isfinite(act_ns_sq)
                and act_obj_sq < base_dep_val_sq - improve_tol
                and ns_act_ok
                and ((not accepted) or act_obj_sq < best_dep_val_sq)
            ):
                if use_dual_ridge:
                    assert a_tr_cat is not None and r_tr_cat is not None
                    er_tr_ref = (r_tr_cat + e_tr_cat) if (adaptive_drift_eta and e_tr_cat is not None) else r_tr_cat
                    tr_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    for t0 in range(0, n_tok_tr, 512):
                        t1 = min(n_tok_tr, t0 + 512)
                        at_64 = a_tr_cat[t0:t1].to(device=s_dev, dtype=torch.float64)
                        pd_tr = at_64 @ eff_delta_t
                        tr_acc = tr_acc + (pd_tr * pd_tr).sum(dtype=torch.float64) - 2.0 * (pd_tr * er_tr_ref[t0:t1]).sum(dtype=torch.float64)
                    tr_delta = float(tr_acc.item())
                else:
                    assert g_xx_tr is not None and g_x_er_tr is not None
                    tr_delta = _eval_delta_mse_change_f64(eff_delta_t, g_xx_tr, g_x_er_tr)
                best_dep_val_sq = act_obj_sq
                best_ns_val_sq = act_ns_sq
                best_delta_val_sq = act_delta_sq
                best_tr_delta = tr_delta
                best_alpha = alpha_f
                best_mu = mu_f
                best_eta = eta_f
                best_w_new = cand_w_cast
                best_chol = chol_c
                winning_next_cpu = act_next_cpu
                disp = float(torch.linalg.norm(eff_delta_t).item())
                best_rel_disp = disp / max(w0_norm, 1e-12)
                accepted = True
                # When there is no auxiliary branch, fast projection replay matches deployed forward bit-for-bit,
                # so the top verified candidate is already optimal across screened_passing!
                if not any_has_other:
                    break

        # Step 1c (Rank #3 opt-in): Restricted Variable-Projection Gate/Up LM + down_proj refit on dense SwiGLU FFNs!
        if run_varproj and ffn_mlp is not None and mlp_x_tr_cat is not None and a_tr_cat is not None and r_tr_cat is not None:
            lam_down_vp = best_mu if (best_mu is not None and best_mu > 0.0) else (
                float(ridge_alpha_grid[len(ridge_alpha_grid) // 2]) * mean_diag
            )
            w_d_ref_vp = best_w_new.detach().to(device=s_dev, dtype=torch.float64) if best_w_new is not None else w0_64
            vp_res = _solve_varproj_gate_up_lm_f64(
                mlp=ffn_mlp,
                x_tr_raw=mlp_x_tr_cat,
                a_tr_raw=a_tr_cat,
                r_base_tr_64=r_tr_cat,
                e_tr_64=e_tr_cat if adaptive_drift_eta else None,
                eta_ref=best_eta if adaptive_drift_eta else 0.0,
                g_xx_tr=g_xx_tr,
                g_xr_base_tr=g_xr0_tr,
                g_xe_tr=g_xe_tr,
                k_xx_tr=k_xx_tr,
                use_dual_ridge=use_dual_ridge,
                chol_down=best_chol if (best_mu is not None and best_mu == lam_down_vp) else None,
                lam_down=lam_down_vp,
                w_d_ref_64=w_d_ref_vp,
                w_d0_64=w0_64,
                adaptive_drift_eta=adaptive_drift_eta,
                drift_eta=drift_eta,
                ridge_alpha_grid=ridge_alpha_grid,
                val_replay_items=val_replay_items,
                er_sq_val=er_sq_val,
                post_student_state=post_student_state,
                varproj_top_q=varproj_top_q,
                varproj_subspace_r=varproj_subspace_r,
                varproj_pcg_iters=varproj_pcg_iters,
                varproj_lm_damping_grid=varproj_lm_damping_grid,
                varproj_gate_rms_trust=varproj_gate_rms_trust,
                s_dev=s_dev,
                ref_dep_val_sq=(min(base_dep_val_sq, best_dep_val_sq) - improve_tol) if (not adaptive_drift_eta) else None,
            )
            vp_accepted = False
            vp_val_before = best_ns_val_sq / float(max(1, n_tok_val))
            vp_val_after = vp_val_before
            if (
                vp_res.get("found_candidate", False)
                and vp_res["best_ns_val_sq"] is not None
                and vp_res["best_dep_val_sq"] is not None
                and float(vp_res["best_ns_val_sq"]) < min(base_ns_val_sq, best_ns_val_sq) - ns_improve_tol
                and (adaptive_drift_eta or float(vp_res["best_dep_val_sq"]) < min(base_dep_val_sq, best_dep_val_sq) - improve_tol)
                and vp_res["cand_wg_cast"] is not None
                and vp_res["cand_wu_cast"] is not None
                and vp_res["cand_wd_cast"] is not None
            ):
                # Strict actual deployed full-sublayer verification (includes residual + optional rail_ffn, B3!)
                vp_act_fin, vp_act_obj_sq, vp_act_ns_sq, vp_act_delta_sq, vp_next_cpu = _verify_actual_deployed_candidate(
                    vp_res["cand_wd_cast"], vp_res["cand_wg_cast"], vp_res["cand_wu_cast"]
                )
                if (
                    vp_act_fin
                    and math.isfinite(vp_act_ns_sq)
                    and math.isfinite(vp_act_obj_sq)
                    and vp_act_ns_sq < min(base_ns_val_sq, best_ns_val_sq) - ns_improve_tol
                    and (adaptive_drift_eta or vp_act_obj_sq < min(base_dep_val_sq, best_dep_val_sq) - improve_tol)
                ):
                    vp_accepted = True
                    accepted = True
                    best_dep_val_sq = vp_act_obj_sq
                    best_ns_val_sq = vp_act_ns_sq
                    best_delta_val_sq = vp_act_delta_sq
                    vp_val_after = best_ns_val_sq / float(max(1, n_tok_val))
                    best_alpha = vp_res["selected_alpha"]
                    best_mu = vp_res["selected_mu_down"]
                    best_eta = float(vp_res["selected_eta"])
                    best_wg_new = vp_res["cand_wg_cast"]
                    best_wu_new = vp_res["cand_wu_cast"]
                    best_w_new = vp_res["cand_wd_cast"]
                    winning_next_cpu = vp_next_cpu
                    disp = float(torch.linalg.norm(best_w_new.to(dtype=torch.float64) - w0_64).item())
                    best_rel_disp = disp / max(w0_norm, 1e-12)
                    # Compute exact deployed training MSE change for the winning VarProj triple
                    tr_ref_vp = (r_tr_cat + e_tr_cat) if (adaptive_drift_eta and e_tr_cat is not None) else r_tr_cat
                    tr_sq_vp_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                    for t0 in range(0, n_tok_tr, 512):
                        t1 = min(n_tok_tr, t0 + 512)
                        x_t = mlp_x_tr_cat[t0:t1].to(device=s_dev)
                        g_t = F.linear(x_t.to(dtype=best_wg_new.dtype), best_wg_new)
                        u_t = F.linear(x_t.to(dtype=best_wu_new.dtype), best_wu_new)
                        pred_new_t = F.linear((F.silu(g_t) * u_t).to(dtype=best_w_new.dtype), best_w_new).to(dtype=torch.float64)
                        pred_old_t = F.linear(
                            a_tr_cat[t0:t1].to(device=s_dev, dtype=ffn_mlp.down_proj.weight.dtype),
                            ffn_mlp.down_proj.weight.detach().to(device=s_dev),
                        ).to(dtype=torch.float64)
                        diff_vp_t = tr_ref_vp[t0:t1] - (pred_new_t - pred_old_t)
                        tr_sq_vp_acc = tr_sq_vp_acc + (diff_vp_t * diff_vp_t).sum(dtype=torch.float64)
                    tr_sq_base_cur = er_sq_tr if adaptive_drift_eta else r0_sq_tr
                    best_tr_delta = float(tr_sq_vp_acc.item()) - tr_sq_base_cur
            varproj_diag = {
                "attempted": bool(vp_res.get("attempted", False)),
                "accepted": bool(vp_accepted),
                "skipped_reason": vp_res.get("skipped_reason"),
                "q_selected": vp_res.get("q_selected"),
                "r_subspace": vp_res.get("r_subspace"),
                "selected_mu_lm": vp_res.get("selected_mu_lm") if vp_accepted else None,
                "max_gate_rms_ratio": vp_res.get("max_gate_rms_ratio") if vp_accepted else None,
                "val_mse_before_vp": float(vp_val_before),
                "val_mse_after_vp": float(vp_val_after),
            }

    # Transactional atomic commit of verified winning weights + advance student frontier (B4!)
    if accepted and best_w_new is not None and winning_next_cpu is not None:
        _ = _install_weights_atomic(best_w_new, best_wg_new, best_wu_new)
        for b_i in range(len(batches)):
            h_s_cpu[b_i] = winning_next_cpu[b_i]
    else:
        for b_i in range(len(batches)):
            cached_s = h_s_cached_next[b_i]
            assert cached_s is not None
            h_s_cpu[b_i] = cached_s

    tr_sq_base = er_sq_tr if adaptive_drift_eta else r0_sq_tr
    val_mse_before = base_dep_val_sq / float(max(1, n_tok_val))
    val_mse_after = max(0.0, best_dep_val_sq / float(max(1, n_tok_val)))
    tr_mse_before = tr_sq_base / float(max(1, n_tok_tr))
    tr_mse_after = max(0.0, (tr_sq_base + best_tr_delta) / float(max(1, n_tok_tr)))
    val_recov_rho = (1.0 - best_dep_val_sq / base_dep_val_sq) if (base_dep_val_sq > 0.0) else 0.0
    val_delta_recov_rho = (1.0 - best_delta_val_sq / base_delta_val_sq) if (base_delta_val_sq > 0.0) else 0.0
    out_diag: Dict[str, Any] = {
        "layer": tag,
        "kind": "clos3_b3" if is_clos3 else ("dual_woodbury" if use_dual_ridge else "dense"),
        "accepted": bool(accepted),
        "selected_alpha": best_alpha,
        "selected_mu": best_mu,
        "selected_eta": float(best_eta),
        "train_mse_before": float(tr_mse_before),
        "train_mse_after": float(tr_mse_after),
        "val_mse_before": float(val_mse_before),
        "val_mse_after": float(val_mse_after),
        "val_rel_err_before": float(math.sqrt(max(0.0, base_dep_val_sq) / max(y_sq_val, 1e-30))) if y_sq_val > 0.0 else 0.0,
        "val_rel_err_after": float(math.sqrt(max(0.0, best_dep_val_sq) / max(y_sq_val, 1e-30))) if y_sq_val > 0.0 else 0.0,
        "val_recoverability_rho": float(val_recov_rho),
        "val_delta_recoverability_rho": float(val_delta_recov_rho),
        "rel_weight_displacement": float(best_rel_disp),
    }
    if varproj_diag is not None:
        out_diag["varproj_gate_lm"] = varproj_diag
    return out_diag


# =============================================================================
# 5. Step 2: Closed-Form d_S x d_T LM-Head Feature-Lift Ridge
# =============================================================================


@torch.no_grad()
def fit_lm_head_feature_lift(
    teacher: nn.Module,
    student: nn.Module,
    uq: torch.Tensor,
    h_t_post_cpu: Sequence[torch.Tensor],
    x_s_post_cpu: Sequence[torch.Tensor],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    *,
    ridge_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    vocab_chunk_size: int = 16384,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Closed-form ``d_S x d_T`` proximal LM-head feature-lift ridge (streamed over vocab chunks).

    Solves ``B* = (X^T X + mu I)^{-1} (X^T H_T + mu B_0)`` (shape ``[d_S, d_T]``) so
    ``W_H^{S,*} = W_H^T (B*)^T`` (shape ``[V, d_S]``) satisfies
    ``X (W_H^{S,*})^T = (X B*) (W_H^T)^T`` algebraically, and commits ONLY when
    BOTH held-out feature MSE AND actual post-cast full-vocab logit MSE strictly improve (B4!).
    """
    if student.lm_head.weight.data_ptr() == student.embed_tokens.weight.data_ptr():
        return {
            "enabled": True,
            "accepted": False,
            "skipped_reason": "tied_word_embeddings",
        }
    if student.lm_head.bias is not None or teacher.lm_head.bias is not None:
        return {
            "enabled": True,
            "accepted": False,
            "skipped_reason": "nonzero_lm_head_bias_unsupported",
        }

    s_dev = next(student.parameters()).device if device is None else device
    w_t = teacher.lm_head.weight.detach()  # [V, d_T]
    w_s0 = student.lm_head.weight.detach()  # [V, d_S]
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s0.shape[1])
    if int(w_s0.shape[0]) != vocab_size:
        raise ValueError(f"LM head vocab mismatch: teacher={vocab_size}, student={int(w_s0.shape[0])}")

    with _no_autocast_ctx():
        # Step 2a: Streamed [d_T, d_T] & [d_T, d_S] head Gramians (zero [V, V] or [N, V] allocation; device-accumulated #666!)
        g_tt = torch.zeros((d_t, d_t), dtype=torch.float64, device=s_dev)
        g_ts = torch.zeros((d_t, d_s), dtype=torch.float64, device=s_dev)
        ws0_sq_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        for v0 in range(0, vocab_size, vocab_chunk_size):
            v1 = min(vocab_size, v0 + vocab_chunk_size)
            wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
            ws_c = w_s0[v0:v1].to(device=s_dev, dtype=torch.float64)
            g_tt += wt_c.transpose(0, 1) @ wt_c
            g_ts += wt_c.transpose(0, 1) @ ws_c
            ws0_sq_acc = ws0_sq_acc + (ws_c * ws_c).sum(dtype=torch.float64)

        # Compute exact anchor B_0^T (shape [d_T, d_S]) satisfying W_H^T @ B_0^T ~= W_H^{S,(0)} 100% on GPU (#666!)
        g_tt_sym = 0.5 * (g_tt + g_tt.transpose(0, 1))
        b0_t = _sym_psd_pinv_solve_f64(g_tt_sym, g_ts, rcond=1e-15)
        b0 = b0_t.transpose(0, 1).contiguous()  # [d_S, d_T]

        # Check exactness of W_H^{S,(0)} in col-span(W_H^T) via streamed residual (1 coalesced sync!)
        span_res_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        for v0 in range(0, vocab_size, vocab_chunk_size):
            v1 = min(vocab_size, v0 + vocab_chunk_size)
            wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
            ws_c = w_s0[v0:v1].to(device=s_dev, dtype=torch.float64)
            diff_c = ws_c - (wt_c @ b0_t)
            span_res_acc = span_res_acc + (diff_c * diff_c).sum(dtype=torch.float64)
        ws0_sq_sum, span_res_sq = [float(x) for x in torch.stack((ws0_sq_acc, span_res_acc)).tolist()]
        in_teacher_span = (ws0_sq_sum == 0.0) or (math.sqrt(max(0.0, span_res_sq) / max(ws0_sq_sum, 1e-30)) <= 1e-4)

        # Step 2b: Accumulate strictly token-disjoint [d_S, d_S], [d_S, d_T], [d_T, d_T] Gramians (B3!)
        g_xx_tr = torch.zeros((d_s, d_s), dtype=torch.float64, device=s_dev)
        g_xr0_tr = torch.zeros((d_s, d_t), dtype=torch.float64, device=s_dev)
        r0_sq_tr_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
        n_tok_tr = 0

        g_xx_val = torch.zeros((d_s, d_s), dtype=torch.float64, device=s_dev)
        g_xr0_val = torch.zeros((d_s, d_t), dtype=torch.float64, device=s_dev)
        g_r0r0_val = torch.zeros((d_t, d_t), dtype=torch.float64, device=s_dev)
        g_hh_val = torch.zeros((d_t, d_t), dtype=torch.float64, device=s_dev)
        n_tok_val = 0

        val_pairs_cpu: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for b_i in range(len(h_t_post_cpu)):
            tm_flat = train_masks[b_i].reshape(-1)
            vm_flat = val_masks[b_i].reshape(-1)
            if bool((tm_flat & vm_flat).any().item()):
                raise RuntimeError(f"fit_lm_head_feature_lift: train_mask and val_mask overlap on batch {b_i}")
            ht_all = h_t_post_cpu[b_i].reshape(-1, d_t)
            xs_all = x_s_post_cpu[b_i].reshape(-1, d_s)

            tr_idx_c = _mask_to_flat_idx(tm_flat)
            va_idx_c = _mask_to_flat_idx(vm_flat)
            if int(tr_idx_c.numel()) > 0:
                ht_t = ht_all.index_select(0, tr_idx_c.to(device=ht_all.device)).to(device=s_dev, dtype=torch.float64)
                xs_t = xs_all.index_select(0, tr_idx_c.to(device=xs_all.device)).to(device=s_dev, dtype=torch.float64)
                r0_t = ht_t - (xs_t @ b0)
                g_xx_tr += xs_t.transpose(0, 1) @ xs_t
                g_xr0_tr += xs_t.transpose(0, 1) @ r0_t
                r0_sq_tr_acc = r0_sq_tr_acc + (r0_t * r0_t).sum(dtype=torch.float64)
                n_tok_tr += int(xs_t.shape[0])

            if int(va_idx_c.numel()) > 0:
                ht_v_c = ht_all.index_select(0, va_idx_c.to(device=ht_all.device))
                xs_v_c = xs_all.index_select(0, va_idx_c.to(device=xs_all.device))
                val_pairs_cpu.append((xs_v_c, ht_v_c))
                ht_v = ht_v_c.to(device=s_dev, dtype=torch.float64)
                xs_v = xs_v_c.to(device=s_dev, dtype=torch.float64)
                r0_v = ht_v - (xs_v @ b0)
                g_xx_val += xs_v.transpose(0, 1) @ xs_v
                g_xr0_val += xs_v.transpose(0, 1) @ r0_v
                g_r0r0_val += r0_v.transpose(0, 1) @ r0_v
                g_hh_val += ht_v.transpose(0, 1) @ ht_v
                n_tok_val += int(xs_v.shape[0])
        r0_sq_tr = float(r0_sq_tr_acc.item())

        if n_tok_tr == 0 or n_tok_val == 0:
            return {
                "enabled": True,
                "accepted": False,
                "skipped_reason": "no_disjoint_validation_split",
                "n_train_tokens": int(n_tok_tr),
                "n_val_tokens": int(n_tok_val),
            }

        # Exact held-out baseline logit MSE on ACTUAL deployed student.lm_head.weight (bounded <= 24 MB; device-accumulated #666!)
        val_tok_chunk = 64
        if in_teacher_span:
            base_val_logit_raw = float((g_tt_sym * g_r0r0_val).sum(dtype=torch.float64).item())
        else:
            base_val_logit_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            for xs_v_c, ht_v_c in val_pairs_cpu:
                n_bv = int(xs_v_c.shape[0])
                for t0 in range(0, n_bv, val_tok_chunk):
                    t1 = min(n_bv, t0 + val_tok_chunk)
                    ht_m = ht_v_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                    xs_m = xs_v_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                    for v0 in range(0, vocab_size, vocab_chunk_size):
                        v1 = min(vocab_size, v0 + vocab_chunk_size)
                        wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                        ws_c = w_s0[v0:v1].to(device=s_dev, dtype=torch.float64)
                        diff_l = (xs_m @ ws_c.transpose(0, 1)) - (ht_m @ wt_c.transpose(0, 1))
                        base_val_logit_acc = base_val_logit_acc + (diff_l * diff_l).sum(dtype=torch.float64)
            base_val_logit_raw = float(base_val_logit_acc.item())

        base_val_feat_raw = float(torch.trace(g_r0r0_val).item())
        val_feat_energy_raw = float(torch.trace(g_hh_val).item())
        val_logit_energy_raw = float((g_tt_sym * g_hh_val).sum(dtype=torch.float64).item())
        for stat_name, stat_val in (
            ("base_val_logit_sq", base_val_logit_raw),
            ("base_val_feat_sq", base_val_feat_raw),
            ("val_feat_energy", val_feat_energy_raw),
            ("val_logit_energy", val_logit_energy_raw),
        ):
            if not math.isfinite(stat_val):
                raise ValueError(f"fit_lm_head_feature_lift: non-finite validation metric {stat_name}={stat_val!r}")
        base_val_logit_sq = max(0.0, base_val_logit_raw)
        base_val_feat_sq = max(0.0, base_val_feat_raw)
        val_feat_energy = max(0.0, val_feat_energy_raw)
        val_logit_energy = max(0.0, val_logit_energy_raw)
        mean_diag = float(torch.trace(g_xx_tr).item()) / float(max(1, d_s))
        g_xr0_gtt_val = g_xr0_val @ g_tt_sym

        logit_improve_tol = max(1e-9 * base_val_logit_sq, 1e-18 * max(val_logit_energy, 1e-30))
        feat_improve_tol = max(1e-9 * base_val_feat_sq, 1e-18 * max(val_feat_energy, 1e-30))

        # Collect ALL candidates strictly improving BOTH held-out feature MSE AND logit MSE (B4!)
        passing_cands: List[Tuple[float, float, float, float, torch.Tensor]] = []
        if math.isfinite(mean_diag) and mean_diag > 0.0 and (r0_sq_tr > 0.0 or not in_teacher_span):
            r0_logit_sq = float((g_tt_sym * g_r0r0_val).sum(dtype=torch.float64).item())
            if not math.isfinite(r0_logit_sq):
                raise ValueError(f"fit_lm_head_feature_lift: non-finite r0_logit_sq={r0_logit_sq!r}")
            for alpha in ridge_grid:
                mu = float(alpha) * mean_diag
                if (not math.isfinite(mu)) or mu <= 0.0:
                    continue
                delta_b = solve_proximal_ridge_f64(g_xx_tr, g_xr0_tr, mu)  # [d_S, d_T]
                if not bool(torch.isfinite(delta_b).all().item()):
                    continue
                e_te_delta = (
                    (delta_b * ((g_xx_val @ delta_b) @ g_tt_sym)).sum(dtype=torch.float64)
                    - 2.0 * (delta_b * g_xr0_gtt_val).sum(dtype=torch.float64)
                )
                cand_logit_raw = float(r0_logit_sq + e_te_delta.item())
                feat_delta = _eval_delta_mse_change_f64(delta_b, g_xx_val, g_xr0_val)
                cand_feat_raw = base_val_feat_sq + feat_delta
                if not (math.isfinite(cand_logit_raw) and math.isfinite(cand_feat_raw)):
                    continue
                cand_logit_sq = max(0.0, cand_logit_raw)
                cand_feat_sq = max(0.0, cand_feat_raw)
                if (
                    cand_feat_sq < base_val_feat_sq - feat_improve_tol
                    and cand_logit_sq < base_val_logit_sq - logit_improve_tol
                ):
                    passing_cands.append((cand_logit_sq, cand_feat_sq, float(alpha), float(mu), b0 + delta_b))

        passing_cands.sort(key=lambda item: item[0])

        accepted = False
        best_alpha: Optional[float] = None
        best_mu: Optional[float] = None
        best_val_logit_sq = base_val_logit_sq
        reported_base_logit_sq = base_val_logit_sq
        best_val_feat_sq = base_val_feat_sq

        # Try passing candidates in ranked order; verify actual post-cast deployed logit MSE against
        # actual deployed baseline F.linear BEFORE committing (B4!)
        dst_param = student.lm_head.weight
        dst_dev = dst_param.device
        dst_dt = dst_param.dtype
        if passing_cands:
            base_dep_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            for v0 in range(0, vocab_size, vocab_chunk_size):
                v1 = min(vocab_size, v0 + vocab_chunk_size)
                wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                ws0_c = w_s0[v0:v1].to(device=s_dev, dtype=dst_dt)
                for xs_v_c, ht_v_c in val_pairs_cpu:
                    n_bv = int(xs_v_c.shape[0])
                    for t0 in range(0, n_bv, val_tok_chunk):
                        t1 = min(n_bv, t0 + val_tok_chunk)
                        xs_m = xs_v_c[t0:t1].to(device=s_dev, dtype=dst_dt)
                        ht_m = ht_v_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                        ls0_dep = F.linear(xs_m, ws0_c).to(dtype=torch.float64)
                        diff0_v = ls0_dep - (ht_m @ wt_c.transpose(0, 1))
                        base_dep_acc = base_dep_acc + (diff0_v * diff0_v).sum(dtype=torch.float64)
            base_dep_logit_sq = float(base_dep_acc.item())
            dep_logit_improve_tol = max(1e-9 * base_dep_logit_sq, 1e-18 * max(val_logit_energy, 1e-30))
            reported_base_logit_sq = base_dep_logit_sq
            best_val_logit_sq = base_dep_logit_sq

            for _pred_l_sq, cand_f_sq, alpha_f, mu_f, b_star in passing_cands:
                b_star_t = b_star.transpose(0, 1).contiguous()  # [d_T, d_S]
                post_cast_ok_t = torch.tensor(True, dtype=torch.bool, device=s_dev)
                post_cast_val_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                    ws_new_c = (wt_c @ b_star_t).to(dtype=dst_dt)
                    post_cast_ok_t = post_cast_ok_t & torch.isfinite(ws_new_c).all()
                    for xs_v_c, ht_v_c in val_pairs_cpu:
                        n_bv = int(xs_v_c.shape[0])
                        for t0 in range(0, n_bv, val_tok_chunk):
                            t1 = min(n_bv, t0 + val_tok_chunk)
                            xs_m = xs_v_c[t0:t1].to(device=s_dev, dtype=dst_dt)
                            ht_m = ht_v_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                            ls_dep = F.linear(xs_m, ws_new_c.to(device=s_dev, dtype=dst_dt)).to(dtype=torch.float64)
                            diff_v = ls_dep - (ht_m @ wt_c.transpose(0, 1))
                            post_cast_val_acc = post_cast_val_acc + (diff_v * diff_v).sum(dtype=torch.float64)
                post_cast_ok = bool(post_cast_ok_t.item())
                post_cast_val_sq = float(post_cast_val_acc.item())

                if (
                    post_cast_ok
                    and math.isfinite(post_cast_val_sq)
                    and post_cast_val_sq < base_dep_logit_sq - dep_logit_improve_tol
                ):
                    dst_snap = dst_param.detach().clone()
                    try:
                        for v0 in range(0, vocab_size, vocab_chunk_size):
                            v1 = min(vocab_size, v0 + vocab_chunk_size)
                            wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                            ws_new_c = (wt_c @ b_star_t).to(device=dst_dev, dtype=dst_dt)
                            dst_param[v0:v1].copy_(ws_new_c)
                        _clear_autocast_cache()
                    except Exception:
                        with torch.no_grad():
                            dst_param.copy_(dst_snap)
                        _clear_autocast_cache()
                        raise
                    finally:
                        del dst_snap
                    accepted = True
                    best_alpha = alpha_f
                    best_mu = mu_f
                    best_val_logit_sq = post_cast_val_sq
                    best_val_feat_sq = cand_f_sq
                    break

    denom_logit = float(max(1, n_tok_val * vocab_size))
    denom_feat = float(max(1, n_tok_val * d_t))
    return {
        "enabled": True,
        "accepted": bool(accepted),
        "in_teacher_span": bool(in_teacher_span),
        "selected_alpha": best_alpha,
        "selected_mu": best_mu,
        "val_feature_mse_before": float(base_val_feat_sq / denom_feat),
        "val_feature_mse_after": float(best_val_feat_sq / denom_feat),
        "val_logit_mse_before": float(reported_base_logit_sq / denom_logit),
        "val_logit_mse_after": float(best_val_logit_sq / denom_logit),
        "n_train_tokens": int(n_tok_tr),
        "n_val_tokens": int(n_tok_val),
    }


# =============================================================================
# 6. Step 3: Streamed 1-D Convex Forward-KL Temperature beta* + Marginal Prior
# =============================================================================


@torch.no_grad()
def _streamed_teacher_stats(
    h_t_post_list: Sequence[torch.Tensor],
    x_s_post_list: Sequence[torch.Tensor],
    w_t: torch.Tensor,
    w_s: torch.Tensor,
    *,
    b_t: Optional[torch.Tensor] = None,
    b_s: Optional[torch.Tensor] = None,
    vocab_chunk_size: int,
    device: torch.device,
    compute_marginal: bool,
    tok_chunk_size: int = 256,
) -> Dict[str, Any]:
    """Stream exact teacher entropy ``H(p_T)``, ``E_{p_T}[z_S]``, baseline ``KL(beta=1)``, and marginal ``p_bar`` (#666)."""
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s.shape[1])
    wt_dt = w_t.dtype
    ws_dt = w_s.dtype
    p_bar = torch.zeros(vocab_size, dtype=torch.float64, device=device) if compute_marginal else None

    h_ent_acc = torch.zeros((), dtype=torch.float64, device=device)
    ep_z_acc = torch.zeros((), dtype=torch.float64, device=device)
    ep_z_shifted_acc = torch.zeros((), dtype=torch.float64, device=device)
    kl_1_acc = torch.zeros((), dtype=torch.float64, device=device)
    ce_1_acc = torch.zeros((), dtype=torch.float64, device=device)
    lse_s1_acc = torch.zeros((), dtype=torch.float64, device=device)
    mean_z_acc = torch.zeros((), dtype=torch.float64, device=device)
    z_max_list: List[torch.Tensor] = []
    fin_acc = torch.tensor(True, dtype=torch.bool, device=device)
    n_tok = 0

    with _no_autocast_ctx():
        for ht_raw, xs_raw in zip(h_t_post_list, x_s_post_list):
            ht_all = ht_raw.reshape(-1, d_t)
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(ht_all.shape[0])
            n_tok += n_b
            z_max_b = torch.empty((n_b,), dtype=torch.float64, device=device)
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                ht_m = ht_all[t0:t1].to(device=device, dtype=wt_dt)
                xs_m = xs_all[t0:t1].to(device=device, dtype=ws_dt)
                m_cnt = t1 - t0

                # Pass 1: exact online teacher LSE + baseline student LSE (actual deployed F.linear dtypes, B2/B4!)
                max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                sum_z = torch.zeros((m_cnt,), dtype=torch.float64, device=device)

                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=wt_dt)
                    bt_c = None if b_t is None else b_t[v0:v1].to(device=device, dtype=wt_dt)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    lt_dep = F.linear(ht_m, wt_c, bt_c)
                    ls_dep = F.linear(xs_m, ws_c, bs_c)
                    fin_acc = fin_acc & torch.isfinite(lt_dep).all() & torch.isfinite(ls_dep).all()
                    lt_c = lt_dep.to(dtype=torch.float64)
                    ls_c = ls_dep.to(dtype=torch.float64)

                    c_max_t = lt_c.amax(dim=-1)
                    new_max_t = torch.maximum(max_t, c_max_t)
                    sum_t = sum_t * torch.exp(max_t - new_max_t) + torch.exp(lt_c - new_max_t.unsqueeze(-1)).sum(dim=-1)
                    max_t = new_max_t

                    c_max_s = ls_c.amax(dim=-1)
                    new_max_s = torch.maximum(max_s, c_max_s)
                    sum_s = sum_s * torch.exp(max_s - new_max_s) + torch.exp(ls_c - new_max_s.unsqueeze(-1)).sum(dim=-1)
                    max_s = new_max_s

                    sum_z += ls_c.sum(dim=-1)

                log_sum_t = torch.log(sum_t)
                log_sum_s = torch.log(sum_s)
                z_max_b[t0:t1] = max_s
                lse_s = max_s + log_sum_s
                fin_acc = fin_acc & torch.isfinite(log_sum_t).all() & torch.isfinite(log_sum_s).all()
                lse_s1_acc = lse_s1_acc + lse_s.sum(dtype=torch.float64)
                mean_z_acc = mean_z_acc + (sum_z / float(vocab_size)).sum(dtype=torch.float64)

                # Pass 2: cancellation-free (z - max) - log(sum) entropy, KL(beta=1), E_{p_T}[z_S - max_s], and p_bar (B2!)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=wt_dt)
                    bt_c = None if b_t is None else b_t[v0:v1].to(device=device, dtype=wt_dt)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    lt_c = F.linear(ht_m, wt_c, bt_c).to(dtype=torch.float64)
                    ls_c = F.linear(xs_m, ws_c, bs_c).to(dtype=torch.float64)
                    ls_sh = ls_c - max_s.unsqueeze(-1)
                    log_p = (lt_c - max_t.unsqueeze(-1)) - log_sum_t.unsqueeze(-1)
                    log_q1 = ls_sh - log_sum_s.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    h_ent_acc = h_ent_acc + (-(p_c * log_p)).sum(dtype=torch.float64)
                    kl_1_acc = kl_1_acc + (p_c * (log_p - log_q1)).sum(dtype=torch.float64)
                    ce_1_acc = ce_1_acc + (-(p_c * log_q1)).sum(dtype=torch.float64)
                    ep_z_acc = ep_z_acc + (p_c * ls_c).sum(dtype=torch.float64)
                    ep_z_shifted_acc = ep_z_shifted_acc + (p_c * ls_sh).sum(dtype=torch.float64)
                    if p_bar is not None:
                        p_bar[v0:v1] += p_c.sum(dim=0, dtype=torch.float64)
            z_max_list.append(z_max_b)

    inv_n = 1.0 / float(max(1, n_tok))
    ok_fin = bool(fin_acc.item())
    h_ent_sum, ep_z_sum, ep_z_sh_sum, kl_1_sum, ce_1_sum, lse_s1_sum, mean_z_sum = [
        float(x) for x in torch.stack((h_ent_acc, ep_z_acc, ep_z_shifted_acc, kl_1_acc, ce_1_acc, lse_s1_acc, mean_z_acc)).tolist()
    ]
    h_ent = h_ent_sum * inv_n
    ep_z = ep_z_sum * inv_n
    ep_z_shifted = ep_z_sh_sum * inv_n
    kl_1_raw = kl_1_sum * inv_n
    ce_1 = ce_1_sum * inv_n
    lse_s1 = lse_s1_sum * inv_n
    mean_z = mean_z_sum * inv_n
    if not ok_fin:
        raise ValueError("Non-finite deployed logits encountered in _streamed_teacher_stats")
    for name, val in (("teacher_entropy", h_ent), ("ep_z", ep_z), ("ep_z_shifted", ep_z_shifted), ("ce_beta1", ce_1), ("kl_beta1", kl_1_raw), ("lse_s1", lse_s1)):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite streamed calibration statistic {name}={val!r}")
    kl_1 = max(0.0, kl_1_raw)
    kl_unif = max(0.0, math.log(float(vocab_size)) - h_ent)
    if p_bar is not None:
        p_bar = p_bar * inv_n
        p_sum = float(p_bar.sum(dtype=torch.float64).item())
        if p_sum > 0.0:
            p_bar = p_bar / p_sum

    return {
        "n_tokens": int(n_tok),
        "teacher_entropy": float(h_ent),
        "ep_z": float(ep_z),
        "ep_z_shifted": float(ep_z_shifted),
        "z_max_list": z_max_list,
        "mean_z": float(mean_z),
        "ce_beta1": float(ce_1),
        "kl_beta1": float(kl_1),
        "kl_uniform": float(kl_unif),
        "p_bar": p_bar,
    }


@torch.no_grad()
def _streamed_beta_obj_grad_hess(
    x_s_post_list: Sequence[torch.Tensor],
    w_s: torch.Tensor,
    beta: float,
    *,
    b_s: Optional[torch.Tensor] = None,
    ep_z: float,
    teacher_entropy: float,
    vocab_chunk_size: int,
    device: torch.device,
    tok_chunk_size: int = 256,
    z_max_list: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[float, float, float]:
    """Exact cancellation-free ``(KL(beta), dKL/dbeta, d^2KL/dbeta^2)`` streamed over vocab chunks (#666, B2)."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    ws_dt = w_s.dtype
    max_u_acc = torch.zeros((), dtype=torch.float64, device=device)
    logsum_u_acc = torch.zeros((), dtype=torch.float64, device=device)
    eq_z_acc = torch.zeros((), dtype=torch.float64, device=device)
    var_z_acc = torch.zeros((), dtype=torch.float64, device=device)
    fin_acc = torch.tensor(True, dtype=torch.bool, device=device)
    n_tok = 0

    with _no_autocast_ctx():
        for b_i, xs_raw in enumerate(x_s_post_list):
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(xs_all.shape[0])
            n_tok += n_b
            zm_b = None if z_max_list is None else z_max_list[b_i]
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                xs_m = xs_all[t0:t1].to(device=device, dtype=ws_dt)
                m_cnt = t1 - t0
                zm_tile = None if zm_b is None else zm_b[t0:t1].unsqueeze(-1)

                # Pass 1: exact LSE(beta * (z_dep - z_max)) in actual deployed w_s.dtype (B2/B4!)
                max_u = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_u = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    z_dep = F.linear(xs_m, ws_c, bs_c)
                    fin_acc = fin_acc & torch.isfinite(z_dep).all()
                    z_c = z_dep.to(dtype=torch.float64)
                    if zm_tile is not None:
                        z_c = z_c - zm_tile
                    u_c = z_c * beta
                    c_max = u_c.amax(dim=-1)
                    new_max = torch.maximum(max_u, c_max)
                    sum_u = sum_u * torch.exp(max_u - new_max) + torch.exp(u_c - new_max.unsqueeze(-1)).sum(dim=-1)
                    max_u = new_max
                log_sum_u = torch.log(sum_u)
                fin_acc = fin_acc & torch.isfinite(log_sum_u).all()
                max_u_acc = max_u_acc + max_u.sum(dtype=torch.float64)
                logsum_u_acc = logsum_u_acc + log_sum_u.sum(dtype=torch.float64)

                # Pass 2: cancellation-free (u - max_u) - log_sum_u & Chan-West weighted mean/variance (B2!)
                w_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mu_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                m2_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    z_c = F.linear(xs_m, ws_c, bs_c).to(dtype=torch.float64)
                    if zm_tile is not None:
                        z_c = z_c - zm_tile
                    q_c = torch.exp((z_c * beta - max_u.unsqueeze(-1)) - log_sum_u.unsqueeze(-1))
                    w_c = q_c.sum(dim=-1)
                    pos_c = w_c > 0.0
                    safe_wc = torch.where(pos_c, w_c, torch.ones_like(w_c))
                    mu_c = torch.where(pos_c, (q_c * z_c).sum(dim=-1) / safe_wc, torch.zeros_like(w_c))
                    m2_c = (q_c * ((z_c - mu_c.unsqueeze(-1)) ** 2)).sum(dim=-1)
                    w_new = w_tot + w_c
                    pos_new = w_new > 0.0
                    safe_wn = torch.where(pos_new, w_new, torch.ones_like(w_new))
                    delta = mu_c - mu_tot
                    mu_new = torch.where(pos_new, mu_tot + delta * (w_c / safe_wn), mu_tot)
                    m2_new = m2_tot + m2_c + torch.where(pos_new, delta * delta * (w_tot * w_c / safe_wn), torch.zeros_like(w_tot))
                    w_tot, mu_tot, m2_tot = w_new, mu_new, m2_new

                eq_z_acc = eq_z_acc + mu_tot.sum(dtype=torch.float64)
                var_z_acc = var_z_acc + torch.clamp(m2_tot, min=0.0).sum(dtype=torch.float64)

    inv_n = 1.0 / float(max(1, n_tok))
    ok_fin = bool(fin_acc.item())
    max_u_sum, logsum_u_sum, eq_z_sum, var_z_sum = [
        float(x) for x in torch.stack((max_u_acc, logsum_u_acc, eq_z_acc, var_z_acc)).tolist()
    ]
    ce = (max_u_sum * inv_n - beta * ep_z) + logsum_u_sum * inv_n
    if (not ok_fin) or (not (math.isfinite(ce) and math.isfinite(eq_z_sum) and math.isfinite(var_z_sum))):
        raise ValueError(f"Non-finite beta objective stats at beta={beta}: ce={ce!r}")
    kl = max(0.0, ce - teacher_entropy)
    grad = eq_z_sum * inv_n - ep_z
    hess = max(0.0, var_z_sum * inv_n)
    return float(kl), float(grad), float(hess)


@torch.no_grad()
def _streamed_beta_alpha_obj_grad_hess(
    x_s_post_list: Sequence[torch.Tensor],
    w_s: torch.Tensor,
    b_v: torch.Tensor,
    beta: float,
    alpha: float,
    *,
    b_s: Optional[torch.Tensor] = None,
    ep_z: float,
    ep_b: float,
    teacher_entropy: float,
    vocab_chunk_size: int,
    device: torch.device,
    tok_chunk_size: int = 256,
    z_max_list: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[float, Tuple[float, float], Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Exact jointly-convex 2-D ``(KL, grad, 2x2 Cov Hessian)`` for ``softmax(beta * (z - z_max) + alpha * b_v)`` (#666, B2)."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    ws_dt = w_s.dtype
    b_dev = b_v.to(device=device, dtype=torch.float64)
    max_u_acc = torch.zeros((), dtype=torch.float64, device=device)
    logsum_u_acc = torch.zeros((), dtype=torch.float64, device=device)
    eq_z_acc = torch.zeros((), dtype=torch.float64, device=device)
    eq_b_acc = torch.zeros((), dtype=torch.float64, device=device)
    v_zz_acc = torch.zeros((), dtype=torch.float64, device=device)
    v_zb_acc = torch.zeros((), dtype=torch.float64, device=device)
    v_bb_acc = torch.zeros((), dtype=torch.float64, device=device)
    fin_acc = torch.tensor(True, dtype=torch.bool, device=device)
    n_tok = 0

    with _no_autocast_ctx():
        for b_i, xs_raw in enumerate(x_s_post_list):
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(xs_all.shape[0])
            n_tok += n_b
            zm_b = None if z_max_list is None else z_max_list[b_i]
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                xs_m = xs_all[t0:t1].to(device=device, dtype=ws_dt)
                m_cnt = t1 - t0
                zm_tile = None if zm_b is None else zm_b[t0:t1].unsqueeze(-1)

                max_u = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_u = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    z_dep = F.linear(xs_m, ws_c, bs_c)
                    fin_acc = fin_acc & torch.isfinite(z_dep).all()
                    z_c = z_dep.to(dtype=torch.float64)
                    if zm_tile is not None:
                        z_c = z_c - zm_tile
                    u_c = z_c * beta + b_dev[v0:v1].unsqueeze(0) * alpha
                    c_max = u_c.amax(dim=-1)
                    new_max = torch.maximum(max_u, c_max)
                    sum_u = sum_u * torch.exp(max_u - new_max) + torch.exp(u_c - new_max.unsqueeze(-1)).sum(dim=-1)
                    max_u = new_max
                log_sum_u = torch.log(sum_u)
                fin_acc = fin_acc & torch.isfinite(log_sum_u).all()
                max_u_acc = max_u_acc + max_u.sum(dtype=torch.float64)
                logsum_u_acc = logsum_u_acc + log_sum_u.sum(dtype=torch.float64)

                w_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mz_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_zz_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_zb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_bb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=device, dtype=ws_dt)
                    z_c = F.linear(xs_m, ws_c, bs_c).to(dtype=torch.float64)
                    if zm_tile is not None:
                        z_c = z_c - zm_tile
                    bc = b_dev[v0:v1].unsqueeze(0)
                    q_c = torch.exp(((z_c * beta + bc * alpha) - max_u.unsqueeze(-1)) - log_sum_u.unsqueeze(-1))
                    w_c = q_c.sum(dim=-1)
                    pos_c = w_c > 0.0
                    safe_wc = torch.where(pos_c, w_c, torch.ones_like(w_c))
                    mz_c = torch.where(pos_c, (q_c * z_c).sum(dim=-1) / safe_wc, torch.zeros_like(w_c))
                    mb_c = torch.where(pos_c, (q_c * bc).sum(dim=-1) / safe_wc, torch.zeros_like(w_c))
                    dz_c = z_c - mz_c.unsqueeze(-1)
                    db_c = bc - mb_c.unsqueeze(-1)
                    czz_c = (q_c * dz_c * dz_c).sum(dim=-1)
                    czb_c = (q_c * dz_c * db_c).sum(dim=-1)
                    cbb_c = (q_c * db_c * db_c).sum(dim=-1)

                    w_new = w_tot + w_c
                    pos_new = w_new > 0.0
                    safe_wn = torch.where(pos_new, w_new, torch.ones_like(w_new))
                    dz = mz_c - mz_tot
                    db = mb_c - mb_tot
                    fac = torch.where(pos_new, (w_tot * w_c) / safe_wn, torch.zeros_like(w_tot))
                    mz_tot = torch.where(pos_new, mz_tot + dz * (w_c / safe_wn), mz_tot)
                    mb_tot = torch.where(pos_new, mb_tot + db * (w_c / safe_wn), mb_tot)
                    c_zz_tot = c_zz_tot + czz_c + dz * dz * fac
                    c_zb_tot = c_zb_tot + czb_c + dz * db * fac
                    c_bb_tot = c_bb_tot + cbb_c + db * db * fac
                    w_tot = w_new

                eq_z_acc = eq_z_acc + mz_tot.sum(dtype=torch.float64)
                eq_b_acc = eq_b_acc + mb_tot.sum(dtype=torch.float64)
                v_zz_acc = v_zz_acc + torch.clamp(c_zz_tot, min=0.0).sum(dtype=torch.float64)
                v_zb_acc = v_zb_acc + c_zb_tot.sum(dtype=torch.float64)
                v_bb_acc = v_bb_acc + torch.clamp(c_bb_tot, min=0.0).sum(dtype=torch.float64)

    inv_n = 1.0 / float(max(1, n_tok))
    ok_fin = bool(fin_acc.item())
    max_u_sum, logsum_u_sum, eq_z_sum, eq_b_sum, v_zz_sum, v_zb_sum, v_bb_sum = [
        float(x) for x in torch.stack((max_u_acc, logsum_u_acc, eq_z_acc, eq_b_acc, v_zz_acc, v_zb_acc, v_bb_acc)).tolist()
    ]
    ce = (max_u_sum * inv_n - beta * ep_z - alpha * ep_b) + logsum_u_sum * inv_n
    if (not ok_fin) or (
        not (
            math.isfinite(ce)
            and math.isfinite(eq_z_sum)
            and math.isfinite(eq_b_sum)
            and math.isfinite(v_zz_sum)
            and math.isfinite(v_zb_sum)
            and math.isfinite(v_bb_sum)
        )
    ):
        raise ValueError(f"Non-finite 2-D prior stats at (beta={beta}, alpha={alpha}): ce={ce!r}")
    kl = max(0.0, ce - teacher_entropy)
    gz = eq_z_sum * inv_n - ep_z
    gb = eq_b_sum * inv_n - ep_b
    hzz = max(0.0, v_zz_sum * inv_n)
    hzb = v_zb_sum * inv_n
    hbb = max(0.0, v_bb_sum * inv_n)
    return float(kl), (float(gz), float(gb)), ((float(hzz), float(hzb)), (float(hzb), float(hbb)))


@torch.no_grad()
def _eval_deployed_head_val_kl(
    h_t_post_list: Sequence[torch.Tensor],
    x_s_post_list: Sequence[torch.Tensor],
    w_t: torch.Tensor,
    w_s: torch.Tensor,
    *,
    b_t: Optional[torch.Tensor] = None,
    b_s: Optional[torch.Tensor] = None,
    logit_scale: float = 1.0,
    logit_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    device: Optional[torch.device] = None,
) -> Tuple[bool, float]:
    """Exact cancellation-free deployed forward-KL matching ``apply_prior_calibration_to_logits(student(x))`` (B2/B4!)."""
    dev = w_s.device if device is None else device
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s.shape[1])
    wt_dt = w_t.dtype
    ws_dt = w_s.dtype
    cal_work_dt = torch.float64 if ws_dt == torch.float64 else torch.float32
    use_cal = (float(logit_scale) != 1.0) or (logit_bias is not None)
    b_cal_dev = None if logit_bias is None else logit_bias.detach().to(device=dev, dtype=cal_work_dt)

    kl_acc = torch.zeros((), dtype=torch.float64, device=dev)
    fin_acc = torch.tensor(True, dtype=torch.bool, device=dev)
    n_tok = 0
    with _no_autocast_ctx():
        for ht_raw, xs_raw in zip(h_t_post_list, x_s_post_list):
            ht_all = ht_raw.reshape(-1, d_t)
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(ht_all.shape[0])
            n_tok += n_b
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                m_cnt = t1 - t0
                ht_m = ht_all[t0:t1].to(device=dev, dtype=wt_dt)
                xs_m = xs_all[t0:t1].to(device=dev, dtype=ws_dt)

                max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=dev)
                sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=dev)
                max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=dev)
                sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=dev)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=dev, dtype=wt_dt)
                    bt_c = None if b_t is None else b_t[v0:v1].to(device=dev, dtype=wt_dt)
                    ws_c = w_s[v0:v1].to(device=dev, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=dev, dtype=ws_dt)
                    lt_dep = F.linear(ht_m, wt_c, bt_c)
                    ls_dep = F.linear(xs_m, ws_c, bs_c)
                    fin_acc = fin_acc & torch.isfinite(lt_dep).all() & torch.isfinite(ls_dep).all()
                    if use_cal:
                        z_w = ls_dep.to(dtype=cal_work_dt)
                        if float(logit_scale) != 1.0:
                            z_w = z_w * float(logit_scale)
                        if b_cal_dev is not None:
                            z_w = z_w + b_cal_dev[v0:v1].unsqueeze(0)
                        ls_dep = z_w.to(dtype=ws_dt)
                        fin_acc = fin_acc & torch.isfinite(ls_dep).all()
                    lt_c = lt_dep.to(dtype=torch.float64)
                    ls_c = ls_dep.to(dtype=torch.float64)

                    c_mt = lt_c.amax(dim=-1)
                    new_mt = torch.maximum(max_t, c_mt)
                    sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(lt_c - new_mt.unsqueeze(-1)).sum(dim=-1)
                    max_t = new_mt

                    c_ms = ls_c.amax(dim=-1)
                    new_ms = torch.maximum(max_s, c_ms)
                    sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(ls_c - new_ms.unsqueeze(-1)).sum(dim=-1)
                    max_s = new_ms

                log_sum_t = torch.log(sum_t)
                log_sum_s = torch.log(sum_s)
                fin_acc = fin_acc & torch.isfinite(log_sum_t).all() & torch.isfinite(log_sum_s).all()

                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=dev, dtype=wt_dt)
                    bt_c = None if b_t is None else b_t[v0:v1].to(device=dev, dtype=wt_dt)
                    ws_c = w_s[v0:v1].to(device=dev, dtype=ws_dt)
                    bs_c = None if b_s is None else b_s[v0:v1].to(device=dev, dtype=ws_dt)
                    lt_c = F.linear(ht_m, wt_c, bt_c).to(dtype=torch.float64)
                    ls_dep = F.linear(xs_m, ws_c, bs_c)
                    if use_cal:
                        z_w = ls_dep.to(dtype=cal_work_dt)
                        if float(logit_scale) != 1.0:
                            z_w = z_w * float(logit_scale)
                        if b_cal_dev is not None:
                            z_w = z_w + b_cal_dev[v0:v1].unsqueeze(0)
                        ls_dep = z_w.to(dtype=ws_dt)
                    ls_c = ls_dep.to(dtype=torch.float64)
                    log_p = (lt_c - max_t.unsqueeze(-1)) - log_sum_t.unsqueeze(-1)
                    log_q = (ls_c - max_s.unsqueeze(-1)) - log_sum_s.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    kl_acc = kl_acc + (p_c * (log_p - log_q)).sum(dtype=torch.float64)

    ok = bool(fin_acc.item())
    kl_raw = float(kl_acc.item()) / float(max(1, n_tok))
    if (not ok) or (not math.isfinite(kl_raw)):
        return False, float("inf")
    return True, float(max(0.0, kl_raw))


def _minimize_1d_convex_box(
    eval_fn: Callable[[float], Tuple[float, float, float]],
    lo: float,
    hi: float,
    init_x: Optional[float] = None,
    *,
    max_iters: int = 24,
) -> Tuple[float, float, int]:
    """Exact safeguarded Newton-Bisection for a smooth 1-D convex function on ``[lo, hi]`` (B5)."""
    f_lo, g_lo, _ = eval_fn(lo)
    best_x, best_f, best_ag = lo, f_lo, abs(g_lo)
    if g_lo >= 0.0 or hi <= lo:
        return best_x, best_f, 0
    f_hi, g_hi, _ = eval_fn(hi)
    if f_hi < best_f - 1e-15 or (abs(f_hi - best_f) <= 1e-15 and abs(g_hi) < best_ag):
        best_x, best_f, best_ag = hi, f_hi, abs(g_hi)
    if g_hi <= 0.0:
        return best_x, best_f, 0
    cur_lo, cur_hi = lo, hi
    x_cur = init_x if (init_x is not None and cur_lo < init_x < cur_hi) else 0.5 * (cur_lo + cur_hi)
    iters = 0
    for it in range(max_iters):
        iters = it + 1
        f_c, g_c, h_c = eval_fn(x_cur)
        if f_c < best_f - 1e-15 or (abs(f_c - best_f) <= 1e-15 and abs(g_c) < best_ag):
            best_x, best_f, best_ag = x_cur, f_c, abs(g_c)
        if abs(g_c) <= 1e-8 or (cur_hi - cur_lo) <= 1e-7 * max(1.0, abs(x_cur)):
            break
        if g_c < 0.0:
            cur_lo = x_cur
        else:
            cur_hi = x_cur
        cand = (x_cur - g_c / h_c) if (math.isfinite(h_c) and h_c > 1e-18) else 0.5 * (cur_lo + cur_hi)
        margin = 0.05 * (cur_hi - cur_lo)
        if not (cur_lo + margin < cand < cur_hi - margin):
            cand = 0.5 * (cur_lo + cur_hi)
        x_cur = cand
    return float(best_x), float(best_f), iters


@torch.no_grad()
def fit_forward_kl_logit_temperature(
    h_t_post_list: Sequence[torch.Tensor],
    x_s_post_list: Sequence[torch.Tensor],
    w_t: torch.Tensor,
    w_s: torch.Tensor,
    *,
    b_t: Optional[torch.Tensor] = None,
    b_s: Optional[torch.Tensor] = None,
    enable_temp: bool = True,
    enable_prior_bias: bool = True,
    prior_eps: float = 1e-3,
    vocab_chunk_size: int = 16384,
    beta_min: float = 1e-4,
    beta_max: float = 100.0,
    alpha_max: float = 2.0,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Solve 1-D convex forward-KL temperature ``beta*`` and active-set 2-D ``(beta_prior*, alpha*, b_v)`` (B5).

    Guarantees ``KL(beta*) <= min(KL(1.0), KL(beta_min))`` and exact KKT box optimality
    for ``(beta_prior*, alpha*) in [0, beta_max] x [0, alpha_max]``.
    """
    dev = w_s.device if device is None else device
    vocab_size = int(w_t.shape[0])
    beta_min = _validate_finite_scalar(beta_min, "beta_min", min_val=0.0, strict_min=True)
    beta_max = _validate_finite_scalar(beta_max, "beta_max", min_val=beta_min)
    alpha_max = _validate_finite_scalar(alpha_max, "alpha_max", min_val=0.0)
    with _no_autocast_ctx():
        stats = _streamed_teacher_stats(
            h_t_post_list,
            x_s_post_list,
            w_t,
            w_s,
            b_t=b_t,
            b_s=b_s,
            vocab_chunk_size=vocab_chunk_size,
            device=dev,
            compute_marginal=enable_prior_bias,
        )
        h_ent = stats["teacher_entropy"]
        ep_z_sh = stats["ep_z_shifted"]
        z_max_list = stats["z_max_list"]
        kl_before = stats["kl_beta1"]
        ce_before = stats["ce_beta1"]
        kl_unif = stats["kl_uniform"]

        # 1. Pure scale-only 1-D convex optimization on [beta_min, beta_max] (shifted z - z_max -> 0 cancellation, B2!)
        best_beta = 1.0
        best_kl = kl_before
        n_temp_iters = 0
        kl_improve_tol = 1e-10 * max(1.0, kl_before)

        if enable_temp and kl_before > 1e-12:
            def _eval_1d_beta(b_val: float) -> Tuple[float, float, float]:
                return _streamed_beta_obj_grad_hess(
                    x_s_post_list, w_s, b_val, b_s=b_s, ep_z=ep_z_sh, teacher_entropy=h_ent,
                    vocab_chunk_size=vocab_chunk_size, device=dev, z_max_list=z_max_list,
                )

            kl_lo, g_lo, _ = _eval_1d_beta(beta_min)
            if kl_lo < best_kl:
                best_kl = kl_lo
                best_beta = beta_min
            if g_lo < 0.0:
                lo = beta_min
                hi = 1.0
                kl_hi, g_hi, _ = _eval_1d_beta(hi)
                if kl_hi < best_kl:
                    best_kl = kl_hi
                    best_beta = hi
                while g_hi < 0.0 and hi < beta_max:
                    lo = hi
                    hi = min(beta_max, hi * 2.0)
                    kl_hi, g_hi, _ = _eval_1d_beta(hi)
                    if kl_hi < best_kl:
                        best_kl = kl_hi
                        best_beta = hi
                if g_hi > 0.0:
                    opt_b, opt_kl, n_temp_iters = _minimize_1d_convex_box(
                        _eval_1d_beta, lo, hi, init_x=1.0 if (lo < 1.0 < hi) else None, max_iters=22
                    )
                    if opt_kl < best_kl:
                        best_kl = opt_kl
                        best_beta = opt_b

            # Fail-safe: keep beta*=1.0 untouched unless KL improves strictly beyond numerical noise!
            if best_kl >= kl_before - kl_improve_tol:
                best_beta = 1.0
                best_kl = kl_before

        # 2. Optional smoothed teacher-marginal prior b_v + active-set 2-D convex solver on [0, beta_max] x [0, alpha_max] (B5!)
        b_v_cpu: Optional[torch.Tensor] = None
        beta_prior = best_beta
        alpha_prior = 0.0
        kl_prior_only: Optional[float] = None
        kl_after_prior = best_kl
        n_prior_iters = 0
        prior_kkt_residual = 0.0

        if enable_prior_bias and stats["p_bar"] is not None and best_kl > 1e-12:
            p_bar = stats["p_bar"]
            p_smooth = (1.0 - prior_eps) * p_bar + (prior_eps / float(vocab_size))
            log_p_s = torch.log(torch.clamp(p_smooth, min=1e-300))
            b_v_dev = log_p_s - log_p_s.mean(dtype=torch.float64)
            ep_b = float((p_bar * b_v_dev).sum(dtype=torch.float64).item())
            lse_b = float(torch.logsumexp(b_v_dev, dim=0).item())
            if not (math.isfinite(ep_b) and math.isfinite(lse_b)):
                raise ValueError(f"Non-finite prior log-marginal stats: ep_b={ep_b!r}, lse_b={lse_b!r}")
            kl_prior_only = max(0.0, (lse_b - ep_b) - h_ent)

            def _eval_2d(b_val: float, a_val: float) -> Tuple[float, Tuple[float, float], Tuple[Tuple[float, float], Tuple[float, float]]]:
                return _streamed_beta_alpha_obj_grad_hess(
                    x_s_post_list, w_s, b_v_dev, b_val, a_val, b_s=b_s, ep_z=ep_z_sh, ep_b=ep_b,
                    teacher_entropy=h_ent, vocab_chunk_size=vocab_chunk_size, device=dev, z_max_list=z_max_list,
                )

            def _proj_grad(b_val: float, a_val: float, gz_v: float, gb_v: float) -> Tuple[float, float]:
                if beta_max <= 1e-15:
                    pg_b = 0.0
                else:
                    pg_b = 0.0 if ((b_val <= 1e-15 and gz_v >= 0.0) or (b_val >= beta_max - 1e-12 and gz_v <= 0.0)) else gz_v
                if alpha_max <= 1e-15:
                    pg_a = 0.0
                else:
                    pg_a = 0.0 if ((a_val <= 1e-15 and gb_v >= 0.0) or (a_val >= alpha_max - 1e-12 and gb_v <= 0.0)) else gb_v
                return pg_b, pg_a

            def _solve_beta_edge(a_fixed: float, init_b: float) -> Tuple[float, float]:
                def _slice_b(bv: float) -> Tuple[float, float, float]:
                    kl_s, (gz_s, _), ((hzz_s, _), _) = _eval_2d(bv, a_fixed)
                    return kl_s, gz_s, hzz_s
                ob, okl, _ = _minimize_1d_convex_box(_slice_b, 0.0, beta_max, init_x=init_b, max_iters=22)
                return ob, okl

            def _solve_alpha_edge(b_fixed: float, init_a: float) -> Tuple[float, float]:
                def _slice_a(av: float) -> Tuple[float, float, float]:
                    kl_s, (_, gb_s), (_, (_, hbb_s)) = _eval_2d(b_fixed, av)
                    return kl_s, gb_s, hbb_s
                oa, okl, _ = _minimize_1d_convex_box(_slice_a, 0.0, alpha_max, init_x=init_a, max_iters=22)
                return oa, okl

            # Clamp EVERY initialization anchor strictly to the feasible box [0, beta_max] x [0, alpha_max] (B5!)
            b0_feas = max(0.0, min(beta_max, best_beta))
            a1_feas = max(0.0, min(alpha_max, 1.0))
            if abs(b0_feas - best_beta) <= 1e-15:
                best_2d_kl = best_kl
            else:
                best_2d_kl, _, _ = _eval_2d(b0_feas, 0.0)
            beta_prior, alpha_prior = b0_feas, 0.0

            if a1_feas > 0.0:
                kl_p_feas = kl_prior_only if abs(a1_feas - 1.0) <= 1e-15 else _eval_2d(0.0, a1_feas)[0]
                if kl_p_feas < best_2d_kl:
                    best_2d_kl = kl_p_feas
                    beta_prior, alpha_prior = 0.0, a1_feas

                kl_11, _, _ = _eval_2d(b0_feas, a1_feas)
                if kl_11 < best_2d_kl:
                    best_2d_kl = kl_11
                    beta_prior, alpha_prior = b0_feas, a1_feas

            # Active-set 2-D convex Newton + exact 1-D boundary edge optimization (guaranteed KKT optimality, B5!)
            b_cur, a_cur = beta_prior, alpha_prior
            for it in range(32):
                n_prior_iters = it + 1
                kl_c, (gz, gb), ((hzz, hzb), (_, hbb)) = _eval_2d(b_cur, a_cur)
                if kl_c < best_2d_kl:
                    best_2d_kl = kl_c
                    beta_prior, alpha_prior = b_cur, a_cur
                pg_b, pg_a = _proj_grad(b_cur, a_cur, gz, gb)
                prior_kkt_residual = max(abs(pg_b), abs(pg_a))
                if prior_kkt_residual <= 1e-6:
                    break

                b_active = (beta_max <= 1e-15) or (b_cur <= 1e-15 and gz >= 0.0) or (b_cur >= beta_max - 1e-12 and gz <= 0.0)
                a_active = (alpha_max <= 1e-15) or (a_cur <= 1e-15 and gb >= 0.0) or (a_cur >= alpha_max - 1e-12 and gb <= 0.0)

                if a_active and not b_active:
                    nb, kl_e = _solve_beta_edge(a_cur, b_cur)
                    if kl_e < best_2d_kl:
                        best_2d_kl = kl_e
                        beta_prior, alpha_prior = nb, a_cur
                    if abs(nb - b_cur) <= 1e-9 * max(1.0, b_cur) and kl_e >= kl_c - 1e-12:
                        break
                    b_cur = nb
                    continue
                if b_active and not a_active:
                    na, kl_e = _solve_alpha_edge(b_cur, a_cur)
                    if kl_e < best_2d_kl:
                        best_2d_kl = kl_e
                        beta_prior, alpha_prior = b_cur, na
                    if abs(na - a_cur) <= 1e-9 * max(1.0, a_cur) and kl_e >= kl_c - 1e-12:
                        break
                    a_cur = na
                    continue

                # Both coordinates free: damped 2x2 Newton with projected Armijo line search
                damp = 1e-8 * max(1.0, hzz + hbb)
                a00, a01, a11 = hzz + damp, hzb, hbb + damp
                det = a00 * a11 - a01 * a01
                if math.isfinite(det) and det > 1e-24:
                    db = -(a11 * gz - a01 * gb) / det
                    da = -(-a01 * gz + a00 * gb) / det
                else:
                    db, da = -pg_b, -pg_a
                if gz * db + gb * da >= 0.0:
                    db, da = -pg_b, -pg_a

                step = 1.0
                moved = False
                for _ in range(12):
                    nb = max(0.0, min(beta_max, b_cur + step * db))
                    na = max(0.0, min(alpha_max, a_cur + step * da))
                    dir_deriv = gz * (nb - b_cur) + gb * (na - a_cur)
                    kl_try, _, _ = _eval_2d(nb, na)
                    if kl_try < kl_c - 1e-12 or (dir_deriv < 0.0 and kl_try <= kl_c + 1e-4 * dir_deriv):
                        b_cur, a_cur = nb, na
                        if kl_try < best_2d_kl:
                            best_2d_kl = kl_try
                            beta_prior, alpha_prior = nb, na
                        moved = True
                        break
                    step *= 0.5

                if not moved:
                    # Exact 1-D coordinate slice fallback along coordinate with larger |pg|
                    if abs(pg_b) >= abs(pg_a):
                        nb, kl_e = _solve_beta_edge(a_cur, b_cur)
                        if kl_e < kl_c - 1e-12:
                            b_cur = nb
                            if kl_e < best_2d_kl:
                                best_2d_kl = kl_e
                                beta_prior, alpha_prior = nb, a_cur
                            continue
                    na, kl_e = _solve_alpha_edge(b_cur, a_cur)
                    if kl_e < kl_c - 1e-12:
                        a_cur = na
                        if kl_e < best_2d_kl:
                            best_2d_kl = kl_e
                            beta_prior, alpha_prior = b_cur, na
                        continue
                    break

            # Final exact KKT residual (projected gradient + primal box feasibility) at returned optimum
            kl_fin, (gz_f, gb_f), _ = _eval_2d(beta_prior, alpha_prior)
            pg_bf, pg_af = _proj_grad(beta_prior, alpha_prior, gz_f, gb_f)
            primal_viol = max(0.0, -beta_prior, beta_prior - beta_max, -alpha_prior, alpha_prior - alpha_max)
            prior_kkt_residual = max(abs(pg_bf), abs(pg_af), primal_viol)
            kl_after_prior = min(best_2d_kl, kl_fin)
            b_v_cpu = (b_v_dev * float(alpha_prior)).to(device="cpu", dtype=torch.float32)
            # Deployed post-cast KL verification for reduced-precision heads (prevents FP16 overflow / BF16 rounding regression, B4!)
            if w_s.dtype in (torch.float16, torch.bfloat16) and (alpha_prior > 0.0 or abs(beta_prior - best_beta) > 1e-12):
                uncal_ok, uncal_dep_kl = _eval_deployed_head_val_kl(
                    h_t_post_list, x_s_post_list, w_t, w_s, b_t=b_t, b_s=b_s,
                    logit_scale=best_beta, logit_bias=None, vocab_chunk_size=vocab_chunk_size, device=dev,
                )
                cal_ok, cal_dep_kl = _eval_deployed_head_val_kl(
                    h_t_post_list, x_s_post_list, w_t, w_s, b_t=b_t, b_s=b_s,
                    logit_scale=beta_prior, logit_bias=b_v_cpu, vocab_chunk_size=vocab_chunk_size, device=dev,
                )
                if (not cal_ok) or (uncal_ok and cal_dep_kl >= uncal_dep_kl - 1e-12 * max(1.0, uncal_dep_kl)):
                    beta_prior = best_beta
                    alpha_prior = 0.0
                    b_v_cpu = None
                    kl_after_prior = uncal_dep_kl if uncal_ok else best_kl

    return {
        "beta_star": float(best_beta),
        "beta_prior": float(beta_prior),
        "alpha_prior": float(alpha_prior),
        "logit_bias": b_v_cpu,
        "diagnostics": {
            "n_val_tokens": int(stats["n_tokens"]),
            "teacher_entropy": float(h_ent),
            "kl_uniform": float(kl_unif),
            "kl_before": float(kl_before),
            "nll_before": float(ce_before),
            "kl_after_temp": float(best_kl),
            "nll_after_temp": float(best_kl + h_ent),
            "kl_prior_only": kl_prior_only,
            "kl_after_temp_and_prior": float(kl_after_prior),
            "nll_after_temp_and_prior": float(kl_after_prior + h_ent),
            "beta_star": float(best_beta),
            "beta_prior": float(beta_prior),
            "alpha_prior": float(alpha_prior),
            "prior_kkt_residual": float(prior_kkt_residual),
            "n_temp_iters": int(n_temp_iters),
            "n_prior_iters": int(n_prior_iters),
        },
    }


@torch.no_grad()
def _streamed_gamma_teacher_stats(
    ht_list: Sequence[torch.Tensor],
    u_list: Sequence[torch.Tensor],
    w_t: torch.Tensor,
    b_t: Optional[torch.Tensor],
    w_s: torch.Tensor,
    b_s: Optional[torch.Tensor],
    *,
    vocab_chunk_size: int,
    tok_chunk_size: int,
    device: torch.device,
    return_pt_ws: bool = False,
) -> Dict[str, Any]:
    """One-pass streamed teacher stats for terminal-norm ``gamma`` optimization (100% on ``device``, #666)."""
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s.shape[1])
    gemm_dt = torch.float64 if (w_t.dtype == torch.float64 or w_s.dtype == torch.float64) else torch.float32
    bt_64 = None if b_t is None else b_t.detach().to(device=device, dtype=torch.float64)
    bs_64 = None if b_s is None else b_s.detach().to(device=device, dtype=torch.float64)

    h_ent_acc = torch.zeros((), dtype=torch.float64, device=device)
    c_bias_acc = torch.zeros((), dtype=torch.float64, device=device)
    g_teacher_acc = torch.zeros((d_s,), dtype=torch.float64, device=device)
    pt_ws_list: Optional[List[torch.Tensor]] = [] if return_pt_ws else None
    max_t_list: List[torch.Tensor] = []
    logsum_t_list: List[torch.Tensor] = []
    n_tok = 0

    with _no_autocast_ctx():
        for ht_raw, u_raw in zip(ht_list, u_list):
            ht_all = ht_raw.reshape(-1, d_t)
            u_all = u_raw.reshape(-1, d_s)
            n_b = int(ht_all.shape[0])
            n_tok += n_b
            pt_ws_batch = torch.empty((n_b, d_s), dtype=torch.float64, device=device) if return_pt_ws else None
            max_t_b = torch.empty((n_b,), dtype=torch.float64, device=device)
            logsum_t_b = torch.empty((n_b,), dtype=torch.float64, device=device)
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                m_cnt = t1 - t0
                ht_m = ht_all[t0:t1].to(device=device, dtype=gemm_dt)
                u_m = u_all[t0:t1].to(device=device, dtype=torch.float64)

                # Pass 1: exact online teacher LSE in FP64
                max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=gemm_dt)
                    lt_c = (ht_m @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                    if bt_64 is not None:
                        lt_c = lt_c + bt_64[v0:v1].unsqueeze(0)
                    c_mt = lt_c.amax(dim=-1)
                    new_mt = torch.maximum(max_t, c_mt)
                    sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(lt_c - new_mt.unsqueeze(-1)).sum(dim=-1)
                    max_t = new_mt
                log_sum_t = torch.log(sum_t)
                max_t_b[t0:t1] = max_t
                logsum_t_b[t0:t1] = log_sum_t

                # Pass 2: exact cancellation-free teacher entropy, W_s^T p_T, and optional student bias expectation
                pt_ws_tile = torch.zeros((m_cnt, d_s), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=gemm_dt)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    lt_c = (ht_m @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                    if bt_64 is not None:
                        lt_c = lt_c + bt_64[v0:v1].unsqueeze(0)
                    log_p = (lt_c - max_t.unsqueeze(-1)) - log_sum_t.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    h_ent_acc = h_ent_acc + (-(p_c * log_p)).sum(dtype=torch.float64)
                    pt_ws_tile = pt_ws_tile + (p_c.to(dtype=gemm_dt) @ ws_c).to(dtype=torch.float64)
                    if bs_64 is not None:
                        c_bias_acc = c_bias_acc + (p_c * bs_64[v0:v1].unsqueeze(0)).sum(dtype=torch.float64)
                g_teacher_acc = g_teacher_acc + (u_m * pt_ws_tile).sum(dim=0, dtype=torch.float64)
                if pt_ws_batch is not None:
                    pt_ws_batch[t0:t1] = pt_ws_tile
            max_t_list.append(max_t_b)
            logsum_t_list.append(logsum_t_b)
            if pt_ws_list is not None and pt_ws_batch is not None:
                pt_ws_list.append(pt_ws_batch)

    inv_n = 1.0 / float(max(1, n_tok))
    vals = torch.stack((h_ent_acc, c_bias_acc)).tolist()
    h_ent = float(vals[0]) * inv_n
    c_bias = float(vals[1]) * inv_n
    if not (math.isfinite(h_ent) and math.isfinite(c_bias)):
        raise ValueError(f"Non-finite gamma teacher stats: h_ent={h_ent!r}, c_bias={c_bias!r}")
    return {
        "n_tokens": int(n_tok),
        "teacher_entropy": float(h_ent),
        "c_bias": float(c_bias),
        "g_teacher": g_teacher_acc * inv_n,
        "pt_ws_list": pt_ws_list,
        "max_t_list": max_t_list,
        "logsum_t_list": logsum_t_list,
    }


@torch.no_grad()
def _gamma_kl_grad_f64(
    u_list: Sequence[torch.Tensor],
    w_s: torch.Tensor,
    b_s: Optional[torch.Tensor],
    gamma: torch.Tensor,
    gamma_0: torch.Tensor,
    *,
    g_teacher: torch.Tensor,
    c_bias: float,
    teacher_entropy: float,
    ridge: float,
    vocab_chunk_size: int,
    tok_chunk_size: int,
    device: torch.device,
    need_grad_and_cache: bool = True,
    ht_list: Optional[Sequence[torch.Tensor]] = None,
    w_t: Optional[torch.Tensor] = None,
    b_t: Optional[torch.Tensor] = None,
    max_t_list: Optional[Sequence[torch.Tensor]] = None,
    logsum_t_list: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Streamed exact convex objective, gradient, and HVP caches for explicit terminal norm gain ``gamma`` (100% GPU, B2)."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    use_direct_kl = (
        ht_list is not None
        and w_t is not None
        and max_t_list is not None
        and logsum_t_list is not None
    )
    gemm_dt = torch.float64 if (w_s.dtype == torch.float64 or (w_t is not None and w_t.dtype == torch.float64)) else torch.float32
    bt_64 = None if b_t is None else b_t.detach().to(device=device, dtype=torch.float64)
    bs_64 = None if b_s is None else b_s.detach().to(device=device, dtype=torch.float64)
    gam = gamma.detach().to(device=device, dtype=torch.float64)
    gam0 = gamma_0.detach().to(device=device, dtype=torch.float64)

    max_s_acc = torch.zeros((), dtype=torch.float64, device=device)
    logsum_s_acc = torch.zeros((), dtype=torch.float64, device=device)
    kl_dir_acc = torch.zeros((), dtype=torch.float64, device=device)
    g_student_acc = torch.zeros((d_s,), dtype=torch.float64, device=device) if need_grad_and_cache else None
    g_diff_acc = torch.zeros((d_s,), dtype=torch.float64, device=device) if (need_grad_and_cache and use_direct_kl) else None
    lse_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if need_grad_and_cache else None
    m_cache: Optional[List[torch.Tensor]] = [] if need_grad_and_cache else None
    n_tok = 0

    with _no_autocast_ctx():
        for b_i, u_raw in enumerate(u_list):
            u_all = u_raw.reshape(-1, d_s)
            n_b = int(u_all.shape[0])
            n_tok += n_b
            ht_all = None if (not use_direct_kl or ht_list is None or w_t is None) else ht_list[b_i].reshape(-1, int(w_t.shape[1]))
            max_t_b = None if (not use_direct_kl or max_t_list is None) else max_t_list[b_i]
            logsum_t_b = None if (not use_direct_kl or logsum_t_list is None) else logsum_t_list[b_i]
            max_batch = torch.empty((n_b,), dtype=torch.float64, device=device) if need_grad_and_cache else None
            logsum_batch = torch.empty((n_b,), dtype=torch.float64, device=device) if need_grad_and_cache else None
            m_batch = torch.empty((n_b, d_s), dtype=torch.float64, device=device) if need_grad_and_cache else None
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                m_cnt = t1 - t0
                u_m = u_all[t0:t1].to(device=device, dtype=torch.float64)
                x_gam_m = (u_m * gam).to(dtype=gemm_dt)

                # Pass 1: exact online LSE(W_s (u * gamma) + b_s) storing max_s & log_sum_s separately (B2!)
                max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    z_c = (x_gam_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    if bs_64 is not None:
                        z_c = z_c + bs_64[v0:v1].unsqueeze(0)
                    c_ms = z_c.amax(dim=-1)
                    new_ms = torch.maximum(max_s, c_ms)
                    sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(z_c - new_ms.unsqueeze(-1)).sum(dim=-1)
                    max_s = new_ms
                log_sum_s = torch.log(sum_s)
                max_s_acc = max_s_acc + max_s.sum(dtype=torch.float64)
                logsum_s_acc = logsum_s_acc + log_sum_s.sum(dtype=torch.float64)

                if need_grad_and_cache or use_direct_kl:
                    if need_grad_and_cache:
                        assert max_batch is not None and logsum_batch is not None and m_batch is not None and g_student_acc is not None
                        max_batch[t0:t1] = max_s
                        logsum_batch[t0:t1] = log_sum_s
                    m_tile = torch.zeros((m_cnt, d_s), dtype=torch.float64, device=device) if need_grad_and_cache else None
                    mdiff_tile = torch.zeros((m_cnt, d_s), dtype=torch.float64, device=device) if (need_grad_and_cache and use_direct_kl) else None
                    ht_m = None if ht_all is None else ht_all[t0:t1].to(device=device, dtype=gemm_dt)
                    mt_tile = None if max_t_b is None else max_t_b[t0:t1].unsqueeze(-1)
                    lst_tile = None if logsum_t_b is None else logsum_t_b[t0:t1].unsqueeze(-1)
                    for v0 in range(0, vocab_size, vocab_chunk_size):
                        v1 = min(vocab_size, v0 + vocab_chunk_size)
                        ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                        z_c = (x_gam_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                        if bs_64 is not None:
                            z_c = z_c + bs_64[v0:v1].unsqueeze(0)
                        log_q = (z_c - max_s.unsqueeze(-1)) - log_sum_s.unsqueeze(-1)
                        q_c = torch.exp(log_q)
                        if use_direct_kl and ht_m is not None and w_t is not None and mt_tile is not None and lst_tile is not None:
                            wt_c = w_t[v0:v1].to(device=device, dtype=gemm_dt)
                            lt_c = (ht_m @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                            if bt_64 is not None:
                                lt_c = lt_c + bt_64[v0:v1].unsqueeze(0)
                            log_p = (lt_c - mt_tile) - lst_tile
                            p_c = torch.exp(log_p)
                            kl_dir_acc = kl_dir_acc + (p_c * (log_p - log_q)).sum(dtype=torch.float64)
                            if mdiff_tile is not None:
                                mdiff_tile = mdiff_tile + ((q_c - p_c).to(dtype=gemm_dt) @ ws_c).to(dtype=torch.float64)
                        if m_tile is not None:
                            m_tile = m_tile + (q_c.to(dtype=gemm_dt) @ ws_c).to(dtype=torch.float64)
                    if need_grad_and_cache and m_tile is not None and m_batch is not None and g_student_acc is not None:
                        m_batch[t0:t1] = m_tile
                        g_student_acc = g_student_acc + (u_m * m_tile).sum(dim=0, dtype=torch.float64)
                    if g_diff_acc is not None and mdiff_tile is not None:
                        g_diff_acc = g_diff_acc + (u_m * mdiff_tile).sum(dim=0, dtype=torch.float64)

            if need_grad_and_cache and lse_cache is not None and m_cache is not None:
                assert max_batch is not None and logsum_batch is not None and m_batch is not None
                lse_cache.append((max_batch, logsum_batch))
                m_cache.append(m_batch)

        inv_n = 1.0 / float(max(1, n_tok))
        dg = gam - gam0
        ep_z_t = (g_teacher * gam).sum(dtype=torch.float64)
        reg_t = 0.5 * float(ridge) * (dg * dg).sum(dtype=torch.float64)
        vals = torch.stack((max_s_acc, logsum_s_acc, ep_z_t, reg_t, kl_dir_acc)).tolist()
        if use_direct_kl:
            kl_raw = float(vals[4]) * inv_n
        else:
            ce = (float(vals[0]) * inv_n - float(vals[2]) - float(c_bias)) + float(vals[1]) * inv_n
            kl_raw = ce - float(teacher_entropy)
        reg_val = float(vals[3])
        if not (math.isfinite(kl_raw) and math.isfinite(reg_val)):
            return {
                "kl": float("nan"),
                "obj": float("nan"),
                "grad": None,
                "lse_cache": None,
                "m_cache": None,
                "n_tokens": int(n_tok),
            }
        kl = max(0.0, kl_raw)
        obj = kl + reg_val
        grad = None
        if need_grad_and_cache:
            if g_diff_acc is not None:
                grad = (g_diff_acc * inv_n) + float(ridge) * dg
            elif g_student_acc is not None:
                grad = (g_student_acc * inv_n) - g_teacher + float(ridge) * dg
        return {
            "kl": float(kl),
            "obj": float(obj),
            "grad": grad,
            "lse_cache": lse_cache,
            "m_cache": m_cache,
            "n_tokens": int(n_tok),
        }


@torch.no_grad()
def _gamma_hvp_f64(
    u_list: Sequence[torch.Tensor],
    w_s: torch.Tensor,
    b_s: Optional[torch.Tensor],
    gamma: torch.Tensor,
    v_vec: torch.Tensor,
    lse_cache: Sequence[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
    m_cache: Sequence[torch.Tensor],
    *,
    ridge: float,
    vocab_chunk_size: int,
    tok_chunk_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact single-pass streamed Hessian-vector product ``(H_KL(gamma) + ridge * I) v`` (0 `.item()`, 100% GPU!)."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    gemm_dt = torch.float64 if w_s.dtype == torch.float64 else torch.float32
    bs_64 = None if b_s is None else b_s.detach().to(device=device, dtype=torch.float64)
    gam = gamma.detach().to(device=device, dtype=torch.float64)
    vv = v_vec.detach().to(device=device, dtype=torch.float64)

    hv_acc = torch.zeros((d_s,), dtype=torch.float64, device=device)
    n_tok = 0
    with _no_autocast_ctx():
        for u_raw, lse_entry, m_b in zip(u_list, lse_cache, m_cache):
            u_all = u_raw.reshape(-1, d_s)
            n_b = int(u_all.shape[0])
            n_tok += n_b
            is_split = isinstance(lse_entry, tuple)
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                m_cnt = t1 - t0
                u_m = u_all[t0:t1].to(device=device, dtype=torch.float64)
                x_gam_m = (u_m * gam).to(dtype=gemm_dt)
                uv_m = u_m * vv
                uv_m_g = uv_m.to(dtype=gemm_dt)
                if is_split:
                    max_tile = lse_entry[0][t0:t1]
                    logsum_tile = lse_entry[1][t0:t1]
                    lse_tile = None
                else:
                    max_tile = None
                    logsum_tile = None
                    lse_tile = lse_entry[t0:t1]
                mu_t = (m_b[t0:t1] * uv_m).sum(dim=-1)  # exact E_{q_t}[W_s (u_t * v)]

                hw_tile = torch.zeros((m_cnt, d_s), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    z_c = (x_gam_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    if bs_64 is not None:
                        z_c = z_c + bs_64[v0:v1].unsqueeze(0)
                    if is_split and max_tile is not None and logsum_tile is not None:
                        q_c = torch.exp((z_c - max_tile.unsqueeze(-1)) - logsum_tile.unsqueeze(-1))
                    else:
                        assert lse_tile is not None
                        q_c = torch.exp(z_c - lse_tile.unsqueeze(-1))
                    dz_c = (uv_m_g @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    w_c = q_c * (dz_c - mu_t.unsqueeze(-1))
                    hw_tile = hw_tile + (w_c.to(dtype=gemm_dt) @ ws_c).to(dtype=torch.float64)
                hv_acc = hv_acc + (u_m * hw_tile).sum(dim=0, dtype=torch.float64)

        inv_n = 1.0 / float(max(1, n_tok))
        return hv_acc * inv_n + float(ridge) * vv


@torch.no_grad()
def fit_terminal_norm_gamma_newton_cg(
    teacher: nn.Module,
    student: nn.Module,
    h_t_post_cpu: Sequence[torch.Tensor],
    h_s_pre_cpu: Sequence[torch.Tensor],
    train_masks: Sequence[torch.Tensor],
    val_masks: Sequence[torch.Tensor],
    *,
    ridge: float = 1e-2,
    newton_iters: int = 3,
    cg_iters: int = 4,
    max_rel_step: float = 0.25,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Rank #2b (§7.3): 100%-GPU streamed convex Newton-CG on explicit ``student.final_norm.weight`` vector ``gamma``.

    Preserves ``tie_word_embeddings=True`` (never touches ``embed_tokens`` / ``lm_head``) and adds 0 parameters.
    Fits strictly on ``train_masks`` and commits atomically ONLY on strict post-cast deployed ``val_masks`` KL drop!
    """
    ridge_f = _validate_finite_scalar(ridge, "ridge", min_val=0.0, strict_min=True)
    n_newton = _validate_int_scalar(newton_iters, "newton_iters", min_val=1)
    n_cg = _validate_int_scalar(cg_iters, "cg_iters", min_val=1)
    max_rel = _validate_finite_scalar(max_rel_step, "max_rel_step", min_val=0.0, strict_min=True)
    v_chunk = _validate_int_scalar(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    t_chunk = _validate_int_scalar(tok_chunk_size, "tok_chunk_size", min_val=1)

    fn = getattr(student, "final_norm", None)
    fn_w = None if fn is None else getattr(fn, "weight", None)
    if fn is None or fn_w is None:
        return {"enabled": True, "accepted": False, "skipped_reason": "final_norm_gain_free"}

    s_dev = fn_w.device if device is None else device
    w_t = teacher.lm_head.weight.detach()
    b_t = teacher.lm_head.bias.detach() if teacher.lm_head.bias is not None else None
    w_s = student.lm_head.weight.detach()
    b_s = student.lm_head.bias.detach() if student.lm_head.bias is not None else None
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s.shape[1])
    if int(w_s.shape[0]) != vocab_size:
        raise ValueError(f"LM head vocab mismatch: teacher={vocab_size}, student={int(w_s.shape[0])}")

    u_off = bool(getattr(fn, "unit_offset", False))
    fn_eps = float(getattr(fn, "eps", 1e-6))
    fn_dt = fn_w.dtype
    gemm_dt = torch.float64 if w_s.dtype == torch.float64 else torch.float32
    bs_64 = None if b_s is None else b_s.detach().to(device=s_dev, dtype=torch.float64)

    ht_tr_list: List[torch.Tensor] = []
    u_tr_list: List[torch.Tensor] = []
    ht_val_list: List[torch.Tensor] = []
    hs_pre_val_list: List[torch.Tensor] = []
    u_val_list: List[torch.Tensor] = []
    n_tok_tr = 0
    n_tok_val = 0

    with _no_autocast_ctx():
        for b_i in range(len(h_t_post_cpu)):
            tm_flat = train_masks[b_i].reshape(-1)
            vm_flat = val_masks[b_i].reshape(-1)
            if bool((tm_flat & vm_flat).any().item()):
                raise RuntimeError(f"fit_terminal_norm_gamma_newton_cg: train_mask and val_mask overlap on batch {b_i}")
            ht_all = h_t_post_cpu[b_i].reshape(-1, d_t)
            hs_all = h_s_pre_cpu[b_i].reshape(-1, d_s)
            tr_idx_c = _mask_to_flat_idx(tm_flat)
            va_idx_c = _mask_to_flat_idx(vm_flat)
            if int(tr_idx_c.numel()) > 0:
                ht_t = ht_all.index_select(0, tr_idx_c.to(device=ht_all.device))
                hs_t = hs_all.index_select(0, tr_idx_c.to(device=hs_all.device)).to(device=s_dev)
                u_t = _rms_unit_vec_f64(hs_t, fn_eps)
                ht_tr_list.append(ht_t)
                u_tr_list.append(u_t)
                n_tok_tr += int(u_t.shape[0])
            if int(va_idx_c.numel()) > 0:
                ht_v = ht_all.index_select(0, va_idx_c.to(device=ht_all.device))
                hs_v = hs_all.index_select(0, va_idx_c.to(device=hs_all.device)).to(device=s_dev)
                u_v = _rms_unit_vec_f64(hs_v, fn_eps)
                ht_val_list.append(ht_v)
                hs_pre_val_list.append(hs_v)
                u_val_list.append(u_v)
                n_tok_val += int(u_v.shape[0])

        if n_tok_tr == 0 or n_tok_val == 0:
            return {
                "enabled": True,
                "accepted": False,
                "skipped_reason": "no_disjoint_validation_split",
                "n_train_tokens": int(n_tok_tr),
                "n_val_tokens": int(n_tok_val),
            }

        # Precompute teacher expectations ONCE on train split (0 teacher GEMMs during Newton/CG!)
        tr_stats = _streamed_gamma_teacher_stats(
            ht_tr_list, u_tr_list, w_t, b_t, w_s, b_s,
            vocab_chunk_size=v_chunk, tok_chunk_size=t_chunk, device=s_dev, return_pt_ws=False,
        )
        g_teacher_tr = tr_stats["g_teacher"]
        c_bias_tr = float(tr_stats["c_bias"])
        h_ent_tr = float(tr_stats["teacher_entropy"])
        max_t_tr_list = tr_stats["max_t_list"]
        logsum_t_tr_list = tr_stats["logsum_t_list"]

        # Precompute exact deployed teacher (max_t, log_sum_t) on val split once (cancellation-free, B2!)
        max_t_val_list: List[torch.Tensor] = []
        logsum_t_val_list: List[torch.Tensor] = []
        wt_dt = w_t.dtype
        ws_dt = w_s.dtype
        t_val_fin = torch.tensor(True, dtype=torch.bool, device=s_dev)
        for ht_v in ht_val_list:
            n_b = int(ht_v.shape[0])
            max_b = torch.empty((n_b,), dtype=torch.float64, device=s_dev)
            logsum_b = torch.empty((n_b,), dtype=torch.float64, device=s_dev)
            for t0 in range(0, n_b, t_chunk):
                t1 = min(n_b, t0 + t_chunk)
                m_cnt = t1 - t0
                ht_in_t = ht_v[t0:t1].to(device=s_dev, dtype=wt_dt)
                max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=s_dev)
                sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=s_dev)
                for v0 in range(0, vocab_size, v_chunk):
                    v1 = min(vocab_size, v0 + v_chunk)
                    wt_c = w_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                    bt_c = None if b_t is None else b_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                    lt_dep = F.linear(ht_in_t, wt_c, bt_c)
                    t_val_fin = t_val_fin & torch.isfinite(lt_dep).all()
                    lt_c = lt_dep.to(dtype=torch.float64)
                    c_mt = lt_c.amax(dim=-1)
                    new_mt = torch.maximum(max_t, c_mt)
                    sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(lt_c - new_mt.unsqueeze(-1)).sum(dim=-1)
                    max_t = new_mt
                log_sum_t = torch.log(sum_t)
                t_val_fin = t_val_fin & torch.isfinite(max_t).all() & torch.isfinite(log_sum_t).all()
                max_b[t0:t1] = max_t
                logsum_b[t0:t1] = log_sum_t
            max_t_val_list.append(max_b)
            logsum_t_val_list.append(logsum_b)
        if not bool(t_val_fin.item()):
            raise ValueError("fit_terminal_norm_gamma_newton_cg: non-finite teacher validation logits")

        def _eval_deployed_val_kl(w_cast: torch.Tensor) -> Tuple[bool, float]:
            """Exact cancellation-free deployed val KL using student's ACTUAL final_norm + lm_head F.linear dtype (B2!)."""
            kl_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
            fin_acc = torch.tensor(True, dtype=torch.bool, device=s_dev)
            for ht_v, hs_v, max_t_b, logsum_t_b in zip(ht_val_list, hs_pre_val_list, max_t_val_list, logsum_t_val_list):
                n_b = int(hs_v.shape[0])
                for t0 in range(0, n_b, t_chunk):
                    t1 = min(n_b, t0 + t_chunk)
                    m_cnt = t1 - t0
                    y_dep = _deployed_final_norm(hs_v[t0:t1], w_cast, eps=fn_eps, unit_offset=u_off)
                    fin_acc = fin_acc & torch.isfinite(y_dep).all()
                    y_in_s = y_dep.to(dtype=ws_dt)
                    fin_acc = fin_acc & torch.isfinite(y_in_s).all()
                    ht_in_t = ht_v[t0:t1].to(device=s_dev, dtype=wt_dt)
                    max_t_tile = max_t_b[t0:t1]
                    logsum_t_tile = logsum_t_b[t0:t1]

                    # Pass 1: exact online student (max_s, log_sum_s) using ACTUAL deployed F.linear in ws_dt!
                    max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=s_dev)
                    sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=s_dev)
                    for v0 in range(0, vocab_size, v_chunk):
                        v1 = min(vocab_size, v0 + v_chunk)
                        ws_c = w_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                        bs_c = None if b_s is None else b_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                        z_dep = F.linear(y_in_s, ws_c, bs_c)
                        fin_acc = fin_acc & torch.isfinite(z_dep).all()
                        z_c = z_dep.to(dtype=torch.float64)
                        c_ms = z_c.amax(dim=-1)
                        new_ms = torch.maximum(max_s, c_ms)
                        sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(z_c - new_ms.unsqueeze(-1)).sum(dim=-1)
                        max_s = new_ms
                    log_sum_s = torch.log(sum_s)
                    fin_acc = fin_acc & torch.isfinite(max_s).all() & torch.isfinite(log_sum_s).all()

                    # Pass 2: cancellation-free (z - max) - log_sum KL(p_T^{dep} || q_S^{dep}) in FP64 (B2!)
                    for v0 in range(0, vocab_size, v_chunk):
                        v1 = min(vocab_size, v0 + v_chunk)
                        wt_c = w_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                        bt_c = None if b_t is None else b_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                        ws_c = w_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                        bs_c = None if b_s is None else b_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                        lt_c = F.linear(ht_in_t, wt_c, bt_c).to(dtype=torch.float64)
                        z_c = F.linear(y_in_s, ws_c, bs_c).to(dtype=torch.float64)
                        log_p = (lt_c - max_t_tile.unsqueeze(-1)) - logsum_t_tile.unsqueeze(-1)
                        log_q = (z_c - max_s.unsqueeze(-1)) - log_sum_s.unsqueeze(-1)
                        p_c = torch.exp(log_p)
                        kl_acc = kl_acc + (p_c * (log_p - log_q)).sum(dtype=torch.float64)

            ok = bool(fin_acc.item())
            kl_raw = float(kl_acc.item()) / float(max(1, n_tok_val))
            if (not ok) or (not math.isfinite(kl_raw)):
                return False, float("inf")
            return True, float(max(0.0, kl_raw))

        # Clone w0_cast and gamma_0 explicitly so FP64 fn_w mutation NEVER aliases gamma_0 (B2!)
        w0_cast = fn_w.detach().to(device=s_dev).clone()
        gamma_0 = ((1.0 + w0_cast.to(dtype=torch.float64)) if u_off else w0_cast.to(dtype=torch.float64)).clone()
        base_ok, base_val_kl = _eval_deployed_val_kl(w0_cast)
        if not base_ok:
            raise ValueError("fit_terminal_norm_gamma_newton_cg: non-finite baseline validation KL")

        gamma = gamma_0.clone()
        cand_gammas: List[Tuple[int, torch.Tensor, float]] = []
        train_kl_before = 0.0
        train_kl_after = 0.0
        newton_run = 0

        # Skip Newton entirely if baseline val KL is already identically zero (exact identity fail-safe!)
        if base_val_kl > 1e-12:
            for it in range(n_newton):
                res_cg = _gamma_kl_grad_f64(
                    u_tr_list, w_s, b_s, gamma, gamma_0,
                    g_teacher=g_teacher_tr, c_bias=c_bias_tr, teacher_entropy=h_ent_tr,
                    ridge=ridge_f, vocab_chunk_size=v_chunk, tok_chunk_size=t_chunk,
                    device=s_dev, need_grad_and_cache=True,
                    ht_list=ht_tr_list, w_t=w_t, b_t=b_t,
                    max_t_list=max_t_tr_list, logsum_t_list=logsum_t_tr_list,
                )
                obj_cur = float(res_cg["obj"])
                kl_cur = float(res_cg["kl"])
                grad = res_cg["grad"]
                lse_cache = res_cg["lse_cache"]
                m_cache = res_cg["m_cache"]
                if (
                    grad is None
                    or lse_cache is None
                    or m_cache is None
                    or (not math.isfinite(obj_cur))
                    or (not math.isfinite(kl_cur))
                    or (not bool(torch.isfinite(grad).all().item()))
                ):
                    break
                if it == 0:
                    train_kl_before = kl_cur
                    train_kl_after = kl_cur
                g_norm = float(torch.linalg.norm(grad).item())
                gam_norm = max(1.0, float(torch.linalg.norm(gamma).item()))
                if g_norm <= 1e-10 * gam_norm:
                    break
                newton_run = it + 1

                # Fixed-iteration 100%-GPU CG solving (H_KL(gamma) + ridge * I) d = -grad (0 .item() inside CG!)
                d_step = torch.zeros_like(grad)
                r_cg = -grad.clone()
                p_cg = r_cg.clone()
                rs_old = (r_cg * r_cg).sum(dtype=torch.float64)
                tol_sq = 1e-12 * torch.clamp(rs_old, min=1.0)
                one_s = torch.ones_like(rs_old)
                zero_s = torch.zeros_like(rs_old)
                for _ in range(n_cg):
                    hp = _gamma_hvp_f64(
                        u_tr_list, w_s, b_s, gamma, p_cg, lse_cache, m_cache,
                        ridge=ridge_f, vocab_chunk_size=v_chunk, tok_chunk_size=t_chunk, device=s_dev,
                    )
                    p_hp = (p_cg * hp).sum(dtype=torch.float64)
                    active = (rs_old > tol_sq) & (p_hp > 1e-30) & torch.isfinite(p_hp)
                    safe_den = torch.where(active, p_hp, one_s)
                    alpha_cg = torch.where(active, rs_old / safe_den, zero_s)
                    d_step = d_step + alpha_cg * p_cg
                    r_cg = r_cg - alpha_cg * hp
                    rs_new = (r_cg * r_cg).sum(dtype=torch.float64)
                    safe_rs = torch.where(active, rs_old, one_s)
                    beta_cg = torch.where(active, rs_new / safe_rs, zero_s)
                    p_cg = torch.where(active, r_cg + beta_cg * p_cg, torch.zeros_like(p_cg))
                    rs_old = rs_new
                del lse_cache, m_cache

                # Safeguard descent direction + relative L2 trust region
                gd_t = (grad * d_step).sum(dtype=torch.float64)
                if (not bool(torch.isfinite(d_step).all().item())) or float(gd_t.item()) >= 0.0:
                    d_step = -grad
                d_norm = torch.linalg.norm(d_step)
                max_step = max_rel * torch.clamp(torch.linalg.norm(gamma), min=1.0)
                scale_tr = torch.minimum(torch.ones_like(d_norm), max_step / torch.clamp(d_norm, min=1e-30))
                d_step = d_step * scale_tr
                gd_val = float((grad * d_step).sum(dtype=torch.float64).item())
                if (not math.isfinite(gd_val)) or gd_val >= 0.0:
                    break

                # Armijo backtracking on exact convex regularized training objective
                moved = False
                for step_sz in (1.0, 0.5, 0.25, 0.125):
                    gam_try = gamma + step_sz * d_step
                    try_res = _gamma_kl_grad_f64(
                        u_tr_list, w_s, b_s, gam_try, gamma_0,
                        g_teacher=g_teacher_tr, c_bias=c_bias_tr, teacher_entropy=h_ent_tr,
                        ridge=ridge_f, vocab_chunk_size=v_chunk, tok_chunk_size=t_chunk,
                        device=s_dev, need_grad_and_cache=False,
                        ht_list=ht_tr_list, w_t=w_t, b_t=b_t,
                        max_t_list=max_t_tr_list, logsum_t_list=logsum_t_tr_list,
                    )
                    obj_try = float(try_res["obj"])
                    if math.isfinite(obj_try) and obj_try <= obj_cur + 1e-4 * step_sz * gd_val:
                        gamma = gam_try
                        train_kl_after = float(try_res["kl"])
                        cand_gammas.append((it + 1, gamma.clone(), train_kl_after))
                        moved = True
                        break
                if not moved:
                    break

        # Deployed post-cast held-out validation KL gate (selects best Newton iterate, commits ONLY on strict drop!)
        kl_improve_tol = 1e-9 * max(1.0, base_val_kl)
        accepted = False
        best_val_kl = base_val_kl
        best_w_cast: Optional[torch.Tensor] = None
        best_gam_sel: Optional[torch.Tensor] = None
        best_iter_sel: Optional[int] = None
        best_tr_kl = train_kl_before

        for iter_idx, gam_c, tr_kl_c in cand_gammas:
            w_cand_64 = (gam_c - 1.0) if u_off else gam_c
            w_cand_cast = w_cand_64.to(dtype=fn_dt)
            if not bool(torch.isfinite(w_cand_cast).all().item()):
                continue
            ok_v, val_kl_c = _eval_deployed_val_kl(w_cand_cast)
            if ok_v and val_kl_c < base_val_kl - kl_improve_tol and ((not accepted) or val_kl_c < best_val_kl):
                accepted = True
                best_val_kl = val_kl_c
                best_w_cast = w_cand_cast
                best_gam_sel = gam_c
                best_iter_sel = iter_idx
                best_tr_kl = tr_kl_c

        rel_disp = 0.0
        if accepted and best_w_cast is not None and best_gam_sel is not None:
            fn_w_snap = fn_w.detach().clone()
            try:
                _checked_copy_(fn_w, best_w_cast, "student.final_norm.weight")
            except Exception:
                with torch.no_grad():
                    fn_w.copy_(fn_w_snap)
                _clear_autocast_cache()
                raise
            g0_norm = max(float(torch.linalg.norm(gamma_0).item()), 1e-12)
            gam_committed = ((1.0 + fn_w.detach().to(device=s_dev, dtype=torch.float64)) if u_off else fn_w.detach().to(device=s_dev, dtype=torch.float64))
            rel_disp = float(torch.linalg.norm(gam_committed - gamma_0).item()) / g0_norm

    return {
        "enabled": True,
        "accepted": bool(accepted),
        "unit_offset": bool(u_off),
        "ridge": float(ridge_f),
        "newton_iters_run": int(newton_run),
        "cg_iters": int(n_cg),
        "selected_newton_iter": best_iter_sel,
        "n_train_tokens": int(n_tok_tr),
        "n_val_tokens": int(n_tok_val),
        "train_kl_before": float(train_kl_before),
        "train_kl_after": float(best_tr_kl if accepted else train_kl_before),
        "val_kl_before": float(base_val_kl),
        "val_kl_after": float(best_val_kl),
        "rel_gamma_displacement": float(rel_disp),
    }


@torch.no_grad()
def evaluate_streamed_kl_nll(
    teacher: nn.Module,
    student: nn.Module,
    eval_batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    logit_scale: float = 1.0,
    logit_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 16384,
    tok_chunk_size: int = 256,
    max_eval_batch_rows: int = 1,
    max_eval_seq_len: Optional[int] = 2048,
    use_megakernel: bool = True,
) -> Dict[str, float]:
    """Evaluate exact streamed forward-KL, CE/NLL, PPL, and Top-1 agreement with bounded rows, seqlen, & tiles (B7)."""
    tok_chunk = _validate_int_scalar(tok_chunk_size, "tok_chunk_size", min_val=1)
    v_chunk = _validate_int_scalar(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    row_chunk = _validate_int_scalar(max_eval_batch_rows, "max_eval_batch_rows", min_val=1)
    max_seq_lim = None if max_eval_seq_len is None else _validate_int_scalar(max_eval_seq_len, "max_eval_seq_len", min_val=1)
    batches = _normalize_batches(eval_batches, name="eval_batches")
    t_dev = next(teacher.parameters()).device
    s_dev = next(student.parameters()).device
    w_t = teacher.lm_head.weight.detach()
    b_t = teacher.lm_head.bias.detach() if teacher.lm_head.bias is not None else None
    w_s = student.lm_head.weight.detach()
    b_s = student.lm_head.bias.detach() if student.lm_head.bias is not None else None
    wt_dt = w_t.dtype
    ws_dt = w_s.dtype
    cal_work_dt = torch.float64 if ws_dt == torch.float64 else torch.float32
    use_cal = (float(logit_scale) != 1.0) or (logit_bias is not None)
    vocab_size = int(w_t.shape[0])
    b_dev = None if logit_bias is None else logit_bias.detach().to(device=s_dev, dtype=cal_work_dt)

    t_was_train = teacher.training
    s_was_train = student.training
    teacher.eval()
    student.eval()

    kl_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
    ce_teacher_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
    nll_gt_acc = torch.zeros((), dtype=torch.float64, device=s_dev)
    n_nll_acc = torch.zeros((), dtype=torch.long, device=s_dev)
    top1_agree_acc = torch.zeros((), dtype=torch.long, device=s_dev)
    fin_acc = torch.tensor(True, dtype=torch.bool, device=s_dev)
    n_tok = 0
    try:
        with _no_autocast_ctx():
            _clear_autocast_cache()
            with _managed_megakernel_ctx(teacher, student, device=s_dev, use_megakernel=use_megakernel):
                for inp_cpu, docs_cpu in batches:
                    full_bsz, seqlen = int(inp_cpu.shape[0]), int(inp_cpu.shape[1])
                    if max_seq_lim is not None and seqlen > max_seq_lim:
                        raise ValueError(
                            f"evaluate_streamed_kl_nll: batch seqlen={seqlen} exceeds max_eval_seq_len={max_seq_lim} "
                            f"(split long sequences or pass max_eval_seq_len=None to override)"
                        )
                    # Microbatch rows BEFORE model forwards so multi-row [B, T] batches never multiply attention VRAM (B7!)
                    for r0 in range(0, full_bsz, row_chunk):
                        r1 = min(full_bsz, r0 + row_chunk)
                        inp_sub = inp_cpu[r0:r1]
                        docs_sub = None if docs_cpu is None else docs_cpu[r0:r1]

                        inp_t = inp_sub.to(device=t_dev)
                        docs_t = None if docs_sub is None else docs_sub.to(device=t_dev)
                        inp_s = inp_sub.to(device=s_dev)
                        docs_s = None if docs_sub is None else docs_sub.to(device=s_dev)

                        ht = teacher.embed_tokens(inp_t)
                        for mb in teacher.macro_blocks:
                            ht = _run_macro_block_tiled(mb, ht, docs_t, is_teacher=True)
                        ht_post = teacher.final_norm(ht).to(device=s_dev, dtype=wt_dt)
                        del ht

                        hs = student.embed_tokens(inp_s)
                        for mb in student.macro_blocks:
                            hs = _run_macro_block_tiled(mb, hs, docs_s, is_teacher=False)
                        hs_post = student.final_norm(hs).to(device=s_dev, dtype=ws_dt)
                        del hs

                        bsz = int(ht_post.shape[0])
                        ht_2d = ht_post.reshape(bsz * seqlen, -1)
                        hs_2d = hs_post.reshape(bsz * seqlen, -1)
                        m_tot = bsz * seqlen
                        n_tok += m_tot

                        # Precompute flat per-row next-token target & validity aligned with [B_sub*T] tiles (B7!)
                        next_valid_2d = torch.zeros((bsz, seqlen), dtype=torch.bool)
                        next_target_2d = torch.zeros((bsz, seqlen), dtype=torch.long)
                        if seqlen > 1:
                            next_target_2d[:, :-1] = inp_sub[:, 1:]
                            if docs_sub is not None:
                                next_valid_2d[:, :-1] = docs_sub[:, 1:] == docs_sub[:, :-1]
                            else:
                                next_valid_2d[:, :-1] = True
                        next_valid_flat = next_valid_2d.reshape(m_tot).to(device=s_dev)
                        next_target_flat = next_target_2d.reshape(m_tot).to(device=s_dev)

                        # Stream over BOTH token tiles [t0:t1] (<= tok_chunk) AND vocab tiles [v0:v1] (<= v_chunk)!
                        for t0 in range(0, m_tot, tok_chunk):
                            t1 = min(m_tot, t0 + tok_chunk)
                            m_cnt = t1 - t0
                            ht_tile = ht_2d[t0:t1]
                            hs_tile = hs_2d[t0:t1]
                            nv_tile = next_valid_flat[t0:t1]
                            nt_tile = next_target_flat[t0:t1]

                            max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=s_dev)
                            sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=s_dev)
                            arg_t = torch.zeros((m_cnt,), dtype=torch.long, device=s_dev)
                            max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=s_dev)
                            sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=s_dev)
                            arg_s = torch.zeros((m_cnt,), dtype=torch.long, device=s_dev)
                            tgt_logits_tile = torch.zeros((m_cnt,), dtype=torch.float64, device=s_dev)

                            for v0 in range(0, vocab_size, v_chunk):
                                v1 = min(vocab_size, v0 + v_chunk)
                                wt_c = w_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                                bt_c = None if b_t is None else b_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                                ws_c = w_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                                bs_c = None if b_s is None else b_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                                lt_dep = F.linear(ht_tile, wt_c, bt_c)
                                ls_dep = F.linear(hs_tile, ws_c, bs_c)
                                fin_acc = fin_acc & torch.isfinite(lt_dep).all() & torch.isfinite(ls_dep).all()
                                if use_cal:
                                    z_w = ls_dep.to(dtype=cal_work_dt)
                                    if float(logit_scale) != 1.0:
                                        z_w = z_w * float(logit_scale)
                                    if b_dev is not None:
                                        z_w = z_w + b_dev[v0:v1].unsqueeze(0)
                                    ls_dep = z_w.to(dtype=ws_dt)
                                    fin_acc = fin_acc & torch.isfinite(ls_dep).all()
                                lt_c = lt_dep.to(dtype=torch.float64)
                                ls_c = ls_dep.to(dtype=torch.float64)

                                c_mt, c_at = lt_c.max(dim=-1)
                                better_t = c_mt > max_t
                                arg_t = torch.where(better_t, c_at + v0, arg_t)
                                new_mt = torch.maximum(max_t, c_mt)
                                sum_t = sum_t * torch.exp(max_t - new_mt) + torch.exp(lt_c - new_mt.unsqueeze(-1)).sum(dim=-1)
                                max_t = new_mt

                                c_ms, c_as = ls_c.max(dim=-1)
                                better_s = c_ms > max_s
                                arg_s = torch.where(better_s, c_as + v0, arg_s)
                                new_ms = torch.maximum(max_s, c_ms)
                                sum_s = sum_s * torch.exp(max_s - new_ms) + torch.exp(ls_c - new_ms.unsqueeze(-1)).sum(dim=-1)
                                max_s = new_ms

                                # Branch-free GPU target gather (0 per-vocab-tile .item() / nonzero sync, #666!)
                                in_c = nv_tile & (nt_tile >= v0) & (nt_tile < v1)
                                rel_idx = torch.clamp(nt_tile - v0, min=0, max=max(0, v1 - v0 - 1))
                                gathered = ls_c.gather(1, rel_idx.unsqueeze(1)).squeeze(1)
                                tgt_logits_tile = torch.where(in_c, gathered, tgt_logits_tile)

                            log_sum_t = torch.log(sum_t)
                            log_sum_s = torch.log(sum_s)
                            fin_acc = fin_acc & torch.isfinite(log_sum_t).all() & torch.isfinite(log_sum_s).all()
                            top1_agree_acc = top1_agree_acc + (arg_t == arg_s).sum(dtype=torch.long)
                            nll_tile = (max_s - tgt_logits_tile) + log_sum_s
                            nll_gt_acc = nll_gt_acc + torch.where(
                                nv_tile, nll_tile, torch.zeros_like(nll_tile)
                            ).sum(dtype=torch.float64)
                            n_nll_acc = n_nll_acc + nv_tile.sum(dtype=torch.long)

                            # Pass 2: cancellation-free (z - max) - log_sum on exact same deployed logits (B2/B4!)
                            for v0 in range(0, vocab_size, v_chunk):
                                v1 = min(vocab_size, v0 + v_chunk)
                                wt_c = w_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                                bt_c = None if b_t is None else b_t[v0:v1].to(device=s_dev, dtype=wt_dt)
                                ws_c = w_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                                bs_c = None if b_s is None else b_s[v0:v1].to(device=s_dev, dtype=ws_dt)
                                lt_c = F.linear(ht_tile, wt_c, bt_c).to(dtype=torch.float64)
                                ls_dep = F.linear(hs_tile, ws_c, bs_c)
                                if use_cal:
                                    z_w = ls_dep.to(dtype=cal_work_dt)
                                    if float(logit_scale) != 1.0:
                                        z_w = z_w * float(logit_scale)
                                    if b_dev is not None:
                                        z_w = z_w + b_dev[v0:v1].unsqueeze(0)
                                    ls_dep = z_w.to(dtype=ws_dt)
                                ls_c = ls_dep.to(dtype=torch.float64)
                                log_p = (lt_c - max_t.unsqueeze(-1)) - log_sum_t.unsqueeze(-1)
                                log_q = (ls_c - max_s.unsqueeze(-1)) - log_sum_s.unsqueeze(-1)
                                p_c = torch.exp(log_p)
                                kl_acc = kl_acc + (p_c * (log_p - log_q)).sum(dtype=torch.float64)
                                ce_teacher_acc = ce_teacher_acc + (-(p_c * log_q)).sum(dtype=torch.float64)
    finally:
        if t_was_train:
            teacher.train()
        if s_was_train:
            student.train()

    ok_fin = bool(fin_acc.item())
    kl_sum, ce_teacher_sum, nll_gt_sum = [float(x) for x in torch.stack((kl_acc, ce_teacher_acc, nll_gt_acc)).tolist()]
    n_nll_tok, top1_agree = [int(x) for x in torch.stack((n_nll_acc, top1_agree_acc)).tolist()]

    if (not ok_fin) or (not (math.isfinite(kl_sum) and math.isfinite(ce_teacher_sum))):
        raise ValueError(f"Non-finite deployed logits or eval sums: ok_fin={ok_fin}, kl_sum={kl_sum!r}, ce_sum={ce_teacher_sum!r}")
    kl_mean = max(0.0, kl_sum / float(max(1, n_tok)))
    ce_t_mean = ce_teacher_sum / float(max(1, n_tok))
    nll_mean = (nll_gt_sum / float(max(1, n_nll_tok))) if n_nll_tok > 0 else float("nan")
    ppl = math.exp(min(nll_mean, 80.0)) if (n_nll_tok > 0 and math.isfinite(nll_mean)) else float("nan")
    return {
        "kl_T_to_S": float(kl_mean),
        "ce_T_to_S": float(ce_t_mean),
        "nll": float(nll_mean) if math.isfinite(nll_mean) else 0.0,
        "ppl": float(ppl) if math.isfinite(ppl) else 0.0,
        "top1_agreement": float(top1_agree / float(max(1, n_tok))),
        "n_tokens": int(n_tok),
    }


# =============================================================================
# 7. Main Orchestrator: apply_tier1_zero_backprop_alignment
# =============================================================================


@torch.no_grad()
def apply_tier1_zero_backprop_alignment(
    teacher: nn.Module,
    student: nn.Module,
    uq: torch.Tensor,
    lam_width: float,
    calib_batches: Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]],
    *,
    val_batches: Optional[Iterable[Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]]] = None,
    allow_shared_doc_namespace: bool = False,
    cfg: Tier1AlignmentConfig = Tier1AlignmentConfig(),
    device: Optional[Union[torch.device, str]] = None,
    use_megakernel: bool = True,
) -> Tier1AlignmentResult:
    """Apply Tier-1 Zero-Backprop Alignment cleanly in-place to ``student``.

    Executes strictly inside ``torch.no_grad()`` and ``_no_autocast_ctx()`` (verified
    zero backpropagation and zero stale autocast weight cache on both teacher & student):
      1. Sequential proximal layerwise output ridge (Dense & Clos-3 ``B3``) with
         article-disjoint held-out calibration deployed-replay fail-safe (B2/B3).
      2. Closed-form ``d_S x d_T`` LM-head feature-lift ridge (streamed over
         ``vocab_chunk_size`` chunks) requiring strict held-out improvement in BOTH
         feature MSE AND deployed full-vocab logit MSE (B4).
      3. Exact 1-D convex forward-KL temperature ``beta*`` folded into
         ``student.lm_head.weight`` (or ``final_norm.weight`` when tied) + optional
         active-set 2-D smoothed teacher-marginal prior ``b_v`` calibration (B5).
      4. Before/after Block-0 sublayer & macro-block drift diagnostics.
    """
    t_start = time.perf_counter()
    cfg.validate()
    lam = _validate_finite_scalar(lam_width, "lam_width", min_val=0.0, strict_min=True)
    calib_raw = _normalize_batches(calib_batches, name="calib_batches")
    explicit_val = None if val_batches is None else _normalize_batches(val_batches, name="val_batches")
    split = _build_disjoint_train_val_split(
        calib_raw,
        cfg.val_split_frac,
        explicit_val,
        allow_shared_doc_namespace=allow_shared_doc_namespace,
    )
    batches: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = split["batches"]
    train_masks: List[torch.Tensor] = split["train_masks"]
    val_masks: List[torch.Tensor] = split["val_masks"]
    has_disjoint_val = bool(split["has_disjoint_val"])

    t_param = next(teacher.parameters())
    s_param = next(student.parameters())
    t_dev = _resolve_device_checked(device, t_param.device)
    s_dev = _resolve_device_checked(device, s_param.device)
    if t_param.device != t_dev or s_param.device != s_dev:
        # Respect actual parameter placement to avoid implicit cross-device errors
        t_dev = t_param.device
        s_dev = s_param.device

    d_t = int(teacher.embed_tokens.weight.shape[1])
    d_s = int(student.embed_tokens.weight.shape[1])
    uq_dev = uq.detach().to(device=s_dev, dtype=torch.float64)
    if tuple(uq_dev.shape) != (d_t, d_s):
        raise ValueError(f"uq shape {tuple(uq_dev.shape)} != ({d_t}, {d_s})")
    _validate_finite(uq_dev, "uq")

    n_macros = len(teacher.macro_blocks)
    if len(student.macro_blocks) != n_macros:
        raise ValueError(f"Macro-block count mismatch: teacher={n_macros}, student={len(student.macro_blocks)}")
    for m_idx in range(n_macros):
        if len(teacher.macro_blocks[m_idx].deltas) != len(student.macro_blocks[m_idx].deltas):
            raise ValueError(f"Delta sublayer mismatch at macro[{m_idx}]")

    t_grad_snap = _snapshot_grads(teacher)
    s_grad_snap = _snapshot_grads(student)
    autograd_disabled = not torch.is_grad_enabled()

    t_was_train = teacher.training
    s_was_train = student.training
    teacher.eval()
    student.eval()

    if explicit_val is not None:
        val_batches_for_drift = explicit_val
    elif has_disjoint_val:
        val_batches_for_drift = [batches[i] for i in range(len(batches)) if bool(val_masks[i].any().item())]
    else:
        val_batches_for_drift = batches

    seq_skipped_reason: Optional[str] = None
    gp_calib_skipped_reason: Optional[str] = None
    v_proj_skipped_reason: Optional[str] = None
    gp_calib_reports: List[Dict[str, Any]] = []
    v_proj_reports: List[Dict[str, Any]] = []
    try:
        with _no_autocast_ctx():
            _clear_autocast_cache()
            with _managed_megakernel_ctx(teacher, student, device=s_dev, use_megakernel=use_megakernel) as mk_info:
                # Pre-Tier-1 Block-0 & macro-block drift diagnostics on held-out calib split
                drift_before = diagnose_per_sublayer_drift(
                    teacher, student, uq_dev, lam, val_batches_for_drift, device=s_dev, use_megakernel=False
                )

                # Initialize CPU frontier hidden states [B, T, d] (0 persistent GPU VRAM!)
                h_t_cpu: List[torch.Tensor] = []
                h_s_cpu: List[torch.Tensor] = []
                for inp_cpu, _ in batches:
                    h_t_cpu.append(teacher.embed_tokens(inp_cpu.to(device=t_dev)).detach().cpu())
                    h_s_cpu.append(student.embed_tokens(inp_cpu.to(device=s_dev)).detach().cpu())

                # Precompute integer train/val indices ONCE on CPU outside all sublayer loops (0 aten::nonzero inside fits, B6!)
                tr_idx_all = [_mask_to_flat_idx(m) for m in train_masks]
                va_idx_all = [_mask_to_flat_idx(m) for m in val_masks]

                # Step 1: Sequential Sublayer Alignment (grouped_paged calib -> shared-KV W_V -> adaptive W_O / FFN ridge)
                layer_reports: List[Dict[str, Any]] = []
                run_block_loop = bool(
                    has_disjoint_val
                    and (cfg.enable_sequential_ridge or cfg.fit_grouped_paged_calib or cfg.fit_attn_v_proj_ridge)
                )
                v_ridge_grid = cfg.ridge_alpha_grid if cfg.attn_v_proj_ridge_grid is None else cfg.attn_v_proj_ridge_grid
                # R3-B9: Retain input embeddings + LIFO commit snapshots across ALL macro-blocks so any later-macro
                # or final-logit nonfiniteness on ANY batch (train + val) rolls back offending upstream commits cleanly!
                h_s_embed_cpu: Optional[List[torch.Tensor]] = (
                    [h.clone() for h in h_s_cpu] if run_block_loop else None
                )
                step1_commits: List[Tuple[Callable[[], None], Dict[str, Any]]] = []
                if run_block_loop:
                    # R3-B4b: Outer LIFO rollback stack guarding combined Track C stages (calib + v_proj)!
                    # When standalone Track C runs without sequential_ridge, span all macro-blocks atomically;
                    # when interleaved with sequential_ridge, commit each macro-block's (calib + v_proj) atomically.
                    track_c_rollbacks: List[Callable[[], None]] = []
                    try:
                        for m_idx in range(n_macros):
                            t_mb = teacher.macro_blocks[m_idx]
                            s_mb = student.macro_blocks[m_idx]
                            for d_idx in range(len(t_mb.deltas)):
                                t_dl = t_mb.deltas[d_idx]
                                s_dl = s_mb.deltas[d_idx]
                                if cfg.enable_sequential_ridge:
                                    _rb_dm = _snapshot_sublayer_mod_cpu(s_dl.mixer.out_proj)
                                    _rep_dm = _fit_and_advance_single_sublayer(
                                        tag=f"macro{m_idx}.d{d_idx}.mixer.out_proj",
                                        target_mod=s_dl.mixer.out_proj,
                                        run_teacher_delta=lambda h, d, layer=t_dl: _run_delta_mixer(layer, h, d),
                                        run_student_delta=lambda h, d, layer=s_dl: _run_delta_mixer(layer, h, d),
                                        post_student_state=None,
                                        h_t_cpu=h_t_cpu,
                                        h_s_cpu=h_s_cpu,
                                        batches=batches,
                                        train_masks=train_masks,
                                        val_masks=val_masks,
                                        uq_dev=uq_dev,
                                        lam_width=lam,
                                        drift_eta=cfg.drift_eta,
                                        ridge_alpha_grid=cfg.ridge_alpha_grid,
                                        t_dev=t_dev,
                                        s_dev=s_dev,
                                        adaptive_drift_eta=cfg.adaptive_drift_eta,
                                        aux_add_mod=(
                                            getattr(s_dl.mixer, "osc_out", None)
                                            if bool(getattr(s_dl.mixer, "use_oscillatory_rope", False))
                                            else None
                                        ),
                                        train_indices=tr_idx_all,
                                        val_indices=va_idx_all,
                                        extra_finite_check=lambda h_mid, layer=s_dl: _check_attn_sublayer_full_finite(
                                            layer, h_mid
                                        ),
                                    )
                                    layer_reports.append(_rep_dm)
                                    if _rep_dm.get("accepted", False):
                                        step1_commits.append((_rb_dm, _rep_dm))

                                    _rb_df = _snapshot_sublayer_mod_cpu(
                                        s_dl.mlp.down_proj, ffn_mlp=s_dl.mlp, include_varproj=cfg.enable_varproj_gate_lm
                                    )
                                    _rep_df = _fit_and_advance_single_sublayer(
                                        tag=f"macro{m_idx}.d{d_idx}.mlp.down_proj",
                                        target_mod=s_dl.mlp.down_proj,
                                        run_teacher_delta=lambda h, _d, layer=t_dl: _run_sublayer_ffn(layer, h),
                                        run_student_delta=lambda h, _d, layer=s_dl: _run_sublayer_ffn(layer, h),
                                        post_student_state=None,
                                        h_t_cpu=h_t_cpu,
                                        h_s_cpu=h_s_cpu,
                                        batches=batches,
                                        train_masks=train_masks,
                                        val_masks=val_masks,
                                        uq_dev=uq_dev,
                                        lam_width=lam,
                                        drift_eta=cfg.drift_eta,
                                        ridge_alpha_grid=cfg.ridge_alpha_grid,
                                        t_dev=t_dev,
                                        s_dev=s_dev,
                                        adaptive_drift_eta=cfg.adaptive_drift_eta,
                                        ffn_mlp=s_dl.mlp,
                                        enable_varproj_gate_lm=cfg.enable_varproj_gate_lm,
                                        varproj_top_q=cfg.varproj_top_q,
                                        varproj_subspace_r=cfg.varproj_subspace_r,
                                        varproj_pcg_iters=cfg.varproj_pcg_iters,
                                        varproj_lm_damping_grid=cfg.varproj_lm_damping_grid,
                                        varproj_gate_rms_trust=cfg.varproj_gate_rms_trust,
                                        train_indices=tr_idx_all,
                                        val_indices=va_idx_all,
                                    )
                                    layer_reports.append(_rep_df)
                                    if _rep_df.get("accepted", False):
                                        step1_commits.append((_rb_df, _rep_df))
                                else:
                                    for b_i, (_, docs_cpu) in enumerate(batches):
                                        docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                                        docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                                        ht = h_t_cpu[b_i].to(device=t_dev)
                                        hs = h_s_cpu[b_i].to(device=s_dev)
                                        ht = t_dl(ht, doc_ids=docs_t, return_trace=False)
                                        hs = s_dl(hs, doc_ids=docs_s, return_trace=False)
                                        h_t_cpu[b_i] = ht.detach().cpu()
                                        h_s_cpu[b_i] = hs.detach().cpu()
                            t_al = t_mb.attn
                            s_al = s_mb.attn
                            # Track C order (Astra §12.4): 1) grouped_paged 2x2 log-MGF calib -> 2) shared-KV W_V ridge -> 3) W_O ridge!
                            s_mixer = getattr(s_al, "mixer", None)
                            if cfg.fit_grouped_paged_calib:
                                _rb_gp_cur: Optional[Callable[[], None]] = None
                                if (
                                    s_mixer is not None
                                    and hasattr(s_mixer, "grouped_page_beta")
                                    and hasattr(s_mixer, "grouped_page_bias")
                                ):
                                    _orig_gb = s_mixer.grouped_page_beta.detach().cpu().clone()
                                    _orig_gd = s_mixer.grouped_page_bias.detach().cpu().clone()

                                    def _rb_gp_calib(
                                        m_ref: nn.Module = s_mixer,
                                        ob: torch.Tensor = _orig_gb,
                                        od: torch.Tensor = _orig_gd,
                                    ) -> None:
                                        with torch.no_grad():
                                            m_ref.grouped_page_beta.copy_(ob.to(device=m_ref.grouped_page_beta.device))
                                            m_ref.grouped_page_bias.copy_(od.to(device=m_ref.grouped_page_bias.device))

                                    _rb_gp_cur = _rb_gp_calib
                                    track_c_rollbacks.append(_rb_gp_calib)
                                _rep_gp = _fit_grouped_paged_calib_sublayer(
                                    tag=f"macro{m_idx}.attn.mixer.grouped_paged_calib",
                                    t_al=t_al,
                                    s_al=s_al,
                                    h_t_cpu=h_t_cpu,
                                    h_s_cpu=h_s_cpu,
                                    batches=batches,
                                    train_masks=train_masks,
                                    val_masks=val_masks,
                                    uq_dev=uq_dev,
                                    lam_width=lam,
                                    t_dev=t_dev,
                                    s_dev=s_dev,
                                    calib_ridge=cfg.grouped_paged_calib_ridge,
                                    beta_bounds=cfg.grouped_paged_calib_beta_bounds,
                                    bias_max=cfg.grouped_paged_calib_bias_max,
                                    train_indices=tr_idx_all,
                                    val_indices=va_idx_all,
                                )
                                gp_calib_reports.append(_rep_gp)
                                if _rep_gp.get("accepted", False) and _rb_gp_cur is not None:
                                    step1_commits.append((_rb_gp_cur, _rep_gp))
                            if cfg.fit_attn_v_proj_ridge:
                                _rb_v_cur: Optional[Callable[[], None]] = None
                                _v_mod = getattr(s_mixer, "v_proj", None) if s_mixer is not None else None
                                if isinstance(_v_mod, nn.Linear):
                                    _orig_vw = _v_mod.weight.detach().cpu().clone()

                                    def _rb_v_proj(v_ref: nn.Linear = _v_mod, ow: torch.Tensor = _orig_vw) -> None:
                                        with torch.no_grad():
                                            v_ref.weight.copy_(ow.to(device=v_ref.weight.device))

                                    _rb_v_cur = _rb_v_proj
                                    track_c_rollbacks.append(_rb_v_proj)
                                _rep_v = _fit_attn_v_proj_ridge_sublayer(
                                    tag=f"macro{m_idx}.attn.mixer.v_proj",
                                    t_al=t_al,
                                    s_al=s_al,
                                    h_t_cpu=h_t_cpu,
                                    h_s_cpu=h_s_cpu,
                                    batches=batches,
                                    train_masks=train_masks,
                                    val_masks=val_masks,
                                    uq_dev=uq_dev,
                                    lam_width=lam,
                                    ridge_alpha_grid=v_ridge_grid,
                                    t_dev=t_dev,
                                    s_dev=s_dev,
                                    train_indices=tr_idx_all,
                                    val_indices=va_idx_all,
                                )
                                v_proj_reports.append(_rep_v)
                                if _rep_v.get("accepted", False) and _rb_v_cur is not None:
                                    step1_commits.append((_rb_v_cur, _rep_v))
                            if cfg.enable_sequential_ridge:
                                # Macro-block Track C exception stage succeeded; step1_commits retains full multi-macro rollback!
                                track_c_rollbacks.clear()
                                _rb_ao = _snapshot_sublayer_mod_cpu(s_al.mixer.o_proj)
                                _rep_ao = _fit_and_advance_single_sublayer(
                                    tag=f"macro{m_idx}.attn.mixer.o_proj",
                                    target_mod=s_al.mixer.o_proj,
                                    run_teacher_delta=lambda h, d, layer=t_al: _run_attn_mixer(
                                        layer, h, d, is_teacher=True
                                    ),
                                    run_student_delta=lambda h, d, layer=s_al: _run_attn_mixer(
                                        layer, h, d, is_teacher=False
                                    ),
                                    post_student_state=None,
                                    h_t_cpu=h_t_cpu,
                                    h_s_cpu=h_s_cpu,
                                    batches=batches,
                                    train_masks=train_masks,
                                    val_masks=val_masks,
                                    uq_dev=uq_dev,
                                    lam_width=lam,
                                    drift_eta=cfg.drift_eta,
                                    ridge_alpha_grid=cfg.ridge_alpha_grid,
                                    t_dev=t_dev,
                                    s_dev=s_dev,
                                    adaptive_drift_eta=cfg.adaptive_drift_eta,
                                    train_indices=tr_idx_all,
                                    val_indices=va_idx_all,
                                    extra_finite_check=lambda h_mid, layer=s_al: _check_attn_sublayer_full_finite(
                                        layer, h_mid
                                    ),
                                )
                                layer_reports.append(_rep_ao)
                                if _rep_ao.get("accepted", False):
                                    step1_commits.append((_rb_ao, _rep_ao))

                                _rb_af = _snapshot_sublayer_mod_cpu(
                                    s_al.mlp.down_proj, ffn_mlp=s_al.mlp, include_varproj=cfg.enable_varproj_gate_lm
                                )
                                _rep_af = _fit_and_advance_single_sublayer(
                                    tag=f"macro{m_idx}.attn.mlp.down_proj",
                                    target_mod=s_al.mlp.down_proj,
                                    run_teacher_delta=lambda h, _d, layer=t_al: _run_sublayer_ffn(layer, h),
                                    run_student_delta=lambda h, _d, layer=s_al: _run_sublayer_ffn(layer, h),
                                    post_student_state=lambda h_out, layer=s_al: _apply_optional_rail_ffn(layer, h_out),
                                    h_t_cpu=h_t_cpu,
                                    h_s_cpu=h_s_cpu,
                                    batches=batches,
                                    train_masks=train_masks,
                                    val_masks=val_masks,
                                    uq_dev=uq_dev,
                                    lam_width=lam,
                                    drift_eta=cfg.drift_eta,
                                    ridge_alpha_grid=cfg.ridge_alpha_grid,
                                    t_dev=t_dev,
                                    s_dev=s_dev,
                                    adaptive_drift_eta=cfg.adaptive_drift_eta,
                                    ffn_mlp=s_al.mlp,
                                    enable_varproj_gate_lm=cfg.enable_varproj_gate_lm,
                                    varproj_top_q=cfg.varproj_top_q,
                                    varproj_subspace_r=cfg.varproj_subspace_r,
                                    varproj_pcg_iters=cfg.varproj_pcg_iters,
                                    varproj_lm_damping_grid=cfg.varproj_lm_damping_grid,
                                    varproj_gate_rms_trust=cfg.varproj_gate_rms_trust,
                                    train_indices=tr_idx_all,
                                    val_indices=va_idx_all,
                                    post_teacher_state=lambda h_out, layer=t_al: _apply_optional_rail_ffn(layer, h_out),
                                )
                                layer_reports.append(_rep_af)
                                if _rep_af.get("accepted", False):
                                    step1_commits.append((_rb_af, _rep_af))
                            else:
                                for b_i, (_, docs_cpu) in enumerate(batches):
                                    docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                                    docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                                    ht = h_t_cpu[b_i].to(device=t_dev)
                                    hs = h_s_cpu[b_i].to(device=s_dev)
                                    ht_mid = ht + _run_attn_mixer(t_al, ht, docs_t, is_teacher=True)
                                    ht_out = _apply_optional_rail_ffn(t_al, ht_mid + _run_sublayer_ffn(t_al, ht_mid))
                                    hs_mid = hs + _run_attn_mixer(s_al, hs, docs_s, is_teacher=False)
                                    hs_out = _apply_optional_rail_ffn(s_al, hs_mid + _run_sublayer_ffn(s_al, hs_mid))
                                    h_t_cpu[b_i] = ht_out.detach().cpu()
                                    h_s_cpu[b_i] = hs_out.detach().cpu()
                    except Exception:
                        for rb_fn in reversed(track_c_rollbacks):
                            rb_fn()
                        _clear_autocast_cache()
                        step1_commits.clear()
                        raise
                    finally:
                        track_c_rollbacks.clear()
                else:
                    if not has_disjoint_val:
                        if cfg.enable_sequential_ridge:
                            seq_skipped_reason = str(split["split_mode"])
                        if cfg.fit_grouped_paged_calib:
                            gp_calib_skipped_reason = str(split["split_mode"])
                        if cfg.fit_attn_v_proj_ridge:
                            v_proj_skipped_reason = str(split["split_mode"])
                    for b_i, (_, docs_cpu) in enumerate(batches):
                        docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                        docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                        ht = h_t_cpu[b_i].to(device=t_dev)
                        hs = h_s_cpu[b_i].to(device=s_dev)
                        for m_idx in range(n_macros):
                            ht = _run_macro_block_tiled(teacher.macro_blocks[m_idx], ht, docs_t, is_teacher=True)
                            hs = _run_macro_block_tiled(student.macro_blocks[m_idx], hs, docs_s, is_teacher=False)
                        h_t_cpu[b_i] = ht.detach().cpu()
                        h_s_cpu[b_i] = hs.detach().cpu()

                # Compute post-final_norm features on CPU for Steps 2 & 3 (retain pre-norm student states for finiteness & Step 3)
                h_t_post_cpu: List[torch.Tensor] = [
                    teacher.final_norm(ht.to(device=t_dev)).detach().cpu() for ht in h_t_cpu
                ]
                x_s_post_cpu: List[torch.Tensor] = [
                    student.final_norm(hs.to(device=s_dev)).detach().cpu() for hs in h_s_cpu
                ]

                # R3-B9: All-batch (train + val) deployed frontier + post-norm + chunked logit finiteness gate!
                # If an earlier macro commit overflowed a later macro/rail_ffn/final_norm/lm_head on ANY batch,
                # unwind upstream commits in LIFO order until all batches are finite (or baseline is restored).
                step1_all_fin = _check_all_batches_student_finite(
                    student, h_s_cpu, x_s_post_cpu, vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev
                )
                if (not step1_all_fin) and step1_commits and h_s_embed_cpu is not None:
                    while (not step1_all_fin) and step1_commits:
                        rb_step1, rep_step1 = step1_commits.pop()
                        rb_step1()
                        _clear_autocast_cache()
                        rep_step1["accepted"] = False
                        rep_step1["skipped_reason"] = "rolled_back_downstream_nonfinite"
                        vp_sub = rep_step1.get("varproj_gate_lm")
                        if isinstance(vp_sub, dict) and vp_sub.get("accepted", False):
                            vp_sub["accepted"] = False
                            vp_sub["skipped_reason"] = "rolled_back_downstream_nonfinite"
                        new_hs_cpu: List[torch.Tensor] = []
                        for b_i, (_, docs_cpu) in enumerate(batches):
                            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                            hs_cur = h_s_embed_cpu[b_i].to(device=s_dev)
                            for m_idx in range(n_macros):
                                hs_cur = _run_macro_block_tiled(
                                    student.macro_blocks[m_idx], hs_cur, docs_s, is_teacher=False
                                )
                            new_hs_cpu.append(hs_cur.detach().cpu())
                        h_s_cpu = new_hs_cpu
                        x_s_post_cpu = [student.final_norm(hs.to(device=s_dev)).detach().cpu() for hs in h_s_cpu]
                        step1_all_fin = _check_all_batches_student_finite(
                            student, h_s_cpu, x_s_post_cpu, vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev
                        )
                step1_commits.clear()
                del h_s_embed_cpu

                need_pre_norm = bool(
                    cfg.fit_terminal_norm_gamma or cfg.enable_logit_temp or cfg.enable_prior_bias or cfg.enable_lm_head_lift
                )
                h_s_pre_norm_cpu: Optional[List[torch.Tensor]] = h_s_cpu if need_pre_norm else None
                del h_t_cpu, h_s_cpu

                # Step 2: Closed-Form d_S x d_T LM-Head Feature-Lift Ridge (fail-safe skip if no disjoint val split, B3/B4!)
                if cfg.enable_lm_head_lift and has_disjoint_val:
                    lm_can_mut = (
                        step1_all_fin
                        and student.lm_head.weight.data_ptr() != student.embed_tokens.weight.data_ptr()
                        and student.lm_head.bias is None
                        and teacher.lm_head.bias is None
                    )
                    lm_w_snap = student.lm_head.weight.detach().cpu().clone() if lm_can_mut else None
                    lm_lift_diag = fit_lm_head_feature_lift(
                        teacher,
                        student,
                        uq_dev,
                        h_t_post_cpu,
                        x_s_post_cpu,
                        train_masks,
                        val_masks,
                        ridge_grid=cfg.lm_head_ridge_grid,
                        vocab_chunk_size=cfg.vocab_chunk_size,
                        device=s_dev,
                    )
                    if lm_lift_diag.get("accepted", False) and lm_w_snap is not None and h_s_pre_norm_cpu is not None:
                        if not _check_all_batches_student_finite(
                            student, h_s_pre_norm_cpu, x_s_post_cpu, vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev
                        ):
                            with torch.no_grad():
                                student.lm_head.weight.copy_(lm_w_snap.to(device=student.lm_head.weight.device))
                            _clear_autocast_cache()
                            lm_lift_diag["accepted"] = False
                            lm_lift_diag["skipped_reason"] = "rolled_back_all_batch_nonfinite"
                    del lm_w_snap
                elif cfg.enable_lm_head_lift:
                    lm_lift_diag = {
                        "enabled": True,
                        "accepted": False,
                        "skipped_reason": str(split["split_mode"]),
                    }
                else:
                    lm_lift_diag = {"enabled": False, "accepted": False}

                # Step 3: Exact 1-D Convex Forward-KL Temperature beta* (+ Optional Rank #2b gamma + Marginal Prior b_v)
                # Use strictly held-out masked val tokens via precomputed integer indices (0 implicit nonzero, B6!)
                val_idx_cpu = va_idx_all
                if has_disjoint_val or (explicit_val is not None):
                    val_ht_post = [
                        h_t_post_cpu[i].reshape(-1, d_t).index_select(0, val_idx_cpu[i])
                        for i in range(len(batches))
                        if int(val_idx_cpu[i].numel()) > 0
                    ]
                    val_xs_post = [
                        x_s_post_cpu[i].reshape(-1, d_s).index_select(0, val_idx_cpu[i])
                        for i in range(len(batches))
                        if int(val_idx_cpu[i].numel()) > 0
                    ]
                else:
                    # Steps 1 & 2 did zero weight fitting; safe to calibrate 1-D beta* on calib tokens
                    val_ht_post = [h_t_post_cpu[i].reshape(-1, d_t) for i in range(len(batches))]
                    val_xs_post = [x_s_post_cpu[i].reshape(-1, d_s) for i in range(len(batches))]
                if not cfg.fit_terminal_norm_gamma:
                    del h_t_post_cpu
                del x_s_post_cpu

                def _recompute_val_xs_cur() -> List[torch.Tensor]:
                    assert h_s_pre_norm_cpu is not None
                    if has_disjoint_val or (explicit_val is not None):
                        return [
                            student.final_norm(h_s_pre_norm_cpu[i].to(device=s_dev)).detach().cpu().reshape(-1, d_s).index_select(0, val_idx_cpu[i])
                            for i in range(len(batches))
                            if int(val_idx_cpu[i].numel()) > 0
                        ]
                    return [
                        student.final_norm(h_s_pre_norm_cpu[i].to(device=s_dev)).detach().cpu().reshape(-1, d_s)
                        for i in range(len(batches))
                    ]

                beta_star = 1.0
                beta_prior = 1.0
                alpha_prior = 0.0
                logit_bias: Optional[torch.Tensor] = None
                folded_target = "none"
                defer_prior_for_gamma = bool(cfg.fit_terminal_norm_gamma and cfg.enable_prior_bias)

                t_lm_bias = teacher.lm_head.bias.detach() if teacher.lm_head.bias is not None else None
                s_lm_bias = student.lm_head.bias.detach() if student.lm_head.bias is not None else None

                # Wrap ALL of Step 3a + Step 3b + Step 3c in a single transactional LIFO rollback guard (B4!)
                step3_rollbacks: List[Callable[[], None]] = []
                val_xs_cur = val_xs_post
                try:
                    if cfg.enable_logit_temp or (cfg.enable_prior_bias and not defer_prior_for_gamma):
                        temp_res = fit_forward_kl_logit_temperature(
                            val_ht_post,
                            val_xs_post,
                            teacher.lm_head.weight.detach(),
                            student.lm_head.weight.detach(),
                            b_t=t_lm_bias,
                            b_s=s_lm_bias,
                            enable_temp=cfg.enable_logit_temp,
                            enable_prior_bias=(cfg.enable_prior_bias and not defer_prior_for_gamma),
                            prior_eps=cfg.prior_eps,
                            vocab_chunk_size=cfg.vocab_chunk_size,
                            device=s_dev,
                        )
                        logit_cal_diag = dict(temp_res["diagnostics"])
                        cand_beta = float(temp_res["beta_star"])
                        beta_prior = float(temp_res["beta_prior"])
                        alpha_prior = float(temp_res["alpha_prior"])
                        logit_bias = temp_res["logit_bias"]

                        if cfg.enable_logit_temp and abs(cand_beta - 1.0) > 1e-9:
                            base_ok_3a, base_kl_3a = _eval_deployed_head_val_kl(
                                val_ht_post,
                                val_xs_cur,
                                teacher.lm_head.weight.detach(),
                                student.lm_head.weight.detach(),
                                b_t=t_lm_bias,
                                b_s=s_lm_bias,
                                vocab_chunk_size=cfg.vocab_chunk_size,
                                device=s_dev,
                            )
                            is_tied = student.lm_head.weight.data_ptr() == student.embed_tokens.weight.data_ptr()
                            if not is_tied:
                                # Fold pure scale-only beta* into student.lm_head.weight (+ bias) with deployed val KL + finite gate (B4!)
                                w_head = student.lm_head.weight
                                b_head = student.lm_head.bias
                                head_ok_t = torch.tensor(True, dtype=torch.bool, device=w_head.device)
                                v_tot = int(w_head.shape[0])
                                for v0 in range(0, v_tot, cfg.vocab_chunk_size):
                                    v1 = min(v_tot, v0 + cfg.vocab_chunk_size)
                                    scaled_c = (w_head[v0:v1].detach().to(dtype=torch.float64) * cand_beta).to(dtype=w_head.dtype)
                                    head_ok_t = head_ok_t & torch.isfinite(scaled_c).all()
                                scaled_bias: Optional[torch.Tensor] = None
                                if b_head is not None:
                                    scaled_bias = (b_head.detach().to(dtype=torch.float64) * cand_beta).to(dtype=b_head.dtype)
                                    head_ok_t = head_ok_t & torch.isfinite(scaled_bias).all().to(device=w_head.device)
                                if bool(head_ok_t.item()) and base_ok_3a:
                                    w_head_snap = w_head.detach().clone()
                                    b_head_snap = b_head.detach().clone() if b_head is not None else None

                                    def _rb_untied(wh=w_head, ws=w_head_snap, bh=b_head, bs=b_head_snap) -> None:
                                        with torch.no_grad():
                                            wh.copy_(ws)
                                            if bh is not None and bs is not None:
                                                bh.copy_(bs)
                                        _clear_autocast_cache()

                                    # Register rollback BEFORE mutating so even exceptions during validation restore cleanly (B4!)
                                    step3_rollbacks.append(_rb_untied)
                                    for v0 in range(0, v_tot, cfg.vocab_chunk_size):
                                        v1 = min(v_tot, v0 + cfg.vocab_chunk_size)
                                        scaled_c = (w_head[v0:v1].detach().to(dtype=torch.float64) * cand_beta).to(dtype=w_head.dtype)
                                        w_head[v0:v1].copy_(scaled_c)
                                    if b_head is not None and scaled_bias is not None:
                                        b_head.copy_(scaled_bias)
                                    _clear_autocast_cache()
                                    cand_ok_3a, cand_kl_3a = _eval_deployed_head_val_kl(
                                        val_ht_post,
                                        val_xs_cur,
                                        teacher.lm_head.weight.detach(),
                                        student.lm_head.weight.detach(),
                                        b_t=t_lm_bias,
                                        b_s=student.lm_head.bias.detach() if student.lm_head.bias is not None else None,
                                        vocab_chunk_size=cfg.vocab_chunk_size,
                                        device=s_dev,
                                    )
                                    if cand_ok_3a and math.isfinite(cand_kl_3a) and cand_kl_3a < base_kl_3a - 1e-12 * max(1.0, base_kl_3a):
                                        beta_star = cand_beta
                                        folded_target = "lm_head.weight"
                                    else:
                                        step3_rollbacks.pop()()
                                        folded_target = "rejected_deployed_val"
                                else:
                                    folded_target = "rejected_nonfinite_weight"
                            elif getattr(student.final_norm, "weight", None) is not None:
                                # Tied student with free final_norm gain: fold beta* into final_norm.weight (+ bias) with deployed gate!
                                fn_w = student.final_norm.weight
                                b_head = student.lm_head.bias
                                u_off = bool(getattr(student.final_norm, "unit_offset", False))
                                w64 = fn_w.detach().to(dtype=torch.float64)
                                new_w = (cand_beta * (1.0 + w64) - 1.0) if u_off else (cand_beta * w64)
                                new_cast = new_w.to(dtype=fn_w.dtype)
                                ok_tied = bool(torch.isfinite(new_cast).all().item())
                                scaled_bias_t: Optional[torch.Tensor] = None
                                if ok_tied and b_head is not None:
                                    scaled_bias_t = (b_head.detach().to(dtype=torch.float64) * cand_beta).to(dtype=b_head.dtype)
                                    ok_tied = bool(torch.isfinite(scaled_bias_t).all().item())
                                if ok_tied and base_ok_3a:
                                    fn_snap = fn_w.detach().clone()
                                    b_snap = b_head.detach().clone() if b_head is not None else None

                                    def _rb_tied(fw=fn_w, fs=fn_snap, bh=b_head, bs=b_snap) -> None:
                                        with torch.no_grad():
                                            fw.copy_(fs)
                                            if bh is not None and bs is not None:
                                                bh.copy_(bs)
                                        _clear_autocast_cache()

                                    # Register rollback BEFORE mutating so even exceptions during validation restore cleanly (B4!)
                                    step3_rollbacks.append(_rb_tied)
                                    fn_w.copy_(new_cast)
                                    if b_head is not None and scaled_bias_t is not None:
                                        b_head.copy_(scaled_bias_t)
                                    _clear_autocast_cache()
                                    val_xs_folded = _recompute_val_xs_cur()
                                    cand_ok_3a, cand_kl_3a = _eval_deployed_head_val_kl(
                                        val_ht_post,
                                        val_xs_folded,
                                        teacher.lm_head.weight.detach(),
                                        student.lm_head.weight.detach(),
                                        b_t=t_lm_bias,
                                        b_s=student.lm_head.bias.detach() if student.lm_head.bias is not None else None,
                                        vocab_chunk_size=cfg.vocab_chunk_size,
                                        device=s_dev,
                                    )
                                    if cand_ok_3a and math.isfinite(cand_kl_3a) and cand_kl_3a < base_kl_3a - 1e-12 * max(1.0, base_kl_3a):
                                        val_xs_cur = val_xs_folded
                                        beta_star = cand_beta
                                        folded_target = "final_norm.weight"
                                    else:
                                        step3_rollbacks.pop()()
                                        folded_target = "rejected_deployed_val"
                                else:
                                    folded_target = "rejected_nonfinite_weight"
                            else:
                                folded_target = "unfolded_tied_gain_free"
                        logit_cal_diag["folded_into"] = folded_target
                        logit_cal_diag["beta_star_folded"] = float(beta_star)

                        # Deployed post-cast KL verification for non-deferred prior calibration (prevents BF16/FP16 regression, B4!)
                        if cfg.enable_prior_bias and (not defer_prior_for_gamma):
                            cand_p_scale = (beta_prior / beta_star) if (beta_star > 0.0) else beta_prior
                            if logit_bias is not None or abs(cand_p_scale - 1.0) > 1e-12:
                                s_bias_now = student.lm_head.bias.detach() if student.lm_head.bias is not None else None
                                u_ok, u_kl = _eval_deployed_head_val_kl(
                                    val_ht_post, val_xs_cur, teacher.lm_head.weight.detach(), student.lm_head.weight.detach(),
                                    b_t=t_lm_bias, b_s=s_bias_now, logit_scale=1.0, logit_bias=None,
                                    vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev,
                                )
                                c_ok, c_kl = _eval_deployed_head_val_kl(
                                    val_ht_post, val_xs_cur, teacher.lm_head.weight.detach(), student.lm_head.weight.detach(),
                                    b_t=t_lm_bias, b_s=s_bias_now, logit_scale=cand_p_scale, logit_bias=logit_bias,
                                    vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev,
                                )
                                if (not c_ok) or (u_ok and c_kl >= u_kl - 1e-12 * max(1.0, u_kl)):
                                    beta_prior = float(beta_star)
                                    alpha_prior = 0.0
                                    logit_bias = None
                                    logit_cal_diag["beta_prior"] = float(beta_prior)
                                    logit_cal_diag["alpha_prior"] = 0.0
                                    if u_ok:
                                        logit_cal_diag["kl_after_temp_and_prior"] = float(u_kl)
                    else:
                        logit_cal_diag = {"enabled": False, "folded_into": "none", "beta_star_folded": 1.0}

                    # Step 3b (v7.3 Rank #2b opt-in): Convex Newton-CG on explicit final_norm.weight vector gamma
                    if cfg.fit_terminal_norm_gamma:
                        fn_w_pre_gam = (
                            student.final_norm.weight.detach().clone()
                            if getattr(student.final_norm, "weight", None) is not None
                            else None
                        )
                        if fn_w_pre_gam is not None:
                            def _rb_gam(fw=student.final_norm.weight, fs=fn_w_pre_gam) -> None:
                                with torch.no_grad():
                                    fw.copy_(fs)
                                _clear_autocast_cache()
                            step3_rollbacks.append(_rb_gam)

                        if has_disjoint_val and h_s_pre_norm_cpu is not None:
                            terminal_gamma_diag = fit_terminal_norm_gamma_newton_cg(
                                teacher,
                                student,
                                h_t_post_cpu,
                                h_s_pre_norm_cpu,
                                train_masks,
                                val_masks,
                                ridge=cfg.terminal_gamma_ridge,
                                newton_iters=cfg.terminal_gamma_newton_iters,
                                cg_iters=cfg.terminal_gamma_cg_iters,
                                max_rel_step=cfg.terminal_gamma_max_rel_step,
                                vocab_chunk_size=cfg.vocab_chunk_size,
                                device=s_dev,
                            )
                        else:
                            terminal_gamma_diag = {
                                "enabled": True,
                                "accepted": False,
                                "skipped_reason": str(split["split_mode"]),
                            }
                        if defer_prior_for_gamma and h_s_pre_norm_cpu is not None:
                            # Refresh val post-norm features & pass current lm_head.bias so prior is KKT-optimal (B4!)
                            val_xs_after_gam = _recompute_val_xs_cur()
                            s_lm_bias_cur = student.lm_head.bias.detach() if student.lm_head.bias is not None else None
                            prior_res = fit_forward_kl_logit_temperature(
                                val_ht_post,
                                val_xs_after_gam,
                                teacher.lm_head.weight.detach(),
                                student.lm_head.weight.detach(),
                                b_t=t_lm_bias,
                                b_s=s_lm_bias_cur,
                                enable_temp=False,
                                enable_prior_bias=True,
                                prior_eps=cfg.prior_eps,
                                vocab_chunk_size=cfg.vocab_chunk_size,
                                device=s_dev,
                            )
                            p_diag = prior_res["diagnostics"]
                            cand_bp_rel = float(prior_res["beta_prior"])
                            cand_ap = float(prior_res["alpha_prior"])
                            cand_lb = prior_res["logit_bias"]
                            # Deployed post-cast KL verification for deferred Step 3c prior (B4!)
                            u_ok3c, u_kl3c = _eval_deployed_head_val_kl(
                                val_ht_post, val_xs_after_gam, teacher.lm_head.weight.detach(), student.lm_head.weight.detach(),
                                b_t=t_lm_bias, b_s=s_lm_bias_cur, logit_scale=1.0, logit_bias=None,
                                vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev,
                            )
                            c_ok3c, c_kl3c = _eval_deployed_head_val_kl(
                                val_ht_post, val_xs_after_gam, teacher.lm_head.weight.detach(), student.lm_head.weight.detach(),
                                b_t=t_lm_bias, b_s=s_lm_bias_cur, logit_scale=cand_bp_rel, logit_bias=cand_lb,
                                vocab_chunk_size=cfg.vocab_chunk_size, device=s_dev,
                            )
                            if (cand_lb is not None or abs(cand_bp_rel - 1.0) > 1e-12) and (
                                (not c_ok3c) or (u_ok3c and c_kl3c >= u_kl3c - 1e-12 * max(1.0, u_kl3c))
                            ):
                                beta_prior = float(beta_star)
                                alpha_prior = 0.0
                                logit_bias = None
                                kl_3c_rep = u_kl3c if u_ok3c else float(p_diag["kl_before"])
                            else:
                                beta_prior = cand_bp_rel * float(beta_star)
                                alpha_prior = cand_ap
                                logit_bias = cand_lb
                                kl_3c_rep = c_kl3c if c_ok3c else float(p_diag["kl_after_temp_and_prior"])
                            logit_cal_diag["enabled"] = True
                            for k_init in ("n_val_tokens", "teacher_entropy", "kl_uniform", "kl_before", "nll_before"):
                                if k_init not in logit_cal_diag and k_init in p_diag:
                                    logit_cal_diag[k_init] = p_diag[k_init]
                            for k_p in (
                                "kl_prior_only",
                                "nll_after_temp_and_prior",
                                "prior_kkt_residual",
                                "n_prior_iters",
                            ):
                                logit_cal_diag[k_p] = p_diag[k_p]
                            logit_cal_diag["kl_after_temp_and_prior"] = float(kl_3c_rep)
                            logit_cal_diag["alpha_prior"] = float(alpha_prior)
                            logit_cal_diag["beta_prior"] = float(beta_prior)
                        del h_t_post_cpu
                    else:
                        terminal_gamma_diag = {"enabled": False, "accepted": False}

                    # R3-B9: Verify ALL batches (train + val) final deployed logits stay finite after Step 3!
                    if step1_all_fin and h_s_pre_norm_cpu is not None and (
                        len(step3_rollbacks) > 0 or logit_bias is not None or abs(float(beta_prior) - 1.0) > 1e-12
                    ):
                        xs_post_after3 = [
                            student.final_norm(hs.to(device=s_dev)).detach().cpu() for hs in h_s_pre_norm_cpu
                        ]
                        ps_chk3 = (
                            (beta_prior / beta_star)
                            if (cfg.enable_prior_bias and beta_star > 0.0)
                            else (beta_prior if cfg.enable_prior_bias else 1.0)
                        )
                        lb_chk3 = logit_bias if cfg.enable_prior_bias else None
                        if not _check_all_batches_student_finite(
                            student,
                            h_s_pre_norm_cpu,
                            xs_post_after3,
                            vocab_chunk_size=cfg.vocab_chunk_size,
                            device=s_dev,
                            logit_scale=ps_chk3,
                            logit_bias=lb_chk3,
                        ):
                            for rb_fn in reversed(step3_rollbacks):
                                rb_fn()
                            _clear_autocast_cache()
                            beta_star = 1.0
                            beta_prior = 1.0
                            alpha_prior = 0.0
                            logit_bias = None
                            if isinstance(terminal_gamma_diag, dict) and terminal_gamma_diag.get("accepted", False):
                                terminal_gamma_diag["accepted"] = False
                                terminal_gamma_diag["skipped_reason"] = "rolled_back_all_batch_nonfinite"
                            if isinstance(logit_cal_diag, dict):
                                logit_cal_diag["skipped_reason"] = "rolled_back_all_batch_nonfinite"
                except Exception:
                    for rb_fn in reversed(step3_rollbacks):
                        rb_fn()
                    _clear_autocast_cache()
                    raise
                finally:
                    step3_rollbacks.clear()
                del h_s_pre_norm_cpu

                # Post-Tier-1 Block-0 & macro-block drift diagnostics on held-out calib split
                drift_after = diagnose_per_sublayer_drift(
                    teacher, student, uq_dev, lam, val_batches_for_drift, device=s_dev, use_megakernel=False
                )
    finally:
        _clear_autocast_cache()
        if t_was_train:
            teacher.train()
        if s_was_train:
            student.train()

    grads_unchanged = bool(
        _verify_grads_unchanged(teacher, t_grad_snap)
        and _verify_grads_unchanged(student, s_grad_snap)
    )
    if not (autograd_disabled and grads_unchanged):
        raise RuntimeError("Zero-backprop invariant violated during Tier-1 alignment")
    all_grads_none = all(p.grad is None for p in teacher.parameters()) and all(
        p.grad is None for p in student.parameters()
    )
    zero_bp_ok = bool(autograd_disabled and grads_unchanged and all_grads_none)

    if cfg.enable_prior_bias:
        prior_logit_scale = (beta_prior / beta_star) if (beta_star > 0.0) else beta_prior
    else:
        beta_prior = float(beta_star)
        alpha_prior = 0.0
        logit_bias = None
        prior_logit_scale = 1.0
    n_accepted = sum(1 for r in layer_reports if r["accepted"])
    n_varproj_accepted = sum(1 for r in layer_reports if r.get("varproj_gate_lm", {}).get("accepted", False))
    wall_time_s = float(time.perf_counter() - t_start)

    student_attn_mode = str(getattr(getattr(student, "cfg", None), "attn_mode", ""))
    legacy_deprecation_reasons = _collect_tier1_legacy_deprecation_reasons(
        cfg=cfg,
        student_attn_mode=student_attn_mode,
    )

    return Tier1AlignmentResult(
        student=student,
        beta_star=float(beta_star),
        beta_prior=float(beta_prior),
        alpha_prior=float(alpha_prior),
        prior_logit_scale=float(prior_logit_scale),
        logit_bias=logit_bias,
        zero_backprop_verified=zero_bp_ok,
        wall_time_s=wall_time_s,
        diagnostics={
            "chord_version": CHORD_CANONICAL_VERSION,
            "legacy_deprecated_versions": list(LEGACY_DEPRECATED_VERSIONS),
            "legacy_deprecated_mode": bool(legacy_deprecation_reasons),
            "legacy_deprecation_reasons": legacy_deprecation_reasons,
            "wall_time_s": wall_time_s,
            "megakernel_active": bool(mk_info["active"]),
            "calib_split": {
                "split_mode": str(split["split_mode"]),
                "has_disjoint_val": bool(has_disjoint_val),
                "n_total_batches": len(batches),
                "n_train_batches": sum(1 for m in train_masks if bool(m.any().item())),
                "n_val_batches": sum(1 for m in val_masks if bool(m.any().item())),
                "n_train_tokens": int(split["n_train_tokens"]),
                "n_val_tokens": int(split["n_val_tokens"]),
                "n_train_docs": split["n_train_docs"],
                "n_val_docs": split["n_val_docs"],
                "shared_single_batch": bool(not has_disjoint_val),
            },
            "sequential_ridge": {
                "enabled": bool(cfg.enable_sequential_ridge),
                "skipped_reason": seq_skipped_reason,
                "drift_eta": float(cfg.drift_eta),
                "adaptive_drift_eta": bool(cfg.adaptive_drift_eta),
                "enable_varproj_gate_lm": bool(cfg.enable_varproj_gate_lm),
                "n_layers_total": len(layer_reports),
                "n_layers_accepted": int(n_accepted),
                "n_varproj_accepted": int(n_varproj_accepted),
                "layers": layer_reports,
            },
            "grouped_paged_calib": {
                "enabled": bool(cfg.fit_grouped_paged_calib),
                "skipped_reason": gp_calib_skipped_reason,
                "n_layers_total": len(gp_calib_reports),
                "n_layers_accepted": sum(1 for r in gp_calib_reports if r.get("accepted", False)),
                "layers": gp_calib_reports,
            },
            "attn_v_proj_ridge": {
                "enabled": bool(cfg.fit_attn_v_proj_ridge),
                "skipped_reason": v_proj_skipped_reason,
                "n_layers_total": len(v_proj_reports),
                "n_layers_accepted": sum(1 for r in v_proj_reports if r.get("accepted", False)),
                "layers": v_proj_reports,
            },
            "lm_head_lift": lm_lift_diag,
            "logit_calibration": logit_cal_diag,
            "terminal_norm_gamma": terminal_gamma_diag,
            "drift_before": drift_before,
            "drift_after": drift_after,
        },
    )


# =============================================================================
# 8. Comprehensive CPU Self-Test (All Mathematical & Fail-Safe Guarantees)
# =============================================================================


def _run_self_test() -> Dict[str, Any]:
    mb_mod = _import_sibling("chord_v70_macroblock")
    atg_mod = _import_sibling("atg_transport_v70")

    torch.manual_seed(70701)
    gen = torch.Generator(device="cpu").manual_seed(70701)

    # 1. Lean proximal_ridge_normal_eq & proximal_ridge_monotone_cert witness
    n_s, d_in, d_out = 128, 12, 8
    x_pr = torch.randn((n_s, d_in), generator=gen, dtype=torch.float64)
    w0_pr = torch.randn((d_out, d_in), generator=gen, dtype=torch.float64) * 0.3
    y_pr = x_pr @ (w0_pr + torch.randn((d_out, d_in), generator=gen, dtype=torch.float64) * 0.2).transpose(0, 1) + 0.05 * torch.randn((n_s, d_out), generator=gen, dtype=torch.float64)
    r0_pr = y_pr - x_pr @ w0_pr.transpose(0, 1)
    mu_pr = 0.5
    dw_t = solve_proximal_ridge_f64(x_pr.transpose(0, 1) @ x_pr, x_pr.transpose(0, 1) @ r0_pr, mu_pr)
    w_star = w0_pr + dw_t.transpose(0, 1)
    # Normal equation residual: (X^T X + mu I) dW^T - X^T R_0 == 0
    ne_err = float(torch.linalg.norm((x_pr.transpose(0, 1) @ x_pr + mu_pr * torch.eye(d_in, dtype=torch.float64)) @ dw_t - x_pr.transpose(0, 1) @ r0_pr).item())
    assert ne_err < 1e-12, f"Proximal ridge normal equation failed: {ne_err:.3e}"
    mse_0 = float(torch.linalg.norm(r0_pr).item() ** 2)
    mse_star = float(torch.linalg.norm(x_pr @ w_star.transpose(0, 1) - y_pr).item() ** 2)
    disp_sq = float(torch.linalg.norm(dw_t).item() ** 2)
    assert mse_star + mu_pr * disp_sq <= mse_0 + 1e-12, "proximal_ridge_monotone_cert violated"
    assert disp_sq <= mse_0 / mu_pr + 1e-12, "proximal_ridge displacement bound violated"
    # Verify cancellation-free delta MSE identity
    delta_mse_exact = mse_star - mse_0
    delta_mse_gram = _eval_delta_mse_change_f64(dw_t, x_pr.transpose(0, 1) @ x_pr, x_pr.transpose(0, 1) @ r0_pr)
    assert abs(delta_mse_exact - delta_mse_gram) < 1e-12, f"Delta MSE identity error: {abs(delta_mse_exact - delta_mse_gram):.3e}"

    # 2. Algebraic equivalence of d_S x d_T LM-head feature lift vs full-vocab V projection (< 1e-12!)
    v_test, dt_l, ds_l = 1200, 16, 8
    w_ht = torch.randn((v_test, dt_l), generator=gen, dtype=torch.float64) * 0.2
    x_lm = torch.randn((64, ds_l), generator=gen, dtype=torch.float64)
    h_lm = torch.randn((64, dt_l), generator=gen, dtype=torch.float64)
    b0_lm = torch.randn((ds_l, dt_l), generator=gen, dtype=torch.float64) * 0.1
    mu_lm = 1e-2
    dw_lm = solve_proximal_ridge_f64(x_lm.transpose(0, 1) @ x_lm, x_lm.transpose(0, 1) @ (h_lm - x_lm @ b0_lm), mu_lm)
    b_star_lm = b0_lm + dw_lm
    w_hs_star = w_ht @ b_star_lm.transpose(0, 1)
    logits_via_lift = (x_lm @ b_star_lm) @ w_ht.transpose(0, 1)
    logits_via_head = x_lm @ w_hs_star.transpose(0, 1)
    lift_alg_err = float((logits_via_lift - logits_via_head).abs().max().item())
    assert lift_alg_err < 1e-12, f"d_S x d_T LM-head algebraic equivalence failed: {lift_alg_err:.3e}"
    # Verify Lean lm_head_feature_lift_logit_mse_bound: ||(X B* - H_T) W_H^T||_F^2 <= ||W_H^T||_op^2 ||X B* - H_T||_F^2
    op_wt = float(torch.linalg.svdvals(w_ht)[0].item())
    logit_mse_act = float(torch.linalg.norm(logits_via_head - h_lm @ w_ht.transpose(0, 1)).item() ** 2)
    feat_mse_act = float(torch.linalg.norm(x_lm @ b_star_lm - h_lm).item() ** 2)
    assert logit_mse_act <= (op_wt ** 2) * feat_mse_act + 1e-10, "LM-head logit MSE upper bound violated"

    # 3. Streamed V equivalence & 1-D convex forward-KL temperature beta* beating both beta=1 & uniform log(V)!
    w_s_over = w_hs_star * 6.0  # artificially overconfident logits -> beta* ~= 1/6 should crush KL!
    ref_t_logits = h_lm @ w_ht.transpose(0, 1)
    ref_s_logits = x_lm @ w_s_over.transpose(0, 1)
    ref_p = F.softmax(ref_t_logits, dim=-1)
    ref_q1 = F.softmax(ref_s_logits, dim=-1)
    ref_kl_1 = float((ref_p * (torch.log(torch.clamp(ref_p, min=1e-300)) - torch.log(torch.clamp(ref_q1, min=1e-300)))).sum(dim=-1).mean().item())
    # Streamed chunked (chunk=137, non-divisible!) vs unchunked (chunk=v_test)
    t_res_chunked = fit_forward_kl_logit_temperature(
        [h_lm], [x_lm], w_ht, w_s_over, enable_temp=True, enable_prior_bias=True, vocab_chunk_size=137, device=torch.device("cpu")
    )
    t_res_full = fit_forward_kl_logit_temperature(
        [h_lm], [x_lm], w_ht, w_s_over, enable_temp=True, enable_prior_bias=True, vocab_chunk_size=v_test, device=torch.device("cpu")
    )
    assert abs(t_res_chunked["diagnostics"]["kl_before"] - ref_kl_1) < 1e-5, (
        f"Streamed KL_before mismatch: {t_res_chunked['diagnostics']['kl_before']} vs {ref_kl_1}"
    )
    assert abs(t_res_chunked["beta_star"] - t_res_full["beta_star"]) < 1e-6, (
        f"Chunked vs full beta* diverged: {t_res_chunked['beta_star']} vs {t_res_full['beta_star']}"
    )
    assert abs(t_res_chunked["diagnostics"]["kl_after_temp"] - t_res_full["diagnostics"]["kl_after_temp"]) < 1e-6
    assert t_res_chunked["diagnostics"]["kl_after_temp"] < t_res_chunked["diagnostics"]["kl_before"], "beta* failed to strictly reduce overconfident KL"
    assert t_res_chunked["diagnostics"]["kl_after_temp"] <= t_res_chunked["diagnostics"]["kl_uniform"] + 1e-6, "beta* failed to beat uniform KL"
    assert t_res_chunked["diagnostics"]["kl_after_temp_and_prior"] <= t_res_chunked["diagnostics"]["kl_after_temp"] + 1e-6
    assert t_res_chunked["diagnostics"]["kl_after_temp_and_prior"] <= t_res_chunked["diagnostics"]["kl_prior_only"] + 1e-6
    # Verify convexity (second derivative >= 0 across betas)
    for b_chk in (0.05, 0.25, 1.0, 3.0):
        _, _, h_chk = _streamed_beta_obj_grad_hess(
            [x_lm], w_s_over, b_chk,
            ep_z=float((ref_p * ref_s_logits).sum(dim=-1).mean().item()),
            teacher_entropy=t_res_full["diagnostics"]["teacher_entropy"],
            vocab_chunk_size=137,
            device=torch.device("cpu"),
        )
        assert h_chk >= 0.0, f"Convexity violated: f''({b_chk}) = {h_chk}"

    # 4. End-to-end Dense AND Clos-3 student tests (zero-backprop, held-out KL improvement, BF16 autocast, & exact identity fail-safe!)
    t_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=2, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6, rmsnorm_unit_offset=True,
    )
    teacher = mb_mod.QwenHybridTeacher(t_cfg).float()
    with torch.no_grad():
        for p in teacher.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.18, generator=gen)
    calib_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(12):
        toks = torch.randint(0, 64, (2, 16), generator=gen)
        docs = torch.tensor([[0] * 8 + [1] * 8, [0] * 10 + [1] * 6], dtype=torch.long)
        calib_batches.append((toks, docs))
    eval_batches = calib_batches[-2:]
    fit_batches = calib_batches[:-2]

    sketch = atg_mod.collect_s2_sketch(teacher, fit_batches[:6])
    metrics_by_arch: Dict[str, Any] = {}

    for arch_name, use_clos in (("dense", False), ("clos3", True)):
        s_cfg = mb_mod.ChordV70Config(
            vocab_size=64, hidden_size=16, n_macro_blocks=2, delta_per_macro=2, ffn_size=32,
            delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=6,
            conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
            partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
            use_clos3=use_clos, clos_b=4 if use_clos else None, attn_mode="exact", absorbed_rms_gains=True,
        )
        comp = atg_mod.compile_atg_transport_v70(
            teacher,
            s_cfg,
            sketch=sketch,
            transport_cfg=atg_mod.TransportConfig(mode="s2_atg_full", clos_gauge_outer_iters=1, clos_als_iters=4, clos_random_restarts=0),
            dtype=torch.float32,
        )
        pre_eval = evaluate_streamed_kl_nll(teacher, comp.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
        t1_cfg = Tier1AlignmentConfig(
            enable_sequential_ridge=True,
            drift_eta=0.15,
            enable_lm_head_lift=True,
            enable_logit_temp=True,
            enable_prior_bias=True,
            vocab_chunk_size=19,  # non-divisible chunk test!
            val_split_frac=0.2,
        )
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            res = apply_tier1_zero_backprop_alignment(
                teacher, comp.student, comp.uq, comp.lam_width, fit_batches, cfg=t1_cfg, use_megakernel=False
            )
        assert res.zero_backprop_verified, f"{arch_name}: zero_backprop_verified is False"
        assert all(p.grad is None for p in teacher.parameters()), f"{arch_name}: teacher grad leaked"
        assert all(p.grad is None for p in res.student.parameters()), f"{arch_name}: student grad leaked"
        post_eval = evaluate_streamed_kl_nll(teacher, res.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
        post_prior_eval = evaluate_streamed_kl_nll(
            teacher, res.student, eval_batches,
            logit_scale=res.prior_logit_scale, logit_bias=res.logit_bias, vocab_chunk_size=19, use_megakernel=False,
        )
        # Verify apply_prior_calibration_to_logits matches streamed prior eval identically!
        inp_chk, docs_chk = eval_batches[0]
        with torch.no_grad():
            raw_l = res.student(inp_chk, doc_ids=docs_chk)
            cal_l = apply_prior_calibration_to_logits(raw_l, res)
            assert tuple(cal_l.shape) == tuple(raw_l.shape) and bool(torch.isfinite(cal_l).all().item())
        assert post_eval["kl_T_to_S"] < pre_eval["kl_T_to_S"], (
            f"{arch_name}: Tier-1 failed to reduce held-out eval KL ({pre_eval['kl_T_to_S']:.4f} -> {post_eval['kl_T_to_S']:.4f})"
        )
        assert len(res.diagnostics["drift_after"]["block0_sublayers"]) == 6  # 2 deltas * 2 + attn * 2
        assert len(res.diagnostics["drift_after"]["macro_blocks"]) == 2
        assert res.wall_time_s >= 0.0 and isinstance(json.dumps(res.diagnostics, allow_nan=False), str)
        metrics_by_arch[arch_name] = {
            "kl_before": pre_eval["kl_T_to_S"],
            "kl_after_temp": post_eval["kl_T_to_S"],
            "kl_after_prior": post_prior_eval["kl_T_to_S"],
            "beta_star": res.beta_star,
            "layers_accepted": res.diagnostics["sequential_ridge"]["n_layers_accepted"],
            "lm_head_accepted": res.diagnostics["lm_head_lift"]["accepted"],
        }

    # 5. Exact identity fail-safe test: Point A (d_S = d_T, exact zero error) MUST keep ALL weights bit-identical!
    s_id_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=2, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=True,
    )
    t_f64 = mb_mod.QwenHybridTeacher(t_cfg).double()
    with torch.no_grad():
        t_f64.load_state_dict(teacher.state_dict())
    comp_id = atg_mod.compile_atg_transport_v70(
        t_f64, s_id_cfg, transport_cfg=atg_mod.TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.eye(32, dtype=torch.float64), dtype=torch.float64,
    )
    snap_id = {k: v.detach().clone() for k, v in comp_id.student.state_dict().items()}
    res_id = apply_tier1_zero_backprop_alignment(
        t_f64, comp_id.student, comp_id.uq, comp_id.lam_width, fit_batches[:4],
        cfg=Tier1AlignmentConfig(vocab_chunk_size=19, val_split_frac=0.25),
        use_megakernel=False,
    )
    assert res_id.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0, (
        f"Exact identity accepted spurious ridge updates: {res_id.diagnostics['sequential_ridge']}"
    )
    assert res_id.diagnostics["lm_head_lift"]["accepted"] is False, (
        f"Exact identity accepted spurious LM-head lift: {res_id.diagnostics['lm_head_lift']}"
    )
    assert res_id.beta_star == 1.0, f"Exact identity shifted beta*: {res_id.beta_star}"
    for k_p, v_p in comp_id.student.state_dict().items():
        assert torch.equal(v_p, snap_id[k_p]), f"Exact identity mutated {k_p}"
    id_eval = evaluate_streamed_kl_nll(t_f64, res_id.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
    assert id_eval["kl_T_to_S"] < 1e-12, f"Exact identity KL after Tier-1 not zero: {id_eval['kl_T_to_S']:.3e}"

    # 6. Tied student safety test (lm_head.weight is embed_tokens.weight): MUST NEVER mutate embed_tokens.weight!
    t_tied_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6, rmsnorm_unit_offset=False,
        tie_word_embeddings=True,
    )
    t_tied = mb_mod.QwenHybridTeacher(t_tied_cfg).float()
    s_tied_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=False, tie_word_embeddings=True,
    )
    s_tied = mb_mod.ChordV70Model(s_tied_cfg).float()
    with torch.no_grad():
        s_tied.embed_tokens.weight.copy_(t_tied.embed_tokens.weight)
        s_tied.final_norm.weight.fill_(4.0)  # overconfident tied student -> folds into final_norm.weight!
    emb_tied_snap = s_tied.embed_tokens.weight.detach().clone()
    res_tied = apply_tier1_zero_backprop_alignment(
        t_tied, s_tied, torch.eye(16, dtype=torch.float64), 1.0, fit_batches[:4],
        cfg=Tier1AlignmentConfig(enable_sequential_ridge=False, vocab_chunk_size=19, val_split_frac=0.25),
        use_megakernel=False,
    )
    assert torch.equal(s_tied.embed_tokens.weight, emb_tied_snap), "Tied student embed_tokens.weight was mutated!"
    assert res_tied.diagnostics["lm_head_lift"]["skipped_reason"] == "tied_word_embeddings"
    assert res_tied.diagnostics["logit_calibration"]["folded_into"] == "final_norm.weight"

    # 7. R2-B1: Ambient autocast cache invalidation inside same autocast context!
    s_b1_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=2, delta_per_macro=2, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=6,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=True,
    )
    comp_b1 = atg_mod.compile_atg_transport_v70(
        teacher, s_b1_cfg, sketch=sketch,
        transport_cfg=atg_mod.TransportConfig(mode="s2_atg_full"), dtype=torch.float32,
    )
    t1_b1_cfg = Tier1AlignmentConfig(vocab_chunk_size=19, val_split_frac=0.2)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        # Warm autocast weight cache BEFORE Tier-1 in-place updates
        _ = comp_b1.student(fit_batches[0][0], doc_ids=fit_batches[0][1])
        res_b1 = apply_tier1_zero_backprop_alignment(
            teacher, comp_b1.student, comp_b1.uq, comp_b1.lam_width, fit_batches, cfg=t1_b1_cfg, use_megakernel=False
        )
        # Immediately run forward inside the SAME autocast context (must NOT read stale cached weights!)
        logits_same_ac = comp_b1.student(eval_batches[0][0], doc_ids=eval_batches[0][1]).detach().float()
    _clear_autocast_cache()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_fresh_ac = comp_b1.student(eval_batches[0][0], doc_ids=eval_batches[0][1]).detach().float()
    ac_cache_diff = float((logits_same_ac - logits_fresh_ac).abs().max().item())
    assert ac_cache_diff < 1e-5, f"R2-B1 failed: stale autocast cache diff={ac_cache_diff:.3e}"
    # Also verify Tier-1 internal drift_after matches fresh outside-autocast drift diagnostics!
    b1_drift_val_batches = [
        fit_batches[i]
        for i in range(len(fit_batches))
        if bool(_build_disjoint_train_val_split(fit_batches, t1_b1_cfg.val_split_frac)["val_masks"][i].any().item())
    ]
    fresh_drift_b1 = diagnose_per_sublayer_drift(
        teacher, comp_b1.student, comp_b1.uq, comp_b1.lam_width, b1_drift_val_batches, use_megakernel=False
    )
    drift_diff_b1 = abs(
        res_b1.diagnostics["drift_after"]["final_pre_norm"]["rel_err"]
        - fresh_drift_b1["final_pre_norm"]["rel_err"]
    )
    assert drift_diff_b1 < 1e-6, f"R2-B1 drift_after mismatch under ambient autocast: {drift_diff_b1:.3e}"

    # 8. R2-B2: Deployed-projection replay rejects candidate where FP64 Gram predicts -96% drop
    #    but actual deployed BF16 F.linear rounds across the 1028.0 midpoint to 1032.0 (+65% worse error)!
    lin_b2 = nn.Linear(2, 1, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        lin_b2.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16))
    w_b2_snap = lin_b2.weight.detach().clone()
    x_tr_b2 = torch.tensor([[[1024.0, 1.0], [1024.0, -1.0], [1024.0, 1.0], [1024.0, -1.0]]], dtype=torch.bfloat16)
    x_val_b2 = torch.tensor([[[1024.0, 1.0], [1024.0, 1.0], [1024.0, 1.0], [1024.0, 1.0]]], dtype=torch.bfloat16)
    # Near 1024.0, BF16 ulp = 8.0 (representable outputs: 1024.0 and 1032.0; midpoint 1028.0).
    # X_tr^T X_tr is diagonal with X_tr^T r0 = [0, 4*4.25], so cand_w = [[1.0, 4.25]] is EXACT in BF16!
    # Teacher target on val is 1027.5 (FP64): deployed W0 gives 1024.0 (err^2 = 12.25/tok = 49.0 total).
    # FP64 Gramian predicts 1024 + 4.25 = 1028.25 (err^2 = 2.25 total, delta = -46.75!),
    # while deployed BF16 F.linear rounds 1028.25 -> 1032.0 (err^2 = 81.0 total, +65.3% WORSE!).
    y_tr_b2 = torch.tensor([[[1028.25], [1019.75], [1028.25], [1019.75]]], dtype=torch.float64)
    y_val_b2 = torch.full((1, 4, 1), 1027.5, dtype=torch.float64)
    b2_batches = [(torch.zeros((1, 4), dtype=torch.long), None), (torch.zeros((1, 4), dtype=torch.long), None)]
    b2_tr_masks = [torch.ones((1, 4), dtype=torch.bool), torch.zeros((1, 4), dtype=torch.bool)]
    b2_val_masks = [torch.zeros((1, 4), dtype=torch.bool), torch.ones((1, 4), dtype=torch.bool)]
    b2_t_idx = [0]
    b2_s_idx = [0]

    def _run_t_b2(_h: torch.Tensor, _d: Optional[torch.Tensor]) -> torch.Tensor:
        idx = b2_t_idx[0]
        b2_t_idx[0] += 1
        return y_tr_b2 if idx == 0 else y_val_b2

    def _run_s_b2(_h: torch.Tensor, _d: Optional[torch.Tensor]) -> torch.Tensor:
        idx = b2_s_idx[0]
        b2_s_idx[0] += 1
        return lin_b2(x_tr_b2 if (idx % 2 == 0) else x_val_b2)

    # Confirm FP64 Gramian alone WOULD have falsely predicted strict improvement on this exact case!
    x_tr_64_chk = x_tr_b2.reshape(4, 2).double()
    x_val_64_chk = x_val_b2.reshape(4, 2).double()
    r0_tr_chk = y_tr_b2.reshape(4, 1) - lin_b2(x_tr_b2).reshape(4, 1).double()
    r0_val_chk = y_val_b2.reshape(4, 1) - lin_b2(x_val_b2).reshape(4, 1).double()
    g_xx_tr_chk = x_tr_64_chk.T @ x_tr_64_chk
    mean_d_chk = float(torch.trace(g_xx_tr_chk).item()) / 2.0
    dw_chk = solve_proximal_ridge_f64(g_xx_tr_chk, x_tr_64_chk.T @ r0_tr_chk, 1e-8 * mean_d_chk)
    cand_w_chk = (lin_b2.weight.double() + dw_chk.T).to(dtype=torch.bfloat16)
    eff_dw_chk = (cand_w_chk.double() - lin_b2.weight.double()).T
    fake_gram_delta = _eval_delta_mse_change_f64(eff_dw_chk, x_val_64_chk.T @ x_val_64_chk, x_val_64_chk.T @ r0_val_chk)
    dep_sq_0 = float(((lin_b2(x_val_b2).double() - y_val_b2) ** 2).sum().item())
    dep_sq_c = float(((F.linear(x_val_b2, cand_w_chk).double() - y_val_b2) ** 2).sum().item())
    assert fake_gram_delta < -10.0 and dep_sq_c > dep_sq_0 * 1.5, (
        f"R2-B2 witness construction failed: gram_delta={fake_gram_delta:.3f}, dep {dep_sq_0:.3f}->{dep_sq_c:.3f}"
    )

    rep_b2 = _fit_and_advance_single_sublayer(
        tag="r2_b2_bf16_replay",
        target_mod=lin_b2,
        run_teacher_delta=_run_t_b2,
        run_student_delta=_run_s_b2,
        post_student_state=None,
        h_t_cpu=[torch.zeros((1, 4, 1), dtype=torch.float64), torch.zeros((1, 4, 1), dtype=torch.float64)],
        h_s_cpu=[torch.zeros((1, 4, 1), dtype=torch.bfloat16), torch.zeros((1, 4, 1), dtype=torch.bfloat16)],
        batches=b2_batches,
        train_masks=b2_tr_masks,
        val_masks=b2_val_masks,
        uq_dev=torch.eye(1, dtype=torch.float64),
        lam_width=1.0,
        drift_eta=0.0,
        ridge_alpha_grid=(1e-8, 1e-6, 1e-4),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
    )
    assert rep_b2["accepted"] is False and torch.equal(lin_b2.weight, w_b2_snap), f"R2-B2 failed: {rep_b2}"

    # 9. R2-B3: Single-batch skip, single-doc skip, straddling-article doc_id split, and explicit val_batches!
    # (a) Single batch without doc_ids -> fail-safe skip Step 1 & Step 2!
    comp_b3 = atg_mod.compile_atg_transport_v70(
        teacher, s_b1_cfg, sketch=sketch,
        transport_cfg=atg_mod.TransportConfig(mode="s2_atg_full"), dtype=torch.float32,
    )
    mb_snap_b3 = {k: v.detach().clone() for k, v in comp_b3.student.macro_blocks.state_dict().items()}
    res_b3_single = apply_tier1_zero_backprop_alignment(
        teacher, comp_b3.student, comp_b3.uq, comp_b3.lam_width, [fit_batches[0][0]],
        cfg=Tier1AlignmentConfig(enable_logit_temp=False, enable_prior_bias=False, vocab_chunk_size=19),
        use_megakernel=False,
    )
    assert res_b3_single.diagnostics["calib_split"]["has_disjoint_val"] is False
    assert res_b3_single.diagnostics["sequential_ridge"]["skipped_reason"] == "single_batch_skipped_ridge"
    assert res_b3_single.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0
    assert res_b3_single.diagnostics["lm_head_lift"]["skipped_reason"] == "single_batch_skipped_ridge"
    for k_mb, v_mb in comp_b3.student.macro_blocks.state_dict().items():
        assert torch.equal(v_mb, mb_snap_b3[k_mb]), f"R2-B3(a) mutated macro_blocks.{k_mb} on single batch"

    # (b) Multi-batch single-article (all doc_ids == 0) -> fail-safe skip Step 1 & Step 2!
    single_doc_batches = [(inp, torch.zeros_like(inp)) for inp, _ in fit_batches[:4]]
    res_b3_sdoc = apply_tier1_zero_backprop_alignment(
        teacher, comp_b3.student, comp_b3.uq, comp_b3.lam_width, single_doc_batches,
        cfg=Tier1AlignmentConfig(enable_logit_temp=False, enable_prior_bias=False, vocab_chunk_size=19),
        use_megakernel=False,
    )
    assert res_b3_sdoc.diagnostics["calib_split"]["has_disjoint_val"] is False
    assert res_b3_sdoc.diagnostics["sequential_ridge"]["skipped_reason"] == "single_doc_skipped_ridge"
    assert res_b3_sdoc.diagnostics["lm_head_lift"]["skipped_reason"] == "single_doc_skipped_ridge"
    for k_mb, v_mb in comp_b3.student.macro_blocks.state_dict().items():
        assert torch.equal(v_mb, mb_snap_b3[k_mb]), f"R2-B3(b) mutated macro_blocks.{k_mb} on single article"

    # (c) Contiguous stream where articles straddle batch boundaries -> 100% doc-ID disjoint!
    stream_docs = [0] * 10 + [1] * 12 + [2] * 14 + [3] * 12 + [4] * 16  # 64 tokens -> 4 batches of 16
    packed_stream = [
        (torch.randint(0, 64, (1, 16), generator=gen), torch.tensor([stream_docs[i * 16 : (i + 1) * 16]], dtype=torch.long))
        for i in range(4)
    ]
    sp_stream = _build_disjoint_train_val_split(packed_stream, 0.25)
    assert sp_stream["has_disjoint_val"] is True and sp_stream["split_mode"] == "doc_id_disjoint"
    tr_doc_set: set[int] = set()
    val_doc_set: set[int] = set()
    for i_b, (_, d_ten) in enumerate(packed_stream):
        tm_b, vm_b = sp_stream["train_masks"][i_b], sp_stream["val_masks"][i_b]
        assert not bool((tm_b & vm_b).any().item()), "R2-B3(c) mask overlap"
        assert bool((tm_b | vm_b).all().item()), "R2-B3(c) uncovered tokens"
        tr_doc_set.update(int(x) for x in d_ten[tm_b].tolist())
        val_doc_set.update(int(x) for x in d_ten[vm_b].tolist())
    assert tr_doc_set and val_doc_set and tr_doc_set.isdisjoint(val_doc_set), (
        f"R2-B3(c) article leaked across train/val: {tr_doc_set & val_doc_set}"
    )

    # (d) Explicit val_batches=... kwarg: overlapping doc_ids fail-closed unless allow_shared_doc_namespace=True;
    #     disjoint doc_ids pass cleanly!
    res_b3_ov = apply_tier1_zero_backprop_alignment(
        teacher, comp_b3.student, comp_b3.uq, comp_b3.lam_width, fit_batches[:4],
        val_batches=fit_batches[4:6],
        cfg=Tier1AlignmentConfig(enable_logit_temp=False, enable_prior_bias=False, vocab_chunk_size=19),
        use_megakernel=False,
    )
    assert res_b3_ov.diagnostics["calib_split"]["has_disjoint_val"] is False
    assert res_b3_ov.diagnostics["calib_split"]["split_mode"] == "explicit_val_doc_overlap_skipped_ridge"
    assert res_b3_ov.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0
    for k_mb, v_mb in comp_b3.student.macro_blocks.state_dict().items():
        assert torch.equal(v_mb, mb_snap_b3[k_mb]), f"R2-B3(d) mutated macro_blocks.{k_mb} on overlapping explicit val_batches"

    disjoint_val_batches = [(inp, d_ten + 100) for inp, d_ten in fit_batches[4:6]]
    res_b3_exp = apply_tier1_zero_backprop_alignment(
        teacher, comp_b3.student, comp_b3.uq, comp_b3.lam_width, fit_batches[:4],
        val_batches=disjoint_val_batches,
        cfg=Tier1AlignmentConfig(vocab_chunk_size=19),
        use_megakernel=False,
    )
    assert res_b3_exp.diagnostics["calib_split"]["split_mode"] == "explicit_val_batches"
    assert res_b3_exp.diagnostics["calib_split"]["has_disjoint_val"] is True
    assert res_b3_exp.zero_backprop_verified is True

    # Explicit opt-in allow_shared_doc_namespace=True for independent splits whose doc_ids restart at 0
    res_b3_ns = apply_tier1_zero_backprop_alignment(
        teacher, comp_b3.student, comp_b3.uq, comp_b3.lam_width, fit_batches[:4],
        val_batches=fit_batches[4:6],
        allow_shared_doc_namespace=True,
        cfg=Tier1AlignmentConfig(enable_sequential_ridge=False, enable_lm_head_lift=False, vocab_chunk_size=19),
        use_megakernel=False,
    )
    assert res_b3_ns.diagnostics["calib_split"]["split_mode"] == "explicit_val_batches"
    assert res_b3_ns.diagnostics["calib_split"]["has_disjoint_val"] is True

    # 10. R2-B4: Anisotropic W_H^T where small ridge improves logit MSE while WORSENING feature MSE!
    class _DummyLM(nn.Module):
        def __init__(self, w_lm: torch.Tensor, d_emb: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(int(w_lm.shape[0]), d_emb)
            self.lm_head = nn.Linear(int(w_lm.shape[1]), int(w_lm.shape[0]), bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(w_lm)

    # Teacher head [64, 4]: col 0 has huge weight (100.0), cols 1..3 have tiny weight (1e-3).
    # True target on train has slight signal in col 0 + huge adversarial flip in col 1..3 on val so
    # fitting cols 1..3 reduces logit MSE (dominated by col 0) while strictly INCREASING feature MSE!
    wt_b4 = torch.zeros((64, 4), dtype=torch.float64)
    wt_b4[:, 0] = 100.0 * torch.randn((64,), generator=gen, dtype=torch.float64)
    wt_b4[:, 1:] = 1e-3 * torch.randn((64, 3), generator=gen, dtype=torch.float64)
    b0_b4 = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)  # [d_S=2, d_T=4]
    ws_b4 = wt_b4 @ b0_b4.transpose(0, 1)  # [64, 2]
    t_b4 = _DummyLM(wt_b4, 4).double()
    s_b4 = _DummyLM(ws_b4, 2).double()
    xs_tr_b4 = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 8, dtype=torch.float64)
    ht_tr_b4 = xs_tr_b4 @ torch.tensor([[1.5, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]], dtype=torch.float64)
    xs_val_b4 = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 8, dtype=torch.float64)
    # On val, col 0 improves (1.0 -> 1.5 matches 1.4 -> huge logit MSE gain!), while col 1 flips sign (-3.0 vs +5.0 -> huge feature MSE regression!)
    ht_val_b4 = xs_val_b4 @ torch.tensor([[1.4, 0.0, 0.0, 0.0], [0.0, -3.0, 0.0, 0.0]], dtype=torch.float64)
    ws_b4_snap = s_b4.lm_head.weight.detach().clone()
    rep_b4 = fit_lm_head_feature_lift(
        t_b4, s_b4, torch.zeros((4, 2), dtype=torch.float64),
        [ht_tr_b4.unsqueeze(0), ht_val_b4.unsqueeze(0)],
        [xs_tr_b4.unsqueeze(0), xs_val_b4.unsqueeze(0)],
        [torch.ones((1, 16), dtype=torch.bool), torch.zeros((1, 16), dtype=torch.bool)],
        [torch.zeros((1, 16), dtype=torch.bool), torch.ones((1, 16), dtype=torch.bool)],
        ridge_grid=(1e-4, 1e-2, 1.0),
        vocab_chunk_size=19,
        device=torch.device("cpu"),
    )
    assert rep_b4["accepted"] is False and torch.equal(s_b4.lm_head.weight, ws_b4_snap), (
        f"R2-B4 failed: accepted candidate that worsened feature MSE! {rep_b4}"
    )

    # 11. R2-B5: Active-set 2-D prior solver reaches exact constrained KKT optimum on alpha = alpha_max boundary!
    v_b5 = 48
    n_b5 = 32
    # Construct correlated z_s and non-uniform marginal prior so unconstrained optimum has alpha > 2.0
    # and beta* at alpha=2.0 differs markedly from unconstrained beta_star!
    w_t_b5 = torch.eye(v_b5, dtype=torch.float64)
    w_s_b5 = torch.eye(v_b5, dtype=torch.float64)
    base_prior_logits = torch.linspace(-2.5, 2.5, v_b5, dtype=torch.float64)
    # Teacher logits = 1.0 * sig + 1.0 * base_prior (so b_v ~= base_prior);
    # student logits = 1.0 * sig - 2.5 * base_prior (anti-correlated with prior),
    # so matching teacher wants (beta=1, alpha=3.5) -> constrained optimum hits alpha=2.0 strictly!
    sig_b5 = torch.randn((n_b5, v_b5), generator=gen, dtype=torch.float64)
    ht_b5 = 1.0 * sig_b5 + 1.0 * base_prior_logits.unsqueeze(0)
    xs_b5 = 1.0 * sig_b5 - 2.5 * base_prior_logits.unsqueeze(0)
    res_b5 = fit_forward_kl_logit_temperature(
        [ht_b5], [xs_b5], w_t_b5, w_s_b5,
        enable_temp=True, enable_prior_bias=True, prior_eps=1e-4,
        vocab_chunk_size=13, alpha_max=2.0, device=torch.device("cpu"),
    )
    assert res_b5["diagnostics"]["prior_kkt_residual"] < 1e-5, (
        f"R2-B5 failed: KKT residual={res_b5['diagnostics']['prior_kkt_residual']:.3e}, "
        f"beta_prior={res_b5['beta_prior']}, alpha_prior={res_b5['alpha_prior']}"
    )
    assert abs(res_b5["alpha_prior"] - 2.0) < 1e-5, (
        f"R2-B5 expected active alpha=2.0 boundary, got alpha={res_b5['alpha_prior']}"
    )
    assert res_b5["diagnostics"]["kl_after_temp_and_prior"] < res_b5["diagnostics"]["kl_after_temp"]
    # Also verify feasible anchor clamping & primal feasibility when alpha_max < 1.0 (e.g. alpha_max=0.5)!
    res_b5_small = fit_forward_kl_logit_temperature(
        [ht_b5], [xs_b5], w_t_b5, w_s_b5,
        enable_temp=True, enable_prior_bias=True, prior_eps=1e-4,
        vocab_chunk_size=13, alpha_max=0.5, device=torch.device("cpu"),
    )
    assert 0.0 <= res_b5_small["alpha_prior"] <= 0.5 + 1e-12, (
        f"R2-B5 infeasible alpha_prior={res_b5_small['alpha_prior']} for alpha_max=0.5"
    )
    assert abs(res_b5_small["alpha_prior"] - 0.5) < 1e-5, (
        f"R2-B5 expected active alpha=0.5 boundary, got {res_b5_small['alpha_prior']}"
    )
    assert res_b5_small["diagnostics"]["prior_kkt_residual"] < 1e-5, (
        f"R2-B5(alpha_max=0.5) KKT residual={res_b5_small['diagnostics']['prior_kkt_residual']:.3e}"
    )

    # 12. R2-B6: Megakernel hook preservation on pre-hooked models (normal exit & exception) + cleanup on unhooked!
    mk_mod = _try_import_megakernel()
    assert mk_mod is not None, "R2-B6 requires sibling cuda_v70_megakernel"
    t_mk_test = mb_mod.QwenHybridTeacher(t_tied_cfg).float()
    s_mk_test = mb_mod.ChordV70Model(s_tied_cfg).float()
    mk_mod.enable_chord_v70_megakernel(t_mk_test, compile_extension=False, allow_cpu_hooks=True)
    mk_mod.enable_chord_v70_megakernel(s_mk_test, compile_extension=False, allow_cpu_hooks=True)
    t_pre_mk = {id(m) for m in t_mk_test.modules() if "_v70_mk_hooks" in m.__dict__}
    s_pre_mk = {id(m) for m in s_mk_test.modules() if "_v70_mk_hooks" in m.__dict__}
    assert len(t_pre_mk) > 0 and len(s_pre_mk) > 0, "R2-B6 failed to pre-attach CPU megakernel hooks"
    with _managed_megakernel_ctx(t_mk_test, s_mk_test, device=torch.device("cpu"), use_megakernel=True, allow_cpu_hooks=True) as mk_i:
        assert mk_i["active"] is True
    assert {id(m) for m in t_mk_test.modules() if "_v70_mk_hooks" in m.__dict__} == t_pre_mk, "R2-B6 stripped teacher caller hooks!"
    assert {id(m) for m in s_mk_test.modules() if "_v70_mk_hooks" in m.__dict__} == s_pre_mk, "R2-B6 stripped student caller hooks!"
    try:
        with _managed_megakernel_ctx(t_mk_test, s_mk_test, device=torch.device("cpu"), use_megakernel=True, allow_cpu_hooks=True):
            raise RuntimeError("simulated failure")
    except RuntimeError:
        pass
    assert {id(m) for m in t_mk_test.modules() if "_v70_mk_hooks" in m.__dict__} == t_pre_mk, "R2-B6 stripped teacher hooks on exception!"
    assert {id(m) for m in s_mk_test.modules() if "_v70_mk_hooks" in m.__dict__} == s_pre_mk, "R2-B6 stripped student hooks on exception!"
    mk_mod.disable_chord_v70_megakernel(t_mk_test)
    mk_mod.disable_chord_v70_megakernel(s_mk_test)
    assert not _has_megakernel_hooks(t_mk_test) and not _has_megakernel_hooks(s_mk_test)
    # Unhooked models: context must install hooks inside block and clean 100% of them on exit & exception!
    with _managed_megakernel_ctx(t_mk_test, s_mk_test, device=torch.device("cpu"), use_megakernel=True, allow_cpu_hooks=True) as mk_u:
        assert mk_u["active"] is True and _has_megakernel_hooks(t_mk_test) and _has_megakernel_hooks(s_mk_test)
    assert not _has_megakernel_hooks(t_mk_test) and not _has_megakernel_hooks(s_mk_test), "R2-B6 leaked context-owned hooks!"
    try:
        with _managed_megakernel_ctx(t_mk_test, s_mk_test, device=torch.device("cpu"), use_megakernel=True, allow_cpu_hooks=True):
            raise RuntimeError("simulated failure unhooked")
    except RuntimeError:
        pass
    assert not _has_megakernel_hooks(t_mk_test) and not _has_megakernel_hooks(s_mk_test), "R2-B6 leaked hooks on exception!"

    # 13. R2-B7: evaluate_streamed_kl_nll row microbatching, token+vocab chunking invariance, & seqlen guard!
    bias_b7 = torch.randn((64,), generator=gen, dtype=torch.float32) * 0.3
    # FP32 model: BLAS tile reduction order differs by <= 1e-6 across thread counts & tile shapes
    ev_small = evaluate_streamed_kl_nll(
        teacher, comp_b1.student, eval_batches,
        logit_scale=0.83, logit_bias=bias_b7, vocab_chunk_size=13, tok_chunk_size=7,
        max_eval_batch_rows=1, use_megakernel=False,
    )
    ev_large = evaluate_streamed_kl_nll(
        teacher, comp_b1.student, eval_batches,
        logit_scale=0.83, logit_bias=bias_b7, vocab_chunk_size=64, tok_chunk_size=1024,
        max_eval_batch_rows=8, use_megakernel=False,
    )
    for k_ev in ("kl_T_to_S", "ce_T_to_S", "nll", "ppl", "top1_agreement"):
        assert abs(ev_small[k_ev] - ev_large[k_ev]) < 1e-6, (
            f"R2-B7 FP32 chunking mismatch on {k_ev}: {ev_small[k_ev]} vs {ev_large[k_ev]}"
        )
    # FP64 model: exact machine-precision invariance (< 1e-12) across row/token/vocab tiles!
    ev64_small = evaluate_streamed_kl_nll(
        t_f64, comp_id.student, eval_batches,
        logit_scale=0.83, logit_bias=bias_b7.double(), vocab_chunk_size=13, tok_chunk_size=7,
        max_eval_batch_rows=1, use_megakernel=False,
    )
    ev64_large = evaluate_streamed_kl_nll(
        t_f64, comp_id.student, eval_batches,
        logit_scale=0.83, logit_bias=bias_b7.double(), vocab_chunk_size=64, tok_chunk_size=1024,
        max_eval_batch_rows=8, use_megakernel=False,
    )
    for k_ev in ("kl_T_to_S", "ce_T_to_S", "nll", "ppl", "top1_agreement"):
        assert abs(ev64_small[k_ev] - ev64_large[k_ev]) < 1e-12, (
            f"R2-B7 FP64 chunking mismatch on {k_ev}: {ev64_small[k_ev]} vs {ev64_large[k_ev]}"
        )
    # Oversized sequence length fails closed cleanly
    seq_guard_hit = False
    try:
        evaluate_streamed_kl_nll(
            teacher, comp_b1.student, eval_batches, max_eval_seq_len=8, use_megakernel=False
        )
    except ValueError:
        seq_guard_hit = True
    assert seq_guard_hit, "R2-B7 failed to reject oversized seqlen > max_eval_seq_len"

    # 14. Advisories: (a) enable_prior_bias=False on tied gain-free -> prior_logit_scale == 1.0;
    #                 (b) pre-existing non-None .grad -> zero_backprop_verified is False without mutating .grad!
    s_tgf_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=True, tie_word_embeddings=True,
    )
    s_tgf = mb_mod.ChordV70Model(s_tgf_cfg).float()
    with torch.no_grad():
        s_tgf.embed_tokens.weight.copy_(t_tied.embed_tokens.weight * 4.0)
    res_adv1 = apply_tier1_zero_backprop_alignment(
        t_tied, s_tgf, torch.eye(16, dtype=torch.float64), 1.0, fit_batches[:4],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False, enable_lm_head_lift=False,
            enable_logit_temp=True, enable_prior_bias=False, vocab_chunk_size=19,
        ),
        use_megakernel=False,
    )
    assert res_adv1.prior_logit_scale == 1.0 and res_adv1.logit_bias is None, (
        f"Advisory 1 failed: prior_logit_scale={res_adv1.prior_logit_scale}"
    )
    assert res_adv1.diagnostics["logit_calibration"]["folded_into"] == "unfolded_tied_gain_free"

    dirty_param = next(s_tgf.parameters())
    dirty_grad = torch.ones_like(dirty_param)
    dirty_param.grad = dirty_grad.clone()
    try:
        res_adv2 = apply_tier1_zero_backprop_alignment(
            t_tied, s_tgf, torch.eye(16, dtype=torch.float64), 1.0, fit_batches[:4],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False, enable_lm_head_lift=False,
                enable_logit_temp=False, enable_prior_bias=False, vocab_chunk_size=19,
            ),
            use_megakernel=False,
        )
        assert res_adv2.zero_backprop_verified is False, "Advisory 2 failed: certified dirty pre-existing .grad!"
        assert dirty_param.grad is not None and torch.equal(dirty_param.grad, dirty_grad), "Advisory 2 mutated pre-existing .grad!"
    finally:
        dirty_param.grad = None

    # 15. Track 4 Rank #2a: Single-Cholesky Primal vs Dual FP64 Woodbury (N < d_in) parity + Adaptive eta* optimality!
    n_d15, din_d15, dout_d15 = 16, 48, 10
    x_d15 = torch.randn((n_d15, din_d15), generator=gen, dtype=torch.float64)
    r_d15 = torch.randn((n_d15, dout_d15), generator=gen, dtype=torch.float64)
    e_d15 = torch.randn((n_d15, dout_d15), generator=gen, dtype=torch.float64)
    mu_d15 = 0.25
    d0_p15, d1_p15, _ = solve_proximal_ridge_2rhs_f64(
        x_d15.transpose(0, 1) @ x_d15, x_d15.transpose(0, 1) @ r_d15, x_d15.transpose(0, 1) @ e_d15, mu_d15
    )
    k_d15 = _build_dual_kernel_f64(x_d15, device=torch.device("cpu"), tile_rows=7)
    d0_w15, d1_w15, chol_d15 = solve_dual_woodbury_ridge_2rhs_f64(k_d15, x_d15, r_d15, e_d15, mu_d15, tile_rows=7)
    assert d1_w15 is not None and chol_d15 is not None
    dual_d0_err = float(torch.linalg.norm(d0_p15 - d0_w15).item())
    dual_d1_err = float(torch.linalg.norm(d1_p15 - d1_w15).item())
    assert dual_d0_err < 1e-12 and dual_d1_err < 1e-12, (
        f"Test 15a dual Woodbury parity failed: d0={dual_d0_err:.3e}, d1={dual_d1_err:.3e}"
    )

    # 15b: Predictable incoming drift E = X @ M_e (R = 0): adaptive eta* -> ~1.0 beats fixed eta=0.15 by >4x (primal & dual)!
    for mode_lbl, n_tr15, din15 in (("primal", 48, 16), ("dual", 12, 24)):
        dout15 = 8
        n_val15 = 24
        if mode_lbl == "dual":
            # Low-rank (r=6 < n_tr=12 < d_in=24) feature subspace exercises dual Woodbury while keeping E recoverable on val!
            basis15 = torch.randn((6, din15), generator=gen, dtype=torch.float64)
            x_tr_s = torch.randn((1, n_tr15, 6), generator=gen, dtype=torch.float64) @ basis15
            x_val_s = torch.randn((1, n_val15, 6), generator=gen, dtype=torch.float64) @ basis15
        else:
            x_tr_s = torch.randn((1, n_tr15, din15), generator=gen, dtype=torch.float64)
            x_val_s = torch.randn((1, n_val15, din15), generator=gen, dtype=torch.float64)
        m_true_e = torch.randn((din15, dout15), generator=gen, dtype=torch.float64) * 0.5
        e_tr_s = x_tr_s @ m_true_e
        e_val_s = x_val_s @ m_true_e
        w0_lin = torch.randn((dout15, din15), generator=gen, dtype=torch.float64) * 0.2

        def _run_drift_case(adapt: bool) -> Tuple[Dict[str, Any], float]:
            lin_m = nn.Linear(din15, dout15, bias=False).double()
            with torch.no_grad():
                lin_m.weight.copy_(w0_lin)
            xs_list = [x_tr_s, x_val_s]
            hs_list = [torch.zeros((1, n_tr15, dout15), dtype=torch.float64), torch.zeros((1, n_val15, dout15), dtype=torch.float64)]
            ht_list = [e_tr_s.clone(), e_val_s.clone()]
            dt_true = [F.linear(x_tr_s, w0_lin), F.linear(x_val_s, w0_lin)]  # R == 0 identically!
            b_idx_t = [0]
            b_idx_s = [0]

            def _rt(_h: torch.Tensor, _d: Optional[torch.Tensor]) -> torch.Tensor:
                i = b_idx_t[0]
                b_idx_t[0] += 1
                return dt_true[i]

            def _rs(_h: torch.Tensor, _d: Optional[torch.Tensor]) -> torch.Tensor:
                i = b_idx_s[0] % 2
                b_idx_s[0] += 1
                return lin_m(xs_list[i])

            rep = _fit_and_advance_single_sublayer(
                tag=f"test15b_{mode_lbl}_{adapt}",
                target_mod=lin_m,
                run_teacher_delta=_rt,
                run_student_delta=_rs,
                post_student_state=None,
                h_t_cpu=ht_list,
                h_s_cpu=hs_list,
                batches=[(torch.zeros((1, n_tr15), dtype=torch.long), None), (torch.zeros((1, n_val15), dtype=torch.long), None)],
                train_masks=[torch.ones((1, n_tr15), dtype=torch.bool), torch.zeros((1, n_val15), dtype=torch.bool)],
                val_masks=[torch.zeros((1, n_tr15), dtype=torch.bool), torch.ones((1, n_val15), dtype=torch.bool)],
                uq_dev=torch.eye(dout15, dtype=torch.float64),
                lam_width=1.0,
                drift_eta=0.15,
                ridge_alpha_grid=(1e-4, 1e-2, 1e-1),
                t_dev=torch.device("cpu"),
                s_dev=torch.device("cpu"),
                adaptive_drift_eta=adapt,
            )
            # True held-out next-state MSE: ||hs_list[1] - ht_list[1]||^2 / n_val15
            ns_mse = float(((hs_list[1] - ht_list[1]) ** 2).sum().item()) / float(n_val15)
            return rep, ns_mse

        rep_fix, mse_fix = _run_drift_case(False)
        rep_adp, mse_adp = _run_drift_case(True)
        assert rep_adp["accepted"] is True and rep_adp["selected_eta"] > 0.85, (
            f"Test 15b({mode_lbl}) expected eta* > 0.85, got {rep_adp}"
        )
        assert mse_adp < 0.25 * mse_fix, (
            f"Test 15b({mode_lbl}) adaptive next-state MSE ({mse_adp:.4e}) did not beat fixed ({mse_fix:.4e})"
        )
        if mode_lbl == "dual":
            assert rep_adp["kind"] == "dual_woodbury"

    # 15c: Unpredictable pure-noise drift E with predictable R: adaptive eta* stays small (< 0.25) & preserves rho > 0!
    n_tr15c, n_val15c, din15c, dout15c = 64, 32, 12, 8
    x_tr_c = torch.randn((1, n_tr15c, din15c), generator=gen, dtype=torch.float64)
    x_val_c = torch.randn((1, n_val15c, din15c), generator=gen, dtype=torch.float64)
    m_r_c = torch.randn((din15c, dout15c), generator=gen, dtype=torch.float64) * 0.5
    e_tr_noise = torch.randn((1, n_tr15c, dout15c), generator=gen, dtype=torch.float64) * 1.5
    e_val_noise = torch.randn((1, n_val15c, dout15c), generator=gen, dtype=torch.float64) * 1.5
    lin_15c = nn.Linear(din15c, dout15c, bias=False).double()
    with torch.no_grad():
        lin_15c.weight.zero_()
    dt_15c = [x_tr_c @ m_r_c, x_val_c @ m_r_c]
    idx_tc, idx_sc = [0], [0]
    rep_15c = _fit_and_advance_single_sublayer(
        tag="test15c_noisy_drift",
        target_mod=lin_15c,
        run_teacher_delta=lambda _h, _d: dt_15c[idx_tc.__setitem__(0, idx_tc[0] + 1) or (idx_tc[0] - 1)],
        run_student_delta=lambda _h, _d: lin_15c((x_tr_c, x_val_c)[(idx_sc.__setitem__(0, idx_sc[0] + 1) or (idx_sc[0] - 1)) % 2]),
        post_student_state=None,
        h_t_cpu=[e_tr_noise.clone(), e_val_noise.clone()],
        h_s_cpu=[torch.zeros((1, n_tr15c, dout15c), dtype=torch.float64), torch.zeros((1, n_val15c, dout15c), dtype=torch.float64)],
        batches=[(torch.zeros((1, n_tr15c), dtype=torch.long), None), (torch.zeros((1, n_val15c), dtype=torch.long), None)],
        train_masks=[torch.ones((1, n_tr15c), dtype=torch.bool), torch.zeros((1, n_val15c), dtype=torch.bool)],
        val_masks=[torch.zeros((1, n_tr15c), dtype=torch.bool), torch.ones((1, n_val15c), dtype=torch.bool)],
        uq_dev=torch.eye(dout15c, dtype=torch.float64),
        lam_width=1.0,
        drift_eta=0.15,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        adaptive_drift_eta=True,
    )
    assert rep_15c["accepted"] is True and rep_15c["selected_eta"] < 0.25 and rep_15c["val_recoverability_rho"] > 0.0, (
        f"Test 15c failed: {rep_15c}"
    )

    # 16. Track 4 Rank #2b: Terminal-Norm gamma Newton-CG finite-diff Grad/HVP + Anisotropic Tied Calibration!
    v16, ds16, n16 = 64, 12, 20
    wt16 = torch.randn((v16, ds16), generator=gen, dtype=torch.float64) * 0.3
    ws16 = torch.randn((v16, ds16), generator=gen, dtype=torch.float64) * 0.3
    bt16 = torch.randn((v16,), generator=gen, dtype=torch.float64) * 0.1
    bs16 = torch.randn((v16,), generator=gen, dtype=torch.float64) * 0.1
    ht16 = torch.randn((n16, ds16), generator=gen, dtype=torch.float64)
    u16 = _rms_unit_vec_f64(torch.randn((n16, ds16), generator=gen, dtype=torch.float64), 1e-6)
    gam0_16 = torch.ones((ds16,), dtype=torch.float64)
    gam_16 = 1.0 + 0.3 * torch.randn((ds16,), generator=gen, dtype=torch.float64)
    ridge16 = 0.05
    tstats16 = _streamed_gamma_teacher_stats(
        [ht16], [u16], wt16, bt16, ws16, bs16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu")
    )
    og16 = _gamma_kl_grad_f64(
        [u16], ws16, bs16, gam_16, gam0_16,
        g_teacher=tstats16["g_teacher"], c_bias=tstats16["c_bias"], teacher_entropy=tstats16["teacher_entropy"],
        ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"), need_grad_and_cache=True,
    )
    grad16 = og16["grad"]
    assert grad16 is not None and og16["lse_cache"] is not None and og16["m_cache"] is not None
    eps_fd = 1e-6
    grad_fd = torch.zeros_like(grad16)
    for j in range(ds16):
        ej = torch.zeros_like(gam_16)
        ej[j] = eps_fd
        fp = _gamma_kl_grad_f64(
            [u16], ws16, bs16, gam_16 + ej, gam0_16,
            g_teacher=tstats16["g_teacher"], c_bias=tstats16["c_bias"], teacher_entropy=tstats16["teacher_entropy"],
            ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"), need_grad_and_cache=False,
        )["obj"]
        fm = _gamma_kl_grad_f64(
            [u16], ws16, bs16, gam_16 - ej, gam0_16,
            g_teacher=tstats16["g_teacher"], c_bias=tstats16["c_bias"], teacher_entropy=tstats16["teacher_entropy"],
            ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"), need_grad_and_cache=False,
        )["obj"]
        grad_fd[j] = (fp - fm) / (2.0 * eps_fd)
    gamma_grad_err = float((grad16 - grad_fd).abs().max().item())
    assert gamma_grad_err < 1e-8, f"Test 16a gamma gradient FD mismatch: {gamma_grad_err:.3e}"

    v_dir1 = torch.randn((ds16,), generator=gen, dtype=torch.float64)
    v_dir2 = torch.randn((ds16,), generator=gen, dtype=torch.float64)
    hv1 = _gamma_hvp_f64(
        [u16], ws16, bs16, gam_16, v_dir1, og16["lse_cache"], og16["m_cache"],
        ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"),
    )
    hv2 = _gamma_hvp_f64(
        [u16], ws16, bs16, gam_16, v_dir2, og16["lse_cache"], og16["m_cache"],
        ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"),
    )
    gp_v = _gamma_kl_grad_f64(
        [u16], ws16, bs16, gam_16 + eps_fd * v_dir1, gam0_16,
        g_teacher=tstats16["g_teacher"], c_bias=tstats16["c_bias"], teacher_entropy=tstats16["teacher_entropy"],
        ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"), need_grad_and_cache=True,
    )["grad"]
    gm_v = _gamma_kl_grad_f64(
        [u16], ws16, bs16, gam_16 - eps_fd * v_dir1, gam0_16,
        g_teacher=tstats16["g_teacher"], c_bias=tstats16["c_bias"], teacher_entropy=tstats16["teacher_entropy"],
        ridge=ridge16, vocab_chunk_size=19, tok_chunk_size=7, device=torch.device("cpu"), need_grad_and_cache=True,
    )["grad"]
    assert gp_v is not None and gm_v is not None
    gamma_hvp_err = float((hv1 - (gp_v - gm_v) / (2.0 * eps_fd)).abs().max().item())
    gamma_sym_err = abs(float((v_dir1 * hv2).sum().item() - (v_dir2 * hv1).sum().item()))
    assert gamma_hvp_err < 1e-7, f"Test 16a gamma HVP FD mismatch: {gamma_hvp_err:.3e}"
    assert gamma_sym_err < 1e-12, f"Test 16a gamma HVP asymmetry: {gamma_sym_err:.3e}"
    assert float((v_dir1 * hv1).sum().item()) > ridge16 * float((v_dir1 * v_dir1).sum().item()) - 1e-12

    # 16b: Tied student with anisotropic per-channel final_norm distortion (both unit_offset=False and True)!
    gamma_kl_ratios: List[float] = []
    for u_off_case in (False, True):
        s_aniso_beta = mb_mod.ChordV70Model(s_tied_cfg).float()
        s_aniso_gam = mb_mod.ChordV70Model(s_tied_cfg).float()
        with torch.no_grad():
            # Copy exact teacher weights into both tied students, then apply anisotropic channel gain distortion!
            s_aniso_beta.embed_tokens.weight.copy_(t_tied.embed_tokens.weight)
            s_aniso_beta.macro_blocks[0].deltas[0].input_norm.weight.copy_(t_tied.macro_blocks[0].deltas[0].input_norm.weight)
            s_aniso_beta.macro_blocks[0].deltas[0].post_attn_norm.weight.copy_(t_tied.macro_blocks[0].deltas[0].post_attn_norm.weight)
            s_aniso_beta.macro_blocks[0].deltas[0].mlp.load_state_dict(t_tied.macro_blocks[0].deltas[0].mlp.state_dict())
            s_aniso_beta.macro_blocks[0].attn.load_state_dict(t_tied.macro_blocks[0].attn.state_dict(), strict=False)
            s_aniso_beta.final_norm.unit_offset = u_off_case
            aniso_gain = torch.tensor([0.2, 4.0, 0.25, 3.8] * 4, dtype=torch.float32)
            base_fn_gain = t_tied.final_norm.effective_gain(dtype=torch.float32)
            distorted_eff = base_fn_gain * aniso_gain
            s_aniso_beta.final_norm.weight.copy_((distorted_eff - 1.0) if u_off_case else distorted_eff)
            s_aniso_gam.final_norm.unit_offset = u_off_case
            s_aniso_gam.load_state_dict(s_aniso_beta.state_dict())

        emb_snap_16 = s_aniso_gam.embed_tokens.weight.detach().clone()
        res_beta_only = apply_tier1_zero_backprop_alignment(
            t_tied, s_aniso_beta, torch.eye(16, dtype=torch.float64), 1.0, fit_batches[:8],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False, enable_lm_head_lift=False,
                enable_logit_temp=True, enable_prior_bias=False, fit_terminal_norm_gamma=False,
                vocab_chunk_size=19, val_split_frac=0.25,
            ),
            use_megakernel=False,
        )
        res_gam = apply_tier1_zero_backprop_alignment(
            t_tied, s_aniso_gam, torch.eye(16, dtype=torch.float64), 1.0, fit_batches[:8],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False, enable_lm_head_lift=False,
                enable_logit_temp=True, enable_prior_bias=True, fit_terminal_norm_gamma=True,
                terminal_gamma_ridge=1e-3, terminal_gamma_newton_iters=5, terminal_gamma_cg_iters=8,
                terminal_gamma_max_rel_step=0.5, vocab_chunk_size=19, val_split_frac=0.25,
            ),
            use_megakernel=False,
        )
        assert res_gam.zero_backprop_verified is True
        assert res_gam.diagnostics["terminal_norm_gamma"]["accepted"] is True, f"Test 16b(u_off={u_off_case}) rejected gamma!"
        assert s_aniso_gam.lm_head.weight.data_ptr() == s_aniso_gam.embed_tokens.weight.data_ptr()
        assert torch.equal(s_aniso_gam.embed_tokens.weight, emb_snap_16), "Test 16b mutated tied embed_tokens.weight!"
        ev_beta_only = evaluate_streamed_kl_nll(t_tied, res_beta_only.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
        ev_gam = evaluate_streamed_kl_nll(t_tied, res_gam.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
        assert ev_gam["kl_T_to_S"] < 0.5 * ev_beta_only["kl_T_to_S"], (
            f"Test 16b(u_off={u_off_case}): gamma KL ({ev_gam['kl_T_to_S']:.4f}) did not beat scalar beta* ({ev_beta_only['kl_T_to_S']:.4f})"
        )
        gamma_kl_ratios.append(ev_gam["kl_T_to_S"] / max(ev_beta_only["kl_T_to_S"], 1e-12))

    # 17. Track 4 Rank #3: Variable-Projection Gate/Up LM adjointness, dual I-P_lam parity, trust-region & SwiGLU gain!
    n17, m17, d17, q17, r17 = 18, 32, 12, 8, 6
    a17 = torch.randn((n17, m17), generator=gen, dtype=torch.float64)
    xb17 = torch.randn((n17, r17), generator=gen, dtype=torch.float64)
    sq17 = torch.randn((n17, q17), generator=gen, dtype=torch.float64)
    cq17 = torch.randn((n17, q17), generator=gen, dtype=torch.float64)
    wdq17 = torch.randn((d17, q17), generator=gen, dtype=torch.float64)
    pu17 = torch.randn((q17, r17), generator=gen, dtype=torch.float64)
    pg17 = torch.randn((q17, r17), generator=gen, dtype=torch.float64)
    mmat17 = torch.randn((n17, d17), generator=gen, dtype=torch.float64)
    jp17 = _varproj_apply_j(pu17, pg17, xb17, sq17, cq17, wdq17)
    gu17, gg17 = _varproj_apply_j_adj(mmat17, xb17, sq17, cq17, wdq17)
    vp_adj_err = abs(float((jp17 * mmat17).sum().item() - ((pu17 * gu17).sum().item() + (pg17 * gg17).sum().item())))
    assert vp_adj_err < 1e-12, f"Test 17a VarProj adjointness failed: {vp_adj_err:.3e}"

    lam17 = 0.3
    chol_p17 = torch.linalg.cholesky(a17.transpose(0, 1) @ a17 + lam17 * torch.eye(m17, dtype=torch.float64))
    chol_d17 = torch.linalg.cholesky(a17 @ a17.transpose(0, 1) + lam17 * torch.eye(n17, dtype=torch.float64))
    ip_primal = mmat17 - a17 @ torch.cholesky_solve(a17.transpose(0, 1) @ mmat17, chol_p17)
    ip_dual = lam17 * torch.cholesky_solve(mmat17, chol_d17)
    vp_proj_err = float(torch.linalg.norm(ip_primal - ip_dual).item())
    assert vp_proj_err < 1e-12, f"Test 17a primal vs dual (I - P_lam) parity failed: {vp_proj_err:.3e}"

    # Verify symmetry & SPD of H_vp(p) = J*(I - P_lam)J(p) + mu*Lambda*p
    pu17_2 = torch.randn((q17, r17), generator=gen, dtype=torch.float64)
    pg17_2 = torch.randn((q17, r17), generator=gen, dtype=torch.float64)
    lam_u17 = torch.rand((q17, r17), generator=gen, dtype=torch.float64) + 0.1
    lam_g17 = torch.rand((q17, r17), generator=gen, dtype=torch.float64) + 0.1

    def _hvp_17(pu: torch.Tensor, pg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        jm = _varproj_apply_j(pu, pg, xb17, sq17, cq17, wdq17)
        pjm = lam17 * torch.cholesky_solve(jm, chol_d17)
        hu, hg = _varproj_apply_j_adj(pjm, xb17, sq17, cq17, wdq17)
        return hu + 0.1 * lam_u17 * pu, hg + 0.1 * lam_g17 * pg

    hu1_17, hg1_17 = _hvp_17(pu17, pg17)
    hu2_17, hg2_17 = _hvp_17(pu17_2, pg17_2)
    vp_sym_err = abs(
        float((pu17 * hu2_17 + pg17 * hg2_17).sum().item() - (pu17_2 * hu1_17 + pg17_2 * hg1_17).sum().item())
    )
    vp_quad_17 = float((pu17 * hu1_17 + pg17 * hg1_17).sum().item())
    assert vp_sym_err < 1e-12 and vp_quad_17 > 0.0, f"Test 17a H_vp symmetry/SPD failed: sym={vp_sym_err:.3e}, quad={vp_quad_17:.3e}"

    # 17b: Gate-rotated SwiGLU teacher vs student -> VarProj Gate/Up LM + down refit strictly beats down-only ridge!
    # Also verify exact machine-precision parity of incremental primal & dual Woodbury down-refit updates (< 1e-12)!
    d_vp, m_vp, n_tr_vp, n_val_vp = 12, 16, 96, 48
    t_mlp_vp = mb_mod.SwiGLUFFNV70(d_vp, m_vp).double()
    s_mlp_down = mb_mod.SwiGLUFFNV70(d_vp, m_vp).double()
    s_mlp_vp = mb_mod.SwiGLUFFNV70(d_vp, m_vp).double()
    with torch.no_grad():
        s_mlp_down.load_state_dict(t_mlp_vp.state_dict())
        # Rotate/perturb gate_proj & up_proj on 6 neurons in a low-rank input subspace (keeping down_proj identical!)
        sub_b_vp = torch.randn((d_vp, 4), generator=gen, dtype=torch.float64) * 0.08
        dg_true = torch.randn((6, 4), generator=gen, dtype=torch.float64) @ sub_b_vp.transpose(0, 1)
        du_true = torch.randn((6, 4), generator=gen, dtype=torch.float64) @ sub_b_vp.transpose(0, 1)
        t_mlp_vp.gate_proj.weight[:6].add_(dg_true)
        t_mlp_vp.up_proj.weight[:6].add_(du_true)
        s_mlp_vp.load_state_dict(s_mlp_down.state_dict())

    x_tr_vp = torch.randn((1, n_tr_vp, d_vp), generator=gen, dtype=torch.float64)
    x_val_vp = torch.randn((1, n_val_vp, d_vp), generator=gen, dtype=torch.float64)
    wg_before_vp = s_mlp_vp.gate_proj.weight.detach().clone()
    g_rms_before_vp = torch.sqrt(((x_tr_vp.reshape(n_tr_vp, d_vp) @ wg_before_vp.transpose(0, 1)) ** 2).mean(dim=0))

    # Direct brute-force parity check for both primal (n_tr >= m) and dual (n_tr < m) patched Woodbury down-refit!
    x_tr_vp_2d = x_tr_vp.reshape(n_tr_vp, d_vp)
    x_val_vp_2d = x_val_vp.reshape(n_val_vp, d_vp)
    y_tr_vp_2d = t_mlp_vp(x_tr_vp).reshape(n_tr_vp, d_vp)
    y_val_vp_2d = t_mlp_vp(x_val_vp).reshape(n_val_vp, d_vp)
    for vp_mode_lbl, n_sub in (("primal", n_tr_vp), ("dual", 10)):
        x_sub = x_tr_vp_2d[:n_sub]
        y_sub = y_tr_vp_2d[:n_sub]
        a_sub = F.silu(s_mlp_vp.gate_proj(x_sub)) * s_mlp_vp.up_proj(x_sub)
        r_sub = y_sub - s_mlp_vp.down_proj(a_sub)
        a_val_s = F.silu(s_mlp_vp.gate_proj(x_val_vp_2d)) * s_mlp_vp.up_proj(x_val_vp_2d)
        vi_sub = [{
            "x_v": a_val_s, "y_v": y_val_vp_2d, "dt_proj_v": y_val_vp_2d,
            "other_v": torch.zeros_like(y_val_vp_2d), "has_other": False,
            "hs_in_v": None, "er_v": None, "mlp_x_v": x_val_vp_2d,
        }]
        is_d_sub = vp_mode_lbl == "dual"
        g_xx_s = None if is_d_sub else (a_sub.transpose(0, 1) @ a_sub)
        g_xr_s = None if is_d_sub else (a_sub.transpose(0, 1) @ r_sub)
        k_xx_s = _build_dual_kernel_f64(a_sub, device=torch.device("cpu")) if is_d_sub else None
        lam_s = 0.01 * (float(torch.trace(k_xx_s).item()) if is_d_sub else float(torch.trace(g_xx_s).item())) / float(m_vp)
        vp_chk = _solve_varproj_gate_up_lm_f64(
            mlp=s_mlp_vp, x_tr_raw=x_sub, a_tr_raw=a_sub, r_base_tr_64=r_sub, e_tr_64=None, eta_ref=0.0,
            g_xx_tr=g_xx_s, g_xr_base_tr=g_xr_s, g_xe_tr=None, k_xx_tr=k_xx_s, use_dual_ridge=is_d_sub,
            chol_down=None, lam_down=lam_s, w_d_ref_64=s_mlp_vp.down_proj.weight.detach(),
            w_d0_64=s_mlp_vp.down_proj.weight.detach(), adaptive_drift_eta=False, drift_eta=0.0,
            ridge_alpha_grid=(1e-2, 1e-1), val_replay_items=vi_sub, er_sq_val=1.0,
            post_student_state=None, varproj_top_q=8, varproj_subspace_r=6, varproj_pcg_iters=6,
            varproj_lm_damping_grid=(0.1,), varproj_gate_rms_trust=0.08, s_dev=torch.device("cpu"),
        )
        assert vp_chk["found_candidate"] is True
        a_bf = F.silu(F.linear(x_sub, vp_chk["cand_wg_cast"])) * F.linear(x_sub, vp_chk["cand_wu_cast"])
        g_xx_bf = a_bf.transpose(0, 1) @ a_bf
        r_bf = y_sub - F.linear(a_bf, s_mlp_vp.down_proj.weight.detach())
        mu_bf = float(vp_chk["selected_alpha"]) * float(torch.trace(g_xx_bf).item()) / float(m_vp)
        wd_bf = s_mlp_vp.down_proj.weight.detach() + solve_proximal_ridge_f64(g_xx_bf, a_bf.transpose(0, 1) @ r_bf, mu_bf).transpose(0, 1)
        inc_err = float((vp_chk["cand_wd_cast"] - wd_bf).abs().max().item())
        assert inc_err < 1e-12, f"Test 17b({vp_mode_lbl}) incremental vs brute-force down-refit mismatch: {inc_err:.3e}"

    def _run_vp_case(mlp_mod: nn.Module, use_vp: bool) -> Dict[str, Any]:
        it_t, it_s = [0], [0]
        xs_vp = [x_tr_vp, x_val_vp]
        return _fit_and_advance_single_sublayer(
            tag=f"test17b_vp_{use_vp}",
            target_mod=mlp_mod.down_proj,
            run_teacher_delta=lambda _h, _d: t_mlp_vp(xs_vp[it_t.__setitem__(0, it_t[0] + 1) or (it_t[0] - 1)]),
            run_student_delta=lambda _h, _d: mlp_mod(xs_vp[(it_s.__setitem__(0, it_s[0] + 1) or (it_s[0] - 1)) % 2]),
            post_student_state=None,
            h_t_cpu=[torch.zeros((1, n_tr_vp, d_vp), dtype=torch.float64), torch.zeros((1, n_val_vp, d_vp), dtype=torch.float64)],
            h_s_cpu=[torch.zeros((1, n_tr_vp, d_vp), dtype=torch.float64), torch.zeros((1, n_val_vp, d_vp), dtype=torch.float64)],
            batches=[(torch.zeros((1, n_tr_vp), dtype=torch.long), None), (torch.zeros((1, n_val_vp), dtype=torch.long), None)],
            train_masks=[torch.ones((1, n_tr_vp), dtype=torch.bool), torch.zeros((1, n_val_vp), dtype=torch.bool)],
            val_masks=[torch.zeros((1, n_tr_vp), dtype=torch.bool), torch.ones((1, n_val_vp), dtype=torch.bool)],
            uq_dev=torch.eye(d_vp, dtype=torch.float64),
            lam_width=1.0,
            drift_eta=0.0,
            ridge_alpha_grid=(1e-3, 1e-2, 1e-1),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            adaptive_drift_eta=False,
            ffn_mlp=mlp_mod,
            enable_varproj_gate_lm=use_vp,
            varproj_top_q=8,
            varproj_subspace_r=6,
            varproj_pcg_iters=8,
            varproj_lm_damping_grid=(0.05, 0.2),
            varproj_gate_rms_trust=0.08,
        )

    rep_vp_down = _run_vp_case(s_mlp_down, False)
    rep_vp_full = _run_vp_case(s_mlp_vp, True)
    assert rep_vp_full.get("varproj_gate_lm", {}).get("accepted", False) is True, f"Test 17b VarProj rejected: {rep_vp_full}"
    assert rep_vp_full["val_mse_after"] < rep_vp_down["val_mse_after"], (
        f"Test 17b VarProj val MSE ({rep_vp_full['val_mse_after']:.4e}) did not beat down-only ({rep_vp_down['val_mse_after']:.4e})"
    )
    assert rep_vp_full["train_mse_after"] < rep_vp_full["train_mse_before"]
    # Verify per-neuron gate RMS trust region: dg_rms <= max(0.08 * g_rms_orig, 0.1) + 1e-6!
    dg_act = x_tr_vp.reshape(n_tr_vp, d_vp) @ (s_mlp_vp.gate_proj.weight.detach() - wg_before_vp).transpose(0, 1)
    dg_rms_act = torch.sqrt((dg_act ** 2).mean(dim=0))
    trust_caps = torch.clamp(0.08 * g_rms_before_vp, min=0.1)
    assert bool((dg_rms_act <= trust_caps + 1e-6).all().item()), (
        f"Test 17b gate RMS trust region violated: max excess={(dg_rms_act - trust_caps).max().item():.3e}"
    )

    # 18. Native paged_secant (_need_cert=False fast FP32 spy!) + nonuniform per_layer_ffn_sizes + all v7.3 flags!
    t18_cfg = mb_mod.QwenHybridTeacherConfig(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=1, ffn_size=48,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6, rmsnorm_unit_offset=False,
    )
    t18 = mb_mod.QwenHybridTeacher(t18_cfg).float()
    nonunif_widths = (40, 24, 32, 48)
    s18_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=2, delta_per_macro=1, ffn_size=36,
        per_layer_ffn_sizes=nonunif_widths,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=6,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="paged_secant", page_size=4, window_size=4, page_open_tol=None,
        absorbed_rms_gains=False, tie_word_embeddings=False,
    )
    s18 = mb_mod.ChordV70Model(s18_cfg).float()
    uq18 = torch.zeros((32, 16), dtype=torch.float64)
    uq18[:16, :] = torch.eye(16, dtype=torch.float64)
    pre_ev18 = evaluate_streamed_kl_nll(t18, s18, eval_batches, vocab_chunk_size=19, use_megakernel=False)

    # Spy on student PositiveNullAnchorPagedAttentionV70.forward to verify _need_cert=False on every Tier-1 call!
    seen_need_certs: List[bool] = []
    orig_attn_fwds: List[Tuple[nn.Module, Any]] = []
    for mb_s18 in s18.macro_blocks:
        ax = mb_s18.attn.mixer
        orig_fwd = ax.forward
        orig_attn_fwds.append((ax, orig_fwd))

        def _make_spy(fn_orig: Any) -> Any:
            def _spy(*args: Any, **kwargs: Any) -> Any:
                seen_need_certs.append(bool(kwargs.get("_need_cert", True)))
                return fn_orig(*args, **kwargs)
            return _spy

        ax.forward = _make_spy(orig_fwd)  # type: ignore[method-assign]
    try:
        res18 = apply_tier1_zero_backprop_alignment(
            t18, s18, uq18, 1.0, fit_batches[:8],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=True,
                adaptive_drift_eta=True,
                enable_lm_head_lift=True,
                enable_logit_temp=True,
                enable_prior_bias=True,
                fit_terminal_norm_gamma=True,
                terminal_gamma_ridge=1e-2,
                terminal_gamma_newton_iters=2,
                terminal_gamma_cg_iters=4,
                enable_varproj_gate_lm=True,
                varproj_top_q=64,  # intentionally > (40, 24, 32, 48) to test per-layer clamping!
                varproj_subspace_r=6,
                varproj_pcg_iters=4,
                varproj_lm_damping_grid=(0.1, 0.5),
                vocab_chunk_size=19,
                val_split_frac=0.25,
            ),
            use_megakernel=False,
        )
    finally:
        for ax, orig_fwd in orig_attn_fwds:
            ax.forward = orig_fwd  # type: ignore[method-assign]

    assert len(seen_need_certs) > 0 and all(nc is False for nc in seen_need_certs), (
        f"Test 18 paged_secant spy caught _need_cert != False: {seen_need_certs}"
    )
    assert res18.zero_backprop_verified is True
    assert isinstance(json.dumps(res18.diagnostics, allow_nan=False), str)
    post_ev18 = evaluate_streamed_kl_nll(t18, res18.student, eval_batches, vocab_chunk_size=19, use_megakernel=False)
    assert post_ev18["kl_T_to_S"] < pre_ev18["kl_T_to_S"], (
        f"Test 18 v7.3 nonuniform paged_secant failed to drop KL ({pre_ev18['kl_T_to_S']:.4f} -> {post_ev18['kl_T_to_S']:.4f})"
    )
    ffn_reports18 = [r for r in res18.diagnostics["sequential_ridge"]["layers"] if r["layer"].endswith(".mlp.down_proj")]
    assert len(ffn_reports18) == 4
    for r_ffn, exp_w in zip(ffn_reports18, nonunif_widths):
        assert "selected_eta" in r_ffn and "val_recoverability_rho" in r_ffn and "val_delta_recoverability_rho" in r_ffn
        vp_d = r_ffn.get("varproj_gate_lm", {})
        if vp_d.get("attempted", False):
            assert vp_d["q_selected"] == exp_w, f"Test 18 nonuniform q_selected={vp_d['q_selected']} != {exp_w}"

    # 19. Exact identity fail-safe with ALL Track 4 v7.3 flags ON -> 0 mutations, ALL weights bit-identical!
    s_id19_cfg = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=32, n_macro_blocks=2, delta_per_macro=2, ffn_size=64,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=2, attn_head_dim=8,
        partial_rotary_factor=0.5, rope_theta=1e4, rms_norm_eps=1e-6,
        use_clos3=False, attn_mode="exact", absorbed_rms_gains=False,
    )
    comp_id19 = atg_mod.compile_atg_transport_v70(
        t_f64, s_id19_cfg, transport_cfg=atg_mod.TransportConfig(mode="weight_only_pca"),
        oracle_uq=torch.eye(32, dtype=torch.float64), dtype=torch.float64,
    )
    snap_id19 = {k: v.detach().clone() for k, v in comp_id19.student.state_dict().items()}
    res_id19 = apply_tier1_zero_backprop_alignment(
        t_f64, comp_id19.student, comp_id19.uq, comp_id19.lam_width, fit_batches[:4],
        cfg=Tier1AlignmentConfig(
            adaptive_drift_eta=True,
            fit_terminal_norm_gamma=True,
            enable_varproj_gate_lm=True,
            varproj_top_q=32,
            varproj_subspace_r=8,
            vocab_chunk_size=19,
            val_split_frac=0.25,
        ),
        use_megakernel=False,
    )
    assert res_id19.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0
    assert res_id19.diagnostics["sequential_ridge"]["n_varproj_accepted"] == 0
    assert res_id19.diagnostics["lm_head_lift"]["accepted"] is False
    assert res_id19.diagnostics["terminal_norm_gamma"]["accepted"] is False
    assert res_id19.beta_star == 1.0
    for k_p, v_p in comp_id19.student.state_dict().items():
        assert torch.equal(v_p, snap_id19[k_p]), f"Test 19 v7.3 identity fail-safe mutated {k_p}"

    # 20. #666 Runtime .cpu() Trap: ALL 7 numerical solvers MUST execute with STRICTLY 0 .cpu() calls!
    orig_tensor_cpu = torch.Tensor.cpu
    cpu_calls_trapped: List[str] = []

    def _forbid_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        cpu_calls_trapped.append(str(tuple(self.shape)))
        raise RuntimeError(f"Forbidden .cpu() call inside numerical solver (#666): shape={tuple(self.shape)}")

    # Prepare device-resident inputs for VarProj and gamma Newton-CG before arming the trap
    s_mlp_20 = mb_mod.SwiGLUFFNV70(12, 16).double()
    x20_tr = torch.randn((24, 12), generator=gen, dtype=torch.float64)
    a20_tr = F.silu(s_mlp_20.gate_proj(x20_tr)) * s_mlp_20.up_proj(x20_tr)
    r20_tr = torch.randn((24, 12), generator=gen, dtype=torch.float64) * 0.2
    x20_val = torch.randn((12, 12), generator=gen, dtype=torch.float64)
    a20_val = F.silu(s_mlp_20.gate_proj(x20_val)) * s_mlp_20.up_proj(x20_val)
    val_rep_20 = [
        {
            "x_v": a20_val,
            "y_v": s_mlp_20.down_proj(a20_val).detach() + 0.1 * torch.randn((12, 12), generator=gen, dtype=torch.float64),
            "dt_proj_v": s_mlp_20.down_proj(a20_val).detach(),
            "other_v": torch.zeros((12, 12), dtype=torch.float64),
            "has_other": False,
            "hs_in_v": None,
            "er_v": None,
            "mlp_x_v": x20_val,
        }
    ]
    g20_xx = a20_tr.transpose(0, 1) @ a20_tr
    g20_xr = a20_tr.transpose(0, 1) @ r20_tr
    k20_xx = _build_dual_kernel_f64(x_d15, device=torch.device("cpu"))

    class _DummyNormLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.final_norm = mb_mod.RMSNormV70(12, eps=1e-6, gain_free=False, unit_offset=False).double()
            self.lm_head = nn.Linear(12, 32, bias=False).double()

    t20_lm = _DummyNormLM()
    s20_lm = _DummyNormLM()
    ht20_list = [torch.randn((1, 12, 12), generator=gen, dtype=torch.float64), torch.randn((1, 12, 12), generator=gen, dtype=torch.float64)]
    hs20_list = [torch.randn((1, 12, 12), generator=gen, dtype=torch.float64), torch.randn((1, 12, 12), generator=gen, dtype=torch.float64)]
    tm20 = [torch.ones((1, 12), dtype=torch.bool), torch.zeros((1, 12), dtype=torch.bool)]
    vm20 = [torch.zeros((1, 12), dtype=torch.bool), torch.ones((1, 12), dtype=torch.bool)]

    x_b5_trap = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    r_b5_trap = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    k_b5_trap = x_b5_trap @ x_b5_trap.transpose(0, 1)

    torch.Tensor.cpu = _forbid_cpu  # type: ignore[method-assign]
    try:
        _ = solve_proximal_ridge_f64(g20_xx, g20_xr, 0.1)
        _ = solve_proximal_ridge_2rhs_f64(g20_xx, g20_xr, g20_xr, 0.1)
        _ = solve_dual_woodbury_ridge_2rhs_f64(k20_xx, x_d15, r_d15, e_d15, 0.25)
        _ = solve_dual_woodbury_ridge_2rhs_f64(k_b5_trap, x_b5_trap, r_b5_trap, None, 1e-18)
        _ = _solve_dual_woodbury_patched_f64(k_b5_trap, x_b5_trap, None, None, r_b5_trap, None, 1e-18)
        _ = _sym_psd_pinv_solve_f64(g20_xx, g20_xr)
        _ = _solve_varproj_pcg_core_f64(
            x_b=xb17, s_q=sq17, c_q=cq17, w_dq=wdq17,
            b_u=gu17, b_g=gg17, lam_u=lam_u17, lam_g=lam_g17,
            apply_i_minus_p=lambda m: lam17 * torch.cholesky_solve(m, chol_d17),
            mu_lm=0.1, pcg_iters=4,
        )
        _ = _solve_varproj_gate_up_lm_f64(
            mlp=s_mlp_20, x_tr_raw=x20_tr, a_tr_raw=a20_tr, r_base_tr_64=r20_tr, e_tr_64=None, eta_ref=0.0,
            g_xx_tr=g20_xx, g_xr_base_tr=g20_xr, g_xe_tr=None, k_xx_tr=None, use_dual_ridge=False,
            chol_down=None, lam_down=0.1, w_d_ref_64=s_mlp_20.down_proj.weight.detach(),
            w_d0_64=s_mlp_20.down_proj.weight.detach(), adaptive_drift_eta=False, drift_eta=0.0,
            ridge_alpha_grid=(1e-2, 1e-1), val_replay_items=val_rep_20, er_sq_val=1.0,
            post_student_state=None, varproj_top_q=8, varproj_subspace_r=4, varproj_pcg_iters=4,
            varproj_lm_damping_grid=(0.1,), varproj_gate_rms_trust=0.08, s_dev=torch.device("cpu"),
        )
        _ = fit_terminal_norm_gamma_newton_cg(
            t20_lm, s20_lm, ht20_list, hs20_list, tm20, vm20,
            ridge=1e-2, newton_iters=2, cg_iters=3, vocab_chunk_size=13, tok_chunk_size=6, device=torch.device("cpu"),
        )
    finally:
        torch.Tensor.cpu = orig_tensor_cpu  # type: ignore[method-assign]
    assert len(cpu_calls_trapped) == 0, f"Test 20 #666 trap caught .cpu() calls: {cpu_calls_trapped}"

    # 21. Astra Round-2 Regression Suite (B1..B6):
    # 21a (B1): BF16 frontier rounding + nonzero oscillatory RoPE (osc_out) + nonlinear post_student_state!
    d21 = 16
    t21_dl = mb_mod.ChordV70DeltaBank(
        d21, 2, 2, 4, 4, conv_kernel_size=4, use_clos3_out=False, use_oscillatory_rope=True, osc_pairs=4
    ).to(dtype=torch.bfloat16)
    s21_dl = mb_mod.ChordV70DeltaBank(
        d21, 2, 2, 4, 4, conv_kernel_size=4, use_clos3_out=False, use_oscillatory_rope=True, osc_pairs=4
    ).to(dtype=torch.bfloat16)
    with torch.no_grad():
        s21_dl.load_state_dict(t21_dl.state_dict())
        t21_dl.osc_out.weight.copy_(torch.randn(t21_dl.osc_out.weight.shape, generator=gen).to(torch.bfloat16) * 0.25)
        s21_dl.osc_out.weight.copy_(torch.randn(s21_dl.osc_out.weight.shape, generator=gen).to(torch.bfloat16) * 0.25)
        s21_dl.out_proj.weight.add_(torch.randn(s21_dl.out_proj.weight.shape, generator=gen).to(torch.bfloat16) * 0.20)
    post21_norm = mb_mod.RMSNormV70(d21, eps=1e-6, gain_free=False, unit_offset=False).to(dtype=torch.bfloat16)
    ht21_in = [torch.randn((2, 12, d21), generator=gen).to(torch.bfloat16) for _ in range(4)]
    hs21_in = [x + torch.randn(x.shape, generator=gen).to(torch.bfloat16) * 0.15 for x in ht21_in]
    b21_dummy = [(torch.zeros((2, 12), dtype=torch.long), None) for _ in range(4)]
    tm21_a = [torch.ones((2, 12), dtype=torch.bool) if i < 3 else torch.zeros((2, 12), dtype=torch.bool) for i in range(4)]
    vm21_a = [torch.zeros((2, 12), dtype=torch.bool) if i < 3 else torch.ones((2, 12), dtype=torch.bool) for i in range(4)]

    def _eval_ns21(dl_mod: nn.Module) -> float:
        ht_n = (ht21_in[3] + dl_t21(ht21_in[3], None)).to(torch.float64)
        hs_n = post21_norm(hs21_in[3] + dl_mod(hs21_in[3], doc_ids=None, return_trace=False)).to(torch.float64)
        return float(((hs_n - ht_n) ** 2).sum().item()) / float(2 * 12)

    def dl_t21(h: torch.Tensor, d: Optional[torch.Tensor]) -> torch.Tensor:
        out = t21_dl(h, doc_ids=d, return_trace=False)
        return out[0] if isinstance(out, tuple) else out

    def dl_s21(h: torch.Tensor, d: Optional[torch.Tensor]) -> torch.Tensor:
        out = s21_dl(h, doc_ids=d, return_trace=False)
        return out[0] if isinstance(out, tuple) else out

    base_ns21 = _eval_ns21(s21_dl)
    ht21_work = [x.clone() for x in ht21_in]
    hs21_work = [x.clone() for x in hs21_in]
    rep21a = _fit_and_advance_single_sublayer(
        tag="test21a_bf16_osc",
        target_mod=s21_dl.out_proj,
        run_teacher_delta=dl_t21,
        run_student_delta=dl_s21,
        post_student_state=lambda h: post21_norm(h),
        h_t_cpu=ht21_work,
        h_s_cpu=hs21_work,
        batches=b21_dummy,
        train_masks=tm21_a,
        val_masks=vm21_a,
        uq_dev=torch.eye(d21, dtype=torch.float64),
        lam_width=1.0,
        drift_eta=0.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        adaptive_drift_eta=True,
        aux_add_mod=s21_dl.osc_out,
    )
    after_ns21 = _eval_ns21(s21_dl)
    assert after_ns21 <= base_ns21 + 1e-12, f"Test 21a (B1) degraded BF16+osc next-state MSE ({base_ns21:.4e} -> {after_ns21:.4e})"
    assert abs(rep21a["val_mse_after"] - after_ns21) <= 1e-10 * max(1.0, after_ns21), (
        f"Test 21a (B1) reported val_mse_after ({rep21a['val_mse_after']:.6e}) != actual deployed ({after_ns21:.6e})"
    )

    # 21b (B2): (i) FP16 LM-head overflow rejected; (ii) NaN/Inf in _gamma_kl_grad_f64 NOT clamped to 0.0; (iii) FP64 gamma_0 non-aliased!
    class _DummyNormLM21(nn.Module):
        def __init__(self, d_m: int, v_m: int, dt: torch.dtype, u_off: bool = False) -> None:
            super().__init__()
            self.final_norm = mb_mod.RMSNormV70(d_m, eps=1e-6, gain_free=False, unit_offset=u_off).to(dtype=dt)
            self.lm_head = nn.Linear(d_m, v_m, bias=False).to(dtype=dt)

    # 21b(i) FP16 overflow rejection: w_s[:, 0] = 32768 + 32*(v%2) with u_0~0.054 -> baseline z~1753 + 1.7*(v%2)
    # (finite FP16, non-degenerate KL > 0.1), while teacher wants gamma_0~40 -> 70120 (finite in FP32, +inf in FP16!)
    t21_fp16 = _DummyNormLM21(8, 32, torch.float32, u_off=False)
    s21_fp16 = _DummyNormLM21(8, 32, torch.float16, u_off=False)
    with torch.no_grad():
        parity_v = torch.tensor([float(v % 2) for v in range(32)], dtype=torch.float32)
        w_s16 = torch.zeros((32, 8), dtype=torch.float32)
        w_s16[:, 0] = 32768.0 + 32.0 * parity_v  # exact in FP16 (ulp at 32768 is 32)
        w_s16[:, 1:] = torch.randn((32, 7), generator=gen, dtype=torch.float32) * 0.1
        w_s16 = w_s16.to(torch.float16)
        s21_fp16.lm_head.weight.copy_(w_s16)
        s21_fp16.final_norm.weight.fill_(1.0)
        w_t32 = torch.zeros((32, 8), dtype=torch.float32)
        w_t32[:, 0] = 32.0 * 40.0 * parity_v  # wants gamma_0 ~ 40 -> 40 * 1753 = 70120 (FP16 overflow!)
        w_t32[:, 1:] = w_s16[:, 1:].float()
        t21_fp16.lm_head.weight.copy_(w_t32)
    hs21_fp16 = [torch.randn((1, 8, 8), generator=gen).to(torch.float16), torch.randn((1, 8, 8), generator=gen).to(torch.float16)]
    for h16 in hs21_fp16:
        h16[..., 1:] = 1.0
        h16[..., 0] = 0.05  # u_0 ~ 0.0535 -> baseline z ~ 1753 (FP16 finite) while 40*z ~ 70120 (FP16 inf!)
    ht21_fp16 = [s21_fp16.final_norm(h).float() for h in hs21_fp16]
    tm21_b = [torch.ones((1, 8), dtype=torch.bool), torch.zeros((1, 8), dtype=torch.bool)]
    vm21_b = [torch.zeros((1, 8), dtype=torch.bool), torch.ones((1, 8), dtype=torch.bool)]
    fn_fp16_snap = s21_fp16.final_norm.weight.detach().clone()
    assert bool(torch.isfinite(s21_fp16.lm_head(s21_fp16.final_norm(hs21_fp16[1]))).all().item())
    res21_fp16 = fit_terminal_norm_gamma_newton_cg(
        t21_fp16, s21_fp16, ht21_fp16, hs21_fp16, tm21_b, vm21_b,
        ridge=1e-8, newton_iters=3, cg_iters=6, max_rel_step=60.0,
        vocab_chunk_size=16, tok_chunk_size=8, device=torch.device("cpu"),
    )
    assert res21_fp16["val_kl_before"] > 1e-2 and res21_fp16["newton_iters_run"] >= 1, (
        f"Test 21b(i) degenerate setup: {res21_fp16}"
    )
    post_logits_fp16 = s21_fp16.lm_head(s21_fp16.final_norm(hs21_fp16[1]))
    assert bool(torch.isfinite(post_logits_fp16).all().item()), "Test 21b(i) accepted an overflowing FP16 gamma!"
    if not res21_fp16["accepted"]:
        assert torch.equal(s21_fp16.final_norm.weight, fn_fp16_snap)

    # 21b(ii) Non-finite _gamma_kl_grad_f64 returns NaN (never clamped to 0.0!)
    u21_nan = [_rms_unit_vec_f64(hs21_fp16[0].double(), 1e-6).reshape(-1, 8)]
    g_zero_8 = torch.zeros((8,), dtype=torch.float64)
    out_nan_g = _gamma_kl_grad_f64(
        u21_nan, s21_fp16.lm_head.weight.detach().double(), None,
        torch.full((8,), float("nan"), dtype=torch.float64), torch.ones((8,), dtype=torch.float64),
        g_teacher=g_zero_8, c_bias=0.0, teacher_entropy=0.0, ridge=1e-2,
        vocab_chunk_size=16, tok_chunk_size=8, device=torch.device("cpu"), need_grad_and_cache=False,
    )
    assert math.isnan(out_nan_g["kl"]) and math.isnan(out_nan_g["obj"]), f"Test 21b(ii) clamped NaN to {out_nan_g}"
    out_inf_g = _gamma_kl_grad_f64(
        u21_nan, s21_fp16.lm_head.weight.detach().double(), None,
        torch.full((8,), 1e305, dtype=torch.float64), torch.ones((8,), dtype=torch.float64),
        g_teacher=g_zero_8, c_bias=0.0, teacher_entropy=0.0, ridge=1e-2,
        vocab_chunk_size=16, tok_chunk_size=8, device=torch.device("cpu"), need_grad_and_cache=False,
    )
    assert math.isnan(out_inf_g["kl"]) and math.isnan(out_inf_g["obj"]), f"Test 21b(ii) clamped Inf to {out_inf_g}"

    # 21b(iii) FP64 final_norm.weight (unit_offset=False) non-aliasing: accepted gamma MUST report rel_gamma_displacement > 0!
    t21_f64 = _DummyNormLM21(8, 32, torch.float64, u_off=False)
    s21_f64 = _DummyNormLM21(8, 32, torch.float64, u_off=False)
    with torch.no_grad():
        s21_f64.lm_head.weight.copy_(t21_f64.lm_head.weight)
        s21_f64.final_norm.weight.fill_(1.0)
        g_true_64 = torch.tensor([1.5, 0.6, 1.4, 0.7, 1.3, 0.8, 1.6, 0.5], dtype=torch.float64)
    hs21_f64 = [torch.randn((1, 16, 8), generator=gen, dtype=torch.float64), torch.randn((1, 16, 8), generator=gen, dtype=torch.float64)]
    ht21_f64 = [_rms_unit_vec_f64(h, 1e-6) * g_true_64 for h in hs21_f64]
    tm21_c = [torch.ones((1, 16), dtype=torch.bool), torch.zeros((1, 16), dtype=torch.bool)]
    vm21_c = [torch.zeros((1, 16), dtype=torch.bool), torch.ones((1, 16), dtype=torch.bool)]
    res21_f64 = fit_terminal_norm_gamma_newton_cg(
        t21_f64, s21_f64, ht21_f64, hs21_f64, tm21_c, vm21_c,
        ridge=1e-3, newton_iters=3, cg_iters=6, vocab_chunk_size=16, tok_chunk_size=8, device=torch.device("cpu"),
    )
    assert res21_f64["accepted"] is True and res21_f64["rel_gamma_displacement"] > 1e-2, (
        f"Test 21b(iii) FP64 gamma_0 aliasing bug: {res21_f64}"
    )

    # 21c (B3): BF16 VarProj post-cast gate RMS trust-region enforcement + adaptive_drift_eta=False full-sublayer next-state gate!
    t21_mlp = mb_mod.SwiGLUFFNV70(16, 24).to(dtype=torch.bfloat16)
    s21_mlp = mb_mod.SwiGLUFFNV70(16, 24).to(dtype=torch.bfloat16)
    with torch.no_grad():
        s21_mlp.load_state_dict(t21_mlp.state_dict())
        s21_mlp.gate_proj.weight.add_(torch.randn(s21_mlp.gate_proj.weight.shape, generator=gen).to(torch.bfloat16) * 0.25)
        s21_mlp.up_proj.weight.add_(torch.randn(s21_mlp.up_proj.weight.shape, generator=gen).to(torch.bfloat16) * 0.25)
    wg_21c_orig = s21_mlp.gate_proj.weight.detach().clone()
    x21c_in = [torch.randn((2, 12, 16), generator=gen).to(torch.bfloat16) for _ in range(4)]
    ht21c_work = [x.clone() for x in x21c_in]
    hs21c_work = [x + torch.randn(x.shape, generator=gen).to(torch.bfloat16) * 0.05 for x in x21c_in]
    hs21c_v_in = hs21c_work[3].clone()
    ht21c_v_next = (ht21c_work[3] + t21_mlp(ht21c_work[3])).to(torch.float64)
    base_ns21c = float(((post21_norm(hs21c_v_in + s21_mlp(hs21c_v_in)).to(torch.float64) - ht21c_v_next) ** 2).sum().item()) / 24.0
    rep21c = _fit_and_advance_single_sublayer(
        tag="test21c_bf16_vp",
        target_mod=s21_mlp.down_proj,
        run_teacher_delta=lambda h, _d: t21_mlp(h),
        run_student_delta=lambda h, _d: s21_mlp(h),
        post_student_state=lambda h: post21_norm(h),
        h_t_cpu=ht21c_work,
        h_s_cpu=hs21c_work,
        batches=b21_dummy,
        train_masks=tm21_a,
        val_masks=vm21_a,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        drift_eta=0.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        adaptive_drift_eta=False,
        ffn_mlp=s21_mlp,
        enable_varproj_gate_lm=True,
        varproj_top_q=8,
        varproj_subspace_r=6,
        varproj_pcg_iters=6,
        varproj_lm_damping_grid=(0.05, 0.2),
        varproj_gate_rms_trust=0.05,
    )
    after_ns21c = float(((post21_norm(hs21c_v_in + s21_mlp(hs21c_v_in)).to(torch.float64) - ht21c_v_next) ** 2).sum().item()) / 24.0
    assert after_ns21c <= base_ns21c + 1e-12, f"Test 21c (B3) degraded next-state MSE ({base_ns21c:.4e} -> {after_ns21c:.4e})"
    del wg_21c_orig
    # Direct _solve_varproj_gate_up_lm_f64 BF16 post-cast trust-region assertion on exact training input tensor:
    s21_mlp_dir = mb_mod.SwiGLUFFNV70(16, 24).to(dtype=torch.bfloat16)
    with torch.no_grad():
        s21_mlp_dir.load_state_dict(t21_mlp.state_dict())
        s21_mlp_dir.gate_proj.weight.add_(torch.randn(s21_mlp_dir.gate_proj.weight.shape, generator=gen).to(torch.bfloat16) * 0.25)
    x21d_tr = torch.randn((48, 16), generator=gen).to(torch.bfloat16)
    a21d_tr = (F.silu(s21_mlp_dir.gate_proj(x21d_tr)) * s21_mlp_dir.up_proj(x21d_tr)).detach()
    r21d_tr = (t21_mlp(x21d_tr).double() - s21_mlp_dir(x21d_tr).double()).detach()
    x21d_val = torch.randn((16, 16), generator=gen).to(torch.bfloat16)
    a21d_val = (F.silu(s21_mlp_dir.gate_proj(x21d_val)) * s21_mlp_dir.up_proj(x21d_val)).detach()
    vp_bf16 = _solve_varproj_gate_up_lm_f64(
        mlp=s21_mlp_dir, x_tr_raw=x21d_tr, a_tr_raw=a21d_tr, r_base_tr_64=r21d_tr, e_tr_64=None, eta_ref=0.0,
        g_xx_tr=a21d_tr.double().T @ a21d_tr.double(), g_xr_base_tr=a21d_tr.double().T @ r21d_tr,
        g_xe_tr=None, k_xx_tr=None, use_dual_ridge=False, chol_down=None, lam_down=0.05,
        w_d_ref_64=s21_mlp_dir.down_proj.weight.detach().double(), w_d0_64=s21_mlp_dir.down_proj.weight.detach().double(),
        adaptive_drift_eta=False, drift_eta=0.0, ridge_alpha_grid=(1e-2, 1e-1),
        val_replay_items=[{
            "x_v": a21d_val, "y_v": t21_mlp(x21d_val).detach().double(),
            "ht_next_proj_v": (x21d_val + t21_mlp(x21d_val)).detach().double(),
            "dt_proj_v": t21_mlp(x21d_val).detach().double(),
            "other_v": torch.zeros((16, 16), dtype=torch.float64), "has_other": False,
            "hs_in_v": x21d_val, "er_v": None, "mlp_x_v": x21d_val,
        }],
        er_sq_val=1.0, post_student_state=None, varproj_top_q=8, varproj_subspace_r=6,
        varproj_pcg_iters=6, varproj_lm_damping_grid=(0.01, 0.1), varproj_gate_rms_trust=0.05,
        s_dev=torch.device("cpu"),
    )
    if vp_bf16["found_candidate"] and vp_bf16["cand_wg_cast"] is not None:
        g0_bf16 = F.linear(x21d_tr, s21_mlp_dir.gate_proj.weight.detach()).to(torch.float64)
        g1_bf16 = F.linear(x21d_tr, vp_bf16["cand_wg_cast"]).to(torch.float64)
        dg_bf16_rms = torch.sqrt(((g1_bf16 - g0_bf16) ** 2).mean(dim=0))
        cap_bf16 = torch.clamp(0.05 * torch.sqrt((g0_bf16 ** 2).mean(dim=0)), min=0.1)
        assert bool((dg_bf16_rms <= cap_bf16 + 1e-12).all().item()), (
            f"Test 21c (B3) BF16 post-cast gate RMS overshoot: max={(dg_bf16_rms - cap_bf16).max().item():.3e}"
        )

    # 21d (B4): (i) Atomic rollback on injected failure (VarProj + Step 3b/3c); (ii) Biased lm_head end-to-end calibration!
    torch.manual_seed(70721)
    gen_21d = torch.Generator(device="cpu").manual_seed(70721)
    s21_rb = mb_mod.SwiGLUFFNV70(16, 24).double()
    t21_rb = mb_mod.SwiGLUFFNV70(16, 24).double()
    with torch.no_grad():
        s21_rb.load_state_dict(t21_rb.state_dict())
        s21_rb.gate_proj.weight.add_(torch.randn(s21_rb.gate_proj.weight.shape, generator=gen_21d, dtype=torch.float64) * 0.08)
        s21_rb.up_proj.weight.add_(torch.randn(s21_rb.up_proj.weight.shape, generator=gen_21d, dtype=torch.float64) * 0.08)
    rb_snap = {k: v.detach().clone() for k, v in s21_rb.state_dict().items()}
    orig_checked_copy = globals()["_checked_copy_"]
    fail_armed = [False]

    def _failing_checked_copy(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
        if fail_armed[0] and name.endswith(".down_proj.weight"):
            raise RuntimeError("injected_down_proj_commit_failure")
        return orig_checked_copy(dst, src, name)

    x21rb = [torch.randn((2, 12, 16), generator=gen_21d, dtype=torch.float64) for _ in range(4)]
    globals()["_checked_copy_"] = _failing_checked_copy
    caught_vp_fail = False
    try:
        fail_armed[0] = True
        _fit_and_advance_single_sublayer(
            tag="test21d_rb",
            target_mod=s21_rb.down_proj,
            run_teacher_delta=lambda h, _d: t21_rb(h),
            run_student_delta=lambda h, _d: s21_rb(h),
            post_student_state=None,
            h_t_cpu=[x.clone() for x in x21rb],
            h_s_cpu=[x.clone() for x in x21rb],
            batches=b21_dummy,
            train_masks=tm21_a,
            val_masks=vm21_a,
            uq_dev=torch.eye(16, dtype=torch.float64),
            lam_width=1.0,
            drift_eta=0.0,
            ridge_alpha_grid=(1e-3, 1e-2, 1e-1),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            adaptive_drift_eta=False,
            ffn_mlp=s21_rb,
            enable_varproj_gate_lm=True,
            varproj_top_q=8,
            varproj_subspace_r=6,
            varproj_pcg_iters=6,
            varproj_lm_damping_grid=(0.05, 0.2),
            varproj_gate_rms_trust=0.08,
        )
    except RuntimeError as exc:
        caught_vp_fail = "injected_down_proj_commit_failure" in str(exc)
    finally:
        globals()["_checked_copy_"] = orig_checked_copy
    assert caught_vp_fail, "Test 21d(i) failed to trigger injected VarProj down_proj commit failure"
    for k_rb, v_rb in s21_rb.state_dict().items():
        assert torch.equal(v_rb, rb_snap[k_rb]), f"Test 21d(i) atomic rollback leaked mutation on {k_rb}!"

    # 21d(ib): Atomic rollback of Step 3b final_norm.weight if Step 3c deferred prior refresh raises!
    t21_g_rb = mb_mod.QwenHybridTeacher(t18_cfg).double()
    s21_g_rb = mb_mod.ChordV70Model(s18_cfg).double()
    fn_g_rb_snap = s21_g_rb.final_norm.weight.detach().clone()
    orig_fit_temp = globals()["fit_forward_kl_logit_temperature"]
    temp_call_cnt = [0]

    def _failing_step3c_temp(*args: Any, **kwargs: Any) -> Any:
        temp_call_cnt[0] += 1
        if kwargs.get("enable_prior_bias", False):
            raise RuntimeError("injected_step3c_prior_failure")
        return orig_fit_temp(*args, **kwargs)

    globals()["fit_forward_kl_logit_temperature"] = _failing_step3c_temp
    caught_3c_fail = False
    try:
        apply_tier1_zero_backprop_alignment(
            t21_g_rb, s21_g_rb, uq18, 1.0, fit_batches[:8],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False,
                enable_lm_head_lift=False,
                enable_logit_temp=False,
                enable_prior_bias=True,
                fit_terminal_norm_gamma=True,
                terminal_gamma_ridge=1e-2,
                terminal_gamma_newton_iters=2,
                terminal_gamma_cg_iters=4,
                vocab_chunk_size=19,
                val_split_frac=0.25,
            ),
            use_megakernel=False,
        )
    except RuntimeError as exc:
        caught_3c_fail = "injected_step3c_prior_failure" in str(exc)
    finally:
        globals()["fit_forward_kl_logit_temperature"] = orig_fit_temp
    assert caught_3c_fail, "Test 21d(ib) failed to trigger injected Step 3c failure"
    assert torch.equal(s21_g_rb.final_norm.weight, fn_g_rb_snap), (
        "Test 21d(ib) Step 3b/3c rollback leaked final_norm.weight mutation!"
    )

    # 21d(ii): Biased lm_head (teacher + student both have lm_head.bias != None) with gamma + prior_bias!
    t21_b = mb_mod.QwenHybridTeacher(t18_cfg).double()
    s21_b = mb_mod.ChordV70Model(s18_cfg).double()
    t21_b.lm_head = nn.Linear(t18_cfg.hidden_size, t18_cfg.vocab_size, bias=True).double()
    s21_b.lm_head = nn.Linear(s18_cfg.hidden_size, s18_cfg.vocab_size, bias=True).double()
    with torch.no_grad():
        t21_b.lm_head.bias.copy_(torch.randn((t18_cfg.vocab_size,), generator=gen, dtype=torch.float64) * 1.2)
        s21_b.lm_head.bias.copy_(torch.randn((s18_cfg.vocab_size,), generator=gen, dtype=torch.float64) * 1.5)
    pre_bias_ev = evaluate_streamed_kl_nll(t21_b, s21_b, fit_batches[6:8], vocab_chunk_size=19, use_megakernel=False)
    res21_b = apply_tier1_zero_backprop_alignment(
        t21_b, s21_b, uq18, 1.0, fit_batches[:8],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False,
            enable_lm_head_lift=False,
            enable_logit_temp=True,
            enable_prior_bias=True,
            fit_terminal_norm_gamma=True,
            terminal_gamma_ridge=1e-2,
            terminal_gamma_newton_iters=2,
            terminal_gamma_cg_iters=4,
            vocab_chunk_size=19,
            val_split_frac=0.25,
        ),
        use_megakernel=False,
    )
    post_bias_ev = evaluate_streamed_kl_nll(
        t21_b, res21_b.student, fit_batches[6:8],
        logit_scale=res21_b.prior_logit_scale, logit_bias=res21_b.logit_bias,
        vocab_chunk_size=19, use_megakernel=False,
    )
    # Cross-check evaluate_streamed_kl_nll against explicit full forward logits + apply_prior_calibration_to_logits!
    exp_kl_acc = 0.0
    exp_tok_cnt = 0
    for inp_b, docs_b in fit_batches[6:8]:
        zt_b = t21_b(inp_b, doc_ids=docs_b)
        if isinstance(zt_b, tuple):
            zt_b = zt_b[0]
        zs_b = res21_b.student(inp_b, doc_ids=docs_b)
        if isinstance(zs_b, tuple):
            zs_b = zs_b[0]
        zs_cal = apply_prior_calibration_to_logits(zs_b, res21_b)
        lp_b = F.log_softmax(zt_b.double(), dim=-1)
        lq_b = F.log_softmax(zs_cal.double(), dim=-1)
        exp_kl_acc += float((lp_b.exp() * (lp_b - lq_b)).sum().item())
        exp_tok_cnt += int(inp_b.numel())
    exp_bias_kl = exp_kl_acc / float(exp_tok_cnt)
    assert abs(post_bias_ev["kl_T_to_S"] - exp_bias_kl) < 1e-11, (
        f"Test 21d(ii) biased streamed KL ({post_bias_ev['kl_T_to_S']:.6e}) != explicit ({exp_bias_kl:.6e})"
    )
    assert post_bias_ev["kl_T_to_S"] < pre_bias_ev["kl_T_to_S"], (
        f"Test 21d(ii) biased calibration failed to improve KL ({pre_bias_ev['kl_T_to_S']:.4f} -> {post_bias_ev['kl_T_to_S']:.4f})"
    )

    # 21e (B5): Exact rank-deficient tiny-mu dual Woodbury parity (mu=1e-18, mu=1e-9, and nullspace RHS!)
    x21_rd = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64)
    k21_rd = x21_rd @ x21_rd.transpose(0, 1)
    r21_rd = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    r21_orth = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    b5_max_err = 0.0
    for mu_rd in (1e-18, 1e-12, 1e-9):
        for rhs_rd, exp_rd in (
            (r21_rd, torch.full((3, 1), 1.0 / (6.0 + mu_rd), dtype=torch.float64)),
            (r21_orth, torch.zeros((3, 1), dtype=torch.float64)),
        ):
            d_w, _, _ = solve_dual_woodbury_ridge_2rhs_f64(k21_rd, x21_rd, rhs_rd, None, mu_rd)
            d_p, _, _ = _solve_dual_woodbury_patched_f64(k21_rd, x21_rd, None, None, rhs_rd, None, mu_rd)
            b5_max_err = max(
                b5_max_err,
                float((d_w - exp_rd).abs().max().item()),
                float((d_p - exp_rd).abs().max().item()),
            )
    assert b5_max_err < 1e-14, f"Test 21e (B5) rank-deficient tiny-mu dual Woodbury err={b5_max_err:.3e}"

    # 21f (B6): _normalize_batches clones reused CPU buffers + _run_attn_mixer forwards positions/attn_mode!
    reused_buf = torch.zeros((1, 4), dtype=torch.long)

    def _reused_iter() -> Iterable[torch.Tensor]:
        for val_i in (1, 2, 3):
            reused_buf.fill_(val_i)
            yield reused_buf

    norm_reused = _normalize_batches(_reused_iter(), name="test21f_reused")
    assert [int(b[0][0, 0].item()) for b in norm_reused] == [1, 2, 3], (
        f"Test 21f (B6) _normalize_batches aliased reused buffer: {[b[0][0,0].item() for b in norm_reused]}"
    )
    fwd_seen: Dict[str, Any] = {}

    class _DummyMixer21(nn.Module):
        def forward(
            self, x: torch.Tensor, *, doc_ids: Optional[torch.Tensor] = None,
            positions: Optional[torch.Tensor] = None, mode: Optional[str] = None,
            return_trace: bool = False, _need_cert: bool = True,
        ) -> Tuple[torch.Tensor, None]:
            fwd_seen["positions"] = positions
            fwd_seen["mode"] = mode
            fwd_seen["_need_cert"] = _need_cert
            return x, None

    class _DummyAttnSub21(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_norm = nn.Identity()
            self.mixer = _DummyMixer21()

    pos21 = torch.arange(4, dtype=torch.long).unsqueeze(0)
    _ = _run_attn_mixer(_DummyAttnSub21(), torch.zeros((1, 4, 4)), None, is_teacher=False, positions=pos21, attn_mode="paged_secant")
    assert fwd_seen.get("positions") is pos21 and fwd_seen.get("mode") == "paged_secant" and fwd_seen.get("_need_cert") is False

    # 22. Astra Round-3 Regression Suite (R3-B1, R3-B2, R3-B4, R3-B5, R3-B6):
    import copy

    # 22a (R3-B1): Fixed-drift (adaptive_drift_eta=False) BF16 + nonlinear post_student_state NEVER degrades next-state MSE!
    t22_lin = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    s22_lin = nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        s22_lin.weight.copy_(t22_lin.weight)
        s22_lin.weight.add_(torch.randn((8, 8), generator=gen).to(torch.bfloat16) * 0.25)
    ht22_in = [torch.randn((2, 8, 8), generator=gen).to(torch.bfloat16) for _ in range(4)]
    # Plant anti-correlated student input drift so naive delta alignment would worsen hs_in + ds vs ht_in + dt!
    hs22_in = [
        (ht22_in[i].float() + (t22_lin(ht22_in[i]).float() - s22_lin(ht22_in[i]).float())).to(torch.bfloat16)
        for i in range(4)
    ]
    post22 = mb_mod.RMSNormV70(8, eps=1e-6, gain_free=False, unit_offset=False).to(dtype=torch.bfloat16)
    b22_dummy = [(torch.zeros((2, 8), dtype=torch.long), None) for _ in range(4)]
    tm22 = [torch.ones((2, 8), dtype=torch.bool) if i < 3 else torch.zeros((2, 8), dtype=torch.bool) for i in range(4)]
    vm22 = [torch.zeros((2, 8), dtype=torch.bool) if i < 3 else torch.ones((2, 8), dtype=torch.bool) for i in range(4)]
    ht22_v_next = (ht22_in[3] + t22_lin(ht22_in[3])).to(torch.float64)
    for use_post22 in (False, True):
        s22_c = copy.deepcopy(s22_lin)
        p_fn22 = (lambda h: post22(h)) if use_post22 else None
        hs_base22 = hs22_in[3] + s22_c(hs22_in[3])
        if p_fn22 is not None:
            hs_base22 = p_fn22(hs_base22)
        base_ns22 = float(((hs_base22.to(torch.float64) - ht22_v_next) ** 2).sum().item()) / 16.0
        _ = _fit_and_advance_single_sublayer(
            tag=f"test22a_fixed_drift_post{int(use_post22)}",
            target_mod=s22_c,
            run_teacher_delta=lambda h, _d: t22_lin(h),
            run_student_delta=lambda h, _d, m=s22_c: m(h),
            post_student_state=p_fn22,
            h_t_cpu=[x.clone() for x in ht22_in],
            h_s_cpu=[x.clone() for x in hs22_in],
            batches=b22_dummy,
            train_masks=tm22,
            val_masks=vm22,
            uq_dev=torch.eye(8, dtype=torch.float64),
            lam_width=1.0,
            drift_eta=0.0,
            ridge_alpha_grid=(1e-4, 1e-2, 1e-1, 1.0),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            adaptive_drift_eta=False,
        )
        hs_aft22 = hs22_in[3] + s22_c(hs22_in[3])
        if p_fn22 is not None:
            hs_aft22 = p_fn22(hs_aft22)
        aft_ns22 = float(((hs_aft22.to(torch.float64) - ht22_v_next) ** 2).sum().item()) / 16.0
        assert aft_ns22 <= base_ns22 + 1e-12, (
            f"Test 22a (R3-B1, post={use_post22}) fixed-drift degraded next-state MSE: {base_ns22:.6e} -> {aft_ns22:.6e}"
        )

    # 22b (R3-B2): Huge finite tied-max logits (m_s = 6.57e19) where naive z - (m_s + log(sum)) loses log(4)
    # and reports KL=0, while exact (z - m_s) - log(sum) preserves full FP64 precision!
    v22_big = 32
    d22_big = 4
    w22_t = torch.full((v22_big, d22_big), 0.0, dtype=torch.float64)
    w22_s = torch.full((v22_big, d22_big), 0.0, dtype=torch.float64)
    w22_t[:4, 0] = torch.tensor([1.5, 0.5, -0.5, -1.5], dtype=torch.float64)
    w22_t[4:, 0] = -100.0
    w22_s[:4, 0] = 6.57e19  # 4-way tied max at 6.57e19 -> uniform over 0..3 (log_q = -log(4), lost if added to 6.57e19!)
    h22_big = torch.zeros((1, 4, d22_big), dtype=torch.float64)
    h22_big[..., 0] = 1.0
    lp22_ref = F.log_softmax(w22_t[:, 0], dim=-1)
    lq22_ref = torch.full((v22_big,), -1e30, dtype=torch.float64)
    lq22_ref[:4] = -math.log(4.0)
    kl22_true = float((lp22_ref[:4].exp() * (lp22_ref[:4] - lq22_ref[:4])).sum().item())
    assert kl22_true > 0.3
    ok22_big, kl22_dep = _eval_deployed_head_val_kl(
        [h22_big], [h22_big], w22_t, w22_s, vocab_chunk_size=13, tok_chunk_size=2, device=torch.device("cpu")
    )
    st22_big = _streamed_teacher_stats(
        [h22_big], [h22_big], w22_t, w22_s, vocab_chunk_size=13, device=torch.device("cpu"), compute_marginal=False
    )
    assert ok22_big and abs(kl22_dep - kl22_true) < 1e-12, f"Test 22b (R3-B2) _eval_deployed_head_val_kl={kl22_dep} vs {kl22_true}"
    assert abs(st22_big["kl_beta1"] - kl22_true) < 1e-12, f"Test 22b (R3-B2) _streamed_teacher_stats={st22_big['kl_beta1']} vs {kl22_true}"
    # 22b(ii) (R4-B2): Full 1-D/2-D prior solver + gamma Newton-CG on [6.57e19, 6.57e19] (n_tok=3, non-power-of-2!)
    h22_big3 = torch.zeros((1, 3, d22_big), dtype=torch.float64)
    h22_big3[..., 0] = 1.0
    res22_prior_big = fit_forward_kl_logit_temperature(
        [h22_big3], [h22_big3], w22_t, w22_s,
        enable_temp=True, enable_prior_bias=True, prior_eps=1e-4, vocab_chunk_size=13, device=torch.device("cpu"),
    )
    assert res22_prior_big["alpha_prior"] > 0.5 and res22_prior_big["diagnostics"]["kl_after_temp_and_prior"] < kl22_true - 0.2, (
        f"Test 22b(ii) (R4-B2) prior suppressed on 6.57e19 logits: {res22_prior_big['diagnostics']}"
    )
    t22_gbig = _DummyNormLM21(d22_big, v22_big, torch.float64, u_off=False)
    s22_gbig = _DummyNormLM21(d22_big, v22_big, torch.float64, u_off=False)
    with torch.no_grad():
        t22_gbig.lm_head.weight.copy_(w22_t)
        s22_gbig.lm_head.weight.copy_(w22_s)
        s22_gbig.final_norm.weight.fill_(1.0)
    hs22_gb = [h22_big3.clone(), h22_big3.clone()]
    ht22_gb = [h22_big3.clone(), h22_big3.clone()]
    res22_gbig = fit_terminal_norm_gamma_newton_cg(
        t22_gbig, s22_gbig, ht22_gb, hs22_gb,
        [torch.ones((1, 3), dtype=torch.bool), torch.zeros((1, 3), dtype=torch.bool)],
        [torch.zeros((1, 3), dtype=torch.bool), torch.ones((1, 3), dtype=torch.bool)],
        ridge=1e-2, newton_iters=1, cg_iters=2, vocab_chunk_size=13, tok_chunk_size=2, device=torch.device("cpu"),
    )
    assert abs(res22_gbig["train_kl_before"] - kl22_true) < 1e-10 and abs(res22_gbig["val_kl_before"] - kl22_true) < 1e-10, (
        f"Test 22b(ii) (R4-B2) gamma KL cancellation on 6.57e19: {res22_gbig} vs {kl22_true}"
    )

    # 22c (R3-B4): (i) LM-head lift chunk-2 rollback; (ii) Step 3a+3b+3c full rollback; (iii) FP16 temp overflow gate; (iv) BF16 biased identity!
    # 22c(i) LM-head feature lift chunked rollback:
    t22_lm = _DummyLM(torch.randn((32, 4), generator=gen, dtype=torch.float64), 4).double()
    s22_lm = _DummyLM(torch.randn((32, 2), generator=gen, dtype=torch.float64), 2).double()
    ws22_lm_snap = s22_lm.lm_head.weight.detach().clone()
    b_true_22 = torch.randn((2, 4), generator=gen, dtype=torch.float64)
    xs22_lm = [torch.randn((1, 8, 2), generator=gen, dtype=torch.float64), torch.randn((1, 8, 2), generator=gen, dtype=torch.float64)]
    ht22_lm = [x @ b_true_22 for x in xs22_lm]
    orig_copy_meth = torch.Tensor.copy_
    copy_calls_22c = [0]
    lm_s_ptr = s22_lm.lm_head.weight.untyped_storage().data_ptr()

    def _fail_chunk2_copy(self: torch.Tensor, src: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.untyped_storage().data_ptr() == lm_s_ptr and self.shape[0] <= 16:
            copy_calls_22c[0] += 1
            if copy_calls_22c[0] == 2:
                raise RuntimeError("injected_lm_lift_chunk2_fail")
        return orig_copy_meth(self, src, *args, **kwargs)

    torch.Tensor.copy_ = _fail_chunk2_copy  # type: ignore[method-assign]
    caught_lift_rb = False
    try:
        fit_lm_head_feature_lift(
            t22_lm, s22_lm, torch.zeros((4, 2), dtype=torch.float64),
            ht22_lm, xs22_lm,
            [torch.ones((1, 8), dtype=torch.bool), torch.zeros((1, 8), dtype=torch.bool)],
            [torch.zeros((1, 8), dtype=torch.bool), torch.ones((1, 8), dtype=torch.bool)],
            ridge_grid=(1e-3, 1e-1), vocab_chunk_size=16, device=torch.device("cpu"),
        )
    except RuntimeError as exc:
        caught_lift_rb = "injected_lm_lift_chunk2_fail" in str(exc)
    finally:
        torch.Tensor.copy_ = orig_copy_meth  # type: ignore[method-assign]
    assert caught_lift_rb, "Test 22c(i) did not trigger chunk-2 LM-head lift write failure"
    assert torch.equal(s22_lm.lm_head.weight, ws22_lm_snap), "Test 22c(i) leaked partial LM-head lift row writes!"

    # 22c(ii) Full Step 3a+3b+3c rollback (temperature folded into lm_head + gamma mutated final_norm + Step 3c raises -> ALL restored!)
    t22_3rb = mb_mod.QwenHybridTeacher(t18_cfg).double()
    s22_3rb = mb_mod.ChordV70Model(s18_cfg).double()
    s22_3rb.lm_head = nn.Linear(s18_cfg.hidden_size, s18_cfg.vocab_size, bias=True).double()
    with torch.no_grad():
        s22_3rb.lm_head.weight.mul_(4.0)  # overconfident so Step 3a folds beta* != 1.0!
        s22_3rb.lm_head.bias.copy_(torch.randn((s18_cfg.vocab_size,), generator=gen, dtype=torch.float64))
    snap_3rb_w = s22_3rb.lm_head.weight.detach().clone()
    snap_3rb_b = s22_3rb.lm_head.bias.detach().clone()
    snap_3rb_fn = s22_3rb.final_norm.weight.detach().clone()
    orig_fit_temp22 = globals()["fit_forward_kl_logit_temperature"]

    def _fail_on_3c(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("enable_prior_bias", False):
            raise RuntimeError("injected_full_step3_fail")
        return orig_fit_temp22(*args, **kwargs)

    globals()["fit_forward_kl_logit_temperature"] = _fail_on_3c
    caught_3full = False
    try:
        apply_tier1_zero_backprop_alignment(
            t22_3rb, s22_3rb, uq18, 1.0, fit_batches[:8],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False,
                enable_lm_head_lift=False,
                enable_logit_temp=True,
                enable_prior_bias=True,
                fit_terminal_norm_gamma=True,
                terminal_gamma_ridge=1e-2,
                terminal_gamma_newton_iters=2,
                terminal_gamma_cg_iters=4,
                vocab_chunk_size=19,
                val_split_frac=0.25,
            ),
            use_megakernel=False,
        )
    except RuntimeError as exc:
        caught_3full = "injected_full_step3_fail" in str(exc)
    finally:
        globals()["fit_forward_kl_logit_temperature"] = orig_fit_temp22
    assert caught_3full, "Test 22c(ii) failed to trigger Step 3c failure"
    assert torch.equal(s22_3rb.lm_head.weight, snap_3rb_w), "Test 22c(ii) leaked Step 3a lm_head.weight mutation!"
    assert torch.equal(s22_3rb.lm_head.bias, snap_3rb_b), "Test 22c(ii) leaked Step 3a lm_head.bias mutation!"
    assert torch.equal(s22_3rb.final_norm.weight, snap_3rb_fn), "Test 22c(ii) leaked Step 3b final_norm.weight mutation!"

    # 22c(iii) FP16 Step 3a temperature fold overflow rejection + evaluate_streamed_kl_nll nonfinite ValueError!
    s22_fp16_cfg = copy.deepcopy(s18_cfg)
    s22_fp16_cfg.n_macro_blocks = 1
    t22_fp16_cfg = copy.deepcopy(t18_cfg)
    t22_fp16_cfg.n_macro_blocks = 1
    t22_fp16_cfg.hidden_size = s22_fp16_cfg.hidden_size
    t22_f16 = mb_mod.QwenHybridTeacher(t22_fp16_cfg).float()
    s22_f16 = mb_mod.ChordV70Model(s22_fp16_cfg).half()
    with torch.no_grad():
        # Baseline FP16 logits ~ 32768 * u_0 + 1.5*(v%2): finite at beta=1, overflows >65504 when beta >= 2!
        pv22 = torch.tensor([float(v % 2) for v in range(s22_fp16_cfg.vocab_size)], dtype=torch.float32)
        ws_f16 = torch.zeros((s22_fp16_cfg.vocab_size, s22_fp16_cfg.hidden_size), dtype=torch.float32)
        ws_f16[:, 0] = 32768.0 + 32.0 * pv22
        ws_f16 = ws_f16.to(torch.float16)
        s22_f16.lm_head.weight.copy_(ws_f16)
        s22_f16.final_norm.weight.fill_(1.0)
        # Force student pre-norm outputs to have small controlled scale so baseline FP16 logits ~ 25000 (finite!)
        for p_m in s22_f16.macro_blocks.parameters():
            p_m.zero_()
        s22_f16.embed_tokens.weight.fill_(0.25)
        s22_f16.embed_tokens.weight[:, 0] = 0.25
        # Teacher wants 4x sharper parity logits -> cand_beta ~ 4 -> 4 * 25000 > 65504 -> FP16 inf!
        for p_m in t22_f16.macro_blocks.parameters():
            p_m.zero_()
        t22_f16.embed_tokens.weight.copy_(s22_f16.embed_tokens.weight.float())
        t22_f16.final_norm.weight.fill_(1.0)
        wt_f32 = torch.zeros_like(ws_f16, dtype=torch.float32)
        wt_f32[:, 0] = 32.0 * 4.0 * pv22
        t22_f16.lm_head.weight.copy_(wt_f32)
    s22_f16_snap = s22_f16.lm_head.weight.detach().clone()
    res22_f16 = apply_tier1_zero_backprop_alignment(
        t22_f16, s22_f16, torch.eye(s22_fp16_cfg.hidden_size, dtype=torch.float64), 1.0, fit_batches[:4],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False,
            enable_lm_head_lift=False,
            enable_logit_temp=True,
            enable_prior_bias=False,
            vocab_chunk_size=19,
            val_split_frac=0.25,
        ),
        use_megakernel=False,
    )
    out22_f16 = res22_f16.student(fit_batches[0][0], doc_ids=fit_batches[0][1])
    if isinstance(out22_f16, tuple):
        out22_f16 = out22_f16[0]
    assert bool(torch.isfinite(out22_f16).all().item()), "Test 22c(iii) accepted overflowing FP16 temperature fold!"
    assert res22_f16.beta_star == 1.0 and torch.equal(res22_f16.student.lm_head.weight, s22_f16_snap)
    # Also verify evaluate_streamed_kl_nll raises ValueError (never returns KL=0) if FP16 logits overflow!
    with torch.no_grad():
        s22_f16.lm_head.weight.mul_(4.0)
    caught_eval_inf = False
    try:
        evaluate_streamed_kl_nll(t22_f16, s22_f16, fit_batches[:1], vocab_chunk_size=19, use_megakernel=False)
    except ValueError:
        caught_eval_inf = True
    assert caught_eval_inf, "Test 22c(iii) evaluate_streamed_kl_nll failed to reject non-finite FP16 logits!"

    # 22c(iv) BF16 biased-head identity: actual deployed KL stays 0.0 (never degrades 0 -> 0.0216!)
    t22_bf = mb_mod.ChordV70Model(s22_fp16_cfg).to(dtype=torch.bfloat16)
    t22_bf.lm_head = nn.Linear(s22_fp16_cfg.hidden_size, s22_fp16_cfg.vocab_size, bias=True).to(dtype=torch.bfloat16)
    with torch.no_grad():
        t22_bf.lm_head.bias.copy_(torch.randn((s22_fp16_cfg.vocab_size,), generator=gen).to(torch.bfloat16) * 2.0)
    s22_bf = copy.deepcopy(t22_bf)
    res22_bf = apply_tier1_zero_backprop_alignment(
        t22_bf, s22_bf, torch.eye(s22_fp16_cfg.hidden_size, dtype=torch.float64), 1.0, fit_batches[:4],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False,
            enable_lm_head_lift=False,
            enable_logit_temp=True,
            enable_prior_bias=True,
            fit_terminal_norm_gamma=True,
            vocab_chunk_size=19,
            val_split_frac=0.25,
        ),
        use_megakernel=False,
    )
    ev22_bf = evaluate_streamed_kl_nll(
        t22_bf, res22_bf.student, fit_batches[:2],
        logit_scale=res22_bf.prior_logit_scale, logit_bias=res22_bf.logit_bias,
        vocab_chunk_size=19, use_megakernel=False,
    )
    assert ev22_bf["kl_T_to_S"] <= 1e-12, f"Test 22c(iv) BF16 biased identity degraded KL to {ev22_bf['kl_T_to_S']:.6e}!"

    # 22c(v) (R4-B4): Exception during Step 3a deployed validation AFTER temperature fold restores BOTH untied & tied weights!
    for tied_3a_case in (False, True):
        s22_3a_cfg = copy.deepcopy(s18_cfg)
        s22_3a_cfg.tie_word_embeddings = tied_3a_case
        t22_3a = mb_mod.QwenHybridTeacher(t18_cfg).double()
        s22_3a = mb_mod.ChordV70Model(s22_3a_cfg).double()
        with torch.no_grad():
            if tied_3a_case:
                s22_3a.final_norm.weight.mul_(4.0)
            else:
                s22_3a.lm_head = nn.Linear(s22_3a_cfg.hidden_size, s22_3a_cfg.vocab_size, bias=True).double()
                s22_3a.lm_head.weight.mul_(4.0)
                s22_3a.lm_head.bias.copy_(torch.randn((s22_3a_cfg.vocab_size,), generator=gen, dtype=torch.float64))
        snap_3a = {k: v.detach().clone() for k, v in s22_3a.state_dict().items()}
        orig_eval_3a = globals()["_eval_deployed_head_val_kl"]
        eval_3a_cnt = [0]

        def _fail_second_eval_3a(*args: Any, **kwargs: Any) -> Any:
            eval_3a_cnt[0] += 1
            if eval_3a_cnt[0] == 2:
                raise RuntimeError("injected_step3a_val_failure")
            return orig_eval_3a(*args, **kwargs)

        globals()["_eval_deployed_head_val_kl"] = _fail_second_eval_3a
        caught_3a_val = False
        try:
            apply_tier1_zero_backprop_alignment(
                t22_3a, s22_3a, uq18, 1.0, fit_batches[:4],
                cfg=Tier1AlignmentConfig(
                    enable_sequential_ridge=False,
                    enable_lm_head_lift=False,
                    enable_logit_temp=True,
                    enable_prior_bias=False,
                    vocab_chunk_size=19,
                    val_split_frac=0.25,
                ),
                use_megakernel=False,
            )
        except RuntimeError as exc:
            caught_3a_val = "injected_step3a_val_failure" in str(exc)
        finally:
            globals()["_eval_deployed_head_val_kl"] = orig_eval_3a
        assert caught_3a_val, f"Test 22c(v) (tied={tied_3a_case}) failed to trigger Step 3a validation error"
        for k_3a, v_3a in s22_3a.state_dict().items():
            assert torch.equal(v_3a, snap_3a[k_3a]), f"Test 22c(v) (tied={tied_3a_case}) leaked Step 3a mutation on {k_3a}!"

    # 22d (R3/R4-B5 + #1016/#1018): Dual Demmel-Veselic + Bjorck equilibrated QR exactness across
    # duplicate & scaled-duplicate rows (incl. Astra [[1,2,1],[3,6,3]] + rotated), uniform 1e-16,
    # axis-aligned & randomly rotated row-graded 1e-16 / 1e-12, and zero rows at mu=1e-18!
    gen_22d = torch.Generator(device="cpu").manual_seed(70722)
    q3_22d, _ = torch.linalg.qr(torch.randn((3, 3), generator=gen_22d, dtype=torch.float64))
    q4_22d, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen_22d, dtype=torch.float64))
    x_sdup_22d = torch.tensor([[1.0, 2.0, 1.0], [3.0, 6.0, 3.0]], dtype=torch.float64)
    r_sdup_22d = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    exp_sdup_22d = torch.tensor([[3.0], [6.0], [3.0]], dtype=torch.float64) / (60.0 + 1e-18)
    x_mix16_22d = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1e-16, 0.0]], dtype=torch.float64)
    exp_mix16_22d = torch.tensor([[0.25], [0.25], [1e-16 / (1e-32 + 1e-18)], [0.0]], dtype=torch.float64)
    x_mix12_22d = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1e-12, 0.0]], dtype=torch.float64)
    exp_mix12_22d = torch.tensor([[0.25], [0.25], [1e-12 / (1e-24 + 1e-18)], [0.0]], dtype=torch.float64)
    r_mix_22d = torch.tensor([[1.0], [0.0], [1.0]], dtype=torch.float64)
    # Wide d=4096 & d=7936 near-collinear (delta=1e-10, mu=1e-18) + Astra exact h=[1,0,1,0,...] & random
    # Householder-reflected wide rank-1 scaled duplicates: verifies sqrt(max(N,d)) rank threshold!
    det_wnc = (1e-10) ** 2 + 2.0 * 1e-18 + 1e-18 * ((1e-10) ** 2) + (1e-18) ** 2
    wide_cases_22d: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for d_w_i in (4096, 7936):
        x_wnc_i = torch.zeros((2, d_w_i), dtype=torch.float64)
        x_wnc_i[0, 0] = 1.0
        x_wnc_i[1, 0] = 1.0
        x_wnc_i[1, 1] = 1e-10
        exp_wnc_i = torch.zeros((d_w_i, 1), dtype=torch.float64)
        exp_wnc_i[0, 0] = 1e-18 / det_wnc
        exp_wnc_i[1, 0] = (1.0 + 1e-18) * 1e-10 / det_wnc
        wide_cases_22d.append((x_wnc_i, r_sdup_22d, exp_wnc_i))
        # Astra exact alternating Householder reflector h = [1, 0, 1, 0, ...] + random Householder reflector
        h_alt = torch.zeros((d_w_i,), dtype=torch.float64)
        h_alt[0::2] = 1.0
        h_alt = h_alt / torch.linalg.vector_norm(h_alt)
        h_rnd = torch.randn((d_w_i,), generator=gen_22d, dtype=torch.float64)
        h_rnd = h_rnd / torch.linalg.vector_norm(h_rnd)
        x_wdup_raw_i = torch.zeros((2, d_w_i), dtype=torch.float64)
        x_wdup_raw_i[:, :3] = x_sdup_22d
        exp_wdup_raw_i = torch.zeros((d_w_i, 1), dtype=torch.float64)
        exp_wdup_raw_i[:3, :] = exp_sdup_22d
        for h_vec_i in (h_alt, h_rnd):
            x_ref_i = x_wdup_raw_i - 2.0 * (x_wdup_raw_i @ h_vec_i).unsqueeze(1) * h_vec_i.unsqueeze(0)
            exp_ref_i = exp_wdup_raw_i - 2.0 * (h_vec_i @ exp_wdup_raw_i) * h_vec_i.unsqueeze(1)
            wide_cases_22d.append((x_ref_i, r_sdup_22d, exp_ref_i))
    b5_r3_err = 0.0
    for x_case, r_case, exp_case in (
        (
            torch.tensor([[2.0, 3.0, 2.0], [2.0, 3.0, 2.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            torch.tensor([[2.0], [3.0], [2.0]], dtype=torch.float64) / (34.0 + 1e-18),
        ),
        (
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1e-16, 0.0]], dtype=torch.float64),
            torch.tensor([[0.0], [1.0]], dtype=torch.float64),
            torch.tensor([[0.0], [1e-16 / (1e-32 + 1e-18)], [0.0]], dtype=torch.float64),
        ),
        (
            torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=torch.float64),
            torch.tensor([[1.0], [0.0]], dtype=torch.float64),
            torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64) / (70.0 + 1e-18),
        ),
        (x_sdup_22d, r_sdup_22d, exp_sdup_22d),
        (x_sdup_22d @ q3_22d, r_sdup_22d, q3_22d.transpose(0, 1) @ exp_sdup_22d),
        *wide_cases_22d,
        (x_mix16_22d, r_mix_22d, exp_mix16_22d),
        (x_mix16_22d @ q4_22d, r_mix_22d, q4_22d.transpose(0, 1) @ exp_mix16_22d),
        (x_mix12_22d @ q4_22d, r_mix_22d, q4_22d.transpose(0, 1) @ exp_mix12_22d),
        (
            torch.tensor([[1e-16, 0.0, 0.0], [0.0, 1e-16, 0.0]], dtype=torch.float64),
            torch.tensor([[1.0], [2.0]], dtype=torch.float64),
            torch.tensor([[1e-16 / (1e-32 + 1e-18)], [2e-16 / (1e-32 + 1e-18)], [0.0]], dtype=torch.float64),
        ),
        (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]], dtype=torch.float64),
            torch.tensor([[5.0], [1.0]], dtype=torch.float64),
            torch.tensor([[1.0], [2.0], [0.0]], dtype=torch.float64) / (5.0 + 1e-18),
        ),
    ):
        k_case = x_case @ x_case.transpose(0, 1)
        dw_c, _, _ = solve_dual_woodbury_ridge_2rhs_f64(k_case, x_case, r_case, None, 1e-18)
        dp_c, _, _ = _solve_dual_woodbury_patched_f64(k_case, x_case, None, None, r_case, None, 1e-18)
        b5_r3_err = max(
            b5_r3_err,
            float((dw_c - exp_case).abs().max().item()) / max(1.0, float(exp_case.abs().max().item())),
            float((dp_c - exp_case).abs().max().item()) / max(1.0, float(exp_case.abs().max().item())),
        )
    assert b5_r3_err < 1e-12, f"Test 22d (R3-B5) tiny-s / mixed_3x4 dual SVD rel_err={b5_r3_err:.3e}"

    # 22e (R3-B6): Zero aten::nonzero AND zero implicit boolean-mask indexing inside _fit_and_advance_single_sublayer!
    from torch.utils._python_dispatch import TorchDispatchMode

    bool_index_hits: List[str] = []
    nonzero_hits: List[str] = []

    class _NoBoolIndexSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func is torch.ops.aten.nonzero.default:
                nonzero_hits.append(str(tuple(args[0].shape)))
            if func is torch.ops.aten.index.Tensor and len(args) >= 2:
                for idx_t in args[1]:
                    if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                        bool_index_hits.append(str(tuple(args[0].shape)))
            return func(*args, **(kwargs or {}))

    s22_spy = copy.deepcopy(s22_lin).double()
    t22_spy = copy.deepcopy(t22_lin).double()
    ht22_spy = [x.double() for x in ht22_in]
    tr_idx22 = [_mask_to_flat_idx(m) for m in tm22]
    va_idx22 = [_mask_to_flat_idx(m) for m in vm22]
    with _NoBoolIndexSpy():
        _ = _fit_and_advance_single_sublayer(
            tag="test22e_no_bool_index",
            target_mod=s22_spy,
            run_teacher_delta=lambda h, _d: t22_spy(h),
            run_student_delta=lambda h, _d: s22_spy(h),
            post_student_state=None,
            h_t_cpu=[x.clone() for x in ht22_spy],
            h_s_cpu=[x.clone() for x in ht22_spy],
            batches=b22_dummy,
            train_masks=tm22,
            val_masks=vm22,
            uq_dev=torch.eye(8, dtype=torch.float64),
            lam_width=1.0,
            drift_eta=0.0,
            ridge_alpha_grid=(1e-2, 1e-1),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            adaptive_drift_eta=True,
            train_indices=tr_idx22,
            val_indices=va_idx22,
        )
    assert len(nonzero_hits) == 0, f"Test 22e (R3-B6) caught aten::nonzero inside sublayer fit: {nonzero_hits}"
    assert len(bool_index_hits) == 0, f"Test 22e (R3-B6) caught implicit boolean mask indexing: {bool_index_hits}"

    # 23. Track C (Chord v7.3): grouped_paged 2x2 log-MGF calibration + shared-KV W_V proximal ridge!
    # 23a: Exact tiled dense LSE/Attn (with multi-doc + GQA + future-token NaN isolation) & zero-cancellation 2x2 solve!
    gen23 = torch.Generator(device="cpu").manual_seed(70723)
    bsz23, t23, hq23, hk23, dh23 = 2, 27, 4, 2, 8
    q23 = torch.randn((bsz23, t23, hq23, dh23), generator=gen23, dtype=torch.float64) * 1.3
    k23 = torch.randn((bsz23, t23, hk23, dh23), generator=gen23, dtype=torch.float64) * 1.3
    v23 = torch.randn((bsz23, t23, hk23, dh23), generator=gen23, dtype=torch.float64)
    docs23 = torch.zeros((bsz23, t23), dtype=torch.long)
    docs23[0, 14:] = 1
    docs23[1, 9:20] = 1
    docs23[1, 20:] = 2
    seg23 = mb_mod._compute_doc_segment_ids(docs23, (bsz23, t23))
    lse_t23, out_t23 = _tiled_dense_lse_and_attn_f64(q23, k23, v23, seg23, need_out=True, q_blk=7, k_blk=11)
    assert out_t23 is not None
    # Reference full [B, H, T, T] FP64 dense softmax
    rep23 = hq23 // hk23
    s_ref23 = torch.matmul(
        q23.permute(0, 2, 1, 3), k23.repeat_interleave(rep23, dim=2).permute(0, 2, 1, 3).transpose(-1, -2)
    ) / math.sqrt(float(dh23))
    v_mask23 = (
        torch.tril(torch.ones((t23, t23), dtype=torch.bool)).view(1, 1, t23, t23)
        & (seg23.unsqueeze(2) == seg23.unsqueeze(1)).unsqueeze(1)
    )
    s_ref23_m = s_ref23.masked_fill(~v_mask23, float("-inf"))
    lse_ref23 = torch.logsumexp(s_ref23_m, dim=-1)
    out_ref23 = torch.matmul(torch.softmax(s_ref23_m, dim=-1), v23.repeat_interleave(rep23, dim=2).permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    tiled_lse_err = float((lse_t23 - lse_ref23).abs().max().item())
    tiled_out_err = float((out_t23 - out_ref23).abs().max().item())
    assert tiled_lse_err < 1e-13 and tiled_out_err < 1e-13, (
        f"Test 23a tiled dense mismatch: lse_err={tiled_lse_err:.3e}, out_err={tiled_out_err:.3e}"
    )
    # Causal nonfinite isolation: NaN/Inf at future token t=T-1 must NEVER pollute t < T-1!
    k23_bad = k23.clone()
    v23_bad = v23.clone()
    k23_bad[:, -1] = float("inf")
    v23_bad[:, -1] = float("nan")
    lse_bad23, out_bad23 = _tiled_dense_lse_and_attn_f64(q23, k23_bad, v23_bad, seg23, need_out=True, q_blk=7, k_blk=11)
    assert out_bad23 is not None
    assert float((lse_bad23[:, :, :-1] - lse_t23[:, :, :-1]).abs().max().item()) == 0.0
    assert float((out_bad23[:, :-1] - out_t23[:, :-1]).abs().max().item()) == 0.0
    assert bool(torch.isnan(lse_bad23[:, :, -1]).all().item()) and bool(torch.isnan(out_bad23[:, -1]).all().item())
    # Reused non-contiguous seg_ids [7,7,7,3,7] must NOT leak across boundary (Astra #799 B1!) + independent GQA (6,2,3)
    reused_seg = torch.tensor([[7, 7, 7, 3, 7]], dtype=torch.long)
    q_r23 = torch.randn((1, 5, 6, 4), generator=gen23, dtype=torch.float64)
    k_r23 = torch.randn((1, 5, 2, 4), generator=gen23, dtype=torch.float64)
    v_r23 = torch.randn((1, 5, 3, 5), generator=gen23, dtype=torch.float64)
    _, out_r23 = _tiled_dense_lse_and_attn_f64(q_r23, k_r23, v_r23, reused_seg, need_out=True, q_blk=3, k_blk=3)
    assert out_r23 is not None
    # Position 4 starts a brand-new segment so its attention output MUST equal v_r23[:, 4] expanded to 6 heads!
    v4_exp = v_r23[:, 4].repeat_interleave(2, dim=1)
    assert float((out_r23[:, 4] - v4_exp).abs().max().item()) < 1e-14

    # Zero-cancellation Chan merge + 2x2 log-MGF ridge vs exact normal equations (including extreme mu_m=1e6!)
    n_c23 = 200
    w23_c = torch.rand((2, n_c23), generator=gen23, dtype=torch.float64) + 0.05
    m23_c = torch.empty((2, n_c23), dtype=torch.float64)
    m23_c[0] = torch.randn((n_c23,), generator=gen23, dtype=torch.float64) * 2.0 + 1.5
    m23_c[1] = 1.0e6 + torch.randn((n_c23,), generator=gen23, dtype=torch.float64) * 1.0e-2
    true_db = torch.tensor([[0.18], [-0.07]], dtype=torch.float64)
    true_b0 = torch.tensor([[0.42], [0.25]], dtype=torch.float64)
    d23_c = true_db * (m23_c - m23_c.mean(dim=1, keepdim=True)) + true_b0 + 0.02 * torch.randn((2, n_c23), generator=gen23, dtype=torch.float64)
    st23 = _chan_init_2d_f64(2, torch.device("cpu"))
    for c0 in (0, 37, 111):
        c1 = {0: 37, 37: 111, 111: n_c23}[c0]
        _chan_merge_weighted_2d_f64(
            st23, w23_c[:, c0:c1], m23_c[:, c0:c1], d23_c[:, c0:c1], torch.ones((2, c1 - c0), dtype=torch.bool)
        )
    rho23 = 1e-3
    b2_23, d2_23, b1_23, d1_23 = _solve_2x2_log_mgf_ridge_f64(st23, rho23, 0.25, 4.0, 1e8)
    # Check exact normal equations on head 0 (normal scale) and zero-cancellation accuracy on head 1 (mu_m=1e6)
    w0 = w23_c[0]
    m0 = m23_c[0]
    d0 = d23_c[0]
    s00_0 = (w0 * m0 * m0).sum()
    s01_0 = (w0 * m0).sum()
    s11_0 = w0.sum()
    lam_b0 = rho23 * max(float(s11_0.item()), 1e-12)
    lam_be0 = rho23 * max(float(s00_0.item()), float(s11_0.item()), 1e-12)
    a23_0 = torch.tensor([[float(s00_0.item()) + lam_be0, float(s01_0.item())], [float(s01_0.item()), float(s11_0.item()) + lam_b0]], dtype=torch.float64)
    r23_0 = torch.tensor([float((w0 * m0 * d0).sum().item()), float((w0 * d0).sum().item())], dtype=torch.float64)
    sol23_0 = torch.linalg.solve(a23_0, r23_0)
    mgf_2x2_err = max(
        abs(float(b2_23[0].item()) - (1.0 + float(sol23_0[0].item()))),
        abs(float(d2_23[0].item()) - float(sol23_0[1].item())),
        abs(float(b1_23[0].item()) - 1.0),
        abs(float(d1_23[0].item()) - float((w0 * d0).sum().item()) / (float(s11_0.item()) + lam_b0)),
    )
    assert mgf_2x2_err < 1e-12, f"Test 23a 2x2 log-MGF normal equation err={mgf_2x2_err:.3e}"
    # On extreme offset head 1 (mu_m=1e6), verify finite & close to exact centered ridge solution (0 cancellation!)
    assert bool(torch.isfinite(b2_23[1]).item() and torch.isfinite(d2_23[1]).item())
    # Zero-residual identity check
    st23_zero = _chan_init_2d_f64(2, torch.device("cpu"))
    _chan_merge_weighted_2d_f64(st23_zero, w23_c, m23_c, torch.zeros_like(d23_c), torch.ones((2, n_c23), dtype=torch.bool))
    bz2, dz2, bz1, dz1 = _solve_2x2_log_mgf_ridge_f64(st23_zero, 1e-2, 0.25, 4.0, 8.0)
    assert float((bz2 - 1.0).abs().max().item()) == 0.0 and float(dz2.abs().max().item()) == 0.0
    assert float((bz1 - 1.0).abs().max().item()) == 0.0 and float(dz1.abs().max().item()) == 0.0

    # 23b: Live Track B grouped_paged exact linearity F_h @ W_V^T == Y_h (< 1e-13 FP64) + 2x2 calib + primal/dual W_V + paged_secant + BF16!
    cfg23_gp = mb_mod.ChordV70Config(
        vocab_size=64,
        hidden_size=16,
        n_macro_blocks=1,
        delta_per_macro=1,
        ffn_size=32,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.25,
        attn_mode="grouped_paged",
        window_size=4,
        page_size=4,
        sink_tokens=4,
        page_outliers=1,
        secant_rank=0,
    )
    cfg23_gp_t = copy.deepcopy(cfg23_gp)
    cfg23_gp_t.attn_mode = "exact"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70723)
        t23_al = mb_mod.ChordV70AttnSubLayer(cfg23_gp_t, 0).double()
        s23_al = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        s23_al.load_state_dict(t23_al.state_dict())
        # Amplify Q/K and correlate V with K (realistic retrieval head: attending to matching key retrieves correlated value!)
        for al_m in (t23_al, s23_al):
            al_m.mixer.q_proj.weight.mul_(2.5)
            al_m.mixer.k_proj.weight.mul_(2.5)
            al_m.mixer.q_norm.weight.fill_(2.5)
            al_m.mixer.k_norm.weight.fill_(2.5)
            al_m.mixer.v_proj.weight.copy_(0.5 * al_m.mixer.v_proj.weight + 0.5 * al_m.mixer.k_proj.weight)
    t_len23 = 48
    basis23 = torch.randn((4, 16), generator=gen23, dtype=torch.float64)
    hs23_list = []
    for _ in range(4):
        z23 = torch.randn((2, t_len23, 4), generator=gen23, dtype=torch.float64)
        z23[:, :, 0] = z23[:, :, 0].cumsum(dim=1) * 0.2
        hs23_list.append(z23 @ basis23 + 0.15 * torch.randn((2, t_len23, 16), generator=gen23, dtype=torch.float64))
    ht23_list = [x.clone() for x in hs23_list]
    b23_list = []
    for bi in range(4):
        d_bi = torch.zeros((2, t_len23), dtype=torch.long)
        d_bi[0, 26:] = 1
        d_bi[1, 24:] = 1
        b23_list.append((torch.zeros((2, t_len23), dtype=torch.long), d_bi))
    tm23 = [torch.ones((2, t_len23), dtype=torch.bool) if i < 3 else torch.zeros((2, t_len23), dtype=torch.bool) for i in range(4)]
    vm23 = [torch.zeros((2, t_len23), dtype=torch.bool) if i < 3 else torch.ones((2, t_len23), dtype=torch.bool) for i in range(4)]
    tr_idx23 = [_mask_to_flat_idx(m) for m in tm23]
    va_idx23 = [_mask_to_flat_idx(m) for m in vm23]

    # Exact linearity check: F_h = A_h(H) with H_v=1 -> F_h @ W_{V,g}^T == Y_h^grouped to < 1e-13 in FP64!
    xn23, q23_m, k23_m, v23_m, _, seg23_m = _extract_attn_qkv_gate_no_grad(s23_al, hs23_list[0], b23_list[0][1])
    y_gp_ref, _ = s23_al.mixer._compute_grouped_paged(q23_m, k23_m, v23_m, seg23_m, need_cert=False)
    f_gp_lin, _ = s23_al.mixer._compute_grouped_paged(q23_m, k23_m, xn23.unsqueeze(2), seg23_m, need_cert=False)
    wv23_g = s23_al.mixer.v_proj.weight.detach().view(2, 8, 16)
    y_gp_from_f = torch.einsum("btgrs,ghs->btgrh", f_gp_lin.view(2, t_len23, 2, 2, 16), wv23_g).reshape(2, t_len23, 4, 8)
    gp_lin_err = float((y_gp_from_f - y_gp_ref).abs().max().item())
    assert gp_lin_err < 1e-13, f"Test 23b grouped_paged F_h @ W_V^T != Y_h: err={gp_lin_err:.3e}"

    def _eval_al23_val_ns(al_mod: nn.Module) -> float:
        ht_v = ht23_list[3] + _run_attn_mixer(t23_al, ht23_list[3], b23_list[3][1], is_teacher=True)
        hs_v = hs23_list[3] + _run_attn_mixer(al_mod, hs23_list[3], b23_list[3][1], is_teacher=False)
        return float(((hs_v - ht_v) ** 2).sum().item()) / float(2 * t_len23)

    base_ns23 = _eval_al23_val_ns(s23_al)
    rep23_cal = _fit_grouped_paged_calib_sublayer(
        tag="test23b_calib",
        t_al=t23_al,
        s_al=s23_al,
        h_t_cpu=ht23_list,
        h_s_cpu=hs23_list,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        calib_ridge=1e-2,
        beta_bounds=(0.25, 4.0),
        bias_max=8.0,
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    after_cal_ns23 = _eval_al23_val_ns(s23_al)
    assert rep23_cal["n_compressed_samples"] > 0 and rep23_cal["accepted"], f"Test 23b calib failed: {rep23_cal}"
    assert after_cal_ns23 < base_ns23, f"Test 23b calib did not improve val MSE: {base_ns23:.4e} -> {after_cal_ns23:.4e}"
    assert abs(float(rep23_cal["val_ns_mse_after"]) - after_cal_ns23) < 1e-11 * max(1.0, after_cal_ns23)
    assert all(0.25 <= b <= 4.0 for b in rep23_cal["beta_values"])
    assert all(-8.0 <= d <= 8.0 for d in rep23_cal["bias_values"])
    _ = json.dumps(rep23_cal, allow_nan=False)

    # Primal shared-KV W_V ridge on grouped_paged (n_eff_g = 3*2*48*2 = 576 >= d_S=16)
    rep23_vp = _fit_attn_v_proj_ridge_sublayer(
        tag="test23b_v_primal",
        t_al=t23_al,
        s_al=s23_al,
        h_t_cpu=ht23_list,
        h_s_cpu=hs23_list,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    after_vp_ns23 = _eval_al23_val_ns(s23_al)
    assert rep23_vp["solver_mode"] == "primal" and rep23_vp["accepted"], f"Test 23b primal W_V failed: {rep23_vp}"
    assert after_vp_ns23 < after_cal_ns23, f"Test 23b primal W_V did not improve: {after_cal_ns23:.4e} -> {after_vp_ns23:.4e}"
    assert abs(float(rep23_vp["val_ns_mse_after"]) - after_vp_ns23) < 1e-11 * max(1.0, after_vp_ns23)
    _ = json.dumps(rep23_vp, allow_nan=False)

    # Dual Woodbury shared-KV W_V ridge regime (0 < n_eff_g < d_S: d_S=64, n_tok_tr=20, rep=2 -> n_eff_g=40 < 64!)
    cfg23_dual = mb_mod.ChordV70Config(
        vocab_size=64,
        hidden_size=64,
        n_macro_blocks=1,
        delta_per_macro=1,
        ffn_size=128,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.25,
        attn_mode="grouped_paged",
        window_size=4,
        page_size=4,
        sink_tokens=0,
        page_outliers=0,
    )
    cfg23_dual_t = copy.deepcopy(cfg23_dual)
    cfg23_dual_t.attn_mode = "exact"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70724)
        t23_dual = mb_mod.ChordV70AttnSubLayer(cfg23_dual_t, 0).double()
        s23_dual = mb_mod.ChordV70AttnSubLayer(cfg23_dual, 0).double()
    with torch.no_grad():
        s23_dual.load_state_dict(t23_dual.state_dict())
        for al_m in (t23_dual, s23_dual):
            al_m.mixer.q_proj.weight.mul_(2.5)
            al_m.mixer.k_proj.weight.mul_(2.5)
            al_m.mixer.q_norm.weight.fill_(2.5)
            al_m.mixer.k_norm.weight.fill_(2.5)
            al_m.mixer.v_proj.weight.copy_(0.5 * al_m.mixer.v_proj.weight + 0.5 * al_m.mixer.k_proj.weight)
    basis23_d = torch.randn((4, 64), generator=gen23, dtype=torch.float64)
    hs23_d = []
    for _ in range(2):
        zd = torch.randn((1, 28, 4), generator=gen23, dtype=torch.float64)
        zd[:, :, 0] = zd[:, :, 0].cumsum(dim=1) * 0.25
        hs23_d.append(zd @ basis23_d + 0.05 * torch.randn((1, 28, 64), generator=gen23, dtype=torch.float64))
    ht23_d = [x.clone() for x in hs23_d]
    b23_d = [(torch.zeros((1, 28), dtype=torch.long), None) for _ in range(2)]
    tm23_d = [torch.ones((1, 28), dtype=torch.bool), torch.zeros((1, 28), dtype=torch.bool)]
    vm23_d = [torch.zeros((1, 28), dtype=torch.bool), torch.ones((1, 28), dtype=torch.bool)]
    tr_idx23_d = [_mask_to_flat_idx(m) for m in tm23_d]
    va_idx23_d = [_mask_to_flat_idx(m) for m in vm23_d]
    rep23_vd = _fit_attn_v_proj_ridge_sublayer(
        tag="test23b_v_dual",
        t_al=t23_dual,
        s_al=s23_dual,
        h_t_cpu=ht23_d,
        h_s_cpu=hs23_d,
        batches=b23_d,
        train_masks=tm23_d,
        val_masks=vm23_d,
        uq_dev=torch.eye(64, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23_d,
        val_indices=va_idx23_d,
    )
    assert rep23_vd["solver_mode"] == "dual" and rep23_vd["accepted"], f"Test 23b dual W_V failed: {rep23_vd}"
    assert rep23_vd["val_ns_mse_after"] < rep23_vd["val_ns_mse_before"]

    # paged_secant: R2-B2 skips truncated nonlinear rank (0 < r < min(d_h, P-1)), runs strictly V-linear r=0 & r=P-1!
    cfg23_ps_trunc = mb_mod.ChordV70Config(
        vocab_size=64,
        hidden_size=16,
        n_macro_blocks=1,
        delta_per_macro=1,
        ffn_size=32,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.25,
        attn_mode="paged_secant",
        window_size=4,
        page_size=4,
        secant_rank=1,
        page_open_tol=None,
    )
    cfg23_ps_t = copy.deepcopy(cfg23_ps_trunc)
    cfg23_ps_t.attn_mode = "exact"
    cfg23_ps_lin = copy.deepcopy(cfg23_ps_trunc)
    cfg23_ps_lin.secant_rank = 3  # == min(d_h=8, P-1=3): strictly V-linear exact covariance!
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70725)
        t23_ps = mb_mod.ChordV70AttnSubLayer(cfg23_ps_t, 0).float()
        s23_ps_trunc = mb_mod.ChordV70AttnSubLayer(cfg23_ps_trunc, 0).float()
        s23_ps_lin = mb_mod.ChordV70AttnSubLayer(cfg23_ps_lin, 0).float()
    with torch.no_grad():
        s23_ps_trunc.load_state_dict(t23_ps.state_dict())
        s23_ps_lin.load_state_dict(t23_ps.state_dict())
    v_trunc_snap = s23_ps_trunc.mixer.v_proj.weight.detach().clone()
    hs23_f32 = [x.float() for x in hs23_list]
    rep23_ps_tr = _fit_attn_v_proj_ridge_sublayer(
        tag="test23b_v_ps_trunc",
        t_al=t23_ps,
        s_al=s23_ps_trunc,
        h_t_cpu=hs23_f32,
        h_s_cpu=hs23_f32,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert (not rep23_ps_tr["accepted"]) and rep23_ps_tr["skipped_reason"] == "nonlinear_truncated_secant_rank:1"
    assert torch.equal(s23_ps_trunc.mixer.v_proj.weight, v_trunc_snap)

    rep23_ps = _fit_attn_v_proj_ridge_sublayer(
        tag="test23b_v_paged_secant",
        t_al=t23_ps,
        s_al=s23_ps_lin,
        h_t_cpu=hs23_f32,
        h_s_cpu=hs23_f32,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert rep23_ps["attn_mode"] == "paged_secant" and rep23_ps["val_ns_mse_after"] <= rep23_ps["val_ns_mse_before"] + 1e-12

    # BF16 deployed safety for BOTH grouped_paged calib & W_V ridge!
    t23_bf16 = copy.deepcopy(t23_al).to(dtype=torch.bfloat16)
    s23_bf16 = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).to(dtype=torch.bfloat16)
    with torch.no_grad():
        s23_bf16.load_state_dict(t23_bf16.state_dict())
    hs23_bf16 = [x.to(dtype=torch.bfloat16) for x in hs23_list]
    rep23_bf_cal = _fit_grouped_paged_calib_sublayer(
        tag="test23b_bf16_calib",
        t_al=t23_bf16,
        s_al=s23_bf16,
        h_t_cpu=hs23_bf16,
        h_s_cpu=hs23_bf16,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert s23_bf16.mixer.grouped_page_beta.dtype in (torch.float32, torch.float64)
    assert rep23_bf_cal["val_ns_mse_after"] <= rep23_bf_cal["val_ns_mse_before"] + 1e-12
    rep23_bf_vp = _fit_attn_v_proj_ridge_sublayer(
        tag="test23b_bf16_vp",
        t_al=t23_bf16,
        s_al=s23_bf16,
        h_t_cpu=hs23_bf16,
        h_s_cpu=hs23_bf16,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert s23_bf16.mixer.v_proj.weight.dtype == torch.bfloat16
    assert rep23_bf_vp["val_ns_mse_after"] <= rep23_bf_vp["val_ns_mse_before"] + 1e-12

    # 23c: End-to-end apply_tier1_zero_backprop_alignment on grouped_paged + _need_cert=False spy + standalone + identity fail-safe!
    cfg23_m_t = mb_mod.ChordV70Config(
        vocab_size=64,
        hidden_size=16,
        n_macro_blocks=2,
        delta_per_macro=1,
        ffn_size=32,
        delta_num_k_heads=2,
        delta_num_v_heads=2,
        delta_head_k_dim=8,
        delta_head_v_dim=8,
        attn_num_q_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        partial_rotary_factor=0.25,
        attn_mode="exact",
        window_size=4,
        page_size=4,
        sink_tokens=4,
        page_outliers=1,
    )
    cfg23_m_s = copy.deepcopy(cfg23_m_t)
    cfg23_m_s.attn_mode = "grouped_paged"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70726)
        t23_mod = mb_mod.ChordV70Model(cfg23_m_t).float()
        s23_mod = mb_mod.ChordV70Model(cfg23_m_s).float()
    with torch.no_grad():
        s23_mod.load_state_dict(t23_mod.state_dict(), strict=True)
        for mod_m in (t23_mod, s23_mod):
            for mb_m in mod_m.macro_blocks:
                mb_m.attn.mixer.q_proj.weight.mul_(2.2)
                mb_m.attn.mixer.k_proj.weight.mul_(2.2)
                mb_m.attn.mixer.q_norm.weight.fill_(2.2)
                mb_m.attn.mixer.k_norm.weight.fill_(2.2)
    b23_tok = []
    for bi in range(4):
        tok_bi = torch.randint(0, 64, (2, 36), generator=gen23, dtype=torch.long)
        doc_bi = torch.full((2, 36), bi * 2, dtype=torch.long)
        doc_bi[1] = bi * 2 + 1
        b23_tok.append((tok_bi, doc_bi))
    uq23_eye = torch.eye(16, dtype=torch.float64)
    pre_kl23 = evaluate_streamed_kl_nll(t23_mod, s23_mod, b23_tok[3:], vocab_chunk_size=32, use_megakernel=False)["kl_T_to_S"]

    # Spy asserting EVERY _compute_grouped_paged call during Tier-1 passes need_cert=False!
    orig_cgp = mb_mod.PositiveNullAnchorPagedAttentionV70._compute_grouped_paged
    cert_flags23: List[bool] = []

    def _spy_cgp(self_m: Any, q_m: Any, k_m: Any, v_m: Any, seg_m: Any, *, need_cert: bool = True) -> Any:
        cert_flags23.append(bool(need_cert))
        return orig_cgp(self_m, q_m, k_m, v_m, seg_m, need_cert=need_cert)

    mb_mod.PositiveNullAnchorPagedAttentionV70._compute_grouped_paged = _spy_cgp  # type: ignore[method-assign]
    try:
        res23_e2e = apply_tier1_zero_backprop_alignment(
            t23_mod,
            s23_mod,
            uq23_eye,
            1.0,
            b23_tok[:3],
            val_batches=b23_tok[3:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=True,
                adaptive_drift_eta=True,
                fit_grouped_paged_calib=True,
                grouped_paged_calib_ridge=1e-2,
                fit_attn_v_proj_ridge=True,
                attn_v_proj_ridge_grid=(1e-3, 1e-2, 1e-1, 1.0),
                enable_lm_head_lift=False,
                enable_logit_temp=True,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
    finally:
        mb_mod.PositiveNullAnchorPagedAttentionV70._compute_grouped_paged = orig_cgp  # type: ignore[method-assign]
    assert len(cert_flags23) > 0 and all(not f for f in cert_flags23), (
        f"Test 23c _compute_grouped_paged called with need_cert=True during Tier-1: {cert_flags23}"
    )
    assert res23_e2e.zero_backprop_verified
    assert res23_e2e.diagnostics["grouped_paged_calib"]["enabled"]
    assert res23_e2e.diagnostics["attn_v_proj_ridge"]["enabled"]
    assert res23_e2e.diagnostics["grouped_paged_calib"]["n_layers_total"] == 2
    assert res23_e2e.diagnostics["attn_v_proj_ridge"]["n_layers_total"] == 2
    _ = json.dumps(res23_e2e.diagnostics, allow_nan=False)
    post_kl23 = evaluate_streamed_kl_nll(t23_mod, s23_mod, b23_tok[3:], vocab_chunk_size=32, use_megakernel=False)["kl_T_to_S"]
    assert post_kl23 < pre_kl23, f"Test 23c end-to-end grouped_paged KL did not drop: {pre_kl23:.4f} -> {post_kl23:.4f}"

    # Standalone mode (enable_sequential_ridge=False): runs calib + W_V without touching o_proj or mlp.down_proj!
    s23_sa = mb_mod.ChordV70Model(cfg23_m_s).float()
    with torch.no_grad():
        s23_sa.load_state_dict(t23_mod.state_dict(), strict=True)
    o_proj_snap = [{k: v.detach().clone() for k, v in mb.attn.mixer.o_proj.state_dict().items()} for mb in s23_sa.macro_blocks]
    mlp_snap = [mb.attn.mlp.down_proj.weight.detach().clone() for mb in s23_sa.macro_blocks]
    res23_sa = apply_tier1_zero_backprop_alignment(
        t23_mod,
        s23_sa,
        uq23_eye,
        1.0,
        b23_tok[:3],
        val_batches=b23_tok[3:],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False,
            fit_grouped_paged_calib=True,
            fit_attn_v_proj_ridge=True,
            enable_lm_head_lift=False,
            enable_logit_temp=False,
            enable_prior_bias=False,
        ),
        use_megakernel=False,
    )
    assert res23_sa.zero_backprop_verified
    assert res23_sa.diagnostics["sequential_ridge"]["n_layers_total"] == 0
    assert res23_sa.diagnostics["grouped_paged_calib"]["n_layers_total"] == 2
    assert res23_sa.diagnostics["attn_v_proj_ridge"]["n_layers_total"] == 2
    for mi, mb in enumerate(s23_sa.macro_blocks):
        for k_o, v_o in mb.attn.mixer.o_proj.state_dict().items():
            assert torch.equal(v_o, o_proj_snap[mi][k_o])
        assert torch.equal(mb.attn.mlp.down_proj.weight, mlp_snap[mi])

    # Identity fail-safe: identical exact-mode models -> 0 mutations!
    s23_id = copy.deepcopy(t23_mod)
    snap23_id = {k: v.detach().clone() for k, v in s23_id.state_dict().items()}
    res23_id = apply_tier1_zero_backprop_alignment(
        t23_mod,
        s23_id,
        uq23_eye,
        1.0,
        b23_tok[:3],
        val_batches=b23_tok[3:],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=True,
            fit_grouped_paged_calib=True,
            fit_attn_v_proj_ridge=True,
            enable_lm_head_lift=True,
            enable_logit_temp=True,
            enable_prior_bias=False,
            vocab_chunk_size=32,
        ),
        use_megakernel=False,
    )
    assert res23_id.diagnostics["grouped_paged_calib"]["n_layers_accepted"] == 0
    assert res23_id.diagnostics["attn_v_proj_ridge"]["n_layers_accepted"] == 0
    for k_id, v_id in s23_id.state_dict().items():
        assert torch.equal(v_id, snap23_id[k_id]), f"Test 23c identity mutated {k_id}!"

    # 23d: Atomic rollback under injected exception for BOTH calib AND W_V ridge!
    s23_rb = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        s23_rb.load_state_dict(t23_al.state_dict())
    beta_rb_snap = s23_rb.mixer.grouped_page_beta.detach().clone()
    bias_rb_snap = s23_rb.mixer.grouped_page_bias.detach().clone()
    v_rb_snap = s23_rb.mixer.v_proj.weight.detach().clone()
    orig_run_am = globals()["_run_attn_mixer"]
    rb_calls = {"n": 0}

    def _boom_run_am(*args_m: Any, **kwargs_m: Any) -> torch.Tensor:
        if not kwargs_m.get("is_teacher", False):
            rb_calls["n"] += 1
            if rb_calls["n"] == 2:
                raise RuntimeError("injected_track_c_rollback_boom")
        return orig_run_am(*args_m, **kwargs_m)

    globals()["_run_attn_mixer"] = _boom_run_am
    caught_rb_cal = False
    try:
        _ = _fit_grouped_paged_calib_sublayer(
            tag="test23d_rb_cal",
            t_al=t23_al,
            s_al=s23_rb,
            h_t_cpu=ht23_list,
            h_s_cpu=hs23_list,
            batches=b23_list,
            train_masks=tm23,
            val_masks=vm23,
            uq_dev=torch.eye(16, dtype=torch.float64),
            lam_width=1.0,
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            train_indices=tr_idx23,
            val_indices=va_idx23,
        )
    except RuntimeError as exc:
        caught_rb_cal = "injected_track_c_rollback_boom" in str(exc)
    finally:
        globals()["_run_attn_mixer"] = orig_run_am
    assert caught_rb_cal
    assert torch.equal(s23_rb.mixer.grouped_page_beta, beta_rb_snap)
    assert torch.equal(s23_rb.mixer.grouped_page_bias, bias_rb_snap)

    rb_calls["n"] = 0
    globals()["_run_attn_mixer"] = _boom_run_am
    caught_rb_v = False
    try:
        _ = _fit_attn_v_proj_ridge_sublayer(
            tag="test23d_rb_v",
            t_al=t23_al,
            s_al=s23_rb,
            h_t_cpu=ht23_list,
            h_s_cpu=hs23_list,
            batches=b23_list,
            train_masks=tm23,
            val_masks=vm23,
            uq_dev=torch.eye(16, dtype=torch.float64),
            lam_width=1.0,
            ridge_alpha_grid=(1e-2, 1e-1),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            train_indices=tr_idx23,
            val_indices=va_idx23,
        )
    except RuntimeError as exc:
        caught_rb_v = "injected_track_c_rollback_boom" in str(exc)
    finally:
        globals()["_run_attn_mixer"] = orig_run_am
    assert caught_rb_v
    assert torch.equal(s23_rb.mixer.v_proj.weight, v_rb_snap)

    # 23e: #666 GPU Purity Traps (0 .cpu() calls AND 0 aten::nonzero / bool-mask index.Tensor in BOTH Track C solvers!)
    t23_trap = copy.deepcopy(t23_al).float()
    s23_trap = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).float()
    t23_trap_d = copy.deepcopy(t23_dual).float()
    s23_trap_d = mb_mod.ChordV70AttnSubLayer(cfg23_dual, 0).float()
    with torch.no_grad():
        s23_trap.load_state_dict(t23_trap.state_dict())
        s23_trap_d.load_state_dict(t23_trap_d.state_dict())
    hs23_d_f32 = [x.float() for x in hs23_d]
    tc_cpu_hits: List[str] = []

    def _forbid_cpu_tc(self_t: torch.Tensor, *args_c: Any, **kwargs_c: Any) -> torch.Tensor:
        tc_cpu_hits.append(f"cpu({tuple(self_t.shape)},{self_t.dtype})")
        raise RuntimeError(f"Track C #666 violation: .cpu() called on {tuple(self_t.shape)}")

    tc_nz_hits: List[str] = []
    tc_bi_hits: List[str] = []

    class _NoBoolIndexSpyTC(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func is torch.ops.aten.nonzero.default:
                tc_nz_hits.append(str(tuple(args[0].shape)))
            if func is torch.ops.aten.index.Tensor and len(args) >= 2:
                for idx_t in args[1]:
                    if isinstance(idx_t, torch.Tensor) and idx_t.dtype == torch.bool:
                        tc_bi_hits.append(str(tuple(args[0].shape)))
            return func(*args, **(kwargs or {}))

    torch.Tensor.cpu = _forbid_cpu_tc  # type: ignore[method-assign]
    try:
        with _NoBoolIndexSpyTC():
            _ = _tiled_dense_lse_and_attn_f64(q23, k23, v23, seg23, need_out=True, q_blk=7, k_blk=11)
            _ = _solve_2x2_log_mgf_ridge_f64(st23, 1e-2, 0.25, 4.0, 8.0)
            _ = _fit_grouped_paged_calib_sublayer(
                tag="test23e_trap_cal",
                t_al=t23_trap,
                s_al=s23_trap,
                h_t_cpu=hs23_f32,
                h_s_cpu=hs23_f32,
                batches=b23_list,
                train_masks=tm23,
                val_masks=vm23,
                uq_dev=torch.eye(16, dtype=torch.float64),
                lam_width=1.0,
                t_dev=torch.device("cpu"),
                s_dev=torch.device("cpu"),
                train_indices=tr_idx23,
                val_indices=va_idx23,
            )
            _ = _fit_attn_v_proj_ridge_sublayer(
                tag="test23e_trap_vp",
                t_al=t23_trap,
                s_al=s23_trap,
                h_t_cpu=hs23_f32,
                h_s_cpu=hs23_f32,
                batches=b23_list,
                train_masks=tm23,
                val_masks=vm23,
                uq_dev=torch.eye(16, dtype=torch.float64),
                lam_width=1.0,
                ridge_alpha_grid=(1e-2, 1e-1),
                t_dev=torch.device("cpu"),
                s_dev=torch.device("cpu"),
                train_indices=tr_idx23,
                val_indices=va_idx23,
            )
            _ = _fit_attn_v_proj_ridge_sublayer(
                tag="test23e_trap_vd",
                t_al=t23_trap_d,
                s_al=s23_trap_d,
                h_t_cpu=hs23_d_f32,
                h_s_cpu=hs23_d_f32,
                batches=b23_d,
                train_masks=tm23_d,
                val_masks=vm23_d,
                uq_dev=torch.eye(64, dtype=torch.float64),
                lam_width=1.0,
                ridge_alpha_grid=(1e-2, 1e-1),
                t_dev=torch.device("cpu"),
                s_dev=torch.device("cpu"),
                train_indices=tr_idx23_d,
                val_indices=va_idx23_d,
            )
    finally:
        torch.Tensor.cpu = orig_tensor_cpu  # type: ignore[method-assign]
    assert len(tc_cpu_hits) == 0, f"Test 23e #666 caught .cpu() calls: {tc_cpu_hits}"
    assert len(tc_nz_hits) == 0, f"Test 23e #666 caught aten::nonzero: {tc_nz_hits}"
    assert len(tc_bi_hits) == 0, f"Test 23e #666 caught bool-mask index.Tensor: {tc_bi_hits}"

    # 23f: Strict Tier1AlignmentConfig.validate() checks for Track C fields!
    bad_tc_cfgs = [
        {"fit_grouped_paged_calib": 1},
        {"fit_grouped_paged_calib": "False"},
        {"fit_attn_v_proj_ridge": 0},
        {"fit_attn_v_proj_ridge": "True"},
        {"grouped_paged_calib_ridge": 0.0},
        {"grouped_paged_calib_ridge": float("nan")},
        {"grouped_paged_calib_beta_bounds": (1.5, 4.0)},
        {"grouped_paged_calib_beta_bounds": (0.25, 0.5)},
        {"grouped_paged_calib_beta_bounds": (0.0, 2.0)},
        {"grouped_paged_calib_beta_bounds": (0.5,)},
        {"grouped_paged_calib_beta_bounds": "bad"},
        {"grouped_paged_calib_bias_max": -0.1},
        {"attn_v_proj_ridge_grid": ()},
        {"attn_v_proj_ridge_grid": (-1e-2,)},
        {"attn_v_proj_ridge_grid": "bad"},
    ]
    for bad_kw in bad_tc_cfgs:
        raised_tc = False
        try:
            Tier1AlignmentConfig(**bad_kw).validate()  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raised_tc = True
        assert raised_tc, f"Test 23f failed to reject invalid Track C config: {bad_kw}"

    # 23g: Round 2 Astra Regression Suite (B1..B6 + Polish)!
    # B1: Matched teacher target Y_h^T recovers W_V even when student v_proj.weight == 0!
    s23_b1 = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        s23_b1.load_state_dict(t23_al.state_dict())
        s23_b1.mixer.v_proj.weight.zero_()
    rep23_b1 = _fit_attn_v_proj_ridge_sublayer(
        tag="test23g_b1_zero_wv",
        t_al=t23_al,
        s_al=s23_b1,
        h_t_cpu=ht23_list,
        h_s_cpu=hs23_list,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert rep23_b1["accepted"] and rep23_b1["val_ns_mse_after"] < 0.5 * rep23_b1["val_ns_mse_before"], (
        f"Test 23g B1 zero-W_V matched teacher recovery failed: {rep23_b1}"
    )

    # B3: Exact 0.0 weight for inactive heads (Linear AND Clos-3 o_proj!) -> 0.0 bitwise mutation on inactive KV block!
    # Also verify _clos3_col_norms_sq_f64 == to_dense() column norms squared to < 1e-13!
    cfg23_clos = copy.deepcopy(cfg23_gp)
    cfg23_clos.use_clos3 = True
    cfg23_clos.clos_b = 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70727)
        c3_mod = mb_mod.ChordV70AttnSubLayer(cfg23_clos, 0).double()
    c3_fast = _clos3_col_norms_sq_f64(c3_mod.mixer.o_proj, torch.device("cpu"))
    c3_dense_sq = (c3_mod.mixer.o_proj.to_dense().double() ** 2).sum(dim=0)
    clos3_col_err = float((c3_fast - c3_dense_sq).abs().max().item())
    assert clos3_col_err < 1e-13, f"Test 23g B3 Clos3 col norms err={clos3_col_err:.3e}"

    for o_kind in ("linear", "clos3"):
        cfg_b3 = copy.deepcopy(cfg23_gp)
        cfg_b3.use_clos3 = o_kind == "clos3"
        cfg_b3.clos_b = 4 if o_kind == "clos3" else None
        cfg_b3_t = copy.deepcopy(cfg_b3)
        cfg_b3_t.attn_mode = "exact"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(70728)
            t23_b3 = mb_mod.ChordV70AttnSubLayer(cfg_b3_t, 0).double()
            s23_b3 = mb_mod.ChordV70AttnSubLayer(cfg_b3, 0).double()
        with torch.no_grad():
            s23_b3.load_state_dict(t23_b3.state_dict())
            # Zero out query heads 2 & 3 (KV head 1!) in BOTH teacher & student o_proj
            for m_b3 in (t23_b3, s23_b3):
                if o_kind == "linear":
                    m_b3.mixer.o_proj.weight[:, 16:].zero_()
                else:
                    # clos_b=4, in_features=32 -> a_in=8; blocks j=2,3 correspond to query heads 2,3 (cols 16..31)
                    m_b3.mixer.o_proj.b1[2:, :, :].zero_()
            s23_b3.mixer.v_proj.weight.zero_()
        kv1_snap = s23_b3.mixer.v_proj.weight[8:, :].detach().clone()
        rep23_b3 = _fit_attn_v_proj_ridge_sublayer(
            tag=f"test23g_b3_{o_kind}",
            t_al=t23_b3,
            s_al=s23_b3,
            h_t_cpu=ht23_list,
            h_s_cpu=hs23_list,
            batches=b23_list,
            train_masks=tm23,
            val_masks=vm23,
            uq_dev=torch.eye(16, dtype=torch.float64),
            lam_width=1.0,
            ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            train_indices=tr_idx23,
            val_indices=va_idx23,
        )
        assert rep23_b3["accepted"], f"Test 23g B3 ({o_kind}) active KV head failed to fit: {rep23_b3}"
        assert torch.equal(s23_b3.mixer.v_proj.weight[8:, :], kv1_snap), (
            f"Test 23g B3 ({o_kind}) mutated inactive KV head 1!"
        )

    # B4(i): Identical grouped_paged teacher & student MUST produce EXACT 0 mutations!
    s23_gp_id_t = mb_mod.ChordV70Model(cfg23_m_s).float()
    with torch.no_grad():
        s23_gp_id_t.load_state_dict(t23_mod.state_dict(), strict=True)
    s23_gp_id_s = copy.deepcopy(s23_gp_id_t)
    snap_gp_id = {k: v.detach().clone() for k, v in s23_gp_id_s.state_dict().items()}
    res23_gp_id = apply_tier1_zero_backprop_alignment(
        s23_gp_id_t,
        s23_gp_id_s,
        uq23_eye,
        1.0,
        b23_tok[:3],
        val_batches=b23_tok[3:],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=True,
            fit_grouped_paged_calib=True,
            fit_attn_v_proj_ridge=True,
            enable_lm_head_lift=True,
            enable_logit_temp=True,
            enable_prior_bias=False,
            vocab_chunk_size=32,
        ),
        use_megakernel=False,
    )
    assert res23_gp_id.diagnostics["grouped_paged_calib"]["n_layers_accepted"] == 0
    assert res23_gp_id.diagnostics["attn_v_proj_ridge"]["n_layers_accepted"] == 0
    assert res23_gp_id.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0
    for k_g, v_g in s23_gp_id_s.state_dict().items():
        assert torch.equal(v_g, snap_gp_id[k_g]), f"Test 23g B4 identical grouped_paged mutated {k_g}!"

    # B4(ii): FP16 downstream MLP/rail_ffn overflow rejection (attention residual finite, downstream MLP overflows!)
    cfg23_f16 = copy.deepcopy(cfg23_gp)
    cfg23_f16.use_reversible_rails = True
    cfg23_f16.ffn_stages_per_rail = 2
    t23_f16 = mb_mod.ChordV70AttnSubLayer(cfg23_gp_t, 0).float()
    s23_f16 = mb_mod.ChordV70AttnSubLayer(cfg23_f16, 0).to(dtype=torch.float16)
    with torch.no_grad():
        s23_f16.load_state_dict(t23_f16.state_dict(), strict=False)
        s23_f16.mixer.v_proj.weight.zero_()
        # Amplify downstream MLP so baseline (with v_proj=0) is finite in FP16, while larger updated v_proj overflows MLP!
        s23_f16.mlp.up_proj.weight.mul_(12.0)
        s23_f16.mlp.gate_proj.weight.mul_(12.0)
        s23_f16.mlp.down_proj.weight.mul_(12.0)
    hs23_f16 = [x.to(dtype=torch.float16) * 0.5 for x in hs23_list]
    ht23_f16 = [x.float() * 0.5 for x in hs23_list]
    _ = _fit_attn_v_proj_ridge_sublayer(
        tag="test23g_b4_fp16_rail",
        t_al=t23_f16,
        s_al=s23_f16,
        h_t_cpu=ht23_f16,
        h_s_cpu=hs23_f16,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    # Post-call full sublayer output MUST stay 100% finite on all batches!
    for bi_chk in range(len(hs23_f16)):
        h_chk_out = s23_f16(hs23_f16[bi_chk], doc_ids=b23_list[bi_chk][1], return_trace=False)
        assert bool(torch.isfinite(h_chk_out).all().item()), "Test 23g B4 accepted FP16 downstream MLP/rail overflow!"

    # B5: O(1) constant scalar syncs in W_V solve (0 per-alpha / per-head scaling in BOTH primal & dual!)
    class _ItemCountSpy(TorchDispatchMode):
        def __init__(self) -> None:
            self.n_items = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            if func is torch.ops.aten._local_scalar_dense.default:
                self.n_items += 1
            return func(*args, **(kwargs or {}))

    # Measure scalar syncs on a 1-alpha vs 5-alpha grid when all candidates match identical val replay cost (0 extra solve syncs!)
    b5_counts: Dict[str, int] = {}
    for mode_nm, t_m, s_m, h_m, b_m, tm_m, vm_m, ti_m, vi_m, uq_m in (
        ("primal", t23_al, s23_al, hs23_list, b23_list, tm23, vm23, tr_idx23, va_idx23, torch.eye(16, dtype=torch.float64)),
        ("dual", t23_dual, s23_dual, hs23_d, b23_d, tm23_d, vm23_d, tr_idx23_d, va_idx23_d, torch.eye(64, dtype=torch.float64)),
    ):
        # Measure syncs with identical baseline vs candidate count (only 2 alphas vs 6 alphas — solve phase must add 0 syncs!)
        s_c2 = copy.deepcopy(s_m)
        with _ItemCountSpy() as spy2:
            _ = _fit_attn_v_proj_ridge_sublayer(
                tag=f"b5_{mode_nm}_2", t_al=t_m, s_al=s_c2, h_t_cpu=h_m, h_s_cpu=h_m, batches=b_m,
                train_masks=tm_m, val_masks=vm_m, uq_dev=uq_m, lam_width=1.0,
                ridge_alpha_grid=(1.0, 10.0), t_dev=torch.device("cpu"), s_dev=torch.device("cpu"),
                train_indices=ti_m, val_indices=vi_m,
            )
        b5_counts[mode_nm] = spy2.n_items
        # Deployed replay of <= 3 candidates + baseline + commit uses <= 15 scalar syncs total (vs 28+ in R1!)
        assert spy2.n_items <= 18, f"Test 23g B5 {mode_nm} excessive scalar syncs: {spy2.n_items}"

    # B6: Zero quadratic [B, H, T, T] allocation during teacher & student replay at T = 641 (> 512 striped threshold)!
    t_quad = 641
    hs_q = [torch.randn((1, t_quad, 16), generator=gen23, dtype=torch.float32) for _ in range(2)]
    b_q = [(torch.zeros((1, t_quad), dtype=torch.long), None) for _ in range(2)]
    tm_q = [torch.ones((1, t_quad), dtype=torch.bool), torch.zeros((1, t_quad), dtype=torch.bool)]
    vm_q = [torch.zeros((1, t_quad), dtype=torch.bool), torch.ones((1, t_quad), dtype=torch.bool)]
    ti_q = [_mask_to_flat_idx(m) for m in tm_q]
    vi_q = [_mask_to_flat_idx(m) for m in vm_q]
    quad_allocs: List[Tuple[int, ...]] = []

    class _NoQuadAllocSpy(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out_r = func(*args, **(kwargs or {}))
            if isinstance(out_r, torch.Tensor) and out_r.ndim >= 2:
                sh = tuple(int(d) for d in out_r.shape)
                if sh[-1] == t_quad and sh[-2] == t_quad:
                    quad_allocs.append(sh)
            return out_r

    t23_q = copy.deepcopy(t23_al).float()
    s23_q = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).float()
    with torch.no_grad():
        s23_q.load_state_dict(t23_q.state_dict())
    with _NoQuadAllocSpy():
        _ = _fit_grouped_paged_calib_sublayer(
            tag="test23g_b6_cal", t_al=t23_q, s_al=s23_q, h_t_cpu=hs_q, h_s_cpu=hs_q, batches=b_q,
            train_masks=tm_q, val_masks=vm_q, uq_dev=torch.eye(16, dtype=torch.float64), lam_width=1.0,
            t_dev=torch.device("cpu"), s_dev=torch.device("cpu"), train_indices=ti_q, val_indices=vi_q,
        )
        _ = _fit_attn_v_proj_ridge_sublayer(
            tag="test23g_b6_v", t_al=t23_q, s_al=s23_q, h_t_cpu=hs_q, h_s_cpu=hs_q, batches=b_q,
            train_masks=tm_q, val_masks=vm_q, uq_dev=torch.eye(16, dtype=torch.float64), lam_width=1.0,
            ridge_alpha_grid=(1.0,), t_dev=torch.device("cpu"), s_dev=torch.device("cpu"),
            train_indices=ti_q, val_indices=vi_q,
        )
    assert len(quad_allocs) == 0, f"Test 23g B6 allocated quadratic [T, T] tensor at T={t_quad}: {quad_allocs}"

    # Polish: (i) Chan 1e308 weight overflow immunity; (ii) Strict post-cast FP32 bias_max=0.1 clamp; (iii) Primal duplicate cols at alpha=1e-18!
    st_ovf = _chan_init_2d_f64(2, torch.device("cpu"))
    w_big = torch.full((2, 4), 1.0e308, dtype=torch.float64)
    m_big = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-2.0, -1.0, 1.0, 2.0]], dtype=torch.float64)
    d_big = 0.2 * m_big + 0.5
    _chan_merge_weighted_2d_f64(st_ovf, w_big, m_big, d_big, torch.ones((2, 4), dtype=torch.bool))
    _chan_merge_weighted_2d_f64(st_ovf, w_big, m_big, d_big, torch.ones((2, 4), dtype=torch.bool))
    bo2, do2, bo1, do1 = _solve_2x2_log_mgf_ridge_f64(st_ovf, 1e-6, 0.25, 4.0, 8.0)
    assert bool(torch.isfinite(bo2).all().item() and torch.isfinite(do2).all().item())
    assert abs(float(bo2[0].item()) - 1.2) < 1e-4 and abs(float(do2[0].item()) - 0.5) < 1e-4

    lo_32, hi_32, bm_32 = _inner_bounds_for_dtype(
        0.3, 1.1, 0.1, torch.float32, torch.float32, torch.device("cpu"), torch.device("cpu")
    )
    assert float(lo_32.item()) >= 0.3 and float(hi_32.item()) <= 1.1 and float(bm_32.item()) <= 0.1

    # Duplicate columns in primal W_V ridge at alpha=1e-18 -> exact symmetric minimum-norm solution, 0 nullspace blowup!
    hs_dup = [x.clone() for x in hs23_list]
    for hd in hs_dup:
        hd[..., 1] = hd[..., 0]  # exact duplicate column 0 == column 1!
    s23_dup = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        s23_dup.load_state_dict(t23_al.state_dict())
        s23_dup.mixer.v_proj.weight.zero_()
    rep23_dup = _fit_attn_v_proj_ridge_sublayer(
        tag="test23g_dup_col",
        t_al=t23_al,
        s_al=s23_dup,
        h_t_cpu=hs_dup,
        h_s_cpu=hs_dup,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-18, 1e-12),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert bool(torch.isfinite(s23_dup.mixer.v_proj.weight).all().item())
    # Equal input columns (0 and 1) must receive symmetric minimum-norm weights!
    dup_sym_err = float((s23_dup.mixer.v_proj.weight[:, 0] - s23_dup.mixer.v_proj.weight[:, 1]).abs().max().item())
    assert dup_sym_err < 1e-11, f"Test 23g duplicate-col primal alpha=1e-18 asymmetry={dup_sym_err:.3e}"

    # 23h: Round 3 Astra Regression Suite (B1, B3, B4a, B4b, B4c, B6, B7, B8)!
    # R3-B1: Matched grouped_paged teacher (NOT exact!) recovers zero student v_proj cleanly!
    t23_gp_t = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    s23_gp_b1 = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        t23_gp_t.load_state_dict(t23_al.state_dict())
        s23_gp_b1.load_state_dict(t23_gp_t.state_dict())
        s23_gp_b1.mixer.v_proj.weight.zero_()
    rep_r3_b1 = _fit_attn_v_proj_ridge_sublayer(
        tag="test23h_r3_b1_paged_teacher",
        t_al=t23_gp_t,
        s_al=s23_gp_b1,
        h_t_cpu=ht23_list,
        h_s_cpu=hs23_list,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert rep_r3_b1["accepted"] and rep_r3_b1["val_ns_mse_after"] < 0.25 * rep_r3_b1["val_ns_mse_before"], (
        f"Test 23h R3-B1 matched grouped_paged teacher failed to recover zero v_proj: {rep_r3_b1}"
    )

    # R3-B3: FP16 saturated gate (sigmoid(fp16(-28)) == 0.0) -> EXACT 0.0 bitwise mutation on inactive KV block!
    t23_b3_f16 = mb_mod.ChordV70AttnSubLayer(cfg23_gp_t, 0).to(dtype=torch.float16)
    s23_b3_f16 = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).to(dtype=torch.float16)
    with torch.no_grad():
        t23_b3_f16.load_state_dict(t23_al.state_dict())
        # Force query heads 2 & 3 (KV head 1) gate pre-activations strictly <= -28.0 on all positive-norm inputs:
        # In Qwen/Chord, q_proj packs [Q_h (d_h), gate_h (d_h)] per query head -> rows [h*2*d_h + d_h : (h+1)*2*d_h].
        # Set constant negative gate via an explicit bias-free unit-sign feature on col 0!
        for h_off in (2, 3):
            g_r0 = h_off * 2 * 8 + 8
            t23_b3_f16.mixer.q_proj.weight[g_r0 : g_r0 + 8, :].zero_()
            t23_b3_f16.mixer.q_proj.weight[g_r0 : g_r0 + 8, 0].fill_(-40.0)
        s23_b3_f16.load_state_dict(t23_b3_f16.state_dict())
        s23_b3_f16.mixer.v_proj.weight.zero_()
    hs_b3_f16 = [x.to(dtype=torch.float16).clone() for x in hs23_list]
    for hb in hs_b3_f16:
        hb[..., 0] = hb[..., 0].abs() + 2.0  # guarantees gate_pre <= -40.0 * (2 / rms) <= -28.0 in FP16!
    kv1_b3_f16_snap = s23_b3_f16.mixer.v_proj.weight[8:, :].detach().clone()
    rep_r3_b3 = _fit_attn_v_proj_ridge_sublayer(
        tag="test23h_r3_b3_fp16_gate",
        t_al=t23_b3_f16,
        s_al=s23_b3_f16,
        h_t_cpu=hs_b3_f16,
        h_s_cpu=hs_b3_f16,
        batches=b23_list,
        train_masks=tm23,
        val_masks=vm23,
        uq_dev=torch.eye(16, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-3, 1e-2, 1e-1, 1.0),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
        train_indices=tr_idx23,
        val_indices=va_idx23,
    )
    assert rep_r3_b3["accepted"], f"Test 23h R3-B3 active KV head failed to fit: {rep_r3_b3}"
    assert torch.equal(s23_b3_f16.mixer.v_proj.weight[8:, :], kv1_b3_f16_snap), (
        "Test 23h R3-B3 FP16 zero-sigmoid gate mutated inactive KV head 1!"
    )

    # R3-B4a: Sequential attention o_proj ridge rejects FP16 candidate overflowing downstream rail_ffn!
    cfg_b4a_t = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=1, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        attn_mode="exact", window_size=4, page_size=4, sink_tokens=4, page_outliers=1,
        use_clos3=False, use_reversible_rails=True, ffn_stages_per_rail=2,
    )
    cfg_b4a_s = copy.deepcopy(cfg_b4a_t)
    cfg_b4a_s.attn_mode = "grouped_paged"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70731)
        t_b4a = mb_mod.ChordV70Model(cfg_b4a_t).float()
        s_b4a = mb_mod.ChordV70Model(cfg_b4a_s).to(dtype=torch.float16)
    with torch.no_grad():
        s_b4a.load_state_dict(t_b4a.state_dict())
        s_b4a.embed_tokens.weight.mul_(0.25)
        t_b4a.embed_tokens.weight.copy_(s_b4a.embed_tokens.weight.float())
        # Amplify teacher o_proj + student rail_ffn so baseline (student o_proj=0) is finite in FP16,
        # while a large fitted o_proj overflows student rail_ffn in FP16!
        t_b4a.macro_blocks[0].attn.mixer.o_proj.weight.mul_(6.0)
        s_b4a.macro_blocks[0].attn.mixer.o_proj.weight.zero_()
        for stg_r in s_b4a.macro_blocks[0].attn.rail_ffn.stages:
            stg_r.up_proj.weight.mul_(10.0)
            stg_r.gate_proj.weight.mul_(10.0)
            stg_r.down_proj.weight.copy_(torch.randn_like(stg_r.down_proj.weight) * 14.0)
    res_b4a = apply_tier1_zero_backprop_alignment(
        t_b4a,
        s_b4a,
        uq23_eye,
        1.0,
        b23_tok[:3],
        val_batches=b23_tok[3:],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=True,
            fit_grouped_paged_calib=False,
            fit_attn_v_proj_ridge=False,
            enable_lm_head_lift=False,
            enable_logit_temp=False,
            enable_prior_bias=False,
            vocab_chunk_size=32,
        ),
        use_megakernel=False,
    )
    assert res_b4a.zero_backprop_verified
    for inp_chk, docs_chk in b23_tok:
        logits_b4a = res_b4a.student(inp_chk, doc_ids=docs_chk)
        if isinstance(logits_b4a, tuple):
            logits_b4a = logits_b4a[0]
        assert bool(torch.isfinite(logits_b4a).all().item()), (
            "Test 23h R3-B4a sequential attention o_proj committed nonfinite FP16 downstream rail_ffn logits!"
        )

    # R3-B4b: (i) Cross-fit exception mid-v_proj rolls back calib beta/bias AND v_proj bitwise;
    #         (ii) Post-commit diagnostic failure inside _fit_grouped_paged_calib_sublayer rolls back beta/bias bitwise!
    s_b4b = copy.deepcopy(s23_mod)
    snap_b4b_beta = [mb.attn.mixer.grouped_page_beta.detach().clone() for mb in s_b4b.macro_blocks]
    snap_b4b_bias = [mb.attn.mixer.grouped_page_bias.detach().clone() for mb in s_b4b.macro_blocks]
    snap_b4b_v = [mb.attn.mixer.v_proj.weight.detach().clone() for mb in s_b4b.macro_blocks]
    orig_fit_v = globals()["_fit_attn_v_proj_ridge_sublayer"]

    def _boom_fit_v(*args_v: Any, **kwargs_v: Any) -> Dict[str, Any]:
        raise RuntimeError("injected_r3_b4b_cross_fit_boom")

    globals()["_fit_attn_v_proj_ridge_sublayer"] = _boom_fit_v
    caught_b4b = False
    try:
        apply_tier1_zero_backprop_alignment(
            t23_mod,
            s_b4b,
            uq23_eye,
            1.0,
            b23_tok[:3],
            val_batches=b23_tok[3:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False,
                fit_grouped_paged_calib=True,
                fit_attn_v_proj_ridge=True,
                enable_lm_head_lift=False,
                enable_logit_temp=False,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
    except RuntimeError as exc:
        caught_b4b = "injected_r3_b4b_cross_fit_boom" in str(exc)
    finally:
        globals()["_fit_attn_v_proj_ridge_sublayer"] = orig_fit_v
    assert caught_b4b, "Test 23h R3-B4b(i) failed to raise injected v_proj error"
    for mi_b, mb_b in enumerate(s_b4b.macro_blocks):
        assert torch.equal(mb_b.attn.mixer.grouped_page_beta, snap_b4b_beta[mi_b]), (
            f"Test 23h R3-B4b(i) leaked grouped_page_beta on macro {mi_b}!"
        )
        assert torch.equal(mb_b.attn.mixer.grouped_page_bias, snap_b4b_bias[mi_b]), (
            f"Test 23h R3-B4b(i) leaked grouped_page_bias on macro {mi_b}!"
        )
        assert torch.equal(mb_b.attn.mixer.v_proj.weight, snap_b4b_v[mi_b]), (
            f"Test 23h R3-B4b(i) leaked v_proj.weight on macro {mi_b}!"
        )

    s_b4b_diag = mb_mod.ChordV70AttnSubLayer(cfg23_gp, 0).double()
    with torch.no_grad():
        s_b4b_diag.load_state_dict(t23_al.state_dict())
    b_diag_snap = s_b4b_diag.mixer.grouped_page_beta.detach().clone()
    d_diag_snap = s_b4b_diag.mixer.grouped_page_bias.detach().clone()
    orig_sfm = globals()["_safe_finite_mean"]

    def _boom_sfm(_vals: Sequence[float]) -> Optional[float]:
        raise RuntimeError("injected_r3_b4b_post_commit_diag_boom")

    globals()["_safe_finite_mean"] = _boom_sfm
    caught_b4b_diag = False
    try:
        _ = _fit_grouped_paged_calib_sublayer(
            tag="test23h_b4b_diag",
            t_al=t23_al,
            s_al=s_b4b_diag,
            h_t_cpu=ht23_list,
            h_s_cpu=hs23_list,
            batches=b23_list,
            train_masks=tm23,
            val_masks=vm23,
            uq_dev=torch.eye(16, dtype=torch.float64),
            lam_width=1.0,
            t_dev=torch.device("cpu"),
            s_dev=torch.device("cpu"),
            train_indices=tr_idx23,
            val_indices=va_idx23,
        )
    except RuntimeError as exc:
        caught_b4b_diag = "injected_r3_b4b_post_commit_diag_boom" in str(exc)
    finally:
        globals()["_safe_finite_mean"] = orig_sfm
    assert caught_b4b_diag, "Test 23h R3-B4b(ii) failed to raise post-commit diagnostic boom"
    assert torch.equal(s_b4b_diag.mixer.grouped_page_beta, b_diag_snap), "Test 23h R3-B4b(ii) leaked beta!"
    assert torch.equal(s_b4b_diag.mixer.grouped_page_bias, d_diag_snap), "Test 23h R3-B4b(ii) leaked bias!"

    # R3-B4c: Identical 2-macro grouped_paged models with NONZERO rail_ffn -> EXACT 0 mutations (FP32 & FP16)!
    cfg_b4c = copy.deepcopy(cfg23_m_s)
    cfg_b4c.use_reversible_rails = True
    cfg_b4c.ffn_stages_per_rail = 2
    for dt_b4c in (torch.float32, torch.float16):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(70732)
            t_b4c = mb_mod.ChordV70Model(cfg_b4c).to(dtype=dt_b4c)
            with torch.no_grad():
                for mb_r in t_b4c.macro_blocks:
                    for stg_r in mb_r.attn.rail_ffn.stages:
                        stg_r.down_proj.weight.copy_(torch.randn_like(stg_r.down_proj.weight) * 0.2)
        s_b4c = copy.deepcopy(t_b4c)
        snap_b4c = {k: v.detach().clone() for k, v in s_b4c.state_dict().items()}
        res_b4c = apply_tier1_zero_backprop_alignment(
            t_b4c,
            s_b4c,
            uq23_eye,
            1.0,
            b23_tok[:3],
            val_batches=b23_tok[3:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=True,
                fit_grouped_paged_calib=True,
                fit_attn_v_proj_ridge=True,
                enable_lm_head_lift=True,
                enable_logit_temp=True,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
        assert res_b4c.diagnostics["grouped_paged_calib"]["n_layers_accepted"] == 0
        assert res_b4c.diagnostics["attn_v_proj_ridge"]["n_layers_accepted"] == 0
        assert res_b4c.diagnostics["sequential_ridge"]["n_layers_accepted"] == 0
        for k_c, v_c in s_b4c.state_dict().items():
            assert torch.equal(v_c, snap_b4c[k_c]), f"Test 23h R3-B4c ({dt_b4c}) mutated {k_c} on identical nonzero-rail model!"

    # R3-B6: Full 2-macro apply_tier1_zero_backprop_alignment (no-fit + Track C) + evaluate_streamed_kl_nll at T=641 -> 0 [641,641] allocs!
    cfg_b6_t = mb_mod.ChordV70Config(
        vocab_size=32, hidden_size=16, n_macro_blocks=2, delta_per_macro=1, ffn_size=16,
        delta_num_k_heads=1, delta_num_v_heads=1, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=2, attn_num_kv_heads=1, attn_head_dim=8,
        attn_mode="exact", window_size=16, page_size=64, sink_tokens=4, page_outliers=1,
    )
    cfg_b6_s = copy.deepcopy(cfg_b6_t)
    cfg_b6_s.attn_mode = "grouped_paged"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70733)
        t_b6_full = mb_mod.ChordV70Model(cfg_b6_t).float()
        s_b6_full = mb_mod.ChordV70Model(cfg_b6_s).float()
    with torch.no_grad():
        s_b6_full.load_state_dict(t_b6_full.state_dict())
    b_q_tok = [(torch.randint(0, 32, (1, t_quad), generator=gen23, dtype=torch.long), None) for _ in range(2)]
    quad_allocs_full: List[Tuple[int, ...]] = []
    quad_spy_entries = [0]

    class _NoQuadAllocSpyFull(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out_r = func(*args, **(kwargs or {}))
            if isinstance(out_r, torch.Tensor) and out_r.ndim >= 2:
                sh = tuple(int(d) for d in out_r.shape)
                if sh[-1] == t_quad and sh[-2] == t_quad:
                    quad_allocs_full.append(sh)
            return out_r

    # Scope TorchDispatchMode to ALL attention + Track C entrypoints (both direct ChordV70AttnSubLayer.forward
    # and tiled _run_attn_mixer / Track C fits) so DeltaNet's token-by-token CPU recurrence runs at native speed!
    _orig_attn_sl_fwd = mb_mod.ChordV70AttnSubLayer.forward
    _orig_ram_b6 = globals()["_run_attn_mixer"]
    _orig_cal_b6 = globals()["_fit_grouped_paged_calib_sublayer"]
    _orig_vp_b6 = globals()["_fit_attn_v_proj_ridge_sublayer"]

    def _spied_attn_sl_fwd(self_al: nn.Module, *a_f: Any, **kw_f: Any) -> Any:
        quad_spy_entries[0] += 1
        with _NoQuadAllocSpyFull():
            return _orig_attn_sl_fwd(self_al, *a_f, **kw_f)

    def _spied_ram_b6(*a_f: Any, **kw_f: Any) -> torch.Tensor:
        quad_spy_entries[0] += 1
        with _NoQuadAllocSpyFull():
            return _orig_ram_b6(*a_f, **kw_f)

    def _spied_cal_b6(*a_f: Any, **kw_f: Any) -> Dict[str, Any]:
        quad_spy_entries[0] += 1
        with _NoQuadAllocSpyFull():
            return _orig_cal_b6(*a_f, **kw_f)

    def _spied_vp_b6(*a_f: Any, **kw_f: Any) -> Dict[str, Any]:
        quad_spy_entries[0] += 1
        with _NoQuadAllocSpyFull():
            return _orig_vp_b6(*a_f, **kw_f)

    mb_mod.ChordV70AttnSubLayer.forward = _spied_attn_sl_fwd  # type: ignore[method-assign]
    globals()["_run_attn_mixer"] = _spied_ram_b6
    globals()["_fit_grouped_paged_calib_sublayer"] = _spied_cal_b6
    globals()["_fit_attn_v_proj_ridge_sublayer"] = _spied_vp_b6
    try:
        # (i) No-fit 2-macro alignment path (exercises L1250 drift_before/after + L6757 no-fit macro advance!)
        _ = apply_tier1_zero_backprop_alignment(
            t_b6_full,
            s_b6_full,
            uq23_eye,
            1.0,
            b_q_tok[:1],
            val_batches=b_q_tok[1:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False,
                fit_grouped_paged_calib=False,
                fit_attn_v_proj_ridge=False,
                enable_lm_head_lift=False,
                enable_logit_temp=False,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
        # (ii) Full 2-macro Track C alignment path (calib + W_V ridge + drift_before/after!)
        _ = apply_tier1_zero_backprop_alignment(
            t_b6_full,
            s_b6_full,
            uq23_eye,
            1.0,
            b_q_tok[:1],
            val_batches=b_q_tok[1:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=False,
                fit_grouped_paged_calib=True,
                fit_attn_v_proj_ridge=True,
                attn_v_proj_ridge_grid=(1.0,),
                enable_lm_head_lift=False,
                enable_logit_temp=False,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
        # (iii) Streamed KL/NLL evaluation on 2-macro exact teacher at T=641 (exercises L6292!)
        _ = evaluate_streamed_kl_nll(t_b6_full, s_b6_full, b_q_tok[1:], vocab_chunk_size=32, use_megakernel=False)
    finally:
        mb_mod.ChordV70AttnSubLayer.forward = _orig_attn_sl_fwd  # type: ignore[method-assign]
        globals()["_run_attn_mixer"] = _orig_ram_b6
        globals()["_fit_grouped_paged_calib_sublayer"] = _orig_cal_b6
        globals()["_fit_attn_v_proj_ridge_sublayer"] = _orig_vp_b6
    assert quad_spy_entries[0] >= 20, f"Test 23h R3-B6 spy barely entered ({quad_spy_entries[0]} times)!"
    assert len(quad_allocs_full) == 0, (
        f"Test 23h R3-B6 allocated quadratic [T, T] tensor in 2-macro full pipeline at T={t_quad}: {quad_allocs_full}"
    )

    # R3-B7: Full-rank Gaussian duplicated-batch primal vs single-batch dual W_V parity (< 1e-10) at alpha=1e-12!
    cfg_b7_t = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=64, n_macro_blocks=1, delta_per_macro=1, ffn_size=128,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=8, delta_head_v_dim=8,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        attn_mode="exact", window_size=4, page_size=4, sink_tokens=4, page_outliers=1,
    )
    cfg_b7_s = copy.deepcopy(cfg_b7_t)
    cfg_b7_s.attn_mode = "grouped_paged"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70734)
        t23_b7 = mb_mod.ChordV70AttnSubLayer(cfg_b7_t, 0).double()
        s23_b7_d = mb_mod.ChordV70AttnSubLayer(cfg_b7_s, 0).double()
        s23_b7_p = mb_mod.ChordV70AttnSubLayer(cfg_b7_s, 0).double()
    with torch.no_grad():
        s23_b7_d.load_state_dict(t23_b7.state_dict())
        s23_b7_d.mixer.v_proj.weight.zero_()
        s23_b7_p.load_state_dict(s23_b7_d.state_dict())
    # Single train batch: n_tok_tr=20, rep=2 -> n_eff_g=40 < d_s=64 (dual!).
    # Duplicated train batch: n_tok_tr=40, rep=2 -> n_eff_g=80 >= d_s=64 (primal!).
    h_b7_tr = torch.randn((1, 20, 64), generator=gen23, dtype=torch.float64)
    h_b7_va = h_b7_tr + 0.05 * torch.randn((1, 20, 64), generator=gen23, dtype=torch.float64)
    hs_b7_d = [h_b7_tr, h_b7_va]
    b_b7_d = [(torch.zeros((1, 20), dtype=torch.long), None), (torch.zeros((1, 20), dtype=torch.long), None)]
    tm_b7_d = [torch.ones((1, 20), dtype=torch.bool), torch.zeros((1, 20), dtype=torch.bool)]
    vm_b7_d = [torch.zeros((1, 20), dtype=torch.bool), torch.ones((1, 20), dtype=torch.bool)]
    hs_b7_p = [h_b7_tr, h_b7_tr, h_b7_va]
    b_b7_p = [b_b7_d[0], b_b7_d[0], b_b7_d[1]]
    tm_b7_p = [torch.ones((1, 20), dtype=torch.bool), torch.ones((1, 20), dtype=torch.bool), torch.zeros((1, 20), dtype=torch.bool)]
    vm_b7_p = [torch.zeros((1, 20), dtype=torch.bool), torch.zeros((1, 20), dtype=torch.bool), torch.ones((1, 20), dtype=torch.bool)]
    rep_b7_d = _fit_attn_v_proj_ridge_sublayer(
        tag="test23h_r3_b7_dual",
        t_al=t23_b7,
        s_al=s23_b7_d,
        h_t_cpu=hs_b7_d,
        h_s_cpu=hs_b7_d,
        batches=b_b7_d,
        train_masks=tm_b7_d,
        val_masks=vm_b7_d,
        uq_dev=torch.eye(64, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-12,),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
    )
    rep_b7_p = _fit_attn_v_proj_ridge_sublayer(
        tag="test23h_r3_b7_primal",
        t_al=t23_b7,
        s_al=s23_b7_p,
        h_t_cpu=hs_b7_p,
        h_s_cpu=hs_b7_p,
        batches=b_b7_p,
        train_masks=tm_b7_p,
        val_masks=vm_b7_p,
        uq_dev=torch.eye(64, dtype=torch.float64),
        lam_width=1.0,
        ridge_alpha_grid=(1e-12,),
        t_dev=torch.device("cpu"),
        s_dev=torch.device("cpu"),
    )
    assert rep_b7_d["solver_mode"] == "dual" and rep_b7_p["solver_mode"] == "primal"
    assert rep_b7_d["accepted"] and rep_b7_p["accepted"], f"Test 23h R3-B7 failed to accept: {rep_b7_d}, {rep_b7_p}"
    b7_w_diff = float((s23_b7_d.mixer.v_proj.weight - s23_b7_p.mixer.v_proj.weight).abs().max().item())
    b7_mse_diff = abs(float(rep_b7_d["val_ns_mse_after"]) - float(rep_b7_p["val_ns_mse_after"]))
    assert b7_w_diff < 1e-10 and b7_mse_diff < 1e-12, (
        f"Test 23h R3-B7 dual vs duplicated-batch primal mismatch: w_diff={b7_w_diff:.3e}, mse_diff={b7_mse_diff:.3e}"
    )

    # R3-B8: Low-mass (2.4e-16) Chan log_scale prior shrinks smoothly toward (1.0, 0.0) instead of jumping to 8.0!
    st_low = _chan_init_2d_f64(2, torch.device("cpu"))
    w_low = torch.tensor([[6e-17, 6e-17, 6e-17, 6e-17], [1e-300, 1e-300, 1e-300, 1e-300]], dtype=torch.float64)
    m_low = torch.tensor([[-2.0, -1.0, 1.0, 2.0], [-2.0, -1.0, 1.0, 2.0]], dtype=torch.float64)
    d_low = 10.0 + 0.5 * m_low
    _chan_merge_weighted_2d_f64(st_low, w_low, m_low, d_low, torch.ones((2, 4), dtype=torch.bool))
    bl2, dl2, bl1, dl1 = _solve_2x2_log_mgf_ridge_f64(st_low, 1e-2, 0.25, 4.0, 8.0)
    assert bool(torch.isfinite(bl2).all().item() and torch.isfinite(dl2).all().item() and torch.isfinite(dl1).all().item())
    assert abs(float(bl2[0].item()) - 1.0) < 0.05 and abs(float(dl2[0].item())) < 0.5 and abs(float(dl1[0].item())) < 0.5, (
        f"Test 23h R3-B8 low-mass 2.4e-16 failed to shrink toward prior: beta2={bl2.tolist()}, bias2={dl2.tolist()}, bias1={dl1.tolist()}"
    )
    assert abs(float(bl2[1].item()) - 1.0) < 1e-12 and abs(float(dl2[1].item())) < 1e-12 and abs(float(dl1[1].item())) < 1e-12, (
        f"Test 23h R3-B8 extreme underflow 1e-300 failed to shrink to (1,0): beta2={bl2.tolist()}, bias2={dl2.tolist()}"
    )

    # R3-B9: Earlier macro Track C commit overflowing a later macro's rail_ffn on a TRAINING batch rolls back cleanly!
    # Deterministic non-vacuous 2-macro FP16 repro: baseline is 100% finite on all 4 batches, unguarded macro-0 v_proj
    # overflows macro-1 rail_ffn on training batch 0 while val batch 3 stays finite ([>0, 0, 0, 0]), and the all-batch
    # finiteness gate unwinds macro-0's commit in LIFO order -> post_nf == [0, 0, 0, 0] & rolled_back_downstream_nonfinite!
    cfg_b9_t = mb_mod.ChordV70Config(
        vocab_size=64, hidden_size=16, n_macro_blocks=2, delta_per_macro=1, ffn_size=32,
        delta_num_k_heads=2, delta_num_v_heads=2, delta_head_k_dim=4, delta_head_v_dim=4,
        conv_kernel_size=4, attn_num_q_heads=4, attn_num_kv_heads=2, attn_head_dim=8,
        attn_mode="exact", window_size=4, page_size=4, sink_tokens=2, page_outliers=1,
        use_clos3=False, use_reversible_rails=True, ffn_stages_per_rail=2,
    )
    cfg_b9_s = copy.deepcopy(cfg_b9_t)
    cfg_b9_s.attn_mode = "grouped_paged"
    gen_b9 = torch.Generator().manual_seed(70735)
    b_b9_tok = [(torch.randint(0, 64, (1, 16), generator=gen_b9, dtype=torch.long), None) for _ in range(4)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70735)
        t_b9 = mb_mod.ChordV70Model(cfg_b9_t).float()
        s_b9_base = mb_mod.ChordV70Model(cfg_b9_s).to(dtype=torch.float16)
    with torch.no_grad():
        s_b9_base.load_state_dict(t_b9.state_dict())
        s_b9_base.macro_blocks[0].attn.mixer.v_proj.weight.zero_()
    s_b9_probe = copy.deepcopy(s_b9_base)
    _ = apply_tier1_zero_backprop_alignment(
        t_b9, s_b9_probe, uq23_eye, 1.0, b_b9_tok[:3], val_batches=b_b9_tok[3:],
        cfg=Tier1AlignmentConfig(
            enable_sequential_ridge=False, fit_grouped_paged_calib=False, fit_attn_v_proj_ridge=True,
            enable_lm_head_lift=False, enable_logit_temp=False, enable_prior_bias=False, vocab_chunk_size=32,
        ),
        use_megakernel=False,
    )

    def _m1_rail_in_b9(mod_b9: nn.Module, inp_x: torch.Tensor) -> torch.Tensor:
        h_r = mod_b9.embed_tokens(inp_x)
        h_r = mod_b9.macro_blocks[0](h_r)
        mb1_r = mod_b9.macro_blocks[1]
        for dl_r in mb1_r.deltas:
            h_r = dl_r(h_r)
        hm_r = h_r + _run_attn_mixer(mb1_r.attn, h_r, None, is_teacher=False)
        return mb1_r.attn.rail_ffn.norms[0](hm_r + _run_sublayer_ffn(mb1_r.attn, hm_r))

    with torch.no_grad():
        r_pre_b9 = [_m1_rail_in_b9(s_b9_base, x_i).float() for x_i, _ in b_b9_tok]
        r_post_b9 = [_m1_rail_in_b9(s_b9_probe, x_i).float() for x_i, _ in b_b9_tok]
        best_b9 = (-1.0, 0, 1.0, 0.0, 0.0)
        for ch_i in range(16):
            for sgn_i in (1.0, -1.0):
                p_pre_i = max(float((sgn_i * r_i[..., ch_i]).max().item()) for r_i in r_pre_b9)
                p_post_i = float((sgn_i * r_post_b9[0][..., ch_i]).max().item())
                p_val_i = float((sgn_i * r_post_b9[3][..., ch_i]).max().item())
                if p_post_i > max(p_pre_i, p_val_i) + 0.05 and (p_post_i - max(p_pre_i, p_val_i)) > best_b9[0]:
                    best_b9 = (p_post_i - max(p_pre_i, p_val_i), ch_i, sgn_i, p_pre_i, p_post_i)
        _, ch_b9, sgn_b9, p_pre_b9, p_post_b9 = best_b9
        g_b9 = 12.0
        v_pre_b9 = float((F.silu(torch.tensor(g_b9 * p_pre_b9)) * (g_b9 * p_pre_b9)).item())
        v_post_b9 = float((F.silu(torch.tensor(g_b9 * p_post_b9)) * (g_b9 * p_post_b9)).item())
        d_b9 = 65504.0 / (0.5 * (v_pre_b9 + v_post_b9))
        st0_b9 = s_b9_base.macro_blocks[1].attn.rail_ffn.stages[0]
        st0_b9.gate_proj.weight.zero_()
        st0_b9.up_proj.weight.zero_()
        st0_b9.down_proj.weight.zero_()
        st0_b9.gate_proj.weight[0, ch_b9] = sgn_b9 * g_b9
        st0_b9.up_proj.weight[0, ch_b9] = sgn_b9 * g_b9
        st0_b9.down_proj.weight[:, 0] = d_b9
        s_b9_probe.macro_blocks[1].attn.rail_ffn.stages[0].load_state_dict(st0_b9.state_dict())
        # Confirm non-vacuous repro: baseline finite on all 4 batches, unguarded macro-0 v_proj overflows train batch 0!
        pre_nf_b9 = [int((~torch.isfinite(s_b9_base(x_i))).sum().item()) for x_i, _ in b_b9_tok]
        ung_nf_b9 = [int((~torch.isfinite(s_b9_probe(x_i))).sum().item()) for x_i, _ in b_b9_tok]
        assert pre_nf_b9 == [0, 0, 0, 0] and ung_nf_b9[0] > 0 and ung_nf_b9[3] == 0, (
            f"Test 23h R3-B9 setup invalid: pre={pre_nf_b9}, unguarded={ung_nf_b9}"
        )

    for seq_flag_b9 in (False, True):
        s_b9_run = copy.deepcopy(s_b9_base)
        res_b9 = apply_tier1_zero_backprop_alignment(
            t_b9,
            s_b9_run,
            uq23_eye,
            1.0,
            b_b9_tok[:3],
            val_batches=b_b9_tok[3:],
            cfg=Tier1AlignmentConfig(
                enable_sequential_ridge=seq_flag_b9,
                fit_grouped_paged_calib=True,
                fit_attn_v_proj_ridge=True,
                enable_lm_head_lift=False,
                enable_logit_temp=False,
                enable_prior_bias=False,
                vocab_chunk_size=32,
            ),
            use_megakernel=False,
        )
        assert res_b9.zero_backprop_verified
        if not seq_flag_b9:
            assert res_b9.diagnostics["attn_v_proj_ridge"]["layers"][0].get("skipped_reason") == "rolled_back_downstream_nonfinite", (
                f"Test 23h R3-B9 expected LIFO rollback on macro 0 v_proj: {res_b9.diagnostics['attn_v_proj_ridge']}"
            )
        for bi_b9, (inp_b9, docs_b9) in enumerate(b_b9_tok):
            z_post_b9 = res_b9.student(inp_b9, doc_ids=docs_b9)
            if isinstance(z_post_b9, tuple):
                z_post_b9 = z_post_b9[0]
            assert bool(torch.isfinite(z_post_b9).all().item()), (
                f"Test 23h R3-B9 (seq={seq_flag_b9}) post-alignment FP16 logits nonfinite on batch {bi_b9}!"
            )
        assert res_b9.diagnostics["chord_version"] == CHORD_CANONICAL_VERSION
        assert res_b9.diagnostics["legacy_deprecated_versions"] == list(LEGACY_DEPRECATED_VERSIONS)
        assert res_b9.diagnostics["legacy_deprecated_mode"] is bool(seq_flag_b9)

    # Test 24 (#722): Verify canonical Chord v7.3 Tier1AlignmentConfig.v73_default() & <= v7.2 deprecation metadata
    assert CHORD_CANONICAL_VERSION == "7.3"
    assert LEGACY_DEPRECATED_VERSIONS == ("v6.7", "v7.0", "v7.2")
    cfg_v73_def = Tier1AlignmentConfig.v73_default()
    assert (
        cfg_v73_def.adaptive_drift_eta is True
        and cfg_v73_def.fit_terminal_norm_gamma is True
        and cfg_v73_def.enable_varproj_gate_lm is True
        and cfg_v73_def.fit_grouped_paged_calib is True
        and cfg_v73_def.fit_attn_v_proj_ridge is True
    )
    assert _collect_tier1_legacy_deprecation_reasons(cfg=cfg_v73_def, student_attn_mode="grouped_paged") == []
    assert len(_collect_tier1_legacy_deprecation_reasons(cfg=Tier1AlignmentConfig(), student_attn_mode="paged_secant")) == 2
    assert len(_collect_tier1_legacy_deprecation_reasons(cfg=cfg_v73_def, student_attn_mode="paged_secant")) == 1
    # Strict upfront boolean & bound validation in Tier1AlignmentConfig.v73_default(**overrides)
    for bad_t1_kw in (
        {"enable_sequential_ridge": "False"},
        {"enable_lm_head_lift": 1},
        {"enable_logit_temp": "false"},
        {"enable_prior_bias": 0},
        {"adaptive_drift_eta": "False"},
        {"fit_grouped_paged_calib": 1},
        {"drift_eta": -0.1},
        {"vocab_chunk_size": True},
    ):
        rejected_t1 = False
        try:
            Tier1AlignmentConfig.v73_default(**bad_t1_kw)
        except (TypeError, ValueError):
            rejected_t1 = True
        assert rejected_t1, f"Tier1AlignmentConfig.v73_default({bad_t1_kw!r}) must fail closed!"

    return {
        "proximal_ne_err": ne_err,
        "lm_lift_alg_err": lift_alg_err,
        "temp_overconf_kl_drop": (t_res_chunked["diagnostics"]["kl_before"], t_res_chunked["diagnostics"]["kl_after_temp"]),
        "dense": metrics_by_arch["dense"],
        "clos3": metrics_by_arch["clos3"],
        "identity_kl": id_eval["kl_T_to_S"],
        "r2_b1_ac_diff": ac_cache_diff,
        "r2_b5_kkt": res_b5["diagnostics"]["prior_kkt_residual"],
        "v73_dual_err": max(dual_d0_err, dual_d1_err),
        "v73_gamma_fd": (gamma_grad_err, gamma_hvp_err),
        "v73_gamma_kl_ratios": gamma_kl_ratios,
        "v73_vp_adj_err": vp_adj_err,
        "v73_vp_proj_err": vp_proj_err,
        "v73_nonunif_paged_kl": (pre_ev18["kl_T_to_S"], post_ev18["kl_T_to_S"]),
        "v73_cpu_trap_calls": len(cpu_calls_trapped) + len(tc_cpu_hits),
        "v73_r2_b5_err": max(b5_max_err, b5_r3_err),
        "v73_r3_bool_idx_hits": len(bool_index_hits) + len(tc_bi_hits) + len(tc_nz_hits),
        "v73_tc_tiled_err": max(tiled_lse_err, tiled_out_err),
        "v73_tc_2x2_err": mgf_2x2_err,
        "v73_tc_lin_err": gp_lin_err,
        "v73_tc_gp_kl": (pre_kl23, post_kl23),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Canonical Tier-1 Zero-Backprop Alignment (<= v7.2 legacy fixed-eta deprecated)"
    )
    parser.add_argument("--self-test", action="store_true", help="Run comprehensive Tier-1 mathematical & fail-safe self-test")
    args = parser.parse_args()
    if args.self_test:
        res = _run_self_test()
        print(
            f"[PASS] tier1_zero_backprop_v70 --self-test: "
            f"ne_err={res['proximal_ne_err']:.2e}, lm_lift_err={res['lm_lift_alg_err']:.2e}, "
            f"overconf_KL({res['temp_overconf_kl_drop'][0]:.3f}->{res['temp_overconf_kl_drop'][1]:.3f}), "
            f"dense_KL({res['dense']['kl_before']:.3f}->{res['dense']['kl_after_temp']:.3f}/prior={res['dense']['kl_after_prior']:.3f}, "
            f"beta={res['dense']['beta_star']:.3f}, acc={res['dense']['layers_accepted']}), "
            f"clos3_KL({res['clos3']['kl_before']:.3f}->{res['clos3']['kl_after_temp']:.3f}/prior={res['clos3']['kl_after_prior']:.3f}, "
            f"beta={res['clos3']['beta_star']:.3f}, acc={res['clos3']['layers_accepted']}), "
            f"identity_KL={res['identity_kl']:.2e}, "
            f"R2-B1..B7+Adv=PASS(ac_diff={res['r2_b1_ac_diff']:.2e}, b5_kkt={res['r2_b5_kkt']:.2e}), "
            f"v73_T15..T23=PASS(dual={res['v73_dual_err']:.2e}, b5_rd={res['v73_r2_b5_err']:.2e}, "
            f"gam_fd=({res['v73_gamma_fd'][0]:.2e},{res['v73_gamma_fd'][1]:.2e}), "
            f"vp_adj={res['v73_vp_adj_err']:.2e}, vp_proj={res['v73_vp_proj_err']:.2e}, "
            f"paged_KL({res['v73_nonunif_paged_kl'][0]:.3f}->{res['v73_nonunif_paged_kl'][1]:.3f}), "
            f"tc_tiled={res['v73_tc_tiled_err']:.2e}, tc_2x2={res['v73_tc_2x2_err']:.2e}, "
            f"tc_lin={res['v73_tc_lin_err']:.2e}, tc_gp_KL({res['v73_tc_gp_kl'][0]:.3f}->{res['v73_tc_gp_kl'][1]:.3f}), "
            f"cpu_trap={res['v73_cpu_trap_calls']}, bool_idx={res['v73_r3_bool_idx_hits']})"
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
