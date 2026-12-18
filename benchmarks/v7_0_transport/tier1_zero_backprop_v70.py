# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tier-1 Zero-Backprop Alignment & Sublayer Drift Diagnostics for Chord v7.0.

Implements the mathematically certified zero-backprop alignment pipeline formalized
in ``Chord/ZeroBackpropAlignmentV70.lean`` with strict zero-backpropagation
verification (``torch.no_grad()``, all teacher & student ``p.grad`` untouched),
SM 7.5 ``cuda_v70_megakernel`` forward acceleration on CUDA (keeping
``return_trace=False`` so zero ``S_states`` are materialized), and bounded VRAM
streaming across ``V = 248,320`` vocabularies:

  1. **Sequential Proximal Layerwise Output Ridge:**
     Walks macro-blocks ``m = 0..M-1`` and sublayers sequentially, accumulating
     only ``[d_in, d_in]`` FP64 Gram matrices (never storing ``[N, d_in]``
     activations) against drift-shrunk teacher targets
     ``Y_eta = lam * dH_T @ UQ + eta * (lam * H_T @ UQ - H_S)``.
     Supports both dense ``nn.Linear`` and ``Clos3LinearV70`` (exact block-diagonal
     ``B3`` output ridge). Auto-selects ridge ``mu`` on a held-out calibration
     split and keeps ``W_atg`` bit-identical if no post-cast candidate strictly
     improves held-out calibration MSE.
  2. **Closed-Form ``d_S x d_T`` LM-Head Feature-Lift Ridge:**
     Solves ``B* = (X^T X + mu I)^{-1} (X^T H_T + mu B_0)`` in ``d_S x d_T``
     feature space (zero ``[N, V]`` memory), verifies strict improvement in BOTH
     held-out feature MSE and exact full-vocab logit MSE (via chunked
     ``G_TT = W_H^T^T W_H^T``), and streams ``W_H^{S,*} = W_H^T (B*)^T`` in
     ``vocab_chunk_size`` chunks.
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
# 0. Internal Validation, Autocast Guards & Module Import Helpers
# =============================================================================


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
        inp_c = inp.detach().cpu()
        docs_c: Optional[torch.Tensor] = None
        if docs is not None:
            if not isinstance(docs, torch.Tensor) or tuple(docs.shape) != tuple(inp_c.shape):
                raise ValueError(f"{name}[{idx}] doc_ids shape mismatch vs input_ids {tuple(inp_c.shape)}")
            docs_c = docs.detach().cpu()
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
        tr_docs = {int(x) for _, d in calib_batches if d is not None for x in d.reshape(-1).tolist()}
        va_docs = {int(x) for _, d in explicit_val_batches if d is not None for x in d.reshape(-1).tolist()}
        overlap_docs = tr_docs & va_docs
        if (not allow_shared_doc_namespace) and tr_docs and va_docs and overlap_docs:
            return {
                "batches": all_batches,
                "train_masks": train_masks,
                "val_masks": val_masks,
                "has_disjoint_val": False,
                "split_mode": "explicit_val_doc_overlap_skipped_ridge",
                "n_train_tokens": int(n_tr_tok),
                "n_val_tokens": int(n_val_tok),
                "n_train_docs": len(tr_docs),
                "n_val_docs": len(va_docs),
                "n_overlap_docs": len(overlap_docs),
            }
        return {
            "batches": all_batches,
            "train_masks": train_masks,
            "val_masks": val_masks,
            "has_disjoint_val": bool(n_tr_tok > 0 and n_val_tok > 0),
            "split_mode": "explicit_val_batches",
            "n_train_tokens": int(n_tr_tok),
            "n_val_tokens": int(n_val_tok),
            "n_train_docs": len(tr_docs) if tr_docs else None,
            "n_val_docs": len(va_docs) if va_docs else None,
        }

    batches = list(calib_batches)
    n_b = len(batches)
    any_docs = any(docs is not None for _, docs in batches)

    if any_docs:
        # Collect unique document IDs in deterministic first-appearance order across all batches.
        # Any batch with doc_ids=None receives its own unique synthetic doc ID.
        ordered_docs: List[int] = []
        seen_docs: set[int] = set()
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
            for d_val in d_ten.reshape(-1).tolist():
                di = int(d_val)
                if di not in seen_docs:
                    seen_docs.add(di)
                    ordered_docs.append(di)

        if len(ordered_docs) < 2:
            # Single article / document: cannot construct an article-disjoint validation split!
            return {
                "batches": batches,
                "train_masks": [torch.ones(inp.shape, dtype=torch.bool) for inp, _ in batches],
                "val_masks": [torch.zeros(inp.shape, dtype=torch.bool) for inp, _ in batches],
                "has_disjoint_val": False,
                "split_mode": "single_doc_skipped_ridge",
                "n_train_tokens": sum(int(inp.numel()) for inp, _ in batches),
                "n_val_tokens": 0,
                "n_train_docs": len(ordered_docs),
                "n_val_docs": 0,
            }

        n_val_docs = max(1, min(len(ordered_docs) - 1, int(round(len(ordered_docs) * val_split_frac))))
        train_doc_ids = ordered_docs[:-n_val_docs]
        val_doc_ids = ordered_docs[-n_val_docs:]
        train_doc_t = torch.tensor(train_doc_ids, dtype=torch.long)
        val_doc_t = torch.tensor(val_doc_ids, dtype=torch.long)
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
            "n_train_docs": len(train_doc_ids),
            "n_val_docs": len(val_doc_ids),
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


def _is_clos3_module(mod: nn.Module) -> bool:
    return hasattr(mod, "b1") and hasattr(mod, "b2") and hasattr(mod, "b3") and hasattr(mod, "set_factors")


# =============================================================================
# 1. Public Configuration & Result Dataclasses
# =============================================================================


@dataclass
class Tier1AlignmentConfig:
    """Configuration for Tier-1 Zero-Backprop Alignment (``ZeroBackpropAlignmentV70.lean``)."""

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

    def validate(self) -> None:
        _validate_finite_scalar(self.drift_eta, "drift_eta", min_val=0.0, max_val=1.0)
        if not self.ridge_alpha_grid:
            raise ValueError("ridge_alpha_grid must be non-empty")
        for idx, alpha in enumerate(self.ridge_alpha_grid):
            _validate_finite_scalar(alpha, f"ridge_alpha_grid[{idx}]", min_val=0.0, strict_min=True)
        if not self.lm_head_ridge_grid:
            raise ValueError("lm_head_ridge_grid must be non-empty")
        for idx, alpha in enumerate(self.lm_head_ridge_grid):
            _validate_finite_scalar(alpha, f"lm_head_ridge_grid[{idx}]", min_val=0.0, strict_min=True)
        _validate_finite_scalar(self.prior_eps, "prior_eps", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True)
        _validate_int_scalar(self.vocab_chunk_size, "vocab_chunk_size", min_val=1)
        _validate_finite_scalar(
            self.val_split_frac, "val_split_frac", min_val=0.0, max_val=1.0, strict_min=True, strict_max=True
        )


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
    """Exact global FP64 accumulator for cosine similarity, norm ratio, and relative L2 error."""

    def __init__(self) -> None:
        self.dot_sum: float = 0.0
        self.s_sq_sum: float = 0.0
        self.t_sq_sum: float = 0.0
        self.diff_sq_sum: float = 0.0
        self.n_tokens: int = 0
        self.dim: int = 0

    def update(self, h_s: torch.Tensor, h_t_proj: torch.Tensor) -> None:
        with _no_autocast_ctx():
            s64 = h_s.detach().to(dtype=torch.float64).reshape(-1, int(h_s.shape[-1]))
            t64 = h_t_proj.detach().to(dtype=torch.float64).reshape(-1, int(h_t_proj.shape[-1]))
            diff = s64 - t64
            self.dot_sum += float((s64 * t64).sum(dtype=torch.float64).item())
            self.s_sq_sum += float((s64 * s64).sum(dtype=torch.float64).item())
            self.t_sq_sum += float((t64 * t64).sum(dtype=torch.float64).item())
            self.diff_sq_sum += float((diff * diff).sum(dtype=torch.float64).item())
            self.n_tokens += int(s64.shape[0])
            self.dim = int(s64.shape[1])

    def finalize(self) -> Dict[str, float]:
        for name, val in (
            ("dot_sum", self.dot_sum),
            ("s_sq_sum", self.s_sq_sum),
            ("t_sq_sum", self.t_sq_sum),
            ("diff_sq_sum", self.diff_sq_sum),
        ):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite drift accumulator {name}={val!r}")
        s_norm = math.sqrt(max(0.0, self.s_sq_sum))
        t_norm = math.sqrt(max(0.0, self.t_sq_sum))
        diff_norm = math.sqrt(max(0.0, self.diff_sq_sum))
        cos = (
            self.dot_sum / (s_norm * t_norm)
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
            "student_rms": float(math.sqrt(max(0.0, self.s_sq_sum / denom_rms))),
            "teacher_proj_rms": float(math.sqrt(max(0.0, self.t_sq_sum / denom_rms))),
        }


def _run_delta_mixer(
    sublayer: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
) -> torch.Tensor:
    xn = sublayer.input_norm(h)
    return sublayer.mixer(xn, doc_ids=doc_ids, return_trace=False)


def _run_attn_mixer(
    sublayer: nn.Module,
    h: torch.Tensor,
    doc_ids: Optional[torch.Tensor],
    *,
    is_teacher: bool,
) -> torch.Tensor:
    xn = sublayer.input_norm(h)
    mode = "exact" if is_teacher else None
    out, _ = sublayer.mixer(xn, doc_ids=doc_ids, mode=mode, return_trace=False)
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

                            # Attention FFN sublayer
                            ht_mid_p_s = ht_mid_p.to(dtype=h_s.dtype)
                            dt_af = _run_sublayer_ffn(t_al, h_t_mid)
                            h_t = h_t_mid + dt_af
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

                            # Also compute full Macro-Block 0 teacher-forced output for uniform macro table
                            h_s_mb0_tf = s_mb(h_t_mb_in_proj, doc_ids=docs_s, return_trace=False)
                            macro_tf_accs[0].update(h_s_mb0_tf, ht_out_p)
                            macro_fr_accs[0].update(h_s, ht_out_p)
                        else:
                            h_t = t_mb(h_t, doc_ids=docs_t, return_trace=False)
                            ht_out_p = _proj_t(h_t)
                            h_s_tf = s_mb(h_t_mb_in_proj, doc_ids=docs_s, return_trace=False)
                            h_s = s_mb(h_s, doc_ids=docs_s, return_trace=False)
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
) -> Dict[str, Any]:
    """Fit proximal ridge on one output projection (Dense or Clos-3 ``B3``) with deployed replay gate (B2/B3)."""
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
) -> Dict[str, Any]:
    is_clos3 = _is_clos3_module(target_mod)
    if not is_clos3:
        if not isinstance(target_mod, nn.Linear):
            raise TypeError(f"{tag}: unsupported target module {type(target_mod).__name__}")
        w0_64 = target_mod.weight.detach().to(device=s_dev, dtype=torch.float64)  # [d_out, d_in]
        d_out, d_in = int(w0_64.shape[0]), int(w0_64.shape[1])
        g_xx_tr = torch.zeros((d_in, d_in), dtype=torch.float64, device=s_dev)
        g_xr0_tr = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
        g_xx_val = torch.zeros((d_in, d_in), dtype=torch.float64, device=s_dev)
        g_xr0_val = torch.zeros((d_in, d_out), dtype=torch.float64, device=s_dev)
    else:
        b_cnt = int(target_mod.b)
        a_out = int(target_mod.a_out)
        a_mid = int(target_mod.a_mid)
        b3_0_64 = target_mod.b3.detach().to(device=s_dev, dtype=torch.float64)  # [b, a_out, a_mid]
        g_xx_tr = torch.zeros((b_cnt, a_mid, a_mid), dtype=torch.float64, device=s_dev)
        g_xr0_tr = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)
        g_xx_val = torch.zeros((b_cnt, a_mid, a_mid), dtype=torch.float64, device=s_dev)
        g_xr0_val = torch.zeros((b_cnt, a_mid, a_out), dtype=torch.float64, device=s_dev)

    r0_sq_tr = 0.0
    r0_sq_val = 0.0
    y_sq_tr = 0.0
    y_sq_val = 0.0
    n_tok_tr = 0
    n_tok_val = 0

    # Keep ONLY masked validation-token tuples on CPU (0 persistent GPU VRAM) for exact deployed replay (B2!)
    val_replay_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    h_s_cached_next: List[Optional[torch.Tensor]] = [None] * len(batches)
    captured_x: List[torch.Tensor] = []

    def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
        captured_x.append(args[0].detach())

    hook_handle = target_mod.register_forward_pre_hook(_pre_hook)
    try:
        for b_i, (_, docs_cpu) in enumerate(batches):
            docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
            ht_in = h_t_cpu[b_i].to(device=t_dev)
            hs_in = h_s_cpu[b_i].to(device=s_dev)

            dt_t = run_teacher_delta(ht_in, docs_t)
            ht_next = ht_in + dt_t
            # Advance teacher frontier immediately (teacher weights never change!)
            h_t_cpu[b_i] = ht_next.detach().cpu()

            captured_x.clear()
            ds_s = run_student_delta(hs_in, docs_s)
            if len(captured_x) != 1:
                raise RuntimeError(f"{tag}: expected 1 captured input activation, got {len(captured_x)}")
            x_in = captured_x.pop()

            hs_next_old = hs_in + ds_s
            if post_student_state is not None:
                hs_next_old = post_student_state(hs_next_old)
            h_s_cached_next[b_i] = hs_next_old.detach().cpu()

            with _no_autocast_ctx():
                dt_proj = lam_width * (dt_t.detach().to(device=s_dev, dtype=torch.float64) @ uq_dev)
                if drift_eta > 0.0:
                    ht_in_proj = lam_width * (ht_in.detach().to(device=s_dev, dtype=torch.float64) @ uq_dev)
                    y_eta = dt_proj + drift_eta * (ht_in_proj - hs_in.detach().to(dtype=torch.float64))
                else:
                    y_eta = dt_proj
                r0 = y_eta - ds_s.detach().to(dtype=torch.float64)

                n_tok_b = int(r0.shape[0] * r0.shape[1])
                r0_2d = r0.reshape(n_tok_b, -1)
                y_2d = y_eta.reshape(n_tok_b, -1)
                x_raw_2d = x_in.reshape(n_tok_b, -1)
                ds_2d = ds_s.detach().reshape(n_tok_b, -1)

                tm_flat = train_masks[b_i].reshape(-1).to(device=s_dev)
                vm_flat = val_masks[b_i].reshape(-1).to(device=s_dev)
                if bool((tm_flat & vm_flat).any().item()):
                    raise RuntimeError(f"{tag}: train_mask and val_mask overlap on batch {b_i}")

                n_t_b = int(tm_flat.sum().item())
                if n_t_b > 0:
                    r0_t = r0_2d[tm_flat]
                    y_t = y_2d[tm_flat]
                    x_t_raw = x_raw_2d[tm_flat]
                    r0_sq_tr += float((r0_t * r0_t).sum(dtype=torch.float64).item())
                    y_sq_tr += float((y_t * y_t).sum(dtype=torch.float64).item())
                    n_tok_tr += n_t_b
                    if not is_clos3:
                        x_t_64 = x_t_raw.to(device=s_dev, dtype=torch.float64)
                        g_xx_tr += x_t_64.transpose(0, 1) @ x_t_64
                        g_xr0_tr += x_t_64.transpose(0, 1) @ r0_t
                    else:
                        z_t = _clos3_stage2_features(target_mod, x_t_raw.to(device=s_dev))
                        r0_t_blk = r0_t.reshape(n_t_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                        g_xx_tr += torch.bmm(z_t.transpose(1, 2), z_t)
                        g_xr0_tr += torch.bmm(z_t.transpose(1, 2), r0_t_blk)

                n_v_b = int(vm_flat.sum().item())
                if n_v_b > 0:
                    r0_v = r0_2d[vm_flat]
                    y_v = y_2d[vm_flat]
                    x_v_raw = x_raw_2d[vm_flat]
                    ds_v = ds_2d[vm_flat]
                    # Separate target_mod contribution from any auxiliary additive path (e.g. osc_out)
                    base_proj_v = _replay_deployed_projection(target_mod, x_v_raw.to(device=s_dev), None, is_clos3=is_clos3)
                    other_v = (ds_v.to(dtype=torch.float64) - base_proj_v.to(dtype=torch.float64))
                    val_replay_items.append((x_v_raw.detach().cpu(), y_v.detach().cpu(), other_v.detach().cpu()))

                    r0_sq_val += float((r0_v * r0_v).sum(dtype=torch.float64).item())
                    y_sq_val += float((y_v * y_v).sum(dtype=torch.float64).item())
                    n_tok_val += n_v_b
                    if not is_clos3:
                        x_v_64 = x_v_raw.to(device=s_dev, dtype=torch.float64)
                        g_xx_val += x_v_64.transpose(0, 1) @ x_v_64
                        g_xr0_val += x_v_64.transpose(0, 1) @ r0_v
                    else:
                        z_v = _clos3_stage2_features(target_mod, x_v_raw.to(device=s_dev))
                        r0_v_blk = r0_v.reshape(n_v_b, int(target_mod.b), int(target_mod.a_out)).permute(1, 0, 2).contiguous()
                        g_xx_val += torch.bmm(z_v.transpose(1, 2), z_v)
                        g_xr0_val += torch.bmm(z_v.transpose(1, 2), r0_v_blk)
    finally:
        hook_handle.remove()

    # Exact baseline deployed validation residual (measured through actual deployed projection in bounded tiles!)
    replay_tok_chunk = 256
    base_dep_val_sq = 0.0
    with _no_autocast_ctx():
        for xv_c, yv_c, ov_c in val_replay_items:
            n_rv = int(xv_c.shape[0])
            for t0 in range(0, n_rv, replay_tok_chunk):
                t1 = min(n_rv, t0 + replay_tok_chunk)
                xv_d = xv_c[t0:t1].to(device=s_dev)
                yv_d = yv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                ov_d = ov_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                pred0 = _replay_deployed_projection(target_mod, xv_d, None, is_clos3=is_clos3).to(dtype=torch.float64) + ov_d
                diff0 = pred0 - yv_d
                base_dep_val_sq += float((diff0 * diff0).sum(dtype=torch.float64).item())

    # Scale ridge grid relative to mean diagonal energy tr(G_xx_tr) / d_eff
    tr_gxx = float(torch.diagonal(g_xx_tr, dim1=-2, dim2=-1).sum(dtype=torch.float64).item())
    d_scale = max(1, int(g_xx_tr.shape[-1])) if not is_clos3 else max(1, int(g_xx_tr.shape[0]) * int(g_xx_tr.shape[-1]))
    mean_diag = tr_gxx / float(d_scale)

    accepted = False
    best_alpha: Optional[float] = None
    best_mu: Optional[float] = None
    best_dep_val_sq = base_dep_val_sq
    best_tr_delta = 0.0
    best_w_new: Optional[torch.Tensor] = None
    best_rel_disp = 0.0

    # Fail-safe tolerance: strictly improve ACTUAL DEPLOYED held-out MSE beyond numerical noise (B2!)
    improve_tol = max(1e-9 * base_dep_val_sq, 1e-18 * max(y_sq_val, 1e-30))

    if math.isfinite(mean_diag) and mean_diag > 0.0 and r0_sq_tr > 0.0 and n_tok_val > 0:
        param_ref = target_mod.b3 if is_clos3 else target_mod.weight
        param_dt = param_ref.dtype
        w0_ref = b3_0_64 if is_clos3 else w0_64
        w0_norm = float(torch.linalg.norm(w0_ref).item())

        # Step 1a: Rank ridge candidates via fast FP64 Gramian displacement
        gram_candidates: List[Tuple[float, float, float, torch.Tensor, torch.Tensor]] = []
        for alpha in ridge_alpha_grid:
            mu = float(alpha) * mean_diag
            if (not math.isfinite(mu)) or mu <= 0.0:
                continue
            delta_w_t = solve_proximal_ridge_f64(g_xx_tr, g_xr0_tr, mu)  # [..., d_in, d_out]
            if not bool(torch.isfinite(delta_w_t).all().item()):
                continue
            cand_w_64 = w0_ref + delta_w_t.transpose(-1, -2)
            cand_w_cast = cand_w_64.to(dtype=param_dt)
            if not bool(torch.isfinite(cand_w_cast).all().item()):
                continue
            eff_delta_t = (cand_w_cast.to(dtype=torch.float64) - w0_ref).transpose(-1, -2)
            gram_val_delta = _eval_delta_mse_change_f64(eff_delta_t, g_xx_val, g_xr0_val)
            if math.isfinite(gram_val_delta):
                gram_candidates.append((gram_val_delta, float(alpha), float(mu), cand_w_cast, eff_delta_t))

        gram_candidates.sort(key=lambda item: item[0])

        # Step 1b: Exact deployed-projection replay on held-out val batches; commit ONLY on measured improvement (B2!)
        for _g_delta, alpha_f, mu_f, cand_w_cast, eff_delta_t in gram_candidates:
            cand_dep_sq = 0.0
            cand_fin = True
            with _no_autocast_ctx():
                for xv_c, yv_c, ov_c in val_replay_items:
                    n_rv = int(xv_c.shape[0])
                    for t0 in range(0, n_rv, replay_tok_chunk):
                        t1 = min(n_rv, t0 + replay_tok_chunk)
                        xv_d = xv_c[t0:t1].to(device=s_dev)
                        yv_d = yv_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                        ov_d = ov_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                        pred_c = _replay_deployed_projection(target_mod, xv_d, cand_w_cast, is_clos3=is_clos3)
                        if not bool(torch.isfinite(pred_c).all().item()):
                            cand_fin = False
                            break
                        diff_c = (pred_c.to(dtype=torch.float64) + ov_d) - yv_d
                        cand_dep_sq += float((diff_c * diff_c).sum(dtype=torch.float64).item())
                    if not cand_fin:
                        break
            if (
                cand_fin
                and math.isfinite(cand_dep_sq)
                and cand_dep_sq < base_dep_val_sq - improve_tol
                and ((not accepted) or cand_dep_sq < best_dep_val_sq)
            ):
                tr_delta = _eval_delta_mse_change_f64(eff_delta_t, g_xx_tr, g_xr0_tr)
                best_dep_val_sq = cand_dep_sq
                best_tr_delta = tr_delta
                best_alpha = alpha_f
                best_mu = mu_f
                best_w_new = cand_w_cast
                disp = float(torch.linalg.norm(eff_delta_t).item())
                best_rel_disp = disp / max(w0_norm, 1e-12)
                accepted = True

    if accepted and best_w_new is not None:
        if not is_clos3:
            _checked_copy_(target_mod.weight, best_w_new, f"{tag}.weight")
        else:
            target_mod.set_factors(target_mod.b1, target_mod.b2, best_w_new)
            _clear_autocast_cache()
        # Re-advance student frontier with updated sublayer weights!
        for b_i, (_, docs_cpu) in enumerate(batches):
            docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
            hs_in = h_s_cpu[b_i].to(device=s_dev)
            ds_new = run_student_delta(hs_in, docs_s)
            hs_next_new = hs_in + ds_new
            if post_student_state is not None:
                hs_next_new = post_student_state(hs_next_new)
            h_s_cpu[b_i] = hs_next_new.detach().cpu()
    else:
        for b_i in range(len(batches)):
            cached_s = h_s_cached_next[b_i]
            assert cached_s is not None
            h_s_cpu[b_i] = cached_s

    val_mse_before = base_dep_val_sq / float(max(1, n_tok_val))
    val_mse_after = max(0.0, best_dep_val_sq / float(max(1, n_tok_val)))
    tr_mse_before = r0_sq_tr / float(max(1, n_tok_tr))
    tr_mse_after = max(0.0, (r0_sq_tr + best_tr_delta) / float(max(1, n_tok_tr)))
    return {
        "layer": tag,
        "kind": "clos3_b3" if is_clos3 else "dense",
        "accepted": bool(accepted),
        "selected_alpha": best_alpha,
        "selected_mu": best_mu,
        "train_mse_before": float(tr_mse_before),
        "train_mse_after": float(tr_mse_after),
        "val_mse_before": float(val_mse_before),
        "val_mse_after": float(val_mse_after),
        "val_rel_err_before": float(math.sqrt(max(0.0, base_dep_val_sq) / max(y_sq_val, 1e-30))) if y_sq_val > 0.0 else 0.0,
        "val_rel_err_after": float(math.sqrt(max(0.0, best_dep_val_sq) / max(y_sq_val, 1e-30))) if y_sq_val > 0.0 else 0.0,
        "rel_weight_displacement": float(best_rel_disp),
    }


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
        # Step 2a: Streamed [d_T, d_T] & [d_T, d_S] head Gramians (zero [V, V] or [N, V] allocation!)
        g_tt = torch.zeros((d_t, d_t), dtype=torch.float64, device=s_dev)
        g_ts = torch.zeros((d_t, d_s), dtype=torch.float64, device=s_dev)
        ws0_sq_sum = 0.0
        for v0 in range(0, vocab_size, vocab_chunk_size):
            v1 = min(vocab_size, v0 + vocab_chunk_size)
            wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
            ws_c = w_s0[v0:v1].to(device=s_dev, dtype=torch.float64)
            g_tt += wt_c.transpose(0, 1) @ wt_c
            g_ts += wt_c.transpose(0, 1) @ ws_c
            ws0_sq_sum += float((ws_c * ws_c).sum(dtype=torch.float64).item())

        # Compute exact anchor B_0^T (shape [d_T, d_S]) satisfying W_H^T @ B_0^T ~= W_H^{S,(0)} via exact gelsd (zero ridge bias!)
        g_tt_sym = 0.5 * (g_tt + g_tt.transpose(0, 1))
        b0_t = torch.linalg.lstsq(
            g_tt_sym.detach().cpu(), g_ts.detach().cpu(), rcond=1e-15, driver="gelsd"
        ).solution.to(device=s_dev, dtype=torch.float64)
        b0 = b0_t.transpose(0, 1).contiguous()  # [d_S, d_T]

        # Check exactness of W_H^{S,(0)} in col-span(W_H^T) via streamed residual
        span_res_sq = 0.0
        for v0 in range(0, vocab_size, vocab_chunk_size):
            v1 = min(vocab_size, v0 + vocab_chunk_size)
            wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
            ws_c = w_s0[v0:v1].to(device=s_dev, dtype=torch.float64)
            diff_c = ws_c - (wt_c @ b0_t)
            span_res_sq += float((diff_c * diff_c).sum(dtype=torch.float64).item())
        in_teacher_span = (ws0_sq_sum == 0.0) or (math.sqrt(max(0.0, span_res_sq) / max(ws0_sq_sum, 1e-30)) <= 1e-4)

        # Step 2b: Accumulate strictly token-disjoint [d_S, d_S], [d_S, d_T], [d_T, d_T] Gramians (B3!)
        g_xx_tr = torch.zeros((d_s, d_s), dtype=torch.float64, device=s_dev)
        g_xr0_tr = torch.zeros((d_s, d_t), dtype=torch.float64, device=s_dev)
        r0_sq_tr = 0.0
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

            if bool(tm_flat.any().item()):
                ht_t = ht_all[tm_flat].to(device=s_dev, dtype=torch.float64)
                xs_t = xs_all[tm_flat].to(device=s_dev, dtype=torch.float64)
                r0_t = ht_t - (xs_t @ b0)
                g_xx_tr += xs_t.transpose(0, 1) @ xs_t
                g_xr0_tr += xs_t.transpose(0, 1) @ r0_t
                r0_sq_tr += float((r0_t * r0_t).sum(dtype=torch.float64).item())
                n_tok_tr += int(xs_t.shape[0])

            if bool(vm_flat.any().item()):
                ht_v_c = ht_all[vm_flat]
                xs_v_c = xs_all[vm_flat]
                val_pairs_cpu.append((xs_v_c, ht_v_c))
                ht_v = ht_v_c.to(device=s_dev, dtype=torch.float64)
                xs_v = xs_v_c.to(device=s_dev, dtype=torch.float64)
                r0_v = ht_v - (xs_v @ b0)
                g_xx_val += xs_v.transpose(0, 1) @ xs_v
                g_xr0_val += xs_v.transpose(0, 1) @ r0_v
                g_r0r0_val += r0_v.transpose(0, 1) @ r0_v
                g_hh_val += ht_v.transpose(0, 1) @ ht_v
                n_tok_val += int(xs_v.shape[0])

        if n_tok_tr == 0 or n_tok_val == 0:
            return {
                "enabled": True,
                "accepted": False,
                "skipped_reason": "no_disjoint_validation_split",
                "n_train_tokens": int(n_tok_tr),
                "n_val_tokens": int(n_tok_val),
            }

        # Exact held-out baseline logit MSE on ACTUAL deployed student.lm_head.weight (bounded <= 24 MB!)
        val_tok_chunk = 64
        if in_teacher_span:
            base_val_logit_raw = float((g_tt_sym * g_r0r0_val).sum(dtype=torch.float64).item())
        else:
            base_val_logit_raw = 0.0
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
                        base_val_logit_raw += float((diff_l * diff_l).sum(dtype=torch.float64).item())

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
            base_dep_logit_sq = 0.0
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
                        base_dep_logit_sq += float((diff0_v * diff0_v).sum(dtype=torch.float64).item())
            dep_logit_improve_tol = max(1e-9 * base_dep_logit_sq, 1e-18 * max(val_logit_energy, 1e-30))
            reported_base_logit_sq = base_dep_logit_sq
            best_val_logit_sq = base_dep_logit_sq

            for _pred_l_sq, cand_f_sq, alpha_f, mu_f, b_star in passing_cands:
                b_star_t = b_star.transpose(0, 1).contiguous()  # [d_T, d_S]
                post_cast_ok = True
                post_cast_val_sq = 0.0
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                    ws_new_c = (wt_c @ b_star_t).to(dtype=dst_dt)
                    if not bool(torch.isfinite(ws_new_c).all().item()):
                        post_cast_ok = False
                        break
                    for xs_v_c, ht_v_c in val_pairs_cpu:
                        n_bv = int(xs_v_c.shape[0])
                        for t0 in range(0, n_bv, val_tok_chunk):
                            t1 = min(n_bv, t0 + val_tok_chunk)
                            xs_m = xs_v_c[t0:t1].to(device=s_dev, dtype=dst_dt)
                            ht_m = ht_v_c[t0:t1].to(device=s_dev, dtype=torch.float64)
                            ls_dep = F.linear(xs_m, ws_new_c.to(device=s_dev, dtype=dst_dt)).to(dtype=torch.float64)
                            diff_v = ls_dep - (ht_m @ wt_c.transpose(0, 1))
                            post_cast_val_sq += float((diff_v * diff_v).sum(dtype=torch.float64).item())

                if (
                    post_cast_ok
                    and math.isfinite(post_cast_val_sq)
                    and post_cast_val_sq < base_dep_logit_sq - dep_logit_improve_tol
                ):
                    for v0 in range(0, vocab_size, vocab_chunk_size):
                        v1 = min(vocab_size, v0 + vocab_chunk_size)
                        wt_c = w_t[v0:v1].to(device=s_dev, dtype=torch.float64)
                        ws_new_c = (wt_c @ b_star_t).to(device=dst_dev, dtype=dst_dt)
                        dst_param[v0:v1].copy_(ws_new_c)
                    _clear_autocast_cache()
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
    vocab_chunk_size: int,
    device: torch.device,
    compute_marginal: bool,
    tok_chunk_size: int = 256,
) -> Dict[str, Any]:
    """Stream exact teacher entropy ``H(p_T)``, ``E_{p_T}[z_S]``, baseline ``KL(beta=1)``, and marginal ``p_bar``."""
    vocab_size, d_t = int(w_t.shape[0]), int(w_t.shape[1])
    d_s = int(w_s.shape[1])
    gemm_dt = torch.float64 if (w_t.dtype == torch.float64 or w_s.dtype == torch.float64) else torch.float32
    p_bar = torch.zeros(vocab_size, dtype=torch.float64, device=device) if compute_marginal else None

    h_ent_sum = 0.0
    ep_z_sum = 0.0
    lse_s1_sum = 0.0
    mean_z_sum = 0.0
    n_tok = 0

    with _no_autocast_ctx():
        for ht_raw, xs_raw in zip(h_t_post_list, x_s_post_list):
            ht_all = ht_raw.reshape(-1, d_t)
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(ht_all.shape[0])
            n_tok += n_b
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                ht_m = ht_all[t0:t1].to(device=device, dtype=gemm_dt)
                xs_m = xs_all[t0:t1].to(device=device, dtype=gemm_dt)
                m_cnt = t1 - t0

                # Pass 1: exact online teacher LSE + baseline student LSE (beta=1) in FP64
                max_t = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_t = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                max_s = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_s = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                sum_z = torch.zeros((m_cnt,), dtype=torch.float64, device=device)

                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=gemm_dt)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    lt_c = (ht_m @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                    ls_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)

                    c_max_t = lt_c.amax(dim=-1)
                    new_max_t = torch.maximum(max_t, c_max_t)
                    sum_t = sum_t * torch.exp(max_t - new_max_t) + torch.exp(lt_c - new_max_t.unsqueeze(-1)).sum(dim=-1)
                    max_t = new_max_t

                    c_max_s = ls_c.amax(dim=-1)
                    new_max_s = torch.maximum(max_s, c_max_s)
                    sum_s = sum_s * torch.exp(max_s - new_max_s) + torch.exp(ls_c - new_max_s.unsqueeze(-1)).sum(dim=-1)
                    max_s = new_max_s

                    sum_z += ls_c.sum(dim=-1)

                lse_t = max_t + torch.log(sum_t)
                lse_s = max_s + torch.log(sum_s)
                lse_s1_sum += float(lse_s.sum(dtype=torch.float64).item())
                mean_z_sum += float((sum_z / float(vocab_size)).sum(dtype=torch.float64).item())

                # Pass 2: exact teacher entropy, E_{p_T}[z_S], and marginal p_bar
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    wt_c = w_t[v0:v1].to(device=device, dtype=gemm_dt)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    lt_c = (ht_m @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                    ls_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    log_p = lt_c - lse_t.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    h_ent_sum += float((-(p_c * log_p)).sum(dtype=torch.float64).item())
                    ep_z_sum += float((p_c * ls_c).sum(dtype=torch.float64).item())
                    if p_bar is not None:
                        p_bar[v0:v1] += p_c.sum(dim=0, dtype=torch.float64)

    inv_n = 1.0 / float(max(1, n_tok))
    h_ent = h_ent_sum * inv_n
    ep_z = ep_z_sum * inv_n
    lse_s1 = lse_s1_sum * inv_n
    mean_z = mean_z_sum * inv_n
    ce_1 = lse_s1 - ep_z
    for name, val in (("teacher_entropy", h_ent), ("ep_z", ep_z), ("ce_beta1", ce_1), ("lse_s1", lse_s1)):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite streamed calibration statistic {name}={val!r}")
    kl_1 = max(0.0, ce_1 - h_ent)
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
    ep_z: float,
    teacher_entropy: float,
    vocab_chunk_size: int,
    device: torch.device,
    tok_chunk_size: int = 256,
) -> Tuple[float, float, float]:
    """Exact cancellation-free ``(KL(beta), dKL/dbeta, d^2KL/dbeta^2)`` streamed over vocab chunks."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    gemm_dt = torch.float64 if w_s.dtype == torch.float64 else torch.float32
    lse_sum = 0.0
    eq_z_sum = 0.0
    var_z_sum = 0.0
    n_tok = 0

    with _no_autocast_ctx():
        for xs_raw in x_s_post_list:
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(xs_all.shape[0])
            n_tok += n_b
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                xs_m = xs_all[t0:t1].to(device=device, dtype=gemm_dt)
                m_cnt = t1 - t0

                # Pass 1: exact LSE(beta * z)
                max_u = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_u = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    u_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64) * beta
                    c_max = u_c.amax(dim=-1)
                    new_max = torch.maximum(max_u, c_max)
                    sum_u = sum_u * torch.exp(max_u - new_max) + torch.exp(u_c - new_max.unsqueeze(-1)).sum(dim=-1)
                    max_u = new_max
                lse_u = max_u + torch.log(sum_u)
                lse_sum += float(lse_u.sum(dtype=torch.float64).item())

                # Pass 2: exact online weighted mean & variance via Chan-West chunk merge (zero cancellation!)
                w_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mu_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                m2_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    z_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    q_c = torch.exp(z_c * beta - lse_u.unsqueeze(-1))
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

                eq_z_sum += float(mu_tot.sum(dtype=torch.float64).item())
                var_z_sum += float(torch.clamp(m2_tot, min=0.0).sum(dtype=torch.float64).item())

    inv_n = 1.0 / float(max(1, n_tok))
    ce = lse_sum * inv_n - beta * ep_z
    if not (math.isfinite(ce) and math.isfinite(eq_z_sum) and math.isfinite(var_z_sum)):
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
    ep_z: float,
    ep_b: float,
    teacher_entropy: float,
    vocab_chunk_size: int,
    device: torch.device,
    tok_chunk_size: int = 256,
) -> Tuple[float, Tuple[float, float], Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Exact jointly-convex 2-D ``(KL, grad, 2x2 Cov Hessian)`` for ``softmax(beta * z + alpha * b_v)``."""
    vocab_size, d_s = int(w_s.shape[0]), int(w_s.shape[1])
    gemm_dt = torch.float64 if w_s.dtype == torch.float64 else torch.float32
    b_dev = b_v.to(device=device, dtype=torch.float64)
    lse_sum = 0.0
    eq_z_sum = 0.0
    eq_b_sum = 0.0
    v_zz_sum = 0.0
    v_zb_sum = 0.0
    v_bb_sum = 0.0
    n_tok = 0

    with _no_autocast_ctx():
        for xs_raw in x_s_post_list:
            xs_all = xs_raw.reshape(-1, d_s)
            n_b = int(xs_all.shape[0])
            n_tok += n_b
            for t0 in range(0, n_b, tok_chunk_size):
                t1 = min(n_b, t0 + tok_chunk_size)
                xs_m = xs_all[t0:t1].to(device=device, dtype=gemm_dt)
                m_cnt = t1 - t0

                max_u = torch.full((m_cnt,), float("-inf"), dtype=torch.float64, device=device)
                sum_u = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    u_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64) * beta + b_dev[v0:v1].unsqueeze(0) * alpha
                    c_max = u_c.amax(dim=-1)
                    new_max = torch.maximum(max_u, c_max)
                    sum_u = sum_u * torch.exp(max_u - new_max) + torch.exp(u_c - new_max.unsqueeze(-1)).sum(dim=-1)
                    max_u = new_max
                lse_u = max_u + torch.log(sum_u)
                lse_sum += float(lse_u.sum(dtype=torch.float64).item())

                w_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mz_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                mb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_zz_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_zb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                c_bb_tot = torch.zeros((m_cnt,), dtype=torch.float64, device=device)
                for v0 in range(0, vocab_size, vocab_chunk_size):
                    v1 = min(vocab_size, v0 + vocab_chunk_size)
                    ws_c = w_s[v0:v1].to(device=device, dtype=gemm_dt)
                    z_c = (xs_m @ ws_c.transpose(0, 1)).to(dtype=torch.float64)
                    bc = b_dev[v0:v1].unsqueeze(0)
                    q_c = torch.exp(z_c * beta + bc * alpha - lse_u.unsqueeze(-1))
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

                eq_z_sum += float(mz_tot.sum(dtype=torch.float64).item())
                eq_b_sum += float(mb_tot.sum(dtype=torch.float64).item())
                v_zz_sum += float(torch.clamp(c_zz_tot, min=0.0).sum(dtype=torch.float64).item())
                v_zb_sum += float(c_zb_tot.sum(dtype=torch.float64).item())
                v_bb_sum += float(torch.clamp(c_bb_tot, min=0.0).sum(dtype=torch.float64).item())

    inv_n = 1.0 / float(max(1, n_tok))
    ce = lse_sum * inv_n - beta * ep_z - alpha * ep_b
    if not (
        math.isfinite(ce)
        and math.isfinite(eq_z_sum)
        and math.isfinite(eq_b_sum)
        and math.isfinite(v_zz_sum)
        and math.isfinite(v_zb_sum)
        and math.isfinite(v_bb_sum)
    ):
        raise ValueError(f"Non-finite 2-D prior stats at (beta={beta}, alpha={alpha}): ce={ce!r}")
    kl = max(0.0, ce - teacher_entropy)
    gz = eq_z_sum * inv_n - ep_z
    gb = eq_b_sum * inv_n - ep_b
    hzz = max(0.0, v_zz_sum * inv_n)
    hzb = v_zb_sum * inv_n
    hbb = max(0.0, v_bb_sum * inv_n)
    return float(kl), (float(gz), float(gb)), ((float(hzz), float(hzb)), (float(hzb), float(hbb)))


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
            vocab_chunk_size=vocab_chunk_size,
            device=dev,
            compute_marginal=enable_prior_bias,
        )
        h_ent = stats["teacher_entropy"]
        ep_z = stats["ep_z"]
        kl_before = stats["kl_beta1"]
        ce_before = stats["ce_beta1"]
        kl_unif = stats["kl_uniform"]

        # 1. Pure scale-only 1-D convex optimization on [beta_min, beta_max]
        best_beta = 1.0
        best_kl = kl_before
        n_temp_iters = 0
        kl_improve_tol = 1e-10 * max(1.0, kl_before)

        if enable_temp and kl_before > 1e-12:
            def _eval_1d_beta(b_val: float) -> Tuple[float, float, float]:
                return _streamed_beta_obj_grad_hess(
                    x_s_post_list, w_s, b_val, ep_z=ep_z, teacher_entropy=h_ent, vocab_chunk_size=vocab_chunk_size, device=dev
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

        if enable_prior_bias and stats["p_bar"] is not None:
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
                    x_s_post_list, w_s, b_v_dev, b_val, a_val, ep_z=ep_z, ep_b=ep_b,
                    teacher_entropy=h_ent, vocab_chunk_size=vocab_chunk_size, device=dev,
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
    w_s = student.lm_head.weight.detach()
    gemm_dt = torch.float64 if (w_t.dtype == torch.float64 or w_s.dtype == torch.float64) else torch.float32
    vocab_size = int(w_t.shape[0])
    b_dev = None if logit_bias is None else logit_bias.detach().to(device=s_dev, dtype=torch.float64)

    t_was_train = teacher.training
    s_was_train = student.training
    teacher.eval()
    student.eval()

    kl_sum = 0.0
    ce_teacher_sum = 0.0
    nll_gt_sum = 0.0
    n_nll_tok = 0
    top1_agree = 0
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
                            ht = mb(ht, doc_ids=docs_t, return_trace=False)
                        ht_post = teacher.final_norm(ht).to(device=s_dev, dtype=gemm_dt)
                        del ht

                        hs = student.embed_tokens(inp_s)
                        for mb in student.macro_blocks:
                            hs = mb(hs, doc_ids=docs_s, return_trace=False)
                        hs_post = student.final_norm(hs).to(device=s_dev, dtype=gemm_dt)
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
                                wt_c = w_t[v0:v1].to(device=s_dev, dtype=gemm_dt)
                                ws_c = w_s[v0:v1].to(device=s_dev, dtype=gemm_dt)
                                lt_c = (ht_tile @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                                ls_c = (hs_tile @ ws_c.transpose(0, 1)).to(dtype=torch.float64) * float(logit_scale)
                                if b_dev is not None:
                                    ls_c = ls_c + b_dev[v0:v1].unsqueeze(0)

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

                                in_c = nv_tile & (nt_tile >= v0) & (nt_tile < v1)
                                if bool(in_c.any().item()):
                                    idx_in = torch.nonzero(in_c, as_tuple=False).reshape(-1)
                                    tgt_logits_tile[idx_in] = ls_c[idx_in, nt_tile[idx_in] - v0]

                            lse_t = max_t + torch.log(sum_t)
                            lse_s = max_s + torch.log(sum_s)
                            top1_agree += int((arg_t == arg_s).sum().item())

                            if bool(nv_tile.any().item()):
                                nll_vec = (lse_s - tgt_logits_tile)[nv_tile]
                                nll_gt_sum += float(nll_vec.sum(dtype=torch.float64).item())
                                n_nll_tok += int(nll_vec.numel())

                            # Pass 2 on exact same bounded token tile [t0:t1] x vocab tile [v0:v1]
                            for v0 in range(0, vocab_size, v_chunk):
                                v1 = min(vocab_size, v0 + v_chunk)
                                wt_c = w_t[v0:v1].to(device=s_dev, dtype=gemm_dt)
                                ws_c = w_s[v0:v1].to(device=s_dev, dtype=gemm_dt)
                                lt_c = (ht_tile @ wt_c.transpose(0, 1)).to(dtype=torch.float64)
                                ls_c = (hs_tile @ ws_c.transpose(0, 1)).to(dtype=torch.float64) * float(logit_scale)
                                if b_dev is not None:
                                    ls_c = ls_c + b_dev[v0:v1].unsqueeze(0)
                                log_p = lt_c - lse_t.unsqueeze(-1)
                                log_q = ls_c - lse_s.unsqueeze(-1)
                                p_c = torch.exp(log_p)
                                kl_sum += float((p_c * (log_p - log_q)).sum(dtype=torch.float64).item())
                                ce_teacher_sum += float((-(p_c * log_q)).sum(dtype=torch.float64).item())
    finally:
        if t_was_train:
            teacher.train()
        if s_was_train:
            student.train()

    if not (math.isfinite(kl_sum) and math.isfinite(ce_teacher_sum)):
        raise ValueError(f"Non-finite streamed eval sums: kl_sum={kl_sum!r}, ce_sum={ce_teacher_sum!r}")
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

                # Step 1: Sequential Proximal Layerwise Output Ridge (fail-safe skip if no disjoint val split, B3!)
                layer_reports: List[Dict[str, Any]] = []
                if cfg.enable_sequential_ridge and has_disjoint_val:
                    for m_idx in range(n_macros):
                        t_mb = teacher.macro_blocks[m_idx]
                        s_mb = student.macro_blocks[m_idx]
                        for d_idx in range(len(t_mb.deltas)):
                            t_dl = t_mb.deltas[d_idx]
                            s_dl = s_mb.deltas[d_idx]
                            layer_reports.append(
                                _fit_and_advance_single_sublayer(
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
                                )
                            )
                            layer_reports.append(
                                _fit_and_advance_single_sublayer(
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
                                )
                            )
                        t_al = t_mb.attn
                        s_al = s_mb.attn
                        layer_reports.append(
                            _fit_and_advance_single_sublayer(
                                tag=f"macro{m_idx}.attn.mixer.o_proj",
                                target_mod=s_al.mixer.o_proj,
                                run_teacher_delta=lambda h, d, layer=t_al: _run_attn_mixer(layer, h, d, is_teacher=True),
                                run_student_delta=lambda h, d, layer=s_al: _run_attn_mixer(layer, h, d, is_teacher=False),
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
                            )
                        )
                        layer_reports.append(
                            _fit_and_advance_single_sublayer(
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
                            )
                        )
                else:
                    if cfg.enable_sequential_ridge and not has_disjoint_val:
                        seq_skipped_reason = str(split["split_mode"])
                    for b_i, (_, docs_cpu) in enumerate(batches):
                        docs_t = None if docs_cpu is None else docs_cpu.to(device=t_dev)
                        docs_s = None if docs_cpu is None else docs_cpu.to(device=s_dev)
                        ht = h_t_cpu[b_i].to(device=t_dev)
                        hs = h_s_cpu[b_i].to(device=s_dev)
                        for m_idx in range(n_macros):
                            ht = teacher.macro_blocks[m_idx](ht, doc_ids=docs_t, return_trace=False)
                            hs = student.macro_blocks[m_idx](hs, doc_ids=docs_s, return_trace=False)
                        h_t_cpu[b_i] = ht.detach().cpu()
                        h_s_cpu[b_i] = hs.detach().cpu()

                # Compute post-final_norm features on CPU for Steps 2 & 3
                h_t_post_cpu: List[torch.Tensor] = [
                    teacher.final_norm(ht.to(device=t_dev)).detach().cpu() for ht in h_t_cpu
                ]
                x_s_post_cpu: List[torch.Tensor] = [
                    student.final_norm(hs.to(device=s_dev)).detach().cpu() for hs in h_s_cpu
                ]
                del h_t_cpu, h_s_cpu

                # Step 2: Closed-Form d_S x d_T LM-Head Feature-Lift Ridge (fail-safe skip if no disjoint val split, B3/B4!)
                if cfg.enable_lm_head_lift and has_disjoint_val:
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
                elif cfg.enable_lm_head_lift:
                    lm_lift_diag = {
                        "enabled": True,
                        "accepted": False,
                        "skipped_reason": str(split["split_mode"]),
                    }
                else:
                    lm_lift_diag = {"enabled": False, "accepted": False}

                # Step 3: Exact 1-D Convex Forward-KL Temperature beta* (+ Optional Marginal Prior b_v)
                # Use strictly held-out masked val tokens when available (0 train-token overlap with Steps 1-2!)
                if has_disjoint_val or (explicit_val is not None):
                    val_ht_post = [
                        h_t_post_cpu[i].reshape(-1, d_t)[val_masks[i].reshape(-1)]
                        for i in range(len(batches))
                        if bool(val_masks[i].any().item())
                    ]
                    val_xs_post = [
                        x_s_post_cpu[i].reshape(-1, d_s)[val_masks[i].reshape(-1)]
                        for i in range(len(batches))
                        if bool(val_masks[i].any().item())
                    ]
                else:
                    # Steps 1 & 2 did zero weight fitting; safe to calibrate 1-D beta* on calib tokens
                    val_ht_post = [h_t_post_cpu[i].reshape(-1, d_t) for i in range(len(batches))]
                    val_xs_post = [x_s_post_cpu[i].reshape(-1, d_s) for i in range(len(batches))]
                del h_t_post_cpu, x_s_post_cpu

                beta_star = 1.0
                beta_prior = 1.0
                alpha_prior = 0.0
                logit_bias: Optional[torch.Tensor] = None
                folded_target = "none"

                if cfg.enable_logit_temp or cfg.enable_prior_bias:
                    temp_res = fit_forward_kl_logit_temperature(
                        val_ht_post,
                        val_xs_post,
                        teacher.lm_head.weight.detach(),
                        student.lm_head.weight.detach(),
                        enable_temp=cfg.enable_logit_temp,
                        enable_prior_bias=cfg.enable_prior_bias,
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
                        is_tied = student.lm_head.weight.data_ptr() == student.embed_tokens.weight.data_ptr()
                        if not is_tied:
                            # Fold pure scale-only beta* directly into student.lm_head.weight (chunked finiteness preflight!)
                            w_head = student.lm_head.weight
                            b_head = student.lm_head.bias
                            head_ok = True
                            v_tot = int(w_head.shape[0])
                            for v0 in range(0, v_tot, cfg.vocab_chunk_size):
                                v1 = min(v_tot, v0 + cfg.vocab_chunk_size)
                                scaled_c = (w_head[v0:v1].detach().to(dtype=torch.float64) * cand_beta).to(dtype=w_head.dtype)
                                if not bool(torch.isfinite(scaled_c).all().item()):
                                    head_ok = False
                                    break
                            scaled_bias: Optional[torch.Tensor] = None
                            if head_ok and b_head is not None:
                                scaled_bias = (b_head.detach().to(dtype=torch.float64) * cand_beta).to(dtype=b_head.dtype)
                                if not bool(torch.isfinite(scaled_bias).all().item()):
                                    head_ok = False
                            if head_ok:
                                for v0 in range(0, v_tot, cfg.vocab_chunk_size):
                                    v1 = min(v_tot, v0 + cfg.vocab_chunk_size)
                                    scaled_c = (w_head[v0:v1].detach().to(dtype=torch.float64) * cand_beta).to(dtype=w_head.dtype)
                                    w_head[v0:v1].copy_(scaled_c)
                                if b_head is not None and scaled_bias is not None:
                                    b_head.copy_(scaled_bias)
                                _clear_autocast_cache()
                                beta_star = cand_beta
                                folded_target = "lm_head.weight"
                        elif getattr(student.final_norm, "weight", None) is not None:
                            # Tied student with free final_norm gain: fold beta* into final_norm.weight cleanly!
                            fn_w = student.final_norm.weight
                            u_off = bool(getattr(student.final_norm, "unit_offset", False))
                            w64 = fn_w.detach().to(dtype=torch.float64)
                            new_w = (cand_beta * (1.0 + w64) - 1.0) if u_off else (cand_beta * w64)
                            new_cast = new_w.to(dtype=fn_w.dtype)
                            if bool(torch.isfinite(new_cast).all().item()):
                                fn_w.copy_(new_cast)
                                _clear_autocast_cache()
                                beta_star = cand_beta
                                folded_target = "final_norm.weight"
                        else:
                            folded_target = "unfolded_tied_gain_free"
                    logit_cal_diag["folded_into"] = folded_target
                    logit_cal_diag["beta_star_folded"] = float(beta_star)
                else:
                    logit_cal_diag = {"enabled": False, "folded_into": "none", "beta_star_folded": 1.0}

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
    wall_time_s = float(time.perf_counter() - t_start)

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
                "n_layers_total": len(layer_reports),
                "n_layers_accepted": int(n_accepted),
                "layers": layer_reports,
            },
            "lm_head_lift": lm_lift_diag,
            "logit_calibration": logit_cal_diag,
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

    return {
        "proximal_ne_err": ne_err,
        "lm_lift_alg_err": lift_alg_err,
        "temp_overconf_kl_drop": (t_res_chunked["diagnostics"]["kl_before"], t_res_chunked["diagnostics"]["kl_after_temp"]),
        "dense": metrics_by_arch["dense"],
        "clos3": metrics_by_arch["clos3"],
        "identity_kl": id_eval["kl_T_to_S"],
        "r2_b1_ac_diff": ac_cache_diff,
        "r2_b5_kkt": res_b5["diagnostics"]["prior_kkt_residual"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chord v7.0 Tier-1 Zero-Backprop Alignment")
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
            f"R2-B1..B7+Adv=PASS(ac_diff={res['r2_b1_ac_diff']:.2e}, b5_kkt={res['r2_b5_kkt']:.2e})"
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
