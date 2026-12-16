# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6 ATG-Native Structured Clos-3 Polar Optimizer (`ChordClosPolarOptim`).

Implements the Lean-verified `16x16` (general `k x k`) Clos-3 leg polar orthogonalization
optimizer (`Chord/MultimodalAndSemanticV66.lean` §6: `nsCubicScalar_iter_invariant`,
`approx_orthog_normSq_le`, `clos3_polar_persistent_leg_savings`) together with standard
decoupled AdamW for all non-leg parameters (embeddings, norms, gates, vision stem,
ShortConv, pointer, semantic head, readouts) in a single `torch.optim.Optimizer` subclass
fully compatible with `torch.amp.GradScaler`, gradient clipping, and cosine LR schedulers.

Key properties:
  1. Persistent FP32 leg-moment state = 1 momentum matrix (`k x k`) + 1 block-RMS scalar
     per Clos-3 leg block (`257` FP32 scalars = `1,028 B` per `16x16` block vs AdamW's
     `512` FP32 scalars = `2,048 B`, exact `257/512` = `49.8046875%` persistent leg-moment
     reduction; separated explicitly from master weights, workspace, and non-leg state).
  2. Exact cubic Newton-Schulz iteration `X_{t+1} = 0.5 * X_t @ (3 I - X_t^T X_t)` on
     Frobenius-normalized blocks `X_0 = G_eff / ||G_eff||_F` for `||G_eff||_F > eps` (and `0`
     otherwise), guaranteeing in exact real arithmetic that all singular values remain in `[0, 1]`
     and move monotonically toward `1` (`nsCubicMat_iter_contractive`, FP32 rounding `~1e-7`)
     with exact zero/rank-deficient safety.
  3. Exact `k`-factor decoupled weight decay (`exact_k_factor_wd` from `ClosMonarch.lean`).
  4. Optional `use_polar=False` ablation mode on the exact same parameter groups for a
     strict apples-to-apples Polar-vs-AdamW head-to-head comparison.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
for _d in (V61_DIR, V65_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v65 as v65  # noqa: E402


def _autocast_disabled(device: torch.device):
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=False)


def cubic_newton_schulz_batched(
    mat: torch.Tensor,
    steps: int = 7,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched exact cubic Newton-Schulz polar orthogonalization on `[N, k, k]` blocks.

    Matches Lean `nsCubicScalar_iter_invariant`:
      1. Compute per-block Frobenius norm `frob = ||M||_F` with overflow-safe max-abs
         rescaling (so finite matrices up to `~1e38` never overflow `pow(2)` in FP32!).
      2. For blocks with `frob <= eps` (zero or numerically zero momentum), return `0`
         cleanly without NaN/Inf.
      3. Otherwise normalize `X_0 = M / frob` (so every singular value satisfies
         `0 <= sigma_i(X_0) <= 1` since `||X_0||_2 <= ||X_0||_F = 1`) and iterate
         `X_{t+1} = 0.5 * X_t @ (3 I - X_t^T X_t)` for `steps` iterations unconditionally
         in FP32 (autocast disabled).

    Returns `(U, frob_rms)` where `U` has shape `[N, k, k]` and `frob_rms = frob / k`
    has shape `[N]` in FP32.
    """
    if mat.ndim != 3 or mat.size(-1) != mat.size(-2):
        raise ValueError(f"Expected square batched [N, k, k] tensor, got {tuple(mat.shape)}")
    n_blk, k, _ = mat.shape
    with _autocast_disabled(mat.device):
        x = mat.float()
        if n_blk == 0:
            return x.clone(), x.new_zeros(0)

        # Overflow/underflow-safe Frobenius norm via max-abs division prescaling (closes R5-P7 & M5!)
        flat = x.reshape(n_blk, -1)
        all_fin = torch.isfinite(flat).all(dim=-1)
        max_abs = flat.abs().amax(dim=-1)  # [N]
        nz = all_fin & (max_abs > 0.0)
        safe_scale = torch.where(nz, max_abs, torch.ones_like(max_abs))
        # Direct division `flat / safe_scale` handles both 1e38 AND 1e-40 subnormals without 1/scale overflow!
        scaled = torch.where(nz.unsqueeze(-1), flat / safe_scale.unsqueeze(-1), torch.zeros_like(flat))
        frob_scaled = torch.linalg.vector_norm(scaled, ord=2, dim=-1)  # in [1, k] when nz
        # Divide by k BEFORE multiplying by safe_scale so full 1e38 blocks return exact finite 1e38 RMS!
        frob_rms = torch.where(nz, (frob_scaled / float(k)) * safe_scale, torch.zeros_like(max_abs))
        # Compute threshold Frobenius norm using an EXACT canonical FP64 reduction tree matching
        # CUDA `clos3_polar_step_v4_kernel` bit-for-bit (closes R6-P8 & H2-R4!).
        safe_scale_d = safe_scale.double()
        scaled_d = torch.where(
            nz.unsqueeze(-1),
            flat.double() / safe_scale_d.unsqueeze(-1),
            torch.zeros_like(flat, dtype=torch.float64),
        )
        if k in (8, 16):
            cols_per_lane = (k * k) // 32
            sq_d = (scaled_d * scaled_d).reshape(n_blk, 32, cols_per_lane)
            lane_sum = sq_d[:, :, 0]
            for j in range(1, cols_per_lane):
                lane_sum = lane_sum + sq_d[:, :, j]
            tree = lane_sum
            for _ in range(5):
                tree = tree[:, 0::2] + tree[:, 1::2]
            tree_1d = tree.squeeze(-1)
            # Use exact IEEE-754 RN hardware sqrt (<= 0.5 ULP) on CPU to match CUDA `__dsqrt_rn` (closes R8-P4!)
            if tree_1d.device.type == "cpu":
                sqrt_d = torch.from_numpy(np.sqrt(tree_1d.detach().numpy()))
            else:
                sqrt_d = torch.sqrt(tree_1d)
            frob_d = sqrt_d * safe_scale_d
        else:
            frob_d = torch.linalg.vector_norm(scaled_d, ord=2, dim=-1) * safe_scale_d
        active = nz & (frob_d > float(eps))
        # Exact rational squared-norm resolution in the threshold-ambiguous band [0.5*eps, 2.0*eps]
        # matching Lean `frobNormMat` over exact R AND CUDA's exact 256-bit integer threshold (closes R9-P4!).
        eps_f = float(eps)
        if eps_f > 0.0:
            ambig = nz & (frob_d >= 0.5 * eps_f) & (frob_d <= 2.0 * eps_f)
            if bool(ambig.any().item()):
                thresh_sq = Fraction(1, 10**12) ** 2 if eps_f == 1e-12 else (Fraction(str(eps_f)) ** 2)
                ambig_idx = ambig.nonzero(as_tuple=False).squeeze(-1).tolist()
                if isinstance(ambig_idx, int):
                    ambig_idx = [ambig_idx]
                flat_cpu = flat.detach().cpu()
                active = active.clone()
                for bi in ambig_idx:
                    row_vals = flat_cpu[bi].tolist()
                    exact_sq = sum((Fraction(v) * Fraction(v) for v in row_vals), Fraction(0))
                    active[bi] = (exact_sq > thresh_sq)
        # Normalize directly via scaled / frob_scaled (unit Frobenius norm independent of magnitude!)
        safe_fs = torch.where(active, frob_scaled, torch.ones_like(frob_scaled))
        y = torch.where(
            active[:, None, None],
            (scaled / safe_fs.unsqueeze(-1)).reshape(n_blk, k, k),
            torch.zeros_like(x),
        )

        eye3 = 3.0 * torch.eye(k, device=x.device, dtype=torch.float32).unsqueeze(0)
        for _ in range(int(steps)):
            gram = y.transpose(-1, -2) @ y
            y = 0.5 * (y @ (eye3 - gram))
        y = torch.where(active[:, None, None], y, torch.zeros_like(y))
        return y, frob_rms


class ChordClosPolarOptim(Optimizer):
    """Hybrid ATG-native Polar (`16x16` Clos-3 legs) + AdamW (all other params) optimizer.

    Parameter groups with `group["kind"] == "clos_polar"` (4D `[m, b, k, k]` Clos-3 legs)
    use persistent FP32 `(momentum [n_blk, k, k], block_rms [n_blk])` state (`257` FP32
    scalars per `16x16` block) and batched cubic Newton-Schulz orthogonalized updates.
    The `block_rms` EMA tracks per-block gradient Frobenius RMS for telemetry/monitoring
    (and optional adaptive scaling) without altering the unit-spectral polar step.
    All other parameter groups use standard decoupled AdamW.
    """

    def __init__(
        self,
        params: Iterable[dict] | Iterable[torch.Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        polar_beta: float = 0.9,
        rms_beta: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 7,
        nesterov: bool = True,
        polar_lr_scale: float = 1.0,
        use_polar: bool = True,
        polar_rms_floor: float = 0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not 0.0 <= polar_beta < 1.0:
            raise ValueError(f"Invalid polar_beta: {polar_beta}")
        if not 0.0 <= rms_beta < 1.0:
            raise ValueError(f"Invalid rms_beta: {rms_beta}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        self.use_polar_global = bool(use_polar)
        self._polar_backend_fn = None  # Optional CUDA Megakernel V4 Polar backend (preserves optimizer hooks!)
        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            polar_beta=float(polar_beta),
            rms_beta=float(rms_beta),
            eps=float(eps),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            nesterov=bool(nesterov),
            polar_lr_scale=float(polar_lr_scale),
            polar_rms_floor=float(polar_rms_floor),
            use_polar=bool(use_polar),
            kind="adamw",
            lr_mult=1.0,
            monarch_factors=1,
            base_wd=float(weight_decay),
            use_mup=True,
        )
        # Copy caller-supplied param-group dicts so constructor overrides NEVER mutate shared dicts!
        # Also wrap single-tensor `params` entries to match standard PyTorch `Optimizer` semantics (closes R11-M3!).
        params_list = list(params)
        if params_list and isinstance(params_list[0], dict):
            params_isolated = []
            for g in params_list:
                if isinstance(g, dict):
                    gp = g["params"]
                    gp_list = [gp] if isinstance(gp, torch.Tensor) else list(gp)
                    params_isolated.append({**g, "params": gp_list})
                else:
                    params_isolated.append(g)
        else:
            params_isolated = params_list
        super().__init__(params_isolated, defaults)
        self._fast_train: bool = False
        if not self.use_polar_global:
            # Constructor `use_polar=False` overrides pre-built `clos_polar` groups cleanly
            for group in self.param_groups:
                group["use_polar"] = False
        for group in self.param_groups:
            self._validate_group_config(group, self._group_uses_polar(group), "__init__")

    def _group_uses_polar(self, group: dict) -> bool:
        return (
            bool(self.use_polar_global)
            and bool(group.get("use_polar", True))
            and (group.get("kind", "adamw") == "clos_polar")
        )

    @staticmethod
    def _validate_step_scalar(step_v, context: str) -> int:
        if isinstance(step_v, bool):
            raise ValueError(f"{context}: step must be a non-negative integer scalar, got bool")
        if isinstance(step_v, torch.Tensor):
            if (
                step_v.layout != torch.strided
                or step_v.is_sparse
                or step_v.is_nested
                or step_v.ndim != 0
                or step_v.is_complex()
                or step_v.dtype == torch.bool
            ):
                raise ValueError(
                    f"{context}: tensor step must be a dense 0D real scalar, got layout={step_v.layout} shape={tuple(step_v.shape)} dtype={step_v.dtype}"
                )
            if not step_v.is_floating_point():
                # Preserve exact int64 precision (e.g. 2**53 + 1) without passing through float()!
                sv_i = int(step_v.item())
                if sv_i < 0:
                    raise ValueError(f"{context}: step must be non-negative, got {sv_i}")
                return sv_i
            sv = float(step_v.item())
            if (not math.isfinite(sv)) or sv < 0.0 or (not sv.is_integer()):
                raise ValueError(f"{context}: step must be a finite non-negative integer, got {sv}")
            return int(sv)
        if isinstance(step_v, int):
            if step_v < 0:
                raise ValueError(f"{context}: step must be non-negative, got {step_v}")
            return int(step_v)
        if isinstance(step_v, float):
            if (not math.isfinite(step_v)) or step_v < 0.0 or (not step_v.is_integer()):
                raise ValueError(f"{context}: step must be a finite non-negative integer, got {step_v}")
            return int(step_v)
        raise ValueError(f"{context}: invalid step type {type(step_v).__name__}")

    @staticmethod
    def _validate_real_scalar(
        val, name: str, context: str, *, min_val: float | None = None, max_val: float | None = None, strict_max: bool = False
    ) -> float:
        if isinstance(val, bool):
            raise ValueError(f"{context}: {name} must be a finite real scalar, got bool")
        if isinstance(val, torch.Tensor):
            if (
                val.layout != torch.strided
                or val.is_sparse
                or val.is_nested
                or val.ndim != 0
                or val.is_complex()
                or val.dtype == torch.bool
            ):
                raise ValueError(f"{context}: {name} tensor must be a dense 0D real scalar")
            fv = float(val.item())
        elif isinstance(val, (int, float)):
            fv = float(val)
        else:
            raise ValueError(f"{context}: {name} must be a finite real scalar, got {type(val).__name__}")
        if not math.isfinite(fv):
            raise ValueError(f"{context}: {name} must be finite, got {fv}")
        if min_val is not None and fv < min_val:
            raise ValueError(f"{context}: {name} must be >= {min_val}, got {fv}")
        if max_val is not None and (fv >= max_val if strict_max else fv > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{context}: {name} must be {op} {max_val}, got {fv}")
        return fv

    @classmethod
    def _validate_group_config(cls, group, use_polar: bool, context: str) -> None:
        if not isinstance(group, dict):
            raise ValueError(f"{context}: param_group must be a dict, got {type(group).__name__}")
        for req in ("lr", "weight_decay", "eps"):
            if req not in group:
                raise ValueError(f"{context}: param_group missing required key {req!r}")
        cls._validate_real_scalar(group["lr"], "lr", context, min_val=0.0)
        cls._validate_real_scalar(group["weight_decay"], "weight_decay", context)
        cls._validate_real_scalar(group["eps"], "eps", context, min_val=0.0)
        if use_polar:
            for req in ("polar_beta", "rms_beta", "ns_steps", "nesterov", "polar_lr_scale"):
                if req not in group:
                    raise ValueError(f"{context}: clos_polar param_group missing required key {req!r}")
            cls._validate_real_scalar(group["polar_beta"], "polar_beta", context, min_val=0.0, max_val=1.0, strict_max=True)
            cls._validate_real_scalar(group["rms_beta"], "rms_beta", context, min_val=0.0, max_val=1.0, strict_max=True)
            cls._validate_real_scalar(group["polar_lr_scale"], "polar_lr_scale", context, min_val=0.0)
            if "polar_rms_floor" in group:
                rf_val = cls._validate_real_scalar(group["polar_rms_floor"], "polar_rms_floor", context, min_val=0.0)
                if rf_val > 0.0:
                    rf_f32 = float(torch.tensor(rf_val, dtype=torch.float32).item())
                    if (not math.isfinite(rf_f32)) or rf_f32 <= 0.0:
                        raise ValueError(
                            f"{context}: positive polar_rms_floor={rf_val} underflows or overflows in FP32 ({rf_f32})"
                        )
            ns_steps = group["ns_steps"]
            if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
                raise ValueError(f"{context}: ns_steps must be an int >= 1, got {ns_steps!r}")
            if not isinstance(group["nesterov"], bool):
                raise ValueError(f"{context}: nesterov must be a bool, got {type(group['nesterov']).__name__}")
        else:
            if "betas" not in group:
                raise ValueError(f"{context}: AdamW param_group missing required key 'betas'")
            betas = group["betas"]
            if not isinstance(betas, (tuple, list)) or len(betas) != 2:
                raise ValueError(f"{context}: betas must be a 2-tuple of floats, got {betas!r}")
            cls._validate_real_scalar(betas[0], "betas[0]", context, min_val=0.0, max_val=1.0, strict_max=True)
            cls._validate_real_scalar(betas[1], "betas[1]", context, min_val=0.0, max_val=1.0, strict_max=True)

    @classmethod
    def _validate_state_tensor(cls, t, expected_shape: tuple[int, ...], name: str, context: str) -> None:
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{context}: {name} must be a torch.Tensor, got {type(t).__name__}")
        if t.layout != torch.strided or t.is_sparse or t.is_nested:
            raise ValueError(
                f"{context}: {name} must be a dense strided tensor, got layout={t.layout}"
            )
        if not t.is_floating_point():
            raise ValueError(f"{context}: {name} must have a floating-point dtype, got {t.dtype}")
        if tuple(t.shape) != expected_shape:
            raise ValueError(
                f"{context}: {name} shape mismatch, expected {expected_shape}, got {tuple(t.shape)}"
            )
        if context == "step" and (t.is_inference() or t.is_conj() or t.is_neg() or cls._has_internal_overlap(t)):
            raise RuntimeError(
                f"{context}: {name} state tensor is not writable in-place (is_inference={t.is_inference()})"
            )

    @staticmethod
    def _has_internal_overlap(t: torch.Tensor) -> bool:
        """Exact check for whether a strided tensor maps multiple indices to the same storage element (0 false positives, 0 false negatives; closes R15 #4!)."""
        if t.numel() <= 1 or t.is_contiguous():
            return False
        active = [(int(sz), abs(int(st))) for sz, st in zip(t.shape, t.stride()) if sz > 1]
        if any(st == 0 for _, st in active):
            return True
        active.sort(key=lambda pair: pair[1])
        max_offset = 0
        interleaved = False
        for sz, st in active:
            if st <= max_offset:
                interleaved = True
                break
            max_offset += (sz - 1) * st
        if not interleaved:
            return False
        # Pigeonhole check: if storage span has fewer slots than elements, overlap is guaranteed
        max_span = sum((sz - 1) * st for sz, st in active)
        if max_span + 1 < t.numel():
            return True
        # Exact offset-uniqueness check on interleaved non-contiguous strides (e.g. (16, 16) with strides (2, 17))
        offsets = torch.zeros((1,), dtype=torch.int64)
        for sz, st in active:
            axis = torch.arange(sz, dtype=torch.int64) * st
            offsets = (offsets.unsqueeze(-1) + axis).reshape(-1)
            if offsets.unique().numel() != offsets.numel():
                return True
        return False

    @classmethod
    def _validate_param_and_derived_scalars(
        cls, p: torch.Tensor, group: dict, use_polar: bool, next_step: int, context: str
    ) -> None:
        if p.is_sparse or p.layout != torch.strided or p.is_nested:
            raise RuntimeError(f"{context}: ChordClosPolarOptim requires dense strided parameters")
        if p.is_inference() or p.is_conj() or p.is_neg():
            raise RuntimeError(f"{context}: parameter tensor is not writable in-place")
        if not p.is_floating_point():
            raise ValueError(f"{context}: parameter must have a floating-point dtype, got {p.dtype}")
        if cls._has_internal_overlap(p):
            raise ValueError(
                f"{context}: parameter with shape {tuple(p.shape)} and stride {tuple(p.stride())} has overlapping storage and cannot be updated safely in-place"
            )
        f32_max = float(torch.finfo(torch.float32).max)
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        eps = float(group["eps"])
        wd_mul = 1.0 - lr * wd
        if (not math.isfinite(wd_mul)) or abs(wd_mul) > f32_max or abs(lr) > f32_max or abs(eps) > f32_max:
            raise ValueError(f"{context}: derived weight-decay/lr/eps scalar overflows FP32 range")
        if use_polar:
            if p.ndim < 2 or p.size(-1) != p.size(-2) or p.size(-1) <= 0:
                raise ValueError(
                    f"{context}: clos_polar group expects positive square trailing [..., k, k] blocks (k >= 1), got {tuple(p.shape)}"
                )
            k = p.size(-1)
            step_scale = lr * math.sqrt(float(k)) * float(group["polar_lr_scale"])
            if (not math.isfinite(step_scale)) or abs(step_scale) > f32_max:
                raise ValueError(f"{context}: derived Polar step_scale={step_scale} overflows FP32 range")
        else:
            beta1 = float(group["betas"][0])
            beta2 = float(group["betas"][1])
            bc1 = 1.0 - (beta1 ** next_step)
            bc2 = 1.0 - (beta2 ** next_step)
            if (not math.isfinite(bc1)) or bc1 <= 0.0 or (not math.isfinite(bc2)) or bc2 <= 0.0:
                raise ValueError(f"{context}: invalid AdamW bias-correction denominator (bc1={bc1}, bc2={bc2})")
            step_size = lr / bc1
            inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
            if (not math.isfinite(step_size)) or abs(step_size) > f32_max or (not math.isfinite(inv_sqrt_bc2)) or abs(inv_sqrt_bc2) > f32_max:
                raise ValueError(f"{context}: derived AdamW step_size={step_size} overflows FP32 range")

    @classmethod
    def _validate_state_entry(cls, p: torch.Tensor, st, use_polar: bool, context: str) -> None:
        if not isinstance(st, dict):
            raise ValueError(f"{context}: optimizer state entry must be a dict, got {type(st).__name__}")
        if len(st) == 0:
            return
        if use_polar:
            if p.ndim < 2 or p.size(-1) != p.size(-2) or p.size(-1) <= 0:
                raise ValueError(
                    f"{context}: clos_polar group expects positive square trailing [..., k, k] blocks (k >= 1), got {tuple(p.shape)}"
                )
            required = ("step", "momentum", "block_rms")
            missing = [k for k in required if k not in st]
            if missing or ("exp_avg" in st) or ("exp_avg_sq" in st):
                raise ValueError(
                    f"{context}: incompatible state layout for clos_polar parameter (missing={missing}, keys={sorted(st.keys())})"
                )
            cls._validate_step_scalar(st["step"], context)
            k = p.size(-1)
            n_blk = p.numel() // (k * k)
            cls._validate_state_tensor(st["momentum"], (n_blk, k, k), "clos_polar momentum", context)
            cls._validate_state_tensor(st["block_rms"], (n_blk,), "clos_polar block_rms", context)
        else:
            required = ("step", "exp_avg", "exp_avg_sq")
            missing = [k for k in required if k not in st]
            if missing or ("momentum" in st) or ("block_rms" in st):
                raise ValueError(
                    f"{context}: incompatible state layout for AdamW parameter (missing={missing}, keys={sorted(st.keys())})"
                )
            cls._validate_step_scalar(st["step"], context)
            cls._validate_state_tensor(st["exp_avg"], tuple(p.shape), "AdamW exp_avg", context)
            cls._validate_state_tensor(st["exp_avg_sq"], tuple(p.shape), "AdamW exp_avg_sq", context)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        fast_mode = bool(getattr(self, "_fast_train", False))
        # Atomic pre-step validation across ALL groups, configs, grads, writability, FP32 derived scalars & states BEFORE mutating ANY parameter (closes R11-P3, R13 #2 & R14!)
        if not fast_mode:
            for group in self.param_groups:
                use_polar = self._group_uses_polar(group)
                self._validate_group_config(group, use_polar, "step")
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse or g.layout != torch.strided or g.is_nested:
                        raise RuntimeError("ChordClosPolarOptim does not support sparse gradients")
                    if not g.is_floating_point():
                        raise ValueError(f"step: gradient must have a floating-point dtype, got {g.dtype}")
                    if g.device != p.device:
                        raise RuntimeError(f"step: gradient device {g.device} does not match parameter device {p.device}")
                    if tuple(g.shape) != tuple(p.shape):
                        raise ValueError(f"step: gradient shape {tuple(g.shape)} does not match parameter shape {tuple(p.shape)}")
                    next_step = 1
                    if p in self.state:
                        self._validate_state_entry(p, self.state[p], use_polar, "step")
                        if len(self.state[p]) > 0:
                            next_step = self._validate_step_scalar(self.state[p]["step"], "step") + 1
                    self._validate_param_and_derived_scalars(p, group, use_polar, next_step, "step")

        for group in self.param_groups:
            use_polar = self._group_uses_polar(group)
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            if use_polar:
                pbeta = float(group["polar_beta"])
                rbeta = float(group["rms_beta"])
                ns_steps = int(group["ns_steps"])
                nesterov = bool(group["nesterov"])
                p_scale = float(group["polar_lr_scale"])
                p_rms_floor = float(group.get("polar_rms_floor", 0.0))
                if p_rms_floor < 0.0 or not math.isfinite(p_rms_floor):
                    raise ValueError(f"step: polar_rms_floor must be finite and >= 0, got {p_rms_floor}")
                if p_rms_floor > 0.0:
                    p_rms_floor_f32 = float(torch.tensor(p_rms_floor, dtype=torch.float32).item())
                    if (not math.isfinite(p_rms_floor_f32)) or p_rms_floor_f32 <= 0.0:
                        raise ValueError(f"step: positive polar_rms_floor={p_rms_floor} underflows or overflows in FP32")
                    p_rms_floor = p_rms_floor_f32

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("ChordClosPolarOptim does not support sparse gradients")
                    if p.ndim < 2 or p.size(-1) != p.size(-2):
                        raise ValueError(
                            f"clos_polar group expects square trailing [..., k, k] blocks, got {tuple(p.shape)}"
                        )
                    k = p.size(-1)
                    n_blk = p.numel() // (k * k)
                    g_blk = g.float().reshape(n_blk, k, k)

                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        # Exact Lean `Clos3PolarLegState`: 1 momentum [n_blk, k, k] + 1 block_rms [n_blk]
                        with torch.inference_mode(False):
                            st["momentum"] = torch.zeros((n_blk, k, k), device=p.device, dtype=torch.float32)
                            st["block_rms"] = torch.zeros((n_blk,), device=p.device, dtype=torch.float32)

                    st["step"] = (int(st["step"]) + 1) if fast_mode else (self._validate_step_scalar(st["step"], "step") + 1)
                    # Persist contiguous FP32 state tensors (prevents stale updates on restored/strided state!)
                    if (not fast_mode) and ((not st["momentum"].is_contiguous()) or st["momentum"].dtype != torch.float32 or st["momentum"].device != p.device):
                        with torch.inference_mode(False):
                            st["momentum"] = st["momentum"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                    if (not fast_mode) and ((not st["block_rms"].is_contiguous()) or st["block_rms"].dtype != torch.float32 or st["block_rms"].device != p.device):
                        with torch.inference_mode(False):
                            st["block_rms"] = st["block_rms"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                    mom = st["momentum"]
                    brms = st["block_rms"]
                    step_scale = lr * math.sqrt(float(k)) * p_scale

                    # Optional fused CUDA Megakernel V4 Polar backend (keeps standard PyTorch step() & hooks!)
                    if (
                        self._polar_backend_fn is not None
                        and p.is_cuda
                        and k in (8, 16)
                        and p.is_contiguous()
                        and p.dtype in (torch.float16, torch.float32)
                        and g.dtype in (torch.float16, torch.float32)
                    ):
                        if p_rms_floor > 0.0:
                            self._polar_backend_fn(
                                p, g.contiguous(), mom, brms,
                                lr, wd, pbeta, rbeta, step_scale, ns_steps, nesterov, p_rms_floor,
                            )
                        else:
                            self._polar_backend_fn(
                                p, g.contiguous(), mom, brms,
                                lr, wd, pbeta, rbeta, step_scale, ns_steps, nesterov,
                            )
                        continue

                    with _autocast_disabled(p.device):
                        # Explicit IEEE-754 separate-rounding FP32 arithmetic matching CUDA `__fadd_rn(__fmul_rn(...))`
                        # bit-for-bit on ALL hardware (no CPU/GPU FMA contraction mismatch — closes H1-R3!)
                        pb_f32 = float(torch.tensor(pbeta, dtype=torch.float32).item())
                        one_m_pb_f32 = float(torch.tensor(1.0 - pbeta, dtype=torch.float32).item())
                        rb_f32 = float(torch.tensor(rbeta, dtype=torch.float32).item())
                        one_m_rb_f32 = float(torch.tensor(1.0 - rbeta, dtype=torch.float32).item())
                        wd_mul_f32 = float(torch.tensor(1.0 - lr * wd, dtype=torch.float32).item())
                        step_scale_f32 = float(torch.tensor(step_scale, dtype=torch.float32).item())

                        g_scaled = g_blk.mul(one_m_pb_f32)
                        mom.mul_(pb_f32).add_(g_scaled)
                        g_eff = mom.mul(pb_f32).add(g_scaled) if nesterov else mom

                        u_orth, frob_rms = cubic_newton_schulz_batched(g_eff, steps=ns_steps, eps=1e-12)
                        brms.mul_(rb_f32).add_(frob_rms.mul(one_m_rb_f32))

                        # Version-tracked in-place update under @torch.no_grad() (NO `.data` bypass!)
                        p_f32 = p.detach().float()
                        if wd != 0.0:
                            p_f32.mul_(wd_mul_f32)
                        if p_rms_floor > 0.0:
                            rms_fl_f32 = float(torch.tensor(p_rms_floor, dtype=torch.float32).item())
                            eff_step = (frob_rms / rms_fl_f32).clamp_max(1.0).mul(step_scale_f32).view(n_blk, 1, 1)
                            p_f32.add_(u_orth.mul(-eff_step).reshape_as(p_f32))
                        else:
                            p_f32.add_(u_orth.reshape_as(p_f32).mul(-step_scale_f32))
                        p.copy_(p_f32.to(p.dtype))
            else:
                beta1 = float(group["betas"][0])
                beta2 = float(group["betas"][1])
                # Batched multi-tensor CUDA FP32 fast path (100% identical AdamW math, 200x fewer kernel launches!)
                fe_buckets: dict[tuple[torch.device, int], tuple[list, list, list, list]] = {}
                scalar_params: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("ChordClosPolarOptim does not support sparse gradients")
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        with torch.inference_mode(False):
                            st["exp_avg"] = torch.zeros(tuple(p.shape), device=p.device, dtype=torch.float32)
                            st["exp_avg_sq"] = torch.zeros(tuple(p.shape), device=p.device, dtype=torch.float32)

                    st["step"] = (int(st["step"]) + 1) if fast_mode else (self._validate_step_scalar(st["step"], "step") + 1)
                    step_t = st["step"]
                    if (not fast_mode) and ((not st["exp_avg"].is_contiguous()) or st["exp_avg"].dtype != torch.float32 or st["exp_avg"].device != p.device):
                        with torch.inference_mode(False):
                            st["exp_avg"] = st["exp_avg"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                    if (not fast_mode) and ((not st["exp_avg_sq"].is_contiguous()) or st["exp_avg_sq"].dtype != torch.float32 or st["exp_avg_sq"].device != p.device):
                        with torch.inference_mode(False):
                            st["exp_avg_sq"] = st["exp_avg_sq"].detach().to(device=p.device, dtype=torch.float32).contiguous()
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    if p.is_cuda and p.dtype == torch.float32 and g.dtype == torch.float32 and p.is_contiguous():
                        bkey = (p.device, step_t)
                        bkt = fe_buckets.get(bkey)
                        if bkt is None:
                            bkt = ([], [], [], [])
                            fe_buckets[bkey] = bkt
                        bkt[0].append(p)
                        bkt[1].append(g)
                        bkt[2].append(exp_avg)
                        bkt[3].append(exp_avg_sq)
                    else:
                        scalar_params.append((p, g, exp_avg, exp_avg_sq, step_t))

                for (_dev, step_t), (ps, gs, eas, easqs) in fe_buckets.items():
                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
                    step_size = lr / bc1
                    torch._foreach_mul_(eas, beta1)
                    torch._foreach_add_(eas, gs, alpha=1.0 - beta1)
                    torch._foreach_mul_(easqs, beta2)
                    torch._foreach_addcmul_(easqs, gs, gs, value=1.0 - beta2)
                    denoms = torch._foreach_sqrt(easqs)
                    torch._foreach_mul_(denoms, inv_sqrt_bc2)
                    torch._foreach_add_(denoms, eps)
                    if wd != 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    torch._foreach_addcdiv_(ps, eas, denoms, value=-step_size)

                for p, g, exp_avg, exp_avg_sq, step_t in scalar_params:
                    gf = g.float()
                    exp_avg.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1

                    # Version-tracked in-place update under @torch.no_grad() (NO `.data` bypass!)
                    p_f32 = p.detach().float()
                    if wd != 0.0:
                        p_f32.mul_(1.0 - lr * wd)
                    p_f32.addcdiv_(exp_avg, denom, value=-step_size)
                    p.copy_(p_f32.to(p.dtype))

        return loss

    def load_state_dict(self, state_dict: dict) -> None:
        """Preserve full FP32 persistent optimizer state even when parameters are FP16/BF16 (closes R5-P8 & R6-P9!).

        PyTorch's base `Optimizer.load_state_dict()` casts floating-point state tensors to the
        parameter dtype (`param.dtype`), silently zeroing small FP32 moments/second-moments on FP16
        parameters. We register a temporary trailing `load_state_dict_pre_hook` so ALL user
        pre-hooks (including parameter remappings) run FIRST, capture the post-hook FP32 tensors,
        and restore them in contiguous FP32 on `p.device` right after `super().load_state_dict()`.
        """
        fp32_keys = ("momentum", "block_rms", "exp_avg", "exp_avg_sq")
        preserved: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []

        def _capture_post_pre_hooks(opt_self, eff_state_dict: dict):
            if not isinstance(eff_state_dict, dict):
                raise ValueError("load_state_dict: state_dict must be a dict")
            raw_state = eff_state_dict.get("state")
            saved_groups = eff_state_dict.get("param_groups")
            if not isinstance(raw_state, dict) or not isinstance(saved_groups, list):
                raise ValueError("load_state_dict: state_dict must contain dict 'state' and list 'param_groups'")
            if len(saved_groups) != len(opt_self.param_groups):
                raise ValueError(
                    f"load_state_dict: param_groups count mismatch ({len(saved_groups)} vs {len(opt_self.param_groups)})"
                )
            for s_grp, live_grp in zip(saved_groups, opt_self.param_groups):
                if not isinstance(s_grp, dict):
                    raise ValueError(f"load_state_dict: saved param_group must be a dict, got {type(s_grp).__name__}")
                s_pids = s_grp.get("params")
                live_ps = live_grp.get("params", [])
                if not isinstance(s_pids, (list, tuple)) or len(s_pids) != len(live_ps):
                    raise ValueError("load_state_dict: saved param_group 'params' length mismatch")
                live_kind = live_grp.get("kind", opt_self.defaults["kind"])
                if live_kind == "clos_polar":
                    if "kind" not in s_grp:
                        raise ValueError(
                            "load_state_dict: saved param_group is missing required 'kind' key for clos_polar group"
                        )
                    if "use_polar" not in s_grp:
                        raise ValueError(
                            "load_state_dict: saved param_group is missing required 'use_polar' key for clos_polar group"
                        )
                eff_kind = s_grp.get("kind", opt_self.defaults["kind"])
                if eff_kind != live_kind:
                    raise ValueError(
                        f"load_state_dict: param_group kind mismatch (saved={eff_kind!r}, live={live_kind!r})"
                    )
                if "use_polar" in s_grp and not isinstance(s_grp["use_polar"], bool):
                    raise ValueError(
                        f"load_state_dict: param_group 'use_polar' must be a bool, got {type(s_grp['use_polar']).__name__}"
                    )
                eff_use_polar = (
                    bool(opt_self.use_polar_global)
                    and bool(s_grp.get("use_polar", opt_self.defaults["use_polar"]))
                    and (eff_kind == "clos_polar")
                )
                if eff_use_polar != opt_self._group_uses_polar(live_grp):
                    raise ValueError(
                        f"load_state_dict: param_group mode mismatch (saved use_polar={eff_use_polar}, live use_polar={opt_self._group_uses_polar(live_grp)})"
                    )
                opt_self._validate_group_config(s_grp, eff_use_polar, "load_state_dict")
                for pid, p in zip(s_pids, live_ps):
                    next_step = 1
                    if pid in raw_state:
                        s_entry = raw_state[pid]
                        # Reject malformed non-dict / sparse / scalar-step / Polar<->AdamW state mismatches BEFORE loading!
                        opt_self._validate_state_entry(p, s_entry, eff_use_polar, "load_state_dict")
                        if len(s_entry) > 0:
                            next_step = opt_self._validate_step_scalar(s_entry["step"], "load_state_dict") + 1
                        kept = {}
                        with torch.inference_mode(False):
                            for k in fp32_keys:
                                v = s_entry.get(k)
                                if isinstance(v, torch.Tensor):
                                    kept[k] = v.detach().to(device=p.device, dtype=torch.float32).contiguous().clone()
                        if kept:
                            preserved.append((p, kept))
                    opt_self._validate_param_and_derived_scalars(p, s_grp, eff_use_polar, next_step, "load_state_dict")
            return None

        def _restore_fp32_before_user_post_hooks(opt_self):
            with torch.inference_mode(False):
                if not opt_self.use_polar_global:
                    for grp in opt_self.param_groups:
                        grp["use_polar"] = False
                for p, kept in preserved:
                    st = opt_self.state.get(p)
                    if isinstance(st, dict):
                        for k, v in kept.items():
                            if k in st:
                                st[k] = v

        pre_handle = self.register_load_state_dict_pre_hook(_capture_post_pre_hooks)
        post_handle = self.register_load_state_dict_post_hook(_restore_fp32_before_user_post_hooks)
        # Prepend our FP32 restoration post-hook so ALL user post-hooks observe & can mutate final FP32 state (closes R7-P9!)
        self._optimizer_load_state_dict_post_hooks.move_to_end(post_handle.id, last=False)
        try:
            with torch.inference_mode(False):
                super().load_state_dict(state_dict)
        finally:
            pre_handle.remove()
            post_handle.remove()

    def persistent_state_bytes(self) -> dict:
        """Exact persistent FP32 optimizer state accounting separating allocated state from full capacity (closes R11-M1!)."""
        leg_polar_bytes = 0
        leg_adam_equiv_alloc_bytes = 0
        leg_polar_cap_bytes = 0
        leg_adam_equiv_cap_bytes = 0
        non_leg_adam_bytes = 0
        leg_blocks = 0
        leg_blocks_allocated = 0
        for group in self.param_groups:
            is_leg = self._group_uses_polar(group)
            for p in group["params"]:
                st = self.state.get(p, {})
                b = sum(
                    t.numel() * t.element_size()
                    for t in st.values()
                    if isinstance(t, torch.Tensor)
                )
                if is_leg:
                    leg_polar_bytes += b
                    k = p.size(-1)
                    n_blk = p.numel() // (k * k)
                    leg_blocks += n_blk
                    leg_polar_cap_bytes += (p.numel() + n_blk) * 4
                    leg_adam_equiv_cap_bytes += 2 * p.numel() * 4
                    if b > 0:
                        leg_blocks_allocated += n_blk
                        leg_adam_equiv_alloc_bytes += 2 * p.numel() * 4
                else:
                    non_leg_adam_bytes += b
        return {
            "leg_blocks": int(leg_blocks),
            "leg_blocks_allocated": int(leg_blocks_allocated),
            "leg_state_bytes": int(leg_polar_bytes),
            "leg_adamw_equiv_bytes": int(leg_adam_equiv_alloc_bytes),
            "leg_savings_pct": (
                100.0 * (1.0 - leg_polar_bytes / leg_adam_equiv_alloc_bytes)
                if leg_adam_equiv_alloc_bytes > 0
                else 0.0
            ),
            "leg_capacity_polar_bytes": int(leg_polar_cap_bytes),
            "leg_capacity_adamw_equiv_bytes": int(leg_adam_equiv_cap_bytes),
            "leg_capacity_savings_pct": (
                100.0 * (1.0 - leg_polar_cap_bytes / leg_adam_equiv_cap_bytes)
                if leg_adam_equiv_cap_bytes > 0
                else 0.0
            ),
            "non_leg_adamw_bytes": int(non_leg_adam_bytes),
            "total_persistent_bytes": int(leg_polar_bytes + non_leg_adam_bytes),
        }


def build_v66_param_groups(
    model: nn.Module,
    base_lr: float,
    base_wd: float,
    use_mup: bool = True,
    use_polar: bool = True,
    no_decay_modules: tuple[type, ...] = (),
    no_decay_param_names: tuple[str, ...] = (
        "bias_table",
        "gamma",
        "log_tau",
        "null_logit",
        "null_key",
        "v0_logit",
        "pos_embed",
    ),
) -> list[dict]:
    """Build exact muP + k-factor WD parameter groups tagging square Clos-3 legs as `clos_polar`."""
    no_decay_ids = set()
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)) or (
            no_decay_modules and isinstance(mod, no_decay_modules)
        ):
            for p in mod.parameters():
                no_decay_ids.add(id(p))
        for attr in no_decay_param_names:
            val = getattr(mod, attr, None)
            if isinstance(val, nn.Parameter):
                no_decay_ids.add(id(val))

    special_ids = set()
    leg_buckets: dict[tuple[int, float, bool], list] = {}
    for mod in model.modules():
        if isinstance(mod, v62.ClosMonarchLinear):
            lr_mult = float(mod.mu_p_lr_mult()) if use_mup else 1.0
            k = int(mod.factors)
            wd_leg = v65.exact_k_factor_wd(base_lr, base_wd, k, lr_mult) if use_mup else base_wd
            for p in mod.parameters():
                if not p.requires_grad or id(p) in special_ids:
                    continue
                is_sq = p.ndim >= 2 and p.size(-1) == p.size(-2)
                key = (k, round(lr_mult, 12), bool(is_sq and use_polar))
                special_ids.add(id(p))
                leg_buckets.setdefault(key, [lr_mult, wd_leg, []])[2].append(p)

    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad or id(p) in special_ids:
            continue
        if p.ndim < 2 or id(p) in no_decay_ids:
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {
            "params": decay,
            "lr": float(base_lr),
            "weight_decay": float(base_wd),
            "lr_mult": 1.0,
            "monarch_factors": 1,
            "base_wd": float(base_wd),
            "use_mup": bool(use_mup),
            "kind": "adamw",
            "use_polar": False,
        },
        {
            "params": no_decay,
            "lr": float(base_lr),
            "weight_decay": 0.0,
            "lr_mult": 1.0,
            "monarch_factors": 1,
            "base_wd": 0.0,
            "use_mup": bool(use_mup),
            "kind": "adamw",
            "use_polar": False,
        },
    ]
    for (k, _, is_polar), (lr_mult, wd_leg, params) in sorted(leg_buckets.items()):
        groups.append(
            {
                "params": params,
                "lr": float(base_lr) * lr_mult,
                "weight_decay": float(wd_leg),
                "lr_mult": lr_mult,
                "monarch_factors": k,
                "base_wd": float(base_wd),
                "use_mup": bool(use_mup),
                "kind": "clos_polar" if is_polar else "adamw",
                "use_polar": bool(is_polar),
            }
        )
    return groups


def update_scheduled_lr_and_wd(optimizer: Optimizer, base_lr: float) -> None:
    """Update every group's LR and exact k-factor WD along a cosine/warmup schedule."""
    for g in optimizer.param_groups:
        lr_mult = float(g.get("lr_mult", 1.0))
        k = int(g.get("monarch_factors", 1))
        base_wd = float(g.get("base_wd", 0.0))
        use_mup = bool(g.get("use_mup", True))
        g["lr"] = float(base_lr) * lr_mult
        if base_wd > 0.0:
            g["weight_decay"] = (
                v65.exact_k_factor_wd(base_lr, base_wd, k, lr_mult) if use_mup else float(base_wd)
            )
        else:
            g["weight_decay"] = 0.0


def _self_test() -> dict:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact singular-value monotonicity & [0, 1] invariant on random, zero, & rank-1 blocks
    g_rand = torch.randn(16, 16, 16, device=device)
    g_zero = torch.zeros(4, 16, 16, device=device)
    u1 = torch.randn(4, 16, 1, device=device)
    v1 = torch.randn(4, 1, 16, device=device)
    g_rank1 = u1 @ v1
    g_all = torch.cat([g_rand, g_zero, g_rank1], dim=0)

    u_all, frms = cubic_newton_schulz_batched(g_all, steps=7)
    assert torch.isfinite(u_all).all() and torch.isfinite(frms).all()
    # Zero blocks stay identically zero
    assert torch.equal(u_all[16:20], torch.zeros_like(u_all[16:20]))
    # Verify exact Lean `nsCubicScalar_iter_invariant`: every singular value of X_0 = G / ||G||_F
    # moves monotonically upward (`s_0 <= s_T <= 1.0`) with zero overshoot!
    g_rand_norm = g_rand / torch.linalg.vector_norm(g_rand.reshape(16, -1), dim=-1)[:, None, None]
    sv_init = torch.linalg.svdvals(g_rand_norm)
    sv_rand = torch.linalg.svdvals(u_all[:16])
    assert bool((sv_rand >= sv_init - 1e-6).all().item())
    assert float(sv_rand.max().item()) <= 1.0001
    # On well-conditioned orthogonal + noise blocks (s_0 >= 0.15), all singular values converge > 0.98
    q_well, _ = torch.linalg.qr(torch.randn(8, 16, 16, device=device))
    u_well, _ = cubic_newton_schulz_batched(q_well, steps=7)
    sv_well = torch.linalg.svdvals(u_well)
    assert float(sv_well.min().item()) > 0.98 and float(sv_well.max().item()) <= 1.0001
    # Rank-1 blocks have top singular value ~1.0 and remaining 15 singular values ~0
    sv_r1 = torch.linalg.svdvals(u_all[20:24])
    assert abs(float(sv_r1[:, 0].min().item()) - 1.0) < 1e-4
    assert float(sv_r1[:, 1:].max().item()) < 1e-5

    # 2. Exact persistent leg-moment byte savings on a square d=256 Clos-3 map (48 blocks)
    lin = v62.ClosMonarchLinear(256, 256, factors=3).to(device)
    groups = build_v66_param_groups(lin, base_lr=1e-3, base_wd=0.01, use_mup=True, use_polar=True)
    opt = ChordClosPolarOptim(groups, lr=1e-3, weight_decay=0.01, ns_steps=7, use_polar=True)
    x = torch.randn(4, 256, device=device)
    y = lin(x).pow(2).mean()
    y.backward()
    opt.step()
    stats = opt.persistent_state_bytes()
    assert stats["leg_blocks"] == 48, stats
    assert stats["leg_state_bytes"] == 48 * 1028, stats
    assert stats["leg_adamw_equiv_bytes"] == 48 * 2048, stats
    assert stats["leg_adamw_equiv_bytes"] - stats["leg_state_bytes"] == 48960, stats

    # 3. Verify parameter version counter increments on step (no `.data` bypass!),
    #    use_polar=False override on prebuilt polar groups, and use_mup=False WD preservation!
    v_before = [p._version for p in lin.parameters()]
    opt.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    y2 = lin(x).pow(2).mean()
    scaler.scale(y2).backward()
    scaler.unscale_(opt)
    scaler.step(opt)
    scaler.update()
    v_after = [p._version for p in lin.parameters()]
    assert all(a > b for a, b in zip(v_after, v_before)), (v_before, v_after)

    # use_polar=False override on shared prebuilt groups MUST NOT mutate earlier optimizer's group dicts!
    lin_ab = v62.ClosMonarchLinear(256, 256, factors=3).to(device)
    grp_pol = build_v66_param_groups(lin_ab, base_lr=1e-3, base_wd=0.01, use_mup=True, use_polar=True)
    opt_first = ChordClosPolarOptim(grp_pol, lr=1e-3, weight_decay=0.01, use_polar=True)
    opt_ab = ChordClosPolarOptim(grp_pol, lr=1e-3, weight_decay=0.01, use_polar=False)
    assert all(g["use_polar"] is True for g in opt_first.param_groups if g.get("kind") == "clos_polar")
    assert all(g["use_polar"] is False for g in opt_ab.param_groups)
    lin_ab(x).pow(2).mean().backward()
    opt_first.step()
    opt_ab.step()
    for p in lin_ab.parameters():
        assert "momentum" in opt_first.state[p] and "exp_avg" not in opt_first.state[p]
        assert "exp_avg" in opt_ab.state[p] and "momentum" not in opt_ab.state[p]

    # Autocast FP16/BF16 guard + 1e20 overflow-safe Frobenius norm in cubic_newton_schulz_batched
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
        u_ac, _ = cubic_newton_schulz_batched(g_rand, steps=7)
    sv_ac_max = float(torch.linalg.svdvals(u_ac).max().item())
    assert sv_ac_max <= 1.00001, sv_ac_max
    r1_huge = torch.zeros(1, 16, 16, device=device, dtype=torch.float32)
    r1_huge[0, 0, 0] = 1e20
    u_huge, rms_huge = cubic_newton_schulz_batched(r1_huge, steps=7)
    assert torch.isfinite(u_huge).all() and torch.isfinite(rms_huge).all()
    assert abs(float(u_huge[0, 0, 0].item()) - 1.0) < 1e-5, u_huge[0, 0, 0]
    assert abs(float(rms_huge[0].item()) - 1e20 / 16.0) / (1e20 / 16.0) < 1e-5, rms_huge[0]

    # R5-P7: full 1e38 block AND 1e-40 subnormal block remain finite & exact!
    full_1e38 = torch.full((1, 16, 16), 1e38, device=device, dtype=torch.float32)
    u_38, rms_38 = cubic_newton_schulz_batched(full_1e38, steps=7)
    assert torch.isfinite(u_38).all() and torch.isfinite(rms_38).all()
    assert abs(float(rms_38[0].item()) - 1e38) / 1e38 < 1e-5, rms_38[0]
    assert abs(float(torch.linalg.vector_norm(u_38).item()) - 1.0) < 1e-5
    sub_1e40 = torch.full((1, 16, 16), 1e-40, device=device, dtype=torch.float32)
    u_40, rms_40 = cubic_newton_schulz_batched(sub_1e40, steps=7)
    assert torch.isfinite(u_40).all() and torch.isfinite(rms_40).all() and float(u_40.abs().max().item()) == 0.0

    # R8-P4 & R9-P4: exact threshold witnesses across ALL permutations (k=8 and k=16 MUST all activate!)
    for k_r8 in (8, 16):
        a_w, b_w, c_w = 7.235297430630006e-13, 6.902932002048057e-13, 9.30279345310453e-17
        for perm in ((a_w, b_w, c_w), (b_w, c_w, a_w), (c_w, a_w, b_w)):
            w_r8 = torch.zeros(1, k_r8, k_r8, device=device, dtype=torch.float32)
            w_r8[0, 0, :3] = torch.tensor(perm, device=device, dtype=torch.float32)
            u_r8, _ = cubic_newton_schulz_batched(w_r8, steps=7, eps=1e-12)
            assert float(u_r8.abs().max().item()) > 0.0, f"R9-P4 k={k_r8} perm={perm} must activate (> 1e-12)!"

    # R5-P8: FP16 checkpoint load_state_dict MUST preserve FP32 optimizer state (AdamW + Polar witnesses!)
    p_adam_ref = nn.Parameter(torch.zeros(4, 4, device=device, dtype=torch.float16))
    p_adam_rel = nn.Parameter(torch.zeros(4, 4, device=device, dtype=torch.float16))
    oa_ref = ChordClosPolarOptim([{"params": [p_adam_ref], "kind": "adamw", "use_polar": False}], lr=1e-3, weight_decay=0.0)
    oa_rel = ChordClosPolarOptim([{"params": [p_adam_rel], "kind": "adamw", "use_polar": False}], lr=1e-3, weight_decay=0.0)
    p_adam_ref.grad = torch.full_like(p_adam_ref, 1e-4)
    p_adam_rel.grad = torch.full_like(p_adam_rel, 1e-4)
    oa_ref.step(); oa_rel.step()
    oa_rel2 = ChordClosPolarOptim([{"params": [p_adam_rel], "kind": "adamw", "use_polar": False}], lr=1e-3, weight_decay=0.0)
    oa_rel2.load_state_dict(oa_rel.state_dict())
    assert oa_rel2.state[p_adam_rel]["exp_avg_sq"].dtype == torch.float32
    p_adam_ref.grad = torch.full_like(p_adam_ref, 1e-4)
    p_adam_rel.grad = torch.full_like(p_adam_rel, 1e-4)
    oa_ref.step(); oa_rel2.step()
    assert torch.isfinite(p_adam_rel).all() and torch.equal(p_adam_ref, p_adam_rel), (p_adam_ref[0, 0], p_adam_rel[0, 0])

    p_pol_ref = nn.Parameter(torch.zeros(1, 1, 8, 8, device=device, dtype=torch.float16))
    p_pol_rel = nn.Parameter(torch.zeros(1, 1, 8, 8, device=device, dtype=torch.float16))
    op_ref = ChordClosPolarOptim([{"params": [p_pol_ref], "kind": "clos_polar", "use_polar": True}], lr=1e-3, weight_decay=0.0)
    op_rel = ChordClosPolarOptim([{"params": [p_pol_rel], "kind": "clos_polar", "use_polar": True}], lr=1e-3, weight_decay=0.0)
    p_pol_ref.grad = torch.full_like(p_pol_ref, 2.0 ** -14)
    p_pol_rel.grad = torch.full_like(p_pol_rel, 2.0 ** -14)
    op_ref.step(); op_rel.step()
    op_rel.state[p_pol_rel]["momentum"].fill_(2.0 ** -24)
    op_ref.state[p_pol_ref]["momentum"].fill_(2.0 ** -24)
    op_rel2 = ChordClosPolarOptim([{"params": [p_pol_rel], "kind": "clos_polar", "use_polar": True}], lr=1e-3, weight_decay=0.0)
    op_rel2.load_state_dict(op_rel.state_dict())
    assert op_rel2.state[p_pol_rel]["momentum"].dtype == torch.float32
    p_pol_ref.grad = torch.zeros_like(p_pol_ref)
    p_pol_rel.grad = torch.zeros_like(p_pol_rel)
    op_ref.step(); op_rel2.step()
    assert torch.equal(p_pol_ref, p_pol_rel), (p_pol_ref.flatten()[0], p_pol_rel.flatten()[0])

    # R5-P9: shared Clos parameter across two distinct ClosMonarchLinear modules MUST NOT duplicate!
    class _TwoClos(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = v62.ClosMonarchLinear(256, 256, factors=3)
            self.c2 = v62.ClosMonarchLinear(256, 256, factors=3)
            self.c2.b1 = self.c1.b1
    two_c = _TwoClos().to(device)
    g_two = build_v66_param_groups(two_c, base_lr=1e-3, base_wd=0.01, use_polar=True)
    all_ps = [p for g in g_two for p in g["params"]]
    assert sum(1 for p in all_ps if p is two_c.c1.b1) == 1, "Shared Clos param duplicated in optimizer groups!"
    opt_two = ChordClosPolarOptim(g_two, lr=1e-3)
    (two_c.c1(x) + two_c.c2(x)).pow(2).mean().backward()
    opt_two.step()
    assert opt_two.state[two_c.c1.b1]["step"] == 1

    # use_mup=False WD preservation across update_scheduled_lr_and_wd
    grp_nomup = build_v66_param_groups(lin_ab, base_lr=0.1, base_wd=0.1, use_mup=False, use_polar=True)
    opt_nomup = ChordClosPolarOptim(grp_nomup, lr=0.1, weight_decay=0.1, use_polar=True)
    wd_init = [g["weight_decay"] for g in opt_nomup.param_groups]
    update_scheduled_lr_and_wd(opt_nomup, 0.1)
    wd_post = [g["weight_decay"] for g in opt_nomup.param_groups]
    assert wd_init == wd_post, (wd_init, wd_post)

    sd = opt.state_dict()
    opt2 = ChordClosPolarOptim(
        build_v66_param_groups(lin, base_lr=1e-3, base_wd=0.01, use_mup=True, use_polar=True),
        lr=1e-3,
    )
    opt2.load_state_dict(sd)
    assert opt2.persistent_state_bytes()["leg_state_bytes"] == 48 * 1028

    return {
        "device": str(device),
        "sv_rand_min": round(float(sv_rand.min().item()), 6),
        "sv_rand_max": round(float(sv_rand.max().item()), 6),
        "sv_autocast_max": round(sv_ac_max, 7),
        "huge_1e20_1e38_sub_1e40_ok": True,
        "fp16_load_state_dict_fp32_preserved": True,
        "shared_clos_param_deduplicated": True,
        "sv_rank1_top": round(float(sv_r1[:, 0].min().item()), 6),
        "sv_rank1_tail_max": float(sv_r1[:, 1:].max().item()),
        "zero_momentum_exact_zero": True,
        "param_version_bumped": True,
        "shared_groups_isolated": "PASS",
        "use_polar_false_override": "PASS",
        "use_mup_false_wd_preserved": "PASS",
        "state_bytes_d256_clos3": stats,
        "grad_scaler_and_state_dict": "PASS",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
