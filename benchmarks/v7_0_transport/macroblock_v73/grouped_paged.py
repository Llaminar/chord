# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 exact, positive-null anchor, paged-secant & grouped-paged attention + certificates.

Modularized from `benchmarks/v7_0_transport/chord_v70_macroblock.py` with zero behavioral or
numerical changes.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config_and_norms import (
    RMSNormV70,
    _batched_validated_spectral_ub_f64,
    _compute_doc_segment_ids,
    _gamma_f64,
    _gamma_f64_tensor,
    _gamma_for_dtype,
    _has_ieee_subnormal_or_nonfinite,
    _ieee_subnormal_or_nonfinite_mask,
    _make_linear_or_clos3,
    _nan_to_inf_max_f64,
    _safe_normal_mask_f64,
    _scaled_l2_norm,
    apply_partial_rope,
)


# ============================================================================
# SECTION 1: Lazy Device-Resident Paged-Secant Certificate Container
# ============================================================================

class _LazyPagedSecantCert(dict):
    """Dict of `paged_secant` certificates keeping scalar reductions on-device until inspected.

    Guarantees ZERO GPU->CPU host syncs (`.cpu()`/`.item()`/`.tolist()`) inside `_compute_paged_secant`
    while materializing exact Python `float`/`bool`/`int` scalar fields in a single batched host read
    whenever a caller inspects any scalar summary key (`eps_r_max`, `all_certified`, `opened_pages`, etc.).
    """

    _LAZY_KEYS: tuple[str, ...] = (
        "eps_r_max",
        "eps_r_analytical_max",
        "eps_r_fp_max",
        "all_certified",
        "tol_satisfied",
        "opened_pages",
        "total_remote_pages",
    )

    def __init__(
        self,
        *,
        eps_r: torch.Tensor,
        eps_r_max_t: torch.Tensor,
        eps_alg_max_t: torch.Tensor,
        eps_fp_max_t: torch.Tensor,
        all_cert_t: torch.Tensor,
        tol_ok_t: torch.Tensor,
        opened_pages_t: torch.Tensor,
        total_remote_pages_t: torch.Tensor,
        mode: str = "paged_secant",
        extra_tensors: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__(mode=str(mode), eps_r=eps_r)
        if extra_tensors is not None:
            for k_ex, v_ex in extra_tensors.items():
                if k_ex in self._LAZY_KEYS or k_ex in ("mode", "eps_r"):
                    raise ValueError(f"Reserved _LazyPagedSecantCert key in extra_tensors: {k_ex!r}")
                super().__setitem__(k_ex, v_ex)
        self._lazy_tensors: tuple[torch.Tensor, ...] | None = (
            eps_r_max_t.detach(),
            eps_alg_max_t.detach(),
            eps_fp_max_t.detach(),
            all_cert_t.detach(),
            tol_ok_t.detach(),
            opened_pages_t.detach(),
            total_remote_pages_t.detach(),
        )
        self._materialized = False

    def _materialize(self) -> None:
        if self._materialized:
            return
        assert self._lazy_tensors is not None
        e_max_t, e_alg_t, e_fp_t, all_c_t, tol_t, open_t, tot_t = self._lazy_tensors
        # Coalesced single batched host read for all 7 summary scalars (exact in FP64 for counts < 2^53)
        vals = (
            torch.stack(
                (
                    e_max_t.to(dtype=torch.float64),
                    e_alg_t.to(dtype=torch.float64),
                    e_fp_t.to(dtype=torch.float64),
                    all_c_t.to(dtype=torch.float64),
                    tol_t.to(dtype=torch.float64),
                    open_t.to(dtype=torch.float64),
                    tot_t.to(dtype=torch.float64),
                )
            )
            .tolist()
        )
        super().__setitem__("eps_r_max", float(vals[0]))
        super().__setitem__("eps_r_analytical_max", float(vals[1]))
        super().__setitem__("eps_r_fp_max", float(vals[2]))
        super().__setitem__("all_certified", bool(int(vals[3])))
        super().__setitem__("tol_satisfied", bool(int(vals[4])))
        super().__setitem__("opened_pages", int(vals[5]))
        super().__setitem__("total_remote_pages", int(vals[6]))
        self._lazy_tensors = None
        self._materialized = True

    def __contains__(self, key: object) -> bool:
        if key in self._LAZY_KEYS:
            return True
        return super().__contains__(key)

    def __getitem__(self, key: str) -> Any:
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().get(key, default)

    def keys(self):  # type: ignore[override]
        self._materialize()
        return super().keys()

    def values(self):  # type: ignore[override]
        self._materialize()
        return super().values()

    def items(self):  # type: ignore[override]
        self._materialize()
        return super().items()

    def __iter__(self):  # type: ignore[override]
        self._materialize()
        return super().__iter__()

    def __len__(self) -> int:
        return super().__len__() + len(self._LAZY_KEYS) if not self._materialized else super().__len__()

    def copy(self) -> dict[str, Any]:
        self._materialize()
        return dict(super().items())

    def __repr__(self) -> str:
        self._materialize()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize()
        return super().__eq__(other)

    def pop(self, key: str, *args: Any) -> Any:  # type: ignore[override]
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().pop(key, *args)

    def setdefault(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        if (not self._materialized) and (key in self._LAZY_KEYS):
            self._materialize()
        return super().setdefault(key, default)


# ============================================================================
# SECTION 2: Exact Attention FP Enclosure & PositiveNullAnchorPagedAttentionV70
# ============================================================================

def _exact_attn_fp_bound(
    qh_w: torch.Tensor,
    kh_w: torch.Tensor,
    vh_w: torch.Tensor,
    valid: torch.Tensor,
    out_h_w: torch.Tensor,
    out_cast_h: torch.Tensor,
    work_dtype: torch.dtype,
    *,
    q_src: torch.Tensor | None = None,
    k_src: torch.Tensor | None = None,
    v_src: torch.Tensor | None = None,
) -> tuple[float, bool]:
    """Honest conservative FP rounding enclosure for `"exact"` / `"anchor_exact"` attention (B7).

    Bounds score-formation rounding (`2 M_v tanh(delta_s / 2)`), `work_dtype` softmax/value
    accumulation rounding, and `work_dtype -> orig_dtype` output cast rounding, failing closed
    to `+inf` on nonfinite, flushable IEEE subnormal source inputs, or subnormal-adjacent intermediates.
    """
    with torch.no_grad(), torch.amp.autocast(device_type=qh_w.device.type, enabled=False):
        # Flush-independent bit check on BOTH raw pre-cast inputs and work_dtype operands BEFORE float ops (B7)!
        for src_t in (q_src, k_src, v_src, qh_w, kh_w, vh_w):
            if src_t is not None and _has_ieee_subnormal_or_nonfinite(src_t):
                return float("inf"), False
        if not (
            bool(torch.isfinite(qh_w.detach()).all().item())
            and bool(torch.isfinite(kh_w.detach()).all().item())
            and bool(torch.isfinite(vh_w.detach()).all().item())
            and bool(torch.isfinite(out_h_w.detach()).all().item())
            and bool(torch.isfinite(out_cast_h.detach()).all().item())
        ):
            return float("inf"), False
        _bsz, _heads, seqlen, d_h = qh_w.shape
        if seqlen == 0:
            return 0.0, True
        scale = 1.0 / math.sqrt(float(d_h))
        sub_lo = 1.0e-250 if work_dtype == torch.float64 else 1.0e-24
        sub_hi = 1.0e250 if work_dtype == torch.float64 else 1.0e24

        qh_d = qh_w.detach().double()
        kh_d = kh_w.detach().double()
        vh_d = vh_w.detach().double()
        v_norms = _scaled_l2_norm(vh_d, dim=-1)  # [B, H, T]
        max_v_norm = torch.where(valid, v_norms.unsqueeze(-2), torch.zeros_like(v_norms.unsqueeze(-2))).amax(dim=-1)
        # Match execution kernel order `matmul(|q|, |k|^T) * scale` so scaled query cannot flush prematurely (B7)!
        raw_abs_dots = torch.matmul(qh_d.abs(), kh_d.abs().transpose(-1, -2))
        abs_dots = raw_abs_dots * scale
        raw_valid = torch.where(valid, raw_abs_dots, torch.zeros_like(raw_abs_dots))
        abs_valid = torch.where(valid, abs_dots, torch.zeros_like(abs_dots))
        nonzero_overlap = (
            torch.matmul(
                (qh_d != 0.0).to(dtype=torch.float64),
                (kh_d != 0.0).to(dtype=torch.float64).transpose(-1, -2),
            )
            > 0.0
        )
        flushed_dot = bool((valid & nonzero_overlap & ((raw_abs_dots == 0.0) | (abs_dots == 0.0))).any().item())
        max_abs_dot = abs_valid.amax(dim=-1)

        if (
            flushed_dot
            or (not bool(torch.isfinite(max_v_norm).all().item()))
            or (not bool(torch.isfinite(raw_valid).all().item()))
            or (not bool(torch.isfinite(abs_valid).all().item()))
            or (not bool((((v_norms == 0.0) | ((v_norms >= sub_lo) & (v_norms <= sub_hi)))).all().item()))
            or (not bool((((raw_valid == 0.0) | ((raw_valid >= sub_lo) & (raw_valid <= sub_hi)))).all().item()))
            or (not bool((((abs_valid == 0.0) | ((abs_valid >= sub_lo) & (abs_valid <= sub_hi)))).all().item()))
        ):
            return float("inf"), False

        g_score = _gamma_for_dtype(d_h + 8, work_dtype)
        g_acc = _gamma_for_dtype(seqlen + d_h + 16, work_dtype)
        tiny_w = float(torch.finfo(work_dtype).tiny)
        if not (math.isfinite(g_score) and math.isfinite(g_acc)):
            return float("inf"), False

        delta_s = g_score * max_abs_dot
        eps_score = 2.0 * max_v_norm * torch.tanh(delta_s.clamp(max=100.0) * 0.5)
        eps_acc = 2.0 * g_acc * max_v_norm + float(seqlen + 4) * tiny_w * math.sqrt(float(d_h))
        eps_cast = _scaled_l2_norm(out_cast_h.detach().double() - out_h_w.detach().double(), dim=-1) * (
            1.0 + 2.0 * _gamma_f64(d_h + 6)
        )
        eps_tot = (eps_score + eps_acc + eps_cast) * (1.0 + 4.0 * 1.1102230246251565e-16)
        if not bool(torch.isfinite(eps_tot).all().item()):
            return float("inf"), False
        mx = float(eps_tot.max().item())
        return (mx, True) if math.isfinite(mx) else (float("inf"), False)


class PositiveNullAnchorPagedAttentionV70(nn.Module):
    """Intermediate Macro-Block Semantic Paged Retrieval Interface (`Qwen3_5Attention`-compatible).

    Supports three mathematically linked retrieval modes over the EXACT SAME weights:
      1. `"exact"`: Causal partial-RoPE GQA softmax attention with output sigmoid gate
         (evaluated in `>= FP32`, `FP64` if input is `FP64`, with autocast disabled).
      2. `"anchor_exact"`: Exact positive-null anchor embedding (Lean
         `ordinarySoftmax_anchor_and_cov_invariant`) with anchor `i0 = t` (always visible),
         explicit anchor log-mass `log_u = s_{t,t} - m_t`, and cancellation-free unshifted
         accumulation in `>= FP32` (`FP64` if `FP64`, autocast disabled). Both `"exact"` and
         `"anchor_exact"` distinguish `eps_r_analytical_max = 0.0` from conservative FP rounding
         enclosure `eps_r_fp_max`.
      3. `"paged_secant"`: Exact local window (`window_size`, containing anchor `i0 = t`) plus
         exact Lean §VI.4 symmetric-ball rank-`r` Secant Page Cache (`pageSecantZ`,
         `pageSecantLowRankApprox`, `paged_secantLowRank_retrieval_cert`,
         `paged_ball_mixed_secant_remote_cert`), returning per-query/head pre-gate retrieval
         error certificates `eps_r` separating analytical secant error from a conservative
         floating-point rounding enclosure (failing closed to `+inf` outside safe normal range).
      4. `"grouped_paged"`: Unified Grouped-Paged Estimator (Chord v7.3): exact local window
         `[rem_end, t]` + protected per-document remote sink prefix (`sink_tokens`) + optional
         deterministic static centered-key outliers (`page_outliers`, ties broken by smallest
         position) + multiplicity-corrected calibrated residual page centroids
         `beta_h * (q_s . c_g) + b_h + log(n_g)` (ZERO `cosh(D)`, ZERO SVD/QR), paired with
         certified FP64 Lean 4 `closedPages` + page-sensitive `ratioCert` bounds.

    Autograd semantics in `"paged_secant"` mode:
      - Keeps centroid scores `m_c`, underflow/overflow-free scaled ball radii `Delta_c`, and
        secant weights `(U_c, b_c)` differentiable as tensors (detaching only the common shift `M`,
        certificate bounds, and discrete page-opening decisions).
      - Bypasses SVD and `svdvals` completely when `secant_rank == 0` (using validated scaled
        Frobenius/Schur norm bounds) or `secant_rank >= min(d_h, m_c - 1)`.
      - For genuinely truncated ranks (`0 < secant_rank < min(d_h, m_c - 1)`) during training
        (`k.requires_grad` or `v.requires_grad`), uses a detached orthonormal SVD projector
        `U_r (U_r^T C_c)` (identical forward value, finite smooth surrogate backward even on
        repeated or zero singular values). Adaptive opening (`page_open_tol is not None`) is
        piecewise differentiable across page-opening thresholds.
    """

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 1.0e7,
        rms_norm_eps: float = 1.0e-6,
        qk_norm_gain_free: bool = False,
        qk_norm_unit_offset: bool = True,
        use_clos3_o_proj: bool = False,
        strict_clos3: bool = False,
        clos_b: int | None = None,
        clos_a_mid: int | None = None,
        default_mode: str = "anchor_exact",
        window_size: int = 16,
        page_size: int = 8,
        secant_rank: int = 4,
        page_open_tol: float | None = None,
        sink_tokens: int = 4,
        page_outliers: int = 1,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("hidden_size, num_q_heads, num_kv_heads, and head_dim must be > 0")
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if window_size <= 0 or page_size <= 0 or secant_rank < 0:
            raise ValueError("window_size and page_size must be > 0; secant_rank must be >= 0")
        if isinstance(sink_tokens, bool) or (not isinstance(sink_tokens, int)) or sink_tokens < 0:
            raise ValueError(f"sink_tokens must be a non-negative int (non-bool), got {sink_tokens!r}")
        if isinstance(page_outliers, bool) or (not isinstance(page_outliers, int)) or page_outliers < 0:
            raise ValueError(f"page_outliers must be a non-negative int (non-bool), got {page_outliers!r}")
        if default_mode not in ("exact", "anchor_exact", "paged_secant", "grouped_paged"):
            raise ValueError(f"Unsupported default_mode={default_mode!r}")
        if (not math.isfinite(partial_rotary_factor)) or not (0.0 <= partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be finite in [0, 1], got {partial_rotary_factor}")
        if (not math.isfinite(rope_theta)) or rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be positive and finite, got {rope_theta}")
        if page_open_tol is not None and ((not math.isfinite(page_open_tol)) or page_open_tol < 0.0):
            raise ValueError(f"page_open_tol must be None or finite >= 0, got {page_open_tol}")
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(self.head_dim * partial_rotary_factor)
        if self.rotary_dim < 0 or self.rotary_dim > self.head_dim or (self.rotary_dim % 2 != 0):
            raise ValueError(f"Invalid rotary_dim={self.rotary_dim} for head_dim={self.head_dim}")
        self.rope_theta = float(rope_theta)
        self.default_mode = str(default_mode)
        self.window_size = int(window_size)
        self.page_size = int(page_size)
        self.secant_rank = int(secant_rank)
        self.page_open_tol = page_open_tol
        self.sink_tokens = int(sink_tokens)
        self.page_outliers = int(page_outliers)
        # Per-head compressed-group score calibration (`a_g = beta_h * (q_s . c_g) + b_h + log(n_g)`).
        # Registered as persistent >= FP32 buffers so `count_parameters()` stays invariant and
        # zero-backprop calibration stays frozen during weight optimization while remaining
        # serializable, device-tracked, and differentiable if `requires_grad_(True)` is set.
        self.register_buffer("grouped_page_beta", torch.ones(self.num_q_heads, dtype=torch.float32))
        self.register_buffer("grouped_page_bias", torch.zeros(self.num_q_heads, dtype=torch.float32))

        # Double-width q_proj splits (q, sigmoid_gate) matching official HF Qwen3_5Attention
        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.q_norm = RMSNormV70(
            self.head_dim, eps=rms_norm_eps, gain_free=qk_norm_gain_free, unit_offset=qk_norm_unit_offset
        )
        self.k_norm = RMSNormV70(
            self.head_dim, eps=rms_norm_eps, gain_free=qk_norm_gain_free, unit_offset=qk_norm_unit_offset
        )
        self.o_proj = _make_linear_or_clos3(
            self.num_q_heads * self.head_dim,
            self.hidden_size,
            use_clos3=use_clos3_o_proj,
            clos_b=clos_b,
            clos_a_mid=clos_a_mid,
            strict_clos3=strict_clos3,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> PositiveNullAnchorPagedAttentionV70:
        orig_bufs = {
            name: getattr(self, name)
            for name in ("grouped_page_beta", "grouped_page_bias")
            if isinstance(getattr(self, name, None), torch.Tensor)
        }
        orig_req = {name: bool(t.requires_grad) for name, t in orig_bufs.items()}
        # Temporarily detach leaf buffers before super()._apply so `fn(buf)` never turns a
        # requires_grad=True buffer into a non-leaf ToCopyBackward0 node (which breaks deepcopy!).
        for name, t in orig_bufs.items():
            if t.requires_grad:
                self._buffers[name] = t.detach()
        super()._apply(fn, recurse=recurse)
        # Prevent `.to(bfloat16)` / `.half()` from downcasting calibrated `(beta_h, b_h)` below FP32
        # while allowing `.double()` promotion, device moves (including `meta`), and preserving leaf status.
        for name, orig in orig_bufs.items():
            cur = self._buffers.get(name)
            if isinstance(cur, torch.Tensor):
                if cur.is_floating_point() and cur.element_size() < 4:
                    keep_dtype = torch.float64 if orig.dtype == torch.float64 else torch.float32
                    if orig.device == cur.device and orig.dtype == keep_dtype:
                        cur = orig.detach().clone()
                    else:
                        cur = orig.detach().to(device=cur.device, dtype=keep_dtype)
                elif not cur.is_leaf:
                    cur = cur.detach().clone()
                if orig_req[name]:
                    cur = cur.detach().requires_grad_(True)
                self._buffers[name] = cur
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Backwards-compatible default init when loading pre-v7.3 checkpoints under strict=True,
        # plus fail-closed validation against nonfinite, overflowed, or < FP32 assigned calibration buffers.
        assign_flag = bool(local_metadata.get("assign_to_params_buffers", False))
        cal_specs = (
            ("grouped_page_beta", prefix + "grouped_page_beta", 1.0),
            ("grouped_page_bias", prefix + "grouped_page_bias", 0.0),
        )
        missing_flags: dict[str, bool] = {}
        orig_backups: dict[str, torch.Tensor] = {}
        pre_err_count = len(error_msgs)
        bad_keys: set[str] = set()

        for name, key, _ in cal_specs:
            cur_buf = self._buffers.get(name)
            if isinstance(cur_buf, torch.Tensor):
                orig_backups[name] = cur_buf if cur_buf.is_meta else cur_buf.detach().clone()
            is_missing = key not in state_dict
            missing_flags[name] = is_missing
            if not is_missing:
                val = state_dict[key]
                if isinstance(val, torch.Tensor):
                    if not val.is_floating_point():
                        error_msgs.append(f'Calibration buffer "{key}" must be floating-point, got {val.dtype}.')
                        bad_keys.add(key)
                    elif assign_flag and val.element_size() < 4:
                        error_msgs.append(
                            f'Calibration buffer "{key}" must be >= FP32 under assign=True, got {val.dtype}.'
                        )
                        bad_keys.add(key)
                    elif (not val.is_meta) and (not bool(torch.isfinite(val.detach()).all().item())):
                        error_msgs.append(f'Calibration buffer "{key}" contains nonfinite (NaN/Inf) entries.')
                        bad_keys.add(key)
                    elif (
                        (not assign_flag)
                        and (not val.is_meta)
                        and isinstance(cur_buf, torch.Tensor)
                        and (not cur_buf.is_meta)
                        and val.shape == cur_buf.shape
                    ):
                        casted = val.detach().to(device=cur_buf.device, dtype=cur_buf.dtype)
                        if not bool(torch.isfinite(casted).all().item()):
                            error_msgs.append(
                                f'Calibration buffer "{key}" overflows to nonfinite when cast from '
                                f"{val.dtype} to {cur_buf.dtype}."
                            )
                            bad_keys.add(key)

        sd_to_load = (
            {k_s: v_s for k_s, v_s in state_dict.items() if k_s not in bad_keys}
            if bad_keys
            else state_dict
        )
        super()._load_from_state_dict(
            sd_to_load, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for key in bad_keys:
            if key in missing_keys:
                missing_keys.remove(key)

        # Post-load integrity check on present calibration buffers (catches swap/assign edge cases).
        for name, key, _ in cal_specs:
            if (not missing_flags[name]) and (key not in bad_keys):
                cur_after = self._buffers.get(name)
                if isinstance(cur_after, torch.Tensor):
                    if cur_after.is_floating_point() and cur_after.element_size() < 4:
                        error_msgs.append(
                            f'Loaded calibration buffer "{key}" has precision < FP32 ({cur_after.dtype}).'
                        )
                        if name in orig_backups:
                            self._buffers[name] = orig_backups[name]
                    elif (not cur_after.is_meta) and (not bool(torch.isfinite(cur_after.detach()).all().item())):
                        error_msgs.append(f'Loaded calibration buffer "{key}" became nonfinite after load.')
                        if name in orig_backups:
                            self._buffers[name] = orig_backups[name]

        # Resolve target device from incoming state_dict when materializing missing legacy buffers on `meta`.
        target_dev: torch.device | None = None
        if assign_flag and any(missing_flags.values()):
            for k_s, v_s in state_dict.items():
                if k_s.startswith(prefix) and isinstance(v_s, torch.Tensor) and (not v_s.is_meta):
                    target_dev = v_s.device
                    break
            if target_dev is None and not self.q_proj.weight.is_meta:
                target_dev = self.q_proj.weight.device

        for name, key, default_val in cal_specs:
            if missing_flags[name]:
                if key in missing_keys:
                    missing_keys.remove(key)
                cur_buf = self._buffers.get(name)
                if isinstance(cur_buf, torch.Tensor):
                    if cur_buf.is_meta:
                        if assign_flag and target_dev is not None and target_dev.type != "meta":
                            keep_dtype = torch.float64 if cur_buf.dtype == torch.float64 else torch.float32
                            self._buffers[name] = torch.full(
                                (self.num_q_heads,),
                                default_val,
                                device=target_dev,
                                dtype=keep_dtype,
                            )
                    elif len(error_msgs) == pre_err_count:
                        with torch.no_grad():
                            cur_buf.fill_(default_val)

    def _compute_anchor_exact(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact positive-null anchor softmax matching Lean `ordinarySoftmax_anchor_and_cov_invariant`.

        Retains the anchor decomposition (`log_u = s_{t,t} - m_t`, `u_mass = exp(log_u)`,
        `z_total = u_mass + sum_{j != t} w_j`) while accumulating the normalized unshifted
        weighted sum `(u_mass * v_t + sum_{j != t} w_j * v_j) / z_total` in `>= FP32` (`FP64`
        if input is `FP64`) so extreme values never suffer anchor cancellation or FP16 overflow.
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        if seqlen == 0:
            return torch.empty_like(v), {
                "mode": "anchor_exact",
                "eps_r_max": 0.0,
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": 0.0,
                "log_u_min": 0.0,
                "all_certified": True,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        scale = 1.0 / math.sqrt(float(d_h))
        # Disable autocast so promoted >= FP32 score/anchor/value accumulation is never downcast (B7)!
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            qh = q.permute(0, 2, 1, 3).to(dtype=work_dtype)
            kh = k.permute(0, 2, 1, 3).to(dtype=work_dtype)
            vh = v.permute(0, 2, 1, 3).to(dtype=work_dtype)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale

            causal = torch.tril(torch.ones((seqlen, seqlen), device=q.device, dtype=torch.bool))
            valid = causal.unsqueeze(0).unsqueeze(0).expand(bsz, heads, seqlen, seqlen)
            if seg_ids is not None:
                same_seg = (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)
                valid = valid & same_seg

            neg_inf = torch.tensor(float("-inf"), device=q.device, dtype=work_dtype)
            s_valid = torch.where(valid, scores, neg_inf)
            m_row = s_valid.max(dim=-1, keepdim=True).values  # [B, H, T, 1]

            # Separate anchor i0 = t (`log_u = s_{t,t} - m_t`, `u_mass = exp(log_u)`) and R' = R \ {t}
            diag_idx = torch.arange(seqlen, device=q.device)
            s_anchor = scores[:, :, diag_idx, diag_idx].unsqueeze(-1)  # [B, H, T, 1]
            log_u = s_anchor - m_row  # finite <= 0 whenever scores are finite (exact log null mass!)
            u_mass = torch.exp(log_u)

            off_diag = valid.clone()
            off_diag[:, :, diag_idx, diag_idx] = False
            w_rest = torch.where(off_diag, torch.exp(s_valid - m_row), torch.zeros_like(scores))  # [B, H, T, T]
            z_total = u_mass + w_rest.sum(dim=-1, keepdim=True)  # exact ordinarySoftmaxZ * exp(-m_row)

            # Cancellation-free unshifted weighted sum algebraically identical to v_t + sum w_j(v_j - v_t) / z_total
            out_h = (u_mass * vh + torch.matmul(w_rest, vh)) / z_total
            out_cast_h = out_h.to(dtype=orig_dtype)
            out = out_cast_h.permute(0, 2, 1, 3)
            log_u_min = float(log_u.detach().min().item())
            eps_fp_max, fp_ok = _exact_attn_fp_bound(
                qh, kh, vh, valid, out_h, out_cast_h, work_dtype, q_src=q, k_src=k, v_src=v
            )
        return out, {
            "mode": "anchor_exact",
            "eps_r_max": eps_fp_max,
            "eps_r_analytical_max": 0.0,
            "eps_r_fp_max": eps_fp_max,
            "log_u_min": log_u_min,
            "all_certified": fp_ok,
            "opened_pages": 0,
            "total_remote_pages": 0,
        }

    def _paged_secant_partition(
        self,
        bsz: int,
        seqlen: int,
        seg_ids: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Vectorized same-document page partition matching Lean §VI.4 (ZERO Python loops, ZERO `.item()`).

        Because every remote page `[p_start, p_end)` satisfies `p_end <= win_lo(t) <= t < seg_end(t)`
        within a contiguous document segment, EVERY remote-capable page has exact length `m_len == page_size`
        and there are at most `n_rem_cap = max(0, (seqlen - window_size) // page_size)` remote-capable pages
        per batch item regardless of `seg_ids`.
        """
        win_sz = self.window_size
        page_sz = self.page_size
        t_idx = torch.arange(seqlen, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        if seg_ids is None:
            seg_vals = torch.zeros((bsz, seqlen), device=device, dtype=torch.long)
            seg_start = seg_vals
            seg_end = torch.full((bsz, seqlen), seqlen, device=device, dtype=torch.long)
        else:
            # Always normalize to monotonically non-decreasing contiguous run IDs so reused labels
            # like `[7, 7, 7, 3, 7]` on direct helper calls can NEVER leak across earlier segments (B1)!
            seg_vals = _compute_doc_segment_ids(seg_ids.to(device=device), (bsz, seqlen))
            is_seg_start = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
            is_seg_end = torch.ones((bsz, seqlen), device=device, dtype=torch.bool)
            if seqlen > 1:
                diff = seg_vals[:, 1:] != seg_vals[:, :-1]
                is_seg_start[:, 1:] = diff
                is_seg_end[:, :-1] = diff
            seg_start = torch.where(is_seg_start, t_idx, torch.zeros_like(t_idx)).cummax(dim=1).values
            end_cand = torch.where(is_seg_end, t_idx + 1, torch.full_like(t_idx, seqlen))
            seg_end = end_cand.flip(1).cummin(dim=1).values.flip(1)

        doc_pos = t_idx - seg_start
        win_lo = torch.maximum(seg_start, t_idx - (win_sz - 1))
        rem_end = seg_start + ((win_lo - seg_start) // page_sz) * page_sz

        n_rem_cap = max(0, (seqlen - win_sz) // page_sz)
        if n_rem_cap == 0:
            return seg_vals, seg_start, doc_pos, win_lo, rem_end, 0, None, None, None

        is_rem_start = ((doc_pos % page_sz) == 0) & ((t_idx + page_sz + win_sz) <= seg_end)
        slot_idx = is_rem_start.to(torch.long).cumsum(dim=1) - 1
        safe_slot = slot_idx.clamp(0, n_rem_cap - 1)
        page_starts = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.long)
        page_starts.scatter_add_(1, safe_slot, torch.where(is_rem_start, t_idx, torch.zeros_like(t_idx)))
        page_valid_cnt = torch.zeros((bsz, n_rem_cap), device=device, dtype=torch.long)
        page_valid_cnt.scatter_add_(1, safe_slot, is_rem_start.to(torch.long))
        page_valid = page_valid_cnt > 0  # [B, N_p]

        offs = torch.arange(page_sz, device=device, dtype=torch.long).view(1, 1, page_sz)
        page_tok_idx = (page_starts.unsqueeze(-1) + offs).clamp(0, seqlen - 1)  # [B, N_p, P]
        page_seg = seg_vals.gather(1, page_starts)  # [B, N_p]
        page_ends = page_starts + page_sz  # [B, N_p]
        rem_mask = (
            page_valid.unsqueeze(1)
            & (page_seg.unsqueeze(1) == seg_vals.unsqueeze(2))
            & (page_starts.unsqueeze(1) >= seg_start.unsqueeze(2))
            & (page_ends.unsqueeze(1) <= win_lo.unsqueeze(2))
        )  # [B, T, N_p]
        return seg_vals, seg_start, doc_pos, win_lo, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask

    def _compute_paged_secant_fast_fp32(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Vectorized GPU FP32 fast-path for training/eval (`return_trace=False`, `page_open_tol=None`, `orig_dtype != fp64`).

        Executes 100% vectorized batched GPU tensor ops with ZERO Python `(b, h, t, pg)` loops,
        ZERO `.cpu()`, ZERO `.item()`, `O(B*H*T*(W+P+N_p))` linear memory, detached value-scale
        overflow immunity, and thin-QR `[P x P]` SVD when `P < d_h`.
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        device = q.device
        scale = 1.0 / math.sqrt(float(d_h))
        page_sz = self.page_size
        win_sz = self.window_size
        rank_r = self.secant_rank
        need_kv_grad = bool(k.requires_grad or v.requires_grad)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_bh_raw = q.permute(0, 2, 1, 3).to(dtype=torch.float32)  # [B, H, T, d_h]
            k_bh_raw = k.permute(0, 2, 1, 3).to(dtype=torch.float32)
            v_bh_raw = v.permute(0, 2, 1, 3).to(dtype=torch.float32)

            # Causal/same-doc nonfinite operand sanitization (prevents IEEE 0.0 * inf/NaN pollution
            # from future or cross-document tokens while propagating NaN ONLY to affected queries, B1!)
            q_fin_el = torch.isfinite(q_bh_raw.detach())
            k_fin_el = torch.isfinite(k_bh_raw.detach())
            v_fin_el = torch.isfinite(v_bh_raw.detach())
            q_fin_tok = q_fin_el.all(dim=-1)  # [B, H, T]
            k_fin_tok = k_fin_el.all(dim=-1)
            v_fin_tok = v_fin_el.all(dim=-1)
            q_bh = torch.where(q_fin_el, q_bh_raw, torch.zeros_like(q_bh_raw))
            k_bh = torch.where(k_fin_el, k_bh_raw, torch.zeros_like(k_bh_raw))
            v_clean_raw = torch.where(v_fin_el, v_bh_raw, torch.zeros_like(v_bh_raw))

            # Detached homogeneous value rescaling on finite elements only (prevents FP32 overflow on large |v|)
            v_max_abs = v_clean_raw.detach().abs().amax(dim=(-2, -1), keepdim=True)
            v_scale = torch.where(
                v_max_abs > 1.0,
                v_max_abs,
                torch.ones_like(v_max_abs),
            )
            v_bh = v_clean_raw / v_scale

            qt_sc = q_bh * scale
            q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H, T]
            q_fin_tok = q_fin_tok & torch.isfinite(qt_sc.detach()).all(dim=-1) & torch.isfinite(q_norm_t.detach())

            _, _, _, _, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask = self._paged_secant_partition(
                bsz, seqlen, seg_ids, device
            )

            # 1. Local exact visible window `[rem_end[b, t], t]` in linear O(B*H*T*(W+P)) striped matmuls
            l_vis_max = min(seqlen, win_sz + page_sz - 1)
            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            m_vis_chunks: list[torch.Tensor] = []
            z_vis_loc_chunks: list[torch.Tensor] = []
            num_vis_loc_chunks: list[torch.Tensor] = []
            vis_ok_chunks: list[torch.Tensor] = []
            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q_len, K_len]
                s_sub = torch.matmul(qt_sc[:, :, t0:t1, :], k_bh[:, :, k0:t1, :].transpose(-1, -2))
                kv_fin_sub = k_fin_tok[:, :, k0:t1].unsqueeze(-2) & v_fin_tok[:, :, k0:t1].unsqueeze(-2)
                vis_ok_sub = ((~vis_m) | (kv_fin_sub & torch.isfinite(s_sub.detach()))).all(dim=-1)
                m_sub = torch.where(
                    vis_m, s_sub.detach(), torch.full_like(s_sub, float("-inf"))
                ).amax(dim=-1)
                m_sub_safe = torch.where(torch.isfinite(m_sub), m_sub, torch.zeros_like(m_sub))
                s_shift = torch.where(
                    vis_m & vis_ok_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1),
                    s_sub - m_sub_safe.unsqueeze(-1),
                    torch.zeros_like(s_sub),
                )
                w_loc = torch.where(
                    vis_m & vis_ok_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1),
                    torch.exp(s_shift),
                    torch.zeros_like(s_sub),
                )
                m_vis_chunks.append(m_sub)
                z_vis_loc_chunks.append(w_loc.sum(dim=-1))
                num_vis_loc_chunks.append(torch.matmul(w_loc, v_bh[:, :, k0:t1, :]))
                vis_ok_chunks.append(vis_ok_sub)

            m_vis = m_vis_chunks[0] if len(m_vis_chunks) == 1 else torch.cat(m_vis_chunks, dim=2)
            z_vis_loc = z_vis_loc_chunks[0] if len(z_vis_loc_chunks) == 1 else torch.cat(z_vis_loc_chunks, dim=2)
            num_vis_loc = num_vis_loc_chunks[0] if len(num_vis_loc_chunks) == 1 else torch.cat(num_vis_loc_chunks, dim=2)
            vis_ok = vis_ok_chunks[0] if len(vis_ok_chunks) == 1 else torch.cat(vis_ok_chunks, dim=2)

            if n_rem_cap == 0:
                query_ok = q_fin_tok & vis_ok & torch.isfinite(m_vis)
                z_safe = torch.where(query_ok, z_vis_loc, torch.ones_like(z_vis_loc))
                y_w = torch.where(
                    query_ok.unsqueeze(-1),
                    (num_vis_loc / z_safe.unsqueeze(-1)) * v_scale,
                    torch.full_like(num_vis_loc, float("nan")),
                )
                out_final = y_w.to(dtype=orig_dtype).permute(0, 2, 1, 3)
                return out_final, {"mode": "paged_secant"}

            assert page_valid is not None and page_tok_idx is not None and rem_mask is not None
            rem_mask_h = rem_mask.unsqueeze(1)  # [B, 1, T, N_p]
            idx_gather = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz, 1).expand(
                bsz, heads, n_rem_cap * page_sz, d_h
            )
            kp = k_bh.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)
            vp = v_bh.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)

            tok_idx_bh = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz).expand(
                bsz, heads, n_rem_cap * page_sz
            )
            pg_kv_fin = (
                page_valid.unsqueeze(1)
                & k_fin_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
                & v_fin_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
            )  # [B, H, N_p]

            k_bar = kp.mean(dim=-2)  # [B, H, N_p, d_h]
            v_sum = vp.sum(dim=-2)
            v_bar = vp.mean(dim=-2)
            dk = kp - k_bar.unsqueeze(-2)
            dv = vp - v_bar.unsqueeze(-2)
            r_k_rad_t = _scaled_l2_norm(dk, dim=-1).amax(dim=-1)  # [B, H, N_p]

            s_bar_t = torch.matmul(qt_sc, k_bar.transpose(-1, -2))  # [B, H, T, N_p]
            delta_t = q_norm_t.unsqueeze(-1) * r_k_rad_t.unsqueeze(-2)  # [B, H, T, N_p]

            pg_pair_ok = pg_kv_fin.unsqueeze(-2) & torch.isfinite(s_bar_t.detach() + delta_t.detach())
            rem_active_ok = rem_mask_h & pg_pair_ok
            rem_ok = ((~rem_mask_h) | pg_pair_ok).all(dim=-1)  # [B, H, T]

            hi_rem = torch.where(
                rem_active_ok,
                s_bar_t.detach() + delta_t.detach(),
                torch.full_like(s_bar_t, float("-inf")),
            ).amax(dim=-1)
            m_shift = torch.maximum(m_vis, hi_rem).detach()
            query_ok = q_fin_tok & vis_ok & rem_ok & torch.isfinite(m_vis) & torch.isfinite(m_shift)
            m_shift_safe = torch.where(query_ok, m_shift, torch.zeros_like(m_shift))
            rem_active_ok = rem_active_ok & query_ok.unsqueeze(-1)

            scale_vis = torch.where(
                query_ok,
                torch.exp(torch.where(query_ok, m_vis - m_shift_safe, torch.zeros_like(m_vis))),
                torch.zeros_like(m_vis),
            )
            z_vis = scale_vis * z_vis_loc
            num_vis = scale_vis.unsqueeze(-1) * num_vis_loc

            s_bar_safe = torch.where(rem_active_ok, s_bar_t, torch.zeros_like(s_bar_t))
            delta_safe = torch.where(rem_active_ok, delta_t, torch.zeros_like(delta_t))
            e_hi_t = torch.where(
                rem_active_ok,
                torch.exp((s_bar_safe - m_shift_safe.unsqueeze(-1)) + delta_safe),
                torch.zeros_like(s_bar_t),
            )
            u_c_t = e_hi_t * 0.5 * (1.0 + torch.exp(-2.0 * delta_safe))
            two_d = 2.0 * delta_safe
            safe_two_d = torch.where(two_d > 1.0e-3, two_d, torch.ones_like(two_d))
            slope_ratio = torch.where(
                two_d > 1.0e-3,
                -torch.expm1(-safe_two_d) / safe_two_d,
                1.0 - delta_safe + (2.0 / 3.0) * (delta_safe * delta_safe),
            )
            b_c_t = e_hi_t * slope_ratio

            z_rem = float(page_sz) * u_c_t.sum(dim=-1)
            num_rem = torch.matmul(u_c_t, v_sum)  # [B, H, T, d_h]

            # Low-rank covariance contraction via two batched GEMMs (striped when T > 512 for linear memory!)
            if page_sz > 1 and rank_r > 0:
                bh = bsz * heads
                q_flat = qt_sc.reshape(bh, seqlen, d_h)
                q_cov_blk = seqlen if seqlen <= 512 else 256
                if rank_r >= min(d_h, page_sz - 1):
                    # Exact factors: dv^T @ (dk @ q_s) with ZERO SVD!
                    dk_flat = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                    dv_flat = dv.reshape(bh, n_rem_cap * page_sz, d_h)
                    if q_cov_blk >= seqlen:
                        q_dk = torch.bmm(q_flat, dk_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, page_sz)
                        w_q_dk = (b_c_t.unsqueeze(-1) * q_dk).reshape(bh, seqlen, n_rem_cap * page_sz)
                        cov_sum = torch.bmm(w_q_dk, dv_flat).reshape(bsz, heads, seqlen, d_h)
                    else:
                        cov_chunks: list[torch.Tensor] = []
                        for t0 in range(0, seqlen, q_cov_blk):
                            t1 = min(seqlen, t0 + q_cov_blk)
                            q_dk_c = torch.bmm(q_flat[:, t0:t1, :], dk_flat.transpose(-1, -2)).reshape(
                                bsz, heads, t1 - t0, n_rem_cap, page_sz
                            )
                            w_c = (b_c_t[:, :, t0:t1, :].unsqueeze(-1) * q_dk_c).reshape(bh, t1 - t0, n_rem_cap * page_sz)
                            cov_chunks.append(torch.bmm(w_c, dv_flat).reshape(bsz, heads, t1 - t0, d_h))
                        cov_sum = torch.cat(cov_chunks, dim=2)
                else:
                    # Genuinely truncated rank: unit-scaled thin-QR [P x P] SVD when P < d_h (4096x faster on d=256!)
                    with torch.no_grad():
                        dv_det = dv.detach()
                        dk_det = dk.detach()
                        s_dv = dv_det.abs().amax(dim=(-2, -1))  # [B, H, N_p]
                        s_dk = dk_det.abs().amax(dim=(-2, -1))
                        nz_ok = (
                            pg_kv_fin
                            & torch.isfinite(s_dv)
                            & torch.isfinite(s_dk)
                            & (s_dv > 0.0)
                            & (s_dk > 0.0)
                        )
                        s_dv_s = torch.where(nz_ok, s_dv, torch.ones_like(s_dv))
                        s_dk_s = torch.where(nz_ok, s_dk, torch.ones_like(s_dk))
                        dv_u = torch.where(
                            nz_ok[..., None, None], dv_det / s_dv_s[..., None, None], torch.zeros_like(dv_det)
                        )
                        dk_u = torch.where(
                            nz_ok[..., None, None], dk_det / s_dk_s[..., None, None], torch.zeros_like(dk_det)
                        )
                        if page_sz < d_h and d_h > 64:
                            q_v, r_v = torch.linalg.qr(dv_u.transpose(-1, -2), mode="reduced")
                            q_k, r_k = torch.linalg.qr(dk_u.transpose(-1, -2), mode="reduced")
                            m_sm = r_v @ r_k.transpose(-1, -2)
                            u_sm, s_sm, vh_sm = torch.linalg.svd(m_sm, full_matrices=False)
                            r_eff = min(rank_r, int(s_sm.size(-1)))
                            u_proj = (q_v @ u_sm[..., :, :r_eff]).detach()  # [B, H, N_p, d_h, r_eff]
                            b_fac = (u_proj * s_sm[..., :r_eff].unsqueeze(-2)).detach()
                            a_fac = (q_k @ vh_sm[..., :r_eff, :].transpose(-1, -2)).detach()
                        else:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            cov_fin = nz_ok & torch.isfinite(cov_u).all(dim=(-2, -1))
                            cov_u_s = torch.where(cov_fin[..., None, None], cov_u, torch.zeros_like(cov_u))
                            u_s, s_s, vh_s = torch.linalg.svd(cov_u_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_s.size(-1)))
                            u_proj = u_s[..., :, :r_eff].detach()
                            b_fac = (u_proj * s_s[..., :r_eff].unsqueeze(-2)).detach()
                            a_fac = vh_s[..., :r_eff, :].transpose(-1, -2).detach()
                    if need_kv_grad:
                        dk_flat = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                        dv_up = torch.matmul(dv, u_proj)  # [B, H, N_p, P, r_eff]
                        up_t_flat = u_proj.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        b_c_nz = b_c_t * nz_ok.to(dtype=b_c_t.dtype).unsqueeze(-2)
                        if q_cov_blk >= seqlen:
                            q_dk = torch.bmm(q_flat, dk_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, page_sz)
                            q_dk_b = b_c_nz.unsqueeze(-1) * q_dk
                            proj_r = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_b, dv_up)
                            cov_sum = torch.bmm(proj_r.reshape(bh, seqlen, n_rem_cap * r_eff), up_t_flat).reshape(
                                bsz, heads, seqlen, d_h
                            )
                        else:
                            cov_chunks = []
                            for t0 in range(0, seqlen, q_cov_blk):
                                t1 = min(seqlen, t0 + q_cov_blk)
                                q_dk_c = torch.bmm(q_flat[:, t0:t1, :], dk_flat.transpose(-1, -2)).reshape(
                                    bsz, heads, t1 - t0, n_rem_cap, page_sz
                                )
                                q_dk_bc = b_c_nz[:, :, t0:t1, :].unsqueeze(-1) * q_dk_c
                                proj_rc = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_bc, dv_up)
                                cov_chunks.append(
                                    torch.bmm(proj_rc.reshape(bh, t1 - t0, n_rem_cap * r_eff), up_t_flat).reshape(
                                        bsz, heads, t1 - t0, d_h
                                    )
                                )
                            cov_sum = torch.cat(cov_chunks, dim=2)
                    else:
                        a_t_flat = a_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        b_t_flat = b_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                        q_a = torch.bmm(q_flat, a_t_flat.transpose(-1, -2)).reshape(bsz, heads, seqlen, n_rem_cap, r_eff)
                        q_a_sk = q_a * (s_dk * nz_ok.to(dtype=s_dk.dtype)).unsqueeze(-2).unsqueeze(-1)
                        w_qa = ((b_c_t * s_dv.unsqueeze(-2)).unsqueeze(-1) * q_a_sk).reshape(
                            bh, seqlen, n_rem_cap * r_eff
                        )
                        cov_sum = torch.bmm(w_qa, b_t_flat).reshape(bsz, heads, seqlen, d_h)
                num_rem = num_rem + cov_sum

            z_hat = z_vis + z_rem
            z_safe = torch.where(query_ok, z_hat, torch.ones_like(z_hat))
            y_w = torch.where(
                query_ok.unsqueeze(-1),
                ((num_vis + num_rem) / z_safe.unsqueeze(-1)) * v_scale,
                torch.full_like(num_vis, float("nan")),
            )
            out_final = y_w.to(dtype=orig_dtype).permute(0, 2, 1, 3)
        return out_final, {"mode": "paged_secant"}

    def _compute_paged_secant(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
        *,
        need_cert: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Vectorized GPU local exact window + Lean §VI.4 symmetric-ball rank-`r` Secant Page Cache.

        100% vectorized batched GPU tensor operations with ZERO Python `(b, h, t, pg)` loops,
        ZERO `.cpu()` calls, and ZERO `.item()` / `.tolist()` host syncs inside `_compute_paged_secant`.
        Scalar summary fields in the returned `_LazyPagedSecantCert` dict stay on-device until
        explicitly inspected by a caller (e.g. transport certifier or `--self-test`).

        For each unopened remote page `c` with centroid score `m_c = k_bar_c^T q_s` and symmetric ball
        half-width `Delta_c = ||q_s||_2 * R_c`, uses common shift `M >= max(s_vis, s_open, m_c + Delta_c)` and:
          - `E_hi = exp((m_c + Delta_c) - M)`
          - `U_c  = E_hi * (1 + exp(-2*Delta_c)) / 2`          (`= exp(m_c - M) * cosh(Delta_c)`)
          - `b_c  = E_hi * (-expm1(-2*Delta_c)) / (2*Delta_c)` (`= exp(m_c - M) * sinh(Delta_c)/Delta_c`, limit `E_hi` at `0`)
          - `Z_U  = Z_vis + sum_open Z_c + sum_unopen W_c * U_c`
          - `N_U  = N_vis + sum_open N_c + sum_unopen (U_c * V_c + b_c * C_{c,r} q_s)`
          - `y_U  = N_U / Z_U` (unshifted accumulation; zero anchor cancellation!).
        """
        bsz, seqlen, heads, d_h = q.shape
        orig_dtype = q.dtype
        device = q.device
        if seqlen == 0:
            return torch.empty_like(v), {
                "mode": "paged_secant",
                "eps_r_max": 0.0,
                "eps_r": torch.empty((bsz, 0, heads), device=device, dtype=torch.float64),
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": 0.0,
                "all_certified": True,
                "tol_satisfied": True,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }

        # Ultra-fast FP32 training/eval path when caller discards cert dict (`return_trace=False`),
        # `page_open_tol is None`, and inputs are not FP64.
        if (not need_cert) and (self.page_open_tol is None) and (orig_dtype != torch.float64):
            return self._compute_paged_secant_fast_fp32(q, k, v, seg_ids)

        scale = 1.0 / math.sqrt(float(d_h))
        u64 = 1.1102230246251565e-16
        tiny64 = float(torch.finfo(torch.float64).tiny)
        sqrt_dh = math.sqrt(float(d_h))
        g_dh6 = _gamma_f64(d_h + 6)
        need_kv_grad = bool(k.requires_grad or v.requires_grad)
        page_sz = self.page_size
        win_sz = self.window_size
        rank_r = self.secant_rank
        bh = bsz * heads

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_raw_bh = q.permute(0, 2, 1, 3)  # [B, H, T, d_h]
            k_raw_bh = k.permute(0, 2, 1, 3)
            v_raw_bh = v.permute(0, 2, 1, 3)

            qd = q_raw_bh.to(dtype=torch.float64)
            kd = k_raw_bh.to(dtype=torch.float64)
            vd = v_raw_bh.to(dtype=torch.float64)

            # Clean copies zeroing nonfinite entries prevent 0.0 * inf = NaN cross-token matmul pollution
            # (both forward and backward, Round-3 B1!) while all bad tokens are strictly tracked by raw
            # pre-sanitization bit-masks and fail closed per query.
            qd_fin_el = torch.isfinite(qd.detach())
            kd_fin_el = torch.isfinite(kd.detach())
            vd_fin_el = torch.isfinite(vd.detach())
            qd_raw_sc_det = qd.detach() * scale
            qt_sc_fin_el = qd_fin_el & torch.isfinite(qd_raw_sc_det)
            qd_clean = torch.where(qt_sc_fin_el, qd, torch.zeros_like(qd))
            kd_clean = torch.where(kd_fin_el, kd, torch.zeros_like(kd))
            vd_clean = torch.where(vd_fin_el, vd, torch.zeros_like(vd))

            qt_sc = qd_clean * scale
            q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H, T]

            _, seg_start, doc_pos, _, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask = (
                self._paged_secant_partition(bsz, seqlen, seg_ids, device)
            )

            inf_t = torch.full((bsz, heads, seqlen), float("inf"), device=device, dtype=torch.float64)
            zeros_t = torch.zeros((bsz, heads, seqlen), device=device, dtype=torch.float64)
            neg_inf_0 = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
            inf_0 = torch.tensor(float("inf"), device=device, dtype=torch.float64)
            zero_0 = torch.zeros((), device=device, dtype=torch.float64)

            with torch.no_grad():
                # Flush-independent bit-pattern validation BEFORE float operations (B2!)
                q_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(q_raw_bh).any(dim=-1)  # [B, H, T]
                k_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(k_raw_bh).any(dim=-1)
                v_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(v_raw_bh).any(dim=-1)

                qd_det = qd.detach()
                kd_det = kd.detach()
                vd_det = vd.detach()
                kd_det_clean = kd_clean.detach()
                vd_det_clean = vd_clean.detach()
                qt_sc_det = qd_raw_sc_det
                qt_sc_det_clean = qt_sc.detach()

                k_tok_safe = _safe_normal_mask_f64(kd_det).all(dim=-1)  # [B, H, T]
                v_tok_safe = _safe_normal_mask_f64(vd_det).all(dim=-1)
                v_tok_norms = _scaled_l2_norm(vd_det_clean, dim=-1)  # [B, H, T]

                q_raw_safe = (~q_raw_bad_tok) & _safe_normal_mask_f64(qd_det).all(dim=-1)
                q_sc_safe = _safe_normal_mask_f64(qt_sc_det).all(dim=-1) & (
                    (qd_det == 0.0) == (qt_sc_det == 0.0)
                ).all(dim=-1)
                q_norm_det = q_norm_t.detach()
                q_norm_safe = q_raw_safe & q_sc_safe & _safe_normal_mask_f64(q_norm_det)
                q_norm_ub = torch.where(q_norm_safe, q_norm_det * (1.0 + 2.0 * g_dh6), inf_t)

                # Exact shift-invariant value-difference envelope ||v_j - v_t||_2 at ALL sizes (B2!):
                # Direct 5D tensor for small batches (<= 4M elements), and exact bounded-memory
                # striped local window + exact centroid-shifted remote page norm (<= 4M elements/stripe,
                # ZERO triangle looseness, ZERO cancellation because sum(dv) == 0!) for large workloads.
                exact_v_diff = (bsz * heads * seqlen * seqlen * d_h) <= 4_000_000
                v_diff_all: torch.Tensor | None = None
                v_pad_loc: torch.Tensor | None = None
                l_vis_max = min(seqlen, win_sz + page_sz - 1)
                if exact_v_diff:
                    v_diff_all = _scaled_l2_norm(
                        vd_det_clean.unsqueeze(-3) - vd_det_clean.unsqueeze(-2), dim=-1
                    )  # [B, H, T_q, T_k]
                else:
                    if l_vis_max > 1:
                        v_pad_loc = torch.cat(
                            (
                                torch.zeros((bsz, heads, l_vis_max - 1, d_h), device=device, dtype=torch.float64),
                                vd_det_clean,
                            ),
                            dim=2,
                        )
                    else:
                        v_pad_loc = vd_det_clean

            # 1. Local exact visible window `[rem_end[b, t], t]` (O(B*H*T*(W+P)) linear-memory stripes!)
            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            q_vd_blk = max(1, 4_000_000 // max(1, bsz * heads * l_vis_max * d_h))
            m_vis_chunks: list[torch.Tensor] = []
            z_vis_loc_chunks: list[torch.Tensor] = []
            num_vis_loc_chunks: list[torch.Tensor] = []
            l1_vis_loc_chunks: list[torch.Tensor] = []
            vis_fin_chunks: list[torch.Tensor] = []
            max_adot_vis_chunks: list[torch.Tensor] = []
            max_vn_vis_chunks: list[torch.Tensor] = []
            max_vd_vis_chunks: list[torch.Tensor] = []

            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q_len, K_len]

                s_sub = torch.matmul(qt_sc[:, :, t0:t1, :], kd_clean[:, :, k0:t1, :].transpose(-1, -2))
                with torch.no_grad():
                    s_sub_det = s_sub.detach()
                    s_vis_fin_sub = ((~vis_m) | torch.isfinite(s_sub_det)).all(dim=-1)
                    vis_bad_k = k_raw_bad_tok[:, :, k0:t1].unsqueeze(-2) | v_raw_bad_tok[:, :, k0:t1].unsqueeze(-2)
                    vis_raw_ok_sub = (~(vis_m & vis_bad_k)).all(dim=-1)
                    vis_safe_sub = (
                        (~vis_m) | (k_tok_safe[:, :, k0:t1].unsqueeze(-2) & v_tok_safe[:, :, k0:t1].unsqueeze(-2))
                    ).all(dim=-1)
                    vis_adots = torch.matmul(
                        qt_sc_det_clean[:, :, t0:t1, :].abs(), kd_det_clean[:, :, k0:t1, :].abs().transpose(-1, -2)
                    )
                    max_adot_sub = torch.where(vis_m, vis_adots, zero_0).amax(dim=-1)
                    max_vn_sub = torch.where(vis_m, v_tok_norms[:, :, k0:t1].unsqueeze(-2), zero_0).amax(dim=-1)
                    if exact_v_diff:
                        assert v_diff_all is not None
                        max_vd_sub = torch.where(vis_m, v_diff_all[:, :, t0:t1, k0:t1], zero_0).amax(dim=-1)
                    else:
                        assert v_pad_loc is not None
                        vd_parts: list[torch.Tensor] = []
                        offs_w = torch.arange(l_vis_max, device=device, dtype=torch.long).view(1, 1, l_vis_max)
                        for s0 in range(t0, t1, q_vd_blk):
                            s1 = min(t1, s0 + q_vd_blk)
                            q_s = s1 - s0
                            v_win_s = v_pad_loc[:, :, s0 : s1 + l_vis_max - 1, :].unfold(2, l_vis_max, 1).permute(
                                0, 1, 2, 4, 3
                            )  # [B, H, q_s, l_vis_max, d_h]
                            j_win_s = (
                                torch.arange(s0, s1, device=device, dtype=torch.long).view(1, q_s, 1)
                                - (l_vis_max - 1)
                                + offs_w
                            )
                            w_val_s = ((j_win_s >= rem_end[:, s0:s1].unsqueeze(-1)) & (j_win_s >= 0)).unsqueeze(1)
                            d_win_s = _scaled_l2_norm(
                                v_win_s - vd_det_clean[:, :, s0:s1, :].unsqueeze(-2), dim=-1
                            )
                            vd_parts.append(torch.where(w_val_s, d_win_s, zero_0).amax(dim=-1))
                        max_vd_sub = vd_parts[0] if len(vd_parts) == 1 else torch.cat(vd_parts, dim=2)
                    vis_fin_sub = (
                        q_norm_safe[:, :, t0:t1]
                        & vis_raw_ok_sub
                        & vis_safe_sub
                        & s_vis_fin_sub
                        & _safe_normal_mask_f64(max_adot_sub)
                        & _safe_normal_mask_f64(max_vn_sub)
                        & _safe_normal_mask_f64(max_vd_sub)
                    )
                    m_sub = torch.where(
                        vis_fin_sub,
                        torch.where(vis_m, s_sub_det, neg_inf_0).amax(dim=-1),
                        inf_0,
                    )
                m_sub_safe = torch.where(torch.isfinite(m_sub), m_sub, zero_0).detach()
                vis_eval_m = vis_m & vis_fin_sub.unsqueeze(-1) & torch.isfinite(m_sub).unsqueeze(-1)
                s_shift_safe = torch.where(vis_eval_m, s_sub - m_sub_safe.unsqueeze(-1), zero_0)
                w_loc = torch.where(vis_eval_m, torch.exp(s_shift_safe), zero_0)
                m_vis_chunks.append(m_sub)
                z_vis_loc_chunks.append(w_loc.sum(dim=-1))
                num_vis_loc_chunks.append(torch.matmul(w_loc, vd_clean[:, :, k0:t1, :]))
                with torch.no_grad():
                    l1_vis_loc_chunks.append((w_loc.detach() * v_tok_norms[:, :, k0:t1].unsqueeze(-2)).sum(dim=-1))
                    vis_fin_chunks.append(vis_fin_sub)
                    max_adot_vis_chunks.append(max_adot_sub)
                    max_vn_vis_chunks.append(max_vn_sub)
                    max_vd_vis_chunks.append(max_vd_sub)

            if len(m_vis_chunks) == 1:
                m_vis = m_vis_chunks[0]
                z_vis_loc = z_vis_loc_chunks[0]
                num_vis_loc = num_vis_loc_chunks[0]
                l1_vis_loc = l1_vis_loc_chunks[0]
                vis_finite = vis_fin_chunks[0]
                max_abs_dot_vis = max_adot_vis_chunks[0]
                max_v_norm_vis = max_vn_vis_chunks[0]
                max_v_diff_vis = max_vd_vis_chunks[0]
            else:
                m_vis = torch.cat(m_vis_chunks, dim=2)
                z_vis_loc = torch.cat(z_vis_loc_chunks, dim=2)
                num_vis_loc = torch.cat(num_vis_loc_chunks, dim=2)
                l1_vis_loc = torch.cat(l1_vis_loc_chunks, dim=2)
                vis_finite = torch.cat(vis_fin_chunks, dim=2)
                max_abs_dot_vis = torch.cat(max_adot_vis_chunks, dim=2)
                max_v_norm_vis = torch.cat(max_vn_vis_chunks, dim=2)
                max_v_diff_vis = torch.cat(max_vd_vis_chunks, dim=2)

            # Number of causal same-doc tokens for query (b, t) = doc_pos[b, t] + 1 (exact partition!)
            n_ops_t = (doc_pos + 1 + d_h + 24).unsqueeze(1).expand(bsz, heads, seqlen)
            g_den_t = 2.0 * _gamma_f64_tensor(n_ops_t + 8)
            g_num_t = 2.0 * _gamma_f64_tensor(n_ops_t + d_h + 12)
            n_ops_tiny_term = n_ops_t.to(dtype=torch.float64) * tiny64 * sqrt_dh

            def _finalize_eps_and_out(
                *,
                y_hat_d: torch.Tensor,
                z_hat: torch.Tensor,
                n_acc_l1: torch.Tensor,
                shift_ok: torch.Tensor,
                step_finite: torch.Tensor,
                mv_shift_ub: torch.Tensor,
                eps_score: torch.Tensor,
                e_sec_tot: torch.Tensor,
                e_q_eta_sec_tot: torch.Tensor,
                cent_leak_num: torch.Tensor,
                cent_leak_den: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """Compute certified `orig_dtype` output and exact `(eps_r, eps_alg, eps_fp)` grids (ZERO `.item()`)."""
                nan_y = torch.full_like(y_hat_d, float("nan"))
                y_hat_masked = torch.where(shift_ok.unsqueeze(-1), y_hat_d, nan_y)
                y_row_out = y_hat_masked if orig_dtype == torch.float64 else y_hat_masked.to(dtype=orig_dtype)
                with torch.no_grad():
                    z_hat_det = z_hat.detach()
                    z_lb = torch.where(
                        torch.isfinite(z_hat_det) & torch.isfinite(g_den_t),
                        z_hat_det * (1.0 - g_den_t),
                        zeros_t,
                    )
                    y_hat_det = y_hat_masked.detach()
                    y_hat_norm = _scaled_l2_norm(y_hat_det, dim=-1)
                    y_hat_finite = (
                        shift_ok
                        & step_finite
                        & torch.isfinite(z_hat_det)
                        & torch.isfinite(y_hat_det).all(dim=-1)
                        & _safe_normal_mask_f64(y_hat_norm)
                        & _safe_normal_mask_f64(n_acc_l1)
                        & (z_lb > 1.0e-200)
                    )
                    z_lb_safe = torch.where(y_hat_finite, z_lb, torch.ones_like(z_lb))
                    alg_ok = (
                        y_hat_finite
                        & torch.isfinite(mv_shift_ub)
                        & torch.isfinite(e_sec_tot)
                        & torch.isfinite(e_q_eta_sec_tot)
                        & torch.isfinite(cent_leak_num)
                        & torch.isfinite(cent_leak_den)
                    )
                    eps_alg_cand = (
                        2.0 * mv_shift_ub * e_sec_tot
                        + e_q_eta_sec_tot
                        + cent_leak_num
                        + mv_shift_ub * cent_leak_den
                    ) / z_lb_safe
                    eps_alg = torch.where(alg_ok & torch.isfinite(eps_alg_cand), eps_alg_cand, inf_t)

                    fp_pre_ok = y_hat_finite & torch.isfinite(g_num_t) & torch.isfinite(eps_score)
                    eps_fp64_cand = (
                        (g_num_t * n_acc_l1 + y_hat_norm * g_den_t * z_hat_det) / z_lb_safe
                        + 4.0 * u64 * sqrt_dh * y_hat_norm
                        + n_ops_tiny_term
                    )
                    eps_fp64 = torch.where(fp_pre_ok & torch.isfinite(eps_fp64_cand), eps_fp64_cand, inf_t)

                    if orig_dtype != torch.float64:
                        dest_tiny = float(torch.finfo(orig_dtype).tiny)
                        if orig_dtype in (torch.float32, torch.bfloat16):
                            dest_sub = ((y_hat_det != 0.0) & (y_hat_det.abs() < dest_tiny)).any(dim=-1)
                        else:
                            dest_sub = torch.zeros_like(y_hat_finite)
                        y_out_det = y_row_out.detach()
                        cast_bad = (
                            _ieee_subnormal_or_nonfinite_mask(y_hat_det).any(dim=-1)
                            | _ieee_subnormal_or_nonfinite_mask(y_out_det).any(dim=-1)
                            | dest_sub
                            | (~torch.isfinite(y_out_det).all(dim=-1))
                        )
                        y_cast_d = torch.where(
                            (~cast_bad).unsqueeze(-1), y_out_det.to(dtype=torch.float64), torch.zeros_like(y_hat_det)
                        )
                        y_hat_d_ok = torch.where((~cast_bad).unsqueeze(-1), y_hat_det, torch.zeros_like(y_hat_det))
                        cast_diff = _scaled_l2_norm(y_cast_d - y_hat_d_ok, dim=-1)
                        y_cast_norm = _scaled_l2_norm(y_cast_d, dim=-1)
                        eps_cast_cand = cast_diff * (1.0 + 2.0 * g_dh6) + 2.0 * u64 * sqrt_dh * (
                            y_hat_norm + y_cast_norm
                        )
                        eps_cast = torch.where((~cast_bad) & torch.isfinite(eps_cast_cand), eps_cast_cand, inf_t)
                    else:
                        eps_cast = zeros_t

                    fp_ok = fp_pre_ok & torch.isfinite(eps_fp64) & torch.isfinite(eps_cast)
                    eps_fp_cand = (eps_score + eps_fp64 + eps_cast) * (1.0 + 8.0 * u64)
                    eps_fp = torch.where(fp_ok & torch.isfinite(eps_fp_cand), eps_fp_cand, inf_t)

                    tot_ok = torch.isfinite(eps_alg) & torch.isfinite(eps_fp)
                    eps_r_cand = (eps_alg + eps_fp) * (1.0 + 8.0 * u64)
                    eps_r = torch.where(tot_ok & torch.isfinite(eps_r_cand), eps_r_cand, inf_t)

                return y_row_out, eps_r, eps_alg, eps_fp

            # Fast completion when there are ZERO remote-capable pages in the entire sequence
            if n_rem_cap == 0:
                with torch.no_grad():
                    mv_ok = _safe_normal_mask_f64(max_v_norm_vis) & _safe_normal_mask_f64(max_v_diff_vis)
                    mv_shift_ub = torch.where(
                        vis_finite & mv_ok,
                        torch.minimum(max_v_norm_vis, max_v_diff_vis) * (1.0 + 2.0 * g_dh6),
                        inf_t,
                    )
                    delta_s_tot = torch.where(
                        vis_finite & _safe_normal_mask_f64(max_abs_dot_vis),
                        2.0 * g_dh6 * max_abs_dot_vis,
                        inf_t,
                    )
                    eps_score = torch.where(
                        torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_tot),
                        2.0 * mv_shift_ub * torch.tanh(delta_s_tot.clamp(max=100.0) * 0.5),
                        inf_t,
                    )
                    shift_ok = vis_finite & torch.isfinite(m_vis)
                z_safe = torch.where(shift_ok, z_vis_loc, torch.ones_like(z_vis_loc))
                y_hat_d = num_vis_loc / z_safe.unsqueeze(-1)
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh = _finalize_eps_and_out(
                    y_hat_d=y_hat_d,
                    z_hat=z_vis_loc,
                    n_acc_l1=l1_vis_loc,
                    shift_ok=shift_ok,
                    step_finite=vis_finite,
                    mv_shift_ub=mv_shift_ub,
                    eps_score=eps_score,
                    e_sec_tot=zeros_t,
                    e_q_eta_sec_tot=zeros_t,
                    cent_leak_num=zeros_t,
                    cent_leak_den=zeros_t,
                )
                out_final = y_row_out.permute(0, 2, 1, 3)
                eps_r_grid = eps_r_bh.permute(0, 2, 1)
                with torch.no_grad():
                    out_bad = (~torch.isfinite(out_final.detach())).any() | _ieee_subnormal_or_nonfinite_mask(
                        out_final
                    ).any()
                    eps_r_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_r_grid))
                    eps_alg_max_t = _nan_to_inf_max_f64(eps_alg_bh)
                    eps_fp_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_fp_bh))
                    all_cert_t = (~out_bad) & torch.isfinite(eps_r_grid).all()
                    tol_ok_t = all_cert_t if self.page_open_tol is None else (all_cert_t & (eps_r_max_t <= float(self.page_open_tol)))
                    zero_i = torch.zeros((), device=device, dtype=torch.int64)
                return out_final, _LazyPagedSecantCert(
                    eps_r=eps_r_grid,
                    eps_r_max_t=eps_r_max_t,
                    eps_alg_max_t=eps_alg_max_t,
                    eps_fp_max_t=eps_fp_max_t,
                    all_cert_t=all_cert_t,
                    tol_ok_t=tol_ok_t,
                    opened_pages_t=zero_i,
                    total_remote_pages_t=zero_i,
                )

            # 2. Vectorized Remote Page Summaries & Validated Covariance Residuals (ZERO Python loops!)
            assert page_valid is not None and page_tok_idx is not None and rem_mask is not None
            rem_mask_h = rem_mask.unsqueeze(1).expand(bsz, heads, seqlen, n_rem_cap)  # [B, H, T, N_p]
            idx_gather = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz, 1).expand(
                bsz, heads, n_rem_cap * page_sz, d_h
            )
            kp = kd_clean.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)
            vp = vd_clean.gather(2, idx_gather).reshape(bsz, heads, n_rem_cap, page_sz, d_h)

            k_bar = kp.mean(dim=-2)  # [B, H, N_p, d_h]
            v_sum = vp.sum(dim=-2)
            v_bar = vp.mean(dim=-2)
            dk = kp - k_bar.unsqueeze(-2)  # [B, H, N_p, P, d_h]
            dv = vp - v_bar.unsqueeze(-2)
            r_k_rad_t = _scaled_l2_norm(dk, dim=-1).amax(dim=-1)  # [B, H, N_p]

            inf_pg = torch.full((bsz, heads, n_rem_cap), float("inf"), device=device, dtype=torch.float64)
            zeros_pg = torch.zeros((bsz, heads, n_rem_cap), device=device, dtype=torch.float64)
            g_m4 = _gamma_f64(page_sz + 4)
            g_m8 = _gamma_f64(page_sz + 8)
            g_dh8 = _gamma_f64(d_h + 8)

            with torch.no_grad():
                tok_idx_bh = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz).expand(
                    bsz, heads, n_rem_cap * page_sz
                )
                k_pg_raw_bad = k_raw_bad_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).any(dim=-1)
                v_pg_raw_bad = v_raw_bad_tok.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).any(dim=-1)
                kp_orig_safe = k_tok_safe.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)
                vp_orig_safe = v_tok_safe.gather(2, tok_idx_bh).reshape(bsz, heads, n_rem_cap, page_sz).all(dim=-1)

                kp_det = kp.detach()
                vp_det = vp.detach()
                dk_det = dk.detach()
                dv_det = dv.detach()
                pg_finite = (
                    page_valid.unsqueeze(1)
                    & (~k_pg_raw_bad)
                    & (~v_pg_raw_bad)
                    & kp_orig_safe
                    & vp_orig_safe
                    & _safe_normal_mask_f64(k_bar.detach()).all(dim=-1)
                    & _safe_normal_mask_f64(v_sum.detach()).all(dim=-1)
                    & _safe_normal_mask_f64(dk_det).all(dim=(-2, -1))
                    & _safe_normal_mask_f64(dv_det).all(dim=(-2, -1))
                    & torch.isfinite(r_k_rad_t.detach())
                )
                k_abs_max = torch.where(pg_finite.unsqueeze(-1), kp_det.abs().amax(dim=-2), inf_0)  # [B, H, N_p, d_h]
                k_abs_max_clean = torch.where(pg_finite.unsqueeze(-1), kp_det.abs().amax(dim=-2), zero_0)
                k_abs_max_norm = torch.where(pg_finite, _scaled_l2_norm(k_abs_max_clean, dim=-1), inf_pg)
                r_k_raw = torch.where(pg_finite, r_k_rad_t.detach(), inf_pg)
                pg_finite = pg_finite & _safe_normal_mask_f64(r_k_raw) & _safe_normal_mask_f64(k_abs_max_norm)

                if page_sz <= 1:
                    r_k_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    cent_res_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                else:
                    r_k_ub_c = r_k_raw * (1.0 + 2.0 * g_dh6) + 2.0 * g_dh6 * k_abs_max_norm
                    cent_sum_err = _scaled_l2_norm(dk_det.sum(dim=-2), dim=-1)
                    max_k_norm = _scaled_l2_norm(kp_det, dim=-1).amax(dim=-1)
                    k_bar_norm = _scaled_l2_norm(k_bar.detach(), dim=-1)
                    cent_res_c = cent_sum_err + float(page_sz) * 2.0 * g_m4 * (max_k_norm + k_bar_norm)
                    pg_finite = (
                        pg_finite
                        & _safe_normal_mask_f64(r_k_ub_c)
                        & _safe_normal_mask_f64(max_k_norm)
                        & _safe_normal_mask_f64(cent_res_c)
                    )
                    r_k_ub = torch.where(pg_finite, r_k_ub_c, inf_pg)
                    cent_res_ub = torch.where(pg_finite, cent_res_c, inf_pg)

                v_norms_p = torch.where(
                    pg_finite.unsqueeze(-1), _scaled_l2_norm(vp_det, dim=-1), inf_0
                )  # [B, H, N_p, P]
                v_norms_p_clean = torch.where(pg_finite.unsqueeze(-1), _scaled_l2_norm(vp_det, dim=-1), zero_0)
                v_norm_max = torch.where(pg_finite, v_norms_p_clean.amax(dim=-1), inf_pg)
                v_norm_sum = torch.where(pg_finite, v_norms_p_clean.sum(dim=-1), inf_pg)
                s_dv = torch.where(pg_finite, dv_det.abs().amax(dim=(-2, -1)), inf_pg)
                s_dk = torch.where(pg_finite, dk_det.abs().amax(dim=(-2, -1)), inf_pg)
                pg_finite = (
                    pg_finite
                    & _safe_normal_mask_f64(v_norm_max)
                    & _safe_normal_mask_f64(v_norm_sum)
                    & _safe_normal_mask_f64(s_dv)
                    & _safe_normal_mask_f64(s_dk)
                )
                r_k_ub = torch.where(pg_finite, r_k_ub, inf_pg)
                cent_res_ub = torch.where(pg_finite, cent_res_ub, inf_pg)
                v_norm_max = torch.where(pg_finite, v_norm_max, inf_pg)
                v_norm_sum = torch.where(pg_finite, v_norm_sum, inf_pg)
                s_dv = torch.where(pg_finite, s_dv, inf_pg)
                s_dk = torch.where(pg_finite, s_dk, inf_pg)

                # Unit-scaled low-rank covariance factorization (ZERO SVD for rank=0 or full rank!)
                u_proj: torch.Tensor | None = None
                b_fac: torch.Tensor | None = None
                a_fac: torch.Tensor | None = None
                r_eff = 0
                if page_sz <= 1:
                    cov_kind = "zero"
                    eta_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    cov_l1_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    nz_cov = torch.zeros_like(pg_finite)
                else:
                    nz_cov = pg_finite & (s_dv > 0.0) & (s_dk > 0.0)
                    s_dv_s = torch.where(nz_cov, s_dv, torch.ones_like(s_dv))
                    s_dk_s = torch.where(nz_cov, s_dk, torch.ones_like(s_dk))
                    dv_u = torch.where(
                        nz_cov[..., None, None], dv_det / s_dv_s[..., None, None], torch.zeros_like(dv_det)
                    )
                    dk_u = torch.where(
                        nz_cov[..., None, None], dk_det / s_dk_s[..., None, None], torch.zeros_like(dk_det)
                    )
                    dv_dk_l1_u = (_scaled_l2_norm(dv_u, dim=-1) * _scaled_l2_norm(dk_u, dim=-1)).sum(dim=-1)

                    if rank_r == 0:
                        cov_kind = "zero"
                        if d_h <= 64 or page_sz >= d_h:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            spec_u_ub = _batched_validated_spectral_ub_f64(cov_u)
                        else:
                            # O(P^2) Gram Frobenius bound (ZERO [d_h, d_h] alloc, ZERO SVD!)
                            g_v = dv_u @ dv_u.transpose(-1, -2)
                            g_k = dk_u @ dk_u.transpose(-1, -2)
                            g_v_abs = dv_u.abs() @ dv_u.abs().transpose(-1, -2)
                            g_k_abs = dk_u.abs() @ dk_u.abs().transpose(-1, -2)
                            tr_val = (g_v * g_k).sum(dim=(-2, -1)).clamp_min(0.0)
                            tr_err = 4.0 * _gamma_f64(d_h + page_sz * page_sz + 16) * (g_v_abs * g_k_abs).sum(
                                dim=(-2, -1)
                            )
                            frob_g = torch.sqrt(tr_val + tr_err) * (1.0 + 2.0 * _gamma_f64(page_sz * page_sz + 8))
                            spec_u_ub = torch.minimum(frob_g, dv_dk_l1_u)
                            spec_u_ub = torch.where(
                                _safe_normal_mask_f64(spec_u_ub), spec_u_ub, inf_pg
                            )
                        eta_nz = torch.where(
                            torch.isfinite(spec_u_ub), spec_u_ub + 2.0 * g_m8 * dv_dk_l1_u, inf_pg
                        )
                        eta_u_ub = torch.where(pg_finite, torch.where(nz_cov, eta_nz, zeros_pg), inf_pg)
                        cov_l1_u_ub = torch.where(pg_finite, zeros_pg, inf_pg)
                    elif rank_r >= min(d_h, page_sz - 1):
                        cov_kind = "exact_factors"
                        eta_u_ub = torch.where(
                            pg_finite, torch.where(nz_cov, 2.0 * g_m8 * dv_dk_l1_u, zeros_pg), inf_pg
                        )
                        cov_l1_u_ub = torch.where(
                            pg_finite, torch.where(nz_cov, dv_dk_l1_u, zeros_pg), inf_pg
                        )
                    else:
                        cov_kind = "svd_proj" if need_kv_grad else "svd_factors"
                        if page_sz < d_h and d_h > 64:
                            # Thin-QR [P x P] SVD: 4096x faster on d_h=256, P=16 with exact validated residual!
                            q_v, r_v = torch.linalg.qr(dv_u.transpose(-1, -2), mode="reduced")
                            q_k, r_k = torch.linalg.qr(dk_u.transpose(-1, -2), mode="reduced")
                            m_sm = r_v @ r_k.transpose(-1, -2)
                            sm_fin = (
                                nz_cov
                                & torch.isfinite(q_v).all(dim=(-2, -1))
                                & torch.isfinite(r_v).all(dim=(-2, -1))
                                & torch.isfinite(q_k).all(dim=(-2, -1))
                                & torch.isfinite(r_k).all(dim=(-2, -1))
                                & torch.isfinite(m_sm).all(dim=(-2, -1))
                            )
                            m_sm_s = torch.where(sm_fin[..., None, None], m_sm, torch.zeros_like(m_sm))
                            u_sm, s_sm, vh_sm = torch.linalg.svd(m_sm_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_sm.size(-1)))
                            u_r_sm = u_sm[..., :, :r_eff]
                            s_r = s_sm[..., :r_eff]
                            vh_r_sm = vh_sm[..., :r_eff, :]
                            u_proj = (q_v @ u_r_sm).detach()  # [B, H, N_p, d_h, r_eff]
                            b_fac = (u_proj * s_r.unsqueeze(-2)).detach()
                            a_fac = (q_k @ vh_r_sm.transpose(-1, -2)).detach()

                            eye_p = torch.eye(page_sz, device=device, dtype=torch.float64)
                            qv_n = torch.sqrt(
                                1.0 + _batched_validated_spectral_ub_f64(q_v.transpose(-1, -2) @ q_v - eye_p)
                            ) * (1.0 + 4.0 * u64)
                            qk_n = torch.sqrt(
                                1.0 + _batched_validated_spectral_ub_f64(q_k.transpose(-1, -2) @ q_k - eye_p)
                            ) * (1.0 + 4.0 * u64)
                            g_dp10 = _gamma_f64(d_h * page_sz + 10)
                            g_pp10 = _gamma_f64(page_sz * page_sz + 10)
                            ev_res = _scaled_l2_norm(
                                (dv_u.transpose(-1, -2) - q_v @ r_v).reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            ek_res = _scaled_l2_norm(
                                (dk_u.transpose(-1, -2) - q_k @ r_k).reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            dk_frob = _scaled_l2_norm(
                                dk_u.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_dp10)
                            rv_frob = _scaled_l2_norm(
                                r_v.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                            ) * (1.0 + 2.0 * g_pp10)
                            qr_fact_err = ev_res * dk_frob + qv_n * rv_frob * ek_res
                            g_p6 = _gamma_f64(page_sz + 6)
                            if need_kv_grad:
                                e_sm = m_sm_s - u_r_sm @ (u_r_sm.transpose(-1, -2) @ m_sm_s)
                                spec_sm = _batched_validated_spectral_ub_f64(e_sm)
                                eye_r = torch.eye(r_eff, device=device, dtype=torch.float64)
                                up_n = torch.sqrt(
                                    1.0 + _batched_validated_spectral_ub_f64(u_proj.transpose(-1, -2) @ u_proj - eye_r)
                                ) * (1.0 + 4.0 * u64)
                                proj_mm = _batched_validated_spectral_ub_f64(
                                    u_proj.transpose(-1, -2) @ q_v - u_r_sm.transpose(-1, -2)
                                )
                                ms_frob = _scaled_l2_norm(
                                    m_sm_s.reshape(bsz, heads, n_rem_cap, -1), dim=-1
                                ) * (1.0 + 2.0 * g_pp10)
                                spec_u_ub = (
                                    qv_n * qk_n * spec_sm
                                    + (1.0 + up_n * up_n) * qr_fact_err
                                    + (up_n * proj_mm + 2.0 * g_p6 * math.sqrt(float(page_sz * r_eff)) * qv_n)
                                    * ms_frob
                                    * qk_n
                                ) * (1.0 + 8.0 * u64)
                                cov_l1_cand = (1.0 + float(r_eff)) * dv_dk_l1_u
                            else:
                                e_sm = m_sm_s - (u_r_sm * s_r.unsqueeze(-2)) @ vh_r_sm
                                spec_sm = _batched_validated_spectral_ub_f64(e_sm)
                                s_max_r = s_r.amax(dim=-1)
                                fac_rnd = 4.0 * g_p6 * math.sqrt(float(page_sz * r_eff)) * qv_n * qk_n * s_max_r
                                spec_u_ub = (qv_n * qk_n * spec_sm + qr_fact_err + fac_rnd) * (1.0 + 8.0 * u64)
                                cov_l1_cand = (
                                    _scaled_l2_norm(b_fac, dim=-2) * _scaled_l2_norm(a_fac, dim=-2)
                                ).sum(dim=-1)
                            svd_ok = sm_fin & torch.isfinite(spec_u_ub) & _safe_normal_mask_f64(cov_l1_cand)
                        else:
                            cov_u = dv_u.transpose(-1, -2) @ dk_u
                            cov_fin = nz_cov & torch.isfinite(cov_u).all(dim=(-2, -1))
                            cov_u_s = torch.where(cov_fin[..., None, None], cov_u, torch.zeros_like(cov_u))
                            u_s, s_s_u, vh_s = torch.linalg.svd(cov_u_s, full_matrices=False)
                            r_eff = min(rank_r, int(s_s_u.size(-1)))
                            if need_kv_grad:
                                u_proj = u_s[..., :, :r_eff].detach()  # [B, H, N_p, d_h, r_eff]
                                e_mat_u = cov_u_s - u_proj @ (u_proj.transpose(-1, -2) @ cov_u_s)
                                cov_l1_cand = (1.0 + float(r_eff)) * dv_dk_l1_u
                            else:
                                b_fac = (u_s[..., :, :r_eff] * s_s_u[..., :r_eff].unsqueeze(-2)).detach()
                                a_fac = vh_s[..., :r_eff, :].transpose(-1, -2).detach()
                                e_mat_u = cov_u_s - b_fac @ a_fac.transpose(-1, -2)
                                cov_l1_cand = (
                                    _scaled_l2_norm(b_fac, dim=-2) * _scaled_l2_norm(a_fac, dim=-2)
                                ).sum(dim=-1)
                            spec_u_ub = _batched_validated_spectral_ub_f64(e_mat_u)
                            svd_ok = cov_fin & torch.isfinite(spec_u_ub) & _safe_normal_mask_f64(cov_l1_cand)

                        eta_nz = torch.where(
                            svd_ok,
                            spec_u_ub + 2.0 * g_m8 * dv_dk_l1_u + 2.0 * g_dh8 * cov_l1_cand,
                            inf_pg,
                        )
                        cov_l1_nz = torch.where(svd_ok, cov_l1_cand, inf_pg)
                        eta_u_ub = torch.where(pg_finite, torch.where(nz_cov, eta_nz, zeros_pg), inf_pg)
                        cov_l1_u_ub = torch.where(pg_finite, torch.where(nz_cov, cov_l1_nz, zeros_pg), inf_pg)

            # 3. Vectorized Per-(Query, Remote-Page) Scores, Radii & Sound Bounds `[B, H, T, N_p]`
            s_bar_t = torch.matmul(qt_sc, k_bar.transpose(-1, -2))  # [B, H, T, N_p]
            delta_t = q_norm_t.unsqueeze(-1) * r_k_rad_t.unsqueeze(-2)  # [B, H, T, N_p]

            inf_p = torch.full((bsz, heads, seqlen, n_rem_cap), float("inf"), device=device, dtype=torch.float64)
            zeros_p = torch.zeros((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.float64)
            ones_p = torch.ones((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.float64)

            with torch.no_grad():
                s_bar_f = s_bar_t.detach()
                delta_f = delta_t.detach()
                q_u = q_norm_ub.unsqueeze(-1)  # [B, H, T, 1]
                r_u = r_k_ub.unsqueeze(-2)  # [B, H, 1, N_p]
                zero_d = (q_u == 0.0) | (r_u == 0.0)
                both_fin_d = torch.isfinite(q_u) & torch.isfinite(r_u)
                delta_prod = q_u * r_u * (1.0 + 4.0 * u64)
                delta_ub = torch.where(
                    zero_d,
                    torch.where(both_fin_d, zeros_p, inf_p),
                    torch.where((delta_prod > 0.0) & _safe_normal_mask_f64(delta_prod), delta_prod, inf_p),
                )

                sdv_b = s_dv.unsqueeze(-2)  # [B, H, 1, N_p]
                sdk_b = s_dk.unsqueeze(-2)
                zero_sv = (sdv_b == 0.0) | (sdk_b == 0.0) | (q_u == 0.0)
                fin_sv = torch.isfinite(sdv_b) & torch.isfinite(sdk_b) & torch.isfinite(q_u)
                sk_q = sdk_b * q_u
                sk_q_ok = (sk_q > 0.0) & _safe_normal_mask_f64(sk_q)
                sv_cand = sdv_b * torch.where(sk_q_ok, sk_q, zeros_p)
                sv_ok = sk_q_ok & (sv_cand > 0.0) & _safe_normal_mask_f64(sv_cand)
                sv_sk_q = torch.where(
                    zero_sv,
                    torch.where(fin_sv, zeros_p, inf_p),
                    torch.where(sv_ok, sv_cand, inf_p),
                )

                hi_val = s_bar_f + delta_f
                pg_fin_b = pg_finite.unsqueeze(-2)  # [B, H, 1, N_p]
                pg_raw_ok = pg_fin_b & torch.isfinite(hi_val)

                pg_abs_dot_raw = torch.matmul(qt_sc_det_clean.abs(), k_abs_max_clean.transpose(-1, -2))
                pg_abs_dot = torch.where(pg_raw_ok, pg_abs_dot_raw, inf_p)

                if exact_v_diff:
                    assert v_diff_all is not None
                    # Gather [B, H, T, N_p * P] from v_diff_all [B, H, T, T] -> max over P!
                    g_vd_idx = page_tok_idx.reshape(bsz, 1, 1, n_rem_cap * page_sz).expand(
                        bsz, heads, seqlen, n_rem_cap * page_sz
                    )
                    mv_diff_c_raw = v_diff_all.gather(3, g_vd_idx).reshape(
                        bsz, heads, seqlen, n_rem_cap, page_sz
                    ).amax(dim=-1)
                else:
                    # Exact bounded-memory centroid-shifted remote value-difference norm (B2!):
                    # Because sum_{j in p} (v_j - v_bar_p) == 0, max_j ||(v_j - v_bar_p) - (v_t - v_bar_p)||^2
                    # is guaranteed >= (1/P) * (max_j ||dv_j||^2 + ||v_t - v_bar_p||^2), so ZERO cancellation,
                    # ZERO overflow/underflow via s_ab scaling, and bounded <= 4M-element stripes!
                    v_bar_det = v_bar.detach()  # [B, H, N_p, d_h]
                    s_dv_cl = torch.where(pg_finite, dv_det.abs().amax(dim=(-2, -1)), zero_0)  # [B, H, N_p]
                    s_dv_pos = (s_dv_cl > 0.0) & torch.isfinite(s_dv_cl)
                    s_dv_safe = torch.where(s_dv_pos, s_dv_cl, torch.ones_like(s_dv_cl))
                    dv_u_p = torch.where(
                        s_dv_pos[..., None, None], dv_det / s_dv_safe[..., None, None], zero_0
                    )  # [B, H, N_p, P, d_h]
                    dv_u_sq = (dv_u_p * dv_u_p).sum(dim=-1)  # [B, H, N_p, P]
                    q_rem_blk = max(1, 4_000_000 // max(1, bsz * heads * n_rem_cap * d_h))
                    mv_rem_parts: list[torch.Tensor] = []
                    for s0 in range(0, seqlen, q_rem_blk):
                        s1 = min(seqlen, s0 + q_rem_blk)
                        b_sub = vd_det_clean[:, :, s0:s1, :].unsqueeze(-2) - v_bar_det.unsqueeze(-3)  # [B, H, q_s, N_p, d_h]
                        b_abs_max = b_sub.abs().amax(dim=-1)  # [B, H, q_s, N_p]
                        s_ab = torch.maximum(b_abs_max, s_dv_cl.unsqueeze(-2))
                        s_ab_pos = (s_ab > 0.0) & torch.isfinite(s_ab)
                        s_ab_safe = torch.where(s_ab_pos, s_ab, torch.ones_like(s_ab))
                        b_u = torch.where(s_ab_pos.unsqueeze(-1), b_sub / s_ab_safe.unsqueeze(-1), zero_0)
                        b_u_sq = (b_u * b_u).sum(dim=-1)  # [B, H, q_s, N_p]
                        r_dv = torch.where(s_ab_pos, s_dv_cl.unsqueeze(-2) / s_ab_safe, zero_0)  # in [0, 1]
                        a_u_sq = (r_dv * r_dv).unsqueeze(-1) * dv_u_sq.unsqueeze(-3)  # [B, H, q_s, N_p, P]
                        ba_dot = r_dv.unsqueeze(-1) * torch.einsum("bhqnd,bhnpd->bhqnp", b_u, dv_u_p)
                        d_sq = (b_u_sq.unsqueeze(-1) + a_u_sq - 2.0 * ba_dot).clamp_min(0.0)
                        mv_rem_parts.append(
                            torch.where(s_ab_pos, s_ab_safe * torch.sqrt(d_sq.amax(dim=-1)), zero_0)
                        )
                    mv_diff_c_raw = mv_rem_parts[0] if len(mv_rem_parts) == 1 else torch.cat(mv_rem_parts, dim=2)
                mv_diff_c = torch.where(pg_raw_ok, mv_diff_c_raw, inf_p)

                pg_dot_v_ok = pg_raw_ok & _safe_normal_mask_f64(pg_abs_dot) & _safe_normal_mask_f64(mv_diff_c)
                pg_ok = (
                    pg_dot_v_ok
                    & _safe_normal_mask_f64(s_bar_f)
                    & _safe_normal_mask_f64(delta_f)
                    & _safe_normal_mask_f64(delta_ub)
                    & _safe_normal_mask_f64(sv_sk_q)
                    & _safe_normal_mask_f64(hi_val)
                )

                all_pages_finite = vis_finite & ((~rem_mask_h) | pg_dot_v_ok).all(dim=-1)
                max_abs_dot_rem = torch.where(rem_mask_h, pg_abs_dot, zeros_p).amax(dim=-1)
                max_abs_dot_all = torch.where(
                    all_pages_finite, torch.maximum(max_abs_dot_vis, max_abs_dot_rem), inf_t
                )
                max_cent_dot_err = torch.where(
                    all_pages_finite,
                    (2.0 * g_m4 * torch.where(rem_mask_h, pg_abs_dot, zeros_p)).amax(dim=-1),
                    inf_t,
                )
                max_v_norm_rem = torch.where(rem_mask_h, v_norm_max.unsqueeze(-2), zeros_p).amax(dim=-1)
                max_v_norm_all = torch.where(
                    all_pages_finite, torch.maximum(max_v_norm_vis, max_v_norm_rem), inf_t
                )
                max_v_diff_rem = torch.where(rem_mask_h, mv_diff_c, zeros_p).amax(dim=-1)
                max_v_diff_all = torch.where(
                    all_pages_finite, torch.maximum(max_v_diff_vis, max_v_diff_rem), inf_t
                )

                mv_ok = _safe_normal_mask_f64(max_v_norm_all) & _safe_normal_mask_f64(max_v_diff_all)
                mv_shift_ub = torch.where(
                    mv_ok, torch.minimum(max_v_norm_all, max_v_diff_all) * (1.0 + 2.0 * g_dh6), inf_t
                )
                delta_s_tot = torch.where(
                    _safe_normal_mask_f64(max_abs_dot_all) & torch.isfinite(max_cent_dot_err),
                    2.0 * g_dh6 * max_abs_dot_all + max_cent_dot_err,
                    inf_t,
                )
                eps_score = torch.where(
                    torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_tot),
                    2.0 * mv_shift_ub * torch.tanh(delta_s_tot.clamp(max=100.0) * 0.5),
                    inf_t,
                )

            # Precompute covariance projection operands ONCE (reused across adaptive opening rounds & final pass!)
            q_flat_all = qt_sc.reshape(bh, seqlen, d_h)
            q_flat_det = qt_sc_det_clean.reshape(bh, seqlen, d_h)
            q_dk_diff: torch.Tensor | None = None
            q_dk_det: torch.Tensor | None = None
            dv_flat_all: torch.Tensor | None = None
            dv_up_diff: torch.Tensor | None = None
            dv_up_det: torch.Tensor | None = None
            up_t_flat: torch.Tensor | None = None
            q_a_sk_diff: torch.Tensor | None = None
            q_a_sk_det: torch.Tensor | None = None
            b_t_flat: torch.Tensor | None = None

            if cov_kind == "exact_factors":
                dk_flat_all = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                dv_flat_all = dv.reshape(bh, n_rem_cap * page_sz, d_h)
                q_dk_diff = torch.bmm(q_flat_all, dk_flat_all.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, page_sz
                )
                q_dk_det = q_dk_diff.detach()
            elif cov_kind == "svd_proj":
                assert u_proj is not None
                dk_flat_all = dk.reshape(bh, n_rem_cap * page_sz, d_h)
                q_dk_diff = torch.bmm(q_flat_all, dk_flat_all.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, page_sz
                )
                q_dk_det = q_dk_diff.detach()
                dv_up_diff = torch.matmul(dv, u_proj)  # [B, H, N_p, P, r_eff]
                dv_up_det = dv_up_diff.detach()
                up_t_flat = u_proj.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
            elif cov_kind == "svd_factors":
                assert a_fac is not None and b_fac is not None
                a_t_flat = a_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                b_t_flat = b_fac.transpose(-1, -2).reshape(bh, n_rem_cap * r_eff, d_h)
                sdk_clean = torch.where(nz_cov, s_dk, zeros_pg)
                # Multiply s_dk * q_s BEFORE a_fac (immune to dv*dk < 1e-308 underflow, B2.2-v2!)
                q_a_diff = torch.bmm(q_flat_all, a_t_flat.transpose(-1, -2)).reshape(
                    bsz, heads, seqlen, n_rem_cap, r_eff
                )
                q_a_sk_diff = q_a_diff * sdk_clean.unsqueeze(-2).unsqueeze(-1)
                q_a_sk_det = q_a_sk_diff.detach()

            # Precompute exact remote-page scores ONLY when adaptive page opening (`page_open_tol is not None`) is active!
            sp_page_fin: torch.Tensor | None = None
            m_p_ex: torch.Tensor | None = None
            z_p_ex_loc: torch.Tensor | None = None
            l1_p_ex_loc: torch.Tensor | None = None
            sp_full_cache: torch.Tensor | None = None
            kp_flat_all = kp.reshape(bh, n_rem_cap * page_sz, d_h)
            vp_flat_all = vp.reshape(bh, n_rem_cap * page_sz, d_h)
            kp_flat_det = kp_flat_all.detach()
            vp_flat_det = vp_flat_all.detach()

            if self.page_open_tol is not None:
                with torch.no_grad():
                    if seqlen <= 512:
                        sp_det = torch.bmm(q_flat_det, kp_flat_det.transpose(-1, -2)).reshape(
                            bsz, heads, seqlen, n_rem_cap, page_sz
                        )
                        sp_full_cache = sp_det
                        sp_page_fin = torch.isfinite(sp_det).all(dim=-1)
                        sp_s = torch.where(sp_page_fin.unsqueeze(-1), sp_det, zero_0)
                        m_p_ex = sp_s.amax(dim=-1)
                        wp_loc = torch.exp(sp_s - m_p_ex.unsqueeze(-1))
                        z_p_ex_loc = wp_loc.sum(dim=-1)
                        l1_p_ex_loc = (wp_loc * v_norms_p_clean.unsqueeze(-3)).sum(dim=-1)
                    else:
                        sp_fin_l: list[torch.Tensor] = []
                        mp_l: list[torch.Tensor] = []
                        zp_l: list[torch.Tensor] = []
                        l1p_l: list[torch.Tensor] = []
                        for t0 in range(0, seqlen, 256):
                            t1 = min(seqlen, t0 + 256)
                            sp_c = torch.bmm(
                                q_flat_det[:, t0:t1, :], kp_flat_det.transpose(-1, -2)
                            ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                            sfin_c = torch.isfinite(sp_c).all(dim=-1)
                            sp_cs = torch.where(sfin_c.unsqueeze(-1), sp_c, zero_0)
                            mp_c = sp_cs.amax(dim=-1)
                            wp_c = torch.exp(sp_cs - mp_c.unsqueeze(-1))
                            sp_fin_l.append(sfin_c)
                            mp_l.append(mp_c)
                            zp_l.append(wp_c.sum(dim=-1))
                            l1p_l.append((wp_c * v_norms_p_clean.unsqueeze(-3)).sum(dim=-1))
                        sp_page_fin = torch.cat(sp_fin_l, dim=2)
                        m_p_ex = torch.cat(mp_l, dim=2)
                        z_p_ex_loc = torch.cat(zp_l, dim=2)
                        l1_p_ex_loc = torch.cat(l1p_l, dim=2)

            def _eval_state(
                opened_mask: torch.Tensor,
                *,
                has_any_open: bool,
                differentiable: bool,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                """Evaluate `(y_row_out, eps_r, eps_alg, eps_fp, c_score, shift_ok)` for a given `opened_mask`."""
                active_unopen = rem_mask_h & (~opened_mask)
                active_unopen_ok = active_unopen & pg_ok

                with torch.no_grad():
                    # Exact common shift M over visible tokens + opened pages + unopened upper endpoints
                    m_shift = torch.where(vis_finite, m_vis, inf_t)
                    if has_any_open:
                        assert sp_page_fin is not None and m_p_ex is not None
                        open_bad = opened_mask & (~sp_page_fin)
                        m_open_cand = torch.where(
                            opened_mask, torch.where(sp_page_fin, m_p_ex, inf_p), neg_inf_0
                        ).amax(dim=-1)
                        m_shift = torch.maximum(m_shift, m_open_cand)
                    else:
                        open_bad = torch.zeros_like(opened_mask)
                    m_unopen_cand = torch.where(
                        active_unopen,
                        torch.where(pg_raw_ok, hi_val, inf_p),
                        neg_inf_0,
                    ).amax(dim=-1)
                    m_shift = torch.maximum(m_shift, m_unopen_cand)
                    shift_ok = vis_finite & torch.isfinite(m_shift)
                    m_shift_safe = torch.where(shift_ok, m_shift, zeros_t)

                # Visible window shifted to m_shift (gated by shift_ok to prevent backward exp overflow on invalid queries!)
                vis_exp_arg = torch.where(
                    shift_ok,
                    m_vis - m_shift_safe,
                    zeros_t,
                )
                scale_vis = torch.where(shift_ok, torch.exp(vis_exp_arg), zeros_t)
                if differentiable:
                    z_vis = scale_vis * z_vis_loc
                    num_vis = scale_vis.unsqueeze(-1) * num_vis_loc
                else:
                    z_vis = scale_vis * z_vis_loc.detach()
                    num_vis = scale_vis.unsqueeze(-1) * num_vis_loc.detach()
                l1_vis = scale_vis.detach() * l1_vis_loc

                # Unopened remote pages: exact Lean §VI.4 symmetric-ball secant weights
                # Gate by shift_ok so invalid queries never evaluate unshifted exp(s_bar + delta) in backward!
                unopen_eval_ok = active_unopen_ok & shift_ok.unsqueeze(-1)
                s_bar_use = s_bar_t if differentiable else s_bar_f
                delta_use = delta_t if differentiable else delta_f
                s_bar_safe = torch.where(unopen_eval_ok, s_bar_use, zeros_p)
                delta_safe = torch.where(unopen_eval_ok, delta_use, zeros_p)
                e_hi_t = torch.where(
                    unopen_eval_ok,
                    torch.exp((s_bar_safe - m_shift_safe.unsqueeze(-1)) + delta_safe),
                    zeros_p,
                )
                u_c_t = e_hi_t * 0.5 * (1.0 + torch.exp(-2.0 * delta_safe))
                two_d = 2.0 * delta_safe
                safe_two_d = torch.where(two_d > 1.0e-7, two_d, ones_p)
                slope_ratio = torch.where(
                    two_d > 1.0e-7,
                    -torch.expm1(-safe_two_d) / safe_two_d,
                    1.0 - delta_safe + (2.0 / 3.0) * (delta_safe * delta_safe),
                )
                b_c_t = e_hi_t * slope_ratio

                z_rem = float(page_sz) * u_c_t.sum(dim=-1)
                v_sum_use = v_sum if differentiable else v_sum.detach()
                num_rem = torch.matmul(u_c_t, v_sum_use)

                if cov_kind == "exact_factors":
                    assert q_dk_diff is not None and q_dk_det is not None and dv_flat_all is not None
                    q_dk_u = q_dk_diff if differentiable else q_dk_det
                    dv_f_u = dv_flat_all if differentiable else dv_flat_all.detach()
                    w_q_dk = (b_c_t.unsqueeze(-1) * q_dk_u).reshape(bh, seqlen, n_rem_cap * page_sz)
                    num_rem = num_rem + torch.bmm(w_q_dk, dv_f_u).reshape(bsz, heads, seqlen, d_h)
                elif cov_kind == "svd_proj":
                    assert q_dk_diff is not None and q_dk_det is not None
                    assert dv_up_diff is not None and dv_up_det is not None and up_t_flat is not None
                    q_dk_u = q_dk_diff if differentiable else q_dk_det
                    dv_up_u = dv_up_diff if differentiable else dv_up_det
                    b_c_nz = b_c_t * nz_cov.to(dtype=torch.float64).unsqueeze(-2)
                    q_dk_b = b_c_nz.unsqueeze(-1) * q_dk_u
                    proj_r = torch.einsum("bhtnp,bhnpr->bhtnr", q_dk_b, dv_up_u)
                    num_rem = num_rem + torch.bmm(
                        proj_r.reshape(bh, seqlen, n_rem_cap * r_eff), up_t_flat
                    ).reshape(bsz, heads, seqlen, d_h)
                elif cov_kind == "svd_factors":
                    assert q_a_sk_diff is not None and q_a_sk_det is not None and b_t_flat is not None
                    q_a_u = q_a_sk_diff if differentiable else q_a_sk_det
                    sdv_clean = torch.where(nz_cov, s_dv, zeros_pg)
                    w_qa = ((b_c_t * sdv_clean.unsqueeze(-2)).unsqueeze(-1) * q_a_u).reshape(
                        bh, seqlen, n_rem_cap * r_eff
                    )
                    num_rem = num_rem + torch.bmm(w_qa, b_t_flat).reshape(bsz, heads, seqlen, d_h)

                # Opened remote pages: exact token weights & values
                l1_open = zeros_t
                if has_any_open:
                    assert sp_page_fin is not None and m_p_ex is not None
                    assert z_p_ex_loc is not None and l1_p_ex_loc is not None
                    open_ok = opened_mask & sp_page_fin & shift_ok.unsqueeze(-1)
                    if not differentiable:
                        # Zero-matmul scalar Z & L1 from precomputed local page summaries!
                        sc_open = torch.where(
                            open_ok,
                            torch.exp(torch.where(open_ok, m_p_ex - m_shift_safe.unsqueeze(-1), zeros_p)),
                            zeros_p,
                        )
                        z_rem = z_rem + (sc_open * z_p_ex_loc).sum(dim=-1)
                        l1_open = (sc_open * l1_p_ex_loc).sum(dim=-1)
                        if sp_full_cache is not None:
                            sp_s = torch.where(
                                open_ok.unsqueeze(-1),
                                sp_full_cache - m_shift_safe.unsqueeze(-1).unsqueeze(-1),
                                zero_0,
                            )
                            wp_f = torch.where(open_ok.unsqueeze(-1), torch.exp(sp_s), zero_0).reshape(
                                bh, seqlen, n_rem_cap * page_sz
                            )
                            num_rem = num_rem + torch.bmm(wp_f, vp_flat_det).reshape(bsz, heads, seqlen, d_h)
                        else:
                            num_open_l: list[torch.Tensor] = []
                            for t0 in range(0, seqlen, 256):
                                t1 = min(seqlen, t0 + 256)
                                sp_c = torch.bmm(
                                    q_flat_det[:, t0:t1, :], kp_flat_det.transpose(-1, -2)
                                ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                                ok_c = open_ok[:, :, t0:t1, :].unsqueeze(-1)
                                ms_c = m_shift_safe[:, :, t0:t1].unsqueeze(-1).unsqueeze(-1)
                                wp_c = torch.where(
                                    ok_c, torch.exp(torch.where(ok_c, sp_c - ms_c, zero_0)), zero_0
                                ).reshape(bh, t1 - t0, n_rem_cap * page_sz)
                                num_open_l.append(torch.bmm(wp_c, vp_flat_det).reshape(bsz, heads, t1 - t0, d_h))
                            num_rem = num_rem + torch.cat(num_open_l, dim=2)
                    else:
                        if seqlen <= 512:
                            sp_diff = torch.bmm(q_flat_all, kp_flat_all.transpose(-1, -2)).reshape(
                                bsz, heads, seqlen, n_rem_cap, page_sz
                            )
                            ok_e = open_ok.unsqueeze(-1)
                            sp_s = torch.where(ok_e, sp_diff - m_shift_safe.unsqueeze(-1).unsqueeze(-1), zero_0)
                            wp_d = torch.where(ok_e, torch.exp(sp_s), zero_0)
                            z_rem = z_rem + wp_d.sum(dim=(-2, -1))
                            num_rem = num_rem + torch.bmm(
                                wp_d.reshape(bh, seqlen, n_rem_cap * page_sz), vp_flat_all
                            ).reshape(bsz, heads, seqlen, d_h)
                            with torch.no_grad():
                                l1_open = (wp_d.detach() * v_norms_p_clean.unsqueeze(-3)).sum(dim=(-2, -1))
                        else:
                            z_op_l: list[torch.Tensor] = []
                            n_op_l: list[torch.Tensor] = []
                            l1_op_l: list[torch.Tensor] = []
                            for t0 in range(0, seqlen, 256):
                                t1 = min(seqlen, t0 + 256)
                                sp_c = torch.bmm(
                                    q_flat_all[:, t0:t1, :], kp_flat_all.transpose(-1, -2)
                                ).reshape(bsz, heads, t1 - t0, n_rem_cap, page_sz)
                                ok_c = open_ok[:, :, t0:t1, :].unsqueeze(-1)
                                ms_c = m_shift_safe[:, :, t0:t1].unsqueeze(-1).unsqueeze(-1)
                                wp_c = torch.where(
                                    ok_c, torch.exp(torch.where(ok_c, sp_c - ms_c, zero_0)), zero_0
                                )
                                z_op_l.append(wp_c.sum(dim=(-2, -1)))
                                n_op_l.append(
                                    torch.bmm(
                                        wp_c.reshape(bh, t1 - t0, n_rem_cap * page_sz), vp_flat_all
                                    ).reshape(bsz, heads, t1 - t0, d_h)
                                )
                                with torch.no_grad():
                                    l1_op_l.append(
                                        (wp_c.detach() * v_norms_p_clean.unsqueeze(-3)).sum(dim=(-2, -1))
                                    )
                            z_rem = z_rem + torch.cat(z_op_l, dim=2)
                            num_rem = num_rem + torch.cat(n_op_l, dim=2)
                            l1_open = torch.cat(l1_op_l, dim=2)

                # Conservative FP64 upper-bound terms for unopened pages (ZERO under-clamping, B2!)
                with torch.no_grad():
                    step_finite = (
                        all_pages_finite
                        & (~(active_unopen & (~pg_ok))).all(dim=-1)
                        & (~open_bad).all(dim=-1)
                    )
                    exp_arg_ub = (s_bar_f - m_shift_safe.unsqueeze(-1)) + delta_ub
                    e_hi_ok = active_unopen_ok & torch.isfinite(exp_arg_ub) & (exp_arg_ub <= 700.0)
                    e_hi_ub = torch.where(
                        e_hi_ok,
                        torch.exp(torch.where(e_hi_ok, exp_arg_ub, zeros_p)),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    em1_d = -torch.expm1(-delta_ub.clamp(max=700.0))
                    e_sec_c = torch.where(
                        e_hi_ok,
                        float(page_sz) * 0.5 * e_hi_ub * em1_d * em1_d * (1.0 + 8.0 * u64),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    d_ub_safe = torch.where(delta_ub > 1.0e-7, delta_ub, ones_p)
                    b_c_small = e_hi_ub * (1.0 - delta_ub + (2.0 / 3.0) * delta_ub * delta_ub)
                    b_c_large = e_hi_ub * (-torch.expm1(-2.0 * d_ub_safe.clamp(max=700.0))) / (2.0 * d_ub_safe)
                    b_c_raw = torch.where(delta_ub <= 1.0e-7, b_c_small, b_c_large)
                    b_c_ok = e_hi_ok & torch.isfinite(b_c_raw)
                    b_c_ub = torch.where(
                        b_c_ok,
                        torch.maximum(b_c_raw, b_c_t.detach()) * (1.0 + 8.0 * u64),
                        torch.where(active_unopen, inf_p, zeros_p),
                    )

                    vn_max_b = v_norm_max.unsqueeze(-2)
                    vn_sum_b = v_norm_sum.unsqueeze(-2)
                    eta_b = eta_u_ub.unsqueeze(-2)
                    cov_l1_b = cov_l1_u_ub.unsqueeze(-2)
                    cent_res_b = cent_res_ub.unsqueeze(-2)

                    dv_cent_ok = b_c_ok & torch.isfinite(delta_ub) & torch.isfinite(vn_max_b)
                    dv_cent_err_c = torch.where(
                        dv_cent_ok,
                        b_c_ub * 2.0 * g_m4 * float(page_sz) * vn_max_b * delta_ub,
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    q_eta_ok = dv_cent_ok & torch.isfinite(sv_sk_q) & torch.isfinite(eta_b) & torch.isfinite(dv_cent_err_c)
                    q_eta_term_c = torch.where(
                        q_eta_ok,
                        b_c_ub * sv_sk_q * eta_b + dv_cent_err_c,
                        torch.where(active_unopen, inf_p, zeros_p),
                    )
                    cent_zero = cent_res_b == 0.0
                    cent_den_ok = b_c_ok & torch.isfinite(q_u) & torch.isfinite(cent_res_b) & (cent_res_b > 0.0)
                    cent_den_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(
                            ~pg_ok,
                            inf_p,
                            torch.where(
                                cent_zero,
                                zeros_p,
                                torch.where(cent_den_ok, b_c_ub * q_u * cent_res_b, inf_p),
                            ),
                        ),
                    )
                    cent_num_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(torch.isfinite(cent_den_c) & torch.isfinite(vn_max_b), cent_den_c * vn_max_b, inf_p),
                    )
                    n_acc_unopen_c = torch.where(
                        ~active_unopen,
                        zeros_p,
                        torch.where(
                            active_unopen_ok & torch.isfinite(sv_sk_q) & torch.isfinite(cov_l1_b) & torch.isfinite(b_c_ub),
                            u_c_t.detach() * vn_sum_b + b_c_ub * sv_sk_q * cov_l1_b,
                            inf_p,
                        ),
                    )

                    e_sec_tot = e_sec_c.sum(dim=-1)
                    e_q_eta_sec_tot = q_eta_term_c.sum(dim=-1)
                    cent_leak_den = cent_den_c.sum(dim=-1)
                    cent_leak_num = cent_num_c.sum(dim=-1)
                    n_acc_l1 = l1_vis + l1_open + n_acc_unopen_c.sum(dim=-1)

                    c_score_ok = active_unopen_ok & torch.isfinite(mv_shift_ub.unsqueeze(-1)) & torch.isfinite(q_eta_term_c) & torch.isfinite(e_sec_c)
                    c_score = torch.where(
                        ~active_unopen,
                        neg_inf_0,
                        torch.where(c_score_ok, 2.0 * mv_shift_ub.unsqueeze(-1) * e_sec_c + q_eta_term_c, inf_p),
                    )

                z_hat = z_vis + z_rem
                num_tot = num_vis + num_rem
                z_safe = torch.where(shift_ok, z_hat, torch.ones_like(z_hat))
                y_hat_d = num_tot / z_safe.unsqueeze(-1)

                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh = _finalize_eps_and_out(
                    y_hat_d=y_hat_d,
                    z_hat=z_hat,
                    n_acc_l1=n_acc_l1,
                    shift_ok=shift_ok,
                    step_finite=step_finite,
                    mv_shift_ub=mv_shift_ub,
                    eps_score=eps_score,
                    e_sec_tot=e_sec_tot,
                    e_q_eta_sec_tot=e_q_eta_sec_tot,
                    cent_leak_num=cent_leak_num,
                    cent_leak_den=cent_leak_den,
                )
                return y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, c_score, shift_ok

            # 4. Discrete Adaptive Greedy Page Opening (detached `torch.no_grad()`, ZERO `.item()`!)
            opened_mask = torch.zeros((bsz, heads, seqlen, n_rem_cap), device=device, dtype=torch.bool)
            if self.page_open_tol is None:
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, _, _ = _eval_state(
                    opened_mask, has_any_open=False, differentiable=True
                )
            else:
                tol_f = float(self.page_open_tol)
                with torch.no_grad():
                    for round_idx in range(n_rem_cap):
                        _, eps_r_cur, _, _, c_score_cur, shift_ok_cur = _eval_state(
                            opened_mask, has_any_open=(round_idx > 0), differentiable=False
                        )
                        active_unopen = rem_mask_h & (~opened_mask)
                        need_open = (
                            shift_ok_cur
                            & ((~torch.isfinite(eps_r_cur)) | (eps_r_cur > tol_f))
                            & active_unopen.any(dim=-1)
                        )
                        is_nonfin_cand = active_unopen & (~torch.isfinite(c_score_cur))
                        has_nonfin = is_nonfin_cand.any(dim=-1)
                        first_nonfin_p = is_nonfin_cand.to(dtype=torch.int8).argmax(dim=-1)
                        finite_c = torch.where(
                            active_unopen & torch.isfinite(c_score_cur),
                            c_score_cur,
                            neg_inf_0,
                        )
                        best_fin_p = finite_c.argmax(dim=-1)
                        worst_p = torch.where(has_nonfin, first_nonfin_p, best_fin_p)
                        one_hot_p = F.one_hot(worst_p, num_classes=n_rem_cap).to(dtype=torch.bool)
                        opened_mask = opened_mask | (one_hot_p & need_open.unsqueeze(-1))

                # Single final differentiable forward pass with the finalized discrete `opened_mask`!
                y_row_out, eps_r_bh, eps_alg_bh, eps_fp_bh, _, _ = _eval_state(
                    opened_mask, has_any_open=True, differentiable=True
                )

            out_final = y_row_out.permute(0, 2, 1, 3)  # [B, T, H, d_h]
            eps_r_grid = eps_r_bh.permute(0, 2, 1)  # [B, T, H]
            with torch.no_grad():
                out_bad = (~torch.isfinite(out_final.detach())).any() | _ieee_subnormal_or_nonfinite_mask(
                    out_final
                ).any()
                eps_r_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_r_grid))
                eps_alg_max_t = _nan_to_inf_max_f64(eps_alg_bh)
                eps_fp_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_fp_bh))
                all_cert_t = (~out_bad) & torch.isfinite(eps_r_grid).all()
                tol_ok_t = (
                    all_cert_t
                    if self.page_open_tol is None
                    else (all_cert_t & (eps_r_max_t <= float(self.page_open_tol)))
                )
                opened_pages_t = opened_mask.to(dtype=torch.int64).sum()
                total_remote_pages_t = rem_mask_h.to(dtype=torch.int64).sum()

        return out_final, _LazyPagedSecantCert(
            eps_r=eps_r_grid,
            eps_r_max_t=eps_r_max_t,
            eps_alg_max_t=eps_alg_max_t,
            eps_fp_max_t=eps_fp_max_t,
            all_cert_t=all_cert_t,
            tol_ok_t=tol_ok_t,
            opened_pages_t=opened_pages_t,
            total_remote_pages_t=total_remote_pages_t,
        )

    @staticmethod
    def _expand_heads(t: torch.Tensor, target_heads: int) -> torch.Tensor:
        """Broadcast dim-1 head axis from `H_src` to `target_heads` (`target_heads % H_src == 0`)."""
        h_src = int(t.size(1))
        if h_src == target_heads:
            return t
        if h_src == 1:
            return t.expand(t.size(0), target_heads, *t.shape[2:])
        rep = target_heads // h_src
        return (
            t.unsqueeze(2)
            .expand(t.size(0), h_src, rep, *t.shape[2:])
            .reshape(t.size(0), target_heads, *t.shape[2:])
        )

    @staticmethod
    def _gqa_qk_matmul(q_bh: torch.Tensor, k_bh: torch.Tensor) -> torch.Tensor:
        """Compute `q @ k^T` without copying `k` when `H_q > H_k` (`H_q % H_k == 0`)."""
        bsz, h_q, q_len, d_k = q_bh.shape
        h_k = int(k_bh.size(1))
        k_len = int(k_bh.size(2))
        if h_k == h_q:
            return torch.matmul(q_bh, k_bh.transpose(-1, -2))
        grp = h_q // h_k
        return torch.matmul(
            q_bh.reshape(bsz, h_k, grp, q_len, d_k),
            k_bh.unsqueeze(2).transpose(-1, -2),
        ).reshape(bsz, h_q, q_len, k_len)

    @staticmethod
    def _gqa_wv_matmul(w_bh: torch.Tensor, v_bh: torch.Tensor) -> torch.Tensor:
        """Compute `w @ v` without copying `v` when `H_q > H_v` (`H_q % H_v == 0`)."""
        bsz, h_q, q_len, k_len = w_bh.shape
        h_v = int(v_bh.size(1))
        d_v = int(v_bh.size(3))
        if h_v == h_q:
            return torch.matmul(w_bh, v_bh)
        grp = h_q // h_v
        return torch.matmul(
            w_bh.reshape(bsz, h_v, grp, q_len, k_len),
            v_bh.unsqueeze(2),
        ).reshape(bsz, h_q, q_len, d_v)

    def build_grouped_paged_summaries(
        self,
        k: torch.Tensor,
        v: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Static-shape GPU grouped-paged partition and summary builder (0 `.cpu()`/`.item()`/`nonzero`/`svd`).

        Partitions every causal same-document context `seg_start <= j <= t` into 100% disjoint groups:
          1. Exact local window `[rem_end[b, t], t]` (singletons),
          2. Exact per-document remote sink prefix `doc_pos < sink_tokens` inside remote pages (singletons),
          3. Optional static centered-key outliers `j* = argmax_{j in C_p} ||k_j - k_bar_{C_p}||_2`
             (ties broken strictly by smallest position; exact singletons),
          4. Per-page residual group `R_p = C_p \\ outliers` (compressed when `|R_p| > 1`, exact
             singleton when `|R_p| == 1`, omitted when `|R_p| == 0`).

        Accepts native GQA `k: [B, T, H_k, d_k]` (`H_q % H_k == 0`) and optional arbitrary-width
        `v: [B, T, H_v, d_v]` (`H_q % H_v == 0`, independent GQA repeat factors supported, e.g. `(6, 2, 3)` or `H_v=1`).
        """
        if k.ndim != 4:
            raise ValueError(f"build_grouped_paged_summaries expects 4D k [B, T, H_k, d_k], got {tuple(k.shape)}")
        bsz, seqlen, h_k, d_k = k.shape
        if d_k <= 0:
            raise ValueError(f"k head_dim d_k must be > 0, got {d_k}")
        if h_k <= 0 or (self.num_q_heads % h_k != 0):
            raise ValueError(f"k head count H_k={h_k} must divide num_q_heads={self.num_q_heads}")
        h_v = h_k
        d_v = 0
        if v is not None:
            if v.ndim != 4 or v.size(0) != bsz or v.size(1) != seqlen:
                raise ValueError(
                    f"build_grouped_paged_summaries expects v [B, T, H_v, d_v] matching k[:2]={(bsz, seqlen)}, "
                    f"got {tuple(v.shape)}"
                )
            h_v = int(v.size(2))
            d_v = int(v.size(3))
            if d_v <= 0:
                raise ValueError(f"v head_dim d_v must be > 0, got {d_v}")
            if h_v <= 0 or (self.num_q_heads % h_v != 0):
                raise ValueError(f"v head count H_v={h_v} must divide num_q_heads={self.num_q_heads}")

        device = k.device
        page_sz = self.page_size
        win_sz = self.window_size
        sink_sz = self.sink_tokens
        k_out_cap = min(self.page_outliers, max(0, page_sz - 1))

        seg_vals, seg_start, doc_pos, win_lo, rem_end, n_rem_cap, page_valid, page_tok_idx, rem_mask = (
            self._paged_secant_partition(bsz, seqlen, seg_ids, device)
        )

        if n_rem_cap == 0:
            return {
                "seg_vals": seg_vals,
                "seg_start": seg_start,
                "doc_pos": doc_pos,
                "win_lo": win_lo,
                "rem_end": rem_end,
                "n_rem_cap": 0,
                "page_valid": None,
                "page_tok_idx": None,
                "rem_mask": None,
                "n_sink_cap": 0,
                "sink_valid": None,
                "sink_tok_idx": None,
                "sink_mask": None,
                "sink_k": None,
                "sink_v": None,
                "k_out_cap": k_out_cap,
                "page_is_sink": None,
                "page_is_cand": None,
                "page_outlier_mask": None,
                "page_outlier_valid": None,
                "page_outlier_tok_idx": None,
                "page_outlier_local_idx": None,
                "page_outlier_k": None,
                "page_outlier_v": None,
                "page_res_mask": None,
                "page_res_count": None,
                "page_res_valid": None,
                "page_res_is_compressed": None,
                "page_res_k": None,
                "page_res_v": None,
            }

        assert page_valid is not None and page_tok_idx is not None and rem_mask is not None
        k_bh = k.permute(0, 2, 1, 3)  # [B, H_k, T, d_k]
        h_eff = math.lcm(h_k, h_v)
        v_eff: torch.Tensor | None = None
        if v is not None:
            v_bh = v.permute(0, 2, 1, 3)  # [B, H_v, T, d_v]
            v_eff = self._expand_heads(v_bh, h_eff)  # [B, H_eff, T, d_v]

        page_tok_flat = page_tok_idx.reshape(bsz, n_rem_cap * page_sz)
        page_doc_pos = doc_pos.gather(1, page_tok_flat).reshape(bsz, n_rem_cap, page_sz)
        page_is_sink = page_valid.unsqueeze(-1) & (page_doc_pos < sink_sz)  # [B, N_p, P]
        page_is_cand = page_valid.unsqueeze(-1) & (~page_is_sink)  # [B, N_p, P]

        # Compact remote-capable sink tokens into static-shape [B, n_sink_cap] without `nonzero`!
        n_sink_cap = (
            min(seqlen, (seqlen // (page_sz + win_sz)) * sink_sz, n_rem_cap * min(sink_sz, page_sz))
            if sink_sz > 0
            else 0
        )
        sink_valid: torch.Tensor | None = None
        sink_tok_idx: torch.Tensor | None = None
        sink_mask: torch.Tensor | None = None
        sink_k: torch.Tensor | None = None
        sink_v: torch.Tensor | None = None
        if n_sink_cap > 0:
            is_sink_flat = page_is_sink.reshape(bsz, n_rem_cap * page_sz)
            s_slot = is_sink_flat.to(dtype=torch.long).cumsum(dim=1) - 1
            s_safe = s_slot.clamp(0, n_sink_cap - 1)
            sink_tok_idx = torch.zeros((bsz, n_sink_cap), device=device, dtype=torch.long)
            sink_tok_idx.scatter_add_(
                1, s_safe, torch.where(is_sink_flat, page_tok_flat, torch.zeros_like(page_tok_flat))
            )
            sink_cnt = torch.zeros((bsz, n_sink_cap), device=device, dtype=torch.long)
            sink_cnt.scatter_add_(1, s_safe, is_sink_flat.to(dtype=torch.long))
            sink_valid = sink_cnt > 0  # [B, N_s]
            sink_seg = seg_vals.gather(1, sink_tok_idx)  # [B, N_s]
            sink_mask = (
                sink_valid.unsqueeze(1)
                & (sink_seg.unsqueeze(1) == seg_vals.unsqueeze(2))
                & (sink_tok_idx.unsqueeze(1) >= seg_start.unsqueeze(2))
                & (sink_tok_idx.unsqueeze(1) < rem_end.unsqueeze(2))
            )  # [B, T, N_s]
            s_idx_k = sink_tok_idx.view(bsz, 1, n_sink_cap, 1).expand(bsz, h_k, n_sink_cap, d_k)
            raw_sink_k = k_bh.gather(2, s_idx_k)
            sink_k = torch.where(sink_valid.view(bsz, 1, n_sink_cap, 1), raw_sink_k, torch.zeros_like(raw_sink_k))
            if v_eff is not None:
                s_idx_v = sink_tok_idx.view(bsz, 1, n_sink_cap, 1).expand(bsz, h_eff, n_sink_cap, d_v)
                raw_sink_v = v_eff.gather(2, s_idx_v)
                sink_v = torch.where(sink_valid.view(bsz, 1, n_sink_cap, 1), raw_sink_v, torch.zeros_like(raw_sink_v))

        # Gather page keys `[B, H_k, N_p, P, d_k]` masking invalid page slots to zero.
        idx_gather_k = page_tok_flat.view(bsz, 1, n_rem_cap * page_sz, 1).expand(bsz, h_k, n_rem_cap * page_sz, d_k)
        kp_raw = k_bh.gather(2, idx_gather_k).reshape(bsz, h_k, n_rem_cap, page_sz, d_k)
        kp = torch.where(page_valid.view(bsz, 1, n_rem_cap, 1, 1), kp_raw, torch.zeros_like(kp_raw))

        # Discrete static outlier selection in exact FP64 with reference-shifted division-free
        # centered distances `||n * (k_j - k_ref) - sum(k_i - k_ref)||_2` (immune to ULP tie-break
        # bias even on `[1, 1+u, 1+u, 1+2u]`, ZERO `F.one_hot` / ZERO `aten::item`!).
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            kp_det = kp.detach()
            kp_clean_w = torch.where(
                torch.isfinite(kp_det), kp_det, torch.zeros_like(kp_det)
            ).to(dtype=torch.float64)
            p_abs_max = kp_clean_w.abs().amax(dim=(-2, -1), keepdim=True)
            kp_u = torch.where(
                p_abs_max > 1.0e150,
                kp_clean_w / torch.where(p_abs_max > 1.0e150, p_abs_max, torch.ones_like(p_abs_max)),
                kp_clean_w,
            )
            rem_cand = page_is_cand.unsqueeze(1).expand(bsz, h_k, n_rem_cap, page_sz).clone()
            page_outlier_mask = torch.zeros_like(rem_cand)
            if k_out_cap > 0:
                out_valid_list: list[torch.Tensor] = []
                out_local_list: list[torch.Tensor] = []
                out_tok_list: list[torch.Tensor] = []
                page_tok_h = page_tok_idx.unsqueeze(1).expand(bsz, h_k, n_rem_cap, page_sz)
                neg_one = torch.full((bsz, h_k, n_rem_cap, page_sz), -1.0, device=device, dtype=torch.float64)
                zero_sel = torch.zeros((), device=device, dtype=torch.float64)
                zeros_l = torch.zeros((bsz, h_k, n_rem_cap), device=device, dtype=torch.long)
                p_arange = torch.arange(page_sz, device=device, dtype=torch.long).view(1, 1, 1, page_sz)
                for _ in range(k_out_cap):
                    n_cur = rem_cand.to(dtype=torch.long).sum(dim=-1)  # [B, H_k, N_p]
                    can_ext = page_valid.unsqueeze(1) & (n_cur >= 2)
                    first_cand = rem_cand.to(dtype=torch.int8).argmax(dim=-1, keepdim=True)  # [B, H_k, N_p, 1]
                    k_ref = kp_u.gather(-2, first_cand.unsqueeze(-1).expand(bsz, h_k, n_rem_cap, 1, d_k))
                    dk_ref = torch.where(rem_cand.unsqueeze(-1), kp_u - k_ref, zero_sel)
                    n_cur_f = n_cur.clamp(min=1).to(dtype=torch.float64).unsqueeze(-1).unsqueeze(-1)
                    diff_n = n_cur_f * dk_ref - dk_ref.sum(dim=-2, keepdim=True)
                    dist = _scaled_l2_norm(diff_n, dim=-1)
                    dist_m = torch.where(rem_cand, dist, neg_one)
                    j_local = dist_m.argmax(dim=-1)  # smallest index on ties
                    j_oh = (p_arange == j_local.unsqueeze(-1)) & can_ext.unsqueeze(-1)
                    page_outlier_mask = page_outlier_mask | j_oh
                    rem_cand = rem_cand & (~j_oh)
                    j_tok_raw = page_tok_h.gather(-1, j_local.unsqueeze(-1)).squeeze(-1)
                    out_valid_list.append(can_ext)
                    out_local_list.append(torch.where(can_ext, j_local, zeros_l))
                    out_tok_list.append(torch.where(can_ext, j_tok_raw, zeros_l))
                page_outlier_valid = torch.stack(out_valid_list, dim=-1)  # [B, H_k, N_p, K_out]
                page_outlier_local_idx = torch.stack(out_local_list, dim=-1)
                page_outlier_tok_idx = torch.stack(out_tok_list, dim=-1)
            else:
                page_outlier_valid = torch.zeros((bsz, h_k, n_rem_cap, 0), device=device, dtype=torch.bool)
                page_outlier_local_idx = torch.zeros((bsz, h_k, n_rem_cap, 0), device=device, dtype=torch.long)
                page_outlier_tok_idx = torch.zeros((bsz, h_k, n_rem_cap, 0), device=device, dtype=torch.long)

            page_res_mask = rem_cand  # [B, H_k, N_p, P]
            page_res_count = page_res_mask.to(dtype=torch.long).sum(dim=-1)  # [B, H_k, N_p]
            page_res_valid = page_valid.unsqueeze(1) & (page_res_count > 0)
            page_res_is_compressed = page_valid.unsqueeze(1) & (page_res_count > 1)

        # Differentiable key/value summaries (divide before sum in >= FP32 -> overflow-free up to ~FLT_MAX).
        with torch.amp.autocast(device_type=device.type, enabled=False):
            k_work_dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
            if k_out_cap > 0:
                idx_ok = page_outlier_local_idx.unsqueeze(-1).expand(bsz, h_k, n_rem_cap, k_out_cap, d_k)
                raw_ok = kp.gather(-2, idx_ok)
                page_outlier_k = torch.where(page_outlier_valid.unsqueeze(-1), raw_ok, torch.zeros_like(raw_ok))
            else:
                page_outlier_k = torch.zeros((bsz, h_k, n_rem_cap, 0, d_k), device=device, dtype=k.dtype)

            kp_w = kp.to(dtype=k_work_dtype)
            kp_res_masked = torch.where(page_res_mask.unsqueeze(-1), kp_w, torch.zeros_like(kp_w))
            res_denom_k = page_res_count.clamp(min=1).to(dtype=k_work_dtype).unsqueeze(-1).unsqueeze(-1)
            page_res_k = (kp_res_masked / res_denom_k).sum(dim=-2).to(dtype=k.dtype)

            page_outlier_v: torch.Tensor | None = None
            page_res_v: torch.Tensor | None = None
            if v_eff is not None:
                assert v is not None
                v_work_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
                idx_gather_v = page_tok_flat.view(bsz, 1, n_rem_cap * page_sz, 1).expand(
                    bsz, h_eff, n_rem_cap * page_sz, d_v
                )
                vp_raw = v_eff.gather(2, idx_gather_v).reshape(bsz, h_eff, n_rem_cap, page_sz, d_v)
                vp = torch.where(page_valid.view(bsz, 1, n_rem_cap, 1, 1), vp_raw, torch.zeros_like(vp_raw))
                if k_out_cap > 0:
                    out_loc_v = self._expand_heads(page_outlier_local_idx, h_eff)
                    out_val_v = self._expand_heads(page_outlier_valid, h_eff)
                    idx_ov = out_loc_v.unsqueeze(-1).expand(bsz, h_eff, n_rem_cap, k_out_cap, d_v)
                    raw_ov = vp.gather(-2, idx_ov)
                    page_outlier_v = torch.where(out_val_v.unsqueeze(-1), raw_ov, torch.zeros_like(raw_ov))
                else:
                    page_outlier_v = torch.zeros((bsz, h_eff, n_rem_cap, 0, d_v), device=device, dtype=v.dtype)
                res_mask_v = self._expand_heads(page_res_mask, h_eff)
                res_cnt_v = self._expand_heads(page_res_count, h_eff)
                vp_w = vp.to(dtype=v_work_dtype)
                vp_res_masked = torch.where(res_mask_v.unsqueeze(-1), vp_w, torch.zeros_like(vp_w))
                res_denom_v = res_cnt_v.clamp(min=1).to(dtype=v_work_dtype).unsqueeze(-1).unsqueeze(-1)
                page_res_v = (vp_res_masked / res_denom_v).sum(dim=-2).to(dtype=v.dtype)

        return {
            "seg_vals": seg_vals,
            "seg_start": seg_start,
            "doc_pos": doc_pos,
            "win_lo": win_lo,
            "rem_end": rem_end,
            "n_rem_cap": n_rem_cap,
            "page_valid": page_valid,
            "page_tok_idx": page_tok_idx,
            "rem_mask": rem_mask,
            "n_sink_cap": n_sink_cap,
            "sink_valid": sink_valid,
            "sink_tok_idx": sink_tok_idx,
            "sink_mask": sink_mask,
            "sink_k": sink_k,
            "sink_v": sink_v,
            "k_out_cap": k_out_cap,
            "page_is_sink": page_is_sink,
            "page_is_cand": page_is_cand,
            "page_outlier_mask": page_outlier_mask,
            "page_outlier_valid": page_outlier_valid,
            "page_outlier_tok_idx": page_outlier_tok_idx,
            "page_outlier_local_idx": page_outlier_local_idx,
            "page_outlier_k": page_outlier_k,
            "page_outlier_v": page_outlier_v,
            "page_res_mask": page_res_mask,
            "page_res_count": page_res_count,
            "page_res_valid": page_res_valid,
            "page_res_is_compressed": page_res_is_compressed,
            "page_res_k": page_res_k,
            "page_res_v": page_res_v,
        }

    def _compute_grouped_paged_fast_fp32(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Vectorized GPU FP32 fast-path for `"grouped_paged"` (`need_cert=False`, `orig_dtype != fp64`).

        100% static-shape CUDAGraph-capturable GPU tensor ops: ZERO `.cpu()`, ZERO `.item()`,
        ZERO `nonzero`/bool-mask indexing, ZERO `cosh(D)`, ZERO SVD/QR, arbitrary `d_v`,
        native GQA `H_k` / `H_v`, and bounded striped memory for long contexts (`T > 512`).
        """
        bsz, seqlen, h_q, d_k = q.shape
        h_k = int(k.size(2))
        h_v = int(v.size(2))
        d_v = int(v.size(3))
        orig_dtype = q.dtype
        device = q.device
        if seqlen == 0:
            return torch.empty((bsz, 0, h_q, d_v), device=device, dtype=orig_dtype), {"mode": "grouped_paged"}
        scale = 1.0 / math.sqrt(float(d_k))
        page_sz = self.page_size
        win_sz = self.window_size

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_bh_raw = q.permute(0, 2, 1, 3).to(dtype=torch.float32)  # [B, H_q, T, d_k]
            k_bh_raw = k.permute(0, 2, 1, 3).to(dtype=torch.float32)  # [B, H_k, T, d_k]
            v_bh_raw = v.permute(0, 2, 1, 3).to(dtype=torch.float32)  # [B, H_v, T, d_v]
            beta_raw = self.grouped_page_beta.to(device=device, dtype=torch.float32)
            bias_raw = self.grouped_page_bias.to(device=device, dtype=torch.float32)

            # Causal/same-doc nonfinite operand sanitization (prevents 0.0 * inf = NaN pollution).
            q_fin_el = torch.isfinite(q_bh_raw.detach())
            k_fin_el = torch.isfinite(k_bh_raw.detach())
            v_fin_el = torch.isfinite(v_bh_raw.detach())
            q_fin_tok = q_fin_el.all(dim=-1)  # [B, H_q, T]
            k_fin_tok = k_fin_el.all(dim=-1)  # [B, H_k, T]
            v_fin_tok = v_fin_el.all(dim=-1)  # [B, H_v, T]
            cal_fin = torch.isfinite(beta_raw.detach()) & torch.isfinite(bias_raw.detach())  # [H_q]

            q_bh = torch.where(q_fin_el, q_bh_raw, torch.zeros_like(q_bh_raw))
            k_bh = torch.where(k_fin_el, k_bh_raw, torch.zeros_like(k_bh_raw))
            v_bh = torch.where(v_fin_el, v_bh_raw, torch.zeros_like(v_bh_raw))
            beta_clean = torch.where(torch.isfinite(beta_raw.detach()), beta_raw, torch.ones_like(beta_raw))
            bias_clean = torch.where(torch.isfinite(bias_raw.detach()), bias_raw, torch.zeros_like(bias_raw))

            qt_sc = q_bh * scale
            q_fin_tok = q_fin_tok & torch.isfinite(qt_sc.detach()).all(dim=-1)

            summ = self.build_grouped_paged_summaries(
                k_bh.permute(0, 2, 1, 3),
                v_bh.permute(0, 2, 1, 3),
                seg_ids,
            )
            rem_end = summ["rem_end"]  # [B, T]
            n_rem_cap = int(summ["n_rem_cap"])
            n_sink_cap = int(summ["n_sink_cap"])
            k_out_cap = int(summ["k_out_cap"])

            kv_fin_q = self._expand_heads(k_fin_tok, h_q) & self._expand_heads(v_fin_tok, h_q)  # [B, H_q, T]
            sink_kv_fin_q: torch.Tensor | None = None
            sink_mask_all: torch.Tensor | None = None
            sink_k: torch.Tensor | None = None
            sink_v: torch.Tensor | None = None
            if n_sink_cap > 0:
                sink_tok_idx = summ["sink_tok_idx"]
                sink_mask_all = summ["sink_mask"]
                sink_k = summ["sink_k"]
                sink_v = summ["sink_v"]
                assert sink_tok_idx is not None and sink_mask_all is not None
                sink_kv_fin_q = kv_fin_q.gather(2, sink_tok_idx.unsqueeze(1).expand(bsz, h_q, n_sink_cap))

            neg_inf_0 = torch.full((), float("-inf"), device=device, dtype=torch.float32)
            zero_0 = torch.zeros((), device=device, dtype=torch.float32)
            one_0 = torch.ones((), device=device, dtype=torch.float32)
            nan_0 = torch.full((), float("nan"), device=device, dtype=torch.float32)

            rem_mask_all: torch.Tensor | None = None
            out_valid_q: torch.Tensor | None = None
            out_kv_fin_q: torch.Tensor | None = None
            out_k_flat: torch.Tensor | None = None
            out_v_flat: torch.Tensor | None = None
            res_valid_q: torch.Tensor | None = None
            res_comp_q: torch.Tensor | None = None
            res_mult_q: torch.Tensor | None = None
            res_kv_fin_q: torch.Tensor | None = None
            res_k: torch.Tensor | None = None
            res_v: torch.Tensor | None = None
            if n_rem_cap > 0:
                rem_mask_all = summ["rem_mask"]
                page_tok_idx = summ["page_tok_idx"]
                page_is_cand = summ["page_is_cand"]
                page_valid = summ["page_valid"]
                res_k = summ["page_res_k"]
                res_v = summ["page_res_v"]
                assert rem_mask_all is not None and page_tok_idx is not None
                assert page_is_cand is not None and page_valid is not None
                p_tok_q = page_tok_idx.reshape(bsz, 1, n_rem_cap * page_sz).expand(bsz, h_q, n_rem_cap * page_sz)
                p_kv_fin = kv_fin_q.gather(2, p_tok_q).reshape(bsz, h_q, n_rem_cap, page_sz)
                pg_cand_kv_fin_q = (
                    page_valid.unsqueeze(1) & ((~page_is_cand.unsqueeze(1)) | p_kv_fin).all(dim=-1)
                )  # [B, H_q, N_p]
                res_kv_fin_q = pg_cand_kv_fin_q
                res_valid_q = self._expand_heads(summ["page_res_valid"], h_q)
                res_comp_q = self._expand_heads(summ["page_res_is_compressed"], h_q)
                res_cnt_q = self._expand_heads(summ["page_res_count"], h_q)
                res_mult_q = torch.where(res_comp_q, res_cnt_q.clamp(min=1).to(dtype=torch.float32), one_0)
                if k_out_cap > 0:
                    out_valid_q = self._expand_heads(summ["page_outlier_valid"], h_q)  # [B, H_q, N_p, K_out]
                    out_kv_fin_q = pg_cand_kv_fin_q.unsqueeze(-1).expand(bsz, h_q, n_rem_cap, k_out_cap).reshape(
                        bsz, h_q, n_rem_cap * k_out_cap
                    )
                    out_k_flat = summ["page_outlier_k"].reshape(bsz, h_k, n_rem_cap * k_out_cap, d_k)
                    h_eff = int(summ["page_outlier_v"].size(1))
                    out_v_flat = summ["page_outlier_v"].reshape(bsz, h_eff, n_rem_cap * k_out_cap, d_v)

            beta_4d = beta_clean.view(1, h_q, 1, 1)
            bias_4d = bias_clean.view(1, h_q, 1, 1)
            cal_fin_4d = cal_fin.view(1, h_q, 1, 1)

            l_vis_max = min(seqlen, win_sz + page_sz - 1)
            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            y_chunks: list[torch.Tensor] = []

            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                q_sub = qt_sc[:, :, t0:t1, :]  # [B, H_q, Q, d_k]

                # 1. Exact local window `[rem_end[b, t], t]`
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q, K_loc]
                s_loc = self._gqa_qk_matmul(q_sub, k_bh[:, :, k0:t1, :])
                loc_ok = ((~vis_m) | (kv_fin_q[:, :, k0:t1].unsqueeze(-2) & torch.isfinite(s_loc.detach()))).all(dim=-1)
                m_shift = torch.where(vis_m, s_loc.detach(), neg_inf_0).amax(dim=-1)
                query_ok = q_fin_tok[:, :, t0:t1] & loc_ok

                # 2. Protected per-document remote sink prefix singletons
                s_sink: torch.Tensor | None = None
                sink_m_sub: torch.Tensor | None = None
                if n_sink_cap > 0:
                    assert sink_mask_all is not None and sink_k is not None and sink_kv_fin_q is not None
                    sink_m_sub = sink_mask_all[:, t0:t1, :].unsqueeze(1)  # [B, 1, Q, N_s]
                    s_sink = self._gqa_qk_matmul(q_sub, sink_k)
                    sink_ok = ((~sink_m_sub) | (sink_kv_fin_q.unsqueeze(-2) & torch.isfinite(s_sink.detach()))).all(
                        dim=-1
                    )
                    m_sink = torch.where(sink_m_sub, s_sink.detach(), neg_inf_0).amax(dim=-1)
                    m_shift = torch.maximum(m_shift, m_sink)
                    query_ok = query_ok & sink_ok

                # 3. Per-page static outlier singletons
                s_out: torch.Tensor | None = None
                out_m_sub: torch.Tensor | None = None
                if n_rem_cap > 0 and k_out_cap > 0:
                    assert rem_mask_all is not None and out_valid_q is not None
                    assert out_k_flat is not None and out_kv_fin_q is not None
                    out_m_sub = (
                        rem_mask_all[:, t0:t1, :].view(bsz, 1, q_len, n_rem_cap, 1) & out_valid_q.unsqueeze(2)
                    ).reshape(bsz, h_q, q_len, n_rem_cap * k_out_cap)
                    s_out = self._gqa_qk_matmul(q_sub, out_k_flat)
                    out_ok = ((~out_m_sub) | (out_kv_fin_q.unsqueeze(-2) & torch.isfinite(s_out.detach()))).all(dim=-1)
                    m_out = torch.where(out_m_sub, s_out.detach(), neg_inf_0).amax(dim=-1)
                    m_shift = torch.maximum(m_shift, m_out)
                    query_ok = query_ok & out_ok

                # 4. Per-page residual groups (compressed if n_g > 1, exact singleton if n_g == 1)
                # Mask inactive/nonfinite raw scores BEFORE beta*m+b (B3!) and weight exp by n_g post-shift (B4!).
                s_res: torch.Tensor | None = None
                res_m_sub: torch.Tensor | None = None
                if n_rem_cap > 0:
                    assert rem_mask_all is not None and res_valid_q is not None and res_comp_q is not None
                    assert res_k is not None and res_mult_q is not None and res_kv_fin_q is not None
                    res_m_sub = rem_mask_all[:, t0:t1, :].unsqueeze(1) & res_valid_q.unsqueeze(2)  # [B, H_q, Q, N_p]
                    r_comp_sub = res_m_sub & res_comp_q.unsqueeze(2)
                    m_res_raw = self._gqa_qk_matmul(q_sub, res_k)
                    m_res_fin = torch.isfinite(m_res_raw.detach())
                    m_res_comp_safe = torch.where(r_comp_sub & m_res_fin, m_res_raw, zero_0)
                    m_res_sing_safe = torch.where(res_m_sub & (~r_comp_sub) & m_res_fin, m_res_raw, zero_0)
                    a_res_cal = beta_4d * m_res_comp_safe + bias_4d
                    s_res = torch.where(r_comp_sub, a_res_cal, m_res_sing_safe)
                    res_cal_ok = (~r_comp_sub) | cal_fin_4d
                    res_ok = (
                        (~res_m_sub)
                        | (res_kv_fin_q.unsqueeze(-2) & res_cal_ok & m_res_fin & torch.isfinite(s_res.detach()))
                    ).all(dim=-1)
                    m_res = torch.where(res_m_sub, s_res.detach(), neg_inf_0).amax(dim=-1)
                    m_shift = torch.maximum(m_shift, m_res)
                    query_ok = query_ok & res_ok

                query_ok = query_ok & torch.isfinite(m_shift)
                m_shift_safe = torch.where(query_ok, m_shift, zero_0).detach()
                q_ok_e = query_ok.unsqueeze(-1)
                ms_e = m_shift_safe.unsqueeze(-1)

                # Exact post-shift multiplicity weights + convex normalization `p = w / z` before `matmul(p, v)`:
                # strictly overflow-free up to ~FLT_MAX with ZERO global v_scale causal/cross-doc coupling (B2/B4)!
                loc_eval = vis_m & q_ok_e
                w_loc = torch.where(loc_eval, torch.exp(torch.where(loc_eval, s_loc - ms_e, zero_0)), zero_0)
                z_tot = w_loc.sum(dim=-1)

                w_sink: torch.Tensor | None = None
                if n_sink_cap > 0:
                    assert s_sink is not None and sink_m_sub is not None
                    sink_eval = sink_m_sub & q_ok_e
                    w_sink = torch.where(sink_eval, torch.exp(torch.where(sink_eval, s_sink - ms_e, zero_0)), zero_0)
                    z_tot = z_tot + w_sink.sum(dim=-1)

                w_out: torch.Tensor | None = None
                if n_rem_cap > 0 and k_out_cap > 0:
                    assert s_out is not None and out_m_sub is not None
                    out_eval = out_m_sub & q_ok_e
                    w_out = torch.where(out_eval, torch.exp(torch.where(out_eval, s_out - ms_e, zero_0)), zero_0)
                    z_tot = z_tot + w_out.sum(dim=-1)

                w_res: torch.Tensor | None = None
                if n_rem_cap > 0:
                    assert s_res is not None and res_m_sub is not None and res_mult_q is not None
                    res_eval = res_m_sub & q_ok_e
                    w_res = torch.where(
                        res_eval,
                        res_mult_q.unsqueeze(2) * torch.exp(torch.where(res_eval, s_res - ms_e, zero_0)),
                        zero_0,
                    )
                    z_tot = z_tot + w_res.sum(dim=-1)

                z_valid = query_ok & torch.isfinite(z_tot.detach()) & (z_tot.detach() > 0.0)
                # Detached denominator `c = detach(Z) >= 1` turns `num_norm = sum (w_j / c) v_j` into a
                # true convex combination (overflow-free up to ~FLT_MAX, ZERO global v_scale!) while
                # keeping exact `dL/dZ = -(grad_y . y) / Z` and routing `grad_w` straight to WhereBackward0
                # (preventing future `1e30` * earlier `1e9` MulBackward0 `Inf * 0 = NaN`, B2!).
                inv_z_det = torch.where(z_valid, one_0 / torch.where(z_valid, z_tot.detach(), one_0), one_0)
                inv_z_det_e = inv_z_det.unsqueeze(-1)
                num_norm = self._gqa_wv_matmul(w_loc * inv_z_det_e, v_bh[:, :, k0:t1, :])
                if n_sink_cap > 0:
                    assert w_sink is not None and sink_v is not None
                    num_norm = num_norm + self._gqa_wv_matmul(w_sink * inv_z_det_e, sink_v)
                if n_rem_cap > 0 and k_out_cap > 0:
                    assert w_out is not None and out_v_flat is not None
                    num_norm = num_norm + self._gqa_wv_matmul(w_out * inv_z_det_e, out_v_flat)
                if n_rem_cap > 0:
                    assert w_res is not None and res_v is not None
                    num_norm = num_norm + self._gqa_wv_matmul(w_res * inv_z_det_e, res_v)

                z_norm = torch.where(z_valid, z_tot * inv_z_det, one_0)
                y_sub = torch.where(z_valid.unsqueeze(-1), num_norm / z_norm.unsqueeze(-1), nan_0)
                y_chunks.append(y_sub)

            y_all = y_chunks[0] if len(y_chunks) == 1 else torch.cat(y_chunks, dim=2)
            out_final = y_all.to(dtype=orig_dtype).permute(0, 2, 1, 3)
        return out_final, {"mode": "grouped_paged"}

    def _compute_grouped_paged(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seg_ids: torch.Tensor | None,
        *,
        need_cert: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Certified Unified Grouped-Paged Estimator (`attn_mode="grouped_paged"`, Chord v7.3).

        Supports native GQA (`H_q % H_k == 0`, `H_q % H_v == 0`, including `H_v == 1`) and
        arbitrary value head width `d_v` (`v: [B, T, H_v, d_v]` -> `out: [B, T, H_q, d_v]`).
        - Fast path (`need_cert=False` and `q.dtype != float64`): dispatches to
          `_compute_grouped_paged_fast_fp32` (100% static-shape GPU, CUDAGraph-capturable).
        - Certified path (`need_cert=True` or `q.dtype == float64`): evaluates in exact FP64
          with flush-independent bit-level input validation and computes BOTH Lean 4 sound
          bounds — global `closedPages` (`2 M_shift tanh(d / 2)`) and sharper page-sensitive
          `ratioCert` (`sum_g e_g / sum_g L_g`) — taking `min(closedPages, ratioCert)` plus
          conservative Higham FP64 + output-cast rounding enclosure `eps_fp` (failing closed
          to `+inf` on subnormals/nonfinites). ZERO `.cpu()`/`.item()`/`nonzero` calls!
        """
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                f"_compute_grouped_paged expects 4D (q, k, v), got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
            )
        bsz, seqlen, h_q, d_k = q.shape
        h_k = int(k.size(2))
        h_v = int(v.size(2))
        d_v = int(v.size(3))
        if d_k <= 0 or d_v <= 0:
            raise ValueError(f"Head dims must be > 0, got d_k={d_k}, d_v={d_v}")
        if h_q != self.num_q_heads:
            raise ValueError(f"q head count {h_q} != num_q_heads {self.num_q_heads}")
        if k.size(0) != bsz or k.size(1) != seqlen or int(k.size(3)) != d_k:
            raise ValueError(f"k shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
        if v.size(0) != bsz or v.size(1) != seqlen:
            raise ValueError(f"v shape {tuple(v.shape)} incompatible with q[:2] {(bsz, seqlen)}")
        if h_k <= 0 or (h_q % h_k != 0) or h_v <= 0 or (h_q % h_v != 0):
            raise ValueError(f"Incompatible GQA head counts: H_q={h_q}, H_k={h_k}, H_v={h_v}")

        orig_dtype = q.dtype
        device = q.device
        if (not need_cert) and orig_dtype != torch.float64:
            return self._compute_grouped_paged_fast_fp32(q, k, v, seg_ids)

        if seqlen == 0:
            empty_eps = torch.empty((bsz, 0, h_q), device=device, dtype=torch.float64)
            return torch.empty((bsz, 0, h_q, d_v), device=device, dtype=orig_dtype), {
                "mode": "grouped_paged",
                "eps_r": empty_eps,
                "eps_r_closed_pages": empty_eps,
                "eps_r_ratio_cert": empty_eps,
                "eps_r_max": 0.0,
                "eps_r_analytical_max": 0.0,
                "eps_r_fp_max": 0.0,
                "all_certified": True,
                "tol_satisfied": True,
                "opened_pages": 0,
                "total_remote_pages": 0,
            }

        scale = 1.0 / math.sqrt(float(d_k))
        u64 = 1.1102230246251565e-16
        tiny64 = float(torch.finfo(torch.float64).tiny)
        sqrt_dv = math.sqrt(float(d_v))
        g_dk6 = _gamma_f64(d_k + 6)
        g_dv6 = _gamma_f64(d_v + 6)
        page_sz = self.page_size
        win_sz = self.window_size
        g_pk = _gamma_f64(page_sz + 4)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q_raw_bh = q.permute(0, 2, 1, 3)  # [B, H_q, T, d_k]
            k_raw_bh = k.permute(0, 2, 1, 3)  # [B, H_k, T, d_k]
            v_raw_bh = v.permute(0, 2, 1, 3)  # [B, H_v, T, d_v]

            qd = q_raw_bh.to(dtype=torch.float64)
            kd = k_raw_bh.to(dtype=torch.float64)
            vd = v_raw_bh.to(dtype=torch.float64)
            beta_src = self.grouped_page_beta.to(device=device)
            bias_src = self.grouped_page_bias.to(device=device)
            beta_d = beta_src.to(dtype=torch.float64)
            bias_d = bias_src.to(dtype=torch.float64)

            qd_fin_el = torch.isfinite(qd.detach())
            kd_fin_el = torch.isfinite(kd.detach())
            vd_fin_el = torch.isfinite(vd.detach())
            qd_raw_sc_det = qd.detach() * scale
            qt_sc_fin_el = qd_fin_el & torch.isfinite(qd_raw_sc_det)

            qd_clean = torch.where(qt_sc_fin_el, qd, torch.zeros_like(qd))
            kd_clean = torch.where(kd_fin_el, kd, torch.zeros_like(kd))
            vd_clean = torch.where(vd_fin_el, vd, torch.zeros_like(vd))
            beta_clean = torch.where(torch.isfinite(beta_d.detach()), beta_d, torch.ones_like(beta_d))
            bias_clean = torch.where(torch.isfinite(bias_d.detach()), bias_d, torch.zeros_like(bias_d))

            qt_sc = qd_clean * scale
            q_norm_t = _scaled_l2_norm(qt_sc, dim=-1)  # [B, H_q, T]

            summ = self.build_grouped_paged_summaries(
                kd_clean.permute(0, 2, 1, 3),
                vd_clean.permute(0, 2, 1, 3),
                seg_ids,
            )
            doc_pos = summ["doc_pos"]  # [B, T]
            rem_end = summ["rem_end"]  # [B, T]
            n_rem_cap = int(summ["n_rem_cap"])
            n_sink_cap = int(summ["n_sink_cap"])
            k_out_cap = int(summ["k_out_cap"])

            inf_0 = torch.full((), float("inf"), device=device, dtype=torch.float64)
            neg_inf_0 = torch.full((), float("-inf"), device=device, dtype=torch.float64)
            zero_0 = torch.zeros((), device=device, dtype=torch.float64)
            one_0 = torch.ones((), device=device, dtype=torch.float64)
            nan_0 = torch.full((), float("nan"), device=device, dtype=torch.float64)

            with torch.no_grad():
                # Flush-independent bit-pattern validation BEFORE float operations (B2/B7).
                q_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(q_raw_bh).any(dim=-1)  # [B, H_q, T]
                k_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(k_raw_bh).any(dim=-1)  # [B, H_k, T]
                v_raw_bad_tok = _ieee_subnormal_or_nonfinite_mask(v_raw_bh).any(dim=-1)  # [B, H_v, T]
                beta_raw_bad = _ieee_subnormal_or_nonfinite_mask(beta_src)  # [H_q]
                bias_raw_bad = _ieee_subnormal_or_nonfinite_mask(bias_src)  # [H_q]

                qd_det = qd.detach()
                kd_det = kd.detach()
                vd_det = vd.detach()
                kd_det_clean = kd_clean.detach()
                vd_det_clean = vd_clean.detach()
                qt_sc_det_clean = qt_sc.detach()

                k_tok_safe = (~k_raw_bad_tok) & _safe_normal_mask_f64(kd_det).all(dim=-1)  # [B, H_k, T]
                v_tok_safe = (~v_raw_bad_tok) & _safe_normal_mask_f64(vd_det).all(dim=-1)  # [B, H_v, T]
                kv_tok_safe_q = self._expand_heads(k_tok_safe, h_q) & self._expand_heads(v_tok_safe, h_q)  # [B, H_q, T]
                v_tok_norms = _scaled_l2_norm(vd_det_clean, dim=-1)  # [B, H_v, T]
                v_tok_norms_q = self._expand_heads(v_tok_norms, h_q)

                q_raw_safe = (~q_raw_bad_tok) & _safe_normal_mask_f64(qd_det).all(dim=-1)
                q_sc_safe = _safe_normal_mask_f64(qd_raw_sc_det).all(dim=-1) & (
                    (qd_det == 0.0) == (qd_raw_sc_det == 0.0)
                ).all(dim=-1)
                q_norm_det = q_norm_t.detach()
                q_norm_safe = q_raw_safe & q_sc_safe & _safe_normal_mask_f64(q_norm_det)
                q_norm_ub = torch.where(q_norm_safe, q_norm_det * (1.0 + 2.0 * g_dk6), inf_0)  # [B, H_q, T]

                beta_det = beta_d.detach()
                bias_det = bias_d.detach()
                cal_safe = (
                    (~beta_raw_bad)
                    & (~bias_raw_bad)
                    & _safe_normal_mask_f64(beta_det)
                    & _safe_normal_mask_f64(bias_det)
                )  # [H_q]

                # Bounded-memory exact or triangle-bound shift-invariant ||v_j - v_t||_2 helper state
                exact_v_diff = (bsz * h_v * seqlen * seqlen * d_v) <= 4_000_000
                v_diff_all: torch.Tensor | None = None
                v_pad_loc: torch.Tensor | None = None
                l_vis_max = min(seqlen, win_sz + page_sz - 1)
                if exact_v_diff:
                    v_diff_all = _scaled_l2_norm(
                        vd_det_clean.unsqueeze(-3) - vd_det_clean.unsqueeze(-2), dim=-1
                    )  # [B, H_v, T_q, T_k]
                else:
                    if l_vis_max > 1:
                        v_pad_loc = torch.cat(
                            (
                                torch.zeros((bsz, h_v, l_vis_max - 1, d_v), device=device, dtype=torch.float64),
                                vd_det_clean,
                            ),
                            dim=2,
                        )
                    else:
                        v_pad_loc = vd_det_clean

                # Precompute sink & remote-page certificate geometry
                sink_safe_q: torch.Tensor | None = None
                sink_v_norms_q: torch.Tensor | None = None
                sink_mask_all: torch.Tensor | None = None
                sink_tok_idx: torch.Tensor | None = None
                sink_k: torch.Tensor | None = None
                sink_v: torch.Tensor | None = None
                if n_sink_cap > 0:
                    sink_tok_idx = summ["sink_tok_idx"]
                    sink_mask_all = summ["sink_mask"]
                    sink_k = summ["sink_k"]
                    sink_v = summ["sink_v"]
                    assert sink_tok_idx is not None and sink_mask_all is not None and sink_v is not None
                    s_tok_q = sink_tok_idx.unsqueeze(1).expand(bsz, h_q, n_sink_cap)
                    sink_safe_q = kv_tok_safe_q.gather(2, s_tok_q)
                    sink_v_norms_q = self._expand_heads(_scaled_l2_norm(sink_v.detach(), dim=-1), h_q)

                rem_mask_all: torch.Tensor | None = None
                out_valid_q: torch.Tensor | None = None
                out_safe_q: torch.Tensor | None = None
                out_k_flat: torch.Tensor | None = None
                out_v_flat: torch.Tensor | None = None
                out_v_norms_q: torch.Tensor | None = None
                res_valid_q: torch.Tensor | None = None
                res_comp_q: torch.Tensor | None = None
                res_cnt_f_q: torch.Tensor | None = None
                res_mult_q: torch.Tensor | None = None
                res_safe_q: torch.Tensor | None = None
                res_k: torch.Tensor | None = None
                res_v: torch.Tensor | None = None
                res_v_norms_q: torch.Tensor | None = None
                k_cand_abs_max: torch.Tensor | None = None
                pg_cand_vmax_q: torch.Tensor | None = None
                r_k_ub_q: torch.Tensor | None = None
                k_cent_res_ub_q: torch.Tensor | None = None
                r_v_ub_q: torch.Tensor | None = None
                v_cent_res_ub_q: torch.Tensor | None = None
                pg_tok_idx_saved: torch.Tensor | None = None
                pg_is_cand_saved: torch.Tensor | None = None

                if n_rem_cap > 0:
                    rem_mask_all = summ["rem_mask"]
                    page_tok_idx = summ["page_tok_idx"]
                    page_is_cand = summ["page_is_cand"]
                    page_valid = summ["page_valid"]
                    page_res_mask = summ["page_res_mask"]
                    page_res_count = summ["page_res_count"]
                    page_res_is_comp = summ["page_res_is_compressed"]
                    res_k = summ["page_res_k"]
                    res_v = summ["page_res_v"]
                    pg_tok_idx_saved = page_tok_idx
                    pg_is_cand_saved = page_is_cand
                    assert rem_mask_all is not None and page_tok_idx is not None
                    assert page_is_cand is not None and page_valid is not None
                    assert page_res_mask is not None and page_res_count is not None and page_res_is_comp is not None
                    assert res_k is not None and res_v is not None

                    h_eff = int(res_v.size(1))
                    page_tok_flat = page_tok_idx.reshape(bsz, n_rem_cap * page_sz)
                    p_tok_q = page_tok_flat.unsqueeze(1).expand(bsz, h_q, n_rem_cap * page_sz)
                    p_kv_safe = kv_tok_safe_q.gather(2, p_tok_q).reshape(bsz, h_q, n_rem_cap, page_sz)
                    pg_cand_safe_q = (
                        page_valid.unsqueeze(1) & ((~page_is_cand.unsqueeze(1)) | p_kv_safe).all(dim=-1)
                    )  # [B, H_q, N_p]

                    # Gather page keys & values for radius + centroid-residual enclosures
                    kp_det = kd_det_clean.gather(
                        2, page_tok_flat.view(bsz, 1, n_rem_cap * page_sz, 1).expand(bsz, h_k, n_rem_cap * page_sz, d_k)
                    ).reshape(bsz, h_k, n_rem_cap, page_sz, d_k)
                    kp_det = torch.where(page_valid.view(bsz, 1, n_rem_cap, 1, 1), kp_det, zero_0)
                    vd_eff = self._expand_heads(vd_det_clean, h_eff)
                    vp_det = vd_eff.gather(
                        2,
                        page_tok_flat.view(bsz, 1, n_rem_cap * page_sz, 1).expand(
                            bsz, h_eff, n_rem_cap * page_sz, d_v
                        ),
                    ).reshape(bsz, h_eff, n_rem_cap, page_sz, d_v)
                    vp_det = torch.where(page_valid.view(bsz, 1, n_rem_cap, 1, 1), vp_det, zero_0)

                    # Elementwise max |k| across non-sink candidates for dense score-rounding upper bound
                    k_cand_abs_max = torch.where(
                        page_is_cand.view(bsz, 1, n_rem_cap, page_sz, 1), kp_det.abs(), zero_0
                    ).amax(dim=-2)  # [B, H_k, N_p, d_k]
                    vp_norms = _scaled_l2_norm(vp_det, dim=-1)  # [B, H_eff, N_p, P]
                    pg_cand_vmax_q = self._expand_heads(
                        torch.where(page_is_cand.unsqueeze(1), vp_norms, zero_0).amax(dim=-1), h_q
                    )  # [B, H_q, N_p]

                    # Residual group key radius r_k_ub and centroid residual k_cent_res_ub
                    kp_res_diff = torch.where(
                        page_res_mask.unsqueeze(-1), kp_det - res_k.detach().unsqueeze(-2), zero_0
                    )
                    k_res_max_norm = torch.where(page_res_mask, _scaled_l2_norm(kp_det, dim=-1), zero_0).amax(dim=-1)
                    r_k_raw = _scaled_l2_norm(kp_res_diff, dim=-1).amax(dim=-1)
                    r_k_ub_c = (r_k_raw + 2.0 * g_pk * k_res_max_norm) * (1.0 + 2.0 * g_dk6)
                    r_k_ok = (
                        _safe_normal_mask_f64(res_k.detach()).all(dim=-1)
                        & _safe_normal_mask_f64(k_res_max_norm)
                        & _safe_normal_mask_f64(r_k_ub_c)
                    )
                    r_k_ub_k = torch.where(page_res_is_comp, torch.where(r_k_ok, r_k_ub_c, inf_0), zero_0)
                    n_res_f_k = page_res_count.clamp(min=1).to(dtype=torch.float64)
                    k_cent_raw = _scaled_l2_norm(kp_res_diff.sum(dim=-2), dim=-1) / n_res_f_k
                    k_cent_c = (k_cent_raw + 2.0 * g_pk * k_res_max_norm) * (1.0 + 2.0 * g_dk6)
                    k_cent_ub_k = torch.where(
                        page_res_is_comp,
                        torch.where(r_k_ok & _safe_normal_mask_f64(k_cent_c), k_cent_c, inf_0),
                        zero_0,
                    )

                    # Residual group value radius r_v_ub and centroid residual v_cent_res_ub
                    res_mask_eff = self._expand_heads(page_res_mask, h_eff)
                    res_comp_eff = self._expand_heads(page_res_is_comp, h_eff)
                    n_res_f_eff = self._expand_heads(page_res_count, h_eff).clamp(min=1).to(dtype=torch.float64)
                    vp_res_diff = torch.where(
                        res_mask_eff.unsqueeze(-1), vp_det - res_v.detach().unsqueeze(-2), zero_0
                    )
                    v_res_max_norm = torch.where(res_mask_eff, vp_norms, zero_0).amax(dim=-1)
                    r_v_raw = _scaled_l2_norm(vp_res_diff, dim=-1).amax(dim=-1)
                    r_v_ub_c = (r_v_raw + 2.0 * g_pk * v_res_max_norm) * (1.0 + 2.0 * g_dv6)
                    r_v_ok = (
                        _safe_normal_mask_f64(res_v.detach()).all(dim=-1)
                        & _safe_normal_mask_f64(v_res_max_norm)
                        & _safe_normal_mask_f64(r_v_ub_c)
                    )
                    r_v_ub_eff = torch.where(res_comp_eff, torch.where(r_v_ok, r_v_ub_c, inf_0), zero_0)
                    v_cent_raw = _scaled_l2_norm(vp_res_diff.sum(dim=-2), dim=-1) / n_res_f_eff
                    v_cent_c = (v_cent_raw + 2.0 * g_pk * v_res_max_norm) * (1.0 + 2.0 * g_dv6)
                    v_cent_ub_eff = torch.where(
                        res_comp_eff,
                        torch.where(r_v_ok & _safe_normal_mask_f64(v_cent_c), v_cent_c, inf_0),
                        zero_0,
                    )

                    r_k_ub_q = self._expand_heads(r_k_ub_k, h_q)
                    k_cent_res_ub_q = self._expand_heads(k_cent_ub_k, h_q)
                    r_v_ub_q = self._expand_heads(r_v_ub_eff, h_q)
                    v_cent_res_ub_q = self._expand_heads(v_cent_ub_eff, h_q)

                    res_valid_q = self._expand_heads(summ["page_res_valid"], h_q)
                    res_comp_q = self._expand_heads(page_res_is_comp, h_q)
                    res_cnt_f_q = self._expand_heads(page_res_count, h_q).clamp(min=1).to(dtype=torch.float64)
                    res_mult_q = torch.where(res_comp_q, res_cnt_f_q, one_0)
                    res_v_norms_q = self._expand_heads(_scaled_l2_norm(res_v.detach(), dim=-1), h_q)
                    res_safe_q = (
                        pg_cand_safe_q
                        & self._expand_heads(r_k_ok, h_q)
                        & self._expand_heads(r_v_ok, h_q)
                        & _safe_normal_mask_f64(res_v_norms_q)
                    )

                    if k_out_cap > 0:
                        out_valid_q = self._expand_heads(summ["page_outlier_valid"], h_q)
                        out_safe_q = pg_cand_safe_q.unsqueeze(-1).expand(bsz, h_q, n_rem_cap, k_out_cap).reshape(
                            bsz, h_q, n_rem_cap * k_out_cap
                        )
                        out_v_det_flat = summ["page_outlier_v"].detach().reshape(bsz, h_eff, n_rem_cap * k_out_cap, d_v)
                        out_v_norms_q = self._expand_heads(_scaled_l2_norm(out_v_det_flat, dim=-1), h_q)

            if n_rem_cap > 0 and k_out_cap > 0:
                out_k_flat = summ["page_outlier_k"].reshape(bsz, h_k, n_rem_cap * k_out_cap, d_k)
                h_eff_o = int(summ["page_outlier_v"].size(1))
                out_v_flat = summ["page_outlier_v"].reshape(bsz, h_eff_o, n_rem_cap * k_out_cap, d_v)

            # Operation-count FP64 Higham rounding factors per query (exact partition size = doc_pos + 1)
            n_ops_all = (doc_pos + 1 + d_v + 24).unsqueeze(1).expand(bsz, h_q, seqlen)
            g_den_all = 2.0 * _gamma_f64_tensor(n_ops_all + 8)
            g_num_all = 2.0 * _gamma_f64_tensor(n_ops_all + d_v + 12)
            n_ops_tiny_all = n_ops_all.to(dtype=torch.float64) * tiny64 * sqrt_dv

            beta_4d = beta_clean.view(1, h_q, 1, 1)
            bias_4d = bias_clean.view(1, h_q, 1, 1)
            beta_det_4d = beta_clean.detach().view(1, h_q, 1, 1)
            bias_det_4d = bias_clean.detach().view(1, h_q, 1, 1)
            cal_safe_4d = cal_safe.view(1, h_q, 1, 1)

            q_blk = seqlen if seqlen <= 512 else max(256, l_vis_max)
            q_vd_blk = max(1, 4_000_000 // max(1, bsz * h_v * max(1, l_vis_max) * d_v))
            q_rp_blk = max(1, 4_000_000 // max(1, bsz * h_q * max(1, n_rem_cap) * d_v))

            y_out_chunks: list[torch.Tensor] = []
            eps_r_chunks: list[torch.Tensor] = []
            eps_alg_chunks: list[torch.Tensor] = []
            eps_fp_chunks: list[torch.Tensor] = []
            eps_closed_chunks: list[torch.Tensor] = []
            eps_ratio_chunks: list[torch.Tensor] = []

            for t0 in range(0, seqlen, q_blk):
                t1 = min(seqlen, t0 + q_blk)
                k0 = max(0, t0 - (win_sz + page_sz - 2))
                q_len = t1 - t0
                k_len = t1 - k0
                q_sub = qt_sc[:, :, t0:t1, :]  # [B, H_q, Q, d_k]
                q_sub_abs = qt_sc_det_clean[:, :, t0:t1, :].abs()
                qn_ub_sub = q_norm_ub[:, :, t0:t1]  # [B, H_q, Q]

                # 1. Local exact window `[rem_end[b, t], t]`
                j_idx = torch.arange(k0, t1, device=device, dtype=torch.long)
                t_sub = torch.arange(t0, t1, device=device, dtype=torch.long)
                vis_m = (
                    (j_idx.view(1, 1, k_len) >= rem_end[:, t0:t1].unsqueeze(-1))
                    & (j_idx.view(1, 1, k_len) <= t_sub.view(1, q_len, 1))
                ).unsqueeze(1)  # [B, 1, Q, K_loc]
                s_loc = self._gqa_qk_matmul(q_sub, kd_clean[:, :, k0:t1, :])
                with torch.no_grad():
                    s_loc_det = s_loc.detach()
                    loc_ok = (
                        (~vis_m)
                        | (kv_tok_safe_q[:, :, k0:t1].unsqueeze(-2) & torch.isfinite(s_loc_det))
                    ).all(dim=-1)
                    m_shift = torch.where(vis_m, s_loc_det, neg_inf_0).amax(dim=-1)
                    adot_loc = self._gqa_qk_matmul(q_sub_abs, kd_det_clean[:, :, k0:t1, :].abs())
                    max_abs_dot = torch.where(vis_m, adot_loc, zero_0).amax(dim=-1)
                    max_v_norm = torch.where(vis_m, v_tok_norms_q[:, :, k0:t1].unsqueeze(-2), zero_0).amax(dim=-1)
                    if exact_v_diff:
                        assert v_diff_all is not None
                        vd_loc_v = torch.where(vis_m, v_diff_all[:, :, t0:t1, k0:t1], zero_0).amax(dim=-1)
                        max_v_diff = self._expand_heads(vd_loc_v, h_q)
                    else:
                        assert v_pad_loc is not None
                        vd_parts: list[torch.Tensor] = []
                        offs_w = torch.arange(l_vis_max, device=device, dtype=torch.long).view(1, 1, l_vis_max)
                        for s0 in range(t0, t1, q_vd_blk):
                            s1 = min(t1, s0 + q_vd_blk)
                            q_s = s1 - s0
                            v_win_s = v_pad_loc[:, :, s0 : s1 + l_vis_max - 1, :].unfold(2, l_vis_max, 1).permute(
                                0, 1, 2, 4, 3
                            )
                            j_win_s = (
                                torch.arange(s0, s1, device=device, dtype=torch.long).view(1, q_s, 1)
                                - (l_vis_max - 1)
                                + offs_w
                            )
                            w_val_s = ((j_win_s >= rem_end[:, s0:s1].unsqueeze(-1)) & (j_win_s >= 0)).unsqueeze(1)
                            d_win_s = _scaled_l2_norm(
                                v_win_s - vd_det_clean[:, :, s0:s1, :].unsqueeze(-2), dim=-1
                            )
                            vd_parts.append(torch.where(w_val_s, d_win_s, zero_0).amax(dim=-1))
                        vd_loc_v = vd_parts[0] if len(vd_parts) == 1 else torch.cat(vd_parts, dim=2)
                        max_v_diff = self._expand_heads(vd_loc_v, h_q)
                    step_ok = q_norm_safe[:, :, t0:t1] & loc_ok

                # 2. Remote sinks
                s_sink: torch.Tensor | None = None
                sink_m_sub: torch.Tensor | None = None
                if n_sink_cap > 0:
                    assert sink_mask_all is not None and sink_k is not None and sink_safe_q is not None
                    assert sink_v_norms_q is not None and sink_tok_idx is not None and sink_v is not None
                    sink_m_sub = sink_mask_all[:, t0:t1, :].unsqueeze(1)  # [B, 1, Q, N_s]
                    s_sink = self._gqa_qk_matmul(q_sub, sink_k)
                    with torch.no_grad():
                        s_sink_det = s_sink.detach()
                        sink_ok = (
                            (~sink_m_sub) | (sink_safe_q.unsqueeze(-2) & torch.isfinite(s_sink_det))
                        ).all(dim=-1)
                        m_shift = torch.maximum(m_shift, torch.where(sink_m_sub, s_sink_det, neg_inf_0).amax(dim=-1))
                        adot_sink = self._gqa_qk_matmul(q_sub_abs, sink_k.detach().abs())
                        max_abs_dot = torch.maximum(max_abs_dot, torch.where(sink_m_sub, adot_sink, zero_0).amax(dim=-1))
                        max_v_norm = torch.maximum(
                            max_v_norm, torch.where(sink_m_sub, sink_v_norms_q.unsqueeze(-2), zero_0).amax(dim=-1)
                        )
                        if exact_v_diff:
                            assert v_diff_all is not None
                            st_v = sink_tok_idx.view(bsz, 1, 1, n_sink_cap).expand(bsz, h_v, q_len, n_sink_cap)
                            vd_s = torch.where(
                                sink_m_sub, v_diff_all[:, :, t0:t1, :].gather(-1, st_v), zero_0
                            ).amax(dim=-1)
                            max_v_diff = torch.maximum(max_v_diff, self._expand_heads(vd_s, h_q))
                        else:
                            q_sk_blk = max(1, 4_000_000 // max(1, bsz * h_v * n_sink_cap * d_v))
                            sv_v = vd_det_clean.gather(
                                2, sink_tok_idx.view(bsz, 1, n_sink_cap, 1).expand(bsz, h_v, n_sink_cap, d_v)
                            )
                            vd_sp: list[torch.Tensor] = []
                            for s0 in range(t0, t1, q_sk_blk):
                                s1 = min(t1, s0 + q_sk_blk)
                                d_s = _scaled_l2_norm(
                                    sv_v.unsqueeze(2) - vd_det_clean[:, :, s0:s1, :].unsqueeze(3), dim=-1
                                )
                                vd_sp.append(
                                    torch.where(sink_mask_all[:, s0:s1, :].unsqueeze(1), d_s, zero_0).amax(dim=-1)
                                )
                            vd_s = vd_sp[0] if len(vd_sp) == 1 else torch.cat(vd_sp, dim=2)
                            max_v_diff = torch.maximum(max_v_diff, self._expand_heads(vd_s, h_q))
                        step_ok = step_ok & sink_ok

                # 3. Per-page static outlier singletons
                s_out: torch.Tensor | None = None
                out_m_sub: torch.Tensor | None = None
                if n_rem_cap > 0 and k_out_cap > 0:
                    assert rem_mask_all is not None and out_valid_q is not None and out_safe_q is not None
                    assert out_k_flat is not None and out_v_flat is not None and out_v_norms_q is not None
                    out_m_sub = (
                        rem_mask_all[:, t0:t1, :].view(bsz, 1, q_len, n_rem_cap, 1) & out_valid_q.unsqueeze(2)
                    ).reshape(bsz, h_q, q_len, n_rem_cap * k_out_cap)
                    s_out = self._gqa_qk_matmul(q_sub, out_k_flat)
                    with torch.no_grad():
                        s_out_det = s_out.detach()
                        out_ok = (
                            (~out_m_sub) | (out_safe_q.unsqueeze(-2) & torch.isfinite(s_out_det))
                        ).all(dim=-1)
                        m_shift = torch.maximum(m_shift, torch.where(out_m_sub, s_out_det, neg_inf_0).amax(dim=-1))
                        step_ok = step_ok & out_ok

                # 4. Per-page residual groups (compressed if n_g > 1, exact singleton if n_g == 1)
                s_res: torch.Tensor | None = None
                m_res_raw: torch.Tensor | None = None
                a_res_cal: torch.Tensor | None = None
                res_m_sub: torch.Tensor | None = None
                r_comp_sub: torch.Tensor | None = None
                adot_res: torch.Tensor | None = None
                if n_rem_cap > 0:
                    assert rem_mask_all is not None and res_valid_q is not None and res_comp_q is not None
                    assert res_k is not None and res_v is not None and res_mult_q is not None and res_safe_q is not None
                    assert k_cand_abs_max is not None and pg_cand_vmax_q is not None
                    assert pg_tok_idx_saved is not None and pg_is_cand_saved is not None
                    assert r_v_ub_q is not None
                    rem_sub = rem_mask_all[:, t0:t1, :]  # [B, Q, N_p]
                    res_m_sub = rem_sub.unsqueeze(1) & res_valid_q.unsqueeze(2)  # [B, H_q, Q, N_p]
                    r_comp_sub = res_m_sub & res_comp_q.unsqueeze(2)
                    m_res_raw = self._gqa_qk_matmul(q_sub, res_k)
                    m_res_fin = torch.isfinite(m_res_raw.detach())
                    # Zero inactive/nonfinite raw scores BEFORE beta*m+b (prevents 0.0*Inf=NaN in dbeta, B3!)
                    m_res_comp_safe = torch.where(r_comp_sub & m_res_fin, m_res_raw, zero_0)
                    m_res_sing_safe = torch.where(res_m_sub & (~r_comp_sub) & m_res_fin, m_res_raw, zero_0)
                    a_res_cal = beta_4d * m_res_comp_safe + bias_4d
                    s_res = torch.where(r_comp_sub, a_res_cal, m_res_sing_safe)
                    with torch.no_grad():
                        s_res_det = s_res.detach()
                        m_res_det = m_res_raw.detach()
                        res_cal_ok = (~r_comp_sub) | cal_safe_4d
                        res_ok = (
                            (~res_m_sub)
                            | (
                                res_safe_q.unsqueeze(-2)
                                & res_cal_ok
                                & m_res_fin
                                & torch.isfinite(s_res_det)
                            )
                        ).all(dim=-1)
                        m_shift = torch.maximum(m_shift, torch.where(res_m_sub, s_res_det, neg_inf_0).amax(dim=-1))
                        # Dense max |q_sc| . |k_j| across all non-sink candidate tokens in active remote pages
                        adot_cand = self._gqa_qk_matmul(q_sub_abs, k_cand_abs_max)
                        adot_res = self._gqa_qk_matmul(q_sub_abs, res_k.detach().abs())
                        rem_h_sub = rem_sub.unsqueeze(1)
                        max_abs_dot = torch.maximum(
                            max_abs_dot, torch.where(rem_h_sub, adot_cand, zero_0).amax(dim=-1)
                        )
                        max_v_norm = torch.maximum(
                            max_v_norm, torch.where(rem_h_sub, pg_cand_vmax_q.unsqueeze(-2), zero_0).amax(dim=-1)
                        )
                        if exact_v_diff:
                            assert v_diff_all is not None
                            pt_flat = pg_tok_idx_saved.reshape(bsz, 1, 1, n_rem_cap * page_sz).expand(
                                bsz, h_v, q_len, n_rem_cap * page_sz
                            )
                            vd_p = v_diff_all[:, :, t0:t1, :].gather(-1, pt_flat).reshape(
                                bsz, h_v, q_len, n_rem_cap, page_sz
                            )
                            cand_vis_p = rem_sub.view(bsz, 1, q_len, n_rem_cap, 1) & pg_is_cand_saved.view(
                                bsz, 1, 1, n_rem_cap, page_sz
                            )
                            vd_rem = torch.where(cand_vis_p, vd_p, zero_0).amax(dim=(-2, -1))
                            max_v_diff = torch.maximum(max_v_diff, self._expand_heads(vd_rem, h_q))
                        else:
                            # Large-workload bounded-memory shift-invariant bound:
                            # exact ||out_v - v_t||_2 for outliers + (||res_v - v_t||_2 + r_v_ub) for residuals!
                            vd_q_cur = self._expand_heads(vd_det_clean[:, :, t0:t1, :], h_q)
                            res_v_q_det = self._expand_heads(res_v.detach(), h_q)
                            vd_rp_parts: list[torch.Tensor] = []
                            for s0 in range(0, q_len, q_rp_blk):
                                s1 = min(q_len, s0 + q_rp_blk)
                                d_rv = _scaled_l2_norm(
                                    res_v_q_det.unsqueeze(2) - vd_q_cur[:, :, s0:s1, :].unsqueeze(3), dim=-1
                                )
                                d_rv_ub = d_rv + r_v_ub_q.unsqueeze(2)
                                vd_rp_parts.append(
                                    torch.where(res_m_sub[:, :, s0:s1, :], d_rv_ub, zero_0).amax(dim=-1)
                                )
                            vd_rp = vd_rp_parts[0] if len(vd_rp_parts) == 1 else torch.cat(vd_rp_parts, dim=2)
                            max_v_diff = torch.maximum(max_v_diff, vd_rp)
                            if k_out_cap > 0:
                                assert out_v_flat is not None and out_m_sub is not None
                                out_v_q_det = self._expand_heads(out_v_flat.detach(), h_q)
                                q_ob = max(1, 4_000_000 // max(1, bsz * h_q * n_rem_cap * k_out_cap * d_v))
                                vd_op_parts: list[torch.Tensor] = []
                                for s0 in range(0, q_len, q_ob):
                                    s1 = min(q_len, s0 + q_ob)
                                    d_ov = _scaled_l2_norm(
                                        out_v_q_det.unsqueeze(2) - vd_q_cur[:, :, s0:s1, :].unsqueeze(3), dim=-1
                                    )
                                    vd_op_parts.append(
                                        torch.where(out_m_sub[:, :, s0:s1, :], d_ov, zero_0).amax(dim=-1)
                                    )
                                vd_op = vd_op_parts[0] if len(vd_op_parts) == 1 else torch.cat(vd_op_parts, dim=2)
                                max_v_diff = torch.maximum(max_v_diff, vd_op)
                        step_ok = step_ok & res_ok

                shift_ok = step_ok & torch.isfinite(m_shift)
                m_shift_safe = torch.where(shift_ok, m_shift, zero_0).detach()
                s_ok_e = shift_ok.unsqueeze(-1)
                ms_e = m_shift_safe.unsqueeze(-1)

                # Differentiable FP64 softmax accumulation across all active groups
                loc_eval = vis_m & s_ok_e
                w_loc = torch.where(loc_eval, torch.exp(torch.where(loc_eval, s_loc - ms_e, zero_0)), zero_0)
                z_sing_loc = w_loc.sum(dim=-1)
                z_tot = z_sing_loc
                num_tot = self._gqa_wv_matmul(w_loc, vd_clean[:, :, k0:t1, :])
                with torch.no_grad():
                    n_acc_l1 = (w_loc.detach() * v_tok_norms_q[:, :, k0:t1].unsqueeze(-2)).sum(dim=-1)

                if n_sink_cap > 0:
                    assert s_sink is not None and sink_m_sub is not None and sink_v is not None
                    assert sink_v_norms_q is not None
                    sink_eval = sink_m_sub & s_ok_e
                    w_sink = torch.where(sink_eval, torch.exp(torch.where(sink_eval, s_sink - ms_e, zero_0)), zero_0)
                    z_sk = w_sink.sum(dim=-1)
                    z_sing_loc = z_sing_loc + z_sk
                    z_tot = z_tot + z_sk
                    num_tot = num_tot + self._gqa_wv_matmul(w_sink, sink_v)
                    with torch.no_grad():
                        n_acc_l1 = n_acc_l1 + (w_sink.detach() * sink_v_norms_q.unsqueeze(-2)).sum(dim=-1)

                if n_rem_cap > 0 and k_out_cap > 0:
                    assert s_out is not None and out_m_sub is not None and out_v_flat is not None
                    assert out_v_norms_q is not None
                    out_eval = out_m_sub & s_ok_e
                    w_out = torch.where(out_eval, torch.exp(torch.where(out_eval, s_out - ms_e, zero_0)), zero_0)
                    z_ou = w_out.sum(dim=-1)
                    z_sing_loc = z_sing_loc + z_ou
                    z_tot = z_tot + z_ou
                    num_tot = num_tot + self._gqa_wv_matmul(w_out, out_v_flat)
                    with torch.no_grad():
                        n_acc_l1 = n_acc_l1 + (w_out.detach() * out_v_norms_q.unsqueeze(-2)).sum(dim=-1)

                w_res_det: torch.Tensor | None = None
                if n_rem_cap > 0:
                    assert s_res is not None and res_m_sub is not None and r_comp_sub is not None
                    assert res_v is not None and res_v_norms_q is not None and res_mult_q is not None
                    res_eval = res_m_sub & s_ok_e
                    # Exact post-shift multiplicity weighting `n_g * exp(a_g - m)` (zero log absorption at huge logits, B4!)
                    w_res = torch.where(
                        res_eval,
                        res_mult_q.unsqueeze(2) * torch.exp(torch.where(res_eval, s_res - ms_e, zero_0)),
                        zero_0,
                    )
                    w_res_det = w_res.detach()
                    r_sing_eval = res_eval & (~r_comp_sub)
                    z_sing_loc = z_sing_loc + torch.where(r_sing_eval, w_res, zero_0).sum(dim=-1)
                    z_tot = z_tot + w_res.sum(dim=-1)
                    num_tot = num_tot + self._gqa_wv_matmul(w_res, res_v)
                    with torch.no_grad():
                        n_acc_l1 = n_acc_l1 + (w_res_det * res_v_norms_q.unsqueeze(-2)).sum(dim=-1)

                z_safe = torch.where(shift_ok & (z_tot.detach() > 0.0), z_tot, one_0)
                y_hat_d = num_tot / z_safe.unsqueeze(-1)
                y_hat_masked = torch.where(shift_ok.unsqueeze(-1), y_hat_d, nan_0)
                y_row_out = y_hat_masked if orig_dtype == torch.float64 else y_hat_masked.to(dtype=orig_dtype)

                # Dual Lean 4 Certificates (`closedPages` + `ratioCert`) + Higham FP64 & cast enclosure
                with torch.no_grad():
                    g_den_sub = g_den_all[:, :, t0:t1]
                    g_num_sub = g_num_all[:, :, t0:t1]
                    n_tiny_sub = n_ops_tiny_all[:, :, t0:t1]

                    z_hat_det = z_tot.detach()
                    z_lb = torch.where(
                        torch.isfinite(z_hat_det) & torch.isfinite(g_den_sub),
                        z_hat_det * (1.0 - g_den_sub),
                        zero_0,
                    )
                    y_hat_det = y_hat_masked.detach()
                    y_hat_norm = _scaled_l2_norm(y_hat_det, dim=-1)
                    mv_ok = _safe_normal_mask_f64(max_v_norm) & _safe_normal_mask_f64(max_v_diff)
                    mv_shift_ub = torch.where(
                        shift_ok & mv_ok,
                        torch.minimum(max_v_norm, max_v_diff) * (1.0 + 2.0 * g_dv6),
                        inf_0,
                    )
                    y_hat_finite = (
                        shift_ok
                        & torch.isfinite(mv_shift_ub)
                        & torch.isfinite(z_hat_det)
                        & torch.isfinite(y_hat_det).all(dim=-1)
                        & _safe_normal_mask_f64(y_hat_norm)
                        & _safe_normal_mask_f64(n_acc_l1)
                        & (z_lb > 1.0e-200)
                    )
                    z_lb_safe = torch.where(y_hat_finite, z_lb, one_0)

                    # Dense + grouped score-formation & amplified centroid rounding bound `eps_score` (B5!)
                    delta_s_dense = torch.where(
                        y_hat_finite & _safe_normal_mask_f64(max_abs_dot),
                        2.0 * g_dk6 * max_abs_dot,
                        inf_0,
                    )
                    delta_s_grp = delta_s_dense
                    v_cent_fp_num = torch.zeros_like(n_acc_l1)
                    if n_rem_cap > 0:
                        assert r_comp_sub is not None and adot_res is not None and m_res_raw is not None
                        assert k_cent_res_ub_q is not None and v_cent_res_ub_q is not None and w_res_det is not None
                        m_res_det = m_res_comp_safe.detach()
                        cent_amp_g = (
                            beta_det_4d.abs() * qn_ub_sub.unsqueeze(-1) * k_cent_res_ub_q.unsqueeze(2) * (1.0 + 4.0 * u64)
                        )
                        delta_a_g = (
                            2.0 * g_dk6 * beta_det_4d.abs() * adot_res
                            + cent_amp_g
                            + 8.0 * u64 * ((beta_det_4d * m_res_det).abs() + bias_det_4d.abs())
                        )
                        max_da = torch.where(r_comp_sub, delta_a_g, zero_0).amax(dim=-1)
                        delta_s_grp = torch.where(
                            y_hat_finite & _safe_normal_mask_f64(max_da),
                            torch.maximum(delta_s_dense, max_da),
                            inf_0,
                        )
                        v_cent_fp_num = (w_res_det * v_cent_res_ub_q.unsqueeze(2)).sum(dim=-1)
                    eps_score = torch.where(
                        torch.isfinite(mv_shift_ub) & torch.isfinite(delta_s_dense) & torch.isfinite(delta_s_grp),
                        2.0 * mv_shift_ub * torch.tanh(delta_s_dense.clamp(max=100.0) * 0.5)
                        + 2.0 * mv_shift_ub * torch.tanh(delta_s_grp.clamp(max=100.0) * 0.5),
                        inf_0,
                    )

                    fp_pre_ok = (
                        y_hat_finite
                        & torch.isfinite(g_num_sub)
                        & torch.isfinite(eps_score)
                        & torch.isfinite(v_cent_fp_num)
                    )
                    eps_fp64_cand = (
                        (g_num_sub * n_acc_l1 + y_hat_norm * g_den_sub * z_hat_det + v_cent_fp_num) / z_lb_safe
                        + 4.0 * u64 * sqrt_dv * y_hat_norm
                        + n_tiny_sub
                    )
                    eps_fp64 = torch.where(fp_pre_ok & torch.isfinite(eps_fp64_cand), eps_fp64_cand, inf_0)

                    if orig_dtype != torch.float64:
                        dest_tiny = float(torch.finfo(orig_dtype).tiny)
                        if orig_dtype in (torch.float32, torch.bfloat16):
                            dest_sub = ((y_hat_det != 0.0) & (y_hat_det.abs() < dest_tiny)).any(dim=-1)
                        else:
                            dest_sub = torch.zeros_like(y_hat_finite)
                        y_out_det = y_row_out.detach()
                        cast_bad = (
                            _ieee_subnormal_or_nonfinite_mask(y_hat_det).any(dim=-1)
                            | _ieee_subnormal_or_nonfinite_mask(y_out_det).any(dim=-1)
                            | dest_sub
                            | (~torch.isfinite(y_out_det).all(dim=-1))
                        )
                        y_cast_d = torch.where(
                            (~cast_bad).unsqueeze(-1), y_out_det.to(dtype=torch.float64), zero_0
                        )
                        y_hat_d_ok = torch.where((~cast_bad).unsqueeze(-1), y_hat_det, zero_0)
                        cast_diff = _scaled_l2_norm(y_cast_d - y_hat_d_ok, dim=-1)
                        y_cast_norm = _scaled_l2_norm(y_cast_d, dim=-1)
                        eps_cast_cand = cast_diff * (1.0 + 2.0 * g_dv6) + 2.0 * u64 * sqrt_dv * (
                            y_hat_norm + y_cast_norm
                        )
                        eps_cast = torch.where((~cast_bad) & torch.isfinite(eps_cast_cand), eps_cast_cand, inf_0)
                    else:
                        eps_cast = torch.zeros_like(eps_fp64)

                    fp_ok = fp_pre_ok & torch.isfinite(eps_fp64) & torch.isfinite(eps_cast)
                    eps_fp_cand = (eps_score + eps_fp64 + eps_cast) * (1.0 + 8.0 * u64)
                    eps_fp = torch.where(fp_ok & torch.isfinite(eps_fp_cand), eps_fp_cand, inf_0)

                    # Analytical Bounds: Certificate 1 (`closedPages`) & Certificate 2 (`ratioCert`)
                    if n_rem_cap == 0:
                        eps_closed_alg = torch.where(fp_ok, zero_0, inf_0)
                        eps_ratio_alg = torch.where(fp_ok, zero_0, inf_0)
                    else:
                        assert r_comp_sub is not None and m_res_raw is not None and a_res_cal is not None
                        assert adot_res is not None and r_k_ub_q is not None and k_cent_res_ub_q is not None
                        assert r_v_ub_q is not None and v_cent_res_ub_q is not None and res_cnt_f_q is not None
                        assert res_v is not None

                        has_comp = r_comp_sub.any(dim=-1)  # [B, H_q, Q]
                        m_res_det = m_res_comp_safe.detach()
                        a_res_det = a_res_cal.detach()
                        rk_b = r_k_ub_q.unsqueeze(2)
                        kcent_b = k_cent_res_ub_q.unsqueeze(2)
                        rv_b = r_v_ub_q.unsqueeze(2)
                        vcent_b = v_cent_res_ub_q.unsqueeze(2)
                        nres_b = res_cnt_f_q.unsqueeze(2)

                        # Key-ball logit radius D_g = ||q_s||_2 * r_g + |<q_s, c_g> - m_res_fp| (0 on non-compressed)
                        delta_m_g = 2.0 * g_dk6 * adot_res
                        d_ball_raw = qn_ub_sub.unsqueeze(-1) * rk_b * (1.0 + 4.0 * u64) + delta_m_g
                        d_ball_ok = (~r_comp_sub) | (
                            torch.isfinite(qn_ub_sub.unsqueeze(-1))
                            & torch.isfinite(rk_b)
                            & torch.isfinite(delta_m_g)
                            & torch.isfinite(d_ball_raw)
                        )
                        d_ball = torch.where(r_comp_sub, torch.where(d_ball_ok, d_ball_raw, inf_0), zero_0)

                        # Certificate 1 (`closedPages`, Lean §11.2-§11.3): d_g = |a_g - <q_s, c_g>| + D_g
                        bm1 = beta_det_4d - 1.0
                        discrep_raw = (
                            (bm1 * m_res_det + bias_det_4d).abs()
                            + 2.0 * g_dk6 * bm1.abs() * adot_res
                            + 8.0 * u64 * ((bm1 * m_res_det).abs() + bias_det_4d.abs())
                        )
                        d_g_raw = discrep_raw + d_ball
                        d_g = torch.where(r_comp_sub, torch.where(torch.isfinite(d_g_raw), d_g_raw, inf_0), zero_0)
                        d_max = d_g.amax(dim=-1)
                        eps_closed_cand = 2.0 * mv_shift_ub * torch.tanh(d_max.clamp(max=100.0) * 0.5) * (1.0 + 4.0 * u64)
                        eps_closed_alg = torch.where(
                            ~fp_ok,
                            inf_0,
                            torch.where(
                                ~has_comp,
                                zero_0,
                                torch.where(
                                    torch.isfinite(d_max) & torch.isfinite(eps_closed_cand), eps_closed_cand, inf_0
                                ),
                            ),
                        )

                        # Certificate 2 (`ratioCert`, Lean §11.4): page-sensitive sum_g e_g / sum_g L_g
                        hi_comp = torch.where(r_comp_sub, m_res_det + d_ball, neg_inf_0).amax(dim=-1)
                        m_ratio = torch.maximum(m_shift_safe, hi_comp)
                        m_ratio_ok = fp_ok & torch.isfinite(m_ratio) & d_ball_ok.all(dim=-1)
                        m_ratio_safe = torch.where(m_ratio_ok, m_ratio, zero_0)
                        mr_e = m_ratio_safe.unsqueeze(-1)

                        # Singleton exact mass shifted to M_ratio (m_shift <= M_ratio -> exp <= 1, zero overflow!)
                        l_sing = torch.exp(torch.where(m_ratio_ok, m_shift_safe - m_ratio_safe, zero_0)) * z_sing_loc.detach()

                        # Compressed group lower/upper mass bounds L_g <= Z_g <= U_g with centroid & dot residuals
                        d_cent_raw = qn_ub_sub.unsqueeze(-1) * kcent_b * (1.0 + 4.0 * u64) + delta_m_g
                        d_cent_ok = (~r_comp_sub) | (
                            torch.isfinite(kcent_b) & torch.isfinite(d_cent_raw) & (d_cent_raw >= 0.0)
                        )
                        d_cent = torch.where(r_comp_sub, torch.where(d_cent_ok, d_cent_raw, inf_0), zero_0)

                        l_exp_arg = torch.where(r_comp_sub & m_ratio_ok.unsqueeze(-1), (m_res_det - d_cent) - mr_e, zero_0)
                        l_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1) & torch.isfinite(l_exp_arg),
                            nres_b * torch.exp(l_exp_arg.clamp(max=0.0)) * (1.0 - 8.0 * u64),
                            zero_0,
                        )
                        e_hi_arg = torch.where(r_comp_sub & m_ratio_ok.unsqueeze(-1), (m_res_det + d_ball) - mr_e, zero_0)
                        e_hi_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1) & torch.isfinite(e_hi_arg),
                            torch.exp(e_hi_arg.clamp(max=0.0)),
                            zero_0,
                        )
                        two_d_cl = (2.0 * d_ball).clamp(max=700.0)
                        u_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1),
                            0.5 * nres_b * e_hi_g * (1.0 + torch.exp(-two_d_cl)) * (1.0 + d_cent) * (1.0 + 16.0 * u64)
                            + nres_b * tiny64,
                            zero_0,
                        )
                        z_hat_arg = torch.where(r_comp_sub & m_ratio_ok.unsqueeze(-1), a_res_det - mr_e, zero_0)
                        z_hat_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1) & torch.isfinite(z_hat_arg),
                            nres_b * torch.exp(z_hat_arg.clamp(max=0.0)),
                            zero_0,
                        )
                        e_z_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1),
                            torch.maximum((l_g - z_hat_g).abs(), (u_g - z_hat_g).abs()) * (1.0 + 16.0 * u64)
                            + 8.0 * u64 * z_hat_g
                            + nres_b * tiny64,
                            zero_0,
                        )

                        # Bounded-memory exact ||u_g - y_hat||_2 without offset cancellation
                        res_v_q_det = self._expand_heads(res_v.detach(), h_q)
                        y_hat_ok_sub = torch.where(y_hat_finite.unsqueeze(-1), y_hat_det, zero_0)
                        uy_parts: list[torch.Tensor] = []
                        for s0 in range(0, q_len, q_rp_blk):
                            s1 = min(q_len, s0 + q_rp_blk)
                            uy_parts.append(
                                _scaled_l2_norm(
                                    res_v_q_det.unsqueeze(2) - y_hat_ok_sub[:, :, s0:s1, :].unsqueeze(3), dim=-1
                                )
                            )
                        u_y_dist = uy_parts[0] if len(uy_parts) == 1 else torch.cat(uy_parts, dim=2)
                        eps_y_ideal_safe = torch.where(fp_ok, eps_fp64 + eps_score, zero_0).unsqueeze(-1)

                        sinh_term_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1),
                            0.5 * nres_b * e_hi_g * (-torch.expm1(-two_d_cl)) * rv_b * (1.0 + 16.0 * u64)
                            + nres_b * tiny64 * rv_b,
                            zero_0,
                        )
                        vcent_term_g = torch.where(r_comp_sub & m_ratio_ok.unsqueeze(-1), u_g * vcent_b, zero_0)
                        e_g = torch.where(
                            r_comp_sub & m_ratio_ok.unsqueeze(-1),
                            e_z_g * (u_y_dist * (1.0 + 2.0 * g_dv6) + eps_y_ideal_safe) + sinh_term_g + vcent_term_g,
                            zero_0,
                        )
                        l_sum = (l_sing + l_g.sum(dim=-1)) * (1.0 - g_den_sub)
                        e_sum = e_g.sum(dim=-1)
                        ratio_ok = (
                            m_ratio_ok
                            & d_cent_ok.all(dim=-1)
                            & torch.isfinite(e_g).all(dim=-1)
                            & torch.isfinite(e_sum)
                            & torch.isfinite(l_sum)
                            & (l_sum > 1.0e-200)
                        )
                        l_sum_safe = torch.where(ratio_ok, l_sum, one_0)
                        eps_ratio_cand = (e_sum / l_sum_safe) * (1.0 + 8.0 * u64)
                        eps_ratio_alg = torch.where(
                            ~fp_ok,
                            inf_0,
                            torch.where(
                                ~has_comp,
                                zero_0,
                                torch.where(
                                    ratio_ok & torch.isfinite(eps_ratio_cand), eps_ratio_cand, inf_0
                                ),
                            ),
                        )

                    eps_r_closed = torch.where(
                        torch.isfinite(eps_closed_alg) & torch.isfinite(eps_fp),
                        (eps_closed_alg + eps_fp) * (1.0 + 8.0 * u64),
                        inf_0,
                    )
                    eps_r_ratio = torch.where(
                        torch.isfinite(eps_ratio_alg) & torch.isfinite(eps_fp),
                        (eps_ratio_alg + eps_fp) * (1.0 + 8.0 * u64),
                        inf_0,
                    )
                    eps_alg = torch.minimum(eps_closed_alg, eps_ratio_alg)
                    eps_r = torch.minimum(eps_r_closed, eps_r_ratio)

                y_out_chunks.append(y_row_out)
                eps_r_chunks.append(eps_r)
                eps_alg_chunks.append(eps_alg)
                eps_fp_chunks.append(eps_fp)
                eps_closed_chunks.append(eps_r_closed)
                eps_ratio_chunks.append(eps_r_ratio)

            y_all = y_out_chunks[0] if len(y_out_chunks) == 1 else torch.cat(y_out_chunks, dim=2)
            eps_r_bh = eps_r_chunks[0] if len(eps_r_chunks) == 1 else torch.cat(eps_r_chunks, dim=2)
            eps_alg_bh = eps_alg_chunks[0] if len(eps_alg_chunks) == 1 else torch.cat(eps_alg_chunks, dim=2)
            eps_fp_bh = eps_fp_chunks[0] if len(eps_fp_chunks) == 1 else torch.cat(eps_fp_chunks, dim=2)
            eps_closed_bh = eps_closed_chunks[0] if len(eps_closed_chunks) == 1 else torch.cat(eps_closed_chunks, dim=2)
            eps_ratio_bh = eps_ratio_chunks[0] if len(eps_ratio_chunks) == 1 else torch.cat(eps_ratio_chunks, dim=2)

            out_final = y_all.permute(0, 2, 1, 3)  # [B, T, H_q, d_v]
            eps_r_grid = eps_r_bh.permute(0, 2, 1)  # [B, T, H_q]
            eps_closed_grid = eps_closed_bh.permute(0, 2, 1)
            eps_ratio_grid = eps_ratio_bh.permute(0, 2, 1)
            with torch.no_grad():
                out_bad = (~torch.isfinite(out_final.detach())).any() | _ieee_subnormal_or_nonfinite_mask(
                    out_final
                ).any()
                eps_r_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_r_grid))
                eps_alg_max_t = _nan_to_inf_max_f64(eps_alg_bh)
                eps_fp_max_t = torch.where(out_bad, inf_0, _nan_to_inf_max_f64(eps_fp_bh))
                all_cert_t = (~out_bad) & torch.isfinite(eps_r_grid).all()
                tol_ok_t = (
                    all_cert_t
                    if self.page_open_tol is None
                    else (all_cert_t & (eps_r_max_t <= float(self.page_open_tol)))
                )
                zero_i = torch.zeros((), device=device, dtype=torch.int64)
                total_rem_t = (
                    rem_mask_all.to(dtype=torch.int64).sum() * int(h_q)
                    if rem_mask_all is not None
                    else zero_i
                )

        return out_final, _LazyPagedSecantCert(
            eps_r=eps_r_grid,
            eps_r_max_t=eps_r_max_t,
            eps_alg_max_t=eps_alg_max_t,
            eps_fp_max_t=eps_fp_max_t,
            all_cert_t=all_cert_t,
            tol_ok_t=tol_ok_t,
            opened_pages_t=zero_i,
            total_remote_pages_t=total_rem_t,
            mode="grouped_paged",
            extra_tensors={
                "eps_r_closed_pages": eps_closed_grid,
                "eps_r_ratio_cert": eps_ratio_grid,
            },
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        mode: str | None = None,
        return_trace: bool = False,
        _need_cert: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        orig_dtype = x.dtype
        use_mode = self.default_mode if mode is None else str(mode)
        if use_mode not in ("exact", "anchor_exact", "paged_secant", "grouped_paged"):
            raise ValueError(f"Unsupported attention mode: {use_mode!r}")

        qg = self.q_proj(x).view(bsz, seqlen, self.num_q_heads, self.head_dim * 2)
        q_raw, gate = torch.chunk(qg, 2, dim=-1)
        k_raw = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v_raw = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q_raw)
        k = self.k_norm(k_raw)
        q = apply_partial_rope(q, self.rotary_dim, rope_theta=self.rope_theta, positions=positions)
        k = apply_partial_rope(k, self.rotary_dim, rope_theta=self.rope_theta, positions=positions)

        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None

        if use_mode == "grouped_paged":
            attn_out, cert = self._compute_grouped_paged(q, k, v_raw, seg_ids, need_cert=_need_cert)
        else:
            rep = self.num_q_heads // self.num_kv_heads
            k_full = k.repeat_interleave(rep, dim=2) if rep > 1 else k
            v_full = v_raw.repeat_interleave(rep, dim=2) if rep > 1 else v_raw

            if use_mode == "exact":
                attn_dtype = q.dtype
                work_dtype = torch.float64 if attn_dtype == torch.float64 else torch.float32
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    qh = q.permute(0, 2, 1, 3).to(dtype=work_dtype)
                    kh = k_full.permute(0, 2, 1, 3).to(dtype=work_dtype)
                    vh = v_full.permute(0, 2, 1, 3).to(dtype=work_dtype)
                    scores = torch.matmul(qh, kh.transpose(-1, -2)) * (1.0 / math.sqrt(float(self.head_dim)))
                    causal = torch.tril(torch.ones((seqlen, seqlen), device=x.device, dtype=torch.bool))
                    valid = causal.unsqueeze(0).unsqueeze(0).expand(bsz, self.num_q_heads, seqlen, seqlen)
                    if seg_ids is not None:
                        valid = valid & (seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)).unsqueeze(1)
                    scores = scores.masked_fill(~valid, float("-inf"))
                    attn_w = torch.softmax(scores, dim=-1)
                    out_h = torch.matmul(attn_w, vh)
                    out_cast_h = out_h.to(dtype=attn_dtype)
                    attn_out = out_cast_h.permute(0, 2, 1, 3)
                    eps_fp_max, fp_ok = _exact_attn_fp_bound(
                        qh, kh, vh, valid, out_h, out_cast_h, work_dtype, q_src=q, k_src=k_full, v_src=v_full
                    )
                cert: dict[str, Any] = {
                    "mode": "exact",
                    "eps_r_max": eps_fp_max,
                    "eps_r_analytical_max": 0.0,
                    "eps_r_fp_max": eps_fp_max,
                    "all_certified": fp_ok,
                    "opened_pages": 0,
                    "total_remote_pages": 0,
                }
            elif use_mode == "anchor_exact":
                attn_out, cert = self._compute_anchor_exact(q, k_full, v_full, seg_ids)
            else:
                attn_out, cert = self._compute_paged_secant(q, k_full, v_full, seg_ids, need_cert=_need_cert)

        gated = attn_out * torch.sigmoid(gate)
        out = self.o_proj(gated.reshape(bsz, seqlen, self.num_q_heads * self.head_dim))
        if return_trace:
            return out, {
                "q": q,
                "k": k_raw,
                "k_rope": k,
                "v": v_raw,
                "gate": gate,
                "attn_out": attn_out,
                "out": out,
                "cert": cert,
            }
        return out, cert
