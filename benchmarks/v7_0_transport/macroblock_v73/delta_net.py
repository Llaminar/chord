# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 Gated DeltaNet, conjunctive SiLU conv, oscillatory RoPE scan & Delta sub-layers.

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
    ChordV70Config,
    QwenHybridTeacherConfig,
    RMSNormGatedV70,
    RMSNormV70,
    SwiGLUFFNV70,
    _compute_doc_segment_ids,
    _ieee_subnormal_or_nonfinite_mask,
    _make_linear_or_clos3,
)


# ============================================================================
# SECTION 1: Document-Segmented Conjunctive Conv, Delta Recurrence & RoPE Scan
# ============================================================================

def doc_masked_causal_conv1d(
    x: torch.Tensor,
    weight_conv1d: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact document-segmented causal depthwise 1D convolution matching `truncCausalConv`.

    Args:
        x: `[B, T, C]` sequence tensor.
        weight_conv1d: `[C, 1, K]` PyTorch `Conv1d` weight (`weight[:, 0, K-1]` = lag 0,
            `weight[:, 0, 0]` = lag `K-1`).
        bias: Optional `[C]` bias.
        doc_ids: Optional `[B, T]` document IDs; convolution is strictly truncated at
            each document start `t0` (zero leakage across document boundaries).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, C] tensor, got shape {tuple(x.shape)}")
    bsz, seqlen, channels = x.shape
    if weight_conv1d.ndim != 3 or int(weight_conv1d.size(0)) != channels or int(weight_conv1d.size(1)) != 1:
        raise ValueError(
            f"Expected conv1d weight [C={channels}, 1, K], got {tuple(weight_conv1d.shape)}"
        )
    k_size = int(weight_conv1d.size(2))
    # Convert PyTorch left-padded Conv1d kernel order to lag order: w_lag[:, d] multiplies x[:, t - d]
    w_lag = weight_conv1d.squeeze(1).flip(-1).to(device=x.device, dtype=x.dtype)  # [C, K]
    seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None
    out = torch.zeros_like(x)
    for d in range(min(k_size, seqlen)):
        wd = w_lag[:, d].view(1, 1, channels)
        if d == 0:
            out = out + x * wd
        else:
            x_prev = x[:, :-d, :]
            if seg_ids is not None:
                same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=x.dtype)
                x_prev = x_prev * same
            out = out + F.pad(x_prev, (0, 0, d, 0)) * wd
    if bias is not None:
        out = out + bias.to(device=x.device, dtype=x.dtype).view(1, 1, channels)
    return out


class SegConjConv4SiLU(nn.Module):
    """Exact document-segmented conjunctive width-K ShortConv matching Lean `segConjConv4_silu_exact`.

    Computes `conj3(tanh, m2, m3, a, b, c) = a + m2 * (a * tanh(b)) + m3 * (a * tanh(b) * tanh(c))`
    where `a, b, c` are document-segmented causal convolutions with lag-ordered kernels
    `w_a, w_b, w_c` (`[C, K]`, lag `0` at index `0`).

    Setting `w_a = w_b = w_T / 2`, `w_c = 0`, `m2 = 1`, `m3 = 0` reproduces
    `SiLU(truncCausalConv(K, w_T, x))` identically (Lean `siluAct_eq_conj3_exact`).
    """

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        if channels <= 0 or kernel_size <= 0:
            raise ValueError("channels and kernel_size must be > 0")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.w_a = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.w_b = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.w_c = nn.Parameter(torch.zeros(self.channels, self.kernel_size))
        self.b_a = nn.Parameter(torch.zeros(self.channels))
        self.b_b = nn.Parameter(torch.zeros(self.channels))
        self.b_c = nn.Parameter(torch.zeros(self.channels))
        self.m2 = nn.Parameter(torch.ones(self.channels))
        self.m3 = nn.Parameter(torch.zeros(self.channels))
        with torch.no_grad():
            # Default near-identity SiLU-compatible init at lag 0 (m3=0 preserves exact SiLU
            # while non-zero w_c[:, 0] keeps dy/dm3 live if the third branch is trained!)
            self.w_a[:, 0] = 0.5
            self.w_b[:, 0] = 0.5
            self.w_c[:, 0] = 0.5

    @torch.no_grad()
    def load_from_silu_conv1d(
        self,
        weight_conv1d: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        activate_third_branch: bool = False,
    ) -> None:
        """Transactionally transplant a PyTorch causal `Conv1d` + `SiLU` (Lean `segConjConv4_silu_exact`).

        By default (`activate_third_branch=False`), zeroes `(w_c, b_c, m3)` for exact Lean SiLU
        initialization; pass `activate_third_branch=True` to copy `(half_w, half_b)` into `(w_c, b_c)`
        while keeping `m3 = 0` so `dy/dm3` is immediately nonzero for healing/fine-tuning.
        """
        if weight_conv1d.ndim != 3 or tuple(weight_conv1d.shape) != (self.channels, 1, self.kernel_size):
            raise ValueError(
                f"Expected weight_conv1d [{self.channels}, 1, {self.kernel_size}], got {tuple(weight_conv1d.shape)}"
            )
        if not bool(torch.isfinite(weight_conv1d).all().item()):
            raise ValueError("weight_conv1d contains nonfinite values")
        w_lag_f64 = 0.5 * weight_conv1d.squeeze(1).flip(-1).double()
        half_w = w_lag_f64.to(device=self.w_a.device, dtype=self.w_a.dtype)
        if not bool(torch.isfinite(half_w).all().item()):
            raise ValueError(f"Transplanted weight_conv1d becomes nonfinite after cast to {self.w_a.dtype}")
        half_b: torch.Tensor | None = None
        if bias is not None:
            if tuple(bias.shape) != (self.channels,):
                raise ValueError(f"Expected bias [{self.channels}], got {tuple(bias.shape)}")
            if not bool(torch.isfinite(bias).all().item()):
                raise ValueError("bias contains nonfinite values")
            half_b = (0.5 * bias.double()).to(device=self.b_a.device, dtype=self.b_a.dtype)
            if not bool(torch.isfinite(half_b).all().item()):
                raise ValueError(f"Transplanted bias becomes nonfinite after cast to {self.b_a.dtype}")
        self.w_a.copy_(half_w)
        self.w_b.copy_(half_w)
        if activate_third_branch:
            self.w_c.copy_(half_w)
        else:
            self.w_c.zero_()
        self.m2.fill_(1.0)
        self.m3.zero_()
        if half_b is not None:
            self.b_a.copy_(half_b)
            self.b_b.copy_(half_b)
            if activate_third_branch:
                self.b_c.copy_(half_b)
            else:
                self.b_c.zero_()
        else:
            self.b_a.zero_()
            self.b_b.zero_()
            self.b_c.zero_()

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3 or int(x.size(-1)) != self.channels:
            raise ValueError(f"Expected [B, T, {self.channels}], got {tuple(x.shape)}")
        orig_dtype = x.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        bsz, seqlen, channels = x.shape
        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=x.device), (bsz, seqlen)) if doc_ids is not None else None
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            wa = self.w_a.to(device=x.device, dtype=work_dtype)
            wb = self.w_b.to(device=x.device, dtype=work_dtype)
            wc = self.w_c.to(device=x.device, dtype=work_dtype)
            conv_a = self.b_a.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            conv_b = self.b_b.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            conv_c = self.b_c.to(device=x.device, dtype=work_dtype).view(1, 1, channels).expand_as(xw)
            for d in range(min(self.kernel_size, seqlen)):
                if d == 0:
                    conv_a = conv_a + xw * wa[:, 0].view(1, 1, channels)
                    conv_b = conv_b + xw * wb[:, 0].view(1, 1, channels)
                    conv_c = conv_c + xw * wc[:, 0].view(1, 1, channels)
                else:
                    xp = xw[:, :-d, :]
                    if seg_ids is not None:
                        same = (seg_ids[:, d:] == seg_ids[:, :-d]).unsqueeze(-1).to(dtype=work_dtype)
                        xp = xp * same
                    xp_pad = F.pad(xp, (0, 0, d, 0))
                    conv_a = conv_a + xp_pad * wa[:, d].view(1, 1, channels)
                    conv_b = conv_b + xp_pad * wb[:, d].view(1, 1, channels)
                    conv_c = conv_c + xp_pad * wc[:, d].view(1, 1, channels)
            m2 = self.m2.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
            m3 = self.m3.to(device=x.device, dtype=work_dtype).view(1, 1, channels)
            # Cancellation-free algebraic identity: a + m2*a*tanh(b) == a*(1 - m2) + 2*a*m2*sigmoid(2*b)
            # Prevents FP16/BF16 cancellation of SiLU(z) and its gradient for large negative z!
            y_w = conv_a * (1.0 - m2) + 2.0 * conv_a * m2 * torch.sigmoid(2.0 * conv_b)
            y_w = y_w + m3 * (conv_a * torch.tanh(conv_b) * torch.tanh(conv_c))
        return y_w.to(dtype=orig_dtype)


def delta_post_read_from_pre_read(
    a: torch.Tensor,
    beta: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    v: torch.Tensor,
    s_pre: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact zero-extra-state pre-read -> post-read Delta lift (Lean `delta_postRead_from_preRead`).

    Given pre-update state `s_pre` (`[..., r_v, r_k]`, allowing asymmetric `r_k != r_v`),
    keys/queries `k, q` (`[..., r_k]`), value `v` (`[..., r_v]`), and scalars `a, beta` (`[...]`):
      - `r_pre = s_pre @ q`
      - `b = s_pre @ k`
      - `r_post = a * r_pre + beta * (v - a * b) * <k, q>`  (equals `s_post @ q` identically!)
      - `s_post = a * (s_pre - beta * (b outer k)) + beta * (v outer k)`

    Intermediate contractions are promoted to `>= FP32` (`FP64` if any operand is `FP64`) with
    autocast disabled, then all four outputs `(r_post, s_post, r_pre, b)` are cast back to
    `s_pre.dtype`; for reduced-precision `s_pre.dtype` (e.g. `FP16`), intermediate auxiliary
    reads (`r_pre`, `b`) whose magnitudes exceed `finfo(s_pre.dtype).max` can overflow on final
    cast even while `r_post` and `s_post` remain finite and accurate.
    """
    orig_dtype = s_pre.dtype
    work_dtype = (
        torch.float64
        if any(t.dtype == torch.float64 for t in (a, beta, k, q, v, s_pre))
        else torch.float32
    )
    # Promote operands to >= FP32 (FP64 if any input is FP64) before contractions (B6)!
    with torch.amp.autocast(device_type=s_pre.device.type, enabled=False):
        aw = a.to(dtype=work_dtype)
        bw = beta.to(dtype=work_dtype)
        kw = k.to(dtype=work_dtype)
        qw = q.to(dtype=work_dtype)
        vw = v.to(dtype=work_dtype)
        sw = s_pre.to(dtype=work_dtype)
        r_pre = torch.einsum("...vk,...k->...v", sw, qw)
        b = torch.einsum("...vk,...k->...v", sw, kw)
        kq = (kw * qw).sum(dim=-1, keepdim=True)
        a_v = aw.unsqueeze(-1)
        beta_v = bw.unsqueeze(-1)
        r_post = a_v * r_pre + beta_v * (vw - a_v * b) * kq
        a_m = a_v.unsqueeze(-1)
        beta_m = beta_v.unsqueeze(-1)
        s_post = a_m * (sw - beta_m * b.unsqueeze(-1) * kw.unsqueeze(-2)) + beta_m * vw.unsqueeze(-1) * kw.unsqueeze(-2)
    return (
        r_post.to(dtype=orig_dtype),
        s_post.to(dtype=orig_dtype),
        r_pre.to(dtype=orig_dtype),
        b.to(dtype=orig_dtype),
    )


def _safe_l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Overflow-safe L2 normalization `x / sqrt(||x||_2^2 + eps)` with fixed `eps` and clean 0-input grad."""
    if x.numel() == 0:
        return x
    row_max = x.detach().abs().amax(dim=-1, keepdim=True)
    scale = torch.where(torch.isfinite(row_max), row_max.clamp(min=1.0), torch.ones_like(row_max))
    inv_scale = 1.0 / scale
    x_s = x * inv_scale
    eps_s = float(eps) * inv_scale * inv_scale
    return x_s * torch.rsqrt((x_s * x_s).sum(dim=-1, keepdim=True) + eps_s)


def run_gated_delta_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    beta: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    l2_norm_qk: bool = True,
    scale_q_by_inv_sqrt_rk: bool = True,
    l2_norm_eps: float = 1.0e-6,
    use_post_read_lift: bool = True,
    return_states: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run causal document-segmented Gated DeltaNet recurrence supporting asymmetric `(r_k, r_v)`.

    Matches HF `torch_recurrent_gated_delta_rule` precision semantics: promotes `q, k, v, a, beta`
    and recurrent state `S` to `>= FP32` (`FP64` when `q.dtype == torch.float64`), uses fixed
    `l2_norm_eps = 1e-6` across all dtypes, and decouples `1 / sqrt(r_k)` query scaling from
    `l2_norm_qk`.

    Args:
        q: `[B, T, H_k, r_k]`
        k: `[B, T, H_k, r_k]`
        v: `[B, T, H_v, r_v]` (`H_v % H_k == 0`, GQA repeat on `q, k`)
        a: `[B, T, H_v]` decay in `(0, 1]`
        beta: `[B, T, H_v]` step size in `(0, 1)` (or `(0, 2)`)
    Returns:
        `(out [B, T, H_v, r_v] in q.dtype, s_final [B, H_v, r_v, r_k] in work_dtype, s_seq_or_none)`
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or a.ndim != 3 or beta.ndim != 3:
        raise ValueError("Expected q,k,v 4D [B,T,H,D] and a,beta 3D [B,T,H_v]")
    bsz, seqlen, h_k, r_k = q.shape
    if tuple(k.shape) != (bsz, seqlen, h_k, r_k):
        raise ValueError(f"k shape {tuple(k.shape)} != q shape {tuple(q.shape)}")
    v_bsz, v_seq, h_v, r_v = v.shape
    if (v_bsz, v_seq) != (bsz, seqlen):
        raise ValueError(f"v batch/seq {(v_bsz, v_seq)} != {(bsz, seqlen)}")
    if tuple(a.shape) != (bsz, seqlen, h_v) or tuple(beta.shape) != (bsz, seqlen, h_v):
        raise ValueError(f"a/beta shapes {tuple(a.shape)}, {tuple(beta.shape)} != {(bsz, seqlen, h_v)}")
    if h_v % h_k != 0:
        raise ValueError(f"h_v ({h_v}) must be divisible by h_k ({h_k})")
    if (not math.isfinite(l2_norm_eps)) or l2_norm_eps <= 0.0:
        raise ValueError(f"l2_norm_eps must be positive and finite, got {l2_norm_eps}")

    orig_dtype = q.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    rep = h_v // h_k
    seg_ids = _compute_doc_segment_ids(doc_ids.to(device=q.device), (bsz, seqlen)) if doc_ids is not None else None
    # Disable autocast around promoted >= FP32 normalization, state updates, and einsum contractions (B6)!
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_work = q.to(dtype=work_dtype)
        k_work = k.to(dtype=work_dtype)
        v_work = v.to(dtype=work_dtype)
        a_work = a.to(dtype=work_dtype)
        beta_work = beta.to(dtype=work_dtype)

        if l2_norm_qk:
            q_work = _safe_l2_norm(q_work, float(l2_norm_eps))
            k_work = _safe_l2_norm(k_work, float(l2_norm_eps))
        if scale_q_by_inv_sqrt_rk:
            q_work = q_work * (1.0 / math.sqrt(float(r_k)))
        if rep > 1:
            q_work = q_work.repeat_interleave(rep, dim=2)
            k_work = k_work.repeat_interleave(rep, dim=2)

        s = torch.zeros((bsz, h_v, r_v, r_k), device=q.device, dtype=work_dtype)
        outs: list[torch.Tensor] = []
        states_list: list[torch.Tensor] = []

        for t in range(seqlen):
            if seg_ids is not None and t > 0:
                keep = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1, 1).to(dtype=work_dtype)
                s = s * keep
            qt = q_work[:, t]
            kt = k_work[:, t]
            vt = v_work[:, t]
            at = a_work[:, t]
            bt = beta_work[:, t]
            if use_post_read_lift:
                r_post, s_next, _r_pre, _b = delta_post_read_from_pre_read(at, bt, kt, qt, vt, s)
            else:
                b_vec = torch.einsum("bvk,bk->bv", s.reshape(-1, r_v, r_k), kt.reshape(-1, r_k)).reshape(bsz, h_v, r_v)
                s_next = (
                    at[..., None, None] * (s - bt[..., None, None] * b_vec.unsqueeze(-1) * kt.unsqueeze(-2))
                    + bt[..., None, None] * vt.unsqueeze(-1) * kt.unsqueeze(-2)
                )
                r_post = torch.einsum("bhvk,bhk->bhv", s_next, qt)
            s = s_next
            outs.append(r_post)
            if return_states:
                states_list.append(s)

        out_w = (
            torch.stack(outs, dim=1)
            if seqlen > 0
            else torch.empty((bsz, 0, h_v, r_v), device=q.device, dtype=work_dtype)
        )
        s_seq = torch.stack(states_list, dim=1) if (return_states and seqlen > 0) else None
    return out_w.to(dtype=orig_dtype), s, s_seq


class OscillatoryRoPEScanV70(nn.Module):
    """BIBO-stable oscillatory complex-pole scan matching Lean `oscRoPEScan` & `oscillatory_rope_scan_bibo`.

    Recurrence per oscillatory pair `p` (`0 <= rho_p <= max_rho < 1`):
      `r_0 = v_0 * b_p`
      `r_{t+1} = rho_p * R(theta_p) r_t + v_{t+1} * b_p`
    where `R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]` is a 2D rotation.

    Exact zero poles (`rho_p = 0`) are represented identically via `rho = max_rho * |tanh(rho_raw)|`.
    Poles, rotations, and recurrent states always execute in `>= FP32` (`FP64` if `v.dtype == float64`)
    so reduced-precision dtypes (`FP16`/`BF16`) never round `rho` to `1.0` or lose BIBO contraction.
    """

    def __init__(self, n_pairs: int, *, init_rho: float = 0.9, max_rho: float = 0.999) -> None:
        super().__init__()
        if n_pairs <= 0:
            raise ValueError("n_pairs must be > 0")
        if (
            (not math.isfinite(init_rho))
            or (not math.isfinite(max_rho))
            or not (0.0 <= init_rho < max_rho < 1.0)
        ):
            raise ValueError(f"Expected finite 0 <= init_rho ({init_rho}) < max_rho ({max_rho}) < 1")
        if float(torch.tensor(max_rho, dtype=torch.float32).item()) >= 1.0:
            raise ValueError(f"max_rho={max_rho} rounds to >= 1.0 in FP32 and cannot guarantee strict contraction")
        self.n_pairs = int(n_pairs)
        self.max_rho = float(max_rho)
        raw_val = 0.0 if init_rho == 0.0 else math.atanh(init_rho / max_rho)
        self.rho_raw = nn.Parameter(torch.full((self.n_pairs,), raw_val))
        # Log-spaced angular frequencies analogous to RoPE bands
        freqs = 10000.0 ** (-torch.arange(self.n_pairs, dtype=torch.float32) / float(max(1, self.n_pairs)))
        self.theta = nn.Parameter(freqs)
        b_init = torch.zeros(self.n_pairs, 2)
        b_init[:, 0] = 1.0 - init_rho
        self.b = nn.Parameter(b_init)

    def _work_dtype(self, ref_dtype: torch.dtype | None = None) -> torch.dtype:
        dt = self.rho_raw.dtype if ref_dtype is None else ref_dtype
        return torch.float64 if dt == torch.float64 else torch.float32

    def rho(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Strictly contractive pole radii in `[0, max_rho]` computed in `>= FP32` (`FP64` if `FP64`)."""
        work_dt = self._work_dtype(dtype)
        max_r = float(torch.tensor(self.max_rho, dtype=work_dt).item())
        return max_r * torch.tanh(self.rho_raw.to(dtype=work_dt)).abs()

    @torch.no_grad()
    def set_poles(self, rho: torch.Tensor, theta: torch.Tensor, b: torch.Tensor) -> None:
        """Transactionally set `(rho, theta, b)` with exact `rho = 0` support and strict finiteness checks."""
        if tuple(rho.shape) != (self.n_pairs,) or tuple(theta.shape) != (self.n_pairs,) or tuple(b.shape) != (self.n_pairs, 2):
            raise ValueError("OscillatoryRoPEScanV70.set_poles shape mismatch")
        if not (
            bool(torch.isfinite(rho).all().item())
            and bool(torch.isfinite(theta).all().item())
            and bool(torch.isfinite(b).all().item())
        ):
            raise ValueError("OscillatoryRoPEScanV70.set_poles received nonfinite values")
        if bool((rho < 0.0).any().item()) or bool((rho >= self.max_rho).any().item()):
            raise ValueError(f"rho must lie in [0, {self.max_rho})")
        ratio = rho.double() / self.max_rho
        raw = torch.where(ratio == 0.0, torch.zeros_like(ratio), torch.atanh(ratio))
        raw_c = raw.detach().to(device=self.rho_raw.device, dtype=self.rho_raw.dtype, copy=True)
        th_c = theta.detach().to(device=self.theta.device, dtype=self.theta.dtype, copy=True)
        b_c = b.detach().to(device=self.b.device, dtype=self.b.dtype, copy=True)
        if not (
            bool(torch.isfinite(raw_c).all().item())
            and bool(torch.isfinite(th_c).all().item())
            and bool(torch.isfinite(b_c).all().item())
        ):
            raise ValueError("OscillatoryRoPEScanV70.set_poles overflows target parameter dtype")
        self.rho_raw.copy_(raw_c)
        self.theta.copy_(th_c)
        self.b.copy_(b_c)

    @torch.no_grad()
    def bibo_gain_bound(self, v_max: float = 1.0, *, exec_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Exact analytical Lean `oscillatory_rope_scan_bibo` bound `(||b||_2 / (1 - rho)) * v_max`
        evaluated on the exact execution poles (`>= FP32`, `FP64` if `FP64`) using underflow-free `hypot`."""
        if (not math.isfinite(v_max)) or v_max < 0.0:
            raise ValueError(f"v_max must be finite and >= 0, got {v_max}")
        work_dt = self._work_dtype(exec_dtype)
        r = self.rho(dtype=work_dt).detach().double()
        bw = self.b.detach().to(dtype=work_dt).double()
        bn = torch.hypot(bw[..., 0], bw[..., 1])
        return (bn / (1.0 - r)) * float(v_max)

    @torch.no_grad()
    def numerical_bibo_bound(
        self,
        v_max: float = 1.0,
        *,
        exec_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Rounding-aware FP upper bound on `||forward(v)||_2` for `|v| <= v_max`, validating
        `work_dtype` range independently of destination cast and failing closed to `+inf` on overflow."""
        if (not math.isfinite(v_max)) or v_max < 0.0:
            raise ValueError(f"v_max must be finite and >= 0, got {v_max}")
        out_dt = self.rho_raw.dtype if exec_dtype is None else exec_dtype
        work_dt = self._work_dtype(out_dt)
        u_w = 0.5 * float(torch.finfo(work_dt).eps)
        tiny_w = float(torch.finfo(work_dt).tiny)
        max_work = float(torch.finfo(work_dt).max)
        u_out = 0.5 * float(torch.finfo(out_dt).eps)
        tiny_out = float(torch.finfo(out_dt).tiny)
        max_out = float(torch.finfo(out_dt).max)
        sub_floor = 1.0e-250 if work_dt == torch.float64 else 1.0e-24

        src_safe = (
            (~_ieee_subnormal_or_nonfinite_mask(self.b).any(dim=-1))
            & (~_ieee_subnormal_or_nonfinite_mask(self.theta))
            & (~_ieee_subnormal_or_nonfinite_mask(self.rho_raw))
        )
        r = self.rho(dtype=work_dt).detach().double()
        th_w = self.theta.detach().to(dtype=work_dt)
        rot_safe = src_safe & torch.isfinite(th_w) & torch.isfinite(torch.cos(th_w)) & torch.isfinite(torch.sin(th_w))
        bw = self.b.detach().to(dtype=work_dt).double()
        bn = torch.hypot(bw[..., 0], bw[..., 1])
        b_abs_max = bw.abs().amax(dim=-1)
        r_eff = r * (1.0 + 16.0 * u_w)
        denom = 1.0 - r_eff
        v_f = float(v_max)
        num = (bn * v_f) * (1.0 + 16.0 * u_w) + 8.0 * tiny_w
        work_ub = torch.where(denom > 0.0, num / denom.clamp(min=1.0e-300), torch.full_like(num, float("inf")))
        # Independent work_dtype overflow/subnormal/rotation fail-closed check (B10)!
        work_safe = (
            rot_safe
            & torch.isfinite(bw).all(dim=-1)
            & torch.isfinite(r)
            & (denom > 0.0)
            & (v_f <= max_work)
            & ((v_f == 0.0) or (v_f >= sub_floor))
            & (b_abs_max <= max_work)
            & ((b_abs_max * v_f) <= max_work)
            & (work_ub * (1.0 + 2.0 * math.sqrt(2.0) * u_w) <= max_work)
            & ((bn == 0.0) | (bn >= sub_floor))
            & ((work_ub == 0.0) | (work_ub >= sub_floor))
        )
        work_ub = torch.where(work_safe, work_ub, torch.full_like(work_ub, float("inf")))
        # Final cast work_dtype -> out_dt (also checked against max_out!)
        if out_dt != work_dt:
            out_ub = work_ub * (1.0 + math.sqrt(2.0) * u_out) + math.sqrt(2.0) * tiny_out
            out_ok = torch.isfinite(work_ub) & (work_ub <= max_out) & (out_ub <= max_out)
            return torch.where(out_ok, out_ub, torch.full_like(out_ub, float("inf")))
        return work_ub

    def forward(self, v: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Scan scalar driving sequences `v [B, T, n_pairs]` -> oscillatory pairs `[B, T, n_pairs, 2]`."""
        if v.ndim != 3 or int(v.size(-1)) != self.n_pairs:
            raise ValueError(f"Expected v [B, T, {self.n_pairs}], got {tuple(v.shape)}")
        bsz, seqlen, _ = v.shape
        orig_dtype = v.dtype
        if seqlen == 0:
            return torch.empty((bsz, 0, self.n_pairs, 2), device=v.device, dtype=orig_dtype)
        work_dtype = self._work_dtype(orig_dtype)
        seg_ids = _compute_doc_segment_ids(doc_ids.to(device=v.device), (bsz, seqlen)) if doc_ids is not None else None
        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            vw = v.to(dtype=work_dtype)
            rho = self.rho(dtype=work_dtype).to(device=v.device).view(1, self.n_pairs, 1)
            th = self.theta.to(device=v.device, dtype=work_dtype).view(1, self.n_pairs)
            cos_t = torch.cos(th)
            sin_t = torch.sin(th)
            b_vec = self.b.to(device=v.device, dtype=work_dtype).view(1, self.n_pairs, 2)

            state = torch.zeros((bsz, self.n_pairs, 2), device=v.device, dtype=work_dtype)
            outs: list[torch.Tensor] = []
            for t in range(seqlen):
                if seg_ids is not None and t > 0:
                    keep = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1).to(dtype=work_dtype)
                    state = state * keep
                if t == 0:
                    state = vw[:, 0].unsqueeze(-1) * b_vec
                else:
                    rx = state[..., 0] * cos_t - state[..., 1] * sin_t
                    ry = state[..., 0] * sin_t + state[..., 1] * cos_t
                    rot = torch.stack((rx, ry), dim=-1)
                    state = rho * rot + vw[:, t].unsqueeze(-1) * b_vec
                outs.append(state)
            res_w = torch.stack(outs, dim=1)
        return res_w.to(dtype=orig_dtype)


# ============================================================================
# SECTION 2: Chord v7.0 Student Delta Bank & Sub-Layer
# ============================================================================

class ChordV70DeltaBank(nn.Module):
    """Single Chord v7.0 Delta state bank with pre->post-read lift, `conj3` SiLU conv,
    asymmetric `(r_k, r_v)` state projection, optional BIBO oscillatory RoPE scan, and Clos-3 output."""

    def __init__(
        self,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        *,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1.0e-6,
        use_clos3_out: bool = True,
        strict_clos3: bool = False,
        clos_b: int | None = None,
        clos_a_mid: int | None = None,
        use_oscillatory_rope: bool = False,
        osc_rho: float = 0.9,
        osc_pairs: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.qkv_dim = 2 * self.key_dim + self.value_dim
        self.use_oscillatory_rope = bool(use_oscillatory_rope)

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv = SegConjConv4SiLU(self.qkv_dim, kernel_size=conv_kernel_size)
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGatedV70(self.head_v_dim, eps=rms_norm_eps, unit_offset=False)
        self.out_proj = _make_linear_or_clos3(
            self.value_dim,
            self.hidden_size,
            use_clos3=use_clos3_out,
            clos_b=clos_b,
            clos_a_mid=clos_a_mid,
            strict_clos3=strict_clos3,
        )

        if self.use_oscillatory_rope:
            self.osc_in = nn.Linear(self.hidden_size, osc_pairs, bias=False)
            self.osc_scan = OscillatoryRoPEScanV70(osc_pairs, init_rho=osc_rho)
            self.osc_out = nn.Linear(osc_pairs * 2, self.hidden_size, bias=False)
            with torch.no_grad():
                # Zero-init residual so Step 0 preserves exact zero-shot DeltaNet transport!
                self.osc_out.weight.zero_()
        else:
            self.osc_in = None
            self.osc_scan = None
            self.osc_out = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        qkv_pre = self.in_proj_qkv(x)
        qkv = self.conv(qkv_pre, doc_ids=doc_ids)
        q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)

        work_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or self.in_proj_a.weight.dtype == torch.float64)
            else torch.float32
        )
        # Promote operands BEFORE contractions (autocast disabled) so mixed FP32/FP16 & FP16/FP16 never crash or overflow (B6)!
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            a_proj = F.linear(
                xw,
                self.in_proj_a.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=work_dtype),
            )
            a_in = a_proj + self.dt_bias.to(device=x.device, dtype=work_dtype)
            a_scale = torch.exp(self.A_log.to(device=x.device, dtype=work_dtype))
            a = torch.exp(-a_scale * F.softplus(a_in))
            b_proj = F.linear(
                xw,
                self.in_proj_b.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=work_dtype),
            )
            beta = torch.sigmoid(b_proj)

        delta_out, s_final, s_seq = run_gated_delta_recurrence(
            q,
            k,
            v,
            a,
            beta,
            doc_ids=doc_ids,
            l2_norm_qk=True,
            scale_q_by_inv_sqrt_rk=True,
            use_post_read_lift=True,
            return_states=return_trace,
        )
        normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)
        out = self.out_proj(normed)
        osc_r_trace: torch.Tensor | None = None
        if self.use_oscillatory_rope and self.osc_in is not None and self.osc_scan is not None and self.osc_out is not None:
            osc_v = self.osc_in(x)
            osc_r = self.osc_scan(osc_v, doc_ids=doc_ids).reshape(bsz, seqlen, self.osc_scan.n_pairs * 2)
            osc_r_trace = osc_r
            out = out + self.osc_out(osc_r)
        if return_trace:
            tr: dict[str, Any] = {
                "q": q,
                "k": k,
                "v": v,
                "z": z,
                "a": a,
                "beta": beta,
                "S_final": s_final,
                "S_states": s_seq,
                "out": out,
            }
            if osc_r_trace is not None:
                tr["osc_state"] = osc_r_trace
            return out, tr
        return out


class ChordV70DeltaSubLayer(nn.Module):
    """One Delta sub-layer inside a `ChordV70MacroBlock`: pre-norm + Delta bank + post-norm + SwiGLU."""

    def __init__(self, cfg: ChordV70Config, macro_idx: int, sub_idx: int = 0) -> None:
        super().__init__()
        rk, rv = cfg.macro_delta_dims(macro_idx)
        ffn_w = cfg.ffn_size_for_layer(macro_idx, sub_idx)
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mixer = ChordV70DeltaBank(
            cfg.hidden_size,
            cfg.delta_num_k_heads,
            cfg.delta_num_v_heads,
            rk,
            rv,
            conv_kernel_size=cfg.conv_kernel_size,
            rms_norm_eps=cfg.rms_norm_eps,
            use_clos3_out=cfg.use_clos3,
            strict_clos3=cfg.strict_clos3,
            clos_b=cfg.clos_b,
            clos_a_mid=cfg.clos_a_mid,
            use_oscillatory_rope=cfg.use_oscillatory_rope,
            osc_rho=cfg.osc_rho,
            osc_pairs=cfg.osc_pairs,
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, ffn_w)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_res = self.mixer(xn, doc_ids=doc_ids, return_trace=return_trace)
        if return_trace:
            m_out, m_tr = m_res  # type: ignore[misc]
        else:
            m_out = m_res  # type: ignore[assignment]
            m_tr = None
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert m_tr is not None and f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_tr,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out


# ============================================================================
# SECTION 3: Qwen3.5 / Qwen3.8 Hybrid Teacher DeltaNet Mixer & Sub-Layer
# ============================================================================

class QwenGatedDeltaNetMixer(nn.Module):
    """Exact PyTorch reference for HF `Qwen3_5GatedDeltaNet` (`linear_attn`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.delta_num_k_heads
        self.num_v_heads = cfg.delta_num_v_heads
        self.head_k_dim = cfg.delta_head_k_dim
        self.head_v_dim = cfg.delta_head_v_dim
        self.key_dim = cfg.delta_key_dim
        self.value_dim = cfg.delta_value_dim
        self.qkv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = cfg.conv_kernel_size

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.qkv_dim, self.qkv_dim, kernel_size=self.conv_kernel_size, groups=self.qkv_dim, bias=False
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = RMSNormGatedV70(self.head_v_dim, eps=cfg.rms_norm_eps, unit_offset=False)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        bsz, seqlen, _ = x.shape
        qkv_pre = self.in_proj_qkv(x)
        qkv = F.silu(doc_masked_causal_conv1d(qkv_pre, self.conv1d.weight, self.conv1d.bias, doc_ids=doc_ids))
        q_flat, k_flat, v_flat = torch.split(qkv, (self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        k = k_flat.view(bsz, seqlen, self.num_k_heads, self.head_k_dim)
        v = v_flat.view(bsz, seqlen, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x).view(bsz, seqlen, self.num_v_heads, self.head_v_dim)

        work_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or self.in_proj_a.weight.dtype == torch.float64)
            else torch.float32
        )
        # Promote operands BEFORE contractions (autocast disabled) so mixed FP32/FP16 & FP16/FP16 never crash or overflow (B6)!
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(dtype=work_dtype)
            a_proj = F.linear(
                xw,
                self.in_proj_a.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_a.bias is None else self.in_proj_a.bias.to(device=x.device, dtype=work_dtype),
            )
            a_in = a_proj + self.dt_bias.to(device=x.device, dtype=work_dtype)
            a_scale = torch.exp(self.A_log.to(device=x.device, dtype=work_dtype))
            a = torch.exp(-a_scale * F.softplus(a_in))
            b_proj = F.linear(
                xw,
                self.in_proj_b.weight.to(device=x.device, dtype=work_dtype),
                None if self.in_proj_b.bias is None else self.in_proj_b.bias.to(device=x.device, dtype=work_dtype),
            )
            beta = torch.sigmoid(b_proj)

        # Direct post-update read `S_post @ q` (matching official Qwen3.5 reference!)
        delta_out, s_final, s_seq = run_gated_delta_recurrence(
            q,
            k,
            v,
            a,
            beta,
            doc_ids=doc_ids,
            l2_norm_qk=True,
            scale_q_by_inv_sqrt_rk=True,
            use_post_read_lift=False,
            return_states=return_trace,
        )
        normed = self.norm(delta_out, z).reshape(bsz, seqlen, self.value_dim)
        out = self.out_proj(normed)
        if return_trace:
            return out, {
                "q": q,
                "k": k,
                "v": v,
                "z": z,
                "a": a,
                "beta": beta,
                "S_final": s_final,
                "S_states": s_seq,
                "out": out,
            }
        return out


class QwenDeltaSubLayer(nn.Module):
    """Single Qwen3.5/3.8 DeltaNet decoder layer (`1+w` RMSNorm + `linear_attn` + `SwiGLU`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mixer = QwenGatedDeltaNetMixer(cfg)
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_res = self.mixer(xn, doc_ids=doc_ids, return_trace=return_trace)
        if return_trace:
            m_out, m_tr = m_res  # type: ignore[misc]
        else:
            m_out = m_res  # type: ignore[assignment]
            m_tr = None
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert m_tr is not None and f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_tr,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out
