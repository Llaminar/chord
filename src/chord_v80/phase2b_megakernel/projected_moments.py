# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Shared value-side rank-r projected cross-moments R_g = C_g U, exact Chan merge, and residual certificate."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.config import build_rope_slow_masks_v80, compact_dyadic_layout_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.numerics.jacobi import top_k_eigh_f64
from chord_v80.phase2b_megakernel.config import Phase2BMegakernelConfigV80
from chord_v80.phase2b_megakernel.key_envelope import (
    build_key_envelope_basis_v80,
    compute_leaf_key_envelope_v80,
    eval_clipped_secant_tilt_v80,
    merge_key_envelope_v80,
)
from chord_v80.phase2b_megakernel.m67_m68_cert import (
    _M68_SYM_DIM_V80,
    build_rope_band_table_v80,
    compute_leaf_m67_m68_stats_v80,
    merge_m67_m68_stats_v80,
)

__all__ = [
    "ProjectedDyadicStateV80",
    "build_orthonormal_value_basis_v80",
    "dequantize_kv_int8_v80",
    "eval_lean_m63_closed_cell_v80",
    "eval_projected_closed_cell_v80",
    "merge_projected_chan_v80",
    "quantize_kv_int8_v80",
]


@torch.no_grad()
def build_orthonormal_value_basis_v80(
    num_kv_heads: int,
    head_dim: int,
    rank_r: int,
    *,
    v_samples: Tensor | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Construct orthonormal value-side basis ``U [H_kv, D, r]`` (``U^T U = I_r``) via QR / SVD on GPU."""
    h_kv, d_h, r = int(num_kv_heads), int(head_dim), int(rank_r)
    if h_kv < 1 or d_h < 1 or r < 1 or r > d_h:
        raise ValueError(f"Invalid basis dims (H_kv={h_kv}, D={d_h}, r={r}); require 1 <= r <= D")
    dev = torch.device(device)
    if v_samples is not None:
        if v_samples.ndim != 3 or int(v_samples.size(0)) != h_kv or int(v_samples.size(2)) != d_h:
            raise ValueError(f"v_samples shape {tuple(v_samples.shape)} != ({h_kv}, N, {d_h})")
        v_f64 = v_samples.to(device=dev, dtype=torch.float64)
        # Gram matrix V^T V [H_kv, D, D] + pure-device top-r Jacobi/Krylov eigensolver (0 torch.linalg!)
        gram = torch.matmul(v_f64.transpose(-1, -2), v_f64)
        u_mat = torch.stack([top_k_eigh_f64(gram[h], r, use_cuda_graph=False)[1] for h in range(h_kv)], dim=0)
        return u_mat.contiguous().to(dtype=dtype)

    # Deterministic orthonormal DCT-II basis (100% pure tensor ops, zero RNG, zero .linalg, FakeCUDA-safe!)
    w_dt = torch.float64 if dtype == torch.float64 else torch.float32
    n_idx = torch.arange(d_h, device=dev, dtype=w_dt).unsqueeze(1)  # [D, 1]
    k_idx = torch.arange(r, device=dev, dtype=w_dt).unsqueeze(0)    # [1, r]
    angle = (math.pi / float(d_h)) * (n_idx + 0.5) * k_idx
    basis = torch.cos(angle)
    scale = torch.where(
        k_idx == 0.0,
        torch.full((1, r), math.sqrt(1.0 / float(d_h)), device=dev, dtype=w_dt),
        torch.full((1, r), math.sqrt(2.0 / float(d_h)), device=dev, dtype=w_dt),
    )
    u_1 = (basis * scale).contiguous()  # [D, r], exact orthonormal columns U^T U = I_r!
    return u_1.unsqueeze(0).expand(h_kv, d_h, r).contiguous().to(dtype=dtype)


@torch.no_grad()
def quantize_kv_int8_v80(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per-token symmetric INT8 quantization ``x ≈ q_i8 * scale`` (1 B/elem + 4 B FP32 scale)."""
    x_f32 = x.to(torch.float32)
    amax = x_f32.abs().amax(dim=-1)
    scale = (amax / 127.0).clamp_min(1.0e-8)
    q_i8 = torch.round(x_f32 / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q_i8, scale


@torch.no_grad()
def _cast_outward_v80(x: Tensor, dst_dtype: torch.dtype, *, up: bool) -> Tensor:
    """Directed outward rounding ``x -> dst_dtype`` (down for k_min, up for k_max; 0 FakeCUDA traps)."""
    if x.dtype == dst_dtype:
        return x
    y = x.to(dst_dtype)
    yf = y.to(x.dtype)
    need = (yf < x) if up else (yf > x)
    lim = torch.full_like(y, float("inf") if up else -float("inf"))
    return torch.where(need, torch.nextafter(y, lim), y)


@torch.no_grad()
def dequantize_kv_int8_v80(q_i8: Tensor, scale: Tensor, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Exact inverse of ``quantize_kv_int8_v80``."""
    return (q_i8.to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)).to(dtype=dtype)


@torch.no_grad()
def merge_projected_chan_v80(
    r_left: Tensor,
    r_right: Tensor,
    v_sum_left: Tensor,
    v_sum_right: Tensor,
    delta_k_left: Tensor,
    delta_k_right: Tensor,
    u_basis: Tensor,
    *,
    rho_perp_left: Tensor | None = None,
    rho_perp_right: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Exact ``O(r D)`` projected Chan merge: ``R_p = R_L + R_R + d_L (U^T v_L)^T + d_R (U^T v_R)^T``.

    Algebraically identical to ``C_p @ U`` for all tree heights (ZERO merge drift!), with ``16x`` smaller
    memory (``4 KiB`` vs ``64 KiB`` at ``D=128, r=8``) and additive residual certificate ``rho_p = rho_L + rho_R``.
    """
    acc_dt = torch.float64 if (r_left.dtype == torch.float64 or u_basis.dtype == torch.float64) else torch.float32
    # Align dimensions cleanly: support [B, H_kv, N, D, r], [B, H_kv, D, r], and [H_kv, D, r]
    if r_left.ndim == 5:
        u_op = u_basis.to(acc_dt).unsqueeze(0).unsqueeze(2)  # [1, H_kv, 1, D, r]
    elif r_left.ndim == 4:
        u_op = u_basis.to(acc_dt).unsqueeze(0)               # [1, H_kv, D, r]
    elif r_left.ndim == 3:
        u_op = u_basis.to(acc_dt)                            # [H_kv, D, r]
    else:
        raise ValueError(f"r_left must be 3D, 4D, or 5D [..., D, r], got {tuple(r_left.shape)}")

    vt_l = torch.matmul(v_sum_left.to(acc_dt).unsqueeze(-2), u_op).squeeze(-2)   # [..., r]
    vt_r = torch.matmul(v_sum_right.to(acc_dt).unsqueeze(-2), u_op).squeeze(-2)  # [..., r]
    r_p = (
        r_left.to(acc_dt)
        + r_right.to(acc_dt)
        + delta_k_left.to(acc_dt).unsqueeze(-1) * vt_l.unsqueeze(-2)
        + delta_k_right.to(acc_dt).unsqueeze(-1) * vt_r.unsqueeze(-2)
    ).to(dtype=r_left.dtype)
    rho_p = None
    if rho_perp_left is not None and rho_perp_right is not None:
        rho_p = (rho_perp_left.to(acc_dt) + rho_perp_right.to(acc_dt)).to(dtype=rho_perp_left.dtype)
    return r_p, rho_p


@torch.no_grad()
def eval_projected_closed_cell_v80(
    q_sc: Tensor,       # [..., D]
    r_proj: Tensor,     # [..., D, r]
    u_basis: Tensor,    # [..., D, r]
    v_mean: Tensor,     # [..., D]
    s_tot: Tensor,      # [...]
    width: Tensor,      # [...]
    radius: Tensor,     # [...]
    rho_perp: Tensor,   # [...]
    *,
    proj_err_thresh: float = 0.10,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate projected affine cell output ``v_mean + s_tot * (q @ R_g) @ U^T`` + exact error certificate.

    Returns ``(y_proj [..., D], err_bound [...], need_escalate [...] bool)`` where:
    ``||y_proj - y_full||_2 <= err_bound = |s_tot| * min(width, ||q||_2 * radius) * rho_perp``.
    """
    acc_dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    q_a = q_sc.to(acc_dt)
    r_a = r_proj.to(acc_dt)
    u_a = u_basis.to(acc_dt)
    z_r = torch.matmul(q_a.unsqueeze(-2), r_a).squeeze(-2)                        # [..., r]
    qc_proj = torch.matmul(z_r.unsqueeze(-2), u_a.transpose(-1, -2)).squeeze(-2)  # [..., D]
    s_a = s_tot.to(acc_dt)
    y_proj = v_mean.to(acc_dt) + s_a.unsqueeze(-1) * qc_proj

    q_norm = torch.sqrt((q_a * q_a).sum(dim=-1).clamp_min(0.0))
    delta_bound = torch.minimum(width.to(acc_dt).clamp_min(0.0), q_norm * radius.to(acc_dt).clamp_min(0.0))
    err_bound = s_a.abs() * delta_bound * rho_perp.to(acc_dt).clamp_min(0.0)
    need_esc = (~torch.isfinite(err_bound)) | (err_bound > float(proj_err_thresh))
    return y_proj.to(dtype=q_sc.dtype), err_bound.to(dtype=torch.float32), need_esc


@torch.no_grad()
def eval_lean_m63_closed_cell_v80(
    q_sc: Tensor,        # [..., D]
    r_proj: Tensor,      # [..., D, r]
    u_basis: Tensor,     # [..., D, r]
    v_mean: Tensor,      # [..., D]
    cnt_g: Tensor,       # [...]
    lo_x: Tensor,        # [...]
    bar_x: Tensor,       # [...]
    width: Tensor,       # [...]
    radius: Tensor,      # [...]
    rho_perp: Tensor,    # [...]
    v_norm_max: Tensor,  # [...]
    *,
    proj_err_thresh: float = 0.25,
) -> tuple[Tensor, Tensor, Tensor]:
    """Lean Modules #63/#64 zero-slack ``m_cert``, sharp convex tilt ``beta_u(1/64)``, & radial ball-clipped ``R_g``.

    Returns ``(m_cert [...], o_cell [..., D], use_proj [...] bool)`` satisfying:
    1. ``m_cert >= bar_x`` ALWAYS, with strictly ``0.0`` constant positive slack on wide cells (``w > 1.0``).
    2. ``a_eff = min(a_raw, (cnt - 1) * max(w - a_raw, 0))`` & ``beta_u = 1 / max(1, (64/63) * a_eff)``
       (Lean #64 ``spread64`` + ``b64``: guarantees token weights ``w_i >= 1/64 > 0`` & ``1.969x`` stronger ``R_g``!).
    3. Radial metric-projection clipping ``Pi_{M_u}(o_proj)`` guarantees ``||o_cell||_2 <= M_u = v_norm_max``
       and is provably non-expansive to every convex target ``||o_true||_2 <= M_u``.
    """
    acc_dt = torch.float64 if q_sc.dtype == torch.float64 else torch.float32
    w_a = width.to(acc_dt).clamp_min(0.0)
    bx_a = bar_x.to(acc_dt)
    lo_a = lo_x.to(acc_dt)
    cnt_a = cnt_g.to(acc_dt).clamp_min(1.0)
    narrow_boost = torch.where(w_a <= 1.0, (w_a * w_a) * 0.0625, torch.zeros_like(w_a))
    m_cert = bx_a + narrow_boost

    # Lean #66 clipped secant-minimax tilt b* = min(b64, sec66(-a_eff, h)): w_i >= 1/64, 0 over-tilt!
    beta_u = eval_clipped_secant_tilt_v80(cnt_a, lo_a, bx_a, w_a)
    s_tot = beta_u / cnt_a

    y_proj, _, need_esc = eval_projected_closed_cell_v80(
        q_sc.to(acc_dt), r_proj, u_basis, v_mean.to(acc_dt), s_tot, w_a, radius, rho_perp,
        proj_err_thresh=proj_err_thresh,
    )
    use_proj = (~need_esc) & torch.isfinite(y_proj).all(dim=-1)
    # Radial metric-projection clipping onto ||o||_2 <= M_u = v_norm_max (Lean #63 Theorem 3.4!)
    m_u = v_norm_max.to(acc_dt).clamp_min(0.0)
    o_norm = torch.sqrt((y_proj * y_proj).sum(dim=-1).clamp_min(0.0))
    need_clip = (o_norm > m_u) & (o_norm > 0.0) & (m_u > 0.0)
    clip_sc = torch.where(need_clip, m_u / o_norm.clamp_min(1.0e-30), torch.ones_like(o_norm))
    y_clip = y_proj * clip_sc.unsqueeze(-1)
    o_cell = torch.where(use_proj.unsqueeze(-1), y_clip, v_mean.to(acc_dt))
    return m_cert.to(dtype=q_sc.dtype), o_cell.to(dtype=q_sc.dtype), use_proj


class ProjectedDyadicStateV80:
    """Phase 2B per-layer KV + compact dyadic tree with rank-r ``R_g = C_g U`` & INT8/BF16 KV support."""

    def __init__(
        self,
        *,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        config: Phase2BMegakernelConfigV80,
        device: torch.device | str = "cpu",
        kv_dtype: torch.dtype = torch.bfloat16,
        u_basis: Tensor | None = None, w_k_basis: Tensor | None = None, k_anchor: Tensor | None = None,
        k_kv_anchor: Tensor | None = None, v_kv_anchor: Tensor | None = None,
        rope_inv_freq: Tensor | tuple[float, ...] | None = None,
    ) -> None:
        config.validate()
        if batch_size < 1 or num_kv_heads < 1 or head_dim < 1:
            raise ValueError("batch_size, num_kv_heads, head_dim must be >= 1")
        if config.rank_r > head_dim:
            raise ValueError(f"rank_r={config.rank_r} cannot exceed head_dim={head_dim}")
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.config = config
        self.device = torch.device(device)
        self.kv_dtype = kv_dtype
        self.acc_dtype = config.acc_dtype
        self.proj_dtype = config.proj_dtype
        self.rank_r = int(config.rank_r)
        self.key_rank_r = min(int(config.key_rank_r), self.head_dim)
        self.max_seq_len = int(config.max_seq_len)
        self.sink_len = int(config.sink_len)
        self.page_size = int(config.page_size)
        self.min_cross_level = int(config.min_cross_level)
        self.kv_quant = config.kv_quant

        max_lv, level_sizes, level_offsets, n_nodes = compact_dyadic_layout_v80(
            self.max_seq_len, self.sink_len, self.page_size
        )
        self.max_leaves = max_lv
        self.num_levels = len(level_sizes)
        self.level_sizes = level_sizes
        self.level_offsets = level_offsets
        self.level_offsets_t = torch.cat(
            [torch.full((1,), off, device=self.device, dtype=torch.int64) for off in level_offsets]
        )
        self.level_slow_mask_bool, self.level_slow_active_bool = build_rope_slow_masks_v80(
            self.head_dim, self.page_size, self.num_levels, device=self.device, rope_theta=config.rope_theta,
            rope_inv_freq=rope_inv_freq, partial_rotary_factor=config.partial_rotary_factor,
            rope_interleaved=config.rope_interleaved,
        )
        self.level_slow_mask_i8 = self.level_slow_mask_bool.to(torch.int8).contiguous()
        self.level_slow_active_i8 = self.level_slow_active_bool.to(torch.int8).contiguous()
        self.envelope_mode = config.envelope_mode
        bt_cpu, hs_cpu = build_rope_band_table_v80(
            self.head_dim, self.page_size, self.num_levels, rope_theta=config.rope_theta,
            partial_rotary_factor=config.partial_rotary_factor, rope_scaling_factor=config.rope_scaling_factor,
        )
        self.host_band_has_slow: tuple[bool, ...] = (
            tuple(bool(x) for x in hs_cpu.tolist()) if not _is_fake_mode_active() else (True,) * self.num_levels
        )
        self.rope_band_table = bt_cpu.to(device=self.device).contiguous()
        self.rope_band_has_slow = hs_cpu.to(device=self.device).contiguous()
        self.n_nodes = n_nodes
        self.cross_start_offset = (
            level_offsets[self.min_cross_level] if self.min_cross_level < self.num_levels else n_nodes
        )
        self.n_cross_nodes = max(0, n_nodes - self.cross_start_offset)

        b, hkv, t_max, d = self.batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim
        if self.kv_quant == "int8":
            self.k_buf = torch.zeros((b, hkv, t_max, d), device=self.device, dtype=torch.int8)
            self.v_buf = torch.zeros((b, hkv, t_max, d), device=self.device, dtype=torch.int8)
            self.k_scale = torch.ones((b, hkv, t_max), device=self.device, dtype=torch.float32)
            self.v_scale = torch.ones((b, hkv, t_max), device=self.device, dtype=torch.float32)
        else:
            self.k_buf = torch.zeros((b, hkv, t_max, d), device=self.device, dtype=kv_dtype)
            self.v_buf = torch.zeros((b, hkv, t_max, d), device=self.device, dtype=kv_dtype)
            self.k_scale = torch.empty((0,), device=self.device, dtype=torch.float32)
            self.v_scale = torch.empty((0,), device=self.device, dtype=torch.float32)

        self.u_basis = (
            build_orthonormal_value_basis_v80(
                hkv, d, self.rank_r, device=self.device, dtype=self.proj_dtype
            )
            if u_basis is None
            else u_basis.to(device=self.device, dtype=self.proj_dtype).contiguous()
        )
        if tuple(self.u_basis.shape) != (hkv, d, self.rank_r):
            raise ValueError(f"u_basis shape {tuple(self.u_basis.shape)} != {(hkv, d, self.rank_r)}")

        self.w_k_basis = (
            build_key_envelope_basis_v80(hkv, d, self.key_rank_r, device=self.device, dtype=self.acc_dtype)
            if w_k_basis is None
            else w_k_basis.to(device=self.device, dtype=self.acc_dtype).contiguous()
        )
        if tuple(self.w_k_basis.shape) != (hkv, d, self.key_rank_r):
            raise ValueError(f"w_k_basis shape {tuple(self.w_k_basis.shape)} != {(hkv, d, self.key_rank_r)}")
        if w_k_basis is not None and not _is_fake_mode_active():
            wf = self.w_k_basis.to(torch.float64)
            gram = torch.matmul(wf.transpose(-1, -2), wf)
            eye = torch.eye(self.key_rank_r, device=self.device, dtype=torch.float64).unsqueeze(0)
            if float((gram - eye).abs().max().item()) > 1.0e-3:
                raise ValueError("w_k_basis columns must be orthonormal (max |W^T W - I| > 1e-3)")
        self.k_anchor = (
            torch.zeros((hkv, d), device=self.device, dtype=self.acc_dtype) if k_anchor is None
            else k_anchor.to(device=self.device, dtype=self.acc_dtype).contiguous()
        )
        self.k_kv_anchor = (
            torch.zeros((hkv, d), device=self.device, dtype=self.acc_dtype) if k_kv_anchor is None
            else k_kv_anchor.to(device=self.device, dtype=self.acc_dtype).contiguous()
        )
        self.v_kv_anchor = (
            torch.zeros((hkv, d), device=self.device, dtype=self.acc_dtype) if v_kv_anchor is None
            else v_kv_anchor.to(device=self.device, dtype=self.acc_dtype).contiguous()
        )
        if any(tuple(t.shape) != (hkv, d) for t in (self.k_anchor, self.k_kv_anchor, self.v_kv_anchor)):
            raise ValueError(f"k_anchor shape {tuple(self.k_anchor.shape)} / kv_anchor != {(hkv, d)}")

        z_acc = (b, hkv, n_nodes)
        self.counts = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.k_min = torch.zeros((*z_acc, d), device=self.device, dtype=kv_dtype)
        self.k_max = torch.zeros((*z_acc, d), device=self.device, dtype=kv_dtype)
        self.k_mean = torch.zeros((*z_acc, d), device=self.device, dtype=self.acc_dtype)
        self.v_sum = torch.zeros((*z_acc, d), device=self.device, dtype=self.acc_dtype)
        self.radius = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.rho_perp = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.v_norm_max = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.kp_min = torch.zeros((*z_acc, self.key_rank_r), device=self.device, dtype=kv_dtype)
        self.kp_max = torch.zeros((*z_acc, self.key_rank_r), device=self.device, dtype=kv_dtype)
        self.r_par = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.r_perp = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.r_full = torch.zeros(z_acc, device=self.device, dtype=self.acc_dtype)
        self.r_proj_hi = torch.zeros(
            (b, hkv, max(1, self.n_cross_nodes), d, self.rank_r), device=self.device, dtype=self.proj_dtype
        )
        m67_on = self.envelope_mode == "m67_m68"
        self.pair_r = torch.zeros((*z_acc, d // 2) if m67_on else (0,), device=self.device, dtype=kv_dtype)
        self.pair_rho = torch.zeros((*z_acc, d // 2) if m67_on else (0,), device=self.device, dtype=kv_dtype)
        self.cov_proj = torch.zeros(
            (*z_acc, _M68_SYM_DIM_V80) if m67_on else (0,), device=self.device, dtype=self.acc_dtype
        )
        self.var_perp = torch.zeros(z_acc if m67_on else (0,), device=self.device, dtype=self.acc_dtype)
        self.row_lens_t = torch.zeros((b,), device=self.device, dtype=torch.int64)
        self.row_leaves_t = torch.zeros((b,), device=self.device, dtype=torch.int64)
        self.host_row_lens: list[int] = [0] * b
        self.host_row_leaves: list[int] = [0] * b

    def reset(self) -> None:
        """Zero dynamic counters & tree buffers in place (preserves fixed orthonormal basis U)."""
        for buf in (
            self.counts, self.rho_perp, self.v_norm_max, self.kp_min, self.kp_max, self.r_par, self.r_perp,
            self.r_full, self.r_proj_hi, self.pair_r, self.pair_rho, self.cov_proj, self.var_perp,
            self.row_lens_t, self.row_leaves_t,
        ):
            buf.zero_()
        self.host_row_lens = [0] * self.batch_size
        self.host_row_leaves = [0] * self.batch_size

    def read_kv_slice(self, t0: int, t1: int, *, dtype: torch.dtype | None = None) -> tuple[Tensor, Tensor]:
        """Read ``[t0, t1)`` K/V tensors, transparently dequantizing when ``kv_quant == 'int8'``."""
        out_dt = self.kv_dtype if dtype is None else dtype
        if self.kv_quant == "int8":
            k_out = dequantize_kv_int8_v80(self.k_buf[:, :, t0:t1, :], self.k_scale[:, :, t0:t1], dtype=out_dt)
            v_out = dequantize_kv_int8_v80(self.v_buf[:, :, t0:t1, :], self.v_scale[:, :, t0:t1], dtype=out_dt)
            return k_out, v_out
        return self.k_buf[:, :, t0:t1, :].to(out_dt), self.v_buf[:, :, t0:t1, :].to(out_dt)

    @torch.no_grad()
    def append_tokens(self, k_new: Tensor, v_new: Tensor) -> tuple[int, int]:
        """Append uniform ``[B, H_kv, T_new, D]`` KV tokens & update projected rank-r dyadic tree."""
        if k_new.ndim != 4 or v_new.ndim != 4 or tuple(k_new.shape) != tuple(v_new.shape):
            raise ValueError(f"K/V must be matching 4D tensors, got {tuple(k_new.shape)} / {tuple(v_new.shape)}")
        b_s, hkv, t_new, d_h = (int(k_new.size(i)) for i in range(4))
        if b_s != self.batch_size or hkv != self.num_kv_heads or d_h != self.head_dim:
            raise ValueError(f"KV dims {(b_s, hkv, d_h)} != {(self.batch_size, self.num_kv_heads, self.head_dim)}")
        old_len = self.host_row_lens[0]
        new_len = old_len + t_new
        if new_len > self.max_seq_len:
            raise ValueError(f"Append length {new_len} exceeds max_seq_len={self.max_seq_len}")
        if t_new == 0:
            return old_len, new_len

        k_dev, v_dev = k_new.to(device=self.device), v_new.to(device=self.device)
        ka_v = self.k_kv_anchor.to(device=self.device, dtype=torch.float32).view(1, hkv, 1, d_h)
        va_v = self.v_kv_anchor.to(device=self.device, dtype=torch.float32).view(1, hkv, 1, d_h)
        if self.kv_quant == "int8":
            kq, ks = quantize_kv_int8_v80(k_dev.to(torch.float32) - ka_v)
            vq, vs = quantize_kv_int8_v80(v_dev.to(torch.float32) - va_v)
            self.k_buf[:, :, old_len:new_len, :], self.k_scale[:, :, old_len:new_len] = kq, ks
            self.v_buf[:, :, old_len:new_len, :], self.v_scale[:, :, old_len:new_len] = vq, vs
        else:
            self.k_buf[:, :, old_len:new_len, :] = (k_dev - ka_v.to(k_dev.dtype)).to(self.kv_dtype)
            self.v_buf[:, :, old_len:new_len, :] = (v_dev - va_v.to(v_dev.dtype)).to(self.kv_dtype)

        old_lv = self.host_row_leaves[0]
        new_lv = max(0, new_len - self.sink_len) // self.page_size
        self.host_row_lens = [new_len] * b_s
        self.host_row_leaves = [new_lv] * b_s
        self.row_lens_t.fill_(new_len)
        self.row_leaves_t.fill_(new_lv)

        if new_lv > old_lv:
            self._update_leaves_and_ancestors(old_lv, new_lv)
        return old_len, new_len

    def _update_leaves_and_ancestors(self, p0: int, p1: int) -> None:
        p_sz = self.page_size
        n_p = p1 - p0
        t0, t1 = self.sink_len + p0 * p_sz, self.sink_len + p1 * p_sz
        k_sl, v_sl = self.read_kv_slice(t0, t1, dtype=self.acc_dtype)
        b, hkv, d = self.batch_size, self.num_kv_heads, self.head_dim
        k_l = k_sl.reshape(b, hkv, n_p, p_sz, d)
        v_l = v_sl.reshape(b, hkv, n_p, p_sz, d)

        kmin = _cast_outward_v80(k_l.amin(dim=3), self.kv_dtype, up=False)
        kmax = _cast_outward_v80(k_l.amax(dim=3), self.kv_dtype, up=True)
        kmean = k_l.mean(dim=3)
        vsum = v_l.sum(dim=3)
        kc = k_l - kmean.unsqueeze(3)
        rad = torch.sqrt((kc * kc).sum(dim=-1).clamp_min(0.0)).amax(dim=-1)

        # Exact residual value-norm sum rho_perp = sum_t ||v_t - U (U^T v_t)||_2 (4 B/node!)
        u_a = self.u_basis.to(self.acc_dtype).view(1, hkv, 1, 1, d, self.rank_r)
        vt_u = torch.matmul(v_l.unsqueeze(-2), u_a).squeeze(-2)                # [B, H_kv, n_p, p_sz, r]
        v_rec = torch.matmul(vt_u.unsqueeze(-2), u_a.transpose(-1, -2)).squeeze(-2)
        v_res = v_l - v_rec
        rho_l = torch.sqrt((v_res * v_res).sum(dim=-1).clamp_min(0.0)).sum(dim=-1)  # [B, H_kv, n_p]
        vmax_l = torch.sqrt((v_l * v_l).sum(dim=-1).clamp_min(0.0)).amax(dim=-1)    # [B, H_kv, n_p]

        self.counts[:, :, p0:p1].fill_(float(p_sz))
        self.k_min[:, :, p0:p1, :] = kmin
        self.k_max[:, :, p0:p1, :] = kmax
        self.k_mean[:, :, p0:p1, :] = kmean
        self.v_sum[:, :, p0:p1, :] = vsum
        self.radius[:, :, p0:p1] = rad
        self.rho_perp[:, :, p0:p1] = rho_l
        self.v_norm_max[:, :, p0:p1] = vmax_l
        kp_mn, kp_mx, rp_l, re_l, rf_l = compute_leaf_key_envelope_v80(
            k_l, self.w_k_basis, self.k_anchor, box_dtype=self.kv_dtype, acc_dtype=self.acc_dtype
        )
        self.kp_min[:, :, p0:p1, :] = kp_mn
        self.kp_max[:, :, p0:p1, :] = kp_mx
        self.r_par[:, :, p0:p1] = rp_l
        self.r_perp[:, :, p0:p1] = re_l
        self.r_full[:, :, p0:p1] = rf_l
        if self.envelope_mode == "m67_m68":
            pr_l, prho_l, cov_l, vp_l = compute_leaf_m67_m68_stats_v80(
                k_l, kmean, self.w_k_basis, box_dtype=self.kv_dtype, acc_dtype=self.acc_dtype
            )
            self.pair_r[:, :, p0:p1, :], self.pair_rho[:, :, p0:p1, :] = pr_l, prho_l
            self.cov_proj[:, :, p0:p1, :], self.var_perp[:, :, p0:p1] = cov_l, vp_l

        if self.min_cross_level == 0 and self.n_cross_nodes > 0:
            r_l = torch.matmul(kc.transpose(-1, -2), vt_u)  # [B, H_kv, n_p, D, r]
            self.r_proj_hi[:, :, p0:p1, :, :] = r_l.to(self.proj_dtype)

        for lvl in range(1, self.num_levels):
            par0, par1 = p0 >> lvl, p1 >> lvl
            if par1 > par0:
                self._merge_level(lvl, par0, par1)

    def _merge_level(self, lvl: int, par0: int, par1: int) -> None:
        c_off = self.level_offsets[lvl - 1]
        p_off = self.level_offsets[lvl]
        n_par = par1 - par0
        idx_l = c_off + 2 * torch.arange(par0, par1, device=self.device, dtype=torch.int64)
        idx_r = idx_l + 1

        nl = self.counts.index_select(2, idx_l)
        nr = self.counts.index_select(2, idx_r)
        np_ = nl + nr
        np_safe = np_.clamp_min(1.0)
        wl, wr = (nl / np_safe).unsqueeze(-1), (nr / np_safe).unsqueeze(-1)

        kml = self.k_mean.index_select(2, idx_l)
        kmr = self.k_mean.index_select(2, idx_r)
        kmp = wl * kml + wr * kmr
        dl, dr = kml - kmp, kmr - kmp
        rl = self.radius.index_select(2, idx_l) + torch.sqrt((dl * dl).sum(dim=-1).clamp_min(0.0))
        rr = self.radius.index_select(2, idx_r) + torch.sqrt((dr * dr).sum(dim=-1).clamp_min(0.0))

        vsl = self.v_sum.index_select(2, idx_l)
        vsr = self.v_sum.index_select(2, idx_r)
        rho_l = self.rho_perp.index_select(2, idx_l)
        rho_r = self.rho_perp.index_select(2, idx_r)

        dst0, dst1 = p_off + par0, p_off + par1
        self.counts[:, :, dst0:dst1] = np_
        self.k_min[:, :, dst0:dst1, :] = torch.minimum(
            self.k_min.index_select(2, idx_l), self.k_min.index_select(2, idx_r)
        )
        self.k_max[:, :, dst0:dst1, :] = torch.maximum(
            self.k_max.index_select(2, idx_l), self.k_max.index_select(2, idx_r)
        )
        self.k_mean[:, :, dst0:dst1, :] = kmp
        self.v_sum[:, :, dst0:dst1, :] = vsl + vsr
        self.radius[:, :, dst0:dst1] = torch.maximum(rl, rr)
        self.rho_perp[:, :, dst0:dst1] = rho_l + rho_r
        self.v_norm_max[:, :, dst0:dst1] = torch.maximum(
            self.v_norm_max.index_select(2, idx_l), self.v_norm_max.index_select(2, idx_r)
        )
        kp_mn_p, kp_mx_p, rp_p, re_p, rf_p = merge_key_envelope_v80(
            self.kp_min.index_select(2, idx_l), self.kp_min.index_select(2, idx_r),
            self.kp_max.index_select(2, idx_l), self.kp_max.index_select(2, idx_r),
            self.r_par.index_select(2, idx_l), self.r_par.index_select(2, idx_r),
            self.r_perp.index_select(2, idx_l), self.r_perp.index_select(2, idx_r),
            self.r_full.index_select(2, idx_l), self.r_full.index_select(2, idx_r),
        )
        self.kp_min[:, :, dst0:dst1, :] = kp_mn_p
        self.kp_max[:, :, dst0:dst1, :] = kp_mx_p
        self.r_par[:, :, dst0:dst1] = rp_p
        self.r_perp[:, :, dst0:dst1] = re_p
        self.r_full[:, :, dst0:dst1] = rf_p
        if self.envelope_mode == "m67_m68":
            pr_p, prho_p, cov_p, vp_p = merge_m67_m68_stats_v80(
                self.pair_r.index_select(2, idx_l), self.pair_r.index_select(2, idx_r),
                self.pair_rho.index_select(2, idx_l), self.pair_rho.index_select(2, idx_r),
                self.cov_proj.index_select(2, idx_l), self.cov_proj.index_select(2, idx_r),
                self.var_perp.index_select(2, idx_l), self.var_perp.index_select(2, idx_r),
                dl, dr, nl, nr, self.w_k_basis, box_dtype=self.kv_dtype, acc_dtype=self.acc_dtype,
            )
            self.pair_r[:, :, dst0:dst1, :], self.pair_rho[:, :, dst0:dst1, :] = pr_p, prho_p
            self.cov_proj[:, :, dst0:dst1, :], self.var_perp[:, :, dst0:dst1] = cov_p, vp_p

        if lvl == self.min_cross_level and self.n_cross_nodes > 0:
            span = self.page_size << lvl
            t0 = self.sink_len + par0 * span
            t1 = self.sink_len + par1 * span
            k_sl, v_sl = self.read_kv_slice(t0, t1, dtype=self.acc_dtype)
            b, hkv, d = self.batch_size, self.num_kv_heads, self.head_dim
            k_blk = k_sl.reshape(b, hkv, n_par, span, d)
            v_blk = v_sl.reshape(b, hkv, n_par, span, d)
            kc_blk = k_blk - kmp.unsqueeze(3)
            u_a = self.u_basis.to(self.acc_dtype).view(1, hkv, 1, 1, d, self.rank_r)
            vt_u = torch.matmul(v_blk.unsqueeze(-2), u_a).squeeze(-2)
            r_p = torch.matmul(kc_blk.transpose(-1, -2), vt_u)
            c0 = dst0 - self.cross_start_offset
            self.r_proj_hi[:, :, c0 : c0 + n_par, :, :] = r_p.to(self.proj_dtype)
        elif lvl > self.min_cross_level and self.n_cross_nodes > 0:
            ci_l = idx_l - self.cross_start_offset
            ci_r = idx_r - self.cross_start_offset
            r_p, _ = merge_projected_chan_v80(
                self.r_proj_hi.index_select(2, ci_l),
                self.r_proj_hi.index_select(2, ci_r),
                vsl, vsr, dl, dr, self.u_basis,
            )
            c0 = dst0 - self.cross_start_offset
            self.r_proj_hi[:, :, c0 : c0 + n_par, :, :] = r_p.to(self.proj_dtype)

    def nbytes(self) -> int:
        """Exact resident GPU tensor byte footprint of this layer state."""
        tensors = (
            self.k_buf, self.v_buf, self.k_scale, self.v_scale, self.u_basis, self.w_k_basis, self.k_anchor,
            self.k_kv_anchor, self.v_kv_anchor, self.counts, self.k_min, self.k_max, self.k_mean, self.v_sum,
            self.radius, self.rho_perp, self.v_norm_max, self.kp_min, self.kp_max, self.r_par, self.r_perp,
            self.r_full, self.pair_r, self.pair_rho, self.cov_proj, self.var_perp, self.r_proj_hi, self.row_lens_t,
            self.row_leaves_t,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)
