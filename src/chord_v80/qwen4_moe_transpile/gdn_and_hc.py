# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Untouched BF16 30-layer 2:1 GDN (gauge/contraction certs) & 4-stream Hyper-Connections (Lean #60)."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80

__all__ = [
    "GDNRecurrentLayerV80",
    "HyperConnectionRailV80",
    "Qwen4GDNBlockV80",
    "Qwen4HyperConnectionV80",
    "Qwen4TerminalHCMixerV80",
    "RollbackHistoryBufferV80",
    "certify_gdn_gauge_and_contraction_v80",
    "gdn_single_step_f32_v80",
    "verify_gdn_gauge_and_contraction_v80",
    "verify_gdn_two_to_one_fiber_v80",
]


def verify_gdn_two_to_one_fiber_v80(num_key_heads: int = 16, num_value_heads: int = 32) -> dict[str, Any]:
    """Verify Lean #60 ``twoToOne``: every key head ``j`` has exact preimage ``{2j, 2j+1}`` of size 2."""
    if num_key_heads <= 0 or num_value_heads != 2 * num_key_heads:
        raise ValueError(f"Expected V == 2*K > 0, got V={num_value_heads}, K={num_key_heads}")
    fibers = {j: [i for i in range(num_value_heads) if i // 2 == j] for j in range(num_key_heads)}
    all_two = all(len(v) == 2 and v == [2 * j, 2 * j + 1] for j, v in fibers.items())
    return {"num_key_heads": num_key_heads, "num_value_heads": num_value_heads, "exact_two_to_one": all_two}


def gdn_single_step_f32_v80(
    state: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact single-step GDN recurrence ``Y = alpha * S * (I - beta k k^T) + beta v k^T`` and readout ``Y q``.

    Shapes: ``state [..., dv, dk]``, ``q/k [..., dk]``, ``v [..., dv]``, ``alpha/beta [...]``.
    Runs in FP32 for recurrence stability (zero host syncs, 100% ``FakeTensorMode`` pure).
    """
    s32 = state.to(torch.float32)
    q32, k32, v32 = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    a32, b32 = alpha.to(torch.float32).unsqueeze(-1).unsqueeze(-1), beta.to(torch.float32).unsqueeze(-1)
    sk = torch.einsum("...vd,...d->...v", s32, k32)  # [..., dv]
    upd = b32 * (v32 - a32.squeeze(-1) * sk)
    next_s = a32 * s32 + torch.einsum("...v,...d->...vd", upd, k32)
    out = torch.einsum("...vd,...d->...v", next_s, q32)
    return next_s, out


@torch.no_grad()
def certify_gdn_gauge_and_contraction_v80(
    state: Tensor,
    u_map: Tensor,
    v_orth: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: float,
    beta: float,
    *,
    unroll_alphas: list[float] | None = None,
    unroll_defects: list[float] | None = None,
    e0: float = 0.0,
) -> dict[str, Any]:
    """Verify Lean #60 ``gdn``, ``gdnContract``, and ``gdnUnroll`` numerically on ``[d, d]`` tensors."""
    if state.ndim != 2 or u_map.ndim != 2 or v_orth.ndim != 2:
        raise ValueError("state, u_map, and v_orth must be 2D square matrices")
    d_v, d_k = int(state.shape[0]), int(state.shape[1])
    if u_map.shape != (d_v, d_v) or v_orth.shape != (d_k, d_k):
        raise ValueError("Incompatible gauge matrix shapes")
    s64, u64, v64 = state.to(torch.float64), u_map.to(torch.float64), v_orth.to(torch.float64)
    q64, k64, val64 = q.to(torch.float64), k.to(torch.float64), v.to(torch.float64)
    orth_err = float(
        (v64.transpose(0, 1) @ v64 - torch.eye(d_k, device=v64.device, dtype=torch.float64)).abs().amax().item()
    )

    # Exact FP64 recurrence before and after gauge transform (U, V):
    def _step64(st: Tensor, kk: Tensor, vv: Tensor) -> Tensor:
        sk = st @ kk
        return float(alpha) * st + torch.outer(float(beta) * (vv - float(alpha) * sk), kk)

    y_orig = _step64(s64, k64, val64)
    y_gauge = _step64(u64 @ s64 @ v64.transpose(0, 1), v64 @ k64, u64 @ val64)
    y_expect = u64 @ y_orig @ v64.transpose(0, 1)
    state_gauge_err = float((y_gauge - y_expect).abs().amax().item())
    readout_gauge_err = float((y_gauge @ (v64 @ q64) - u64 @ (y_orig @ q64)).abs().amax().item())

    # Lean #60 `gdnContract`: 0 <= beta * ||k||_2^2 <= 2 => ||I - beta k k^T||_2 <= 1 (exact Householder spectrum).
    k_norm_sq = float(k64.square().sum().item())
    bk2 = float(beta) * k_norm_sq
    contractive_hyp = (0.0 <= bk2) and (bk2 <= 2.0)
    # Spectrum of I - beta k k^T is {1, ..., 1, 1 - beta*||k||^2} => exact operator norm = max(1, |1 - bk2|).
    householder_op_norm = max(1.0, abs(1.0 - bk2))

    # Lean #60 `gdnUnroll`: multi-step transport budget recurrence e_{t+1} <= alpha_t e_t + b_t.
    budget = float(e0)
    if unroll_alphas is not None and unroll_defects is not None:
        if len(unroll_alphas) != len(unroll_defects):
            raise ValueError("unroll_alphas and unroll_defects must have equal length")
        for a_t, b_t in zip(unroll_alphas, unroll_defects, strict=True):
            if float(a_t) < 0.0 or float(b_t) < 0.0:
                raise ValueError("Unroll alphas and defects must be nonnegative")
            budget = float(a_t) * budget + float(b_t)

    return {
        "v_orthogonality_err": orth_err,
        "state_gauge_err": state_gauge_err,
        "readout_gauge_err": readout_gauge_err,
        "beta_k_norm_sq": bk2,
        "contractive_hypothesis_holds": contractive_hyp,
        "householder_op_norm": householder_op_norm,
        "unroll_budget": budget,
    }


class Qwen4GDNBlockV80(nn.Module):
    """Exact untouched-BF16 2:1 GDN linear attention sublayer matching Qwen4-35B-A3B checkpoint anatomy."""

    def __init__(self, cfg: Qwen4OptionCConfigV80, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.n_k_heads = cfg.linear_num_key_heads
        self.n_v_heads = cfg.linear_num_value_heads
        self.d_k = cfg.linear_key_head_dim
        self.d_v = cfg.linear_value_head_dim
        self.conv_k = cfg.linear_conv_kernel_dim
        self.output_gate_type = cfg.output_gate_type
        self.q_dim = self.n_k_heads * self.d_k
        self.k_dim = self.n_k_heads * self.d_k
        self.v_dim = self.n_v_heads * self.d_v
        self.qkv_dim = self.q_dim + self.k_dim + self.v_dim

        self.in_proj_qkv = nn.Linear(self.d_model, self.qkv_dim, bias=False, dtype=dtype)
        self.in_proj_z = nn.Linear(self.d_model, self.v_dim, bias=False, dtype=dtype)
        self.in_proj_a = nn.Linear(self.d_model, self.n_v_heads, bias=False, dtype=dtype)
        self.in_proj_b = nn.Linear(self.d_model, self.n_v_heads, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(self.v_dim, self.d_model, bias=False, dtype=dtype)
        self.conv1d = nn.Conv1d(
            self.qkv_dim, self.qkv_dim, kernel_size=self.conv_k, groups=self.qkv_dim, bias=False, dtype=dtype
        )
        self.A_log = nn.Parameter(torch.zeros(self.n_v_heads, dtype=dtype))
        self.dt_bias = nn.Parameter(torch.zeros(self.n_v_heads, dtype=dtype))
        self.norm_weight = nn.Parameter(torch.ones(self.d_v, dtype=dtype))
        self.eps = 1.0e-6

    def exact_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def _forward_chunk(
        self, x: Tensor, state: Tensor | None, conv_state: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = x.shape
        dev, dt = x.device, x.dtype

        qkv = self.in_proj_qkv(x)
        hist_len = self.conv_k - 1
        if conv_state is None:
            c_hist = torch.zeros((bsz, hist_len, self.qkv_dim), device=dev, dtype=dt)
        else:
            if conv_state.shape != (bsz, hist_len, self.qkv_dim):
                raise ValueError(f"conv_state must have shape {(bsz, hist_len, self.qkv_dim)}")
            c_hist = conv_state.to(device=dev, dtype=dt)
        cat_qkv = torch.cat([c_hist, qkv], dim=1)
        qkv_conv = F.silu(self.conv1d(cat_qkv.transpose(1, 2)).transpose(1, 2))
        next_conv = (cat_qkv[:, -hist_len:, :] if hist_len > 0 else cat_qkv[:, :0, :]).clone()

        q_raw, k_raw, v_raw = torch.split(qkv_conv, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q_k = q_raw.reshape(bsz, seq_len, self.n_k_heads, self.d_k)
        k_k = k_raw.reshape(bsz, seq_len, self.n_k_heads, self.d_k)
        # L2-normalize keys & queries (HF `l2norm`: x * rsqrt(sum(x^2) + eps)) so ||k||_2 <= 1 guarantees contraction!
        q_k32, k_k32 = q_k.to(torch.float32), k_k.to(torch.float32)
        q_k = (q_k32 * torch.rsqrt(q_k32.square().sum(dim=-1, keepdim=True) + self.eps)) * (
            1.0 / math.sqrt(float(self.d_k))
        )
        k_k = k_k32 * torch.rsqrt(k_k32.square().sum(dim=-1, keepdim=True) + self.eps)
        # Exact 2:1 V:K fiber pairing (`twoToOne`): each key head j serves value heads {2j, 2j+1}.
        q_v = q_k.repeat_interleave(2, dim=2)  # [B, T, H_v, d_k]
        k_v = k_k.repeat_interleave(2, dim=2)  # [B, T, H_v, d_k]
        v_v = v_raw.reshape(bsz, seq_len, self.n_v_heads, self.d_v).to(torch.float32)

        a_in = self.in_proj_a(x).to(torch.float32)
        b_in = self.in_proj_b(x).to(torch.float32)
        decay_rate = torch.exp(self.A_log.to(device=dev, dtype=torch.float32).clamp(-20.0, 10.0))
        dt_soft = F.softplus(a_in + self.dt_bias.to(device=dev, dtype=torch.float32))
        alpha = torch.exp((-decay_rate.view(1, 1, self.n_v_heads) * dt_soft).clamp(-40.0, 0.0))
        beta = torch.sigmoid(b_in)  # Strictly in (0, 1) => 0 <= beta * ||k||^2 <= 1 < 2!

        if state is None:
            cur_s = torch.zeros((bsz, self.n_v_heads, self.d_v, self.d_k), device=dev, dtype=torch.float32)
        else:
            if state.shape != (bsz, self.n_v_heads, self.d_v, self.d_k):
                raise ValueError(f"state must have shape {(bsz, self.n_v_heads, self.d_v, self.d_k)}")
            cur_s = state.to(device=dev, dtype=torch.float32)

        def _scan_block(
            s0: Tensor, q_b: Tensor, k_b: Tensor, v_b: Tensor, a_b: Tensor, b_b: Tensor
        ) -> tuple[Tensor, Tensor]:
            cs, ys_b = s0, []
            for ti in range(int(q_b.shape[1])):
                cs, yt = gdn_single_step_f32_v80(cs, q_b[:, ti], k_b[:, ti], v_b[:, ti], a_b[:, ti], b_b[:, ti])
                ys_b.append(yt)
            return cs, torch.stack(ys_b, dim=1)

        if torch.is_grad_enabled() and seq_len > 4:
            ys_blocks: list[Tensor] = []
            for t0 in range(0, seq_len, 8):
                t1 = min(seq_len, t0 + 8)
                cur_s, yb = _grad_checkpoint(
                    _scan_block,
                    cur_s,
                    q_v[:, t0:t1],
                    k_v[:, t0:t1],
                    v_v[:, t0:t1],
                    alpha[:, t0:t1],
                    beta[:, t0:t1],
                    use_reentrant=False,
                )
                ys_blocks.append(yb)
            y_all = torch.cat(ys_blocks, dim=1)
        else:
            cur_s, y_all = _scan_block(cur_s, q_v, k_v, v_v, alpha, beta)

        # Exact HF `Qwen4MoeTextRMSNormGated`: RMSNorm + weight + configurable output gate (`sigmoid` default!).
        inv_rms = torch.rsqrt(y_all.square().mean(dim=-1, keepdim=True) + self.eps)
        y_norm = (y_all * inv_rms).to(dt) * self.norm_weight.to(device=dev, dtype=dt).view(1, 1, 1, self.d_v)
        z_raw = self.in_proj_z(x).to(torch.float32).reshape(bsz, seq_len, self.n_v_heads, self.d_v)
        z_gate = torch.sigmoid(z_raw) if self.output_gate_type == "sigmoid" else F.silu(z_raw)
        gated = (y_norm * z_gate).reshape(bsz, seq_len, self.v_dim).to(dt)
        return self.out_proj(gated), cur_s, next_conv

    def forward(
        self,
        x: Tensor,
        *,
        state: Tensor | None = None,
        conv_state: Tensor | None = None,
        token_chunk_size: int = 1024,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run exact 2:1 GDN over ``x [B, T, d]`` with bounded-memory sequence chunking for 32K L4 prefill."""
        if x.ndim != 3 or int(x.shape[2]) != self.d_model:
            raise ValueError(f"Expected x [B, T, {self.d_model}], got {tuple(x.shape)}")
        if token_chunk_size <= 0:
            raise ValueError("token_chunk_size must be positive")
        seq_len = int(x.shape[1])
        if seq_len <= token_chunk_size:
            return self._forward_chunk(x, state, conv_state)
        cur_s, cur_conv = state, conv_state
        if not torch.is_grad_enabled():
            out_y = torch.empty_like(x)
            for s in range(0, seq_len, token_chunk_size):
                e = min(seq_len, s + token_chunk_size)
                out_y[:, s:e, :], cur_s, cur_conv = self._forward_chunk(x[:, s:e, :], cur_s, cur_conv)
            return out_y, cur_s, cur_conv
        outs: list[Tensor] = []
        for s in range(0, seq_len, token_chunk_size):
            e = min(seq_len, s + token_chunk_size)
            y_c, cur_s, cur_conv = self._forward_chunk(x[:, s:e, :], cur_s, cur_conv)
            outs.append(y_c)
        return torch.cat(outs, dim=1), cur_s, cur_conv


class Qwen4TerminalHCMixerV80(nn.Module):
    """Exact 4-stream Hyper-Connection read mixer matching HF ``Qwen4MoeTextGatedResidual`` (per-rail 1+w RMSNorm)."""

    def __init__(self, cfg: Qwen4OptionCConfigV80, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.hc_count = cfg.hc_count
        self.d_model = cfg.hidden_size
        self.hc_dim = cfg.hc_count * cfg.hidden_size
        self.lowrank = cfg.hc_lowrank
        # Zero-centered HF `Qwen4MoeTextRMSNorm` weight: effective scale is `(1.0 + norm_weight)`.
        self.norm_weight = nn.Parameter(torch.zeros(self.hc_dim, dtype=dtype))
        self.mix_down = nn.Linear(self.hc_dim, self.lowrank, bias=False, dtype=dtype)
        self.mix_up = nn.Linear(self.lowrank, self.hc_dim, bias=False, dtype=dtype)
        self.eps = 1.0e-6

    def exact_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def _read_chunk(self, rails_c: Tensor, w32: Tensor) -> tuple[Tensor, Tensor]:
        bsz, seq_len, _, _ = rails_c.shape
        x32 = rails_c.to(torch.float32)
        inv_rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.eps)
        x_rails = (x32 * inv_rms * w32).to(rails_c.dtype)
        x_bar = x_rails.reshape(bsz, seq_len, self.hc_dim)
        mix_h = F.silu(self.mix_down(x_bar) * (1.0 / float(self.hc_count)))
        gate_a = torch.sigmoid(self.mix_up(mix_h)).reshape(bsz, seq_len, self.hc_count, self.d_model)
        return (gate_a * x_rails).mean(dim=2), x_bar

    def read(self, rails: Tensor, *, token_chunk_size: int = 1024) -> tuple[Tensor, Tensor]:
        """Per-rail RMSNorm ``[B, T, C, d]`` -> ``(x_read [B, T, d], x_bar)`` chunked for 32K L4 memory."""
        if rails.ndim != 4 or int(rails.shape[2]) != self.hc_count or int(rails.shape[3]) != self.d_model:
            raise ValueError(f"Expected rails [B, T, {self.hc_count}, {self.d_model}], got {tuple(rails.shape)}")
        if token_chunk_size <= 0:
            raise ValueError("token_chunk_size must be positive")
        w32 = (1.0 + self.norm_weight.to(device=rails.device, dtype=torch.float32)).reshape(
            1, 1, self.hc_count, self.d_model
        )
        seq_len = int(rails.shape[1])
        if seq_len <= token_chunk_size:
            return self._read_chunk(rails, w32)
        if not torch.is_grad_enabled():
            bsz = int(rails.shape[0])
            out_r = torch.empty((bsz, seq_len, self.d_model), device=rails.device, dtype=rails.dtype)
            out_b = torch.empty((bsz, seq_len, self.hc_dim), device=rails.device, dtype=rails.dtype)
            for s in range(0, seq_len, token_chunk_size):
                e = min(seq_len, s + token_chunk_size)
                out_r[:, s:e, :], out_b[:, s:e, :] = self._read_chunk(rails[:, s:e, :, :], w32)
            return out_r, out_b
        reads: list[Tensor] = []
        bars: list[Tensor] = []
        for s in range(0, seq_len, token_chunk_size):
            e = min(seq_len, s + token_chunk_size)
            xr_c, xb_c = self._read_chunk(rails[:, s:e, :, :], w32)
            reads.append(xr_c)
            bars.append(xb_c)
        return torch.cat(reads, dim=1), torch.cat(bars, dim=1)

    def forward(self, rails: Tensor) -> Tensor:
        x_read, _ = self.read(rails)
        return x_read


class Qwen4HyperConnectionV80(Qwen4TerminalHCMixerV80):
    """Full 4-stream Hyper-Connection block (read + 4-rail injection): ``N_block = h * (2r + 1) + 4h``."""

    def __init__(self, cfg: Qwen4OptionCConfigV80, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__(cfg, dtype=dtype)
        self.inject_proj = nn.Linear(self.hc_dim, self.hc_count, bias=False, dtype=dtype)

    def inject(self, rails: Tensor, x_bar: Tensor, sublayer_out: Tensor, *, token_chunk_size: int = 1024) -> Tensor:
        """Apply ``X'_r = X_r + 2 * sigmoid(W_inject X_bar / C)_r * F(x_read)`` across all 4 rails (32K chunked)."""
        if sublayer_out.ndim != 3 or int(sublayer_out.shape[2]) != self.d_model:
            raise ValueError(f"Expected sublayer_out [B, T, {self.d_model}], got {tuple(sublayer_out.shape)}")
        if token_chunk_size <= 0:
            raise ValueError("token_chunk_size must be positive")
        seq_len = int(rails.shape[1])
        inv_c = 1.0 / float(self.hc_count)
        if seq_len <= token_chunk_size:
            p_gate = (2.0 * torch.sigmoid(self.inject_proj(x_bar) * inv_c)).to(rails.dtype)
            return rails + p_gate.unsqueeze(-1) * sublayer_out.to(rails.dtype).unsqueeze(2)
        if not torch.is_grad_enabled():
            out_r = torch.empty_like(rails)
            for s in range(0, seq_len, token_chunk_size):
                e = min(seq_len, s + token_chunk_size)
                pg = (2.0 * torch.sigmoid(self.inject_proj(x_bar[:, s:e, :]) * inv_c)).to(rails.dtype)
                out_r[:, s:e, :, :] = rails[:, s:e, :, :] + pg.unsqueeze(-1) * sublayer_out[:, s:e, :].to(
                    rails.dtype
                ).unsqueeze(2)
            return out_r
        outs: list[Tensor] = []
        for s in range(0, seq_len, token_chunk_size):
            e = min(seq_len, s + token_chunk_size)
            pg = (2.0 * torch.sigmoid(self.inject_proj(x_bar[:, s:e, :]) * inv_c)).to(rails.dtype)
            outs.append(rails[:, s:e, :, :] + pg.unsqueeze(-1) * sublayer_out[:, s:e, :].to(rails.dtype).unsqueeze(2))
        return torch.cat(outs, dim=1)


class RollbackHistoryBufferV80:
    """Bounded ring buffer storing up to ``max_versions=6`` recurrent/PLE/QSA history snapshots (Lean #60)."""

    def __init__(self, max_versions: int = 6) -> None:
        if max_versions <= 0:
            raise ValueError(f"max_versions must be positive, got {max_versions}")
        self.max_versions = int(max_versions)
        self._slots: OrderedDict[int, dict[str, Tensor]] = OrderedDict()

    def snapshot(self, version_id: int, state_dict: dict[str, Tensor]) -> None:
        """Store a deep detached clone of ``state_dict`` under ``version_id``, evicting oldest when full."""
        if not isinstance(state_dict, dict) or not state_dict:
            raise ValueError("state_dict must be a non-empty dict[str, Tensor]")
        cloned: dict[str, Tensor] = {}
        for k, v in state_dict.items():
            if not isinstance(v, Tensor):
                raise ValueError(f"Snapshot entry {k!r} must be a Tensor")
            cloned[str(k)] = v.detach().clone()
        vid = int(version_id)
        if vid in self._slots:
            self._slots.move_to_end(vid)
        self._slots[vid] = cloned
        while len(self._slots) > self.max_versions:
            self._slots.popitem(last=False)

    def restore(self, version_id: int) -> dict[str, Tensor]:
        """Return a fresh detached clone of snapshot ``version_id`` (exact rollback without aliasing)."""
        vid = int(version_id)
        if vid not in self._slots:
            raise KeyError(f"Version {vid} is not retained in RollbackHistoryBufferV80")
        return {k: v.clone() for k, v in self._slots[vid].items()}

    def retained_versions(self) -> list[int]:
        """Return retained version IDs in oldest-to-newest order."""
        return list(self._slots.keys())

    def latest_version(self) -> int | None:
        """Return most recent retained version ID, or ``None`` if empty."""
        return next(reversed(self._slots)) if self._slots else None

    def total_bytes(self) -> int:
        """Total tensor storage bytes across all retained rollback snapshots."""
        return sum(int(t.numel() * t.element_size()) for snap in self._slots.values() for t in snap.values())

    def clear(self) -> None:
        """Drop all retained rollback snapshots."""
        self._slots.clear()

    def __len__(self) -> int:
        return len(self._slots)


GDNRecurrentLayerV80 = Qwen4GDNBlockV80
HyperConnectionRailV80 = Qwen4HyperConnectionV80
verify_gdn_gauge_and_contraction_v80 = certify_gdn_gauge_and_contraction_v80
