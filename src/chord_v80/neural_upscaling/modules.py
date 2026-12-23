# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Canonical packed SwiGLU modules, C5 paired nonlinear channels, C1 shared dict & C2 lag modules.

All modules omit unused ``int64`` ``kept_indices`` metadata so deployed parameter bytes, metadata
bytes, FLOPs, and HBM streams satisfy exact 3-way matched comparisons without hidden padding.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "CanonicalPackedSwiGLUV80",
    "PairedNonlinearSwiGLUV80",
    "SharedOutputDictionaryV80",
    "TemporalLagUpscalerV80",
    "apply_c5_paired_activation_v80",
    "build_canonical_packed_from_mlp_v80",
    "build_document_causal_mask_v80",
    "build_paired_from_mlp_v80",
    "verify_c5_algebraic_noncontainment_v80",
    "widen_swiglu_exact_v80",
]


@torch.no_grad()
def build_document_causal_mask_v80(doc_starts: Tensor) -> Tensor:
    """Build exact ``[B, 1, T, T]`` boolean block-diagonal causal mask isolating packed documents."""
    if doc_starts.ndim != 2:
        raise ValueError(f"doc_starts must be 2D [B, T], got {tuple(doc_starts.shape)}")
    t_len = int(doc_starts.shape[1])
    if t_len == 0:
        raise ValueError("doc_starts sequence length must be positive")
    dev = doc_starts.device
    starts = doc_starts.to(dtype=torch.bool).clone()
    starts[:, 0].fill_(True)
    doc_ids = starts.to(dtype=torch.long).cumsum(dim=1)  # [B, T]
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    pos = torch.arange(t_len, device=dev, dtype=torch.long)
    causal = pos.unsqueeze(1) >= pos.unsqueeze(0)  # [T, T]
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)


def apply_c5_paired_activation_v80(
    gate_pre: Tensor,
    up_pre: Tensor,
    *,
    d_base: int,
    n_pairs: int,
    pair_mode: str = "paired",
) -> Tensor:
    """Compute canonical SwiGLU + C5 equal-shape paired nonlinear channels ``(SiLU(g1)SiLU(g2), u1 u2)``.

    Input tensors have shape ``[..., d_base + 2 * n_pairs]``. Output has identical shape and dtype,
    using the exact same count of SiLUs (2 per pair) and multiplications (2 per pair) as ordinary
    SwiGLU, with zero routing table or extra memory allocations.
    """
    d_total = int(gate_pre.shape[-1])
    if d_base < 0 or n_pairs < 0 or d_base + 2 * n_pairs != d_total:
        raise ValueError(f"Expected d_base ({d_base}) + 2*n_pairs ({2 * n_pairs}) == {d_total}")
    if pair_mode == "ordinary" or n_pairs == 0:
        return F.silu(gate_pre) * up_pre
    if pair_mode != "paired":
        raise ValueError(f"Unsupported pair_mode={pair_mode!r}; expected 'paired' or 'ordinary'")

    tail_len = 2 * n_pairs
    g_tail = gate_pre[..., d_base : d_base + tail_len]
    u_tail = up_pre[..., d_base : d_base + tail_len]
    sg_tail = F.silu(g_tail)
    sg_p = sg_tail.unflatten(-1, (n_pairs, 2))
    u_p = u_tail.unflatten(-1, (n_pairs, 2))
    # Lane 0: SiLU(g1) * SiLU(g2); Lane 1: u1 * u2
    lane0 = sg_p[..., 0] * sg_p[..., 1]
    lane1 = u_p[..., 0] * u_p[..., 1]
    tail_out = torch.stack((lane0, lane1), dim=-1).flatten(-2)

    if d_base == 0:
        return tail_out
    base_out = F.silu(gate_pre[..., :d_base]) * up_pre[..., :d_base]
    return torch.cat((base_out, tail_out), dim=-1)


class CanonicalPackedSwiGLUV80(nn.Module):
    """Canonical bias-free packed SwiGLU module with zero persisted ``kept_indices`` metadata."""

    def __init__(
        self,
        d_model: int,
        d_kept: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_kept <= 0:
            raise ValueError(f"d_model ({d_model}) and d_kept ({d_kept}) must be positive")
        self.d_model = int(d_model)
        self.d_kept = int(d_kept)
        self.gate_proj = nn.Linear(d_model, d_kept, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(d_model, d_kept, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(d_kept, d_model, bias=False, device=device, dtype=dtype)

    def activations(self, x: Tensor) -> Tensor:
        return F.silu(self.gate_proj(x)) * self.up_proj(x)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.activations(x))

    def exact_resident_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def exact_metadata_bytes(self) -> int:
        return 0


class PairedNonlinearSwiGLUV80(nn.Module):
    """Equal-shape C5 paired nonlinear SwiGLU module matching ``CanonicalPackedSwiGLUV80`` byte-for-byte.

    Reserves ``2 * n_pairs`` channels inside the exact same ``[d_kept, d_model]`` / ``[d_model, d_kept]``
    matrices as the direct comparator. Setting ``pair_mode="ordinary"`` executes standard SwiGLU on
    the identical weight layout for an exact ablation control.
    """

    def __init__(
        self,
        d_model: int,
        d_base: int,
        n_pairs: int,
        *,
        pair_mode: str = "paired",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_base < 0 or n_pairs < 0 or (d_base + 2 * n_pairs) <= 0:
            raise ValueError(f"Invalid geometry: d_model={d_model}, d_base={d_base}, n_pairs={n_pairs}")
        if pair_mode not in ("paired", "ordinary"):
            raise ValueError(f"pair_mode must be 'paired' or 'ordinary', got {pair_mode!r}")
        self.d_model = int(d_model)
        self.d_base = int(d_base)
        self.n_pairs = int(n_pairs)
        self.d_kept = int(d_base + 2 * n_pairs)
        self.pair_mode = pair_mode
        self.gate_proj = nn.Linear(d_model, self.d_kept, bias=False, device=device, dtype=dtype)
        self.up_proj = nn.Linear(d_model, self.d_kept, bias=False, device=device, dtype=dtype)
        self.down_proj = nn.Linear(self.d_kept, d_model, bias=False, device=device, dtype=dtype)

    def activations(self, x: Tensor) -> Tensor:
        return apply_c5_paired_activation_v80(
            self.gate_proj(x),
            self.up_proj(x),
            d_base=self.d_base,
            n_pairs=self.n_pairs,
            pair_mode=self.pair_mode,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.activations(x))

    def exact_resident_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def exact_metadata_bytes(self) -> int:
        return 0


@torch.no_grad()
def build_canonical_packed_from_mlp_v80(
    mlp: nn.Module,
    keep_idx: Tensor,
) -> CanonicalPackedSwiGLUV80:
    """Pack selected SwiGLU channels into a canonical metadata-free ``CanonicalPackedSwiGLUV80``."""
    gp = mlp.gate_proj
    up = mlp.up_proj
    dp = mlp.down_proj
    if not isinstance(gp, nn.Linear) or not isinstance(up, nn.Linear) or not isinstance(dp, nn.Linear):
        raise TypeError("Expected bias-free SwiGLU with gate_proj, up_proj, down_proj nn.Linear modules")
    idx = keep_idx.to(device=gp.weight.device, dtype=torch.long).reshape(-1)
    d_ff, d_model = int(gp.weight.shape[0]), int(gp.weight.shape[1])
    d_kept = int(idx.numel())
    if d_kept <= 0 or d_kept > d_ff:
        raise ValueError(f"keep_idx length {d_kept} out of valid range [1, {d_ff}]")
    packed = CanonicalPackedSwiGLUV80(d_model, d_kept, device=gp.weight.device, dtype=gp.weight.dtype)
    packed.gate_proj.weight.copy_(gp.weight.index_select(0, idx))
    packed.up_proj.weight.copy_(up.weight.index_select(0, idx))
    packed.down_proj.weight.copy_(dp.weight.index_select(1, idx))
    return packed


@torch.no_grad()
def build_paired_from_mlp_v80(
    mlp: nn.Module,
    base_idx: Tensor,
    inc_idx: Tensor,
    *,
    pair_mode: str = "paired",
) -> PairedNonlinearSwiGLUV80:
    """Pack ``base_idx`` + even-length ``inc_idx`` into ``PairedNonlinearSwiGLUV80`` (zero metadata)."""
    gp = mlp.gate_proj
    up = mlp.up_proj
    dp = mlp.down_proj
    if not isinstance(gp, nn.Linear) or not isinstance(up, nn.Linear) or not isinstance(dp, nn.Linear):
        raise TypeError("Expected SwiGLU with gate_proj, up_proj, down_proj nn.Linear modules")
    b_idx = base_idx.to(device=gp.weight.device, dtype=torch.long).reshape(-1)
    i_idx = inc_idx.to(device=gp.weight.device, dtype=torch.long).reshape(-1)
    if int(i_idx.numel()) % 2 != 0:
        raise ValueError(f"inc_idx length must be even for C5 pairing, got {int(i_idx.numel())}")
    full_idx = torch.cat((b_idx, i_idx), dim=0)
    d_model = int(gp.weight.shape[1])
    mod = PairedNonlinearSwiGLUV80(
        d_model,
        int(b_idx.numel()),
        int(i_idx.numel()) // 2,
        pair_mode=pair_mode,
        device=gp.weight.device,
        dtype=gp.weight.dtype,
    )
    mod.gate_proj.weight.copy_(gp.weight.index_select(0, full_idx))
    mod.up_proj.weight.copy_(up.weight.index_select(0, full_idx))
    mod.down_proj.weight.copy_(dp.weight.index_select(1, full_idx))
    return mod


@torch.no_grad()
def widen_swiglu_exact_v80(
    packed: CanonicalPackedSwiGLUV80,
    target_width: int,
) -> CanonicalPackedSwiGLUV80:
    """Regime A function-preserving Net2WiderNet fiber split (proves 0% recovery without new info).

    Every source channel ``i`` is replicated ``m_i >= 1`` times with gate/up rows copied verbatim
    and down columns divided by ``m_i`` so fiber coefficients sum identically to ``1``.
    """
    w_src = packed.d_kept
    if target_width < w_src:
        raise ValueError(f"target_width ({target_width}) must be >= source width ({w_src})")
    dev = packed.gate_proj.weight.device
    dt = packed.gate_proj.weight.dtype
    src_map = torch.arange(target_width, device=dev, dtype=torch.long) % w_src
    q_mult = target_width // w_src
    rem = target_width % w_src
    counts = torch.where(
        src_map < rem,
        torch.full((target_width,), float(q_mult + 1), device=dev, dtype=torch.float64),
        torch.full((target_width,), float(q_mult), device=dev, dtype=torch.float64),
    )
    inv_counts = (1.0 / counts).to(dtype=dt)
    widened = CanonicalPackedSwiGLUV80(packed.d_model, target_width, device=dev, dtype=dt)
    widened.gate_proj.weight.copy_(packed.gate_proj.weight.index_select(0, src_map))
    widened.up_proj.weight.copy_(packed.up_proj.weight.index_select(0, src_map))
    widened.down_proj.weight.copy_(packed.down_proj.weight.index_select(1, src_map) * inv_counts.unsqueeze(0))
    return widened


class SharedOutputDictionaryV80(nn.Module):
    """C1 cross-layer shared output dictionary ``U_global [d, r]`` + per-layer maps ``B_l [r, p]``."""

    def __init__(
        self,
        d_model: int,
        rank: int,
        n_layers: int,
        feature_width: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or rank <= 0 or n_layers <= 0 or feature_width <= 0:
            raise ValueError("SharedOutputDictionaryV80 dimensions must all be positive")
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.n_layers = int(n_layers)
        self.feature_width = int(feature_width)
        self.u_global = nn.Parameter(torch.zeros((d_model, rank), device=device, dtype=dtype))
        self.layer_maps = nn.Parameter(torch.zeros((n_layers, rank, feature_width), device=device, dtype=dtype))

    def predict_layer(self, layer_idx: int, features: Tensor) -> Tensor:
        """Compute ``(features @ B_l^T) @ U_global^T`` on ``[..., feature_width]``."""
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers})")
        code = F.linear(features, self.layer_maps[layer_idx])
        return F.linear(code, self.u_global)

    def exact_resident_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def sequential_stream_bytes(self) -> int:
        eb = self.u_global.element_size()
        return eb * self.n_layers * self.rank * (self.d_model + self.feature_width)


class TemporalLagUpscalerV80(nn.Module):
    """C2 strictly causal 1-step lag (+ optional current readout) upscaler with boundary masking (§6 & §8)."""

    def __init__(
        self,
        d_model: int,
        lag_width: int,
        *,
        current_width: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or lag_width <= 0 or lag_width > d_model:
            raise ValueError(f"Expected 0 < lag_width ({lag_width}) <= d_model ({d_model})")
        if current_width < 0 or current_width > d_model:
            raise ValueError(f"Expected 0 <= current_width ({current_width}) <= d_model ({d_model})")
        self.d_model = int(d_model)
        self.lag_width = int(lag_width)
        self.current_width = int(current_width)
        self.lag_proj = nn.Linear(lag_width, d_model, bias=False, device=device, dtype=dtype)
        self.cur_proj: nn.Linear | None = (
            nn.Linear(current_width, d_model, bias=False, device=device, dtype=dtype) if current_width > 0 else None
        )

    @staticmethod
    def build_causal_lag_features(hidden_seq: Tensor, lag_width: int, *, doc_starts: Tensor | None = None) -> Tensor:
        """Shift ``[B, T, d]`` right by 1 token, zeroing position 0 and any ``doc_starts`` boundary."""
        if hidden_seq.ndim != 3:
            raise ValueError(f"hidden_seq must be 3D [B, T, d], got {tuple(hidden_seq.shape)}")
        b_sz, t_len, d_m = hidden_seq.shape
        if lag_width <= 0 or lag_width > d_m:
            raise ValueError(f"lag_width ({lag_width}) out of range [1, {d_m}]")
        z_cur = hidden_seq[..., :lag_width]
        zeros = torch.zeros((b_sz, 1, lag_width), device=hidden_seq.device, dtype=hidden_seq.dtype)
        lagged = torch.cat((zeros, z_cur[:, :-1, :]), dim=1) if t_len > 1 else zeros
        if doc_starts is not None:
            mask = (~doc_starts.to(device=hidden_seq.device, dtype=torch.bool)).unsqueeze(-1)
            lagged = torch.where(mask, lagged, torch.zeros_like(lagged))
        return lagged

    def forward(self, hidden_seq: Tensor, *, doc_starts: Tensor | None = None) -> Tensor:
        lagged = self.build_causal_lag_features(hidden_seq, self.lag_width, doc_starts=doc_starts)
        out = self.lag_proj(lagged)
        if self.cur_proj is not None:
            out = out + self.cur_proj(hidden_seq[..., : self.current_width])
        return out

    def exact_resident_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def state_bytes_per_seq(self, n_layers: int = 1) -> int:
        return int(n_layers) * self.lag_width * self.lag_proj.weight.element_size()


@torch.no_grad()
def verify_c5_algebraic_noncontainment_v80(*, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Certify bidirectional algebraic non-containment of C5 vs ordinary SwiGLU (Astra §6 C5).

    1. Forward witness: on 8 signed equal-norm probes ``±{5/4 e1, 5/4 e2, 3/4 e1+e2, e1-3/4 e2}``,
       EVERY bias-free ordinary SwiGLU of ANY width has ``E(x)+E(y)-E(u)-E(v) == 0``, while a single
       paired channel achieves exact defect ``[25 h(5/4) - 9 h(3/4) - 16 h(1)] / 16 > 0``.
    2. Reverse witness: 1 paired block has rank-1 odd response (since ``u1*u2`` is even), whereas
       width-2 ordinary SwiGLU achieves rank-2 odd response on ``e1, e2``.
    """
    dev = torch.device(device)
    # Four equal-norm probes (||.||^2 = 25/16) satisfying x x^T + y y^T == u u^T + v v^T
    x = torch.tensor([1.25, 0.0], device=dev, dtype=torch.float64)
    y = torch.tensor([0.0, 1.25], device=dev, dtype=torch.float64)
    u = torch.tensor([0.75, 1.0], device=dev, dtype=torch.float64)
    v = torch.tensor([1.0, -0.75], device=dev, dtype=torch.float64)

    # Verify probe moment identity: x x^T + y y^T == u u^T + v v^T
    lhs_m = torch.outer(x, x) + torch.outer(y, y)
    rhs_m = torch.outer(u, u) + torch.outer(v, v)
    probe_identity_err = float((lhs_m - rhs_m).abs().max().item())

    # Random width-64 ordinary SwiGLU -> even-part contrast MUST vanish identically!
    gen = torch.Generator(device="cpu").manual_seed(202654)
    ord_mod = CanonicalPackedSwiGLUV80(2, 64, device=dev, dtype=torch.float64)
    ord_mod.gate_proj.weight.copy_(torch.randn((64, 2), generator=gen, dtype=torch.float64).to(dev))
    ord_mod.up_proj.weight.copy_(torch.randn((64, 2), generator=gen, dtype=torch.float64).to(dev))
    ord_mod.down_proj.weight.copy_(torch.randn((2, 64), generator=gen, dtype=torch.float64).to(dev))

    def _even_contrast(mod: nn.Module) -> Tensor:
        ex = mod(x) + mod(-x)
        ey = mod(y) + mod(-y)
        eu = mod(u) + mod(-u)
        ev = mod(v) + mod(-v)
        return ex + ey - eu - ev

    ord_defect = float(_even_contrast(ord_mod).abs().max().item())

    # Single C5 paired block with g1 = g2 = x1, readout = e1 -> exact non-zero defect!
    c5_mod = PairedNonlinearSwiGLUV80(2, d_base=0, n_pairs=1, pair_mode="paired", device=dev, dtype=torch.float64)
    c5_mod.gate_proj.weight.zero_()
    c5_mod.gate_proj.weight[:, 0].fill_(1.0)
    c5_mod.up_proj.weight.zero_()
    c5_mod.down_proj.weight.zero_()
    c5_mod.down_proj.weight[0, 0].fill_(1.0)
    c5_defect_vec = _even_contrast(c5_mod)
    c5_defect = float(c5_defect_vec[0].item())

    def _h(t: float) -> float:
        return 0.5 * (1.0 + math.tanh(0.5 * t) ** 2)

    analytic_defect = (25.0 * _h(1.25) - 9.0 * _h(0.75) - 16.0 * _h(1.0)) / 16.0
    defect_match_err = abs(c5_defect - analytic_defect)

    # Reverse witness: odd part O(z) = (f(z) - f(-z)) / 2
    # Width-2 ordinary with g=u=I, down=I gives O(e1) || e1, O(e2) || e2 (rank 2)
    ord2 = CanonicalPackedSwiGLUV80(2, 2, device=dev, dtype=torch.float64)
    ord2.gate_proj.weight.copy_(torch.eye(2, device=dev, dtype=torch.float64))
    ord2.up_proj.weight.copy_(torch.eye(2, device=dev, dtype=torch.float64))
    ord2.down_proj.weight.copy_(torch.eye(2, device=dev, dtype=torch.float64))
    e1 = torch.tensor([1.0, 0.0], device=dev, dtype=torch.float64)
    e2 = torch.tensor([0.0, 1.0], device=dev, dtype=torch.float64)
    o_ord = torch.stack((0.5 * (ord2(e1) - ord2(-e1)), 0.5 * (ord2(e2) - ord2(-e2))), dim=1)
    ord_odd_det = float(abs(o_ord[0, 0] * o_ord[1, 1] - o_ord[0, 1] * o_ord[1, 0]).item())

    # Random C5 width-2 (1 pair) -> odd part lies strictly in span of down[:, 0] (det == 0!)
    c5_rand = PairedNonlinearSwiGLUV80(2, d_base=0, n_pairs=1, pair_mode="paired", device=dev, dtype=torch.float64)
    c5_rand.gate_proj.weight.copy_(torch.randn((2, 2), generator=gen, dtype=torch.float64).to(dev))
    c5_rand.up_proj.weight.copy_(torch.randn((2, 2), generator=gen, dtype=torch.float64).to(dev))
    c5_rand.down_proj.weight.copy_(torch.randn((2, 2), generator=gen, dtype=torch.float64).to(dev))
    o_c5 = torch.stack((0.5 * (c5_rand(e1) - c5_rand(-e1)), 0.5 * (c5_rand(e2) - c5_rand(-e2))), dim=1)
    c5_odd_det = float(abs(o_c5[0, 0] * o_c5[1, 1] - o_c5[0, 1] * o_c5[1, 0]).item())

    passed = (
        probe_identity_err <= 1e-15
        and ord_defect <= 1e-12
        and c5_defect > 1e-3
        and defect_match_err <= 1e-14
        and ord_odd_det > 1e-2
        and c5_odd_det <= 1e-13
    )
    return {
        "passed": bool(passed),
        "probe_identity_err": probe_identity_err,
        "ordinary_even_defect": ord_defect,
        "c5_even_defect": c5_defect,
        "analytic_defect": analytic_defect,
        "defect_match_err": defect_match_err,
        "min_probe_l1_lower_bound": c5_defect / 8.0,
        "ordinary_odd_det": ord_odd_det,
        "c5_odd_det": c5_odd_det,
    }
