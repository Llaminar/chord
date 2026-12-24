# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-data, zero-extra-VRAM Split-Nibble Bit-Plane SwiGLU (Lean Module #65, model-agnostic).

Decomposes every groupwise INT8 weight losslessly into two packed 4-bit planes (``0.5 + 0.5 = 1.0 B/weight``):
  - ``full_int8`` (``bitPlaneSplitFullInt8``): ``q = 16*(u_hi - 241/32) + (u_lo - 15/2)``, ``q in [-128, 127]``,
    strictly tighter midpoint error ``|err| <= 15/2 < 8`` and exact ``0.0`` active-set reconstruction.
  - ``signed`` (``bitPlaneSplitSigned``): ``q = 16*(u_hi - 8) + (u_lo - 8)``, ``q in [-120, 119]``.

Stage 1 streams only ``W4_hi`` of ``(W_gate, W_up)`` (``1.0 B/param``) to pick the direct fixed-``K`` top-``p``
single neurons (``b=1``, already 100% HBM-coalesced along ``d_model``; note this direct fixed-``K`` selector is
distinct from Lean #65 ``sevenBitPlaneCertified``'s ``>= K`` upper-bound candidate-cover filter); Stage 2 loads
only ``W4_lo`` on those ``p`` active neurons to recover exact W8 ``(g, u)`` plus sparse ``W8`` ``W_down^T``
(``1.0 + 2p`` B/param -> ``3.57x`` at ``p=0.34``, ``3.00x`` at ``p=0.50``, zero calibration data, zero backprop,
zero extra VRAM). Scales are stored in FP32 with upward-rounded range-covering ``denom * sc >= amax`` so every
group satisfies Lean #65 ``bitPlaneFullInt8RowBridge`` (``sc > 0``, ``|w| <= denom*sc``, ``|w - q*sc| <= sc/2``).
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import math
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.qwen25_7b_moe_transpile.triton_bitplane_src import (
    TRITON_BITPLANE_SWIGLU_SRC_V80,
    run_bitplane_triton_batched_v80,
    run_bitplane_triton_prefill_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import extract_swiglu_layers_v80

__all__ = [
    "BITPLANE_SCHEMES_V80",
    "BITPLANE_SELECTORS_V80",
    "BitPlaneSchemeSpecV80",
    "BitPlaneSwiGLUConfigV80",
    "BitPlaneSwiGLULayerV80",
    "BitPlaneTranspileHandleV80",
    "compute_bitplane_swiglu_ledger_v80",
    "load_bitplane_triton_kernels_v80",
    "pack_bitplane_w8_int32_v80",
    "pack_w8_transposed_down_v80",
    "transpile_dense_to_bitplane_swiglu_v80",
]

BITPLANE_SCHEMES_V80: tuple[str, ...] = ("full_int8", "signed")
BITPLANE_SELECTORS_V80: tuple[str, ...] = ("hist_512", "exact_topk")


@dataclass(frozen=True)
class BitPlaneSchemeSpecV80:
    """Exact bit-plane decomposition constants matching Lean Module #65."""

    name: str
    hi_bias: float
    lo_bias: float
    q_min: int
    q_max: int
    scale_denom: float


_SCHEME_SPECS: dict[str, BitPlaneSchemeSpecV80] = {
    "full_int8": BitPlaneSchemeSpecV80(
        "full_int8", hi_bias=7.53125, lo_bias=7.5, q_min=-128, q_max=127, scale_denom=127.0
    ),
    "signed": BitPlaneSchemeSpecV80("signed", hi_bias=8.0, lo_bias=8.0, q_min=-120, q_max=119, scale_denom=119.0),
}

_TRITON_MOD_CACHE: dict[str, types.ModuleType | None] = {}


def load_bitplane_triton_kernels_v80(*, force_reload: bool = False) -> types.ModuleType | None:
    """Lazily materialize, compile & cache Triton bit-plane kernels from ``TRITON_BITPLANE_SWIGLU_SRC_V80``."""
    key = "bitplane_swiglu_v80"
    if not force_reload and key in _TRITON_MOD_CACHE:
        return _TRITON_MOD_CACHE[key]
    try:
        importlib.import_module("triton")
    except Exception:
        _TRITON_MOD_CACHE[key] = None
        return None
    digest = hashlib.sha256(TRITON_BITPLANE_SWIGLU_SRC_V80.encode("utf-8")).hexdigest()[:16]
    cache_path = Path(tempfile.gettempdir()) / f"_chord_v80_triton_bp_{digest}.py"
    if not cache_path.exists():
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(TRITON_BITPLANE_SWIGLU_SRC_V80, encoding="utf-8")
        tmp_path.replace(cache_path)
    spec = importlib.util.spec_from_file_location(f"_chord_v80_triton_bp_{digest}", str(cache_path))
    if spec is None or spec.loader is None:
        _TRITON_MOD_CACHE[key] = None
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_MOD_CACHE[key] = mod
    return mod


@dataclass(frozen=True)
class BitPlaneSwiGLUConfigV80:
    """Model-agnostic configuration for zero-data Split-Nibble Bit-Plane SwiGLU transpilation."""

    scheme: str = "full_int8"
    active_frac: float = 0.34
    selector: str = "hist_512"
    group_size: int = 128
    use_triton_b1: bool = True
    triton_max_batch: int = 32
    block_m: int = 4
    num_warps: int = 2
    split_k: int = 8
    restore_backup_device: str = "cpu"

    def validate(self) -> None:
        if self.scheme not in BITPLANE_SCHEMES_V80:
            raise ValueError(f"scheme={self.scheme!r} not in {BITPLANE_SCHEMES_V80}")
        if self.selector not in BITPLANE_SELECTORS_V80:
            raise ValueError(f"selector={self.selector!r} not in {BITPLANE_SELECTORS_V80}")
        p = float(self.active_frac)
        if not math.isfinite(p) or p <= 0.0 or p > 1.0:
            raise ValueError(f"active_frac must be in (0, 1], got {self.active_frac}")
        gs = int(self.group_size)
        if isinstance(self.group_size, bool) or gs < 8 or (gs & (gs - 1)) != 0:
            raise ValueError(f"group_size must be a power-of-2 >= 8, got {self.group_size}")
        vals = (int(self.block_m), int(self.num_warps), int(self.split_k), int(self.triton_max_batch))
        if min(vals) <= 0:
            raise ValueError(f"block_m/num_warps/split_k/triton_max_batch must be > 0, got {vals}")
        if self.restore_backup_device not in ("cpu", "same"):
            raise ValueError(f"restore_backup_device must be 'cpu' or 'same', got {self.restore_backup_device!r}")


@torch.no_grad()
def _compute_covering_f32_scale_v80(wg_f32: Tensor, scale_denom: float) -> Tensor:
    """Compute strictly positive FP32 scale guaranteeing exact-real ``scale_denom * sc >= amax``.

    Because ``scale_denom`` is a 7-bit integer and ``sc``/``amax`` are 24-bit FP32, the product
    ``sc.to(float64) * scale_denom`` is exact in IEEE-754 FP64 (53-bit significand) with zero rounding.
    """
    amax = wg_f32.abs().amax(dim=-1, keepdim=True)
    sc = (amax / float(scale_denom)).clamp_min(1.0e-12)
    sc_up = torch.nextafter(sc, torch.full_like(sc, float("inf")))
    return torch.where(sc.to(torch.float64) * float(scale_denom) < amax.to(torch.float64), sc_up, sc)


@torch.no_grad()
def pack_bitplane_w8_int32_v80(
    w: Tensor,
    *,
    scheme: str = "full_int8",
    group_size: int = 128,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Pack ``w [out_r, in_c]`` into lossless 8-nibble ``int32`` bit-planes (``1.0 B/weight`` total, FakeCUDA-pure).

    Uses range-covering FP32 scales (``denom * sc >= amax > 0``) satisfying Lean #65 ``bitPlaneFullInt8RowBridge``.
    """
    if scheme not in _SCHEME_SPECS:
        raise ValueError(f"scheme={scheme!r} not in {BITPLANE_SCHEMES_V80}")
    gs = int(group_size)
    if gs <= 0 or gs % 8 != 0:
        raise ValueError(f"group_size must be positive multiple of 8, got {gs}")
    spec = _SCHEME_SPECS[scheme]
    out_r, in_c = int(w.shape[0]), int(w.shape[1])
    kw = gs // 8
    pad = (gs - (in_c % gs)) % gs
    in_pad = in_c + pad
    ng = in_pad // gs
    dev = w.device
    fake = _is_fake_mode_active()

    hi_p = torch.empty((out_r, ng * kw), device=dev, dtype=torch.int32)
    lo_p = torch.empty((out_r, ng * kw), device=dev, dtype=torch.int32)
    sc_out = torch.empty((out_r, ng), device=dev, dtype=torch.float32)
    max_recon_err = 0.0

    for r0 in range(0, out_r, 4096):
        r1 = min(out_r, r0 + 4096)
        wc = w[r0:r1].detach().to(torch.float32)
        if pad > 0:
            wc = F.pad(wc, (0, pad))
        wg = wc.reshape(r1 - r0, ng, gs)
        sc_eff = _compute_covering_f32_scale_v80(wg, spec.scale_denom)
        q_i = torch.clamp(torch.round(wg / sc_eff), float(spec.q_min), float(spec.q_max)).to(torch.int32)

        if scheme == "signed":
            q_hi = torch.clamp(torch.floor((q_i.to(torch.float32) + 8.0) / 16.0).to(torch.int32), -7, 7)
            q_lo = q_i - 16 * q_hi
            u_hi = (q_hi + 8).to(torch.int64)
            u_lo = (q_lo + 8).to(torch.int64)
        else:
            u = (q_i + 128).to(torch.int64)
            u_hi = u >> 4
            u_lo = u & 15

        if not fake:
            q_rec = 16.0 * (u_hi.to(torch.float32) - spec.hi_bias) + (u_lo.to(torch.float32) - spec.lo_bias)
            max_recon_err = max(max_recon_err, float((q_rec - q_i.to(torch.float32)).abs().amax().item()))

        hi_l = u_hi.reshape(r1 - r0, ng, 8, kw)
        lo_l = u_lo.reshape(r1 - r0, ng, 8, kw)
        hi_w = hi_l[:, :, 0, :]
        lo_w = lo_l[:, :, 0, :]
        for lane in range(1, 8):
            hi_w = hi_w | (hi_l[:, :, lane, :] << (4 * lane))
            lo_w = lo_w | (lo_l[:, :, lane, :] << (4 * lane))
        hi_p[r0:r1] = hi_w.to(torch.int32).reshape(r1 - r0, ng * kw)
        lo_p[r0:r1] = lo_w.to(torch.int32).reshape(r1 - r0, ng * kw)
        sc_out[r0:r1] = sc_eff.squeeze(-1)

    return hi_p, lo_p, sc_out, max_recon_err


@torch.no_grad()
def pack_w8_transposed_down_v80(wd: Tensor, *, group_size: int = 128) -> tuple[Tensor, Tensor, Tensor]:
    """Pack ``W_down [d_model, d_ff]`` transposed as ``(wd_q [d_ff, d_pad] int8, sc [d_ff, ng] f32, wd_norm)``.

    Pure-device (zero ``torch.linalg.*``, range-covering FP32 scales, FakeCUDA-pure across all 4 dtypes).
    """
    gs = int(group_size)
    if gs <= 0:
        raise ValueError(f"group_size must be positive, got {gs}")
    wt = wd.detach().transpose(0, 1).contiguous()
    d_ff, d_m = int(wt.shape[0]), int(wt.shape[1])
    pad = (gs - (d_m % gs)) % gs
    d_pad = d_m + pad
    ng = d_pad // gs
    dev = wt.device

    q_out = torch.empty((d_ff, d_pad), device=dev, dtype=torch.int8)
    sc_out = torch.empty((d_ff, ng), device=dev, dtype=torch.float32)
    norms = torch.empty((d_ff,), device=dev, dtype=torch.float32)

    for r0 in range(0, d_ff, 4096):
        r1 = min(d_ff, r0 + 4096)
        wc = wt[r0:r1].to(torch.float32)
        if pad > 0:
            wc = F.pad(wc, (0, pad))
        wg = wc.reshape(r1 - r0, ng, gs)
        sc_eff = _compute_covering_f32_scale_v80(wg, 127.0)
        qi = torch.clamp(torch.round(wg / sc_eff), -127.0, 127.0).to(torch.int8)
        q_out[r0:r1] = qi.reshape(r1 - r0, d_pad)
        sc_out[r0:r1] = sc_eff.squeeze(-1)
        w_rec = (qi.to(torch.float32) * sc_eff).reshape(r1 - r0, d_pad)[:, :d_m]
        norms[r0:r1] = torch.sqrt(w_rec.square().sum(dim=-1).clamp_min(1.0e-24))

    return q_out, sc_out, norms


@torch.no_grad()
def _unpack_int32_nibble_plane_v80(
    packed_i32: Tensor, sc_f32: Tensor, bias: float, mult: float, gs: int, d_in: int
) -> Tensor:
    out_r = int(packed_i32.shape[0])
    ng = int(sc_f32.shape[1])
    kw = gs // 8
    w_g = packed_i32.reshape(out_r, ng, kw)
    lanes = [((w_g >> (4 * ln)) & 15).to(torch.float32) - float(bias) for ln in range(8)]
    full = torch.stack(lanes, dim=2).reshape(out_r, ng, gs)
    scaled = full * (sc_f32.to(torch.float32).unsqueeze(-1) * float(mult))
    return scaled.reshape(out_r, ng * gs)[:, :d_in]


class BitPlaneSwiGLULayerV80(nn.Module):
    """Model-agnostic zero-data Split-Nibble Bit-Plane SwiGLU layer (Lean Module #65)."""

    def __init__(
        self,
        wg: Tensor,
        wu: Tensor,
        wd: Tensor,
        *,
        cfg: BitPlaneSwiGLUConfigV80 | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else BitPlaneSwiGLUConfigV80()
        self.cfg.validate()
        self.spec = _SCHEME_SPECS[self.cfg.scheme]
        self.d_ff = int(wg.shape[0])
        self.d_m = int(wg.shape[1])

        gs_req = min(int(self.cfg.group_size), self.d_m)
        gs_p2 = 8
        while gs_p2 * 2 <= gs_req:
            gs_p2 *= 2
        self.group_size = gs_p2
        self.kw = self.group_size // 8
        self.k_act = max(1, min(self.d_ff, int(round(float(self.cfg.active_frac) * self.d_ff))))

        wg_hi, wg_lo, sc_g, err_g = pack_bitplane_w8_int32_v80(wg, scheme=self.cfg.scheme, group_size=self.group_size)
        wu_hi, wu_lo, sc_u, err_u = pack_bitplane_w8_int32_v80(wu, scheme=self.cfg.scheme, group_size=self.group_size)
        wd_q, sc_d, wd_norm = pack_w8_transposed_down_v80(wd, group_size=self.group_size)
        self.max_bitplane_recon_err = max(err_g, err_u)

        self.n_groups = int(sc_g.shape[1])
        self.in_pad = self.n_groups * self.group_size

        self.register_buffer("wg_hi", wg_hi)
        self.register_buffer("wg_lo", wg_lo)
        self.register_buffer("sc_g", sc_g)
        self.register_buffer("wu_hi", wu_hi)
        self.register_buffer("wu_lo", wu_lo)
        self.register_buffer("sc_u", sc_u)
        self.register_buffer("wd_q", wd_q)
        self.register_buffer("sc_d", sc_d)
        self.register_buffer("wd_norm", wd_norm)

        dev = wg_hi.device
        self.register_buffer("_g_hi_buf", torch.empty((self.d_ff,), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("_u_hi_buf", torch.empty((self.d_ff,), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("_score_buf", torch.empty((self.d_ff,), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("_bin_buf", torch.empty((self.d_ff,), device=dev, dtype=torch.int32), persistent=False)
        self.register_buffer("_hist_buf", torch.zeros((512,), device=dev, dtype=torch.int32), persistent=False)
        self.register_buffer("_idx_buf", torch.empty((self.k_act,), device=dev, dtype=torch.int32), persistent=False)
        self.register_buffer("_act_buf", torch.empty((self.k_act,), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_part_buf",
            torch.empty((int(self.cfg.split_k), self.in_pad), device=dev, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("_idx_all", torch.arange(self.d_ff, device=dev, dtype=torch.int32), persistent=False)
        self._triton_batched_calls = 0
        self._triton_prefill_calls = 0
        self._pytorch_calls = 0

    def dispatch_counts(self) -> dict[str, int]:
        return {
            "triton_batched": int(self._triton_batched_calls),
            "triton_prefill": int(self._triton_prefill_calls),
            "pytorch": int(self._pytorch_calls),
        }

    @torch.no_grad()
    def forward_triton_batched(self, x: Tensor) -> Tensor:
        """Fused 3-stage Triton bit-plane decode for any ``M >= 1`` (``[..., d_m]`` -> ``[..., d_m]``)."""
        tmod = load_bitplane_triton_kernels_v80()
        if tmod is None:
            raise RuntimeError("Triton is not installed; cannot execute forward_triton_batched")
        return run_bitplane_triton_batched_v80(self, x, tmod, importlib.import_module("triton"))

    @torch.no_grad()
    def forward_triton_b1(self, x1: Tensor) -> Tensor:
        """Fused 3-stage Triton ``B=1`` bit-plane decode for ``x1 [d_m]`` -> ``[d_m]``."""
        return self.forward_triton_batched(x1.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def forward_triton_prefill(self, x: Tensor) -> Tensor:
        """Fast Tensor-Core prefill (``M > triton_max_batch``) using fused Triton unpack + exact W8 GEMM."""
        tmod = load_bitplane_triton_kernels_v80()
        if tmod is None:
            raise RuntimeError("Triton is not installed; cannot execute forward_triton_prefill")
        return run_bitplane_triton_prefill_v80(self, x, tmod, importlib.import_module("triton"))

    @torch.no_grad()
    def forward_pytorch(self, x: Tensor) -> Tensor:
        """Exact bit-plane PyTorch forward for arbitrary ``[B, S, d_m]`` (prefill, batched eval, FakeCUDA-pure)."""
        orig = x.shape[:-1]
        x2 = x.reshape(-1, self.d_m)
        m_tok = int(x2.shape[0])
        x32 = x2.to(torch.float32)

        gs, dm = self.group_size, self.d_m
        wg_hi_f = _unpack_int32_nibble_plane_v80(self.wg_hi, self.sc_g, self.spec.hi_bias, 16.0, gs, dm)
        g_hi = x32 @ wg_hi_f.transpose(0, 1)
        wu_hi_f = _unpack_int32_nibble_plane_v80(self.wu_hi, self.sc_u, self.spec.hi_bias, 16.0, gs, dm)
        u_hi = x32 @ wu_hi_f.transpose(0, 1)

        if self.k_act < self.d_ff:
            scores = (F.silu(g_hi) * u_hi).abs() * self.wd_norm.unsqueeze(0)
            if self.cfg.selector == "hist_512":
                s_bits = scores.contiguous().view(torch.int32)
                bins = ((s_bits >> 19) - 1840).clamp(0, 511)
                # Exact ascending-index boundary-bin tie-break matching bp_hist_select_compact_kernel!
                top_i = torch.argsort(bins, dim=-1, descending=True, stable=True)[:, : self.k_act]
            else:
                top_i = torch.topk(scores, k=self.k_act, dim=-1).indices
            mask = torch.zeros((m_tok, self.d_ff), device=x.device, dtype=torch.float32)
            mask.scatter_(1, top_i, 1.0)
        else:
            mask = None

        wg_lo_f = _unpack_int32_nibble_plane_v80(self.wg_lo, self.sc_g, self.spec.lo_bias, 1.0, gs, dm)
        g_full = g_hi + x32 @ wg_lo_f.transpose(0, 1)
        wu_lo_f = _unpack_int32_nibble_plane_v80(self.wu_lo, self.sc_u, self.spec.lo_bias, 1.0, gs, dm)
        u_full = u_hi + x32 @ wu_lo_f.transpose(0, 1)

        act = F.silu(g_full) * u_full
        if mask is not None:
            act = act * mask

        wd_f = (
            self.wd_q.reshape(self.d_ff, self.n_groups, self.group_size).to(torch.float32)
            * self.sc_d.to(torch.float32).unsqueeze(-1)
        ).reshape(self.d_ff, self.in_pad)[:, : self.d_m]
        y = act @ wd_f
        return y.to(dtype=x.dtype).reshape(*orig, self.d_m)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        if (
            self.cfg.use_triton_b1
            and not _is_fake_mode_active()
            and x.is_cuda
            and load_bitplane_triton_kernels_v80() is not None
        ):
            m_tok = x.numel() // self.d_m
            if m_tok <= int(self.cfg.triton_max_batch):
                self._triton_batched_calls += 1
                return self.forward_triton_batched(x)
            self._triton_prefill_calls += 1
            return self.forward_triton_prefill(x)
        self._pytorch_calls += 1
        return self.forward_pytorch(x)


def compute_bitplane_swiglu_ledger_v80(
    *,
    num_layers: int,
    d_model: int,
    d_ff: int,
    non_swiglu_params: int,
    active_frac: float,
    dense_elem_bytes: int = 2,
) -> dict[str, float]:
    """Exact Lean Module #65 ``bitPlaneStorageAndTraffic`` payload & bandwidth speedup ledger."""
    p = float(active_frac)
    mlp_params = float(num_layers * 3 * d_model * d_ff)
    dense_mlp_bytes = mlp_params * float(dense_elem_bytes)
    non_mlp_bytes = float(non_swiglu_params * dense_elem_bytes)
    bp_resident_mlp_bytes = mlp_params * 1.0  # 0.5 B hi + 0.5 B lo = 1.0 B/weight (0 extra VRAM!)
    bp_active_mlp_bytes = float(num_layers * d_model * d_ff) * (1.0 + 2.0 * p if p < 1.0 else 3.0)
    return {
        "dense_resident_gb": (non_mlp_bytes + dense_mlp_bytes) / (1024.0**3),
        "bitplane_resident_gb": (non_mlp_bytes + bp_resident_mlp_bytes) / (1024.0**3),
        "vram_savings_fraction": (dense_mlp_bytes - bp_resident_mlp_bytes) / max(1.0, non_mlp_bytes + dense_mlp_bytes),
        "ideal_mlp_hbm_speedup": dense_mlp_bytes / max(1.0, bp_active_mlp_bytes),
        "ideal_e2e_hbm_speedup": (non_mlp_bytes + dense_mlp_bytes) / max(1.0, non_mlp_bytes + bp_active_mlp_bytes),
    }


class BitPlaneTranspileHandleV80:
    """Context-managed zero-data Bit-Plane SwiGLU handle with exact dense rollback."""

    def __init__(
        self,
        *,
        cfg: BitPlaneSwiGLUConfigV80,
        layers: dict[int, BitPlaneSwiGLULayerV80],
        orig_mlps: dict[int, tuple[nn.Module, nn.Module, torch.device]],
        max_bitplane_recon_err: float,
        ledger: dict[str, float],
    ) -> None:
        self.cfg = cfg
        self.layers = layers
        self._orig_mlps = orig_mlps
        self.max_bitplane_recon_err = float(max_bitplane_recon_err)
        self.ledger = ledger
        self._restored = False

    def dispatch_counts(self) -> dict[str, int]:
        out = {"triton_batched": 0, "triton_prefill": 0, "pytorch": 0}
        for lyr in self.layers.values():
            c = lyr.dispatch_counts()
            for k in out:
                out[k] += c[k]
        return out

    def summary_dict(self) -> dict[str, Any]:
        return {
            "num_layers": len(self.layers),
            "scheme": self.cfg.scheme,
            "selector": self.cfg.selector,
            "active_frac": float(self.cfg.active_frac),
            "group_size": int(self.cfg.group_size),
            "triton_max_batch": int(self.cfg.triton_max_batch),
            "max_bitplane_recon_err": self.max_bitplane_recon_err,
            "dispatch_counts": self.dispatch_counts(),
            "ledger": dict(self.ledger),
        }

    def restore(self) -> None:
        if self._restored:
            return
        self._restored = True
        fake = _is_fake_mode_active()
        for li, (lmod, omlp, orig_dev) in self._orig_mlps.items():
            lmod.mlp = nn.Identity()
            self.layers.pop(li, None)
            if not fake and orig_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            omlp.to(device=orig_dev)
            lmod.mlp = omlp
        self._orig_mlps.clear()
        if not fake:
            gc.collect()

    def __enter__(self) -> BitPlaneTranspileHandleV80:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.restore()


@torch.no_grad()
def transpile_dense_to_bitplane_swiglu_v80(
    model: nn.Module,
    cfg: BitPlaneSwiGLUConfigV80 | None = None,
) -> BitPlaneTranspileHandleV80:
    """Transpile EVERY SwiGLU MLP in any UniversalHub model into zero-data Bit-Plane SwiGLU in-place."""
    c = cfg if cfg is not None else BitPlaneSwiGLUConfigV80()
    c.validate()
    _, lrefs = extract_swiglu_layers_v80(model)
    tot_params = sum(int(p.numel()) for p in model.parameters())
    n_l = len(lrefs)
    d_m = lrefs[0].d_model
    d_ff = lrefs[0].d_ff
    non_swiglu_params = max(0, tot_params - n_l * 3 * d_m * d_ff)
    fake = _is_fake_mode_active()

    layers: dict[int, BitPlaneSwiGLULayerV80] = {}
    orig_mlps: dict[int, tuple[nn.Module, nn.Module, torch.device]] = {}
    max_recon = 0.0
    try:
        for ref in lrefs:
            mlp = ref.mlp_module
            orig_dev = mlp.gate_proj.weight.device
            bp = BitPlaneSwiGLULayerV80(
                mlp.gate_proj.weight.detach(),
                mlp.up_proj.weight.detach(),
                mlp.down_proj.weight.detach(),
                cfg=c,
            )
            max_recon = max(max_recon, bp.max_bitplane_recon_err)
            if c.restore_backup_device == "cpu" and not fake:
                mlp.to(device="cpu")
            ref.layer_module.mlp = bp
            layers[ref.layer_idx] = bp
            orig_mlps[ref.layer_idx] = (ref.layer_module, mlp, orig_dev)
    except Exception:
        for lmod, omlp, orig_dev in orig_mlps.values():
            omlp.to(device=orig_dev)
            lmod.mlp = omlp
        raise

    ledger = compute_bitplane_swiglu_ledger_v80(
        num_layers=n_l,
        d_model=d_m,
        d_ff=d_ff,
        non_swiglu_params=non_swiglu_params,
        active_frac=c.active_frac,
    )
    return BitPlaneTranspileHandleV80(
        cfg=c,
        layers=layers,
        orig_mlps=orig_mlps,
        max_bitplane_recon_err=max_recon,
        ledger=ledger,
    )
