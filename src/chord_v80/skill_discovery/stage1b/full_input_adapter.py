# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Full-input FP32-master LoRA adapters with Tensor-Core rank padding & O(r^2 d) spectral metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.skill_discovery.synthetic_models import discover_decoder_projections_v80


class FullInputLoRAAdapterV80(nn.Module):
    """Full-input low-rank LoRA ``W x + alpha * B(A^T x)`` with FP32 master factors & TC rank padding."""

    def __init__(
        self,
        base_linear: nn.Module,
        *,
        rank: int = 8,
        tc_rank_pad: int = 16,
        alpha: float = 1.0,
        seed: int = 20260902,
        init_a: Tensor | None = None,
        init_b: Tensor | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(base_linear, "weight") or base_linear.weight.ndim != 2:
            raise ValueError("base_linear must expose a 2D weight tensor")
        d_out, d_in = int(base_linear.weight.shape[0]), int(base_linear.weight.shape[1])
        r_eff = int(rank)
        r_pad = max(r_eff, int(tc_rank_pad))
        if r_eff < 1 or r_eff > min(d_in, d_out):
            raise ValueError(f"rank={r_eff} must satisfy 1 <= rank <= min(d_in, d_out)={min(d_in, d_out)}")
        dev = base_linear.weight.device
        self.base_linear = base_linear
        self.d_in = d_in
        self.d_out = d_out
        self.rank = r_eff
        self.tc_rank_pad = r_pad
        self.alpha = float(alpha)

        col_mask = torch.zeros((r_pad,), dtype=torch.float32, device=dev)
        col_mask[:r_eff] = 1.0
        self.register_buffer("col_mask", col_mask)

        a_buf = torch.zeros((d_in, r_pad), dtype=torch.float32, device=dev)
        b_buf = torch.zeros((d_out, r_pad), dtype=torch.float32, device=dev)
        if init_a is not None:
            if tuple(init_a.shape) != (d_in, r_eff):
                raise ValueError(f"init_a shape {tuple(init_a.shape)} != ({d_in}, {r_eff})")
            a_buf[:, :r_eff] = init_a.detach().to(device=dev, dtype=torch.float32)
        else:
            from torch._subclasses.fake_tensor import FakeTensor

            gen: torch.Generator | None = None
            if dev.type != "meta" and not isinstance(a_buf, FakeTensor):
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(seed))
            scale = 1.0 / math.sqrt(float(max(1, d_in)))
            a_buf[:, :r_eff] = torch.randn((d_in, r_eff), generator=gen, device=dev, dtype=torch.float32) * scale
        if init_b is not None:
            if tuple(init_b.shape) != (d_out, r_eff):
                raise ValueError(f"init_b shape {tuple(init_b.shape)} != ({d_out}, {r_eff})")
            b_buf[:, :r_eff] = init_b.detach().to(device=dev, dtype=torch.float32)

        self.factor_a = nn.Parameter(a_buf)
        self.factor_b = nn.Parameter(b_buf)

    def active_param_count(self) -> int:
        """Exact active trainable parameter count ``rank * (d_in + d_out)`` (excluding TC pad)."""
        return int(self.rank * (self.d_in + self.d_out))

    def active_factors_f64(self) -> tuple[Tensor, Tensor]:
        """Return active FP64 ``(A [d_in, rank], B [d_out, rank])`` incorporating linear scale ``alpha``."""
        a64 = self.factor_a[:, : self.rank].detach().to(torch.float64)
        b64 = self.factor_b[:, : self.rank].detach().to(torch.float64) * float(self.alpha)
        return a64, b64

    @torch.no_grad()
    def spectral_metrics_f64(self) -> dict[str, Tensor]:
        """Exact ``O(r^2 (d_in + d_out))`` spectral metrics of ``Delta_W = alpha * B A^T`` (zero ``[d_out, d_in]``)."""
        a64, b64 = self.active_factors_f64()
        g_a = a64.transpose(0, 1) @ a64
        g_b = b64.transpose(0, 1) @ b64
        ev_a, vec_a, ok_a, _, _ = jacobi_eigh_f64(g_a)
        sqrt_a = (vec_a * torch.sqrt(ev_a.clamp_min(0.0)).unsqueeze(0)) @ vec_a.transpose(0, 1)
        sym_ab = sqrt_a @ g_b @ sqrt_a
        s_sq, _, ok_s, _, _ = jacobi_eigh_f64(sym_ab)
        s_sq_pos = s_sq.clamp_min(0.0)
        tot_sq = s_sq_pos.sum()
        frob = torch.sqrt(tot_sq.clamp_min(0.0))
        base_sq = (self.base_linear.weight.detach().to(torch.float64) ** 2).sum()
        base_frob = torch.sqrt(base_sq.clamp_min(0.0))
        safe_b = torch.where(base_frob > 0.0, base_frob, torch.ones_like(base_frob))
        rel_disp = torch.where(base_frob > 0.0, frob / safe_b, torch.zeros_like(frob))
        safe_t = torch.where(tot_sq > 0.0, tot_sq, torch.ones_like(tot_sq))
        probs = (s_sq_pos / safe_t).clamp(0.0, 1.0)
        ent = -(torch.where(probs > 0.0, probs * torch.log(probs.clamp_min(1e-300)), torch.zeros_like(probs))).sum()
        eff_rank = torch.where(tot_sq > 0.0, torch.exp(ent.clamp_min(0.0)), torch.zeros_like(ent))
        return {
            "frob_norm": frob,
            "base_frob_norm": base_frob,
            "rel_displacement": rel_disp,
            "effective_rank": eff_rank,
            "singular_values": torch.sqrt(s_sq_pos),
            "ok": ok_a & ok_s & torch.isfinite(frob) & torch.isfinite(eff_rank),
        }

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_linear(x)
        w_dt = base_out.dtype
        mask = self.col_mask.unsqueeze(0)
        a_eff = (self.factor_a * mask).to(dtype=w_dt)
        b_eff = (self.factor_b * mask).to(dtype=w_dt)
        delta = torch.matmul(torch.matmul(x.to(dtype=w_dt), a_eff), b_eff.transpose(0, 1))
        return base_out + delta * float(self.alpha)


def resolve_stage1b_layer_indices_v80(
    model: nn.Module,
    requested_layers: Sequence[int],
) -> list[int]:
    """Resolve requested layer indices cleanly for both real checkpoints and smaller synthetic models."""
    info = discover_decoder_projections_v80(model)
    n_layers = int(info["num_layers"])
    if all(0 <= int(idx) < n_layers for idx in requested_layers):
        return [int(idx) for idx in requested_layers]
    # Scale proportionally onto smaller synthetic test models while preserving uniqueness
    max_req = max(1, max(int(idx) for idx in requested_layers))
    mapped = sorted({min(n_layers - 1, (int(idx) * (n_layers - 1)) // max_req) for idx in requested_layers})
    return mapped


def select_stage1b_placement_sites_v80(
    model: nn.Module,
    *,
    mode: str = "ffn_primary",
    requested_layers: Sequence[int] | None = None,
) -> list[tuple[int, str]]:
    """Return ``(layer_idx, branch)`` sites for primary FFN or mixer-family placement controls (Astra §6.2)."""
    info = discover_decoder_projections_v80(model)
    sites = info["sites"]
    n_layers = len(sites)
    if mode == "ffn_primary":
        req = requested_layers if requested_layers is not None else (10, 15, 18, 23)
        return [(idx, "ffn") for idx in resolve_stage1b_layer_indices_v80(model, req)]
    if mode == "gdn_mixer":
        gdn = [int(s["layer_idx"]) for s in sites if s["mixer_kind"] == "gdn"]
        if not gdn:
            raise ValueError("Model has no GDN layers for gdn_mixer placement control")
        picked = [gdn[min(len(gdn) - 1, (i * len(gdn)) // min(6, len(gdn)))] for i in range(min(6, len(gdn)))]
        return [(idx, "mixer") for idx in sorted(set(picked))]
    if mode == "full_attn_mixer":
        attn = [int(s["layer_idx"]) for s in sites if s["mixer_kind"] == "full_attn"]
        if not attn:
            raise ValueError("Model has no full_attn layers for full_attn_mixer placement control")
        picked = [attn[min(len(attn) - 1, (i * len(attn)) // min(6, len(attn)))] for i in range(min(6, len(attn)))]
        return [(idx, "mixer") for idx in sorted(set(picked))]
    if mode == "both_boundary":
        default_req = (0, min(3, n_layers - 1), max(0, n_layers - 2), n_layers - 1)
        req = requested_layers if requested_layers is not None else default_req
        out: list[tuple[int, str]] = []
        for idx in sorted({max(0, min(n_layers - 1, int(i))) for i in req}):
            out.append((idx, "mixer"))
            out.append((idx, "ffn"))
        return out
    raise ValueError(f"Unsupported Stage 1B placement mode: {mode!r}")


def attach_full_input_lora_v80(
    model: nn.Module,
    sites: Sequence[tuple[int, str]],
    *,
    rank: int = 8,
    tc_rank_pad: int = 16,
    seed: int = 20260902,
    init_factors: Mapping[tuple[int, str], tuple[Tensor, Tensor]] | None = None,
    alpha: float = 1.0,
) -> tuple[dict[tuple[int, str], FullInputLoRAAdapterV80], list[tuple[nn.Module, str, nn.Module]]]:
    """Freeze backbone and attach transactional full-input FP32-master LoRAs at ``(layer_idx, branch)``."""
    for p in model.parameters():
        p.requires_grad_(False)
    info = discover_decoder_projections_v80(model)
    meta_sites = info["sites"]
    adapters: dict[tuple[int, str], FullInputLoRAAdapterV80] = {}
    rollback: list[tuple[nn.Module, str, nn.Module]] = []
    try:
        for s_i, (layer_idx, branch) in enumerate(sites):
            if branch not in ("mixer", "ffn"):
                raise ValueError(f"Unsupported branch: {branch!r}")
            meta = meta_sites[int(layer_idx)]
            parent = meta[f"{branch}_parent"]
            attr = meta[f"{branch}_attr"]
            orig = getattr(parent, attr)
            ia, ib = (None, None)
            if init_factors is not None and (int(layer_idx), branch) in init_factors:
                ia, ib = init_factors[(int(layer_idx), branch)]
            ad = FullInputLoRAAdapterV80(
                orig, rank=rank, tc_rank_pad=tc_rank_pad, alpha=alpha,
                seed=int(seed) + s_i * 97 + int(layer_idx) * 13, init_a=ia, init_b=ib,
            )
            rollback.append((parent, attr, orig))
            setattr(parent, attr, ad)
            adapters[(int(layer_idx), branch)] = ad
    except Exception:
        detach_full_input_lora_v80(rollback)
        raise
    return adapters, rollback


def detach_full_input_lora_v80(rollback: Sequence[tuple[nn.Module, str, nn.Module]]) -> None:
    """Restore all original projection modules in reverse attachment order."""
    for parent, attr, orig in reversed(rollback):
        setattr(parent, attr, orig)


@torch.no_grad()
def snapshot_lora_state_v80(
    adapters: Mapping[tuple[int, str], FullInputLoRAAdapterV80],
) -> dict[tuple[int, str], tuple[Tensor, Tensor, float]]:
    """Create immutable CPU/device-independent snapshot of FP32 LoRA factors & alpha."""
    return {
        k: (ad.factor_a.detach().clone(), ad.factor_b.detach().clone(), float(ad.alpha))
        for k, ad in adapters.items()
    }


@torch.no_grad()
def restore_lora_state_v80(
    adapters: Mapping[tuple[int, str], FullInputLoRAAdapterV80],
    snap: Mapping[tuple[int, str], tuple[Tensor, Tensor, float]],
) -> None:
    """Restore LoRA factors & alpha in-place from an immutable snapshot."""
    for k, (fa, fb, alpha) in snap.items():
        ad = adapters[k]
        ad.factor_a.copy_(fa.to(device=ad.factor_a.device, dtype=ad.factor_a.dtype))
        ad.factor_b.copy_(fb.to(device=ad.factor_b.device, dtype=ad.factor_b.dtype))
        ad.alpha = float(alpha)


def assert_only_stage1b_adapters_trainable_v80(
    model: nn.Module,
    adapters: Mapping[tuple[int, str], FullInputLoRAAdapterV80],
) -> None:
    """Fail-closed check guaranteeing ONLY the attached FP32 LoRA parameters have requires_grad=True."""
    allowed = {id(p) for ad in adapters.values() for p in (ad.factor_a, ad.factor_b)}
    for name, p in model.named_parameters():
        if p.requires_grad and id(p) not in allowed:
            raise RuntimeError(f"Non-adapter parameter {name!r} unexpectedly has requires_grad=True")
        if (not p.requires_grad) and id(p) in allowed:
            raise RuntimeError(f"Stage 1B adapter parameter {name!r} has requires_grad=False")
