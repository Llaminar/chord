# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Passive spectral diagnostics & Kronecker mixture separability gap (pure-device FP64)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.numerics.jacobi import jacobi_eigh_f64

__all__ = [
    "build_token_modulation_basis_v80",
    "compute_kronecker_separability_gap_v80",
    "compute_passive_spectral_observables_v80",
    "estimate_collector_bytes_v80",
    "estimate_compression_arm_peak_vram_v80",
    "extract_bool_v80",
    "extract_bools_v80",
    "extract_scalars_f64_v80",
    "gather_aligned_tier_rows_v80",
    "max_microbatch_tokens_v80",
    "select_tier_source_indices_v80",
    "serialize_passive_spectral_observables_v80",
]


def extract_scalars_f64_v80(tensors: Sequence[Tensor], *, fake_default: float = 0.0) -> list[float]:
    """Batch-extract scalar tensors via ONE host transfer (zero ``_local_scalar_dense``)."""
    if not tensors:
        return []
    stacked = torch.stack([t.to(torch.float64).reshape(()) for t in tensors], dim=0)
    if is_fake(stacked):
        return [float(fake_default)] * len(tensors)
    return [float(v) for v in stacked.detach().to(device="cpu").tolist()]


def extract_bool_v80(flag: Tensor, *, fake_default: bool = True) -> bool:
    """Extract a scalar boolean flag without ``_local_scalar_dense`` (FakeCUDA-safe)."""
    if is_fake(flag):
        return bool(fake_default)
    return bool(flag.to(torch.bool).reshape((1,)).detach().to(device="cpu").tolist()[0])


def extract_bools_v80(flags: Sequence[Tensor], *, fake_default: bool = True) -> list[bool]:
    """Batch-extract scalar boolean flags via ONE host transfer (zero ``_local_scalar_dense``)."""
    if not flags:
        return []
    stacked = torch.stack([f.to(torch.bool).reshape(()) for f in flags], dim=0)
    if is_fake(stacked):
        return [bool(fake_default)] * len(flags)
    return [bool(v) for v in stacked.detach().to(device="cpu").tolist()]


@torch.no_grad()
def select_tier_source_indices_v80(
    ids: Tensor,
    sc_mask: Tensor | None,
    max_tokens: int,
    device: torch.device,
) -> tuple[Tensor, Tensor | None]:
    """Canonical pure-device scored-first flat source indices across a full tier batch (zero ``nonzero``)."""
    n_tot = int(ids.numel())
    k_take = min(n_tot, max(1, int(max_tokens)))
    if sc_mask is not None:
        sc_flat = sc_mask.reshape(-1).to(device=device, dtype=torch.bool)
        rank_k = (~sc_flat).to(torch.int64) * n_tot + torch.arange(n_tot, device=device, dtype=torch.int64)
        sel = torch.argsort(rank_k)[:k_take].clone()
        return sel, sc_flat.index_select(0, sel)
    return torch.arange(k_take, device=device, dtype=torch.int64), None


@torch.no_grad()
def gather_aligned_tier_rows_v80(
    flat_blk: Tensor,
    src_flat_idx: Tensor,
    lo: int,
    hi: int,
    out_buf: Tensor,
) -> Tensor:
    """Pure-device micro-batch gather into ``out_buf`` aligned 1-to-1 with ``src_flat_idx``."""
    in_blk = (src_flat_idx >= lo) & (src_flat_idx < hi)
    local_idx = (src_flat_idx - lo).clamp(0, max(0, hi - lo - 1))
    gathered = flat_blk.index_select(0, local_idx)
    cond = in_blk.unsqueeze(-1) if flat_blk.ndim >= 2 else in_blk
    return torch.where(cond, gathered, out_buf)


def estimate_collector_bytes_v80(
    *,
    n_selected_layers: int,
    n_cov_layers: int,
    n_tiers: int,
    d_model: int,
    d_ff: int,
    sketch_dim: int,
    max_cached_tokens_per_tier: int,
    collect_input_cov: bool = True,
    collect_output_cov: bool = True,
    total_tokens: int = 0,
    hidden_elem_bytes: int = 2,
    keep_full_final_streams: bool = True,
) -> int:
    """Pre-allocation exact byte estimate for streaming collector accumulators & terminal streams."""
    cov_per_tier = (1 if collect_input_cov else 0) + (1 if collect_output_cov else 0)
    cov_bytes = int(n_cov_layers) * int(n_tiers) * cov_per_tier * int(d_model) * int(d_model) * 8
    h_bpe = max(1, int(hidden_elem_bytes))
    per_layer_vec_bytes = (
        int(d_ff) * 8
        + int(d_ff) * int(sketch_dim) * 8 * 2
        + int(n_tiers) * 2 * int(d_ff) * 8
        + int(n_tiers) * int(max_cached_tokens_per_tier) * (int(d_model) * h_bpe * 3 + 25)
    )
    final_stream_bytes = (2 * int(total_tokens) * int(d_model) * h_bpe if keep_full_final_streams else 0) + int(
        n_tiers
    ) * int(max_cached_tokens_per_tier) * (2 * int(d_model) * h_bpe + 25)
    return cov_bytes + int(n_selected_layers) * per_layer_vec_bytes + final_stream_bytes


def max_microbatch_tokens_v80(batches: Mapping[str, Tensor], *, max_batch_tokens: int = 2048) -> int:
    """Exact largest micro-batch token count (never silently capping below a single long sequence!)."""
    peak = 1
    cap = max(1, int(max_batch_tokens))
    for b in batches.values():
        if b.ndim >= 2:
            b_rows, seq_l = int(b.shape[0]), max(1, int(b.shape[1]))
            b_step = max(1, cap // seq_l)
            peak = max(peak, min(b_rows, b_step) * seq_l)
        else:
            peak = max(peak, int(b.numel()))
    return peak


def estimate_compression_arm_peak_vram_v80(
    *,
    dense_total_bytes: int,
    compressed_swiglu_bytes: int,
    collector_live_bytes: int,
    d_model: int,
    d_ff: int,
    max_keep_width: int,
    vocab_size: int,
    elem_bytes: int,
    eval_mb_tokens: int,
    cal_mb_tokens: int,
    n_cal_tokens_total: int,
    chunk_v: int,
    use_dual_ridge: bool,
    max_tier_eval_tokens: int | None = None,
    include_bridge_stream: bool = False,
) -> int:
    """Sound simultaneous peak VRAM bound covering Fisher, KL tiles/tiers, bridge, packing & Cholesky."""
    d_m, d_f, kw = int(d_model), int(d_ff), int(max_keep_width)
    bpe, v_tot = max(1, int(elem_bytes)), max(2, int(vocab_size))
    ev_tok, cal_tok, n_cal = max(1, int(eval_mb_tokens)), max(1, int(cal_mb_tokens)), max(1, int(n_cal_tokens_total))
    tier_tok = max(ev_tok, int(max_tier_eval_tokens)) if max_tier_eval_tokens is not None else ev_tok
    br_extra = 1 if include_bridge_stream else 0
    fisher_b = d_m * d_m * 8 + d_m * 32 + 64
    eff_c_v = min(max(1, int(chunk_v)), v_tot - 1)
    kl_tok_tile = max(1, min(ev_tok, (64 * 1024 * 1024) // max(1, 12 * eff_c_v * 8)))
    kl_tile_b = (
        2 * eff_c_v * d_m * 8
        + (3 + br_extra) * ev_tok * d_m * (8 + bpe)
        + 16 * kl_tok_tile * eff_c_v * 8
        + 48 * kl_tok_tile * 8
        + 10 * tier_tok * 8
    )
    kl_agg_b = 48 * tier_tok * 8 + 16 * tier_tok
    kl_ws_b = max(kl_tile_b, kl_agg_b)
    act_mb_b = (
        ev_tok * (3 * d_f + (4 + 2 * br_extra) * d_m) * bpe + (2 + br_extra) * ev_tok * d_m * bpe + 8 * tier_tok * 8
    )
    pack_ws_b = 4 * d_m * kw * bpe + kw * 8
    if use_dual_ridge:
        cal_act_b = cal_tok * (3 * d_f + 4 * d_m) * bpe
        ridge_ws_b = 3 * d_m * kw * 8 + d_m * kw * bpe + n_cal * (3 * kw + 12 * d_m) * 8 + (13 * 8 + 4) * n_cal * n_cal
        ws_b = fisher_b + max(act_mb_b, kl_ws_b, cal_act_b, pack_ws_b + ridge_ws_b)
    else:
        ws_b = fisher_b + max(act_mb_b, kl_ws_b, pack_ws_b)
    return int(dense_total_bytes) + int(compressed_swiglu_bytes) + int(collector_live_bytes) + ws_b


@torch.no_grad()
def build_token_modulation_basis_v80(pos_start: int, n_tok: int, r_sk: int, device: torch.device) -> Tensor:
    """Deterministic multi-frequency token basis ``[n_tok, r_sk]`` so alternating +/-1 streams never cancel."""
    t_idx = torch.arange(pos_start, pos_start + n_tok, device=device, dtype=torch.float64)
    cols: list[Tensor] = [torch.ones((n_tok,), device=device, dtype=torch.float64)]
    if r_sk >= 2:
        # Exact Nyquist alternating mode (-1)^t catches zero-mean alternating activations!
        cols.append(torch.where((torch.arange(pos_start, pos_start + n_tok, device=device) % 2) == 0, 1.0, -1.0))
    for r in range(2, r_sk):
        cols.append(torch.cos(math.pi * float(r - 1) * (t_idx + 0.5) / 16.0))
    return torch.stack(cols[:r_sk], dim=1)


@torch.no_grad()
def compute_kronecker_separability_gap_v80(
    cov_x_by_tier: Mapping[str, Tensor],
    cov_g_by_tier: Mapping[str, Tensor],
    tier_weights: Mapping[str, float],
    probe_e: Tensor,
) -> dict[str, Tensor]:
    """Measure Astra's Kronecker mixture approximation gap directly for a linear perturbation ``E``."""
    tiers = [t for t in tier_weights if t in cov_x_by_tier and t in cov_g_by_tier]
    if not tiers:
        raise ValueError("No overlapping tiers across cov_x_by_tier, cov_g_by_tier, and tier_weights")
    e64 = probe_e.to(torch.float64)
    dev = e64.device
    q_exact = torch.zeros((), device=dev, dtype=torch.float64)
    cx_mix = torch.zeros_like(cov_x_by_tier[tiers[0]], dtype=torch.float64)
    cg_mix = torch.zeros_like(cov_g_by_tier[tiers[0]], dtype=torch.float64)
    for t in tiers:
        lam = float(tier_weights[t])
        cx = cov_x_by_tier[t].to(device=dev, dtype=torch.float64)
        cg = cov_g_by_tier[t].to(device=dev, dtype=torch.float64)
        cx_mix = cx_mix + lam * cx
        cg_mix = cg_mix + lam * cg
        q_exact = q_exact + lam * ((cg @ e64) * (e64 @ cx)).sum()
    q_sep = ((cg_mix @ e64) * (e64 @ cx_mix)).sum()
    rel_gap = (q_sep - q_exact).abs() / q_exact.abs().clamp_min(1.0e-12)
    return {
        "q_exact_mixture": q_exact,
        "q_factorized_kfac": q_sep,
        "abs_gap": (q_sep - q_exact).abs(),
        "rel_gap": rel_gap,
    }


@torch.no_grad()
def compute_passive_spectral_observables_v80(
    cov_by_tier: Mapping[str, Tensor],
    *,
    protected_tiers: Sequence[str] = ("reasoning", "code", "scaffold"),
    world_tier: str = "world",
    gamma_reg: float = 1.0e-3,
    top_r: int = 8,
) -> dict[str, Any]:
    """Pure-device passive activation spectra, effective ranks, cross-tier capture & generalized eigenvalues.

    Returns device-side tensors (zero host syncs -> passes 4-dtype ``FakeTensorMode`` cleanly).
    Use ``serialize_passive_spectral_observables_v80`` at the JSON reporting boundary.
    """
    tiers = list(cov_by_tier.keys())
    if not tiers:
        raise ValueError("cov_by_tier must be non-empty")
    first = cov_by_tier[tiers[0]].to(torch.float64)
    d = int(first.shape[0])
    dev = first.device
    r_use = min(max(1, int(top_r)), d)
    z0 = torch.zeros((), device=dev, dtype=torch.float64)
    all_ok = torch.ones((), device=dev, dtype=torch.bool)

    spectra: dict[str, dict[str, Tensor]] = {}
    projectors: dict[str, Tensor] = {}
    traces: dict[str, Tensor] = {}
    has_energy: dict[str, Tensor] = {}
    for t in tiers:
        c = cov_by_tier[t].to(device=dev, dtype=torch.float64)
        c = 0.5 * (c + c.transpose(0, 1))
        evals, evecs, ok_t, _, _ = jacobi_eigh_f64(c)
        all_ok = all_ok & ok_t
        ev_pos = evals.clamp_min(0.0)
        tr_raw = ev_pos.sum()
        nz = tr_raw > 1.0e-30
        has_energy[t] = nz
        tr_safe = tr_raw.clamp_min(1.0e-30)
        traces[t] = tr_safe
        p_norm = torch.where(nz, ev_pos / tr_safe, torch.zeros_like(ev_pos))
        eff_rank = torch.where(nz, 1.0 / p_norm.square().sum().clamp_min(1.0e-30), z0)
        cs = torch.cumsum(p_norm, dim=0)
        r90 = torch.where(nz, ((cs < 0.90).to(torch.int64).sum() + 1).clamp_max(d).to(torch.float64), z0)
        r95 = torch.where(nz, ((cs < 0.95).to(torch.int64).sum() + 1).clamp_max(d).to(torch.float64), z0)
        r99 = torch.where(nz, ((cs < 0.99).to(torch.int64).sum() + 1).clamp_max(d).to(torch.float64), z0)
        spectra[t] = {
            "trace": tr_raw,
            "effective_rank": eff_rank,
            "rank_90": r90,
            "rank_95": r95,
            "rank_99": r99,
        }
        u_r = evecs[:, :r_use]
        projectors[t] = torch.where(nz, u_r @ u_r.transpose(0, 1), torch.zeros((d, d), device=dev, dtype=torch.float64))

    cross_capture: dict[str, dict[str, Tensor]] = {}
    for ti in tiers:
        cross_capture[ti] = {}
        pi = projectors[ti]
        for tj in tiers:
            cj = cov_by_tier[tj].to(device=dev, dtype=torch.float64)
            cross_capture[ti][tj] = torch.where(has_energy[tj], (pi * cj).sum() / traces[tj], z0)

    c_prot = torch.zeros((d, d), device=dev, dtype=torch.float64)
    n_p = 0
    for pt in protected_tiers:
        if pt in cov_by_tier:
            c_prot = c_prot + cov_by_tier[pt].to(device=dev, dtype=torch.float64)
            n_p += 1
    if n_p > 0:
        c_prot = c_prot / float(n_p)
    c_world = cov_by_tier.get(world_tier, torch.zeros((d, d), device=dev, dtype=torch.float64)).to(
        device=dev, dtype=torch.float64
    )
    eye_d = torch.eye(d, device=dev, dtype=torch.float64)
    c_w_reg = 0.5 * (c_world + c_world.transpose(0, 1)) + float(gamma_reg) * eye_d
    ew, vw, ok_w, _, _ = jacobi_eigh_f64(c_w_reg)
    all_ok = all_ok & ok_w
    inv_sqrt_w = (vw * torch.rsqrt(ew.clamp_min(1.0e-12)).unsqueeze(0)) @ vw.transpose(0, 1)
    gen_mat = inv_sqrt_w @ (0.5 * (c_prot + c_prot.transpose(0, 1))) @ inv_sqrt_w
    gen_evals, _, ok_g, _, _ = jacobi_eigh_f64(0.5 * (gen_mat + gen_mat.transpose(0, 1)))
    all_ok = all_ok & ok_g
    return {
        "spectra": spectra,
        "cross_tier_capture": cross_capture,
        "generalized_eval_max": gen_evals[0],
        "generalized_eval_min": gen_evals[-1],
        "generalized_eval_ratio": gen_evals[0] / gen_evals[-1].clamp_min(1.0e-12),
        "solver_ok": all_ok,
    }


def serialize_passive_spectral_observables_v80(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Convert pure-device passive spectral observable tensors via ONE batched host transfer."""
    spec_tiers = list(obs["spectra"].keys())
    spec_keys = ("trace", "effective_rank", "rank_90", "rank_95", "rank_99")
    cc_tiers = list(obs["cross_tier_capture"].keys())
    flat_tensors: list[Tensor] = []
    for t in spec_tiers:
        for k in spec_keys:
            flat_tensors.append(obs["spectra"][t][k].to(torch.float64).reshape(()))
    for ti in cc_tiers:
        for tj in cc_tiers:
            flat_tensors.append(obs["cross_tier_capture"][ti][tj].to(torch.float64).reshape(()))
    flat_tensors.extend(
        (
            obs["generalized_eval_max"].to(torch.float64).reshape(()),
            obs["generalized_eval_min"].to(torch.float64).reshape(()),
            obs["generalized_eval_ratio"].to(torch.float64).reshape(()),
            obs["solver_ok"].to(torch.float64).reshape(()),
        )
    )
    vals = extract_scalars_f64_v80(flat_tensors, fake_default=0.0)
    ok_flag = extract_bool_v80(obs["solver_ok"], fake_default=True)
    pos = 0
    spectra_out: dict[str, dict[str, float]] = {}
    for t in spec_tiers:
        row_s: dict[str, float] = {}
        for k in spec_keys:
            row_s[k] = float(vals[pos])
            pos += 1
        spectra_out[t] = row_s
    cc_out: dict[str, dict[str, float]] = {}
    for ti in cc_tiers:
        row_c: dict[str, float] = {}
        for tj in cc_tiers:
            row_c[tj] = float(vals[pos])
            pos += 1
        cc_out[ti] = row_c
    return {
        "spectra": spectra_out,
        "cross_tier_capture": cc_out,
        "generalized_eval_max": float(vals[pos]),
        "generalized_eval_min": float(vals[pos + 1]),
        "generalized_eval_ratio": float(vals[pos + 2]),
        "solver_ok": ok_flag,
    }
