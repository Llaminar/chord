# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Rule-3-safe Stage 2 subspace geometry collector (#2115): records telemetry before pool flush & lowers peak VRAM."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.triton_eigh import can_use_cuda_triton
from chord_v80.reasoning_anatomy.pivot_diagnostics import (
    compute_pruned_ffn_subspace_energy_gpu_v80,
    serialize_pruned_ffn_energy_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.subspace_batch import (
    _pack_dedup_prefill_clusters,
    _solve_grams_concurrent_f64,
    compute_batched_grassmann_angles_f64,
)
from chord_v80.reasoning_anatomy.subspace_geometry import (
    _flush_eigh_cuda_pools_v80,
    accumulate_masked_gram_gpu_v80,
    compute_gram_rank_metrics_f64,
)
from chord_v80.reasoning_anatomy.types import CANONICAL_POPULATIONS_V80


@torch.no_grad()
def collect_layer_geometry_flush_safe_gpu_v80(
    decoder: StatefulHybridDecoderV80,
    population_sequences: Mapping[str, Sequence[tuple[Tensor, Tensor]]],
    *,
    grassmann_ks: Sequence[int] = (16, 64, 128),
    device: torch.device,
    dtype: torch.dtype,
    site_batch_size: int = 8,
    prefill_batch_size: int = 6,
    n_eigh_streams: int = 2,
    teacher_student_pair: tuple[nn.Module, nn.Module] | None = None,
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
    monitor: Any = None,
    flush_fn: Callable[[torch.device], None] | None = None,
) -> dict[str, Any]:
    """Pure-GPU Stage 2 geometry collector recording `monitor.record_step` strictly BEFORE CUDA pool flushes (#2115)."""
    if int(site_batch_size) < 1:
        raise ValueError(f"site_batch_size must be >= 1, got {site_batch_size}")
    if int(prefill_batch_size) < 1:
        raise ValueError(f"prefill_batch_size must be >= 1, got {prefill_batch_size}")
    if not grassmann_ks:
        raise ValueError("grassmann_ks must be non-empty")

    d = decoder.hidden_size
    n_layers = len(decoder.layers)
    pops = [p for p in CANONICAL_POPULATIONS_V80 if p in population_sequences and len(population_sequences[p]) > 0]
    max_k_keep = min(d, max(int(k) for k in grassmann_ks))
    all_sites = ["h_post"] + [f"{nm}_{li}" for li in range(n_layers) for nm in ("h_in", "mixer_out", "ffn_out")]
    key_grassmann_sites = set(
        ["h_post"] + [f"h_in_{li}" for li in range(n_layers)] + [f"ffn_out_{li}" for li in range(n_layers)]
    )

    counts: dict[str, Tensor] = {}
    denoms: dict[str, Tensor] = {}
    for pop in pops:
        cnt_t = torch.zeros((), device=device, dtype=torch.int64)
        for _, m in population_sequences[pop]:
            cnt_t = cnt_t + m.to(device=device, dtype=torch.int64).sum()
        counts[pop] = cnt_t
        denoms[pop] = cnt_t.to(dtype=torch.float64).clamp_min(1.0)

    packed_clusters = _pack_dedup_prefill_clusters(
        population_sequences, pops, prefill_batch_size=int(prefill_batch_size), device=device
    )
    real_cuda = can_use_cuda_triton(torch.empty((0,), device=device))
    use_multi_s = int(n_eigh_streams) > 1 and real_cuda
    eigh_streams = [torch.cuda.Stream(device=device) for _ in range(int(n_eigh_streams))] if use_multi_s else []
    do_flush = flush_fn if flush_fn is not None else _flush_eigh_cuda_pools_v80
    should_flush = (flush_fn is not None) or real_cuda

    def _solve_keep_k(mat: Tensor) -> dict[str, Tensor]:
        prof = compute_gram_rank_metrics_f64(mat)
        prof["evecs"] = prof["evecs"][:, :max_k_keep].detach().clone()
        return prof

    def _solve_drop_evecs(mat: Tensor) -> dict[str, Tensor]:
        prof = compute_gram_rank_metrics_f64(mat)
        prof.pop("evecs", None)
        return prof

    rank_profiles: dict[str, dict[str, dict[str, Tensor]]] = {}
    trunc_bases: dict[tuple[str, str], tuple[Tensor, Tensor]] = {}
    max_grams_budget = int(site_batch_size)

    try:
        for c_idx, (c_pops, batches) in enumerate(packed_clusters):
            step_sites = max(1, max_grams_budget // len(c_pops))
            for s0 in range(0, len(all_sites), step_sites):
                active_sites = set(all_sites[s0 : s0 + step_sites])
                t_pass = time.perf_counter()
                pop_grams: dict[tuple[str, str], Tensor] = {
                    (p, st): torch.zeros((d, d), device=device, dtype=torch.float64)
                    for p in c_pops
                    for st in active_sites
                }
                for b_ids, b_attn, b_pms in batches:
                    cache = decoder.allocate_cache(int(b_ids.shape[0]), device=device, dtype=dtype)

                    def _hook(
                        l_idx: int,
                        name: str,
                        act: Tensor,
                        _pms: dict[str, Tensor] = b_pms,
                        _pg: dict[tuple[str, str], Tensor] = pop_grams,
                        _as: set[str] = active_sites,
                    ) -> None:
                        site = "h_post" if l_idx < 0 else f"{name}_{l_idx}"
                        if site in _as:
                            for p, m_p in _pms.items():
                                accumulate_masked_gram_gpu_v80(act, m_p, _pg[(p, site)])

                    decoder.prefill(b_ids, cache, attention_mask=b_attn, layer_hook=_hook)
                    del cache, _hook

                key_items = [
                    (p, st, g_mat, denoms[p]) for (p, st), g_mat in pop_grams.items() if st in key_grassmann_sites
                ]
                other_items = [
                    (p, st, g_mat, denoms[p]) for (p, st), g_mat in pop_grams.items() if st not in key_grassmann_sites
                ]
                solved = _solve_grams_concurrent_f64(
                    key_items, eigh_streams, _solve_keep_k
                ) + _solve_grams_concurrent_f64(other_items, eigh_streams, _solve_drop_evecs)
                for pop, site, prof in solved:
                    if site in key_grassmann_sites:
                        trunc_bases[(pop, site)] = (prof["evecs"], prof["positive_rank"])
                    rank_profiles.setdefault(pop, {})[site] = {
                        "n_tokens": counts[pop],
                        "positive_rank": prof["positive_rank"],
                        "rank90": prof["rank90"],
                        "rank95": prof["rank95"],
                        "rank99": prof["rank99"],
                        "spectral_entropy_rank": prof["spectral_entropy_rank"],
                        "top1_energy_frac": prof["top1_energy_frac"],
                        "top16_energy_frac": prof["top16_energy_frac"],
                        "leading_singular_decay": prof["leading_singular_decay"],
                        "ok": prof["ok"],
                    }
                del pop_grams, key_items, other_items, solved
                # #2115 Rule 3 fix: ALWAYS sample GPU telemetry BEFORE intentional sync+gc+empty_cache flush!
                if monitor is not None and hasattr(monitor, "record_step"):
                    monitor.record_step(f"stage2_geom_c{c_idx}_s{s0}", time.perf_counter() - t_pass)
                if should_flush:
                    do_flush(device)

        grassmann_sites = ["h_post"] + [f"h_in_{li}" for li in range(n_layers)]
        grassmann_pairs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {st: {} for st in grassmann_sites}
        pair_meta: list[tuple[str, str, str]] = []
        ua_list: list[Tensor] = []
        ub_list: list[Tensor] = []
        ra_list: list[Tensor] = []
        rb_list: list[Tensor] = []
        for site in grassmann_sites:
            for i, pa in enumerate(pops):
                ua, ra = trunc_bases[(pa, site)]
                for pb in pops[i + 1 :]:
                    ub, rb = trunc_bases[(pb, site)]
                    pair_meta.append((site, pa, pb))
                    ua_list.append(ua)
                    ub_list.append(ub)
                    ra_list.append(ra)
                    rb_list.append(rb)
                    grassmann_pairs[site].setdefault(f"{pa}__vs__{pb}", {})

        if pair_meta:
            t_gr = time.perf_counter()
            ua_b = torch.stack(ua_list, dim=0)
            ub_b = torch.stack(ub_list, dim=0)
            ra_b = torch.stack(ra_list, dim=0)
            rb_b = torch.stack(rb_list, dim=0)
            for k_val in grassmann_ks:
                b_res = compute_batched_grassmann_angles_f64(ua_b, ub_b, int(k_val), ra_b, rb_b, streams=eigh_streams)
                k_lbl = f"k_{int(k_val)}"
                for p_idx, (site, pa, pb) in enumerate(pair_meta):
                    grassmann_pairs[site][f"{pa}__vs__{pb}"][k_lbl] = {fld: val[p_idx] for fld, val in b_res.items()}
            if monitor is not None and hasattr(monitor, "record_step"):
                monitor.record_step("stage2_grassmann_batched", time.perf_counter() - t_gr)
    finally:
        if should_flush:
            do_flush(device)

    ffn_delta_gpu: dict[str, dict[str, Any]] = {}
    if teacher_student_pair is not None:
        ffn_delta_gpu = compute_pruned_ffn_subspace_energy_gpu_v80(
            teacher_student_pair[0],
            teacher_student_pair[1],
            trunc_bases,
            populations=pops,
            pivot_hidden_drifts=pivot_hidden_drifts,
        )
    return {
        "populations": pops,
        "token_counts": counts,
        "n_layers": n_layers,
        "rank_profiles": rank_profiles,
        "grassmann_overlaps": grassmann_pairs,
        "ffn_delta_subspace_energy": ffn_delta_gpu,
    }


@torch.no_grad()
def collect_layer_geometry_flush_safe_v80(
    decoder: StatefulHybridDecoderV80,
    population_sequences: Mapping[str, Sequence[tuple[Tensor, Tensor]]],
    *,
    grassmann_ks: Sequence[int] = (16, 64, 128),
    device: torch.device,
    dtype: torch.dtype,
    site_batch_size: int = 8,
    prefill_batch_size: int = 6,
    n_eigh_streams: int = 2,
    teacher_student_pair: tuple[nn.Module, nn.Module] | None = None,
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
    monitor: Any = None,
    flush_fn: Callable[[torch.device], None] | None = None,
) -> dict[str, Any]:
    """Host-JSON serializer over ``collect_layer_geometry_flush_safe_gpu_v80``."""
    raw = collect_layer_geometry_flush_safe_gpu_v80(
        decoder,
        population_sequences,
        grassmann_ks=grassmann_ks,
        device=device,
        dtype=dtype,
        site_batch_size=site_batch_size,
        prefill_batch_size=prefill_batch_size,
        n_eigh_streams=n_eigh_streams,
        teacher_student_pair=teacher_student_pair,
        pivot_hidden_drifts=pivot_hidden_drifts,
        monitor=monitor,
        flush_fn=flush_fn,
    )
    counts = {p: int(v.detach().to("cpu").item()) for p, v in raw["token_counts"].items()}
    rank_profiles: dict[str, dict[str, Any]] = {}
    for pop, s_map in raw["rank_profiles"].items():
        rank_profiles[pop] = {
            site: {
                "n_tokens": int(p["n_tokens"].detach().to("cpu").item()),
                "positive_rank": int(p["positive_rank"].detach().to("cpu").item()),
                "rank90": int(p["rank90"].detach().to("cpu").item()),
                "rank95": int(p["rank95"].detach().to("cpu").item()),
                "rank99": int(p["rank99"].detach().to("cpu").item()),
                "spectral_entropy_rank": float(p["spectral_entropy_rank"].detach().to("cpu").item()),
                "top1_energy_frac": float(p["top1_energy_frac"].detach().to("cpu").item()),
                "top16_energy_frac": float(p["top16_energy_frac"].detach().to("cpu").item()),
                "leading_singular_decay": [float(x) for x in p["leading_singular_decay"].detach().to("cpu").tolist()],
                "ok": bool(p["ok"].detach().to("cpu").item()),
            }
            for site, p in s_map.items()
        }
    grassmann_pairs: dict[str, dict[str, Any]] = {}
    for site, pair_map in raw["grassmann_overlaps"].items():
        grassmann_pairs[site] = {}
        for pair_nm, k_map in pair_map.items():
            grassmann_pairs[site][pair_nm] = {}
            for k_nm, ang in k_map.items():
                k_eff = int(ang["k"].detach().to("cpu").item())
                degs = [float(x) for x in ang["angles_deg"].detach().to("cpu").tolist()][:k_eff]
                grassmann_pairs[site][pair_nm][k_nm] = {
                    "effective_rank_k": k_eff,
                    "mean_cos_sq_overlap": float(ang["mean_cos_sq_overlap"].detach().to("cpu").item()),
                    "min_angle_deg": float(ang["min_angle_deg"].detach().to("cpu").item()),
                    "median_angle_deg": float(ang["median_angle_deg"].detach().to("cpu").item()),
                    "max_angle_deg": float(ang["max_angle_deg"].detach().to("cpu").item()),
                    "principal_angles_deg": degs,
                    "ok": bool(ang["ok"].detach().to("cpu").item()),
                }
    return {
        "populations": raw["populations"],
        "token_counts": counts,
        "n_layers": int(raw["n_layers"]),
        "rank_profiles": rank_profiles,
        "grassmann_overlaps": grassmann_pairs,
        "ffn_delta_subspace_energy": serialize_pruned_ffn_energy_v80(raw["ffn_delta_subspace_energy"]),
    }
