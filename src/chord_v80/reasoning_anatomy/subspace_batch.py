# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2 batching accelerators: deduplicated left-padded clusters, multi-stream Gram eigh & batched Grassmann."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.numerics.triton_eigh import can_use_cuda_triton


def _record_stream(t: Tensor, stream: Any) -> None:
    """Register cross-stream tensor lifetime with PyTorch's caching allocator."""
    t.record_stream(stream)


@torch.no_grad()
def _solve_grassmann_grams_concurrent_f64(
    grams: Tensor,
    streams: Sequence[Any],
    *,
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Solve ``[B, k, k]`` symmetric FP64 Grams via qualified CUDA-Graph ``jacobi_eigh_f64`` across ``streams``."""
    bsz = int(grams.shape[0])
    if len(streams) > 1 and bsz > 1 and can_use_cuda_triton(grams) and not torch.cuda.is_current_stream_capturing():
        dev = grams.device
        main_s = torch.cuda.current_stream(dev)
        ready_ev = torch.cuda.Event()
        ready_ev.record(main_s)
        for st in streams:
            st.wait_event(ready_ev)
        ev_l: list[Tensor] = []
        ok_l: list[Tensor] = []
        res_l: list[Tensor] = []
        orth_l: list[Tensor] = []
        try:
            for idx in range(bsz):
                st = streams[idx % len(streams)]
                g_i = grams[idx]
                _record_stream(g_i, st)
                with torch.cuda.stream(st):
                    ev_i, _, ok_i, res_i, orth_i = jacobi_eigh_f64(
                        g_i, residual_tol=residual_tol, orth_tol=orth_tol
                    )
                for out_t in (ev_i, ok_i, res_i, orth_i):
                    _record_stream(out_t, main_s)
                ev_l.append(ev_i)
                ok_l.append(ok_i)
                res_l.append(res_i)
                orth_l.append(orth_i)
        finally:
            for st in streams:
                done_ev = torch.cuda.Event()
                done_ev.record(st)
                main_s.wait_event(done_ev)
        return torch.stack(ev_l, dim=0), torch.stack(ok_l, dim=0), torch.stack(res_l, dim=0), torch.stack(orth_l, dim=0)

    ev_s: list[Tensor] = []
    ok_s: list[Tensor] = []
    res_s: list[Tensor] = []
    orth_s: list[Tensor] = []
    for idx in range(bsz):
        ev_i, _, ok_i, res_i, orth_i = jacobi_eigh_f64(grams[idx], residual_tol=residual_tol, orth_tol=orth_tol)
        ev_s.append(ev_i)
        ok_s.append(ok_i)
        res_s.append(res_i)
        orth_s.append(orth_i)
    return torch.stack(ev_s, dim=0), torch.stack(ok_s, dim=0), torch.stack(res_s, dim=0), torch.stack(orth_s, dim=0)


@torch.no_grad()
def compute_batched_grassmann_angles_f64(
    u_a_batch: Tensor,
    u_b_batch: Tensor,
    k: int,
    rank_a_batch: Tensor,
    rank_b_batch: Tensor,
    *,
    streams: Sequence[Any] = (),
    residual_tol: float = 1e-6,
    orth_tol: float = 1e-6,
) -> dict[str, Tensor]:
    """Pure-GPU batched ``bmm`` cross-Grams + multi-stream CUDA-Graph ``jacobi_eigh_f64`` Grassmann angles."""
    if int(k) < 1:
        raise ValueError(f"Requested Grassmann k must be >= 1, got {k}")
    bsz, _, c_a = u_a_batch.shape
    c_b = int(u_b_batch.shape[2])
    dev = u_a_batch.device
    k_cap = min(int(k), int(c_a), c_b)
    if k_cap == 0:
        z_b = torch.zeros((bsz,), device=dev, dtype=torch.float64)
        empty_b = torch.empty((bsz, 0), device=dev, dtype=torch.float64)
        return {
            "k": torch.zeros((bsz,), device=dev, dtype=torch.int64),
            "cos_sq": empty_b,
            "angles_rad": empty_b,
            "angles_deg": empty_b,
            "mean_cos_sq_overlap": z_b,
            "min_angle_deg": z_b,
            "median_angle_deg": z_b,
            "max_angle_deg": z_b,
            "ok": torch.ones((bsz,), device=dev, dtype=torch.bool),
            "eig_residual": z_b,
            "orth_error": z_b,
        }
    ra_t = rank_a_batch.to(device=dev, dtype=torch.int64)
    rb_t = rank_b_batch.to(device=dev, dtype=torch.int64)
    k_eff_t = torch.minimum(torch.minimum(ra_t, rb_t), torch.full_like(ra_t, k_cap)).clamp_min(0)
    ar = torch.arange(k_cap, device=dev, dtype=torch.int64).unsqueeze(0)
    mask_k = ar < k_eff_t.unsqueeze(1)
    m_f = mask_k.to(dtype=torch.float64)
    qa = u_a_batch[:, :, :k_cap].to(dtype=torch.float64) * m_f.unsqueeze(1)
    qb = u_b_batch[:, :, :k_cap].to(device=dev, dtype=torch.float64) * m_f.unsqueeze(1)
    cross = torch.bmm(qa.transpose(1, 2), qb)
    grams_raw = torch.bmm(cross.transpose(1, 2), cross)
    grams = 0.5 * (grams_raw + grams_raw.transpose(1, 2))
    ev, ok, eig_res, orth_err = _solve_grassmann_grams_concurrent_f64(
        grams, streams, residual_tol=residual_tol, orth_tol=orth_tol
    )
    cos_sq = ev.clamp(0.0, 1.0)
    angles_rad = torch.acos(torch.sqrt(cos_sq).clamp(-1.0, 1.0))
    deg = angles_rad * (180.0 / math.pi)
    has_k = k_eff_t > 0
    denom = k_eff_t.to(dtype=torch.float64).clamp_min(1.0)
    z_b = torch.zeros((bsz,), device=dev, dtype=torch.float64)
    mean_ov = torch.where(has_k, (cos_sq * m_f).sum(dim=1) / denom, z_b)
    deg_for_min = torch.where(mask_k, deg, torch.full_like(deg, 180.0))
    deg_for_max = torch.where(mask_k, deg, torch.zeros_like(deg))
    mid_idx = ((k_eff_t - 1).clamp_min(0)) // 2
    med_deg = torch.where(has_k, deg.gather(1, mid_idx.unsqueeze(1)).squeeze(1), z_b)
    return {
        "k": k_eff_t,
        "cos_sq": cos_sq,
        "angles_rad": angles_rad,
        "angles_deg": deg,
        "mean_cos_sq_overlap": mean_ov,
        "min_angle_deg": torch.where(has_k, deg_for_min.amin(dim=1), z_b),
        "median_angle_deg": med_deg,
        "max_angle_deg": torch.where(has_k, deg_for_max.amax(dim=1), z_b),
        "ok": ok,
        "eig_residual": eig_res,
        "orth_error": orth_err,
    }


def _pack_dedup_prefill_clusters(
    population_sequences: Mapping[str, Sequence[tuple[Tensor, Tensor]]],
    pops: Sequence[str],
    *,
    prefill_batch_size: int,
    device: torch.device,
) -> list[tuple[tuple[str, ...], list[tuple[Tensor, Tensor | None, dict[str, Tensor]]]]]:
    """Deduplicate shared sequence tensors into population-disjoint clusters preserving exact mask multiplicity."""
    seq_records: dict[tuple[int, int], tuple[Tensor, dict[str, Tensor]]] = {}
    for pop in pops:
        for seq_ids, sel_mask in population_sequences[pop]:
            for r in range(int(seq_ids.shape[0])):
                key = (id(seq_ids), r)
                s_row = seq_ids[r]
                w_row = sel_mask[r].to(dtype=torch.int64)
                if key not in seq_records:
                    seq_records[key] = (s_row, {pop: w_row})
                else:
                    prev_w = seq_records[key][1].get(pop)
                    seq_records[key][1][pop] = w_row if prev_w is None else (prev_w + w_row)

    # Disjoint-set union over populations sharing at least one sequence tensor so each cluster owns disjoint pops
    parent = {p: p for p in pops}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, pm_map in seq_records.values():
        p_keys = list(pm_map.keys())
        root0 = _find(p_keys[0])
        for pk in p_keys[1:]:
            parent[_find(pk)] = root0

    clusters_pops: dict[str, list[str]] = {}
    for p in pops:
        clusters_pops.setdefault(_find(p), []).append(p)
    clusters_items: dict[str, list[tuple[Tensor, dict[str, Tensor]]]] = {rt: [] for rt in clusters_pops}
    for s_row, pm_map in seq_records.values():
        rt = _find(next(iter(pm_map.keys())))
        clusters_items[rt].append((s_row, pm_map))

    p_bsz = max(1, int(prefill_batch_size))
    packed: list[tuple[tuple[str, ...], list[tuple[Tensor, Tensor | None, dict[str, Tensor]]]]] = []
    for rt, c_pop_list in clusters_pops.items():
        c_pops = tuple(c_pop_list)
        items_sorted = sorted(clusters_items[rt], key=lambda x: int(x[0].shape[0]))
        batches: list[tuple[Tensor, Tensor | None, dict[str, Tensor]]] = []
        for b0 in range(0, len(items_sorted), p_bsz):
            chunk = items_sorted[b0 : b0 + p_bsz]
            cur_b = len(chunk)
            l_max = max(int(s.shape[0]) for s, _ in chunk)
            same_len = all(int(s.shape[0]) == l_max for s, _ in chunk)
            b_ids = torch.zeros((cur_b, l_max), device=device, dtype=torch.int64)
            b_attn = None if same_len else torch.zeros((cur_b, l_max), device=device, dtype=torch.bool)
            active_pops = [p for p in c_pops if any(p in pm for _, pm in chunk)]
            b_pms = {p: torch.zeros((cur_b, l_max), device=device, dtype=torch.int64) for p in active_pops}
            for bi, (s_row, pm_map) in enumerate(chunk):
                li = int(s_row.shape[0])
                pad = l_max - li
                b_ids[bi, pad:] = s_row.to(device=device, dtype=torch.int64)
                if b_attn is not None:
                    b_attn[bi, pad:].fill_(True)
                for p in active_pops:
                    w_r = pm_map.get(p)
                    if w_r is not None:
                        b_pms[p][bi, pad:] = w_r.to(device=device, dtype=torch.int64)
            batches.append((b_ids, b_attn, b_pms))
        packed.append((c_pops, batches))
    return packed


@torch.no_grad()
def _solve_grams_concurrent_f64(
    items: Sequence[tuple[str, str, Tensor, Tensor]],
    streams: Sequence[Any],
    solver_fn: Callable[[Tensor], dict[str, Tensor]],
) -> list[tuple[str, str, dict[str, Tensor]]]:
    """Solve ``[d, d]`` FP64 Grams concurrently across ``streams`` with exception-safe join & ``record_stream``."""
    if not items:
        return []
    if len(streams) > 1 and can_use_cuda_triton(items[0][2]) and not torch.cuda.is_current_stream_capturing():
        dev = items[0][2].device
        main_s = torch.cuda.current_stream(dev)
        ready_ev = torch.cuda.Event()
        ready_ev.record(main_s)
        for st in streams:
            st.wait_event(ready_ev)
        results: list[tuple[str, str, dict[str, Tensor]]] = []
        try:
            for idx, (pop, site, g_mat, denom_t) in enumerate(items):
                st = streams[idx % len(streams)]
                _record_stream(g_mat, st)
                _record_stream(denom_t, st)
                with torch.cuda.stream(st):
                    prof = solver_fn(g_mat / denom_t)
                for val in prof.values():
                    _record_stream(val, main_s)
                results.append((pop, site, prof))
        finally:
            for st in streams:
                done_ev = torch.cuda.Event()
                done_ev.record(st)
                main_s.wait_event(done_ev)
        return results
    return [(pop, site, solver_fn(g_mat / denom_t)) for pop, site, g_mat, denom_t in items]
