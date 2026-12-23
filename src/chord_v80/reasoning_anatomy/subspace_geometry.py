# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 2: Pure-GPU site-streamed (<0.5 GiB) FP64 subspace geometry, Grassmann angles & affine flip attribution."""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch._guards import detect_fake_mode

from chord_v80.numerics.jacobi import jacobi_eigh_f64
from chord_v80.numerics.triton_eigh import can_use_cuda_triton, clear_eigh_graph_cache
from chord_v80.reasoning_anatomy.pivot_diagnostics import (  # noqa: F401
    analyze_gdn_and_attn_at_pivots_gpu_v80,
    analyze_gdn_and_attn_at_pivots_v80,
    compute_pruned_ffn_subspace_energy_gpu_v80,
    compute_pruned_ffn_subspace_energy_v80,
    serialize_pruned_ffn_energy_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80
from chord_v80.reasoning_anatomy.subspace_batch import (
    _pack_dedup_prefill_clusters,
    _solve_grams_concurrent_f64,
    compute_batched_grassmann_angles_f64,
)
from chord_v80.reasoning_anatomy.types import CANONICAL_POPULATIONS_V80, get_vocab_affine_rows_f64_v80


def _is_fake_mode_active() -> bool:
    """Return True iff a PyTorch ``FakeTensorMode`` is currently active on the dispatch stack."""
    return detect_fake_mode() is not None


def _flush_eigh_cuda_pools_v80(device: torch.device) -> None:
    """Self-guarded real-CUDA flush: sync -> clear ``triton_eigh`` graph pools -> GC -> ``empty_cache``."""
    if _is_fake_mode_active():
        return
    is_cuda_live = device.type == "cuda" and torch.cuda.is_available()
    if not is_cuda_live and (device.type != "cpu" or not can_use_cuda_triton(torch.empty((0,), device=device))):
        return
    try:
        if is_cuda_live:
            torch.cuda.synchronize(device)
    finally:
        try:
            clear_eigh_graph_cache()
        finally:
            try:
                gc.collect()
            finally:
                torch.cuda.empty_cache()


@torch.no_grad()
def accumulate_masked_gram_gpu_v80(act: Tensor, mask: Tensor, gram: Tensor) -> Tensor:
    """Pure-GPU zero-``nonzero`` exact FP64 weighted Gram accumulation ``G += sum_i w_i x_i x_i^T`` (Ozaki-II)."""
    d = int(gram.shape[0])
    x64 = act.reshape(-1, d).to(dtype=torch.float64)
    w64 = mask.reshape(-1, 1).to(device=act.device, dtype=torch.float64)
    x_m = torch.where(w64 > 0.0, x64, torch.zeros_like(x64))
    gram.add_((x_m * w64).transpose(0, 1) @ x_m)
    return gram


def _two_sum_f64_v80(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _two_prod_int_f64_v80(a: Tensor, k: float) -> tuple[Tensor, Tensor]:
    p = a * k
    ca = 134217729.0 * a
    ah = ca - (ca - a)
    return p, (ah * k - p) + (a - ah) * k


@torch.no_grad()
def compute_gram_rank_metrics_f64(
    gram: Tensor, *, residual_tol: float = 1e-6, orth_tol: float = 1e-6
) -> dict[str, Tensor]:
    """Pure-GPU FP64 effective rank, positive rank, leading singular decay & orthonormal eigenbasis."""
    if gram.ndim != 2 or int(gram.shape[0]) != int(gram.shape[1]):
        raise ValueError(f"Expected square 2D Gram [d, d], got {tuple(gram.shape)}")
    g64 = gram.detach().to(dtype=torch.float64)
    d = int(g64.shape[0])
    one64 = torch.ones((), device=g64.device, dtype=torch.float64)
    z64 = torch.zeros((), device=g64.device, dtype=torch.float64)
    g_t = g64.transpose(0, 1)
    big_ab = (g64.abs() >= 1e300) | (g_t.abs() >= 1e300)
    same_sgn = (g64 >= 0.0) == (g_t >= 0.0)
    g_sym0 = torch.where(big_ab & same_sgn, 0.5 * g64 + 0.5 * g_t, 0.5 * (g64 + g_t))
    g_max = g_sym0.abs().amax() if d > 0 else z64
    need_sc = (g_max > 1e100) | ((g_max > 0.0) & (g_max < 1e-100))
    _, g_exp_raw = torch.frexp(torch.where(need_sc, g_max, one64))
    g_exp = torch.where(need_sc, g_exp_raw, torch.zeros_like(g_exp_raw))
    g_sc = torch.where(need_sc, torch.ldexp(g_sym0, -g_exp), g_sym0)
    ev_sc, evecs, ok, eig_res, orth_err = jacobi_eigh_f64(g_sc, residual_tol=residual_tol, orth_tol=orth_tol)
    evals, pos_sc = torch.where(need_sc, torch.ldexp(ev_sc, g_exp), ev_sc), ev_sc.clamp_min(0.0)
    lam_sc = pos_sc[0] if d > 0 else z64
    has_e = lam_sc > 0.0
    off_m = ~torch.eye(d, device=g64.device, dtype=torch.bool)
    is_nondiag = (
        torch.where(off_m, g_sc.abs(), z64).amax() > 0.0
        if d > 1
        else torch.zeros((), device=g64.device, dtype=torch.bool)
    )
    l_hi = torch.cumsum(pos_sc, dim=0)
    prev_l = torch.cat([z64.unsqueeze(0), l_hi[:-1]]) if d > 0 else pos_sc
    v_l = l_hi - prev_l
    l_lo = torch.cumsum((prev_l - (l_hi - v_l)) + (pos_sc - v_l), dim=0)
    rev_p = pos_sc.flip(0)
    rh_rev = torch.cumsum(rev_p, dim=0)
    prev_r = torch.cat([z64.unsqueeze(0), rh_rev[:-1]]) if d > 0 else rev_p
    v_r = rh_rev - prev_r
    rl_rev = torch.cumsum((prev_r - (rh_rev - v_r)) + (rev_p - v_r), dim=0)
    r_hi = torch.cat([rh_rev[:-1].flip(0), z64.unsqueeze(0)]) if d > 0 else pos_sc
    r_lo = torch.cat([rl_rev[:-1].flip(0), z64.unsqueeze(0)]) if d > 0 else pos_sc
    l_hi, l_lo = _two_sum_f64_v80(l_hi, l_lo)
    r_hi, r_lo = _two_sum_f64_v80(r_hi, r_lo)
    tot_sc = l_hi[-1] if d > 0 else z64
    probs = torch.where(has_e, pos_sc / torch.where(has_e, tot_sc, one64), torch.zeros_like(pos_sc))
    ev_rel = torch.where(has_e, pos_sc / torch.where(has_e, lam_sc, one64), torch.zeros_like(pos_sc))

    vp = evecs * (ev_sc > 0.0).to(dtype=torch.float64).unsqueeze(0)
    pos_tr_gap = (tot_sc - (vp * (g_sc @ vp)).sum()).abs()
    rk_tol = 100.0 * (pos_tr_gap + tot_sc * 2.220446049250313e-16)

    def _rank_at(pct: int) -> Tensor:
        a_k, b_k = float(100 - pct), float(pct)
        lh, le = _two_prod_int_f64_v80(l_hi, a_k)
        rh, re = _two_prod_int_f64_v80(r_hi, b_k)
        l1, l2 = _two_sum_f64_v80(lh, le + a_k * l_lo)
        r1, r2 = _two_sum_f64_v80(rh, re + b_k * r_lo)
        lt = torch.where(is_nondiag, (r1 - l1) + (r2 - l2) > rk_tol, (l1 < r1) | ((l1 == r1) & (l2 < r2)))
        z_i = torch.zeros_like(tot_sc, dtype=torch.int64)
        return torch.where(has_e, lt.to(dtype=torch.int64).sum() + 1, z_i).clamp(0, d)

    pos_rank = torch.where(
        has_e, (ev_rel > 1e-12).to(dtype=torch.int64).sum(), torch.zeros((), device=g64.device, dtype=torch.int64)
    )
    ent = -torch.where(
        probs > 0.0, probs * torch.log(torch.where(probs > 0.0, probs, one64)), torch.zeros_like(probs)
    ).sum()
    eff_rank = torch.where(has_e, torch.exp(ent), torch.zeros_like(ent))
    k16 = min(16, d)
    lead_sv = torch.where(
        has_e, torch.sqrt(pos_sc[:k16]) / torch.sqrt(torch.where(has_e, lam_sc, one64)), torch.zeros_like(pos_sc[:k16])
    ).clamp(0.0, 1.0)
    return {
        "evals": evals, "evecs": evecs, "positive_rank": pos_rank,
        "rank90": _rank_at(90), "rank95": _rank_at(95), "rank99": _rank_at(99),
        "spectral_entropy_rank": eff_rank,
        "top1_energy_frac": probs[0] if d > 0 else z64,
        "top16_energy_frac": probs[:k16].sum() if d > 0 else z64,
        "leading_singular_decay": lead_sv, "ok": ok, "eig_residual": eig_res, "orth_error": orth_err,
    }


@torch.no_grad()
def compute_grassmann_angles_f64(
    u_a: Tensor, u_b: Tensor, k: int, *, rank_a: int | Tensor | None = None,
    rank_b: int | Tensor | None = None, residual_tol: float = 1e-6, orth_tol: float = 1e-6,
) -> dict[str, Any]:
    """Pure-GPU FP64 rank-safe Grassmannian principal angles ``theta_1..theta_k`` (int or GPU-tensor ranks)."""
    d_a, c_a, d_b, c_b = int(u_a.shape[0]), int(u_a.shape[1]), int(u_b.shape[0]), int(u_b.shape[1])
    if d_a != d_b:
        raise ValueError(f"Subspace ambient dim mismatch: {d_a} != {d_b}")
    if int(k) < 1:
        raise ValueError(f"Requested Grassmann k must be >= 1, got {k}")
    dev = u_a.device

    if isinstance(rank_a, Tensor) or isinstance(rank_b, Tensor):
        k_cap = min(int(k), c_a, c_b)
        if k_cap == 0:
            z0 = torch.zeros((), device=dev, dtype=torch.float64)
            empty = torch.empty((0,), device=dev, dtype=torch.float64)
            return {
                "k": torch.zeros((), device=dev, dtype=torch.int64), "cos_sq": empty, "angles_rad": empty,
                "angles_deg": empty, "mean_cos_sq_overlap": z0, "min_angle_deg": z0, "median_angle_deg": z0,
                "max_angle_deg": z0, "ok": torch.ones((), device=dev, dtype=torch.bool),
                "eig_residual": z0, "orth_error": z0,
            }
        ra_t = (
            torch.full((), c_a, device=dev, dtype=torch.int64)
            if rank_a is None
            else (
                rank_a.to(device=dev, dtype=torch.int64)
                if isinstance(rank_a, Tensor)
                else torch.full((), int(rank_a), device=dev, dtype=torch.int64)
            )
        )
        rb_t = (
            torch.full((), c_b, device=dev, dtype=torch.int64)
            if rank_b is None
            else (
                rank_b.to(device=dev, dtype=torch.int64)
                if isinstance(rank_b, Tensor)
                else torch.full((), int(rank_b), device=dev, dtype=torch.int64)
            )
        )
        k_eff_t = torch.minimum(torch.minimum(ra_t, rb_t), torch.full_like(ra_t, k_cap)).clamp_min(0)
        ar = torch.arange(k_cap, device=dev, dtype=torch.int64)
        mask_k = ar < k_eff_t
        m_f = mask_k.to(dtype=torch.float64)
        qa = u_a[:, :k_cap].to(dtype=torch.float64) * m_f.unsqueeze(0)
        qb = u_b[:, :k_cap].to(device=dev, dtype=torch.float64) * m_f.unsqueeze(0)
        cross = qa.transpose(0, 1) @ qb
        gram = 0.5 * (cross.transpose(0, 1) @ cross + (cross.transpose(0, 1) @ cross).transpose(0, 1))
        ev, _, ok, eig_res, orth_err = jacobi_eigh_f64(gram, residual_tol=residual_tol, orth_tol=orth_tol)
        cos_sq = ev.clamp(0.0, 1.0)
        angles_rad = torch.acos(torch.sqrt(cos_sq).clamp(-1.0, 1.0))
        deg = angles_rad * (180.0 / math.pi)
        has_k = k_eff_t > 0
        denom = k_eff_t.to(dtype=torch.float64).clamp_min(1.0)
        mean_ov = torch.where(has_k, (cos_sq * m_f).sum() / denom, torch.zeros((), device=dev, dtype=torch.float64))
        deg_for_min = torch.where(mask_k, deg, torch.full_like(deg, 180.0))
        deg_for_max = torch.where(mask_k, deg, torch.zeros_like(deg))
        mid_idx = ((k_eff_t - 1).clamp_min(0)) // 2
        med_deg = torch.where(
            has_k, deg.gather(0, mid_idx.reshape(1)).squeeze(0), torch.zeros((), device=dev, dtype=torch.float64)
        )
        return {
            "k": k_eff_t,
            "cos_sq": cos_sq,
            "angles_rad": angles_rad,
            "angles_deg": deg,
            "mean_cos_sq_overlap": mean_ov,
            "min_angle_deg": torch.where(has_k, deg_for_min.amin(), torch.zeros((), device=dev, dtype=torch.float64)),
            "median_angle_deg": med_deg,
            "max_angle_deg": torch.where(has_k, deg_for_max.amax(), torch.zeros((), device=dev, dtype=torch.float64)),
            "ok": ok,
            "eig_residual": eig_res,
            "orth_error": orth_err,
        }

    r_a = c_a if rank_a is None else min(c_a, max(0, int(rank_a)))
    r_b = c_b if rank_b is None else min(c_b, max(0, int(rank_b)))
    k_eff = min(int(k), r_a, r_b)
    if k_eff == 0:
        z0 = torch.zeros((), device=dev, dtype=torch.float64)
        empty = torch.empty((0,), device=dev, dtype=torch.float64)
        return {
            "k": 0,
            "cos_sq": empty,
            "angles_rad": empty,
            "angles_deg": empty,
            "mean_cos_sq_overlap": z0,
            "min_angle_deg": z0,
            "median_angle_deg": z0,
            "max_angle_deg": z0,
            "ok": torch.ones((), device=dev, dtype=torch.bool),
            "eig_residual": z0,
            "orth_error": z0,
        }

    qa = u_a[:, :k_eff].to(dtype=torch.float64)
    qb = u_b[:, :k_eff].to(device=qa.device, dtype=torch.float64)
    cross = qa.transpose(0, 1) @ qb
    gram = 0.5 * (cross.transpose(0, 1) @ cross + (cross.transpose(0, 1) @ cross).transpose(0, 1))
    ev, _, ok, eig_res, orth_err = jacobi_eigh_f64(gram, residual_tol=residual_tol, orth_tol=orth_tol)
    cos_sq = ev.clamp(0.0, 1.0)
    angles_rad = torch.acos(torch.sqrt(cos_sq).clamp(-1.0, 1.0))
    deg = angles_rad * (180.0 / math.pi)
    return {
        "k": k_eff,
        "cos_sq": cos_sq,
        "angles_rad": angles_rad,
        "angles_deg": deg,
        "mean_cos_sq_overlap": cos_sq.mean(),
        "min_angle_deg": deg.amin(),
        "median_angle_deg": deg.median(),
        "max_angle_deg": deg.amax(),
        "ok": ok,
        "eig_residual": eig_res,
        "orth_error": orth_err,
    }


@torch.no_grad()
def decompose_logit_flip_attribution_v80(
    teacher_head: Any,
    student_head: Any,
    h_teacher_post: Tensor,
    h_student_post: Tensor,
    teacher_top1_ids: Tensor,
    teacher_runnerup_ids: Tensor,
) -> dict[str, Tensor]:
    """Pure-GPU exact affine 3-term (+ bias) decomposition of ``Delta gamma(t*)`` (ZERO ``.item()``, 4-tier exact)."""
    ht = h_teacher_post.detach().to(dtype=torch.float64)
    hs = h_student_post.detach().to(device=ht.device, dtype=torch.float64)
    if ht.ndim == 1:
        ht = ht.unsqueeze(0)
        hs = hs.unsqueeze(0)
    t1 = teacher_top1_ids.reshape(-1).to(device=ht.device, dtype=torch.int64)
    t2 = teacher_runnerup_ids.reshape(-1).to(device=ht.device, dtype=torch.int64)

    et1, bt1 = get_vocab_affine_rows_f64_v80(teacher_head, t1)
    et2, bt2 = get_vocab_affine_rows_f64_v80(teacher_head, t2)
    es1, bs1 = get_vocab_affine_rows_f64_v80(student_head, t1)
    es2, bs2 = get_vocab_affine_rows_f64_v80(student_head, t2)

    v_flip = et1 - et2
    v_s = es1 - es2
    dv_flip = v_s - v_flip
    dh = hs - ht
    db_t = bt1 - bt2
    db_s = bs1 - bs2

    gamma_t = (ht * v_flip).sum(dim=-1) + db_t
    gamma_s = (hs * v_s).sum(dim=-1) + db_s
    delta_gamma = gamma_s - gamma_t

    term_backbone = (dh * v_flip).sum(dim=-1)
    term_vocab_lin = (ht * dv_flip).sum(dim=-1)
    term_vocab_bias = db_s - db_t
    term_vocab = term_vocab_lin + term_vocab_bias
    term_cross = (dh * dv_flip).sum(dim=-1)
    recon = term_backbone + term_vocab + term_cross
    max_identity_err = (delta_gamma - recon).abs().amax()

    safe_dg = torch.where(delta_gamma.abs() > 1e-12, delta_gamma, torch.ones_like(delta_gamma))
    has_dg = delta_gamma.abs() > 1e-12
    bb_sh = torch.where(has_dg, term_backbone / safe_dg, torch.zeros_like(safe_dg)).mean()
    vc_sh = torch.where(has_dg, term_vocab / safe_dg, torch.zeros_like(safe_dg)).mean()
    cr_sh = torch.where(has_dg, term_cross / safe_dg, torch.zeros_like(safe_dg)).mean()
    return {
        "gamma_teacher": gamma_t,
        "gamma_student": gamma_s,
        "delta_gamma": delta_gamma,
        "backbone_hidden_drift": term_backbone,
        "vocab_linear_drift": term_vocab_lin,
        "vocab_bias_drift": term_vocab_bias,
        "vocab_readout_drift": term_vocab,
        "second_order_cross": term_cross,
        "mean_backbone_share": bb_sh,
        "mean_vocab_share": vc_sh,
        "mean_cross_share": cr_sh,
        "max_identity_residual": max_identity_err,
    }


@torch.no_grad()
def collect_layer_geometry_gpu_v80(
    decoder: StatefulHybridDecoderV80,
    population_sequences: Mapping[str, Sequence[tuple[Tensor, Tensor]]],
    *,
    grassmann_ks: Sequence[int] = (16, 64, 128),
    device: torch.device,
    dtype: torch.dtype,
    site_batch_size: int = 12,
    prefill_batch_size: int = 8,
    n_eigh_streams: int = 2,
    teacher_student_pair: tuple[nn.Module, nn.Module] | None = None,
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
    monitor: Any = None,
) -> dict[str, Any]:
    """Pure-GPU deduplicated B=8 prefill, multi-stream FP64 Gram eigh & batched Grassmann collector (FakeCUDA pure!)."""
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
        population_sequences, pops, prefill_batch_size=prefill_batch_size, device=device
    )
    real_cuda = can_use_cuda_triton(torch.empty((0,), device=device))
    use_multi_s = int(n_eigh_streams) > 1 and real_cuda
    eigh_streams = [torch.cuda.Stream(device=device) for _ in range(int(n_eigh_streams))] if use_multi_s else []

    if real_cuda:
        torch.cuda.empty_cache()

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
    max_grams_budget = max(1, int(site_batch_size))

    try:
        # Per disjoint population cluster: Teacher {arith,prose,answer} uses 4 sites/pass; FCD & WT2 use 12 sites/pass!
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
                if real_cuda:
                    _flush_eigh_cuda_pools_v80(device)
                if monitor is not None and hasattr(monitor, "record_step"):
                    monitor.record_step(f"stage2_geom_c{c_idx}_s{s0}", time.perf_counter() - t_pass)

        # Pure-GPU batched cross-Grams + multi-stream CUDA-Graph Grassmann angles across ALL (site, pa, pb) pairs
        grassmann_sites = ["h_post"] + [f"h_in_{li}" for li in range(n_layers)]
        grassmann_pairs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {st: {} for st in grassmann_sites}
        pair_meta: list[tuple[str, str, str]] = []
        ua_list: list[Tensor] = []
        ub_list: list[Tensor] = []
        ra_list: list[Tensor] = []
        rb_list: list[Tensor] = []
        for site in grassmann_sites:
            for i, pa in enumerate(pops):
                if (pa, site) not in trunc_bases:
                    continue
                ua, ra = trunc_bases[(pa, site)]
                for pb in pops[i + 1 :]:
                    if (pb, site) not in trunc_bases:
                        continue
                    ub, rb = trunc_bases[(pb, site)]
                    pair_meta.append((site, pa, pb))
                    ua_list.append(ua)
                    ub_list.append(ub)
                    ra_list.append(ra)
                    rb_list.append(rb)
                    grassmann_pairs[site].setdefault(f"{pa}__vs__{pb}", {})

        if pair_meta:
            ua_b = torch.stack(ua_list, dim=0)
            ub_b = torch.stack(ub_list, dim=0)
            ra_b = torch.stack(ra_list, dim=0)
            rb_b = torch.stack(rb_list, dim=0)
            for k_val in grassmann_ks:
                b_res = compute_batched_grassmann_angles_f64(ua_b, ub_b, int(k_val), ra_b, rb_b, streams=eigh_streams)
                k_lbl = f"k_{int(k_val)}"
                for p_idx, (site, pa, pb) in enumerate(pair_meta):
                    grassmann_pairs[site][f"{pa}__vs__{pb}"][k_lbl] = {fld: val[p_idx] for fld, val in b_res.items()}
    finally:
        if real_cuda:
            _flush_eigh_cuda_pools_v80(device)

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
def collect_layer_geometry_v80(
    decoder: StatefulHybridDecoderV80,
    population_sequences: Mapping[str, Sequence[tuple[Tensor, Tensor]]],
    *,
    grassmann_ks: Sequence[int] = (16, 64, 128),
    device: torch.device,
    dtype: torch.dtype,
    site_batch_size: int = 12,
    prefill_batch_size: int = 8,
    n_eigh_streams: int = 2,
    teacher_student_pair: tuple[nn.Module, nn.Module] | None = None,
    pivot_hidden_drifts: Mapping[int, Tensor] | None = None,
    monitor: Any = None,
) -> dict[str, Any]:
    """Host-JSON serializer over ``collect_layer_geometry_gpu_v80``."""
    raw = collect_layer_geometry_gpu_v80(
        decoder, population_sequences, grassmann_ks=grassmann_ks, device=device, dtype=dtype,
        site_batch_size=site_batch_size, prefill_batch_size=prefill_batch_size, n_eigh_streams=n_eigh_streams,
        teacher_student_pair=teacher_student_pair, pivot_hidden_drifts=pivot_hidden_drifts, monitor=monitor,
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
                k_eff = int(ang["k"].detach().to("cpu").item()) if isinstance(ang["k"], Tensor) else int(ang["k"])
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
