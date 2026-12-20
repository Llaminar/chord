# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 0 & Stage A: Source eligibility, streamed spectral census, local-vs-drift & monotone DP."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_eigh_f64, top_k_eigh_f64
from chord_v80.skill_discovery.stats_pure import exact_mcnemar_test_pure_v80


@torch.no_grad()
def decompose_local_vs_drift_response_v80(
    f_base_on_hb: Tensor,
    f_coder_on_hb: Tensor,
    f_coder_on_hc: Tensor,
    *,
    f_base_on_hc: Tensor | None = None,
    row_mask: Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, Tensor]:
    """Exact pure-device FP64 masked decomposition of ``F^C(H_C) - F^B(H_B) = D_local + D_drift``."""
    if f_base_on_hb.shape != f_coder_on_hb.shape or f_base_on_hb.shape != f_coder_on_hc.shape:
        raise ValueError(
            f"Shape mismatch: {tuple(f_base_on_hb.shape)}, {tuple(f_coder_on_hb.shape)}, {tuple(f_coder_on_hc.shape)}"
        )
    if f_base_on_hb.device != f_coder_on_hb.device or f_base_on_hb.device != f_coder_on_hc.device:
        raise ValueError("All branch response tensors must reside on the same device")

    fb_hb = f_base_on_hb.to(torch.float64)
    fc_hb = f_coder_on_hb.to(torch.float64)
    fc_hc = f_coder_on_hc.to(torch.float64)

    d_local = fc_hb - fb_hb
    d_drift = fc_hc - fc_hb
    d_total = fc_hc - fb_hb

    if row_mask is not None:
        m = (row_mask.to(device=fb_hb.device, dtype=torch.float64) > 0.0).to(torch.float64)
        while m.ndim < d_local.ndim:
            m = m.unsqueeze(-1)
        d_local_m, d_drift_m, d_total_m = d_local * m, d_drift * m, d_total * m
    else:
        m = None
        d_local_m, d_drift_m, d_total_m = d_local, d_drift, d_total

    local_sq = (d_local_m * d_local_m).sum()
    drift_sq = (d_drift_m * d_drift_m).sum()
    total_sq = (d_total_m * d_total_m).sum()
    cross = (d_local_m * d_drift_m).sum()
    recon_sq = local_sq + drift_sq + 2.0 * cross
    id_err = (total_sq - recon_sq).abs() / (total_sq + float(eps))

    out: dict[str, Tensor] = {
        "d_local": d_local,
        "d_drift": d_drift,
        "d_total": d_total,
        "local_norm_sq": local_sq,
        "drift_norm_sq": drift_sq,
        "total_norm_sq": total_sq,
        "cross_term": cross,
        "identity_err": id_err,
    }
    if f_base_on_hc is not None:
        if f_base_on_hc.shape != f_base_on_hb.shape:
            raise ValueError(f"f_base_on_hc shape {tuple(f_base_on_hc.shape)} != {tuple(f_base_on_hb.shape)}")
        d_local_hc = fc_hc - f_base_on_hc.to(torch.float64)
        diff_ref = (d_local - d_local_hc) * m if m is not None else (d_local - d_local_hc)
        ref_diff_sq = (diff_ref * diff_ref).sum()
        ref_den = torch.where(local_sq > 0.0, local_sq, torch.ones_like(local_sq))
        out["d_local_on_hc"] = d_local_hc
        out["ref_sensitivity_rel_sq"] = torch.where(local_sq > 0.0, ref_diff_sq / ref_den, torch.zeros_like(local_sq))
    return out


@torch.no_grad()
def _streamed_gram_and_norms_f64(
    w_base: Tensor,
    w_coder: Tensor,
    *,
    tile_rows: int = 4096,
) -> tuple[Tensor, Tensor, Tensor]:
    """Streamed tile Gram ``dW^T dW`` (or ``dW dW^T``) + exact Frobenius norms without huge FP64 copies."""
    m_dim, n_dim = int(w_base.shape[0]), int(w_base.shape[1])
    dev = w_base.device
    frob_sq = torch.zeros((), dtype=torch.float64, device=dev)
    base_sq = torch.zeros((), dtype=torch.float64, device=dev)

    if m_dim >= n_dim:
        gram = torch.zeros((n_dim, n_dim), dtype=torch.float64, device=dev)
        step = max(1, int(tile_rows))
        for start in range(0, m_dim, step):
            end = min(m_dim, start + step)
            wb_t = w_base[start:end].to(torch.float64)
            dw_t = w_coder[start:end].to(torch.float64) - wb_t
            frob_sq = frob_sq + (dw_t * dw_t).sum()
            base_sq = base_sq + (wb_t * wb_t).sum()
            gram = gram + dw_t.transpose(0, 1) @ dw_t
        return gram, frob_sq, base_sq

    gram = torch.zeros((m_dim, m_dim), dtype=torch.float64, device=dev)
    step = max(1, int(tile_rows))
    for start in range(0, n_dim, step):
        end = min(n_dim, start + step)
        wb_t = w_base[:, start:end].to(torch.float64)
        dw_t = w_coder[:, start:end].to(torch.float64) - wb_t
        frob_sq = frob_sq + (dw_t * dw_t).sum()
        base_sq = base_sq + (wb_t * wb_t).sum()
        gram = gram + dw_t @ dw_t.transpose(0, 1)
    return gram, frob_sq, base_sq


@torch.no_grad()
def compute_matrix_spectrum_metrics_v80(
    w_base: Tensor,
    w_coder: Tensor,
    *,
    max_gram_dim: int = 2048,
    tile_rows: int = 4096,
) -> dict[str, Tensor]:
    """Pure-device streamed FP64 spectral census of ``Delta_W = W_coder - W_base`` with honest censoring.

    Streams tall/wide matrices in ``tile_rows`` tiles (preventing multi-GiB FP64 embedding copies).
    When ``min(m, n) > max_gram_dim`` and top-``max_gram_dim`` energy is below 90%/95%, explicitly
    marks ``rank90_censored``/``rank95_censored`` with sentinel ``-1`` and reports exact lower/upper
    bounds on spectral-entropy effective rank rather than silently clamping to ``max_gram_dim``.
    """
    if w_base.ndim != 2 or w_coder.ndim != 2 or w_base.shape != w_coder.shape:
        raise ValueError(f"Expected matching 2D matrices, got {tuple(w_base.shape)} vs {tuple(w_coder.shape)}")
    if w_base.device != w_coder.device:
        raise ValueError(f"Device mismatch: {w_base.device} vs {w_coder.device}")
    if max_gram_dim < 1:
        raise ValueError(f"max_gram_dim must be >= 1, got {max_gram_dim}")

    m_dim, n_dim = int(w_base.shape[0]), int(w_base.shape[1])
    min_dim = min(m_dim, n_dim)
    gram, frob_sq, base_sq = _streamed_gram_and_norms_f64(w_base, w_coder, tile_rows=tile_rows)

    frob = torch.sqrt(frob_sq.clamp_min(0.0))
    base_frob = torch.sqrt(base_sq.clamp_min(0.0))
    safe_base = torch.where(base_frob > 0.0, base_frob, torch.ones_like(base_frob))
    rel_disp = torch.where(base_frob > 0.0, frob / safe_base, torch.zeros_like(frob))

    truncated = min_dim > int(max_gram_dim)
    if not truncated:
        evals, _evecs, eig_ok, _, _ = jacobi_eigh_f64(gram)
        s_sq_desc = evals.clamp_min(0.0)
    else:
        evals, _evecs, eig_ok, _, _ = top_k_eigh_f64(gram, int(max_gram_dim))
        s_sq_desc = evals.clamp_min(0.0)

    spec_norm = torch.sqrt(s_sq_desc[0].clamp_min(0.0))
    tot_e = frob_sq if truncated else s_sq_desc.sum()
    safe_e = torch.where(tot_e > 0.0, tot_e, torch.ones_like(tot_e))
    probs = (s_sq_desc / safe_e).clamp(0.0, 1.0)
    captured_frac = probs.sum().clamp(0.0, 1.0)
    cum = torch.cumsum(probs, dim=0)

    k_len = int(s_sq_desc.numel())
    raw_r90 = ((cum < 0.90).sum(dtype=torch.int64) + 1).clamp_max(k_len)
    raw_r95 = ((cum < 0.95).sum(dtype=torch.int64) + 1).clamp_max(k_len)
    r90_cens = (tot_e > 0.0) & (captured_frac < 0.90 - 1e-12)
    r95_cens = (tot_e > 0.0) & (captured_frac < 0.95 - 1e-12)
    neg_one = torch.full_like(raw_r90, -1)
    rank90 = torch.where(tot_e <= 0.0, torch.zeros_like(raw_r90), torch.where(r90_cens, neg_one, raw_r90))
    rank95 = torch.where(tot_e <= 0.0, torch.zeros_like(raw_r95), torch.where(r95_cens, neg_one, raw_r95))

    p_safe = probs.clamp_min(1e-300)
    ent_top = -(torch.where(probs > 0.0, probs * torch.log(p_safe), torch.zeros_like(probs))).sum()
    rem_p = (1.0 - captured_frac).clamp_min(0.0)
    rem_modes = max(1, min_dim - k_len)
    has_rem = (tot_e > 0.0) & (rem_p > 1e-15)
    ent_tail_lb = torch.where(has_rem, -rem_p * torch.log(rem_p.clamp_min(1e-300)), torch.zeros_like(rem_p))
    ent_tail_ub = torch.where(
        has_rem, -rem_p * torch.log((rem_p / float(rem_modes)).clamp_min(1e-300)), torch.zeros_like(rem_p)
    )
    eff_rank_lb = torch.where(tot_e > 0.0, torch.exp((ent_top + ent_tail_lb).clamp_min(0.0)), torch.zeros_like(ent_top))
    eff_rank_ub = torch.where(tot_e > 0.0, torch.exp((ent_top + ent_tail_ub).clamp_min(0.0)), torch.zeros_like(ent_top))

    return {
        "frob_norm": frob,
        "spectral_norm": spec_norm,
        "rel_displacement": rel_disp,
        "captured_energy_frac": captured_frac,
        "spectrum_truncated": w_base.new_full((), bool(truncated), dtype=torch.bool),
        "rank90": rank90,
        "rank95": rank95,
        "rank90_censored": r90_cens,
        "rank95_censored": r95_cens,
        "effective_rank": eff_rank_lb,
        "effective_rank_lb": eff_rank_lb,
        "effective_rank_ub": eff_rank_ub,
        "eig_ok": eig_ok,
    }


@torch.no_grad()
def compute_module_displacement_census_v80(
    base_state: Mapping[str, Tensor],
    coder_state: Mapping[str, Tensor],
    *,
    tied_vocab: bool = True,
    model_tied_vocab: bool = False,
    max_gram_dim: int = 2048,
    tile_rows: int = 4096,
) -> dict[str, Any]:
    """Fail-closed per-module parameter census verifying matching inventories, aliases & eig_ok."""
    base_keys = set(base_state.keys())
    coder_keys = set(coder_state.keys())
    if base_keys != coder_keys:
        missing = sorted(base_keys - coder_keys)[:5]
        extra = sorted(coder_keys - base_keys)[:5]
        raise ValueError(f"Base/Coder parameter inventory mismatch: missing={missing}, extra={extra}")

    modules: dict[str, dict[str, Any]] = {}
    counted_base_ptrs: set[int] = set()
    counted_coder_ptrs: set[int] = set()
    actual_tied_dedup_count = 0
    category_sq: dict[str, float] = {"attn": 0.0, "ffn": 0.0, "embed": 0.0, "norm": 0.0, "other": 0.0}
    all_eig_ok = True

    for name in sorted(base_keys):
        wb = base_state[name]
        wc = coder_state[name]
        if wb.shape != wc.shape:
            raise ValueError(f"Parameter {name!r} shape mismatch: {tuple(wb.shape)} != {tuple(wc.shape)}")
        b_ptr = int(wb.data_ptr())
        c_ptr = int(wc.data_ptr())
        if tied_vocab and ("lm_head" in name or "embed_tokens" in name):
            b_seen = b_ptr in counted_base_ptrs
            c_seen = c_ptr in counted_coder_ptrs
            if b_seen != c_seen:
                raise ValueError(f"Tied vocab alias mismatch on {name!r}: base_tied={b_seen} vs coder_tied={c_seen}")
            if b_seen and c_seen:
                actual_tied_dedup_count += 1
                continue
        counted_base_ptrs.add(b_ptr)
        counted_coder_ptrs.add(c_ptr)

        lname = name.lower()
        if any(k in lname for k in ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "in_proj")):
            cat = "attn"
        elif any(k in lname for k in ("gate_proj", "up_proj", "down_proj", "mlp")):
            cat = "ffn"
        elif "embed" in lname or "lm_head" in lname:
            cat = "embed"
        elif "norm" in lname:
            cat = "norm"
        else:
            cat = "other"

        if wb.ndim == 2:
            met = compute_matrix_spectrum_metrics_v80(wb, wc, max_gram_dim=max_gram_dim, tile_rows=tile_rows)
            eig_ok = bool(met["eig_ok"].item())
            all_eig_ok = all_eig_ok and eig_ok
            frob = float(met["frob_norm"].item())
            category_sq[cat] += frob * frob
            modules[name] = {
                "category": cat,
                "shape": list(wb.shape),
                "frob_norm": frob,
                "spectral_norm": float(met["spectral_norm"].item()),
                "rel_displacement": float(met["rel_displacement"].item()),
                "captured_energy_frac": float(met["captured_energy_frac"].item()),
                "spectrum_truncated": bool(met["spectrum_truncated"].item()),
                "rank90": int(met["rank90"].item()),
                "rank95": int(met["rank95"].item()),
                "rank90_censored": bool(met["rank90_censored"].item()),
                "rank95_censored": bool(met["rank95_censored"].item()),
                "effective_rank_lb": float(met["effective_rank_lb"].item()),
                "effective_rank_ub": float(met["effective_rank_ub"].item()),
                "eig_ok": eig_ok,
            }
        else:
            dw = wc.to(torch.float64) - wb.to(torch.float64)
            frob = float(torch.sqrt((dw * dw).sum().clamp_min(0.0)).item())
            base_n = float(torch.sqrt((wb.to(torch.float64) ** 2).sum().clamp_min(0.0)).item())
            category_sq[cat] += frob * frob
            modules[name] = {
                "category": cat,
                "shape": list(wb.shape),
                "frob_norm": frob,
                "rel_displacement": (frob / base_n) if base_n > 0.0 else 0.0,
            }

    total_sq = sum(category_sq.values())
    cat_fracs = {k: (v / total_sq if total_sq > 0.0 else 0.0) for k, v in category_sq.items()}
    return {
        "n_modules": len(modules),
        "model_tied_vocab": bool(model_tied_vocab),
        "tied_vocab_deduplicated": (actual_tied_dedup_count > 0) or bool(model_tied_vocab),
        "actual_tied_dedup_count": int(actual_tied_dedup_count),
        "all_eig_ok": bool(all_eig_ok),
        "total_displacement_frob": math.sqrt(max(0.0, total_sq)),
        "total_displacement_frob_sq": float(total_sq),
        "category_energy_frac": cat_fracs,
        "modules": modules,
    }


def compute_pathway_interaction_v80(
    score_base: float,
    score_mixer: float,
    score_ffn: float,
    score_both: float,
) -> dict[str, float]:
    """Exact additive-vs-synergistic pathway interaction ``I_{mix,ffn} = S_{M+F} - S_M - S_F + S_0``."""
    s0, sm, sf, smf = float(score_base), float(score_mixer), float(score_ffn), float(score_both)
    return {
        "score_base": s0,
        "score_mixer": sm,
        "score_ffn": sf,
        "score_both": smf,
        "delta_mixer": sm - s0,
        "delta_ffn": sf - s0,
        "delta_both": smf - s0,
        "pathway_interaction": smf - sm - sf + s0,
    }


def compute_monotone_layer_map_v80(n_donor_layers: int, n_recip_layers: int) -> list[list[int]]:
    """Fixed full-depth monotone donor->recipient layer mapping.

    When ``n_donor_layers >= n_recip_layers``, partitions ``0..n_donor-1`` disjointly so every
    donor layer appears exactly once. When ``n_donor_layers < n_recip_layers``, shallower donor
    indices intentionally repeat monotonically so every recipient bucket is non-empty (N04).
    """
    if n_donor_layers < 1 or n_recip_layers < 1:
        raise ValueError(f"Layer counts must be >= 1, got donor={n_donor_layers}, recip={n_recip_layers}")
    groups: list[list[int]] = []
    for j in range(1, n_recip_layers + 1):
        lo = (n_donor_layers * (j - 1)) // n_recip_layers
        hi = (n_donor_layers * j) // n_recip_layers
        if hi <= lo:
            groups.append([min(n_donor_layers - 1, lo)])
        else:
            groups.append(list(range(lo, hi)))
    return groups


@torch.no_grad()
def match_layers_monotone_dp_tensor_v80(
    similarity_matrix: Tensor,
    *,
    max_displacement: int = 3,
) -> Tensor:
    """Pure-device FakeCUDA-pure monotone DP layer matcher returning 1D ``int64`` tensor ``[n_recip]``."""
    if similarity_matrix.ndim != 2:
        raise ValueError(f"similarity_matrix must be 2D [n_recip, n_donor], got {tuple(similarity_matrix.shape)}")
    n_recip, n_donor = int(similarity_matrix.shape[0]), int(similarity_matrix.shape[1])
    if n_recip < 1 or n_donor < 1:
        raise ValueError("similarity_matrix dimensions must be >= 1")
    if max_displacement < 0:
        raise ValueError(f"max_displacement must be >= 0, got {max_displacement}")

    sim = similarity_matrix.to(torch.float64)
    dev = sim.device
    neg_inf = sim.new_full((), float("-inf"))
    cols = torch.arange(n_donor, dtype=torch.int64, device=dev)
    dp_rows: list[Tensor] = []
    parent_rows: list[Tensor] = []

    for j in range(n_recip):
        anchor = int(round((j * (n_donor - 1)) / max(1, n_recip - 1))) if n_recip > 1 else 0
        lo = max(0, anchor - int(max_displacement))
        hi = min(n_donor - 1, anchor + int(max_displacement))
        in_win = (cols >= lo) & (cols <= hi)
        if j == 0:
            row0 = torch.where(in_win & torch.isfinite(sim[0]), sim[0], neg_inf)
            dp_rows.append(row0)
            parent_rows.append(torch.zeros((n_donor,), dtype=torch.int64, device=dev))
            continue
        prev = dp_rows[j - 1]
        pref_vals, pref_idx = torch.cummax(prev, dim=0)
        cand = torch.where(in_win & torch.isfinite(pref_vals) & torch.isfinite(sim[j]), pref_vals + sim[j], neg_inf)
        has_any = torch.isfinite(cand).any()
        prev_safe = torch.where(torch.isfinite(prev), prev, neg_inf)
        fb_parent = torch.argmax(prev_safe).expand(n_donor)
        fb_row = torch.where(in_win & torch.isfinite(sim[j]), sim[j], neg_inf)
        dp_rows.append(torch.where(has_any, cand, fb_row))
        parent_rows.append(torch.where(has_any, pref_idx, fb_parent))

    parent_mat = torch.stack(parent_rows, dim=0)
    last_row = torch.where(torch.isfinite(dp_rows[n_recip - 1]), dp_rows[n_recip - 1], neg_inf)
    cur = torch.argmax(last_row)
    rev_path: list[Tensor] = [cur]
    for j in range(n_recip - 1, 0, -1):
        cur = parent_mat[j].index_select(0, cur.view(1)).squeeze(0).clamp_min(0)
        rev_path.append(cur)
    rev_path.reverse()
    return torch.stack(rev_path, dim=0)


def match_layers_monotone_dp_v80(
    similarity_matrix: Tensor,
    *,
    max_displacement: int = 3,
) -> list[int]:
    """Host metadata wrapper returning monotone DP layer path as ``list[int]``."""
    path_t = match_layers_monotone_dp_tensor_v80(similarity_matrix, max_displacement=max_displacement)
    return [int(x) for x in path_t.tolist()]


def evaluate_source_eligibility_v80(
    *,
    base_outcomes: Sequence[bool | int],
    coder_outcomes: Sequence[bool | int],
    base_code_nll_per_byte: float,
    coder_code_nll_per_byte: float,
    base_prose_nll_per_byte: float,
    coder_prose_nll_per_byte: float,
    min_pass_gain: int = 1,
    alpha_p: float = 0.05,
    scored_code_tokens: int = 0,
    scored_code_bytes: int = 0,
    scored_prose_tokens: int = 0,
    scored_prose_bytes: int = 0,
) -> dict[str, Any]:
    """Stage 0 eligibility distinguishing statistically supported vs exploratory specialization."""
    if len(base_outcomes) != len(coder_outcomes) or len(base_outcomes) == 0:
        raise ValueError("base_outcomes and coder_outcomes must be non-empty and equal length")
    mcn = exact_mcnemar_test_pure_v80(coder_outcomes, base_outcomes)
    n_base = sum(1 for x in base_outcomes if bool(x))
    n_coder = sum(1 for x in coder_outcomes if bool(x))
    delta_pass = n_coder - n_base
    delta_code_nll = float(coder_code_nll_per_byte) - float(base_code_nll_per_byte)
    delta_prose_nll = float(coder_prose_nll_per_byte) - float(base_prose_nll_per_byte)
    stat_ok = (
        (delta_pass >= int(min_pass_gain))
        and (float(mcn["exact_p_greater"]) <= float(alpha_p))
        and (delta_code_nll < 0.0)
    )
    exploratory_ok = (delta_pass >= int(min_pass_gain)) and (delta_code_nll < 0.0) and (not stat_ok)
    if stat_ok:
        status = "statistically_established"
    elif exploratory_ok:
        status = "exploratory_only"
    else:
        status = "source_specialization_unestablished"
    return {
        "source_specialization_established": bool(stat_ok),
        "exploratory_positive_signal": bool(exploratory_ok),
        "status": status,
        "num_tasks": len(base_outcomes),
        "base_passed": int(n_base),
        "coder_passed": int(n_coder),
        "delta_passed": int(delta_pass),
        "mcnemar": mcn,
        "base_code_nll_per_byte": float(base_code_nll_per_byte),
        "coder_code_nll_per_byte": float(coder_code_nll_per_byte),
        "delta_code_nll_per_byte": delta_code_nll,
        "base_prose_nll_per_byte": float(base_prose_nll_per_byte),
        "coder_prose_nll_per_byte": float(coder_prose_nll_per_byte),
        "delta_prose_nll_per_byte": delta_prose_nll,
        "scored_code_tokens": int(scored_code_tokens),
        "scored_code_bytes": int(scored_code_bytes),
        "scored_prose_tokens": int(scored_prose_tokens),
        "scored_prose_bytes": int(scored_prose_bytes),
    }


def make_causal_response_controls_v80(
    response: Tensor,
    *,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Generate norm-matched shuffled and sign-reversed response controls on-device."""
    if response.ndim < 2:
        raise ValueError(f"response must have ndim >= 2, got {tuple(response.shape)}")
    from torch._subclasses.fake_tensor import FakeTensor

    gen: torch.Generator | None = None
    if not isinstance(response, FakeTensor):
        gen = torch.Generator(device=response.device)
        gen.manual_seed(int(seed))
    n_rows = int(response.shape[0])
    perm = torch.randperm(n_rows, generator=gen, device=response.device)
    return response.index_select(0, perm), -response
