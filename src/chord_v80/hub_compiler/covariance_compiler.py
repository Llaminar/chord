# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Covariance-aware vs independent additive compiler & cancellation-ratio diagnostics (§3, Rec #3).

Hardened against B18 (attention-mask pad exclusion + continuation-only rollout KL), B23 (shortlisted
joint calibration KL verification with interaction residual), B24 (honest storage accounting & strictly
saving low-rank mixers), B25 (solver convergence propagation), B26 (vectorized GPU scoring, zero host
syncs), B27 (factorized tile scoring), and B28 (row-gather embedding hook, zero [V,D] copies).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub_compiler.option_builders import (
    BackboneOptionV80,
    VocabOptionV80,
    apply_compressed_embed_hook_v80,
    apply_weight_patches_v80,
    build_ffn_band_pruning_option_v80,
    build_mixer_lowrank_option_v80,
    build_vocab_compression_option_v80,
)
from chord_v80.hub_compiler.triton_fisher_cov import (
    clear_triton_fisher_cov_graph_cache_v80,
    streamed_fisher_covariance_and_masterhub_cert_v80,
)
from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80


def classify_covariance_regime_v80(
    *,
    sum_var: float,
    offdiag_cov: float,
    offdiag_abs_cov: float,
    cancellation_ratio: float,
) -> str:
    """Distinguish genuinely small covariance from opposite-sign cross-term cancellation (§3)."""
    denom = max(sum_var, 1e-30)
    if (offdiag_abs_cov / denom) < 0.05:
        return "genuinely_small_covariance"
    if (abs(offdiag_cov) / denom) < 0.05 and cancellation_ratio < 0.35:
        return "cancelling_opposite_sign_cross_terms"
    if offdiag_cov < 0.0:
        return "net_negative_covariance_cancellation"
    return "net_positive_covariance_amplification"


def _extract_hidden_and_weights(
    forward_hidden_fn: Callable[..., Tensor],
    input_ids: Tensor,
    attention_mask: Tensor | None,
    d_m: int,
    eval_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Static-shape hidden extraction with token weights (ZERO ``aten.nonzero`` compaction, B18/B26)."""
    h_raw = forward_hidden_fn(input_ids, attention_mask) if attention_mask is not None else forward_hidden_fn(input_ids)
    h_flat = h_raw.reshape(-1, d_m).to(torch.float64)
    sel_mask = attention_mask if eval_mask is None else eval_mask
    if sel_mask is None:
        return h_flat, None
    w_tok = (sel_mask.reshape(-1).to(device=h_flat.device) > 0).to(torch.float64)
    return h_flat, w_tok


@torch.no_grad()
def run_covariance_aware_compiler_experiment_v80(
    forward_hidden_fn: Callable[..., Tensor],
    lm_head_w: Tensor,
    *,
    cal_input_ids: Tensor,
    eval_input_ids: Tensor,
    rollout_input_ids: Tensor | None,
    vocab_options: Sequence[VocabOptionV80],
    ffn_options: Sequence[BackboneOptionV80],
    mixer_options: Sequence[BackboneOptionV80],
    cal_attention_mask: Tensor | None = None,
    eval_attention_mask: Tensor | None = None,
    rollout_attention_mask: Tensor | None = None,
    embed_mod: nn.Module | None = None,
    apply_vocab_to_embed: bool = False,
    retained_dense_embed_bytes: int = 0,
    total_budget_bytes: int | None = None,
    shortlist_k: int = 4,
    chunk_v: int = 4096,
    use_triton: bool = True,
    rollout_fn: Callable[..., tuple[Tensor, Tensor, Tensor]] | None = None,
    monitor: Any = None,
) -> dict[str, Any]:
    """Compare Additive vs Covariance-Aware (Gram + joint-verified shortlist) selectors on unseen & rollout eval."""
    if not vocab_options or not ffn_options or not mixer_options:
        raise ValueError("vocab_options, ffn_options, and mixer_options must all be non-empty")

    dev = lm_head_w.device
    v_size, d_m = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    c_v = min(max(1, int(chunk_v)), v_size - 1)
    n_v, n_f, n_m = len(vocab_options), len(ffn_options), len(mixer_options)
    fake_mode = is_fake_mode_active_v80()

    def _tick(label: str, t_start: float) -> float:
        now = time.perf_counter()
        if monitor is not None:
            monitor.record_step(label, now - t_start)
        return now

    t_s = time.perf_counter()
    h_t_cal, w_cal = _extract_hidden_and_weights(forward_hidden_fn, cal_input_ids, cal_attention_mask, d_m)
    m_cal = int(h_t_cal.shape[0])

    dh_ffn_cal: list[Tensor] = []
    for f_opt in ffn_options:
        with apply_weight_patches_v80(f_opt.patch_specs):
            h_fc, _ = _extract_hidden_and_weights(forward_hidden_fn, cal_input_ids, cal_attention_mask, d_m)
            dh_ffn_cal.append(h_fc - h_t_cal)

    dh_mix_cal: list[Tensor] = []
    for m_opt in mixer_options:
        with apply_weight_patches_v80(m_opt.patch_specs):
            h_mc, _ = _extract_hidden_and_weights(forward_hidden_fn, cal_input_ids, cal_attention_mask, d_m)
            dh_mix_cal.append(h_mc - h_t_cal)

    k_all = n_v + n_f + n_m

    def _cal_gram_tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, None]:
        wt = lm_head_w[v0:v1].to(device=dev, dtype=torch.float64)
        zt = h_t_cal @ wt.t()
        comps = [v_opt.score_tile_fn(h_t_cal, v0, v1) - zt for v_opt in vocab_options]
        comps.extend(dh @ wt.t() for dh in dh_ffn_cal)
        comps.extend(dh @ wt.t() for dh in dh_mix_cal)
        return zt, torch.stack(comps, dim=1), None

    cal_cert = streamed_fisher_covariance_and_masterhub_cert_v80(
        _cal_gram_tile_fn, num_tokens=m_cal, num_components=k_all, vocab_size=v_size,
        chunk_v=c_v, device=dev, token_weights=w_cal, use_triton=use_triton, use_cuda_graph=True,
    )
    t_s = _tick("compiler_cal_gram", t_s)
    gram_cal = cal_cert["cov_weighted"]

    feas_triples: list[tuple[int, int, int, int]] = []
    for vi, v_opt in enumerate(vocab_options):
        for fi, f_opt in enumerate(ffn_options):
            for mi, m_opt in enumerate(mixer_options):
                if not (v_opt.solver_converged and f_opt.solver_converged and m_opt.solver_converged):
                    continue
                tot_bytes = int(
                    retained_dense_embed_bytes + v_opt.storage_bytes + f_opt.storage_bytes + m_opt.storage_bytes
                )
                if total_budget_bytes is not None and tot_bytes > int(total_budget_bytes):
                    continue
                feas_triples.append((vi, fi, mi, tot_bytes))
    if not feas_triples:
        raise ValueError("No converged (vocab, ffn, mixer) combination satisfies total_budget_bytes")

    # Pure on-device vectorized triple scoring (zero host-backed tensor factory in FakeCUDA, B26!)
    grid_v = torch.arange(n_v, dtype=torch.long, device=dev)
    grid_f = torch.arange(n_v, n_v + n_f, dtype=torch.long, device=dev)
    grid_m = torch.arange(n_v + n_f, k_all, dtype=torch.long, device=dev)
    gv, gf, gm = torch.meshgrid(grid_v, grid_f, grid_m, indexing="ij")
    gv_f, gf_f, gm_f = gv.reshape(-1), gf.reshape(-1), gm.reshape(-1)
    vv_g, ff_g, mm_g = gram_cal[gv_f, gv_f], gram_cal[gf_f, gf_f], gram_cal[gm_f, gm_f]
    cvf_g, cvm_g, cfm_g = gram_cal[gv_f, gf_f], gram_cal[gv_f, gm_f], gram_cal[gf_f, gm_f]
    score_add_g = vv_g + ff_g + mm_g
    offdiag_g = 2.0 * (cvf_g + cvm_g + cfm_g)
    abs_off_g = 2.0 * (cvf_g.abs() + cvm_g.abs() + cfm_g.abs())
    score_cov_g = (score_add_g + offdiag_g).clamp_min(0.0)
    canc_g = offdiag_g.abs() / abs_off_g.clamp_min(1e-30)
    all_scores_t = torch.stack(
        [score_add_g, score_cov_g, offdiag_g, abs_off_g, canc_g, cvf_g, cvm_g, cfm_g], dim=-1
    )

    def _eval_triple_tensors(
        triple_indices: Sequence[int],
        inputs: Tensor,
        attn_mask: Tensor | None,
        eval_mask: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], int, int]:
        vi, fi, mi = int(triple_indices[0]), int(triple_indices[1]), int(triple_indices[2])
        v_opt, f_opt, m_opt = vocab_options[vi], ffn_options[fi], mixer_options[mi]
        e_hook = embed_mod if apply_vocab_to_embed else None
        h_t, w_eval = _extract_hidden_and_weights(forward_hidden_fn, inputs, attn_mask, d_m, eval_mask)
        m_e = int(h_t.shape[0])
        with apply_weight_patches_v80(f_opt.patch_specs):
            h_f, _ = _extract_hidden_and_weights(forward_hidden_fn, inputs, attn_mask, d_m, eval_mask)
        with apply_weight_patches_v80(m_opt.patch_specs):
            h_m, _ = _extract_hidden_and_weights(forward_hidden_fn, inputs, attn_mask, d_m, eval_mask)
        with apply_compressed_embed_hook_v80(e_hook, v_opt), apply_weight_patches_v80(
            (*f_opt.patch_specs, *m_opt.patch_specs)
        ):
            h_j, _ = _extract_hidden_and_weights(forward_hidden_fn, inputs, attn_mask, d_m, eval_mask)
        dh_f, dh_m = h_f - h_t, h_m - h_t

        def _tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor]:
            wt = lm_head_w[v0:v1].to(device=dev, dtype=torch.float64)
            zt = h_t @ wt.t()
            zj = v_opt.score_tile_fn(h_j, v0, v1)
            a0 = v_opt.score_tile_fn(h_t, v0, v1) - zt
            return zt, torch.stack([a0, dh_f @ wt.t(), dh_m @ wt.t()], dim=1), zj

        ec = streamed_fisher_covariance_and_masterhub_cert_v80(
            _tile_fn, num_tokens=m_e, num_components=3, vocab_size=v_size,
            chunk_v=c_v, device=dev, token_weights=w_eval, use_triton=use_triton, use_cuda_graph=True,
        )
        n_eff = m_e if (w_eval is None or fake_mode) else int(w_eval.sum().item())
        return ec, m_e, n_eff

    if fake_mode:
        # B26: trace BOTH shortlist calibration AND unseen-eval readouts cleanly on-device under FakeCUDA!
        k_sh = max(1, min(int(shortlist_k), len(feas_triples)))
        sh_kls: list[Tensor] = []
        for vi, fi, mi, _ in feas_triples[:k_sh]:
            ec_s, _, _ = _eval_triple_tensors((vi, fi, mi), cal_input_ids, cal_attention_mask)
            sh_kls.append(ec_s["kl_joint_weighted"])
        ec_ev, _, _ = _eval_triple_tensors(feas_triples[0][:3], eval_input_ids, eval_attention_mask)
        return {
            "cal_scores_t": all_scores_t, "gram_cal_t": gram_cal,
            "shortlist_kls_t": torch.stack(sh_kls), "unseen_kl_t": ec_ev["kl_joint_weighted"],
            "sandwich_holds_t": cal_cert["sandwich_holds"] & ec_ev["sandwich_holds"],
        }

    scores_cpu = all_scores_t.tolist()
    combos: list[dict[str, Any]] = []
    for vi, fi, mi, tot_b in feas_triples:
        flat_idx = (vi * n_f + fi) * n_m + mi
        row = scores_cpu[flat_idx]
        combos.append(
            {
                "indices": [vi, fi, mi],
                "names": [vocab_options[vi].name, ffn_options[fi].name, mixer_options[mi].name],
                "total_storage_bytes": tot_b,
                "cal_score_additive": float(row[0]),
                "cal_score_covariance": float(row[1]),
                "cal_offdiag_cov": float(row[2]),
                "cal_offdiag_abs_cov": float(row[3]),
                "cal_cancellation_ratio": float(row[4]),
                "cal_pair_cov": {
                    "vocab_ffn": float(row[5]), "vocab_mixer": float(row[6]), "ffn_mixer": float(row[7])
                },
            }
        )

    winner_add = min(combos, key=lambda c: (c["cal_score_additive"], c["total_storage_bytes"]))
    winner_cov_gram = min(combos, key=lambda c: (c["cal_score_covariance"], c["total_storage_bytes"]))

    def _eval_triple(
        triple_indices: Sequence[int],
        inputs: Tensor,
        attn_mask: Tensor | None,
        eval_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        vi, fi, mi = int(triple_indices[0]), int(triple_indices[1]), int(triple_indices[2])
        v_opt, f_opt, m_opt = vocab_options[vi], ffn_options[fi], mixer_options[mi]
        ec, _, n_eff = _eval_triple_tensors(triple_indices, inputs, attn_mask, eval_mask)
        # Single batched GPU->CPU readout per triple (B26)
        scalars = torch.stack(
            [
                ec["kl_joint_weighted"], ec["sum_var_weighted"], ec["sum_cov_weighted"],
                ec["offdiag_cov_weighted"], ec["offdiag_abs_cov_weighted"], ec["cancellation_ratio"],
                ec["masterhub_lower_weighted"], ec["masterhub_upper_min_weighted"], ec["var_res_tok"].mean(),
            ]
        ).tolist()
        kl_cs = [float(x) for x in ec["kl_comp_weighted"].tolist()]
        kl_j, sum_v, sum_c, off_c, off_abs, c_rat, m_lo, m_hi, res_var = (float(x) for x in scalars)
        sum_kl_c = sum(kl_cs)
        return {
            "names": [v_opt.name, f_opt.name, m_opt.name],
            "num_tokens": n_eff,
            "kl_joint": kl_j,
            "kl_components": {"vocab": kl_cs[0], "ffn": kl_cs[1], "mixer": kl_cs[2]},
            "sum_component_kl": sum_kl_c,
            "relative_nonadditivity_pct": 100.0 * abs(kl_j - sum_kl_c) / max(kl_j, 1e-30),
            "interaction_residual_var_mean": res_var,
            "sum_var": sum_v,
            "sum_cov": sum_c,
            "offdiag_cov": off_c,
            "offdiag_abs_cov": off_abs,
            "cancellation_ratio": c_rat,
            "regime": classify_covariance_regime_v80(
                sum_var=sum_v, offdiag_cov=off_c, offdiag_abs_cov=off_abs, cancellation_ratio=c_rat
            ),
            "cov_matrix_3x3": [[float(x) for x in r] for r in ec["cov_weighted"].tolist()],
            "masterhub_lower": m_lo,
            "masterhub_upper_min": m_hi,
            "sandwich_holds": bool(ec["sandwich_holds"].item()),
        }

    k_short = max(1, min(int(shortlist_k), len(combos)))
    shortlisted = sorted(combos, key=lambda c: (c["cal_score_covariance"], c["total_storage_bytes"]))[:k_short]
    if winner_add not in shortlisted:
        shortlisted.append(winner_add)
    shortlist_evals: list[dict[str, Any]] = []
    for s_idx, cand in enumerate(shortlisted):
        ev_cal = _eval_triple(cand["indices"], cal_input_ids, cal_attention_mask)
        t_s = _tick(f"compiler_shortlist_{s_idx}", t_s)
        shortlist_evals.append(
            {
                **cand,
                "cal_joint_kl": ev_cal["kl_joint"],
                "cal_interaction_var": ev_cal["interaction_residual_var_mean"],
                "cal_sandwich_holds": ev_cal["sandwich_holds"],
            }
        )
    winner_cov = min(shortlist_evals, key=lambda c: (c["cal_joint_kl"], c["total_storage_bytes"]))

    eval_add = _eval_triple(winner_add["indices"], eval_input_ids, eval_attention_mask)
    eval_cov = dict(eval_add) if winner_cov["indices"] == winner_add["indices"] else _eval_triple(
        winner_cov["indices"], eval_input_ids, eval_attention_mask
    )
    t_s = _tick("compiler_unseen_eval", t_s)

    rollout_res: dict[str, Any] | None = None
    if rollout_input_ids is not None:
        if rollout_fn is not None:
            va, fa, ma = winner_add["indices"]
            r_seq_a, r_mask_a, r_cont_a = rollout_fn(
                rollout_input_ids, rollout_attention_mask, vocab_options[va], ffn_options[fa], mixer_options[ma]
            )
            r_add_full = _eval_triple(winner_add["indices"], r_seq_a, r_mask_a)
            r_add_cont = _eval_triple(winner_add["indices"], r_seq_a, r_mask_a, eval_mask=r_cont_a)
            if winner_cov["indices"] == winner_add["indices"]:
                r_cov_full, r_cov_cont = dict(r_add_full), dict(r_add_cont)
            else:
                vc, fc, mc = winner_cov["indices"]
                r_seq_c, r_mask_c, r_cont_c = rollout_fn(
                    rollout_input_ids, rollout_attention_mask, vocab_options[vc], ffn_options[fc], mixer_options[mc]
                )
                r_cov_full = _eval_triple(winner_cov["indices"], r_seq_c, r_mask_c)
                r_cov_cont = _eval_triple(winner_cov["indices"], r_seq_c, r_mask_c, eval_mask=r_cont_c)
            rollout_res = {
                "additive_winner": r_add_full,
                "covariance_winner": r_cov_full,
                "additive_winner_continuation_only": r_add_cont,
                "covariance_winner_continuation_only": r_cov_cont,
                "continuation_causal_shift_aligned": True,
                "covariance_kl_gain": r_add_full["kl_joint"] - r_cov_full["kl_joint"],
                "covariance_continuation_kl_gain": r_add_cont["kl_joint"] - r_cov_cont["kl_joint"],
            }
        else:
            r_add = _eval_triple(winner_add["indices"], rollout_input_ids, rollout_attention_mask)
            r_cov = dict(r_add) if winner_cov["indices"] == winner_add["indices"] else _eval_triple(
                winner_cov["indices"], rollout_input_ids, rollout_attention_mask
            )
            rollout_res = {
                "additive_winner": r_add,
                "covariance_winner": r_cov,
                "covariance_kl_gain": r_add["kl_joint"] - r_cov["kl_joint"],
            }
        _tick("compiler_rollout_eval", t_s)

    clear_triton_fisher_cov_graph_cache_v80()
    rollout_ok = rollout_res is None or (
        bool(rollout_res["additive_winner"]["sandwich_holds"])
        and bool(rollout_res["covariance_winner"]["sandwich_holds"])
        and bool(rollout_res.get("additive_winner_continuation_only", {}).get("sandwich_holds", True))
        and bool(rollout_res.get("covariance_winner_continuation_only", {}).get("sandwich_holds", True))
    )
    all_sandwiches_ok = (
        bool(cal_cert["sandwich_holds"].item())
        and all(bool(s["cal_sandwich_holds"]) for s in shortlist_evals)
        and bool(eval_add["sandwich_holds"])
        and bool(eval_cov["sandwich_holds"])
        and rollout_ok
    )
    return {
        "n_vocab_options": n_v,
        "n_ffn_options": n_f,
        "n_mixer_options": n_m,
        "feasible_combos": len(combos),
        "total_budget_bytes": total_budget_bytes,
        "apply_vocab_to_embed": bool(apply_vocab_to_embed),
        "retained_dense_embed_bytes": int(retained_dense_embed_bytes),
        "selectors_diverged": winner_add["indices"] != winner_cov["indices"],
        "additive_winner": winner_add,
        "covariance_gram_winner": winner_cov_gram,
        "covariance_winner": winner_cov,
        "shortlist_joint_verified": shortlist_evals,
        "unseen_eval": {
            "additive_winner": eval_add,
            "covariance_winner": eval_cov,
            "covariance_kl_gain": eval_add["kl_joint"] - eval_cov["kl_joint"],
        },
        "student_rollout_eval": rollout_res,
        "all_certificates_valid": all_sandwiches_ok,
        "all_combos": combos,
    }


__all__ = [
    "BackboneOptionV80",
    "VocabOptionV80",
    "apply_compressed_embed_hook_v80",
    "apply_weight_patches_v80",
    "build_ffn_band_pruning_option_v80",
    "build_mixer_lowrank_option_v80",
    "build_vocab_compression_option_v80",
    "classify_covariance_regime_v80",
    "run_covariance_aware_compiler_experiment_v80",
]
