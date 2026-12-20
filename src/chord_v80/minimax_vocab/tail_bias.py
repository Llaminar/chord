# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Tail-only marginal bias calibration gated on worst-domain KL with exception-atomic rollback."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from chord_v80.minimax_vocab.config import MinimaxVocabConfigV80, _check_int, _effective_vocab_chunk
from chord_v80.minimax_vocab.dp_hedge import _normalize_domain_weights_f64
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


@torch.no_grad()
def fit_tail_marginal_bias_minimax_v80(
    vocab: StratifiedMultiSubspaceVocabV80,
    teacher_weight: torch.Tensor,
    domain_hidden_batches: Sequence[Sequence[torch.Tensor]],
    cfg: MinimaxVocabConfigV80,
    *,
    teacher_bias: torch.Tensor | None = None,
    domain_weights: torch.Tensor | None = None,
    gate_on_worst_domain: bool = True,
) -> dict[str, torch.Tensor]:
    """Exact tail-only marginal bias calibration in ``< V`` tiles with centered normalization and atomic rollback."""
    dev = vocab.cluster_id.device
    v_size = vocab.vocab_size
    d_cnt = len(domain_hidden_batches)
    if d_cnt < 1:
        raise ValueError("domain_hidden_batches must be non-empty")
    eff_v = _effective_vocab_chunk(cfg.vocab_chunk_size, v_size)
    eff_m = _check_int(cfg.context_chunk_size, "context_chunk_size", min_val=1)
    eps = float(cfg.tail_bias_prior_eps)
    clip_v = float(cfg.tail_bias_clip)

    w_dom, w_dom_ok = _normalize_domain_weights_f64(domain_weights, d_cnt, dev)
    live_route_ok = vocab.verify_live_routing_bijective_device()

    teacher_norm_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _measure_domain_marginals_and_kl(
        *, compute_marginals: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_mix = torch.zeros((v_size,), device=dev, dtype=torch.float64)
        q_mix = torch.zeros((v_size,), device=dev, dtype=torch.float64)
        dom_kl = torch.zeros((d_cnt,), device=dev, dtype=torch.float64)
        ok_m = live_route_ok & w_dom_ok
        for d_idx in range(d_cnt):
            p_d = torch.zeros((v_size,), device=dev, dtype=torch.float64) if compute_marginals else None
            q_d = torch.zeros((v_size,), device=dev, dtype=torch.float64) if compute_marginals else None
            kl_d = torch.zeros((), device=dev, dtype=torch.float64)
            n_d = 0
            for b_idx, h_batch in enumerate(domain_hidden_batches[d_idx]):
                m_tot = int(h_batch.shape[0])
                n_d += m_tot
                for c0 in range(0, m_tot, eff_m):
                    c1 = min(c0 + eff_m, m_tot)
                    h_c = h_batch[c0:c1].to(device=dev)
                    h64 = h_c.to(dtype=torch.float64)
                    ok_m = ok_m & torch.isfinite(h64).all()
                    cache_key = (d_idx, b_idx, c0)
                    need_t_p1 = cache_key not in teacher_norm_cache
                    zt_max = torch.full((c1 - c0,), -torch.inf, device=dev, dtype=torch.float64)
                    zt_sum = torch.zeros((c1 - c0,), device=dev, dtype=torch.float64)
                    zs_max = zt_max.clone()
                    zs_sum = zt_sum.clone()
                    for ids_tile, s_tile in vocab.iter_output_logit_tiles(
                        h_c, vocab_chunk_size=eff_v, compute_dtype=torch.float64
                    ):
                        ok_m = ok_m & torch.isfinite(s_tile).all()
                        s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))
                        sm = s_safe.amax(dim=-1)
                        nm_s = torch.maximum(zs_max, sm)
                        os_s = torch.where(
                            torch.isfinite(zs_max),
                            torch.exp((zs_max - nm_s).clamp_max(0.0)),
                            torch.zeros_like(zs_max),
                        )
                        zs_sum = zs_sum * os_s + torch.exp(s_safe - nm_s.unsqueeze(-1)).sum(dim=-1)
                        zs_max = nm_s

                        if need_t_p1:
                            w_tile = teacher_weight.index_select(0, ids_tile).to(device=dev, dtype=torch.float64)
                            t_tile = h64 @ w_tile.transpose(0, 1)
                            if teacher_bias is not None:
                                t_tile = t_tile + teacher_bias.index_select(0, ids_tile).to(
                                    device=dev, dtype=torch.float64
                                ).unsqueeze(0)
                            ok_m = ok_m & torch.isfinite(t_tile).all()
                            t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                            tm = t_safe.amax(dim=-1)
                            nm_t = torch.maximum(zt_max, tm)
                            os_t = torch.where(
                                torch.isfinite(zt_max),
                                torch.exp((zt_max - nm_t).clamp_max(0.0)),
                                torch.zeros_like(zt_max),
                            )
                            zt_sum = zt_sum * os_t + torch.exp(t_safe - nm_t.unsqueeze(-1)).sum(dim=-1)
                            zt_max = nm_t

                    if need_t_p1:
                        lse_t = torch.log(zt_sum.clamp_min(1e-300))
                        teacher_norm_cache[cache_key] = (zt_max, lse_t)
                    else:
                        zt_max, lse_t = teacher_norm_cache[cache_key]
                    lse_s = torch.log(zs_sum.clamp_min(1e-300))
                    for ids_tile, s_tile in vocab.iter_output_logit_tiles(
                        h_c, vocab_chunk_size=eff_v, compute_dtype=torch.float64
                    ):
                        t_tile = (
                            h64
                            @ teacher_weight.index_select(0, ids_tile).to(device=dev, dtype=torch.float64).transpose(
                                0, 1
                            )
                        )
                        if teacher_bias is not None:
                            t_tile = t_tile + teacher_bias.index_select(0, ids_tile).to(
                                device=dev, dtype=torch.float64
                            ).unsqueeze(0)
                        t_safe = torch.where(torch.isfinite(t_tile), t_tile, torch.zeros_like(t_tile))
                        s_safe = torch.where(torch.isfinite(s_tile), s_tile, torch.zeros_like(s_tile))
                        lp = (t_safe - zt_max.unsqueeze(-1)) - lse_t.unsqueeze(-1)
                        lq = (s_safe - zs_max.unsqueeze(-1)) - lse_s.unsqueeze(-1)
                        p = torch.exp(lp)
                        q = torch.exp(lq)
                        if p_d is not None and q_d is not None:
                            p_d.scatter_add_(0, ids_tile, p.sum(dim=0))
                            q_d.scatter_add_(0, ids_tile, q.sum(dim=0))
                        x = lq - lp
                        small = x.abs() <= 16.0
                        breg = torch.where(small, p * (torch.expm1(x.clamp(-16.0, 16.0)) - x), p * (lp - lq) - p + q)
                        kl_d = kl_d + breg.sum()
                        ok_m = ok_m & torch.isfinite(breg).all()
            if n_d == 0:
                ok_m = ok_m & torch.zeros((), device=dev, dtype=torch.bool)
            denom = float(max(1, n_d))
            if p_d is not None and q_d is not None:
                p_mix = p_mix + w_dom[d_idx] * (p_d / denom)
                q_mix = q_mix + w_dom[d_idx] * (q_d / denom)
            dom_kl[d_idx] = kl_d / denom
        return p_mix, q_mix, dom_kl, ok_m & torch.isfinite(dom_kl).all()

    p_mix, q_mix, pre_dom_kl, ok_pre = _measure_domain_marginals_and_kl(compute_marginals=True)
    if not vocab.plan.tail_bias:
        return {
            "accepted": torch.zeros((), device=dev, dtype=torch.bool),
            "pre_domain_kl": pre_dom_kl,
            "post_domain_kl": pre_dom_kl,
            "ok": ok_pre,
        }

    is_h = vocab.is_head
    p_h = torch.where(is_h, p_mix, torch.zeros_like(p_mix)).sum()
    q_h = torch.where(is_h, q_mix, torch.zeros_like(q_mix)).sum()
    log_head_ratio = torch.log((p_h + eps) / (q_h + eps))
    delta_b_full = (torch.log((p_mix + eps) / (q_mix + eps)) - log_head_ratio).clamp(-clip_v, clip_v)
    delta_b_full = torch.where(is_h, torch.zeros_like(delta_b_full), delta_b_full)

    backups = [vocab.tail_bias[c].detach().clone() for c in range(vocab.n_clusters)]

    def _restore_all_backups_best_effort() -> Exception | None:
        first_restore_err: Exception | None = None
        failed_clusters: list[int] = []
        for c_r in range(vocab.n_clusters):
            t_cr = vocab.plan.tail_sizes[c_r]
            if t_cr > 0 and int(vocab.tail_bias[c_r].numel()) == t_cr:
                try:
                    vocab.tail_bias[c_r].copy_(backups[c_r])
                except Exception as exc:
                    if first_restore_err is None:
                        first_restore_err = exc
                    failed_clusters.append(c_r)
        for c_r in failed_clusters:
            try:
                vocab.tail_bias[c_r].copy_(backups[c_r])
            except Exception:
                pass
        return first_restore_err

    candidates_b: list[torch.Tensor] = []
    cand_fin = torch.ones((), device=dev, dtype=torch.bool)
    eval_exc: Exception | None = None
    try:
        for c in range(vocab.n_clusters):
            t_c = vocab.plan.tail_sizes[c]
            if t_c > 0 and int(vocab.tail_bias[c].numel()) == t_c:
                t_ids = vocab.get_tail_ids(c)
                cand_b = (
                    (backups[c].to(dtype=torch.float64) + delta_b_full.index_select(0, t_ids))
                    .clamp(-clip_v, clip_v)
                    .to(dtype=vocab.deploy_dtype)
                )
                cand_fin = cand_fin & torch.isfinite(cand_b).all()
                candidates_b.append(cand_b)
                vocab.tail_bias[c].copy_(torch.where(torch.isfinite(cand_b), cand_b, backups[c]))
            else:
                candidates_b.append(backups[c])

        _, _, post_dom_kl, ok_post = _measure_domain_marginals_and_kl(compute_marginals=False)
    except Exception as exc:
        eval_exc = exc
        raise
    finally:
        restore_err = _restore_all_backups_best_effort()
        if eval_exc is None and restore_err is not None:
            raise restore_err

    pre_worst = pre_dom_kl.amax()
    post_worst = post_dom_kl.amax()
    ok_all = ok_pre & ok_post & cand_fin & torch.isfinite(delta_b_full).all()
    accept = ok_all & (
        (post_worst <= pre_worst) if gate_on_worst_domain else torch.ones((), device=dev, dtype=torch.bool)
    )
    try:
        for c in range(vocab.n_clusters):
            t_c = vocab.plan.tail_sizes[c]
            if t_c > 0 and int(vocab.tail_bias[c].numel()) == t_c:
                vocab.tail_bias[c].copy_(torch.where(accept, candidates_b[c], backups[c]))
    except Exception:
        _restore_all_backups_best_effort()
        raise

    final_dom_kl = torch.where(accept, post_dom_kl, pre_dom_kl)
    return {
        "accepted": accept,
        "pre_domain_kl": pre_dom_kl,
        "post_domain_kl": final_dom_kl,
        "ok": ok_all,
    }
