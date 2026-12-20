# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Complete pure-device 1-pass/2-pass schedule runner (FakeCUDA auditable across 4 dtypes)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.ooc_streaming.config import CheckpointSemanticsV80, OOCTranspileConfigV80
from chord_v80.ooc_streaming.kernels import (
    _deterministic_topk_merge_device_v80,
    _rms_norm_device_v80,
    moe_expert_tile_forward_device_v80,
    solve_global_ffn_dp_device_v80,
)
from chord_v80.ooc_streaming.layer_ops import (
    _compress_moe_expert_device_v80,
    _compute_obs_distortion_curve_from_salience_v80,
    _ffn_candidate_width_grid,
    _refit_kept_down_proj_device_v80,
    _run_mixer_microbatched_device_v80,
    _scaled_tiled_woodbury_obs_v80,
)
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.vocab_kernels import (
    estimate_diagonal_fisher_jvp_device_v80,
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    fit_terminal_rms_gain_streamed_v80,
    vocab_row_tile_svd_and_compile_v80,
)


def _run_full_schedule_pure_device_v80(
    weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    input_ids: Tensor,
    *,
    cfg: OOCTranspileConfigV80,
    f_tile: int,
    e_tile: int,
    c_v: int,
    microbatch_m: int,
    compute_dtype: torch.dtype,
    doc_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Complete 1-pass / 2-pass transpilation schedule running 100% purely on device (FakeCUDA auditable)."""
    dev = input_ids.device
    bsz, seq_len = input_ids.shape
    n_cal = bsz * seq_len
    d = prof.hidden_dim
    is_moe = prof.num_experts > 0
    has_lm_head = "lm_head.weight" in weights
    lm_key = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"
    width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, cfg.ffn_keep_ratio)
    f_exp_keep = (
        max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * cfg.ffn_keep_ratio)))) if is_moe else 0
    )

    all_ok = torch.ones((), dtype=torch.bool, device=dev)

    flat_ids = input_ids.reshape(-1)
    all_ok = all_ok & (flat_ids >= 0).all() & (flat_ids < prof.vocab_size).all()
    emb_w = weights["model.embed_tokens.weight"]
    h_emb = torch.zeros((n_cal, d), dtype=compute_dtype, device=dev)
    for r0 in range(0, prof.vocab_size, c_v):
        r1 = min(prof.vocab_size, r0 + c_v)
        wt = emb_w[r0:r1].to(compute_dtype)
        in_rng = (flat_ids >= r0) & (flat_ids < r1)
        loc = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
        g = wt.index_select(0, loc)
        h_emb = h_emb + torch.where(in_rng.unsqueeze(-1), g, torch.zeros_like(g))
    h_emb = h_emb.view(bsz, seq_len, d)

    def _lm_iter() -> Iterator[tuple[int, int, Tensor]]:
        lm_w = weights[lm_key]
        for r0 in range(0, prof.vocab_size, c_v):
            r1 = min(prof.vocab_size, r0 + c_v)
            yield (r0, r1, lm_w[r0:r1].to(compute_dtype))

    def _lm_fetch(v0: int, v1: int) -> Tensor:
        return weights[lm_key][v0:v1].to(compute_dtype)

    def _run_mixer(l_i: int, h_in: Tensor) -> Tensor:
        pfx = f"model.layers.{l_i}"
        bq_k = f"{pfx}.self_attn.q_proj.bias"
        bk_k = f"{pfx}.self_attn.k_proj.bias"
        bv_k = f"{pfx}.self_attn.v_proj.bias"
        bq = weights[bq_k].to(compute_dtype) if bq_k in weights else None
        bk = weights[bk_k].to(compute_dtype) if bk_k in weights else None
        bv = weights[bv_k].to(compute_dtype) if bv_k in weights else None
        return _run_mixer_microbatched_device_v80(
            h_in,
            weights[f"{pfx}.input_layernorm.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.q_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.k_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.v_proj.weight"].to(compute_dtype),
            weights[f"{pfx}.self_attn.o_proj.weight"].to(compute_dtype),
            bq,
            bk,
            bv,
            num_heads=prof.num_heads,
            num_kv_heads=prof.num_kv_heads,
            head_dim=prof.head_dim,
            rms_eps=sem.rms_norm_eps,
            rope_theta=sem.rope_theta,
            rope_linear_factor=sem.rope_linear_factor,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
            microbatch_m=microbatch_m,
            doc_ids=doc_ids,
        )

    fisher_diag: Tensor | None = None
    chosen_widths_t = torch.full(
        (prof.num_layers,), f_exp_keep if is_moe else default_keep, dtype=torch.long, device=dev
    )

    if cfg.schedule == "2pass":
        h_t = h_emb
        dist_rows: list[Tensor] = []
        for l_i in range(prof.num_layers):
            h_mid = _run_mixer(l_i, h_t)
            pfx = f"model.layers.{l_i}"
            xm = _rms_norm_device_v80(
                h_mid, weights[f"{pfx}.post_attention_layernorm.weight"].to(compute_dtype), eps=sem.rms_norm_eps
            ).reshape(n_cal, d)
            if is_moe:
                rw = weights[f"{pfx}.mlp.router.weight"].to(compute_dtype)
                etiles = [
                    (
                        e0,
                        min(prof.num_experts, e0 + e_tile),
                        weights[f"{pfx}.mlp.experts.gate_proj.weight"][
                            e0 : min(prof.num_experts, e0 + e_tile)
                        ].to(compute_dtype),
                        weights[f"{pfx}.mlp.experts.up_proj.weight"][
                            e0 : min(prof.num_experts, e0 + e_tile)
                        ].to(compute_dtype),
                        weights[f"{pfx}.mlp.experts.down_proj.weight"][
                            e0 : min(prof.num_experts, e0 + e_tile)
                        ].to(compute_dtype),
                    )
                    for e0 in range(0, prof.num_experts, e_tile)
                ]
                ym, _ = moe_expert_tile_forward_device_v80(xm, rw, etiles, topk=prof.moe_topk, router_tile_e=e_tile)
                h_t = h_mid + ym.view(bsz, seq_len, d)
            else:
                x64 = xm.to(torch.float64)
                y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
                a_tiles: list[Tensor] = []
                nsq_tiles: list[Tensor] = []
                for f0 in range(0, prof.ffn_dim, f_tile):
                    f1 = min(prof.ffn_dim, f0 + f_tile)
                    wg = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype)
                    wu = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype)
                    wd = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                    at = F.silu(x64 @ wg.to(torch.float64).transpose(0, 1)) * (
                        x64 @ wu.to(torch.float64).transpose(0, 1)
                    )
                    wd64 = wd.to(torch.float64)
                    y_acc = y_acc + at @ wd64.transpose(0, 1)
                    a_tiles.append(at)
                    nsq_tiles.append(wd64.pow(2).sum(dim=0))
                obs1, _ = _scaled_tiled_woodbury_obs_v80(
                    a_tiles,
                    y_acc,
                    ridge_mu=cfg.ridge_mu,
                    ridge_rel_floor=cfg.ridge_rel_floor,
                    w_down_norm_sq_tiles=nsq_tiles,
                    compute_w_ridge=False,
                )
                all_ok = all_ok & obs1["ok"]
                sal_all = torch.cat(obs1["salience_tiles"], dim=0)
                dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal_all, width_grid))
                h_t = h_mid + y_acc.to(compute_dtype).view(bsz, seq_len, d)

        h_t_fin = _rms_norm_device_v80(
            h_t, weights["model.norm.weight"].to(compute_dtype), eps=sem.rms_norm_eps
        ).reshape(n_cal, d)
        fisher_diag = estimate_diagonal_fisher_jvp_device_v80(h_t_fin, _lm_iter, seed=cfg.seed)
        if not is_moe:
            chosen_widths_t, _, dp_ok = solve_global_ffn_dp_device_v80(
                torch.stack(dist_rows, dim=0), width_grid, prof.num_layers * default_keep, return_ok=True
            )
            all_ok = all_ok & dp_ok

    h_tea = h_emb
    h_stu = h_emb.clone()
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        h_mid_t = _run_mixer(l_i, h_tea)
        h_mid_s = h_mid_t.clone() if l_i == 0 else _run_mixer(l_i, h_stu)
        pnw = weights[f"{pfx}.post_attention_layernorm.weight"].to(compute_dtype)
        xt = _rms_norm_device_v80(h_mid_t, pnw, eps=sem.rms_norm_eps).reshape(n_cal, d)
        xs = _rms_norm_device_v80(h_mid_s, pnw, eps=sem.rms_norm_eps).reshape(n_cal, d)
        if is_moe:
            rw = weights[f"{pfx}.mlp.router.weight"].to(compute_dtype)
            xt64, xs64, rw64 = xt.to(torch.float64), xs.to(torch.float64), rw.to(torch.float64)
            tv_t = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=dev)
            ti_t = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=dev)
            tv_s = tv_t.clone()
            ti_s = ti_t.clone()
            for e0 in range(0, prof.num_experts, e_tile):
                e1 = min(prof.num_experts, e0 + e_tile)
                idx_t = torch.arange(e0, e1, dtype=torch.long, device=dev).unsqueeze(0).expand(n_cal, -1)
                lt = xt64 @ rw64[e0:e1].transpose(0, 1)
                ls = xs64 @ rw64[e0:e1].transpose(0, 1)
                tv_t, ti_t = _deterministic_topk_merge_device_v80(tv_t, ti_t, lt, idx_t, prof.moe_topk)
                tv_s, ti_s = _deterministic_topk_merge_device_v80(tv_s, ti_s, ls, idx_t, prof.moe_topk)
            tw_t, tw_s = F.softmax(tv_t, dim=-1), F.softmax(tv_s, dim=-1)
            out_t64 = torch.zeros_like(xt64)
            out_s64 = torch.zeros_like(xs64)
            for e0 in range(0, prof.num_experts, e_tile):
                e1 = min(prof.num_experts, e0 + e_tile)
                wg_t = weights[f"{pfx}.mlp.experts.gate_proj.weight"][e0:e1].to(compute_dtype)
                wu_t = weights[f"{pfx}.mlp.experts.up_proj.weight"][e0:e1].to(compute_dtype)
                wd_t = weights[f"{pfx}.mlp.experts.down_proj.weight"][e0:e1].to(compute_dtype)
                for le in range(e1 - e0):
                    eid = e0 + le
                    mt = ti_t == eid
                    ms = ti_s == eid
                    wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                    wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                    yt_c, ys_c, _, _, _, e_ok = _compress_moe_expert_device_v80(
                        xt64,
                        xs64,
                        wt_t,
                        wt_s,
                        mt.any(dim=-1, keepdim=True),
                        ms.any(dim=-1, keepdim=True),
                        wg_t[le],
                        wu_t[le],
                        wd_t[le],
                        f_exp_keep=f_exp_keep,
                        ridge_mu=cfg.ridge_mu,
                        compute_dtype=compute_dtype,
                        fisher_diag=fisher_diag if cfg.schedule == "2pass" else None,
                        ridge_rel_floor=cfg.ridge_rel_floor,
                    )
                    all_ok = all_ok & e_ok
                    out_t64 = out_t64 + yt_c
                    out_s64 = out_s64 + ys_c
            h_tea = h_mid_t + out_t64.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + out_s64.to(compute_dtype).view(bsz, seq_len, d)
        elif cfg.schedule == "1pass" and cfg.ffn_keep_ratio == 1.0:
            xt64, xs64 = xt.to(torch.float64), xs.to(torch.float64)
            y_t64 = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            y_s64 = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wg64 = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype).to(torch.float64)
                wu64 = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype).to(torch.float64)
                wd64 = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype).to(torch.float64)
                act_t = F.silu(xt64 @ wg64.transpose(0, 1)) * (xt64 @ wu64.transpose(0, 1))
                act_s = F.silu(xs64 @ wg64.transpose(0, 1)) * (xs64 @ wu64.transpose(0, 1))
                y_t64 = y_t64 + act_t @ wd64.transpose(0, 1)
                y_s64 = y_s64 + act_s @ wd64.transpose(0, 1)
            h_tea = h_mid_t + y_t64.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + y_s64.to(compute_dtype).view(bsz, seq_len, d)
        else:
            xt64, xs64 = xt.to(torch.float64), xs.to(torch.float64)
            fw_vec = (
                fisher_diag.clamp_min(0.0)
                if (cfg.schedule == "2pass" and fisher_diag is not None)
                else torch.ones((d,), dtype=torch.float64, device=dev)
            )
            y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=dev)
            a_t_tiles: list[Tensor] = []
            a_s_tiles: list[Tensor] = []
            nsq_tiles: list[Tensor] = []
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wg = weights[f"{pfx}.mlp.gate_proj.weight"][f0:f1].to(compute_dtype)
                wu = weights[f"{pfx}.mlp.up_proj.weight"][f0:f1].to(compute_dtype)
                wd = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                att = F.silu(xt64 @ wg.to(torch.float64).transpose(0, 1)) * (
                    xt64 @ wu.to(torch.float64).transpose(0, 1)
                )
                ass = F.silu(xs64 @ wg.to(torch.float64).transpose(0, 1)) * (
                    xs64 @ wu.to(torch.float64).transpose(0, 1)
                )
                wd64 = wd.to(torch.float64)
                y_acc = y_acc + att @ wd64.transpose(0, 1)
                a_t_tiles.append(att)
                a_s_tiles.append(ass)
                nsq_tiles.append((wd64.pow(2) * fw_vec.unsqueeze(1)).sum(dim=0))
            obs_c, _ = _scaled_tiled_woodbury_obs_v80(
                a_t_tiles,
                y_acc,
                ridge_mu=cfg.ridge_mu,
                ridge_rel_floor=cfg.ridge_rel_floor,
                w_down_norm_sq_tiles=nsq_tiles,
                fisher_diag=fisher_diag if cfg.schedule == "2pass" else None,
                compute_w_ridge=False,
            )
            all_ok = all_ok & obs_c["ok"]
            sal_all = torch.cat(obs_c["salience_tiles"], dim=0)
            _, sal_order = torch.sort(sal_all, descending=True, stable=True)
            w_l = chosen_widths_t[l_i]
            keep_rank_mask = torch.arange(prof.ffn_dim, dtype=torch.long, device=dev) < w_l
            a_s_ordered = torch.cat(a_s_tiles, dim=1).index_select(1, sal_order)
            a_s_masked = torch.where(keep_rank_mask.unsqueeze(0), a_s_ordered, torch.zeros_like(a_s_ordered))

            wd_init_ordered = torch.zeros((d, prof.ffn_dim), dtype=compute_dtype, device=dev)
            for f0 in range(0, prof.ffn_dim, f_tile):
                f1 = min(prof.ffn_dim, f0 + f_tile)
                wd_tile = weights[f"{pfx}.mlp.down_proj.weight"][:, f0:f1].to(compute_dtype)
                in_t = (sal_order >= f0) & (sal_order < f1) & keep_rank_mask
                loc = torch.where(in_t, sal_order - f0, torch.zeros_like(sal_order))
                wd_init_ordered = wd_init_ordered + torch.where(
                    in_t.unsqueeze(0), wd_tile.index_select(1, loc), torch.zeros_like(wd_init_ordered)
                )

            y_tgt = (
                (h_mid_t.reshape(n_cal, d).to(torch.float64) + y_acc - h_mid_s.reshape(n_cal, d).to(torch.float64))
                if cfg.schedule == "2pass"
                else y_acc
            )
            wd_k, r_ok = _refit_kept_down_proj_device_v80(
                a_s_masked,
                y_tgt,
                wd_init_ordered,
                ridge_mu=cfg.ridge_mu,
                orig_dtype=compute_dtype,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            wd_k = torch.where(keep_rank_mask.unsqueeze(0), wd_k, torch.zeros_like(wd_k))
            all_ok = all_ok & r_ok
            h_tea = h_mid_t + y_acc.to(compute_dtype).view(bsz, seq_len, d)
            h_stu = h_mid_s + (a_s_masked @ wd_k.to(torch.float64).transpose(0, 1)).to(compute_dtype).view(
                bsz, seq_len, d
            )

    norm_w = weights["model.norm.weight"].to(compute_dtype)
    h_tea_fin = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, d)
    h_stu_pre = h_stu.reshape(n_cal, d)

    stu_logit_fn: Callable[[Tensor, int, int], Tensor] | None = None
    stu_iter_fn: Callable[[], Iterator[tuple[int, int, Tensor]]] | None = None
    if cfg.vocab_tail_rank > 0:
        v_head = min(cfg.vocab_head_size, prof.vocab_size)
        vc = vocab_row_tile_svd_and_compile_v80(
            _lm_iter,
            vocab_size=prof.vocab_size,
            hidden_dim=d,
            head_size=v_head,
            tail_rank=cfg.vocab_tail_rank,
            device=dev,
            orig_dtype=compute_dtype,
            jacobi_sweeps=cfg.jacobi_sweeps,
            on_head_tile=lambda r0, r1, t: None,
            on_tail_u_tile=lambda r0, r1, t: None,
        )
        all_ok = all_ok & vc["eig_ok"]
        v_basis = vc["v_basis"]
        v_basis_f64 = vc["v_basis_f64"]

        def _dep_logit_fn(h_s: Tensor, v0: int, v1: int) -> Tensor:
            wt = _lm_fetch(v0, v1)
            parts: list[Tensor] = []
            if v0 < v_head:
                he = min(v1, v_head)
                parts.append(h_s @ wt[: he - v0].transpose(0, 1))
            if v1 > v_head:
                ts = max(v0, v_head)
                u_tile = (wt[ts - v0 :].to(torch.float64) @ v_basis_f64).to(compute_dtype)
                parts.append((h_s @ v_basis) @ u_tile.transpose(0, 1))
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

        def _dep_iter_fn() -> Iterator[tuple[int, int, Tensor]]:
            for r0, r1, wt in _lm_iter():
                parts: list[Tensor] = []
                if r0 < v_head:
                    he = min(r1, v_head)
                    parts.append(wt[: he - r0])
                if r1 > v_head:
                    ts = max(r0, v_head)
                    u_tile = (wt[ts - r0 :].to(torch.float64) @ v_basis_f64).to(compute_dtype)
                    parts.append(u_tile @ v_basis.transpose(0, 1))
                yield (r0, r1, parts[0] if len(parts) == 1 else torch.cat(parts, dim=0))

        stu_logit_fn = _dep_logit_fn
        stu_iter_fn = _dep_iter_fn

    norm_out = norm_w
    if cfg.fit_terminal_rms_gain:
        norm_out, _, _, _ = fit_terminal_rms_gain_streamed_v80(
            h_tea_fin,
            h_stu_pre,
            norm_w,
            _lm_iter,
            _lm_fetch,
            vocab_size=prof.vocab_size,
            chunk_v=c_v,
            rms_eps=sem.rms_norm_eps,
            student_logit_tile_fn=stu_logit_fn,
            student_vocab_tile_iter_fn=stu_iter_fn,
        )
    h_stu_fin = _rms_norm_device_v80(h_stu_pre, norm_out, eps=sem.rms_norm_eps)
    cert = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (
            h_tea_fin @ _lm_fetch(v0, v1).transpose(0, 1),
            stu_logit_fn(h_stu_fin, v0, v1)
            if stu_logit_fn is not None
            else (h_stu_fin @ _lm_fetch(v0, v1).transpose(0, 1)),
            None,
        ),
        num_tokens=n_cal,
        vocab_size=prof.vocab_size,
        chunk_v=c_v,
        device=dev,
    )
    all_ok = all_ok & cert["all_finite"] & cert["ts_sandwich_ok"]
    return {
        "all_ok": all_ok,
        "kl_ts": cert["kl_ts"],
        "chosen_widths_t": chosen_widths_t,
        "h_tea_fin": h_tea_fin,
        "h_stu_fin": h_stu_fin,
        "norm_out": norm_out,
    }
