# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Independent dense FP64 checkpoint evaluator, monolithic reference transpiler, and HF dir resolver."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.ooc_streaming.config import (
    CheckpointSemanticsV80,
    OOCTranspileConfigV80,
    _validate_input_ids_v80,
)
from chord_v80.ooc_streaming.kernels import (
    _deterministic_topk_merge_device_v80,
    _device_spd_cholesky_solve_f64,
    _rms_norm_device_v80,
    _sym_eig_jacobi_device_f64,
    solve_global_ffn_dp_device_v80,
)
from chord_v80.ooc_streaming.layer_ops import (
    _compress_moe_expert_device_v80,
    _compute_obs_distortion_curve_from_salience_v80,
    _effective_ridge_mu_device_v80,
    _ffn_candidate_width_grid,
    _refit_kept_down_proj_device_v80,
    _run_mixer_microbatched_device_v80,
)
from chord_v80.ooc_streaming.ledger import _validate_str
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.vocab_kernels import fit_terminal_rms_gain_streamed_v80


def evaluate_compiled_checkpoint_dense_fp64_v80(
    compiled_weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    input_ids: Tensor,
    *,
    device: torch.device,
    doc_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Independent dense FP64 forward pass on a reloaded compiled checkpoint."""
    bsz, seq_len = input_ids.shape
    n_tok = bsz * seq_len
    w = {k: v.to(device=device, dtype=torch.float64) for k, v in compiled_weights.items()}
    ids = input_ids.to(device=device, dtype=torch.long)
    doc = doc_ids.to(device=device, dtype=torch.long) if doc_ids is not None else None
    is_moe = prof.num_experts > 0

    def _rms(x: Tensor, nw: Tensor) -> Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(sem.rms_norm_eps))
        return x * inv * nw

    h = F.embedding(ids, w["model.embed_tokens.weight"])
    pos = torch.arange(seq_len, dtype=torch.float64, device=device) / float(sem.rope_linear_factor)
    half = prof.head_dim // 2
    hd_idx = torch.arange(0, prof.head_dim, 2, dtype=torch.float64, device=device) / float(prof.head_dim)
    inv_f = 1.0 / (float(sem.rope_theta) ** hd_idx)
    freqs = pos.unsqueeze(-1) * inv_f.unsqueeze(0)
    cos = torch.cos(freqs).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).view(1, 1, seq_len, half)

    def _rot(t: Tensor) -> Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)

    q_pos = torch.arange(seq_len, device=device).view(1, 1, seq_len, 1)
    k_pos = torch.arange(seq_len, device=device).view(1, 1, 1, seq_len)
    causal = k_pos <= q_pos
    if doc is not None:
        causal = causal & (doc.view(bsz, 1, seq_len, 1) == doc.view(bsz, 1, 1, seq_len))

    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        xn = _rms(h, w[f"{pfx}.input_layernorm.weight"])
        q = (
            F.linear(xn, w[f"{pfx}.self_attn.q_proj.weight"], w.get(f"{pfx}.self_attn.q_proj.bias"))
            .view(bsz, seq_len, prof.num_heads, prof.head_dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(xn, w[f"{pfx}.self_attn.k_proj.weight"], w.get(f"{pfx}.self_attn.k_proj.bias"))
            .view(bsz, seq_len, prof.num_kv_heads, prof.head_dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(xn, w[f"{pfx}.self_attn.v_proj.weight"], w.get(f"{pfx}.self_attn.v_proj.bias"))
            .view(bsz, seq_len, prof.num_kv_heads, prof.head_dim)
            .transpose(1, 2)
        )
        q, k = _rot(q), _rot(k)
        rep = prof.num_heads // prof.num_kv_heads
        if rep > 1:
            k = (
                k.unsqueeze(2)
                .expand(bsz, prof.num_kv_heads, rep, seq_len, prof.head_dim)
                .reshape(bsz, prof.num_heads, seq_len, prof.head_dim)
            )
            v = (
                v.unsqueeze(2)
                .expand(bsz, prof.num_kv_heads, rep, seq_len, prof.head_dim)
                .reshape(bsz, prof.num_heads, seq_len, prof.head_dim)
            )
        sc = (q @ k.transpose(-1, -2)) / math.sqrt(float(prof.head_dim))
        sc = sc.masked_fill(~causal, -float("inf"))
        p = F.softmax(sc, dim=-1)
        a = (p @ v).transpose(1, 2).contiguous().view(bsz, seq_len, prof.num_heads * prof.head_dim)
        h_mid = h + F.linear(a, w[f"{pfx}.self_attn.o_proj.weight"])

        xm = _rms(h_mid, w[f"{pfx}.post_attention_layernorm.weight"]).reshape(n_tok, prof.hidden_dim)
        if is_moe:
            logits_r = xm @ w[f"{pfx}.mlp.router.weight"].transpose(0, 1)
            idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_tok, -1)
            empty_v = torch.full((n_tok, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
            empty_i = torch.full((n_tok, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
            tv, ti = _deterministic_topk_merge_device_v80(empty_v, empty_i, logits_r, idx_all, prof.moe_topk)
            tw = F.softmax(tv, dim=-1)
            wg = w[f"{pfx}.mlp.experts.gate_proj.weight"]
            wu = w[f"{pfx}.mlp.experts.up_proj.weight"]
            wd = w[f"{pfx}.mlp.experts.down_proj.weight"]
            ym = torch.zeros_like(xm)
            for eid in range(prof.num_experts):
                wt = torch.where(ti == eid, tw, torch.zeros_like(tw)).sum(dim=-1, keepdim=True)
                ym = ym + wt * (
                    (F.silu(xm @ wg[eid].transpose(0, 1)) * (xm @ wu[eid].transpose(0, 1))) @ wd[eid].transpose(0, 1)
                )
            h = h_mid + ym.view(bsz, seq_len, prof.hidden_dim)
        else:
            act = F.silu(xm @ w[f"{pfx}.mlp.gate_proj.weight"].transpose(0, 1)) * (
                xm @ w[f"{pfx}.mlp.up_proj.weight"].transpose(0, 1)
            )
            h = h_mid + (act @ w[f"{pfx}.mlp.down_proj.weight"].transpose(0, 1)).view(bsz, seq_len, prof.hidden_dim)

    h_fin = _rms(h, w["model.norm.weight"]).reshape(n_tok, prof.hidden_dim)
    if "chord_lm_head.u_tail" in w or "chord_lm_head.w_head" in w:
        parts: list[Tensor] = []
        if "chord_lm_head.w_head" in w:
            parts.append(h_fin @ w["chord_lm_head.w_head"].transpose(0, 1))
        if "chord_lm_head.u_tail" in w:
            parts.append((h_fin @ w["chord_lm_head.v_basis"]) @ w["chord_lm_head.u_tail"].transpose(0, 1))
        logits = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    else:
        lm_k = "lm_head.weight" if "lm_head.weight" in w else "model.embed_tokens.weight"
        logits = h_fin @ w[lm_k].transpose(0, 1)
    return h_fin, logits


def monolithic_incore_transpile_reference_v80(
    weights: Mapping[str, Tensor],
    prof: ModelProfileV80,
    input_ids: Tensor,
    *,
    cfg: OOCTranspileConfigV80,
    device: torch.device,
    compute_dtype: torch.dtype,
    doc_ids: Tensor | None = None,
    sem: CheckpointSemanticsV80 | None = None,
) -> tuple[dict[str, Tensor], Tensor, Tensor, list[int]]:
    """Infinite-VRAM monolithic in-core GPU reference transpiler."""
    cfg.validate()
    eff_sem = sem or CheckpointSemanticsV80(
        model_type="qwen2",
        rms_norm_eps=cfg.rms_eps if cfg.rms_eps is not None else 1e-6,
        rope_theta=cfg.rope_theta if cfg.rope_theta is not None else 1_000_000.0,
        rope_linear_factor=1.0,
        tie_word_embeddings=("lm_head.weight" not in weights),
        attention_bias_expected=False,
    )
    w = {k: v.to(device=device, dtype=compute_dtype) for k, v in weights.items()}
    ids_clean = _validate_input_ids_v80(input_ids, prof.vocab_size).to(device=device)
    bsz, seq_len = ids_clean.shape
    n_cal = bsz * seq_len
    doc_dev = doc_ids.to(device=device) if doc_ids is not None else None
    is_moe = prof.num_experts > 0
    width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, cfg.ffn_keep_ratio)
    f_exp_keep = (
        max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * cfg.ffn_keep_ratio)))) if is_moe else 0
    )
    has_lm_head = "lm_head.weight" in w
    lm_key = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"

    def _run_mixer(l_i: int, h_in: Tensor) -> Tensor:
        pfx = f"model.layers.{l_i}"
        return _run_mixer_microbatched_device_v80(
            h_in,
            w[f"{pfx}.input_layernorm.weight"],
            w[f"{pfx}.self_attn.q_proj.weight"],
            w[f"{pfx}.self_attn.k_proj.weight"],
            w[f"{pfx}.self_attn.v_proj.weight"],
            w[f"{pfx}.self_attn.o_proj.weight"],
            w.get(f"{pfx}.self_attn.q_proj.bias"),
            w.get(f"{pfx}.self_attn.k_proj.bias"),
            w.get(f"{pfx}.self_attn.v_proj.bias"),
            num_heads=prof.num_heads,
            num_kv_heads=prof.num_kv_heads,
            head_dim=prof.head_dim,
            rms_eps=eff_sem.rms_norm_eps,
            rope_theta=eff_sem.rope_theta,
            rope_linear_factor=eff_sem.rope_linear_factor,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
            microbatch_m=n_cal,
            doc_ids=doc_dev,
        )

    def _monolithic_obs_salience(a64: Tensor, wd64: Tensor, fisher_w: Tensor | None) -> Tensor:
        f_d = a64.shape[1]
        d_o = wd64.shape[0]
        mu_eff = _effective_ridge_mu_device_v80(
            [a64], ridge_mu=cfg.ridge_mu, ridge_rel_floor=cfg.ridge_rel_floor
        )
        g = a64.transpose(0, 1) @ a64 + mu_eff * torch.eye(f_d, dtype=torch.float64, device=device)
        g_inv, _ = _device_spd_cholesky_solve_f64(g, torch.eye(f_d, dtype=torch.float64, device=device))
        h_inv_diag = torch.diagonal(g_inv).clamp_min(1e-30)
        fw = (
            fisher_w.to(torch.float64).clamp_min(0.0)
            if fisher_w is not None
            else torch.ones((d_o,), dtype=torch.float64, device=device)
        )
        return (wd64.pow(2) * fw.unsqueeze(1)).sum(dim=0) / h_inv_diag

    h_emb = F.embedding(ids_clean, w["model.embed_tokens.weight"])
    compiled: dict[str, Tensor] = {"model.embed_tokens.weight": w["model.embed_tokens.weight"].clone()}
    chosen_widths = [f_exp_keep if is_moe else default_keep] * prof.num_layers
    fisher_diag: Tensor | None = None

    if cfg.schedule == "2pass":
        h_t = h_emb
        dist_rows: list[Tensor] = []
        for l_i in range(prof.num_layers):
            h_mid = _run_mixer(l_i, h_t)
            pfx = f"model.layers.{l_i}"
            xm = _rms_norm_device_v80(
                h_mid, w[f"{pfx}.post_attention_layernorm.weight"], eps=eff_sem.rms_norm_eps
            ).reshape(n_cal, prof.hidden_dim)
            if is_moe:
                x64 = xm.to(torch.float64)
                idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_cal, -1)
                empty_v = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
                empty_i = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
                tv, ti = _deterministic_topk_merge_device_v80(
                    empty_v,
                    empty_i,
                    x64 @ w[f"{pfx}.mlp.router.weight"].to(torch.float64).transpose(0, 1),
                    idx_all,
                    prof.moe_topk,
                )
                tw = F.softmax(tv, dim=-1)
                ym = torch.zeros_like(x64)
                for eid in range(prof.num_experts):
                    wt = torch.where(ti == eid, tw, torch.zeros_like(tw)).sum(dim=-1, keepdim=True)
                    act = F.silu(
                        x64 @ w[f"{pfx}.mlp.experts.gate_proj.weight"][eid].to(torch.float64).transpose(0, 1)
                    ) * (x64 @ w[f"{pfx}.mlp.experts.up_proj.weight"][eid].to(torch.float64).transpose(0, 1))
                    ym = ym + wt * (
                        act @ w[f"{pfx}.mlp.experts.down_proj.weight"][eid].to(torch.float64).transpose(0, 1)
                    )
                h_t = h_mid + ym.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            else:
                gemm_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
                x_g = xm.to(gemm_dt)
                a_g = F.silu(x_g @ w[f"{pfx}.mlp.gate_proj.weight"].to(gemm_dt).transpose(0, 1)) * (
                    x_g @ w[f"{pfx}.mlp.up_proj.weight"].to(gemm_dt).transpose(0, 1)
                )
                wd_g = w[f"{pfx}.mlp.down_proj.weight"].to(gemm_dt)
                a64 = a_g.to(torch.float64)
                wd64 = w[f"{pfx}.mlp.down_proj.weight"].to(torch.float64)
                sal = _monolithic_obs_salience(a64, wd64, None)
                dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal, width_grid))
                h_t = h_mid + (a_g @ wd_g.transpose(0, 1)).to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)

        h_t_fin = _rms_norm_device_v80(h_t, w["model.norm.weight"], eps=eff_sem.rms_norm_eps).reshape(
            n_cal, prof.hidden_dim
        )
        lm64 = w[lm_key].to(torch.float64)
        p_t = F.softmax(h_t_fin.to(torch.float64) @ lm64.transpose(0, 1), dim=-1)
        ew = p_t @ lm64
        var_c = (p_t.unsqueeze(-1) * (lm64.unsqueeze(0) - ew.unsqueeze(1)).pow(2)).sum(dim=1)
        fisher_diag = var_c.clamp_min(0.0).mean(dim=0)

        if not is_moe:
            chosen_t, _ = solve_global_ffn_dp_device_v80(
                torch.stack(dist_rows, dim=0), width_grid, prof.num_layers * default_keep
            )
            chosen_widths = [int(v) for v in chosen_t.detach().cpu().tolist()]

    h_tea = h_emb
    h_stu = h_emb.clone()
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        h_mid_t = _run_mixer(l_i, h_tea)
        h_mid_s = h_mid_t.clone() if l_i == 0 else _run_mixer(l_i, h_stu)
        for suf in (
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
            "post_attention_layernorm.weight",
        ):
            key = f"{pfx}.{suf}"
            if key in w:
                compiled[key] = w[key].clone()
        pnw = w[f"{pfx}.post_attention_layernorm.weight"]
        x_t = _rms_norm_device_v80(h_mid_t, pnw, eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        x_s = _rms_norm_device_v80(h_mid_s, pnw, eps=eff_sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        if is_moe:
            rw = w[f"{pfx}.mlp.router.weight"]
            compiled[f"{pfx}.mlp.router.weight"] = rw.clone()
            xt64, xs64, rw64 = x_t.to(torch.float64), x_s.to(torch.float64), rw.to(torch.float64)
            idx_all = torch.arange(prof.num_experts, dtype=torch.long, device=device).unsqueeze(0).expand(n_cal, -1)
            empty_v = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
            empty_i = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
            tv_t, ti_t = _deterministic_topk_merge_device_v80(
                empty_v, empty_i, xt64 @ rw64.transpose(0, 1), idx_all, prof.moe_topk
            )
            tw_t = F.softmax(tv_t, dim=-1)
            tv_s, ti_s = _deterministic_topk_merge_device_v80(
                empty_v, empty_i, xs64 @ rw64.transpose(0, 1), idx_all, prof.moe_topk
            )
            tw_s = F.softmax(tv_s, dim=-1)
            out_t64, out_s64 = torch.zeros_like(xt64), torch.zeros_like(xs64)
            wg_l, wu_l, wd_l = [], [], []
            for eid in range(prof.num_experts):
                mt, ms = ti_t == eid, ti_s == eid
                wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                yt_c, ys_c, wgk, wuk, wdk, _ = _compress_moe_expert_device_v80(
                    xt64,
                    xs64,
                    wt_t,
                    wt_s,
                    mt.any(dim=-1, keepdim=True),
                    ms.any(dim=-1, keepdim=True),
                    w[f"{pfx}.mlp.experts.gate_proj.weight"][eid],
                    w[f"{pfx}.mlp.experts.up_proj.weight"][eid],
                    w[f"{pfx}.mlp.experts.down_proj.weight"][eid],
                    f_exp_keep=chosen_widths[l_i],
                    ridge_mu=cfg.ridge_mu,
                    compute_dtype=compute_dtype,
                    fisher_diag=fisher_diag if cfg.schedule == "2pass" else None,
                    ridge_rel_floor=cfg.ridge_rel_floor,
                )
                out_t64 = out_t64 + yt_c
                out_s64 = out_s64 + ys_c
                wg_l.append(wgk)
                wu_l.append(wuk)
                wd_l.append(wdk)
            compiled[f"{pfx}.mlp.experts.gate_proj.weight"] = torch.stack(wg_l, dim=0)
            compiled[f"{pfx}.mlp.experts.up_proj.weight"] = torch.stack(wu_l, dim=0)
            compiled[f"{pfx}.mlp.experts.down_proj.weight"] = torch.stack(wd_l, dim=0)
            h_tea = h_mid_t + out_t64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + out_s64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
        else:
            gemm_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
            x_tg, x_sg = x_t.to(gemm_dt), x_s.to(gemm_dt)
            wg_full = w[f"{pfx}.mlp.gate_proj.weight"]
            wu_full = w[f"{pfx}.mlp.up_proj.weight"]
            wd_full = w[f"{pfx}.mlp.down_proj.weight"]
            a_tg = F.silu(x_tg @ wg_full.to(gemm_dt).transpose(0, 1)) * (x_tg @ wu_full.to(gemm_dt).transpose(0, 1))
            a_sg = F.silu(x_sg @ wg_full.to(gemm_dt).transpose(0, 1)) * (x_sg @ wu_full.to(gemm_dt).transpose(0, 1))
            a_t64, a_s64 = a_tg.to(torch.float64), a_sg.to(torch.float64)
            y_t64 = (a_tg @ wd_full.to(gemm_dt).transpose(0, 1)).to(torch.float64)
            fw = chosen_widths[l_i]
            if cfg.schedule == "1pass" and fw == prof.ffn_dim and cfg.ffn_keep_ratio == 1.0:
                wg_k, wu_k, wd_k = wg_full.clone(), wu_full.clone(), wd_full.clone()
                a_s_k = a_s64
            else:
                sal = _monolithic_obs_salience(
                    a_t64, wd_full.to(torch.float64), fisher_diag if cfg.schedule == "2pass" else None
                )
                _, top_i = torch.topk(sal, fw, largest=True, sorted=True)
                keep_i, _ = torch.sort(top_i)
                a_s_k = a_s64.index_select(1, keep_i)
                wg_k = wg_full.index_select(0, keep_i)
                wu_k = wu_full.index_select(0, keep_i)
                wd_k_init = wd_full.index_select(1, keep_i)
                y_target = (
                    (
                        h_mid_t.reshape(n_cal, prof.hidden_dim).to(torch.float64)
                        + y_t64
                        - h_mid_s.reshape(n_cal, prof.hidden_dim).to(torch.float64)
                    )
                    if cfg.schedule == "2pass"
                    else y_t64
                )
                wd_k, _ = _refit_kept_down_proj_device_v80(
                    a_s_k,
                    y_target,
                    wd_k_init,
                    ridge_mu=cfg.ridge_mu,
                    orig_dtype=compute_dtype,
                    ridge_rel_floor=cfg.ridge_rel_floor,
                )
            compiled[f"{pfx}.mlp.gate_proj.weight"] = wg_k
            compiled[f"{pfx}.mlp.up_proj.weight"] = wu_k
            compiled[f"{pfx}.mlp.down_proj.weight"] = wd_k
            h_tea = h_mid_t + y_t64.to(compute_dtype).view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + (a_s_k.to(gemm_dt) @ wd_k.to(gemm_dt).transpose(0, 1)).to(compute_dtype).view(
                bsz, seq_len, prof.hidden_dim
            )

    h_tea_fin = _rms_norm_device_v80(h_tea, w["model.norm.weight"], eps=eff_sem.rms_norm_eps).reshape(
        n_cal, prof.hidden_dim
    )
    h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)
    lm_w = w[lm_key]
    c_v_ref = max(1, prof.vocab_size // 4)

    dep_lm_eff: Tensor = lm_w
    v_head_ref = min(cfg.vocab_head_size, prof.vocab_size) if cfg.vocab_tail_rank > 0 else prof.vocab_size
    if cfg.vocab_tail_rank > 0:
        v_head = v_head_ref
        r_eff = min(cfg.vocab_tail_rank, prof.hidden_dim)
        parts_dep: list[Tensor] = []
        if v_head > 0:
            compiled["chord_lm_head.w_head"] = lm_w[:v_head].clone()
            parts_dep.append(compiled["chord_lm_head.w_head"])
        if prof.vocab_size > v_head:
            wt64 = lm_w[v_head:].to(torch.float64)
            g_tail = wt64.transpose(0, 1) @ wt64
            _, eigvecs, _ = _sym_eig_jacobi_device_f64(g_tail, sweeps=cfg.jacobi_sweeps)
            v_basis = eigvecs[:, :r_eff]
            compiled["chord_lm_head.v_basis"] = v_basis.to(compute_dtype)
            compiled["chord_lm_head.u_tail"] = (wt64 @ v_basis).to(compute_dtype)
            parts_dep.append(compiled["chord_lm_head.u_tail"] @ compiled["chord_lm_head.v_basis"].transpose(0, 1))
        dep_lm_eff = parts_dep[0] if len(parts_dep) == 1 else torch.cat(parts_dep, dim=0)
    elif has_lm_head:
        compiled["lm_head.weight"] = lm_w.clone()

    norm_out = w["model.norm.weight"].clone()
    if cfg.fit_terminal_rms_gain:
        def _ref_iter() -> Iterator[tuple[int, int, Tensor]]:
            for r0 in range(0, prof.vocab_size, c_v_ref):
                r1 = min(prof.vocab_size, r0 + c_v_ref)
                yield (r0, r1, lm_w[r0:r1])

        def _ref_stu_iter() -> Iterator[tuple[int, int, Tensor]]:
            for r0 in range(0, prof.vocab_size, c_v_ref):
                r1 = min(prof.vocab_size, r0 + c_v_ref)
                yield (r0, r1, dep_lm_eff[r0:r1])

        def _ref_dep_logit_fn(hs: Tensor, v0: int, v1: int) -> Tensor:
            parts_l: list[Tensor] = []
            if v0 < v_head_ref:
                he = min(v1, v_head_ref)
                parts_l.append(hs @ compiled["chord_lm_head.w_head"][v0:he].transpose(0, 1))
            if v1 > v_head_ref:
                ts = max(v0, v_head_ref)
                u_sl = compiled["chord_lm_head.u_tail"][ts - v_head_ref : v1 - v_head_ref]
                parts_l.append((hs @ compiled["chord_lm_head.v_basis"]) @ u_sl.transpose(0, 1))
            return parts_l[0] if len(parts_l) == 1 else torch.cat(parts_l, dim=-1)

        norm_out, _, _, _ = fit_terminal_rms_gain_streamed_v80(
            h_tea_fin,
            h_stu_pre,
            norm_out,
            _ref_iter,
            lambda v0, v1: lm_w[v0:v1],
            vocab_size=prof.vocab_size,
            chunk_v=c_v_ref,
            rms_eps=eff_sem.rms_norm_eps,
            student_logit_tile_fn=_ref_dep_logit_fn if cfg.vocab_tail_rank > 0 else None,
            student_vocab_tile_iter_fn=_ref_stu_iter if cfg.vocab_tail_rank > 0 else None,
        )
    compiled["model.norm.weight"] = norm_out
    h_stu_fin = _rms_norm_device_v80(h_stu_pre, norm_out, eps=eff_sem.rms_norm_eps)
    return compiled, h_tea_fin, h_stu_fin, chosen_widths


def resolve_hf_checkpoint_dir_v80(model_ref: str) -> Path:
    """Resolve a local checkpoint directory OR HF Hub repo ID without loading weights into RAM."""
    ref = _validate_str(model_ref, "hf_model")
    p = Path(ref)
    if p.exists():
        if not p.is_dir():
            raise FileNotFoundError(f"Local --hf-model path is not a directory: {p}")
        return p.resolve()
    if ref.startswith(("/", "./", "../", "~")) or (os.sep in ref and ref.count("/") > 1):
        raise FileNotFoundError(f"Local --hf-model directory not found: {ref}")
    if "/" not in ref:
        raise FileNotFoundError(f"Local --hf-model directory not found (and not an org/repo ID): {ref}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to download Hub repo {ref!r} (or pass a local checkpoint directory)"
        ) from exc
    local_dir = snapshot_download(
        repo_id=ref,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    return Path(local_dir).resolve()
