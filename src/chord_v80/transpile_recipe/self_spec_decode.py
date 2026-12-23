# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 — Lossless Self-Verifying Speculative Decode with Persistent KV Cache, EOS, & Sliced Drafts."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.citations import lean_theorem
from chord_v80.transpile_recipe.cycle_ledger import SelfSpecDecodeConfigV80
from chord_v80.transpile_recipe.mtp_fisher_trainer import SharedBasisMTPHeadV80
from chord_v80.transpile_recipe.runtime_guard import (
    _assert_no_outer_autocast_and_device_match_v80,
    _collect_step_storages_v80,
    _ForwardOperandGuardV80,
)
from chord_v80.transpile_recipe.spec_and_ledger import CycleLedgerV80, crossover_iff_v80
from chord_v80.transpile_recipe.spec_decode_ops import (
    SelfSpecDecodeResultV80,
    _build_executed_and_per_cycle_ledgers_v80,
    _crop_cache_to_length_v80,
    _dyadic_tree_span_bytes_v80,
    _forward_cache_replay_v80,
    _forward_step_v80,
    _infer_backbone_weight_bytes_v80,
    _infer_kv_per_tok_bytes_v80,
    _init_decode_cache_v80,
    bounded_refresh_v80,
    direct_greedy_generate_v80,
    projected_q_on_support_v80,
    prompt_vocab_slice_v80,
    sliced_exact_metrics_v80,
    speculative_verify_batch_probs_v80,
    speculative_verify_probs_v80,
)

__all__ = [
    "SelfSpecDecodeConfigV80",
    "SelfSpecDecodeResultV80",
    "bounded_refresh_v80",
    "direct_greedy_generate_v80",
    "projected_q_on_support_v80",
    "prompt_vocab_slice_v80",
    "self_speculative_generate_v80",
    "sliced_exact_metrics_v80",
    "speculative_verify_probs_v80",
]


@torch.no_grad()
def _speculative_single_row_v80(
    model: nn.Module,
    mtp_head: SharedBasisMTPHeadV80,
    prompt_row: Tensor,
    cfg: SelfSpecDecodeConfigV80,
    lm_w: Tensor,
    lm_b: Tensor | None,
    *,
    row_seed: int,
    session_lm_taint: dict[Any, Any],
) -> dict[str, Any]:
    v_size, d_model = int(lm_w.shape[0]), int(lm_w.shape[1])
    dev = prompt_row.device
    fake = _is_fake_mode_active()
    gen: torch.Generator | None = None
    if not fake:
        gen = torch.Generator(device=dev)
        gen.manual_seed(row_seed)

    def _mk_guard(cur_cache: Any) -> _ForwardOperandGuardV80:
        return _ForwardOperandGuardV80(
            *_collect_step_storages_v80(model, cur_cache), session_lm_taint=session_lm_taint
        )

    cache = _init_decode_cache_v80(model, 1, dev, lm_w.dtype)
    init_logits, init_h, cache = _forward_step_v80(
        model,
        prompt_row,
        past_key_values=cache,
        use_cache=True,
        last_token_only=cfg.slice_prefill_logits,
        trace_guard=_mk_guard(cache),
    )
    if init_logits.dtype != lm_w.dtype:
        raise ValueError(
            f"Logit dtype ({init_logits.dtype}) != lm_head.weight.dtype ({lm_w.dtype}); "
            "explicit output-dtype mismatch is unsupported"
        )
    has_crop = cache is not None and hasattr(cache, "crop") and hasattr(cache, "get_seq_length")
    has_snap = cache is not None and hasattr(cache, "snapshot") and hasattr(cache, "restore")
    used_cache = has_crop or has_snap

    last_logits = init_logits[0, -1, :]
    h_anchor = init_h[0, -1, :]
    eff_cap = min(cfg.vocab_cap, v_size)
    eff_init = cfg.init_vocab_cap if cfg.init_vocab_cap is not None else max(1, min(eff_cap, max(1, eff_cap // 2)))
    support_mask = prompt_vocab_slice_v80(prompt_row[0], last_logits, eff_cap, init_cap=eff_init)
    sup_init = 0 if fake else int(support_mask.to(torch.int64).sum().item())

    if cfg.temperature == 0.0:
        first_tok = last_logits.argmax(dim=0, keepdim=True)
    else:
        z0 = last_logits.to(torch.float64)
        p0 = torch.softmax((z0 - z0.amax()) / float(cfg.temperature), dim=0)
        first_tok = torch.multinomial(p0, num_samples=1, generator=gen)

    seq = torch.cat((prompt_row, first_tok.view(1, 1)), dim=1)
    last_tok = first_tok.view(1, 1)
    emitted, verify_cycles = 1, 0
    verify_lens: list[int] = []
    total_drafted = total_accepted = bonus_emitted = refresh_count = 0
    rollback_replays = rollback_tokens = rollback_kv_read_tokens = rollback_lm_scans = 0
    tree_write_bytes = rb_clear_bytes = kv_read_tokens = kv_cat_extra_write_tokens = 0
    traced_ver_bb = traced_rb_bb = traced_ver_kvr = traced_rb_kvr = 0
    traced_ver_lm = traced_ver_emb = traced_rb_emb = traced_cast_b = 0
    attempts_h, accepts_h = [0] * cfg.gamma, [0] * cfg.gamma

    eos_hit = (cfg.eos_token_id is not None) and (not fake) and (int(first_tok[0].item()) == cfg.eos_token_id)

    while (emitted < cfg.max_new_tokens) and (not eos_hit):
        rem = cfg.max_new_tokens - emitted
        step_gamma = min(cfg.gamma, rem)

        # Genuine sliced vocabulary projection: extract fixed-size [eff_cap] indices (ZERO torch.nonzero, ZERO [V, d]!)
        top_mask_vals, sup_idx = torch.topk(support_mask.to(torch.int64), k=eff_cap, dim=0)
        sup_valid = top_mask_vals > 0

        draft_toks: list[Tensor] = []
        draft_q_full_list: list[Tensor | None] = []
        for k in range(step_gamma):
            z_sub = mtp_head.predict_logits(h_anchor, k, lm_w, lm_b, support_indices=sup_idx)
            if cfg.temperature == 0.0:
                q_sub = projected_q_on_support_v80(z_sub, sup_valid)
                sub_pos = q_sub.argmax(dim=0, keepdim=True)
                tok_k = sup_idx.gather(0, sub_pos)
                draft_q_full_list.append(None)
            else:
                z64_s = z_sub.to(torch.float64)
                z_sup_mx = torch.where(sup_valid, z64_s, torch.full_like(z64_s, float("-inf"))).amax()
                z_sc = torch.where(sup_valid, (z64_s - z_sup_mx) / float(cfg.temperature), torch.zeros_like(z64_s))
                q_sub = projected_q_on_support_v80(z_sc, sup_valid)
                sub_pos = torch.multinomial(q_sub, num_samples=1, generator=gen)
                tok_k = sup_idx.gather(0, sub_pos)
                q_full = torch.zeros((v_size,), device=dev, dtype=torch.float64).scatter(0, sup_idx, q_sub)
                draft_q_full_list.append(q_full)
            draft_toks.append(tok_k.view(1))

        draft_cat = torch.cat(draft_toks, dim=0).view(1, step_gamma)
        cand_step = torch.cat((last_tok, draft_cat), dim=1)  # length = step_gamma + 1

        base_len = cache.get_seq_length(0) if has_crop else 0
        snap = cache.snapshot() if has_snap else None
        leaves_before = int(cache.layers[0].host_row_leaves[0]) if has_snap and hasattr(cache, "layers") else 0
        snap_prefix_len = int(cache.layers[0].host_row_lens[0]) if has_snap and hasattr(cache, "layers") else 0
        g_ver = _mk_guard(cache if used_cache else None)
        if used_cache:
            if has_crop:
                kv_read_tokens += base_len
                kv_cat_extra_write_tokens += base_len
            elif has_snap and hasattr(cache, "layers"):
                kv_read_tokens += snap_prefix_len
            verify_in = cand_step
            verify_logits_all, verify_h_all, cache = _forward_step_v80(
                model, verify_in, past_key_values=cache, use_cache=True, trace_guard=g_ver
            )
            t_offset = 0
            if has_snap and hasattr(cache, "layers"):
                leaves_after_v = int(cache.layers[0].host_row_leaves[0])
                tree_write_bytes += _dyadic_tree_span_bytes_v80(cache, leaves_before, leaves_after_v)
        else:
            verify_in = torch.cat((seq, draft_cat), dim=1)
            verify_logits_all, verify_h_all, _ = _forward_step_v80(
                model, verify_in, past_key_values=None, use_cache=False, trace_guard=g_ver
            )
            t_offset = int(seq.shape[1]) - 1
        if verify_logits_all.dtype != lm_w.dtype:
            raise ValueError(
                f"Logit dtype ({verify_logits_all.dtype}) != lm_head.weight.dtype ({lm_w.dtype}); "
                "explicit output-dtype mismatch is unsupported"
            )
        if g_ver is not None:
            traced_ver_bb += g_ver.bb_read_bytes
            traced_ver_kvr += g_ver.kv_read_bytes
            traced_ver_lm += g_ver.lm_read_bytes
            traced_ver_emb += g_ver.emb_read_bytes
            traced_cast_b += g_ver.cast_bytes

        verify_cycles += 1
        verify_lens.append(int(verify_in.shape[1]))
        total_drafted += step_gamma

        # Vectorized slot verification on device: ZERO per-slot .item() host syncs!
        z_win = verify_logits_all[0, t_offset : t_offset + step_gamma, :]
        if cfg.temperature == 0.0:
            tgt_toks = z_win.argmax(dim=-1)
            acc_mask = draft_cat[0] == tgt_toks
            p_win: Tensor | None = None
            q_win: Tensor | None = None
        else:
            z64_win = z_win.to(torch.float64)
            p_win = torch.softmax((z64_win - z64_win.amax(dim=-1, keepdim=True)) / float(cfg.temperature), dim=-1)
            q_win = torch.stack([q if q is not None else p_win[i] for i, q in enumerate(draft_q_full_list)], dim=0)
            acc_p_vec = speculative_verify_batch_probs_v80(p_win, q_win, draft_cat[0])
            u_vec = torch.rand((step_gamma,), device=dev, dtype=torch.float64, generator=gen)
            # Strict u_vec < acc_p_vec guarantees acc_p == 0.0 NEVER accepts even at u == 0.0!
            acc_mask = u_vec < acc_p_vec
            tgt_toks = None

        cum_acc = torch.cumprod(acc_mask.to(torch.int64), dim=0)
        n_acc_t = cum_acc.sum()

        if fake:
            # Exercise refresh + residual tensor graph on FakeCUDA with ZERO host syncs
            if tgt_toks is not None:
                support_mask = bounded_refresh_v80(support_mask, tgt_toks[:1], eff_cap, True)
            elif p_win is not None and q_win is not None:
                _, _, _ = speculative_verify_probs_v80(p_win[0], q_win[0], draft_cat[0, :1])
            accepted_this = step_gamma
            eos_in_acc = False
        else:
            if cfg.eos_token_id is not None:
                eos_flags = (draft_cat[0] == cfg.eos_token_id).to(torch.int64)
                pos_arange = torch.arange(step_gamma, device=dev, dtype=torch.int64)
                first_eos_t = torch.where(eos_flags > 0, pos_arange, torch.full_like(pos_arange, step_gamma)).amin()
                sync_vals = torch.stack((n_acc_t, first_eos_t)).to("cpu").tolist()
                accepted_this = int(sync_vals[0])
                first_eos_pos = int(sync_vals[1])
                eos_in_acc = first_eos_pos < accepted_this
                if eos_in_acc:
                    accepted_this = first_eos_pos + 1
            else:
                accepted_this = int(n_acc_t.item())
                eos_in_acc = False

        rejected_flag = (not eos_in_acc) and (accepted_this < step_gamma)
        n_attempts = min(step_gamma, accepted_this + (1 if rejected_flag else 0))
        for k in range(n_attempts):
            attempts_h[k] += 1
        for k in range(accepted_this):
            accepts_h[k] += 1

        new_tokens: list[Tensor] = [draft_toks[k] for k in range(accepted_this)]
        if eos_in_acc:
            eos_hit = True
        elif rejected_flag:
            k_rej = accepted_this
            if cfg.temperature == 0.0 and tgt_toks is not None:
                corr_tok = tgt_toks[k_rej : k_rej + 1]
            else:
                if p_win is None or q_win is None:
                    raise RuntimeError("Internal stochastic verification state missing")
                _, _, resid_k = speculative_verify_probs_v80(p_win[k_rej], q_win[k_rej], draft_toks[k_rej])
                corr_tok = torch.multinomial(resid_k, num_samples=1, generator=gen).view(1)
            new_tokens.append(corr_tok)
            support_mask = bounded_refresh_v80(support_mask, corr_tok, eff_cap, True)
            refresh_count += 1
            if cfg.eos_token_id is not None and (not fake) and int(corr_tok[0].item()) == cfg.eos_token_id:
                eos_hit = True

        total_accepted += accepted_this
        if (not rejected_flag) and (not eos_hit) and (emitted + len(new_tokens) < cfg.max_new_tokens):
            z_bonus = verify_logits_all[0, t_offset + step_gamma, :]
            if cfg.temperature == 0.0:
                b_tok = z_bonus.argmax(dim=0, keepdim=True)
            else:
                zb64 = z_bonus.to(torch.float64)
                p_b = torch.softmax((zb64 - zb64.amax()) / float(cfg.temperature), dim=0)
                b_tok = torch.multinomial(p_b, num_samples=1, generator=gen).view(1)
            new_tokens.append(b_tok)
            bonus_emitted += 1
            if cfg.eos_token_id is not None and (not fake) and int(b_tok[0].item()) == cfg.eos_token_id:
                eos_hit = True

        # Commit/rollback persistent KV cache to exact accepted prefix [last_tok, d_0, ..., d_{accepted_this-1}]
        n_keep = 1 + accepted_this
        if used_cache and (not eos_hit) and (emitted + len(new_tokens) < cfg.max_new_tokens):
            if n_keep < step_gamma + 1:
                if has_crop:
                    _crop_cache_to_length_v80(cache, base_len + n_keep)
                elif has_snap and snap is not None:
                    leaves_cur = int(cache.layers[0].host_row_leaves[0]) if hasattr(cache, "layers") else 0
                    cache.restore(snap)
                    rb_clear_bytes += _dyadic_tree_span_bytes_v80(cache, leaves_before, leaves_cur)
                    g_rb = _mk_guard(cache)
                    rb_ran_lm = _forward_cache_replay_v80(
                        model, cand_step[:, :n_keep], past_key_values=cache, trace_guard=g_rb
                    )
                    if g_rb is not None:
                        traced_rb_bb += g_rb.bb_read_bytes
                        traced_rb_kvr += g_rb.kv_read_bytes
                        traced_rb_emb += g_rb.emb_read_bytes
                        traced_cast_b += g_rb.cast_bytes
                    if hasattr(cache, "layers"):
                        leaves_after_r = int(cache.layers[0].host_row_leaves[0])
                        tree_write_bytes += _dyadic_tree_span_bytes_v80(cache, leaves_before, leaves_after_r)
                    rollback_replays += 1
                    rollback_tokens += n_keep
                    rollback_kv_read_tokens += snap_prefix_len
                    if rb_ran_lm:
                        rollback_lm_scans += 1

        h_anchor = verify_h_all[0, t_offset + len(new_tokens) - 1, :]
        last_tok = new_tokens[-1].view(1, 1)
        step_cat = torch.cat(new_tokens, dim=0).view(1, len(new_tokens))
        seq = torch.cat((seq, step_cat), dim=1)
        emitted += len(new_tokens)
        if fake:
            break

    sup_final = 0 if fake else int(support_mask.to(torch.int64).sum().item())
    return {
        "seq": seq,
        "emitted": emitted,
        "verify_cycles": verify_cycles,
        "verify_lens": verify_lens,
        "used_cache": used_cache,
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "bonus_emitted": bonus_emitted,
        "refresh_count": refresh_count,
        "rollback_replays": rollback_replays,
        "rollback_tokens": rollback_tokens,
        "rollback_kv_read_tokens": rollback_kv_read_tokens,
        "rollback_lm_scans": rollback_lm_scans,
        "tree_write_bytes": tree_write_bytes,
        "rb_clear_bytes": rb_clear_bytes,
        "kv_read_tokens": kv_read_tokens,
        "kv_cat_extra_write_tokens": kv_cat_extra_write_tokens,
        "traced_ver_bb": traced_ver_bb,
        "traced_rb_bb": traced_rb_bb,
        "traced_ver_kvr": traced_ver_kvr,
        "traced_rb_kvr": traced_rb_kvr,
        "traced_ver_lm": traced_ver_lm,
        "traced_ver_emb": traced_ver_emb,
        "traced_rb_emb": traced_rb_emb,
        "traced_cast_b": traced_cast_b,
        "inferred_kv_per_tok": _infer_kv_per_tok_bytes_v80(model, cache) if used_cache else 0,
        "sup_init": sup_init,
        "sup_final": sup_final,
        "attempts_h": attempts_h,
        "accepts_h": accepts_h,
        "eff_cap": eff_cap,
        "d_model": d_model,
        "v_size": v_size,
        "hidden_dtype": init_h.dtype,
    }


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.refreshExecutionLaw")
@torch.no_grad()
def self_speculative_generate_v80(
    model: nn.Module,
    mtp_head: SharedBasisMTPHeadV80,
    prompt_ids: Tensor,
    *,
    config: SelfSpecDecodeConfigV80 | None = None,
    baseline_cycle_bytes: int | None = None,
    baseline_kv_read_bytes: int = 0,
    verify_backbone_bytes: int | None = None,
    verify_kv_read_bytes: int | None = None,
    verify_kv_write_bytes: int = 0,
    kv_per_tok_bytes: int | None = None,
    analytical_kv_read_bytes: int | None = None,
    _session_lm_taint: dict[Any, Any] | None = None,
) -> SelfSpecDecodeResultV80:
    """Lossless self-verifying speculative decode w.r.t. verifier target law (Module #51 & Module #52 §8).

    Contract: exact TV=0 / greedy equivalence holds w.r.t. the verifier target law ``p_verify``; exact
    ``p_verify == p_seq`` requires query-width-invariant target kernels (otherwise bounded by Module #52
    ``batchDriftSpecBound``). ``executed_totals`` tracks post-prefill decode cycles + support initialization.
    """
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) < 1 or int(prompt_ids.shape[1]) < 1:
        raise ValueError(f"prompt_ids must have shape [B >= 1, T >= 1], got {tuple(prompt_ids.shape)}")
    _assert_no_outer_autocast_and_device_match_v80(model, prompt_ids)
    cfg = SelfSpecDecodeConfigV80() if config is None else config
    if cfg.gamma > mtp_head.gamma:
        raise ValueError(f"config.gamma ({cfg.gamma}) exceeds mtp_head.gamma ({mtp_head.gamma})")

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise ValueError("Model must expose .lm_head.weight")
    lm_w = lm_head.weight.detach()
    lm_b = lm_head.bias.detach() if getattr(lm_head, "bias", None) is not None else None
    static_vb = _infer_backbone_weight_bytes_v80(
        model, max(1, int(lm_w.dtype.itemsize) * int(lm_w.shape[1]) * int(lm_w.shape[1]) * 4)
    )
    b_sz = int(prompt_ids.shape[0])

    session_taint: dict[Any, Any] = {} if _session_lm_taint is None else _session_lm_taint
    rows_res = [
        _speculative_single_row_v80(
            model, mtp_head, prompt_ids[b : b + 1], cfg, lm_w, lm_b,
            row_seed=cfg.seed + b, session_lm_taint=session_taint,
        )
        for b in range(b_sz)
    ]
    if b_sz == 1:
        out_ids = rows_res[0]["seq"]
    else:
        max_len = max(int(r["seq"].shape[1]) for r in rows_res)
        pad_val = cfg.pad_token_id if cfg.pad_token_id is not None else (cfg.eos_token_id or 0)
        padded = []
        for r in rows_res:
            s = r["seq"]
            gap = max_len - int(s.shape[1])
            pb = torch.full((1, gap), pad_val, device=s.device, dtype=s.dtype)
            padded.append(torch.cat((s, pb), dim=1) if gap > 0 else s)
        out_ids = torch.cat(padded, dim=0)

    per_row_gen = tuple(int(r["emitted"]) for r in rows_res)
    tot_gen = sum(per_row_gen)
    tot_cycles = sum(int(r["verify_cycles"]) for r in rows_res)
    all_vlens = tuple(v for r in rows_res for v in r["verify_lens"])
    used_cache = all(bool(r["used_cache"]) for r in rows_res)
    tot_drafted = sum(int(r["total_drafted"]) for r in rows_res)
    tot_acc = sum(int(r["total_accepted"]) for r in rows_res)
    tot_bonus = sum(int(r["bonus_emitted"]) for r in rows_res)
    tot_ref = sum(int(r["refresh_count"]) for r in rows_res)
    tot_rb_fwds = sum(int(r["rollback_replays"]) for r in rows_res)
    tot_rb_toks = sum(int(r["rollback_tokens"]) for r in rows_res)
    tot_rb_kvr_toks = sum(int(r["rollback_kv_read_tokens"]) for r in rows_res)
    tot_rb_lm = sum(int(r["rollback_lm_scans"]) for r in rows_res)
    tot_tree_bytes = sum(int(r["tree_write_bytes"]) for r in rows_res)
    tot_rb_clear = sum(int(r["rb_clear_bytes"]) for r in rows_res)
    tot_kvr_toks = sum(int(r["kv_read_tokens"]) for r in rows_res)
    tot_kv_cat_extra = sum(int(r["kv_cat_extra_write_tokens"]) for r in rows_res)
    tot_traced_ver_bb = sum(int(r["traced_ver_bb"]) for r in rows_res)
    tot_traced_rb_bb = sum(int(r["traced_rb_bb"]) for r in rows_res)
    tot_traced_ver_kvr = sum(int(r["traced_ver_kvr"]) for r in rows_res)
    tot_traced_rb_kvr = sum(int(r["traced_rb_kvr"]) for r in rows_res)
    tot_traced_ver_lm = sum(int(r["traced_ver_lm"]) for r in rows_res)
    tot_traced_ver_emb = sum(int(r["traced_ver_emb"]) for r in rows_res)
    tot_traced_rb_emb = sum(int(r["traced_rb_emb"]) for r in rows_res)
    tot_traced_cast_b = sum(int(r["traced_cast_b"]) for r in rows_res)
    inferred_kvw = int(rows_res[0]["inferred_kv_per_tok"])
    sup_init, sup_final = rows_res[0]["sup_init"], max(int(r["sup_final"]) for r in rows_res)
    eff_cap, d_model, v_size = int(rows_res[0]["eff_cap"]), int(rows_res[0]["d_model"]), int(rows_res[0]["v_size"])
    att_sum = [sum(int(r["attempts_h"][k]) for r in rows_res) for k in range(cfg.gamma)]
    acc_sum = [sum(int(r["accepts_h"][k]) for r in rows_res) for k in range(cfg.gamma)]
    alpha_h = tuple((float(acc_sum[k]) / float(att_sum[k])) if att_sum[k] > 0 else 0.0 for k in range(cfg.gamma))

    mtp_dt, lm_dt = mtp_head.projectors_b.dtype, lm_w.dtype
    h_dt: torch.dtype = rows_res[0]["hidden_dtype"]
    mtp_eb, lm_eb, h_eb = int(mtp_dt.itemsize), int(lm_dt.itemsize), int(h_dt.itemsize)
    emb_mod = getattr(getattr(model, "model", model), "embed_tokens", None)
    emb_eb = int(emb_mod.weight.element_size()) if (emb_mod is not None and hasattr(emb_mod, "weight")) else lm_eb
    vb = verify_backbone_bytes if verify_backbone_bytes is not None else static_vb
    fake_now = _is_fake_mode_active()
    if not used_cache:
        kvw_per_tok, eff_kvr_arg = 0, 0
    else:
        eff_kvr_arg = int(verify_kv_read_bytes) if verify_kv_read_bytes is not None else None
        if inferred_kvw > 0:
            kvw_per_tok = inferred_kvw
        elif kv_per_tok_bytes is not None:
            kvw_per_tok = int(kv_per_tok_bytes)
        else:
            kvw_per_tok = int(verify_kv_write_bytes) // (cfg.gamma + 1) if verify_kv_write_bytes > 0 else 0
    traced_backbone_valid = not fake_now
    use_traced_bb = (verify_backbone_bytes is None) and traced_backbone_valid
    use_traced_kv = used_cache and (verify_kv_read_bytes is None) and (not fake_now)
    prompt_cast_b = (int(prompt_ids.element_size()) + 8) if prompt_ids.dtype != torch.int64 else 0
    ledger_kw: dict[str, Any] = {
        "tot_rows": b_sz,
        "tot_prompt_tokens": b_sz * int(prompt_ids.shape[1]),
        "prompt_index_cast_bytes": prompt_cast_b,
        "tot_cycles": tot_cycles,
        "tot_drafted": tot_drafted,
        "tot_verify_tokens": sum(all_vlens),
        "tot_kv_read_tokens": tot_kvr_toks,
        "tot_kv_cat_extra_write_tokens": tot_kv_cat_extra,
        "tot_rb_fwds": tot_rb_fwds,
        "tot_rb_tokens": tot_rb_toks,
        "tot_rb_kv_read_tokens": tot_rb_kvr_toks,
        "tot_rb_lm_scans": tot_rb_lm,
        "tot_refreshes": tot_ref,
        "tot_bonus": tot_bonus,
        "tot_tree_write_bytes": tot_tree_bytes,
        "tot_rb_clear_bytes": tot_rb_clear,
        "d_model": d_model,
        "v_size": v_size,
        "eff_cap": eff_cap,
        "mtp_rank_r": mtp_head.rank_r,
        "mtp_feat_n": mtp_head.feat_dim_n,
        "verify_backbone_bytes": vb,
        "verify_kv_read_bytes": eff_kvr_arg,
        "verify_kv_write_per_tok_bytes": kvw_per_tok,
        "stochastic": (cfg.temperature > 0.0),
        "mtp_elem_bytes": mtp_eb,
        "lm_elem_bytes": lm_eb,
        "emb_elem_bytes": emb_eb,
        "hidden_elem_bytes": h_eb,
        "mtp_casts_hidden": (mtp_dt != h_dt),
        "lm_casts_hidden": (lm_dt != h_dt),
        "lm_has_bias": (lm_b is not None),
        "traced_verify_backbone_bytes": (tot_traced_ver_bb if use_traced_bb else None),
        "traced_rollback_backbone_bytes": (tot_traced_rb_bb if use_traced_bb else None),
        "traced_verify_kv_read_bytes": (tot_traced_ver_kvr if use_traced_kv else None),
        "traced_rollback_kv_read_bytes": (tot_traced_rb_kvr if use_traced_kv else None),
        "traced_verify_lm_read_bytes": (tot_traced_ver_lm if not fake_now else None),
        "traced_verify_emb_read_bytes": (tot_traced_ver_emb if not fake_now else None),
        "traced_rollback_emb_read_bytes": (tot_traced_rb_emb if not fake_now else None),
        "traced_cast_bytes": tot_traced_cast_b,
    }
    executed_totals, runtime_ledger = _build_executed_and_per_cycle_ledgers_v80(**ledger_kw)
    analytical_ledger: CycleLedgerV80 | None = None
    if analytical_kv_read_bytes is not None and tot_cycles > 0:
        ana_kw = dict(ledger_kw)
        ana_kw["verify_kv_read_bytes"] = int(analytical_kv_read_bytes) if used_cache else 0
        _, analytical_ledger = _build_executed_and_per_cycle_ledgers_v80(**ana_kw)
    acct_mode = (
        "executed_logical_operands"
        if (not fake_now and verify_backbone_bytes is None and verify_kv_read_bytes is None)
        else "logical_operand_tariff"
    )
    if tot_cycles == 0:
        valid_trace = valid_sd_trace = False
        mean_acc = mean_emit = 0.0
        gate: dict[str, Any] = {
            "passes": False,
            "reason": "no_verification_cycles",
            "verify_cycles": 0,
            "realized_speedup": None,
            "target_speedup": float(cfg.target_speedup),
        }
    else:
        valid_trace = runtime_ledger.valid_cycle_trace_gamma(
            d_model, v_size, mtp_head.rank_r, mtp_head.feat_dim_n, eff_cap, gamma=cfg.gamma
        )
        valid_sd_trace = (
            executed_totals.valid_self_draft_executed_trace(
                d_model,
                v_size,
                mtp_head.rank_r,
                mtp_head.feat_dim_n,
                eff_cap,
                total_drafted=tot_drafted,
                total_verify_cycles=tot_cycles,
                total_verify_tokens=sum(all_vlens),
                mtp_elem_bytes=mtp_eb,
                lm_elem_bytes=lm_eb,
                emb_elem_bytes=emb_eb,
            )
            if tot_drafted > 0
            else False
        )
        mean_acc = float(tot_acc) / float(tot_cycles)
        emit_frac = Fraction(max(1, tot_gen - b_sz), tot_cycles)
        mean_emit = float(emit_frac)
        lm_b_bytes = int(lm_b.numel() * lm_b.element_size()) if lm_b is not None else 0
        base_b = (
            baseline_cycle_bytes
            if baseline_cycle_bytes is not None
            else (
                runtime_ledger.verify_backbone
                + int(baseline_kv_read_bytes)
                + lm_eb * v_size * d_model
                + lm_b_bytes
                + emb_eb * d_model
            )
        )
        gate = crossover_iff_v80(base_b, runtime_ledger.total_traffic, emit_frac, cfg.target_speedup)

    return SelfSpecDecodeResultV80(
        output_ids=out_ids,
        generated_tokens=tot_gen,
        per_row_generated_tokens=per_row_gen,
        verify_cycles=tot_cycles,
        verify_input_lengths=all_vlens,
        used_persistent_cache=used_cache,
        used_sliced_draft_projection=(tot_cycles > 0),
        total_drafted=tot_drafted,
        total_accepted=tot_acc,
        bonus_emitted=tot_bonus,
        refresh_count=tot_ref,
        rollback_replay_forwards=tot_rb_fwds,
        support_size_init=sup_init,
        support_size_final=sup_final,
        vocab_cap=eff_cap,
        alpha_by_horizon=alpha_h,
        mean_accepted_per_cycle=mean_acc,
        mean_emitted_per_cycle=mean_emit,
        valid_cycle_trace=valid_trace,
        valid_self_draft_cycle_trace=valid_sd_trace,
        executed_totals=executed_totals,
        runtime_ledger=runtime_ledger,
        analytical_tariff_ledger=analytical_ledger,
        traffic_accounting_mode=acct_mode,
        crossover_gate=gate,
    )
