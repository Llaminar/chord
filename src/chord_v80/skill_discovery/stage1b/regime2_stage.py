# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1B Regime 2: Strong-donor verified SFT (D7, D4) & on-policy full-token vs byte GKD (D4)."""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.skill_discovery.dev_manifest import format_dev_task_prompt_v80
from chord_v80.skill_discovery.hf_hooks import extract_hf_backbone_hidden_v80
from chord_v80.skill_discovery.live_helpers import eval_completion_nll_per_byte_v80, task_to_prompt_completion_v80
from chord_v80.skill_discovery.stage1b.batched_rollout import BatchedStaticRolloutDecoderV80
from chord_v80.skill_discovery.stage1b.config import PINNED_QWEN35_TOKENIZER_SHA256_V80, Stage1BConfigV80
from chord_v80.skill_discovery.stage1b.evaluation import evaluate_strong_teacher_eligibility_v80
from chord_v80.skill_discovery.stage1b.full_input_adapter import (
    attach_full_input_lora_v80,
    detach_full_input_lora_v80,
)
from chord_v80.skill_discovery.stage1b.panels import (
    make_balanced_stage1b_batches_v80,
    pack_complete_code_buckets_v80,
    verify_identical_tokenizers_v80,
)
from chord_v80.skill_discovery.stage1b.syntax_anchor import (
    build_syntax_class_lut_v80,
    classify_syntax_token_classes_v80,
)
from chord_v80.skill_discovery.stage1b.tiled_token_kd import compute_token_vs_byte_chain_decomp_v80
from chord_v80.skill_discovery.stage1b.train_engine import train_stage1b_adapter_v80
from chord_v80.skill_discovery.synthetic_models import discover_decoder_projections_v80
from chord_v80.skill_discovery.triton_byte_gkd import (
    NUM_BYTE_BUCKETS_V80,
    aggregate_chunked_byte_probs_v80,
)
from chord_v80.skill_discovery.vocab_graph_cache import clear_vocab_cuda_graph_cache_v80


def _flush_cuda_cache() -> None:
    clear_vocab_cuda_graph_cache_v80()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _stage_batch_to_cpu_v80(batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Stage a static rollout batch in CPU host RAM (zero CPU arithmetic, #666)."""
    return {k: v.detach().to("cpu") for k, v in batch.items()}


def _stage_batch_to_device_v80(batch: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    """Stream one CPU-staged rollout batch onto ``device`` via non-blocking transfer."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def _compute_tiled_donor_byte_probs_v80(
    ht: Tensor,
    d4_lm_w: Tensor,
    bkt_r: Tensor,
    *,
    d4_lm_b: Tensor | None,
    row_tile_size: int,
    vocab_tile_size: int,
) -> Tensor:
    """Compute exact ``[B, T, 259]`` donor byte probabilities with fixed-row tiling to bound CUDA Graph VRAM."""
    ht_flat = ht.reshape(-1, int(ht.shape[-1]))
    n_tot_r = int(ht_flat.shape[0])
    r_step = max(1, int(row_tile_size))
    pb_parts = [
        aggregate_chunked_byte_probs_v80(
            ht_flat[r0:min(n_tot_r, r0 + r_step)], d4_lm_w, bkt_r,
            lm_bias=d4_lm_b, vocab_chunk_size=vocab_tile_size,
            use_cuda_graph=(min(n_tot_r, r0 + r_step) - r0 == r_step),
        )[0]
        for r0 in range(0, n_tot_r, r_step)
    ]
    pb_cat = (
        torch.cat(pb_parts, dim=0)
        if pb_parts
        else torch.zeros((0, NUM_BYTE_BUCKETS_V80), dtype=torch.float64, device=ht.device)
    )
    return pb_cat.view(int(ht.shape[0]), int(ht.shape[1]), NUM_BYTE_BUCKETS_V80)


def run_regime2_behavioral_gkd_stage_v80(
    *,
    mod_r: nn.Module,
    tok_r: Any,
    r_lm_w: Tensor,
    r_lm_b: Tensor | None,
    raw_bytes_r: Sequence[bytes | None] | Mapping[int, bytes | None],
    bkt_r: Tensor,
    r_sites: Sequence[tuple[int, str]],
    sp: Mapping[str, Any],
    scr_r_pk: Mapping[str, Any],
    r_scr_p: Sequence[bool],
    r_cal_p: Sequence[bool],
    r_scr_nll_per_byte: float,
    prose_tr_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    syn_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
    loader: Callable[..., tuple[nn.Module, Any]],
    d4_hf: str,
    d4_rev: str,
    d7_hf: str,
    d7_rev: str,
    dev: torch.device,
    load_dt: torch.dtype,
    cfg: Stage1BConfigV80,
    eval_bsz: int,
    g_all_p: int,
    eval_tasks_fn: Callable[..., tuple[list[bool], list[bool], list[str], list[dict[str, Any]]]],
    sel_eval_r_fn: Callable[[int], dict[str, Any]],
    eval_and_record_arm_fn: Callable[[str, int, int | None], dict[str, Any]],
    arm_passes: dict[str, int],
    poll_stop_fn: Callable[[int], None],
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None,
    allow_synthetic_probe_fallback: bool = False,
    recip_rev: str | None = None,
) -> dict[str, Any]:
    """Execute Regime 2: staged D7 verified SFT + co-resident D4 SFT/on-policy K4/K4_byte/K4_frozen."""
    def _fwd_r(inp: Tensor, att: Tensor | None = None) -> Tensor:
        return extract_hf_backbone_hidden_v80(mod_r, inp, attention_mask=att)

    # 1. Staged D7 residency (14.18 GiB): screen + generate verified trajectories, then release D7 completely!
    mod_d7: nn.Module | None = None
    d7_info: dict[str, Any] | None = None
    d7_lm_w: Tensor | None = None
    d7_lm_b: Tensor | None = None
    d7_scr_pk: dict[str, Any] | None = None
    try:
        mod_d7, tok_d7 = loader(d7_hf, device=dev, dtype=load_dt, revision=d7_rev)
        mod_d7.eval()
        d7_info = discover_decoder_projections_v80(mod_d7)
        d7_lm_w, d7_lm_b = d7_info["lm_head"].weight, getattr(d7_info["lm_head"], "bias", None)
        d7_scr_p = eval_tasks_fn(
            mod_d7, tok_d7, sp["donor_screen_val"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )[0]
        d7_cal_res = eval_tasks_fn(
            mod_d7, tok_d7, sp["recip_cal"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        d7_cal_p, d7_cal_s, d7_ver_recs = d7_cal_res[0], d7_cal_res[1], d7_cal_res[3]
        d7_scr_pk = pack_complete_code_buckets_v80(
            [task_to_prompt_completion_v80(t) for t in sp["donor_screen_val"]], tok_d7, device=dev,
            max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
            append_eos=True, bucket_step=32,
        )
        with torch.no_grad():
            d7_scr_nll = eval_completion_nll_per_byte_v80(
                mod_d7, d7_scr_pk, d7_lm_w, d7_lm_b, chunk_size=cfg.vocab_tile_size
            )["nll_per_byte"]
        d7_elig = evaluate_strong_teacher_eligibility_v80(
            teacher_name="D7", recip_screen_outcomes=r_scr_p, teacher_screen_outcomes=d7_scr_p,
            recip_code_nll_per_byte=r_scr_nll_per_byte, teacher_code_nll_per_byte=d7_scr_nll,
            n_cal_attempted=len(sp["recip_cal"]), n_cal_syntax_valid=sum(1 for x in d7_cal_s if x),
            n_cal_verified_pass=len(d7_ver_recs), recip_cal_outcomes=r_cal_p, teacher_cal_outcomes=d7_cal_p, cfg=cfg,
        )
    finally:
        mod_d7 = None
        d7_info = None
        d7_lm_w = None
        d7_lm_b = None
        d7_scr_pk = None
        _flush_cuda_cache()

    train_trunc_events = 0
    if d7_ver_recs:
        g7_b: list[Any] = []
        c7_b: list[Any] = []
        b_k: Any = None
        try:
            g7_b, g7_st = make_balanced_stage1b_batches_v80(
                [task_to_prompt_completion_v80(r["ref_task"]) for r in d7_ver_recs], tok_r,
                batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 41,
                max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
                max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
            )
            c7_b, c7_st = make_balanced_stage1b_batches_v80(
                [(r["prompt_header"], r["body"]) for r in d7_ver_recs], tok_r,
                batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 41,
                max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
                max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
            )
            train_trunc_events += int(g7_st["truncation_events"]) + int(c7_st["truncation_events"])
            for arm_k, b_k in (("G7", g7_b), ("C7_sft", c7_b)):
                ads_k, rb_k = attach_full_input_lora_v80(
                    mod_r, r_sites, rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + 43
                )
                try:
                    train_stage1b_adapter_v80(
                        _fwd_r, ads_k, r_lm_w, prose_batches=prose_tr_batches, n_steps=cfg.n_train_steps,
                        eval_checkpoints=cfg.eval_checkpoints, peak_lr=cfg.learning_rate, min_lr=cfg.min_lr,
                        warmup_steps=cfg.warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective="native_ce",
                        code_batches=b_k, syntax_anchor_batches=syn_batches,
                        syntax_anchor_weight=cfg.syntax_anchor_weight, lm_bias=r_lm_b,
                        row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                        owner_model=mod_r, selection_eval_fn=sel_eval_r_fn, poll_stop_fn=poll_stop_fn,
                    )
                    g_m = arm_passes.get("R") if arm_k == "G7" else arm_passes.get("G7")
                    eval_and_record_arm_fn(arm_k, g_all_p, g_m)
                finally:
                    detach_full_input_lora_v80(rb_k)
                    ads_k = None  # type: ignore[assignment]
                    rb_k = None  # type: ignore[assignment]
                    _flush_cuda_cache()
        finally:
            g7_b.clear()
            c7_b.clear()
            b_k = None
            del g7_b, c7_b

    # 2. Co-resident D4 + R (10.31 GiB): authenticate identical tokenizer -> SFT + live on-policy K4/K4_byte/K4_frozen
    mod_d4: nn.Module | None = None
    d4_info: dict[str, Any] | None = None
    d4_lm_w: Tensor | None = None
    d4_lm_b: Tensor | None = None
    frozen_scored: list[dict[str, Tensor]] = []
    try:
        mod_d4, tok_d4 = loader(d4_hf, device=dev, dtype=load_dt, revision=d4_rev)
        mod_d4.eval()
        d4_info = discover_decoder_projections_v80(mod_d4)
        d4_lm_w, d4_lm_b = d4_info["lm_head"].weight, getattr(d4_info["lm_head"], "bias", None)
        exp_tok_sha = PINNED_QWEN35_TOKENIZER_SHA256_V80 if (cfg.strict_dev_hash_check and dev.type == "cuda") else None
        allow_syn_tok = bool(allow_synthetic_probe_fallback and (not cfg.strict_dev_hash_check))
        tok_check = verify_identical_tokenizers_v80(
            tok_d4, tok_r, vocab_size_teacher=int(d4_lm_w.shape[0]), vocab_size_student=int(r_lm_w.shape[0]),
            expected_tokenizer_sha256=exp_tok_sha, allow_synthetic_probe_fallback=allow_syn_tok,
            teacher_revision=d4_rev, student_revision=recip_rev,
        )
        d4_scr_p = eval_tasks_fn(
            mod_d4, tok_d4, sp["donor_screen_val"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )[0]
        d4_cal_res = eval_tasks_fn(
            mod_d4, tok_d4, sp["recip_cal"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        d4_cal_p, d4_cal_s, d4_ver_recs = d4_cal_res[0], d4_cal_res[1], d4_cal_res[3]
        with torch.no_grad():
            d4_scr_nll = eval_completion_nll_per_byte_v80(
                mod_d4, scr_r_pk, d4_lm_w, d4_lm_b, chunk_size=cfg.vocab_tile_size
            )["nll_per_byte"]
        d4_elig = evaluate_strong_teacher_eligibility_v80(
            teacher_name="D4", recip_screen_outcomes=r_scr_p, teacher_screen_outcomes=d4_scr_p,
            recip_code_nll_per_byte=r_scr_nll_per_byte, teacher_code_nll_per_byte=d4_scr_nll,
            n_cal_attempted=len(sp["recip_cal"]), n_cal_syntax_valid=sum(1 for x in d4_cal_s if x),
            n_cal_verified_pass=len(d4_ver_recs), recip_cal_outcomes=r_cal_p, teacher_cal_outcomes=d4_cal_p, cfg=cfg,
        )

        # Exact shared per-step prompt schedule across K4, K4_byte & K4_frozen (zero factorial confound, B06)
        roll_prompts = [format_dev_task_prompt_v80(t)[0] for t in sp["recip_cal"]]
        n_p = len(roll_prompts)
        bsz_roll = min(cfg.code_tasks_per_step, n_p)
        step_prompt_idxs = [
            [((s_idx * bsz_roll) + j) % n_p for j in range(bsz_roll)]
            for s_idx in range(cfg.n_train_steps)
        ]
        schedule_sha = hashlib.sha256(dumps_strict_rfc8259(step_prompt_idxs).encode("utf-8")).hexdigest()
        dec_r_frozen = BatchedStaticRolloutDecoderV80(mod_r, tok_r, device=dev, vocab_tile_size=cfg.vocab_tile_size)
        syn_lut_r: Tensor | None = None
        tot_w = 0.0
        sum_full_kl = 0.0
        sum_coarse_kl = 0.0
        sum_within_kl = 0.0
        max_chain_err = 0.0
        chain_all_ok = True
        cls_w = [0.0] * 5
        cls_full = [0.0] * 5
        cls_within = [0.0] * 5
        try:
            syn_lut_r = build_syntax_class_lut_v80(
                raw_bytes_r, eos_token_id=getattr(tok_r, "eos_token_id", None), device=dev
            )
            with torch.no_grad():
                for idx_list in step_prompt_idxs:
                    sub_p = [roll_prompts[i] for i in idx_list]
                    rb = dec_r_frozen.generate_batch_rollouts(
                        sub_p, max_new_tokens=cfg.rollout_horizon, batch_size=bsz_roll,
                        preserve_order=True, merge_single_batch=True, decode_texts=False,
                    )["rollout_batches"][0]
                    ht = extract_hf_backbone_hidden_v80(
                        mod_d4, rb["input_ids"], attention_mask=rb["attention_mask"]
                    ).detach()
                    frozen_scored.append(_stage_batch_to_cpu_v80({**rb, "teacher_hidden": ht}))
                    hs = extract_hf_backbone_hidden_v80(mod_r, rb["input_ids"], attention_mask=rb["attention_mask"])
                    cls_b = classify_syntax_token_classes_v80(rb["target_ids"], class_lut=syn_lut_r)[0]
                    cm_flat = rb["completion_mask"].reshape(-1)
                    ch_b = compute_token_vs_byte_chain_decomp_v80(
                        hs.reshape(-1, int(hs.shape[-1])), ht.reshape(-1, int(ht.shape[-1])),
                        r_lm_w, d4_lm_w, bkt_r, b_student=r_lm_b, b_teacher=d4_lm_b,
                        row_mask=cm_flat, syntax_class_ids=cls_b.reshape(-1),
                        direction="rev_kl", row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                    )
                    w_b = float(cm_flat.to(torch.float64).clamp_min(0.0).sum().item())
                    tot_w += w_b
                    sum_full_kl += w_b * float(ch_b["full_kl_mean"].item())
                    sum_coarse_kl += w_b * float(ch_b["coarse_kl_mean"].item())
                    sum_within_kl += w_b * float(ch_b["within_tail_kl_mean"].item())
                    max_chain_err = max(max_chain_err, float(ch_b["chain_identity_err_max"].item()))
                    chain_all_ok = chain_all_ok and bool(ch_b["ok"].item())
                    for ci in range(5):
                        cw_i = float(ch_b["per_class"][ci]["weight_sum"].item())
                        cls_w[ci] += cw_i
                        cls_full[ci] += cw_i * float(ch_b["per_class"][ci]["full_kl"].item())
                        cls_within[ci] += cw_i * float(ch_b["per_class"][ci]["within_kl"].item())
                    del ht, hs, rb, cls_b, cm_flat, ch_b
        finally:
            try:
                dec_r_frozen.clear_graph_cache()
            finally:
                dec_r_frozen = None  # type: ignore[assignment]
                syn_lut_r = None
                _flush_cuda_cache()
        if not chain_all_ok:
            raise RuntimeError(f"D4 token-vs-byte chain-rule certification failed (max_err={max_chain_err})")
        full_kl_m = sum_full_kl / max(1.0, tot_w)
        coarse_kl_m = sum_coarse_kl / max(1.0, tot_w)
        within_kl_m = sum_within_kl / max(1.0, tot_w)
        f_hid_m = max(0.0, min(1.0, within_kl_m / full_kl_m)) if full_kl_m > 0.0 else 0.0
        per_cls_f_hid = {
            str(ci): (max(0.0, min(1.0, cls_within[ci] / cls_full[ci])) if cls_full[ci] > 0.0 else 0.0)
            for ci in range(5)
        }

        if d4_ver_recs:
            g4_b: list[Any] = []
            c4_b: list[Any] = []
            b_k = None
            try:
                g4_b, g4_st = make_balanced_stage1b_batches_v80(
                    [task_to_prompt_completion_v80(r["ref_task"]) for r in d4_ver_recs], tok_r,
                    batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 51,
                    max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
                    max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
                )
                c4_b, c4_st = make_balanced_stage1b_batches_v80(
                    [(r["prompt_header"], r["body"]) for r in d4_ver_recs], tok_r,
                    batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 51,
                    max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
                    max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
                )
                train_trunc_events += int(g4_st["truncation_events"]) + int(c4_st["truncation_events"])
                for arm_k, b_k, syn_w in (
                    ("G4", g4_b, cfg.syntax_anchor_weight),
                    ("C4_sft", c4_b, cfg.syntax_anchor_weight),
                    ("C4_no_anchor", c4_b, 0.0),
                ):
                    ads_k, rb_k = attach_full_input_lora_v80(
                        mod_r, r_sites, rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + 53
                    )
                    try:
                        train_stage1b_adapter_v80(
                            _fwd_r, ads_k, r_lm_w, prose_batches=prose_tr_batches, n_steps=cfg.n_train_steps,
                            eval_checkpoints=cfg.eval_checkpoints, peak_lr=cfg.learning_rate, min_lr=cfg.min_lr,
                            warmup_steps=cfg.warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective="native_ce",
                            code_batches=b_k, syntax_anchor_batches=syn_batches if syn_w > 0.0 else None,
                            syntax_anchor_weight=syn_w, lm_bias=r_lm_b,
                            row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                            owner_model=mod_r, selection_eval_fn=sel_eval_r_fn, poll_stop_fn=poll_stop_fn,
                        )
                        g_m = arm_passes.get("R") if arm_k == "G4" else arm_passes.get("G4")
                        eval_and_record_arm_fn(arm_k, g_all_p, g_m)
                    finally:
                        detach_full_input_lora_v80(rb_k)
                        ads_k = None  # type: ignore[assignment]
                        rb_k = None  # type: ignore[assignment]
                        _flush_cuda_cache()
            finally:
                g4_b.clear()
                c4_b.clear()
                b_k = None
                del g4_b, c4_b

        def _make_live_rollout_fn(
            dec_arm: BatchedStaticRolloutDecoderV80, need_byte_probs: bool
        ) -> Callable[[int], dict[str, Tensor]]:
            def _step_roll(s_idx: int) -> dict[str, Tensor]:
                sub_p = [roll_prompts[i] for i in step_prompt_idxs[s_idx % len(step_prompt_idxs)]]
                roll_out = dec_arm.generate_batch_rollouts(
                    sub_p, max_new_tokens=cfg.rollout_horizon, batch_size=bsz_roll,
                    preserve_order=True, merge_single_batch=True, decode_texts=False,
                )
                rb = roll_out["rollout_batches"][0]
                with torch.no_grad():
                    ht = extract_hf_backbone_hidden_v80(
                        mod_d4, rb["input_ids"], attention_mask=rb["attention_mask"]
                    ).detach()
                    if need_byte_probs:
                        pb_3d = _compute_tiled_donor_byte_probs_v80(
                            ht, d4_lm_w, bkt_r,  # type: ignore[arg-type]
                            d4_lm_b=d4_lm_b, row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                        )
                        out_d: dict[str, Tensor] = {**rb, "donor_byte_probs": pb_3d}
                        del ht
                    else:
                        out_d = {**rb, "teacher_hidden": ht}
                return out_d
            return _step_roll

        n_frozen_batches = len(frozen_scored)
        for arm_k, obj_k, live_mode in (
            ("K4", "token_rev_kl", "token"),
            ("K4_byte", "byte_rev_kl", "byte"),
            ("K4_frozen", "token_rev_kl_frozen", "frozen"),
        ):
            ads_k, rb_k = attach_full_input_lora_v80(
                mod_r, r_sites, rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + 61
            )
            dec_arm: BatchedStaticRolloutDecoderV80 | None = None
            roll_fn: Callable[[int], dict[str, Tensor]] | None = None
            try:
                if live_mode == "frozen":
                    def _frozen_roll(s_i: int) -> dict[str, Tensor]:
                        return _stage_batch_to_device_v80(frozen_scored[s_i % n_frozen_batches], dev)

                    roll_fn = _frozen_roll
                else:
                    dec_arm = BatchedStaticRolloutDecoderV80(
                        mod_r, tok_r, device=dev, vocab_tile_size=cfg.vocab_tile_size
                    )
                    roll_fn = _make_live_rollout_fn(dec_arm, live_mode == "byte")
                train_stage1b_adapter_v80(
                    _fwd_r, ads_k, r_lm_w, prose_batches=prose_tr_batches, n_steps=cfg.n_train_steps,
                    eval_checkpoints=cfg.eval_checkpoints, peak_lr=cfg.learning_rate, min_lr=cfg.min_lr,
                    warmup_steps=cfg.warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective=obj_k,
                    rollout_step_fn=roll_fn, teacher_lm_weight=d4_lm_w, teacher_lm_bias=d4_lm_b,
                    bucket_map=bkt_r, gkd_jsd_beta=cfg.gkd_jsd_beta,
                    syntax_anchor_batches=syn_batches, syntax_anchor_weight=cfg.syntax_anchor_weight,
                    lm_bias=r_lm_b, row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                    owner_model=mod_r, selection_eval_fn=sel_eval_r_fn, poll_stop_fn=poll_stop_fn,
                )
                # Fail-closed B07: NEVER substitute G_all when matched G4 is absent!
                eval_and_record_arm_fn(arm_k, g_all_p, arm_passes.get("G4"))
            finally:
                try:
                    if dec_arm is not None:
                        dec_arm.clear_graph_cache()
                finally:
                    detach_full_input_lora_v80(rb_k)
                    dec_arm = None
                    roll_fn = None
                    ads_k = None  # type: ignore[assignment]
                    rb_k = None  # type: ignore[assignment]
                    _flush_cuda_cache()
    finally:
        frozen_scored.clear()
        mod_d4 = None
        d4_info = None
        d4_lm_w = None
        d4_lm_b = None
        _flush_cuda_cache()
    return {
        "regime2": {
            "d4_tokenizer_parity": tok_check,
            "d4_eligibility": d4_elig,
            "d7_eligibility": d7_elig,
            "k4_step_prompt_schedule_sha256": schedule_sha,
            "k4_total_prompt_exposures": int(cfg.n_train_steps * bsz_roll),
            "d4_token_vs_byte_chain": {
                "n_batches_evaluated": n_frozen_batches,
                "full_kl_mean": float(full_kl_m),
                "coarse_kl_mean": float(coarse_kl_m),
                "within_tail_kl_mean": float(within_kl_m),
                "hidden_tail_frac": float(f_hid_m),
                "chain_identity_err_max": float(max_chain_err),
                "chain_certified_ok": bool(chain_all_ok),
                "per_class_hidden_tail_frac": per_cls_f_hid,
            },
        },
        "observables": {
            "d4_hidden_tail_kl_frac": float(f_hid_m),
            "d4_chain_identity_err_max": float(max_chain_err),
            "d4_verified_yield": float(d4_elig["verified_yield"]),
            "d4_novel_yield": float(d4_elig["donor_novel_yield"]),
            "d7_verified_yield": float(d7_elig["verified_yield"]),
            "d7_novel_yield": float(d7_elig["donor_novel_yield"]),
            "regime2_train_truncation_events": int(train_trunc_events),
        },
    }
