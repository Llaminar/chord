# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fail-closed staged-residency Stage 1B live-L4 & synthetic 2-regime orchestrator."""

from __future__ import annotations

import gc
import math
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.skill_discovery.byte_align import extract_token_raw_bytes_v80
from chord_v80.skill_discovery.config import verify_ozaki_fp64_env_v80
from chord_v80.skill_discovery.dev_manifest import (
    ALLOWED_SPLIT_KEYS_V80,
    build_synthetic_dev_manifest_v80,
    export_dev_only_manifest_v80,
    load_verified_dev_manifest_v80,
)
from chord_v80.skill_discovery.hf_hooks import extract_hf_backbone_hidden_v80
from chord_v80.skill_discovery.live_helpers import (
    default_hf_model_loader_v80,
    eval_completion_nll_per_byte_v80,
    resolve_immutable_hf_revision_v80,
    summarize_gpu_monitor_samples_v80,
    task_to_prompt_completion_v80,
)
from chord_v80.skill_discovery.stage1b.batched_rollout import (
    eval_tasks_batched_stage1b_v80 as _eval_tasks_batched_v80,
)
from chord_v80.skill_discovery.stage1b.config import (
    LOCKED_DEV_MANIFEST_SHA256_V80,
    PINNED_REVISIONS_STAGE1B_V80,
    Stage1BConfigV80,
    select_stage1b_admission_plan_v80,
    verify_triton_byte_gkd_digest_v80,
)
from chord_v80.skill_discovery.stage1b.evaluation import (
    assemble_stage1b_report_v80,
    classify_stage1b_outcome_v80,
    compute_paired_task_diagnostics_v80,
    evaluate_stage1b_discovery_gate_v80,
)
from chord_v80.skill_discovery.stage1b.full_input_adapter import (
    attach_full_input_lora_v80,
    detach_full_input_lora_v80,
    select_stage1b_placement_sites_v80,
)
from chord_v80.skill_discovery.stage1b.panels import (
    make_balanced_stage1b_batches_v80,
    pack_complete_code_buckets_v80,
    subdivide_stage1b_dev_manifest_v80,
)
from chord_v80.skill_discovery.stage1b.prose_trust_region import (
    ProseTrustRegionControllerV80,
    evaluate_selection_safeguards_v80,
)
from chord_v80.skill_discovery.stage1b.regime1_stage import run_regime1_tangent_stage_v80
from chord_v80.skill_discovery.stage1b.regime2_stage import run_regime2_behavioral_gkd_stage_v80
from chord_v80.skill_discovery.stage1b.tiled_token_kd import tiled_token_kd_loss_v80
from chord_v80.skill_discovery.stage1b.train_engine import (
    build_prose_train_batches_stage1b_v80 as _build_prose_train_batches_v80,
)
from chord_v80.skill_discovery.stage1b.train_engine import (
    build_syntax_anchor_batches_stage1b_v80 as _build_syntax_anchor_batches_v80,
)
from chord_v80.skill_discovery.stage1b.train_engine import (
    run_preservation_ablation_v80,
    train_stage1b_adapter_v80,
)
from chord_v80.skill_discovery.synthetic_models import (
    SyntheticByteTokenizerV80,
    SyntheticCausalModelV80,
    discover_decoder_projections_v80,
)
from chord_v80.skill_discovery.triton_byte_gkd import build_token_byte_bucket_map_v80
from chord_v80.skill_discovery.vocab_graph_cache import clear_vocab_cuda_graph_cache_v80


def _log_progress(stage: str, msg: str, t0: float) -> None:
    print(f"[Stage1B] stage={stage} elapsed={time.perf_counter() - t0:.1f}s {msg}", file=sys.stderr, flush=True)


def _write_partial(output_json: str | Path | None, payload: Mapping[str, Any]) -> None:
    if output_json is None:
        return
    p = Path(output_json)
    atomic_write_text(p.with_name(f"{p.name}.partial.json"), dumps_strict_rfc8259(dict(payload), indent=2) + "\n")


def run_stage1b_live_discovery_v80(
    *,
    dev_manifest_path: str | Path,
    base_hf: str = "Qwen/Qwen2.5-1.5B",
    recipient_hf: str = "Qwen/Qwen3.5-0.8B",
    d4_hf: str = "Qwen/Qwen3.5-4B",
    d7_hf: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    cfg: Stage1BConfigV80 | None = None,
    output_json: str | Path | None = None,
    expected_manifest_sha256: str | None = None,
    expected_content_hashes: Mapping[str, str] | None = None,
    model_loader: Callable[..., tuple[nn.Module, Any]] | None = None,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
    model_revisions: Mapping[str, str] | None = None,
    allow_cpu_for_unit_test: bool = False,
) -> dict[str, Any]:
    """Fail-closed staged-residency Stage 1B live-L4 orchestrator (zero functional_test access)."""
    c = cfg if cfg is not None else Stage1BConfigV80()
    c.validate()
    pin_check = verify_triton_byte_gkd_digest_v80()
    if not pin_check["ok"]:
        raise RuntimeError(f"Locked TRITON_BYTE_GKD_KERNEL_SRC digest mismatch: {pin_check}")
    if allow_cpu_for_unit_test and (model_loader is None or model_loader is default_hf_model_loader_v80):
        raise RuntimeError("allow_cpu_for_unit_test=True requires an explicit synthetic model_loader")
    if (not allow_cpu_for_unit_test) and (not torch.cuda.is_available()):
        raise RuntimeError(
            "Live Stage 1B skill discovery requires a CUDA GPU (AGENTS.md Rule 1: CPU live execution is prohibited)."
        )
    if c.strict_dev_hash_check and expected_manifest_sha256 is not None:
        if str(expected_manifest_sha256).strip().lower() != LOCKED_DEV_MANIFEST_SHA256_V80:
            raise ValueError(
                f"expected_manifest_sha256 {expected_manifest_sha256!r} does not match pinned "
                f"LOCKED_DEV_MANIFEST_SHA256_V80 {LOCKED_DEV_MANIFEST_SHA256_V80!r}"
            )
    if not allow_cpu_for_unit_test:
        if not c.strict_dev_hash_check:
            raise ValueError("Live Stage 1B discovery requires strict_dev_hash_check=True")
        has_full = expected_content_hashes is not None and set(expected_content_hashes.keys()) == ALLOWED_SPLIT_KEYS_V80
        if expected_manifest_sha256 is None and not has_full:
            raise ValueError("Live Stage 1B requires expected_manifest_sha256 or complete expected_content_hashes")

    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    ozaki = verify_ozaki_fp64_env_v80(strict_import_order=True)
    if dev.type == "cuda" and not ozaki["ok"]:
        raise RuntimeError(f"Rule 5 Ozaki FP64 environment/ordering invalid on CUDA: {ozaki}")

    eff_exp_sha = (
        expected_manifest_sha256
        if expected_manifest_sha256 is not None
        else (LOCKED_DEV_MANIFEST_SHA256_V80 if (c.strict_dev_hash_check and not allow_cpu_for_unit_test) else None)
    )
    manifest = load_verified_dev_manifest_v80(
        dev_manifest_path, strict_archived_hashes=c.strict_dev_hash_check,
        expected_manifest_sha256=eff_exp_sha, expected_content_hashes=expected_content_hashes,
    )
    if (not allow_cpu_for_unit_test) and (not bool(manifest["independently_authenticated"])):
        raise ValueError("Stage 1B manifest failed independent authentication")
    if (not allow_cpu_for_unit_test) and c.strict_dev_hash_check:
        if str(manifest["manifest_sha256"]).lower() != LOCKED_DEV_MANIFEST_SHA256_V80:
            got_m = manifest["manifest_sha256"]
            raise ValueError(
                f"Authenticated manifest SHA-256 {got_m!r} != pinned {LOCKED_DEV_MANIFEST_SHA256_V80!r}"
            )

    sub = subdivide_stage1b_dev_manifest_v80(
        manifest, seed=c.seed, source_train_n=c.source_train_n,
        source_sel_n=c.source_sel_n, prose_train_n=c.prose_train_n,
    )
    sp = sub["splits"]
    revs: dict[str, str] = {}
    for k, mid in (("base", base_hf), ("recipient", recipient_hf), ("d4", d4_hf), ("d7", d7_hf)):
        exp_r = (model_revisions.get(k) if model_revisions is not None else None) or (
            None if model_loader is not None else PINNED_REVISIONS_STAGE1B_V80.get(k)
        )
        revs[k] = "0" * 40 if (model_loader is not None and exp_r is None) else resolve_immutable_hf_revision_v80(
            mid, explicit_revision=exp_r
        )

    from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

    loader = model_loader if model_loader is not None else default_hf_model_loader_v80
    load_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    t0 = time.perf_counter()
    eval_bsz = min(8, max(1, len(sp["functional_val"])))

    with GPUMonitorThreadV80(
        interval_s=30.0, low_gpu_util_threshold_pct=c.low_gpu_util_threshold_pct, strict_stop_and_fix=True
    ) as monitor:
        def _poll_stop(step_i: int) -> None:
            if getattr(monitor, "stop_and_fix_triggered", False):
                raise RuntimeError(f"Rule 3 stop-and-fix triggered in Stage 1B (iter={step_i})")
            if float(time.perf_counter() - t0) > float(c.max_wall_sec):
                raise RuntimeError(f"Stage 1B wall-clock cap {c.max_wall_sec}s exceeded (iter={step_i})")

        _log_progress("recipient_baseline", f"loading {recipient_hf}", t0)
        mod_r, tok_r = loader(recipient_hf, device=dev, dtype=load_dt, revision=revs["recipient"])
        mod_r.eval()
        r_info = discover_decoder_projections_v80(mod_r)
        r_lm_w, r_lm_b = r_info["lm_head"].weight, getattr(r_info["lm_head"], "bias", None)
        raw_bytes_r = extract_token_raw_bytes_v80(tok_r, int(r_lm_w.shape[0]))
        bkt_r = build_token_byte_bucket_map_v80(tok_r, int(r_lm_w.shape[0]), device=dev)
        r_sites = select_stage1b_placement_sites_v80(mod_r, mode="ffn_primary", requested_layers=c.recip_ffn_layers)

        t_pilot = time.perf_counter()
        r_val_p, r_val_s, r_val_t, _ = _eval_tasks_batched_v80(
            mod_r, tok_r, sp["functional_val"], max_new_tokens=c.max_new_tokens,
            vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        t_eval_arm = float(time.perf_counter() - t_pilot)
        r_scr_p, _, _, _ = _eval_tasks_batched_v80(
            mod_r, tok_r, sp["donor_screen_val"], max_new_tokens=c.max_new_tokens,
            vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        _, r_sel_s, _, _ = _eval_tasks_batched_v80(
            mod_r, tok_r, sp["internal_val_sel"], max_new_tokens=c.max_new_tokens,
            vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        r_cal_p, _, _, _ = _eval_tasks_batched_v80(
            mod_r, tok_r, sp["recip_cal"], max_new_tokens=c.max_new_tokens,
            vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )

        wt2_val_pk = pack_complete_code_buckets_v80(
            [("", s) for s in sp["wt2_val"]], tok_r, device=dev, max_prompt_tokens=8,
            max_completion_tokens=128, append_eos=False, bucket_step=16, raw_bytes_map=raw_bytes_r,
        )
        prose_sel_pk = pack_complete_code_buckets_v80(
            [("", s) for s in sp["prose_sel"]], tok_r, device=dev, max_prompt_tokens=8,
            max_completion_tokens=128, append_eos=False, bucket_step=16, raw_bytes_map=raw_bytes_r,
        )
        diag_pk = pack_complete_code_buckets_v80(
            [task_to_prompt_completion_v80(t) for t in sp["internal_val_diag"]], tok_r, device=dev,
            max_prompt_tokens=c.max_prompt_tokens, max_completion_tokens=c.max_new_tokens,
            append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_r,
        )
        scr_r_pk = pack_complete_code_buckets_v80(
            [task_to_prompt_completion_v80(t) for t in sp["donor_screen_val"]], tok_r, device=dev,
            max_prompt_tokens=c.max_prompt_tokens, max_completion_tokens=c.max_new_tokens,
            append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_r,
        )
        with torch.no_grad():
            vt = c.vocab_tile_size
            wt2_val_base = eval_completion_nll_per_byte_v80(mod_r, wt2_val_pk, r_lm_w, r_lm_b, chunk_size=vt)
            prose_sel_base = eval_completion_nll_per_byte_v80(mod_r, prose_sel_pk, r_lm_w, r_lm_b, chunk_size=vt)
            diag_base = eval_completion_nll_per_byte_v80(mod_r, diag_pk, r_lm_w, r_lm_b, chunk_size=vt)
            scr_r_base = eval_completion_nll_per_byte_v80(mod_r, scr_r_pk, r_lm_w, r_lm_b, chunk_size=vt)
            d_r = int(wt2_val_base["hidden_seq"].shape[-1])
            wt2_ref_h = wt2_val_base["hidden_seq"][:, :-1, :].reshape(-1, d_r).detach()
            psel_ref_h = prose_sel_base["hidden_seq"][:, :-1, :].reshape(-1, d_r).detach()
            wt2_val_m = wt2_val_pk["completion_mask"][:, 1:].reshape(-1)
            psel_m = prose_sel_pk["completion_mask"][:, 1:].reshape(-1)

        peak_vram = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3) if dev.type == "cuda" else 0.0
        admission = select_stage1b_admission_plan_v80(
            t_fixed_sec=float(time.perf_counter() - t0),
            stage_unit_costs_sec={"eval_arm": (6 if c.regime == "full" else 4, t_eval_arm)},
            t_sandbox_sec=1.0, t_report_sec=1.0,
            optional_stage_costs_sec={
                "mixer_controls": 2.0 * t_eval_arm, "k7_byte": 2.0 * t_eval_arm,
                "short_ablations": 1.0 * t_eval_arm, "exploratory_alignments": 5.0,
            },
            measured_peak_vram_gib=peak_vram, cfg=c,
        )
        if not admission["admitted"]:
            raise RuntimeError(f"Stage 1B admission rejected: {admission['untestable_hypotheses']}")

        prose_tr_batches = _build_prose_train_batches_v80(
            mod_r, tok_r, sp["prose_train"], batch_size=c.prose_docs_per_step,
            lm_w=r_lm_w, lm_b=r_lm_b, vocab_tile_size=c.vocab_tile_size, device=dev,
        )
        syn_batches = _build_syntax_anchor_batches_v80(
            mod_r, tok_r, sp["recip_cal"][: min(16, len(sp["recip_cal"]))],
            batch_size=min(8, c.code_tasks_per_step), max_new_tokens=min(c.rollout_horizon, c.max_new_tokens),
            lm_w=r_lm_w, lm_b=r_lm_b, raw_bytes_map=raw_bytes_r, margin_cap=c.syntax_margin_cap,
            row_tile_size=c.row_tile_size, vocab_tile_size=c.vocab_tile_size,
            device=dev, sandbox_eval_fn=sandbox_eval_fn,
        )

        def _fwd_r(inp: Tensor, att: Tensor | None = None) -> Tensor:
            return extract_hf_backbone_hidden_v80(mod_r, inp, attention_mask=att)

        def _sel_eval_r(_step: int) -> dict[str, Any]:
            with torch.no_grad():
                pm = eval_completion_nll_per_byte_v80(mod_r, prose_sel_pk, r_lm_w, r_lm_b, chunk_size=c.vocab_tile_size)
                dm = eval_completion_nll_per_byte_v80(mod_r, diag_pk, r_lm_w, r_lm_b, chunk_size=c.vocab_tile_size)
                kl_s = float(
                    tiled_token_kd_loss_v80(
                        pm["hidden_seq"][:, :-1, :].reshape(-1, int(pm["hidden_seq"].shape[-1])), psel_ref_h,
                        r_lm_w, r_lm_w, b_student=r_lm_b, b_teacher=r_lm_b, row_mask=psel_m,
                        objective="fwd_kl", row_tile_size=c.row_tile_size, vocab_tile_size=c.vocab_tile_size,
                    ).item()
                )
            p_rat = math.exp(max(-50.0, min(50.0, pm["nll_per_token"] - prose_sel_base["nll_per_token"])))
            c_rat = math.exp(max(-50.0, min(50.0, dm["nll_per_token"] - diag_base["nll_per_token"])))
            sp_c, ss_c, _, _ = _eval_tasks_batched_v80(
                mod_r, tok_r, sp["internal_val_sel"], max_new_tokens=c.max_new_tokens,
                vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
            )
            n_inv = sum(1 for rs, cs in zip(r_sel_s, ss_c, strict=True) if rs and (not cs))
            sg = evaluate_selection_safeguards_v80(
                prose_kl_sel=kl_s, prose_ppl_ratio_sel=p_rat, newly_invalid_syntax_sel=n_inv,
                code_ppl_ratio_sel=c_rat, params_finite=True, kl_cap=c.prose_kl_sel_cap, ppl_cap=c.prose_ppl_sel_cap,
            )
            sg["sel_passed"] = sum(1 for x in sp_c if x)
            sg["selection_score"] = float(sg["sel_passed"]) - 0.1 * float(dm["nll_per_token"])
            return sg

        arm_diag: dict[str, dict[str, Any]] = {}
        arm_gates: dict[str, dict[str, Any]] = {}
        arm_passes: dict[str, int] = {"R": sum(1 for x in r_val_p if x)}
        arm_diag["R"] = compute_paired_task_diagnostics_v80(
            r_val_p, r_val_p, r_val_s, r_val_s, r_val_t, r_val_t, n_bootstrap=200, seed=c.seed
        )
        arm_gates["R"] = evaluate_stage1b_discovery_gate_v80(
            arm_name="R", candidate_passed=arm_passes["R"], pristine_passed=arm_passes["R"],
            g_all_passed=arm_passes["R"], g_matched_passed=arm_passes["R"],
            newly_invalid_syntax=0, prose_kl=0.0, prose_ppl_ratio=1.0, code_ppl_ratio=1.0, kl_verified=True, cfg=c,
        )

        def _eval_and_record(arm_name: str, g_all_p: int, g_matched_p: int | None) -> dict[str, Any]:
            c_p, c_s, c_t, _ = _eval_tasks_batched_v80(
                mod_r, tok_r, sp["functional_val"], max_new_tokens=c.max_new_tokens,
                vocab_tile_size=c.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
            )
            with torch.no_grad():
                pm = eval_completion_nll_per_byte_v80(mod_r, wt2_val_pk, r_lm_w, r_lm_b, chunk_size=c.vocab_tile_size)
                dm = eval_completion_nll_per_byte_v80(mod_r, diag_pk, r_lm_w, r_lm_b, chunk_size=c.vocab_tile_size)
                kl_val = float(
                    tiled_token_kd_loss_v80(
                        pm["hidden_seq"][:, :-1, :].reshape(-1, int(pm["hidden_seq"].shape[-1])), wt2_ref_h,
                        r_lm_w, r_lm_w, b_student=r_lm_b, b_teacher=r_lm_b, row_mask=wt2_val_m,
                        objective="fwd_kl", row_tile_size=c.row_tile_size, vocab_tile_size=c.vocab_tile_size,
                    ).item()
                )
            p_rat = math.exp(max(-50.0, min(50.0, pm["nll_per_token"] - wt2_val_base["nll_per_token"])))
            c_rat = math.exp(max(-50.0, min(50.0, dm["nll_per_token"] - diag_base["nll_per_token"])))
            diag = compute_paired_task_diagnostics_v80(
                r_val_p, c_p, r_val_s, c_s, r_val_t, c_t, n_bootstrap=200, seed=c.seed
            )
            gate = evaluate_stage1b_discovery_gate_v80(
                arm_name=arm_name, candidate_passed=diag["cand_passed"], pristine_passed=arm_passes["R"],
                g_all_passed=g_all_p, g_matched_passed=g_matched_p, newly_invalid_syntax=diag["newly_invalid_syntax"],
                prose_kl=kl_val, prose_ppl_ratio=p_rat, code_ppl_ratio=c_rat, kl_verified=math.isfinite(kl_val), cfg=c,
            )
            arm_diag[arm_name], arm_gates[arm_name], arm_passes[arm_name] = diag, gate, int(diag["cand_passed"])
            return {"diag": diag, "gate": gate}

        _log_progress("recipient_g_all", "training G_all broad gold control", t0)
        g_all_batches, g_all_stats = make_balanced_stage1b_batches_v80(
            [task_to_prompt_completion_v80(t) for t in sp["cal_all"]], tok_r,
            batch_size=c.code_tasks_per_step, device=dev, seed=c.seed,
            max_prompt_tokens=c.max_prompt_tokens, max_completion_tokens=c.max_new_tokens,
            max_scored_positions=c.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
            fail_on_truncation=bool(c.strict_dev_hash_check and not allow_cpu_for_unit_test),
        )
        ads_g, rb_g = attach_full_input_lora_v80(mod_r, r_sites, rank=c.rank, tc_rank_pad=c.tc_rank_pad, seed=c.seed)
        ablation_rep: dict[str, Any] | None = None
        try:
            if admission["run_short_ablations"]:
                ablation_rep = run_preservation_ablation_v80(
                    _fwd_r, ads_g, r_lm_w, code_batches=g_all_batches,
                    prose_batches_8=prose_tr_batches[:1], prose_batches_rot=prose_tr_batches,
                    syntax_anchor_batches=syn_batches, selection_eval_fn=_sel_eval_r,
                    n_steps=min(12, c.n_train_steps), peak_lr=c.learning_rate, min_lr=c.min_lr,
                    warmup_steps=min(2, c.warmup_steps), syntax_anchor_weight=c.syntax_anchor_weight,
                    lm_bias=r_lm_b, row_tile_size=c.row_tile_size, vocab_tile_size=c.vocab_tile_size, owner_model=mod_r,
                )
            train_stage1b_adapter_v80(
                _fwd_r, ads_g, r_lm_w, prose_batches=prose_tr_batches, n_steps=c.n_train_steps,
                eval_checkpoints=c.eval_checkpoints, peak_lr=c.learning_rate, min_lr=c.min_lr,
                warmup_steps=c.warmup_steps, grad_clip_norm=c.grad_clip_norm, objective="native_ce",
                code_batches=g_all_batches, syntax_anchor_batches=syn_batches,
                syntax_anchor_weight=c.syntax_anchor_weight,
                prose_controller=ProseTrustRegionControllerV80(
                    kl_target=c.prose_kl_train_target, ppl_ratio_cap=c.prose_ppl_train_cap,
                    lambda_init=c.prose_dual_init, dual_max=c.prose_dual_max, dual_step=c.prose_dual_step,
                ),
                lm_bias=r_lm_b, row_tile_size=c.row_tile_size, vocab_tile_size=c.vocab_tile_size,
                owner_model=mod_r, selection_eval_fn=_sel_eval_r, poll_stop_fn=_poll_stop,
            )
            _eval_and_record("G_all", arm_passes["R"], arm_passes["R"])
        finally:
            detach_full_input_lora_v80(rb_g)
        g_all_p = arm_passes["G_all"]
        _write_partial(output_json, {"stage": "g_all_done", "arm_passes": arm_passes})

        obs_ledger: dict[str, Any] = {
            "g_all_train_truncation_events": int(g_all_stats["truncation_events"]),
            "active_trainable_params_per_arm": sum(
                c.rank * (
                    int(getattr(r_info["sites"][li]["ffn_parent"], r_info["sites"][li]["ffn_attr"]).weight.shape[1])
                    + int(getattr(r_info["sites"][li]["ffn_parent"], r_info["sites"][li]["ffn_attr"]).weight.shape[0])
                )
                for li, _ in r_sites
            ),
        }
        source_stage_rep: dict[str, Any] | None = None
        regime1_rep: dict[str, Any] | None = None
        regime2_rep: dict[str, Any] | None = None
        source_identity_ok = True

        if c.regime in ("full", "regime1"):
            _log_progress("regime1", f"running tangent transport ({base_hf} -> {recipient_hf})", t0)
            r1 = run_regime1_tangent_stage_v80(
                mod_r=mod_r, tok_r=tok_r, r_lm_w=r_lm_w, r_lm_b=r_lm_b, raw_bytes_r=raw_bytes_r, r_sites=r_sites,
                sp=sp, prose_sel_pk=prose_sel_pk, diag_pk=diag_pk, prose_tr_batches=prose_tr_batches,
                syn_batches=syn_batches, loader=loader, base_hf=base_hf, base_rev=revs["base"],
                dev=dev, load_dt=load_dt, cfg=c, eval_bsz=eval_bsz, g_all_p=g_all_p,
                run_exploratory_alignments=admission["run_exploratory_alignments"],
                eval_tasks_fn=_eval_tasks_batched_v80, build_prose_fn=_build_prose_train_batches_v80,
                sel_eval_r_fn=_sel_eval_r, eval_and_record_arm_fn=_eval_and_record,
                arm_diag=arm_diag, arm_gates=arm_gates, arm_passes=arm_passes,
                poll_stop_fn=_poll_stop, sandbox_eval_fn=sandbox_eval_fn,
            )
            source_stage_rep, regime1_rep = r1["source_stage"], r1["regime1"]
            source_identity_ok = bool(r1["source_identity_ok"])
            obs_ledger.update(r1["observables"])
            _write_partial(output_json, {"stage": "regime1_done", "arm_passes": arm_passes})

        if c.regime in ("full", "regime2"):
            _log_progress("regime2", f"running strong-donor SFT & on-policy GKD ({d7_hf}, {d4_hf})", t0)
            r2 = run_regime2_behavioral_gkd_stage_v80(
                mod_r=mod_r, tok_r=tok_r, r_lm_w=r_lm_w, r_lm_b=r_lm_b, raw_bytes_r=raw_bytes_r, bkt_r=bkt_r,
                r_sites=r_sites, sp=sp, scr_r_pk=scr_r_pk, r_scr_p=r_scr_p, r_cal_p=r_cal_p,
                r_scr_nll_per_byte=scr_r_base["nll_per_byte"], prose_tr_batches=prose_tr_batches,
                syn_batches=syn_batches, loader=loader, d4_hf=d4_hf, d4_rev=revs["d4"], d7_hf=d7_hf, d7_rev=revs["d7"],
                dev=dev, load_dt=load_dt, cfg=c, eval_bsz=eval_bsz, g_all_p=g_all_p,
                eval_tasks_fn=_eval_tasks_batched_v80, sel_eval_r_fn=_sel_eval_r,
                eval_and_record_arm_fn=_eval_and_record, arm_passes=arm_passes,
                poll_stop_fn=_poll_stop, sandbox_eval_fn=sandbox_eval_fn,
                allow_synthetic_probe_fallback=bool(allow_cpu_for_unit_test),
                recip_rev=revs["recipient"],
            )
            regime2_rep = r2["regime2"]
            obs_ledger.update(r2["observables"])
            _write_partial(output_json, {"stage": "regime2_done", "arm_passes": arm_passes})

        clear_vocab_cuda_graph_cache_v80()
        mod_r = None  # type: ignore[assignment]
        r_info = None  # type: ignore[assignment]
        r_lm_w = None  # type: ignore[assignment]
        r_lm_b = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gpu_tel = summarize_gpu_monitor_samples_v80(
            monitor.samples, low_gpu_util_threshold_pct=c.low_gpu_util_threshold_pct,
            explicit_alert=bool(getattr(monitor, "stop_and_fix_triggered", False)),
        )

    diagnosis = classify_stage1b_outcome_v80(
        source_elig=None if source_stage_rep is None else source_stage_rep["eligibility"],
        source_identity_ok=source_identity_ok, arm_gates=arm_gates, arm_passes=arm_passes,
        synthetic_verification_only=bool(allow_cpu_for_unit_test),
    )
    report = assemble_stage1b_report_v80(
        cfg=c, manifest_sha256=str(manifest["manifest_sha256"]),
        exposure_ledger=sub["exposure_ledger"], admission_plan=admission,
        source_stage=source_stage_rep, regime1_results=regime1_rep, regime2_results=regime2_rep,
        ablation_results=ablation_rep, arm_gates=arm_gates, arm_diagnostics=arm_diag,
        observable_ledger=obs_ledger, diagnosis=diagnosis, gpu_telemetry=gpu_tel,
        total_wall_sec=float(time.perf_counter() - t0),
        synthetic_verification_only=bool(allow_cpu_for_unit_test), dataset_splits=manifest["splits"],
    )
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(report, indent=2) + "\n")
    return report


def run_stage1b_synthetic_discovery_v80(
    *,
    regime: str = "full",
    device: str = "cpu",
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministic end-to-end synthetic 2-regime Stage 1B CI verification (zero live HF weights)."""
    man = build_synthetic_dev_manifest_v80(n_cal=8, n_int=4, n_donor=4, n_val=4)
    tok_shared = SyntheticByteTokenizerV80(vocab_size=130, offset=0)
    tok_d7 = SyntheticByteTokenizerV80(vocab_size=134, offset=5)

    def _syn_loader(mid: str, *, device: torch.device, dtype: torch.dtype, revision: str) -> tuple[nn.Module, Any]:
        specs = {
            "syn_d4": (130, 12, 20, [True, False, True, False], 4, tok_shared),
            "syn_d7": (134, 12, 20, [False, False, False, False], 7, tok_d7),
            "syn_base": (134, 10, 16, [False, False, False, False], 1, tok_d7),
        }
        v_s, d_m, d_f, gdn, sd, tk = specs.get(mid, (130, 8, 16, [True, False, True, False], 2, tok_shared))
        return SyntheticCausalModelV80(v_s, d_m, d_f, gdn, seed=sd).to(device=device, dtype=dtype), tk

    def _syn_sb(hdr: str, _gen: str, task: Mapping[str, Any]) -> tuple[bool, bool, str]:
        tid_s = str(task.get("task_id", "0"))
        return (sum(ord(ch) for ch in tid_s) % 2 == 0), True, f"{hdr}    return 0\n"

    cfg_s = Stage1BConfigV80(
        regime=regime, rank=2, tc_rank_pad=4, source_ffn_layers=(1, 3), recip_ffn_layers=(1, 3),
        n_train_steps=2, code_tasks_per_step=2, prose_docs_per_step=2, eval_checkpoints=(0, 2), warmup_steps=1,
        source_n_train_steps=2, source_batch_size=2, source_warmup_steps=1,
        source_train_n=4, source_sel_n=2, prose_train_n=4,
        rollout_horizon=4, max_new_tokens=4, max_prompt_tokens=32,
        row_tile_size=8, vocab_tile_size=32, exact_gram_dim_limit=32,
        dose_grid=(0.003, 0.01), tangent_alphas=(0.0, 0.5, 1.0),
        strict_dev_hash_check=False, enable_short_ablations=(regime == "full"),
    )
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "syn_stage1b_manifest.json"
        export_dev_only_manifest_v80(
            cal_train=man["splits"]["cal_train"],
            internal_val=man["splits"]["internal_val_sel"] + man["splits"]["internal_val_diag"],
            donor_screen_val=man["splits"]["donor_screen_val"],
            functional_val=man["splits"]["functional_val"],
            wt2_train=man["splits"]["wt2_train"], wt2_val=man["splits"]["wt2_val"], output_path=mp,
        )
        return run_stage1b_live_discovery_v80(
            dev_manifest_path=mp, base_hf="syn_base", recipient_hf="syn_recip",
            d4_hf="syn_d4", d7_hf="syn_d7", cfg=cfg_s, output_json=output_json,
            model_loader=_syn_loader, sandbox_eval_fn=_syn_sb, allow_cpu_for_unit_test=True,
        )
