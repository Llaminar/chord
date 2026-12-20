# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Preregistered 9-arm functional coding skill-transfer trial orchestrator & live HF launcher."""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.skill_porting.backbone import (
    get_decoder_layers_v73,
    get_lm_head_weights_v73,
    match_relative_layer_indices_v73,
)
from chord_v80.skill_porting.batched_decode import capture_endpoint_batched_v80
from chord_v80.skill_porting.bijection import build_shared_vocab_bijection_v73
from chord_v80.skill_porting.chunked_eval import evaluate_full_vocab_ppl_fast_v80
from chord_v80.skill_porting.config import (
    FUNCTIONAL_SKILL_TRIAL_SCHEMA_V80,
    NineArmTrialConfigV80,
    RealCodePortConfigV73,
    _ur12_tolerance_for_dtype,
    load_v73_transport_deps,
)
from chord_v80.skill_porting.dataset_splits import (
    MBPP_PINNED_REVISION_V80,
    partition_disjoint_mbpp_splits_v80,
)
from chord_v80.skill_porting.prompts import (
    _format_mbpp_prompt,
    _pack_token_batches,
    _slice_code_prefixes,
    _slice_prose_prefixes,
    _tokenize_prompt_pair_aligned,
)
from chord_v80.skill_porting.random_controls import build_matched_random_control_v80
from chord_v80.skill_porting.recipient_control import (
    capture_ffn_weights_v80,
    extract_real_intervention_budget_v80,
    fit_recipient_only_matched_v80,
    hash_arm_state_v80,
    restore_ffn_weights_v80,
)
from chord_v80.skill_porting.stage1_ffn import graft_multilayer_ffn_protected_v73
from chord_v80.skill_porting.stage2_adapter import (
    export_large_k_adapter_metrics_v73,
    fit_large_k_shared_code_adapter_v73,
)
from chord_v80.skill_porting.stats_eval import evaluate_nine_arm_statistics_v80
from chord_v80.skill_porting.validation_gate import (
    evaluate_donor_eligibility_v80,
    evaluate_tasks_batched_v80,
    evaluate_validation_acceptance_gate_v80,
    run_live_hf_nine_arm_trial_v80,  # noqa: F401
)


def _tok_id_set(tok_pairs: Sequence[tuple[torch.Tensor, torch.Tensor | None]]) -> set[tuple[int, ...]]:
    return {tuple(int(x) for x in pair[0][0].tolist()) for pair in tok_pairs}


def _filter_leaking_code_prefixes_v80(
    prefixes: Sequence[str],
    forbidden_tasks: Sequence[Mapping[str, Any]],
    *,
    tok_a: Any | None = None,
    tok_b: Any | None = None,
) -> list[str]:
    """Drop any calibration/val text matching a test formatted header by text OR token IDs (B04)."""
    forbidden_hdrs: list[str] = []
    forb_a: set[tuple[int, ...]] = set()
    forb_b: set[tuple[int, ...]] = set()
    def _tok_ids(tok: Any, text: str) -> tuple[int, ...]:
        return tuple(int(x) for x in tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist())

    for task in forbidden_tasks:
        hdr, _ = _format_mbpp_prompt(task)
        norm_hdr = " ".join(hdr.strip().split())
        if len(norm_hdr) >= 12:
            forbidden_hdrs.append(norm_hdr)
        if tok_a is not None:
            ids_a = _tok_ids(tok_a, hdr)
            if len(ids_a) > 0:
                forb_a.add(ids_a)
        if tok_b is not None:
            ids_b = _tok_ids(tok_b, hdr)
            if len(ids_b) > 0:
                forb_b.add(ids_b)
    kept: list[str] = []
    for p in prefixes:
        norm_p = " ".join(p.strip().split())
        if any((h in norm_p) or (norm_p in h) for h in forbidden_hdrs):
            continue
        if tok_a is not None and _tok_ids(tok_a, p) in forb_a:
            continue
        if tok_b is not None and _tok_ids(tok_b, p) in forb_b:
            continue
        kept.append(p)
    return kept


def _compact_task_rows_v80(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "task_id": r["task_id"], "prompt_sha256": r["prompt_sha256"],
            "completion_sha256": r["completion_sha256"], "syntax_valid": bool(r["syntax_valid"]),
            "passed": bool(r["passed"]), "timed_out": bool(r["timed_out"]),
            "error_type": r["error_type"], "generated_tokens": int(r["generated_tokens"]),
        }
        for r in rows
    ]


@torch.no_grad()
def run_nine_arm_skill_trial_v80(
    mod_a: nn.Module,
    mod_b: nn.Module,
    tok_a: Any,
    tok_b: Any,
    *,
    mbpp_full_train: Sequence[Mapping[str, Any]],
    mbpp_full_val: Sequence[Mapping[str, Any]],
    mbpp_san_val: Sequence[Mapping[str, Any]],
    mbpp_san_test: Sequence[Mapping[str, Any]],
    wt_train: Sequence[str],
    wt_val: Sequence[str],
    source_hf: str,
    target_hf: str,
    cfg: RealCodePortConfigV73,
    trial_cfg: NineArmTrialConfigV80 | None = None,
    mbpp_full_test: Sequence[Mapping[str, Any]] = (),
    extra_test_tasks: Sequence[Mapping[str, Any]] = (),
    n_fit: int = 128,
    n_val: int = 64,
    eval_ppl_tokens: int = 8192,
    seq_len: int = 256,
    output_json: str | None = None,
    seed: int = 20260703,
    load_sec: float = 0.0,
    load_dtype: torch.dtype | None = None,
    gpu_telemetry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the preregistered 9-arm 200+-problem functional skill-transfer trial with:
    - Closed-loop donor eligibility & validation gating (B01),
    - Independent full-vocab vs event-space UR12 check (B02),
    - Unique-component confirmatory evaluation & anti-leakage prefix filtering (B03/B04),
    - Deployed common-input control matching verification (B05/B06),
    - Transactional outer ``try ... finally`` recipient weight restoration (B07),
    - Disjoint Stage 2 internal diagnostic split (N04) & un-double-hashed provenance (B14)."""
    t_start = time.perf_counter()
    t_cfg = NineArmTrialConfigV80() if trial_cfg is None else trial_cfg
    t_cfg.validate()
    usp73, _ = load_v73_transport_deps()
    w_a, _ = get_lm_head_weights_v73(mod_a)
    w_b, b_b = get_lm_head_weights_v73(mod_b)
    dev = w_b.device
    load_dt = w_b.dtype if load_dtype is None else load_dtype
    v_a, v_b, d_b = int(w_a.shape[0]), int(w_b.shape[0]), int(w_b.shape[1])
    src_layers = get_decoder_layers_v73(mod_a)
    tgt_layers = get_decoder_layers_v73(mod_b)
    cfg.validate(
        source_vocab_size=v_a, target_vocab_size=v_b, target_hidden_size=d_b, target_num_layers=len(tgt_layers)
    )

    splits = partition_disjoint_mbpp_splits_v80(
        mbpp_full_train=mbpp_full_train, mbpp_full_val=mbpp_full_val,
        mbpp_san_val=mbpp_san_val, mbpp_san_test=mbpp_san_test, mbpp_full_test=mbpp_full_test,
        min_test_tasks=t_cfg.min_test_tasks, max_test_tasks=t_cfg.max_test_tasks,
        historical_eval_ids=t_cfg.historical_eval_ids, extra_test_tasks=extra_test_tasks,
    )

    # N04 + B04a: Disjoint stage_val/stage_diag AND filter leaking docs BEFORE bijection vocab selection!
    n_iv = len(splits.internal_val)
    n_iv_half = max(1, n_iv // 2)
    stage_val_docs = _filter_leaking_code_prefixes_v80(
        [str(r["code"]) for r in splits.internal_val[:n_iv_half]], splits.functional_test, tok_a=tok_a, tok_b=tok_b
    )
    stage_diag_docs = _filter_leaking_code_prefixes_v80(
        [str(r["code"]) for r in splits.internal_val[n_iv_half:]], splits.functional_test, tok_a=tok_a, tok_b=tok_b
    ) or stage_val_docs
    code_fit_docs = _filter_leaking_code_prefixes_v80(
        [str(r["code"]) for r in splits.cal_train], splits.functional_test, tok_a=tok_a, tok_b=tok_b
    )

    bij = build_shared_vocab_bijection_v73(
        tok_a, tok_b, source_vocab_size=v_a, target_vocab_size=v_b,
        k_events=cfg.k_shared_code_tokens, code_corpus_texts=code_fit_docs, device=dev,
    )
    ev_a, ev_b = bij["source_event_ids"], bij["target_event_ids"]

    code_fit_p = _filter_leaking_code_prefixes_v80(
        _slice_code_prefixes(code_fit_docs, n_fit, seed), splits.functional_test, tok_a=tok_a, tok_b=tok_b
    )
    code_val_p = _filter_leaking_code_prefixes_v80(
        _slice_code_prefixes(stage_val_docs, n_val, seed + 1, exclude_prefixes=set(code_fit_p)),
        splits.functional_test, tok_a=tok_a, tok_b=tok_b,
    )
    code_diag_p = _filter_leaking_code_prefixes_v80(
        _slice_code_prefixes(
            stage_diag_docs, max(4, n_val // 2), seed + 2, exclude_prefixes=set(code_fit_p) | set(code_val_p)
        ),
        splits.functional_test, tok_a=tok_a, tok_b=tok_b,
    )
    base_fit_p = _slice_prose_prefixes(wt_train, max(1, len(code_fit_p)), seed=seed)
    base_val_p = _slice_prose_prefixes(wt_val, max(1, len(code_val_p)), seed=seed + 1, exclude_prefixes=set(base_fit_p))
    base_diag_p = _slice_prose_prefixes(
        wt_val, max(1, len(code_diag_p)), seed=seed + 2, exclude_prefixes=set(base_fit_p) | set(base_val_p)
    )

    used_p: set[str] = set()
    used_s: set[tuple[int, ...]] = set()
    used_t: set[tuple[int, ...]] = set()

    def _align(
        c_ps: Sequence[str], b_ps: Sequence[str], *, require_len2: bool = False
    ) -> tuple[list[Any], list[Any], int]:
        sc_a, sc_b, kc = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, c_ps, exclude_prompts=used_p, exclude_src_ids=used_s, exclude_tgt_ids=used_t
        )
        if require_len2:
            keep = [i for i in range(len(sc_b)) if int(sc_b[i][0].shape[1]) >= 2]
            sc_a, sc_b, kc = [sc_a[i] for i in keep], [sc_b[i] for i in keep], [kc[i] for i in keep]
        sb_a, sb_b, kb = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, b_ps, exclude_prompts=used_p | set(kc),
            exclude_src_ids=used_s | _tok_id_set(sc_a), exclude_tgt_ids=used_t | _tok_id_set(sc_b),
        )
        n_s = min(len(sc_a), len(sb_a))
        if n_s < 1:
            raise RuntimeError("Aligned split has zero valid skill/base prompt pairs")
        oa, ob = sc_a[:n_s] + sb_a[:n_s], sc_b[:n_s] + sb_b[:n_s]
        used_p.update(kc[:n_s] + kb[:n_s])
        used_s.update(_tok_id_set(oa))
        used_t.update(_tok_id_set(ob))
        return oa, ob, n_s

    src_fit_tok, tgt_fit_tok, n_sf = _align(code_fit_p, base_fit_p, require_len2=True)
    src_val_tok, tgt_val_tok, n_sv = _align(code_val_p, base_val_p)
    src_diag_tok, tgt_diag_tok, n_sd = _align(code_diag_p, base_diag_p)

    val_prose_batches = _pack_token_batches(tok_b, wt_val, seq_len=seq_len, target_tokens=eval_ppl_tokens)
    val_code_batches = _pack_token_batches(
        tok_b, stage_val_docs, seq_len=seq_len, target_tokens=min(eval_ppl_tokens, 4096)
    )

    layer_pairs = match_relative_layer_indices_v73(len(src_layers), len(tgt_layers), cfg.num_graft_layers)
    graft_layer_idxs = [l_b for l_b, _ in layer_pairs]
    pristine_ffn_snap = capture_ffn_weights_v80(mod_b, graft_layer_idxs)
    before_artifact_sha = hash_arm_state_v80(mod_b, graft_layer_idxs, None)

    eval_kw = dict(
        max_new_tokens=cfg.max_new_tokens, batch_size=t_cfg.decode_batch_size,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb,
        vocab_chunk_size=cfg.vocab_chunk_size, sync_check_interval=t_cfg.sync_check_interval,
        sandbox_workers=t_cfg.sandbox_workers, use_cuda_graph=t_cfg.use_cuda_graph,
    )

    keep_real_weights_on_exit = False
    real_ffn_snap: dict[int, torch.Tensor] | None = None
    try:
        pristine_val_cap = capture_endpoint_batched_v80(
            mod_b, tgt_val_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        ppl_kw = dict(vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size)
        before_val_prose_ppl = float(evaluate_full_vocab_ppl_fast_v80(mod_b, val_prose_batches, **ppl_kw)["ppl"].item())
        before_val_code_ppl = float(evaluate_full_vocab_ppl_fast_v80(mod_b, val_code_batches, **ppl_kw)["ppl"].item())

        donor_screen_res = evaluate_tasks_batched_v80(mod_a, tok_a, splits.donor_screen_val, **eval_kw)
        before_screen_res = evaluate_tasks_batched_v80(mod_b, tok_b, splits.donor_screen_val, **eval_kw)
        donor_elig = evaluate_donor_eligibility_v80(donor_screen_res, before_screen_res)
        before_fval_res = evaluate_tasks_batched_v80(mod_b, tok_b, splits.functional_val, **eval_kw)
        print(
            f"[skill_porting] baseline+donor_screen done ({time.perf_counter() - t_start:.1f}s) "
            f"donor_eligible={donor_elig['donor_eligible']}",
            file=sys.stderr, flush=True,
        )

        src_val_cap = capture_endpoint_batched_v80(
            mod_a, src_val_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        src_diag_cap = capture_endpoint_batched_v80(
            mod_a, src_diag_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        ffn_report = graft_multilayer_ffn_protected_v73(
            mod_a, mod_b, source_fit_prompts=src_fit_tok, target_fit_prompts=tgt_fit_tok, n_skill_fit=n_sf,
            target_val_prompts=tgt_val_tok, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=n_sv,
            target_val_base_ppl_batches=val_prose_batches, source_event_ids=ev_a, target_event_ids=ev_b, cfg=cfg,
        )
        print(
            f"[skill_porting] stage1_ffn done ({time.perf_counter() - t_start:.1f}s) "
            f"accepted={ffn_report['layers_accepted']}/{ffn_report['layers_attempted']}",
            file=sys.stderr, flush=True,
        )
        src_fit_cap = capture_endpoint_batched_v80(
            mod_a, src_fit_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        tgt_fit_cap = capture_endpoint_batched_v80(
            mod_b, tgt_fit_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        tgt_val_cap = capture_endpoint_batched_v80(
            mod_b, tgt_val_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        tgt_diag_cap = capture_endpoint_batched_v80(
            mod_b, tgt_diag_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size, batch_size=t_cfg.decode_batch_size
        )
        raw_s2 = fit_large_k_shared_code_adapter_v73(
            src_fit_cap["final_hidden"], tgt_fit_cap["final_hidden"],
            src_fit_cap["event_logits"], tgt_fit_cap["event_logits"], n_sf,
            tgt_val_cap["final_hidden"], src_val_cap["event_logits"], tgt_val_cap["event_logits"], n_sv,
            tgt_diag_cap["final_hidden"], src_diag_cap["event_logits"], tgt_diag_cap["event_logits"], n_sd,
            ev_b, v_b, cfg,
        )
        real_adapter = raw_s2["adapter"]
        s2_metrics = export_large_k_adapter_metrics_v73(raw_s2, cfg)

        # B02: Independent full-vocab vs event-space UR12 check on BOTH Stage-2 validation AND diag states!
        def _ur12_check(h_base: torch.Tensor, ev_kl: float | None) -> dict[str, Any]:
            res = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
                h_base, w_b, h_base, w_b, ref_bias=b_b, cand_bias=b_b, event_token_ids=ev_b,
                event_delta_logits=real_adapter.delta_event_logits(h_base),
                vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
            )
            f_kl = float(res["kl"].item())
            diff = abs(f_kl - ev_kl) if (math.isfinite(f_kl) and ev_kl is not None and math.isfinite(ev_kl)) else None
            tol = _ur12_tolerance_for_dtype(w_b.dtype, f_kl, ev_kl)
            return {
                "full_vocab_kl": f_kl if math.isfinite(f_kl) else None, "event_kl": ev_kl,
                "abs_diff": diff, "ur12_tol": tol, "passed": bool(diff is not None and diff <= tol),
            }

        ur12_val = _ur12_check(tgt_val_cap["final_hidden"][n_sv:], s2_metrics["val_base_kl_post"])
        ur12_diag = _ur12_check(tgt_diag_cap["final_hidden"][n_sd:], s2_metrics["test_base_kl_post"])
        ur12_verified = bool(s2_metrics["certificate_valid"] and ur12_val["passed"] and ur12_diag["passed"])

        # Combined Stage 1 + Stage 2 full-vocab prose KL against ORIGINAL pristine recipient
        comb_kl_res = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
            pristine_val_cap["final_hidden"][n_sv:], w_b, tgt_val_cap["final_hidden"][n_sv:], w_b,
            ref_bias=b_b, cand_bias=b_b, event_token_ids=ev_b,
            event_delta_logits=real_adapter.delta_event_logits(tgt_val_cap["final_hidden"][n_sv:]),
            vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
        )
        combined_prose_kl = float(comb_kl_res["kl"].item())
        real_val_prose_ppl = float(
            evaluate_full_vocab_ppl_fast_v80(mod_b, val_prose_batches, adapter=real_adapter, **ppl_kw)["ppl"].item()
        )
        real_val_code_ppl = float(
            evaluate_full_vocab_ppl_fast_v80(mod_b, val_code_batches, adapter=real_adapter, **ppl_kw)["ppl"].item()
        )
        real_fval_res = evaluate_tasks_batched_v80(mod_b, tok_b, splits.functional_val, adapter=real_adapter, **eval_kw)
        val_gate = evaluate_validation_acceptance_gate_v80(
            before_val_results=before_fval_res, candidate_val_results=real_fval_res,
            combined_prose_kl=combined_prose_kl, before_prose_ppl=before_val_prose_ppl,
            candidate_prose_ppl=real_val_prose_ppl, before_code_ppl=before_val_code_ppl,
            candidate_code_ppl=real_val_code_ppl, ur12_verified=ur12_verified, trial_cfg=t_cfg,
        )
        print(
            f"[skill_porting] stage2+val_gate done ({time.perf_counter() - t_start:.1f}s) "
            f"val_accepted={val_gate['accepted']} ur12={ur12_verified}",
            file=sys.stderr, flush=True,
        )

        real_ffn_snap = capture_ffn_weights_v80(mod_b, graft_layer_idxs)
        real_artifact_sha = hash_arm_state_v80(mod_b, graft_layer_idxs, real_adapter)
        budget = extract_real_intervention_budget_v80(
            pristine_ffn_snap, mod_b, real_adapter, tgt_fit_cap["final_hidden"][:n_sf],
            jacobi_sweeps=cfg.jacobi_sweeps, eig_tol=cfg.eig_tol,
        )

        # B01: Closed-loop gating — prequalify ALL upstream gates & controls BEFORE opening functional_test!
        gate_block_reasons: list[str] = []
        if not donor_elig["donor_eligible"]:
            gate_block_reasons.append("donor_ineligible")
        if not val_gate["accepted"]:
            gate_block_reasons.extend(f"val_gate:{r}" for r in val_gate["rejection_reasons"])
        if budget["budget_is_zero"]:
            gate_block_reasons.append("zero_intervention_budget")
        if len(splits.dedup_test_ids) < 200:
            gate_block_reasons.append(f"insufficient_confirmatory_components({len(splits.dedup_test_ids)}<200)")
        if t_cfg.n_random_seeds < 5:
            gate_block_reasons.append(f"insufficient_random_controls({t_cfg.n_random_seeds}<5)")

        can_build_controls = (len(gate_block_reasons) == 0) or bool(t_cfg.allow_unqualified_diagnostic_eval)
        arm4_meta: dict[str, Any] | None = None
        arm4_snap: dict[int, torch.Tensor] | None = None
        random_arm_metas: dict[str, dict[str, Any]] = {}
        random_adapters: dict[str, Any] = {}
        random_snaps: dict[str, dict[int, torch.Tensor]] = {}
        if can_build_controls:
            restore_ffn_weights_v80(mod_b, pristine_ffn_snap)
            arm4_meta = fit_recipient_only_matched_v80(
                mod_b, target_fit_prompts=tgt_fit_tok, n_skill_fit=n_sf, target_event_ids=ev_b,
                budget=budget, cfg=cfg, eta=t_cfg.recipient_eta, batch_size=t_cfg.decode_batch_size,
                match_tol=t_cfg.control_match_tol,
            )
            arm4_snap = {k: v.detach().cpu() for k, v in capture_ffn_weights_v80(mod_b, graft_layer_idxs).items()}
            if not arm4_meta["matched_ok"]:
                gate_block_reasons.append("arm4_control_unmatched")

            rand_hashes: list[str] = []
            for k_idx in range(t_cfg.n_random_seeds):
                r_seed = int(seed) + 1000 * (k_idx + 1)
                arm_key = f"arm3_random_seed_{k_idx}"
                restore_ffn_weights_v80(mod_b, pristine_ffn_snap)
                r_meta = build_matched_random_control_v80(
                    mod_b, target_fit_prompts=tgt_fit_tok, n_skill_fit=n_sf, target_event_ids=ev_b,
                    budget=budget, cfg=cfg, control_seed=r_seed, batch_size=t_cfg.decode_batch_size,
                    match_tol=t_cfg.control_match_tol,
                )
                random_snaps[arm_key] = {
                    k: v.detach().cpu() for k, v in capture_ffn_weights_v80(mod_b, graft_layer_idxs).items()
                }
                random_adapters[arm_key] = r_meta["adapter"]
                rand_hashes.append(str(r_meta["artifact_sha256"]))
                if not r_meta["matched_ok"]:
                    gate_block_reasons.append(f"{arm_key}_unmatched")
                random_arm_metas[arm_key] = {
                    "seed": r_seed, "artifact_sha256": r_meta["artifact_sha256"],
                    "matched_ok": r_meta["matched_ok"], "layer_budgets": r_meta["layer_budgets"],
                    "adapter_budget": r_meta["adapter_budget"],
                }
            if len(set(rand_hashes)) != t_cfg.n_random_seeds:
                gate_block_reasons.append("duplicate_random_control_hashes")

        all_gates_passed = len(gate_block_reasons) == 0
        open_test_panel = all_gates_passed or bool(t_cfg.allow_unqualified_diagnostic_eval)
        arms_payload: dict[str, Any] = {}
        stats_dedup: dict[str, Any] | None = None
        stats_raw: dict[str, Any] | None = None
        fresh_stats: dict[str, Any] | None = None

        if open_test_panel and arm4_meta is not None and arm4_snap is not None:
            test_arm0_donor = evaluate_tasks_batched_v80(mod_a, tok_a, splits.functional_test, **eval_kw)
            restore_ffn_weights_v80(mod_b, real_ffn_snap)
            test_arm2_real = evaluate_tasks_batched_v80(
                mod_b, tok_b, splits.functional_test, adapter=real_adapter, **eval_kw
            )
            restore_ffn_weights_v80(mod_b, pristine_ffn_snap)
            test_arm1_before = evaluate_tasks_batched_v80(mod_b, tok_b, splits.functional_test, **eval_kw)

            restore_ffn_weights_v80(mod_b, arm4_snap)
            test_arm4_rec = evaluate_tasks_batched_v80(
                mod_b, tok_b, splits.functional_test, adapter=arm4_meta["adapter"], **eval_kw
            )
            random_results_by_seed: dict[str, list[dict[str, Any]]] = {}
            for arm_key in sorted(random_arm_metas.keys()):
                restore_ffn_weights_v80(mod_b, random_snaps[arm_key])
                random_results_by_seed[arm_key] = evaluate_tasks_batched_v80(
                    mod_b, tok_b, splits.functional_test, adapter=random_adapters[arm_key], **eval_kw
                )

            min_cmp = max(7, 2 + t_cfg.n_random_seeds)
            dedup_id_set = set(splits.dedup_test_ids)
            stats_dedup = evaluate_nine_arm_statistics_v80(
                donor_results=[r for r in test_arm0_donor if r["task_id"] in dedup_id_set],
                before_results=[r for r in test_arm1_before if r["task_id"] in dedup_id_set],
                real_results=[r for r in test_arm2_real if r["task_id"] in dedup_id_set],
                random_results_by_seed={
                    k: [r for r in rows if r["task_id"] in dedup_id_set] for k, rows in random_results_by_seed.items()
                },
                recipient_only_results=[r for r in test_arm4_rec if r["task_id"] in dedup_id_set],
                device=dev, n_bootstrap=t_cfg.n_bootstrap, seed=seed + 5000,
                required_gates_passed=all_gates_passed, gate_block_reasons=gate_block_reasons, min_comparators=min_cmp,
            )
            stats_raw = evaluate_nine_arm_statistics_v80(
                donor_results=test_arm0_donor, before_results=test_arm1_before, real_results=test_arm2_real,
                random_results_by_seed=random_results_by_seed, recipient_only_results=test_arm4_rec,
                device=dev, n_bootstrap=t_cfg.n_bootstrap, seed=seed + 5500,
                required_gates_passed=all_gates_passed, gate_block_reasons=gate_block_reasons, min_comparators=min_cmp,
            )
            fresh_id_set = set(splits.fresh_test_ids)
            if 0 < len(fresh_id_set) < len(splits.dedup_functional_test):
                fresh_stats = evaluate_nine_arm_statistics_v80(
                    donor_results=[r for r in test_arm0_donor if r["task_id"] in fresh_id_set],
                    before_results=[r for r in test_arm1_before if r["task_id"] in fresh_id_set],
                    real_results=[r for r in test_arm2_real if r["task_id"] in fresh_id_set],
                    random_results_by_seed={
                        k: [r for r in rows if r["task_id"] in fresh_id_set]
                        for k, rows in random_results_by_seed.items()
                    },
                    recipient_only_results=[r for r in test_arm4_rec if r["task_id"] in fresh_id_set],
                    device=dev, n_bootstrap=t_cfg.n_bootstrap, seed=seed + 6000,
                    required_gates_passed=all_gates_passed, gate_block_reasons=gate_block_reasons,
                    min_comparators=min_cmp,
                )

            arms_payload = {
                "arm0_donor": {"tasks": _compact_task_rows_v80(test_arm0_donor)},
                "arm1_before": {
                    "artifact_sha256": before_artifact_sha, "tasks": _compact_task_rows_v80(test_arm1_before),
                },
                "arm2_real_transfer": {
                    "artifact_sha256": real_artifact_sha, "validation_accepted": val_gate["accepted"],
                    "tasks": _compact_task_rows_v80(test_arm2_real),
                },
                "arm4_recipient_only_matched": {
                    "artifact_sha256": arm4_meta["artifact_sha256"], "eta": arm4_meta["eta"],
                    "matched_ok": arm4_meta["matched_ok"], "layer_budgets": arm4_meta["layer_budgets"],
                    "adapter_budget": arm4_meta["adapter_budget"], "tasks": _compact_task_rows_v80(test_arm4_rec),
                },
                **{
                    k: {**random_arm_metas[k], "tasks": _compact_task_rows_v80(rows)}
                    for k, rows in random_results_by_seed.items()
                },
            }

        pkg_dir = Path(__file__).resolve().parent
        # B07 + B14: Provenance & serialization INSIDE outer try/finally so ANY exception restores pristine weights!
        provenance = build_run_provenance_v80(
            source_paths=(pkg_dir,),
            model_revisions={
                "source_hf": f"{source_hf}@{usp73._extract_model_revision(mod_a)}",
                "target_hf": f"{target_hf}@{usp73._extract_model_revision(mod_b)}",
                "mbpp_dataset": MBPP_PINNED_REVISION_V80,
            },
            dataset_splits=splits.split_manifest,
            entrypoint="chord_v80.skill_porting.trial_runner.run_nine_arm_skill_trial_v80",
            seeds={"main": int(seed), "random_seeds_count": int(t_cfg.n_random_seeds)},
            extra={"deployment_dtype": str(load_dt), "load_sec": float(load_sec)},
        )

        report: dict[str, Any] = {
            "schema_version": FUNCTIONAL_SKILL_TRIAL_SCHEMA_V80,
            "status": "completed" if open_test_panel else "rejected_by_validation_gate",
            "test_panel_opened": bool(open_test_panel),
            "confirmatory_superiority_passed": bool(
                stats_dedup is not None and stats_dedup["confirmatory_iut"]["confirmatory_superiority_passed"]
            ),
            "gate_block_reasons": gate_block_reasons,
            "protocol": {
                "source_hf": source_hf, "target_hf": target_hf, "seed": int(seed),
                "port_config": asdict(cfg), "trial_config": asdict(t_cfg), "bijection_sha256": bij["bijection_sha256"],
                "prompt_exposes_first_assertion_example": True,
            },
            "provenance": provenance,
            "splits": {
                "cal_train_count": len(splits.cal_train),
                "internal_val_count": len(splits.internal_val),
                "donor_screen_val_count": len(splits.donor_screen_val),
                "functional_val_count": len(splits.functional_val),
                "functional_test_count": len(splits.functional_test),
                "dedup_test_count": len(splits.dedup_test_ids),
                "fresh_test_count": len(splits.fresh_test_ids),
                "removed_collisions": splits.removed_collisions,
                "split_hashes": splits.split_hashes,
            },
            "donor_eligibility": donor_elig,
            "validation_acceptance_gate": val_gate,
            "ur12_adapter_verification": {
                "validation": ur12_val, "diagnostic": ur12_diag, "ur12_verified": ur12_verified,
            },
            "stage1_multilayer_ffn_graft": ffn_report,
            "stage2_shared_code_adapter": s2_metrics,
            "arms": arms_payload,
            "statistics_full_test": stats_dedup,
            "statistics_raw_benchmark_test": stats_raw,
            "statistics_fresh_subset": fresh_stats,
            "gpu_telemetry": dict(gpu_telemetry) if gpu_telemetry is not None else None,
            "timings_sec": {"load": float(load_sec), "total_trial": time.perf_counter() - t_start},
            "vram_bytes": {
                "peak_allocated": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
                "peak_reserved": int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0,
            },
        }
        serialized = dumps_strict_rfc8259(report, indent=2)
        if output_json is not None:
            atomic_write_text(Path(output_json), serialized + "\n")
        keep_real_weights_on_exit = bool(all_gates_passed)
    finally:
        # B07: Transactional restoration — restore pristine weights on ANY exception OR any failed gate/control!
        if keep_real_weights_on_exit and real_ffn_snap is not None:
            restore_ffn_weights_v80(mod_b, real_ffn_snap)
        else:
            restore_ffn_weights_v80(mod_b, pristine_ffn_snap)

    return report
