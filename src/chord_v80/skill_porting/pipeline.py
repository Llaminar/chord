# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""End-to-end real code skill porting pipeline orchestration and CLI parser/validator."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.skill_porting.backbone import (
    capture_endpoint_layer_and_event_tensors_v73,
    get_decoder_layers_v73,
    get_lm_head_weights_v73,
)
from chord_v80.skill_porting.bijection import build_shared_vocab_bijection_v73
from chord_v80.skill_porting.chunked_eval import evaluate_full_vocab_ppl_v73
from chord_v80.skill_porting.config import (
    _MAX_VALID_SEED,
    REAL_CODE_SKILL_PORT_SCHEMA_V73,
    RealCodePortConfigV73,
    _build_live_dataset_provenance,
    _ur12_tolerance_for_dtype,
    load_v73_transport_deps,
)
from chord_v80.skill_porting.mbpp_sandbox import evaluate_mbpp_functional_v73, summarize_problem_flips_v73
from chord_v80.skill_porting.prompts import (
    _pack_token_batches,
    _slice_code_prefixes,
    _slice_prose_prefixes,
    _tokenize_prompt_pair_aligned,
)
from chord_v80.skill_porting.stage1_ffn import graft_multilayer_ffn_protected_v73
from chord_v80.skill_porting.stage2_adapter import (
    export_large_k_adapter_metrics_v73,
    fit_large_k_shared_code_adapter_v73,
)


def build_cli_parser_v73() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``real_code_skill_porting_v73``."""
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Real Multi-Token Cross-Architecture Code Skill Porting (0 Gradient Steps)"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run exhaustive self-test + 4-dtype FakeCUDA purity gate"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run miniature cross-architecture real-code porting smoke"
    )
    parser.add_argument("--source-hf", type=str, default=None, help="Live HF source model (paired with --target-hf)")
    parser.add_argument("--target-hf", type=str, default=None, help="Live HF target model (paired with --source-hf)")
    parser.add_argument(
        "--k-shared-tokens", type=int, default=None, help="Shared Python code event count K (default: 1024)"
    )
    parser.add_argument(
        "--num-graft-layers", type=int, default=None, help="Top-M target layers for FFN grafting (default: 4)"
    )
    parser.add_argument(
        "--adapter-rank", type=int, default=None, help="Low-rank shared-code adapter rank r (default: 32)"
    )
    parser.add_argument("--max-base-kl", type=float, default=None, help="Adapter base prose KL budget (default: 0.01)")
    parser.add_argument("--n-fit", type=int, default=None, help="Fit code/prose prefixes per split (default: 128)")
    parser.add_argument("--n-val", type=int, default=None, help="Val code/prose prefixes per split (default: 64)")
    parser.add_argument("--n-test", type=int, default=None, help="Test code/prose prefixes per split (default: 64)")
    parser.add_argument(
        "--n-mbpp", type=int, default=None, help="MBPP sanitized test problems to execute (default: 50)"
    )
    parser.add_argument(
        "--eval-ppl-tokens", type=int, default=None, help="Held-out tokens for Code/Prose PPL (default: 32768)"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=None, help="Max greedy decode tokens per MBPP problem (default: 256)"
    )
    parser.add_argument(
        "--trial-v80", action="store_true", help="Run preregistered 9-arm 200+-problem functional trial (v8.0)"
    )
    parser.add_argument(
        "--n-random-seeds", type=int, default=None, help="Matched-norm random control seeds K (default: 5)"
    )
    parser.add_argument(
        "--decode-batch-size", type=int, default=None, help="Batched greedy decode batch size (default: 32)"
    )
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Paired bootstrap replicates (default: 10000)")
    parser.add_argument("--sandbox-workers", type=int, default=None, help="Parallel sandbox workers (default: 8)")
    parser.add_argument("--recipient-eta", type=float, default=None, help="Arm 4 self-calibration eta (default: 0.25)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional strict RFC-8259 JSON output path")
    parser.add_argument("--seed", type=int, default=20260703, help="Deterministic RNG seed")
    return parser


def parse_and_validate_cli_v73(
    argv: Sequence[str] | None = None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace, RealCodePortConfigV73, dict[str, int]]:
    """Parse and fail-closed validate CLI arguments (enforcing B15/R2-10 3-way mutual exclusion)."""
    usp73, _ = load_v73_transport_deps()
    parser = build_cli_parser_v73()
    args = parser.parse_args(argv)

    usp73._check_int(args.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    if (args.source_hf is None) != (args.target_hf is None):
        parser.error("--source-hf and --target-hf must be supplied together")

    live_only_flags = [
        f
        for f, v in (
            ("--k-shared-tokens", args.k_shared_tokens),
            ("--num-graft-layers", args.num_graft_layers),
            ("--adapter-rank", args.adapter_rank),
            ("--max-base-kl", args.max_base_kl),
            ("--n-fit", args.n_fit),
            ("--n-val", args.n_val),
            ("--n-test", args.n_test),
            ("--n-mbpp", args.n_mbpp),
            ("--eval-ppl-tokens", args.eval_ppl_tokens),
            ("--max-new-tokens", args.max_new_tokens),
            ("--trial-v80", True if args.trial_v80 else None),
            ("--n-random-seeds", args.n_random_seeds),
            ("--decode-batch-size", args.decode_batch_size),
            ("--n-bootstrap", args.n_bootstrap),
            ("--sandbox-workers", args.sandbox_workers),
            ("--recipient-eta", args.recipient_eta),
        )
        if v is not None
    ]
    is_live = args.source_hf is not None and args.target_hf is not None
    if int(args.self_test) + int(args.smoke) + int(is_live) > 1:
        parser.error("--self-test, --smoke, and --source-hf/--target-hf are mutually exclusive")
    if live_only_flags and not is_live:
        parser.error(
            f"Live-HF-only flags ({', '.join(live_only_flags)}) cannot be passed without --source-hf and --target-hf"
        )

    n_fit = 128 if args.n_fit is None else args.n_fit
    n_val = 64 if args.n_val is None else args.n_val
    n_test = 64 if args.n_test is None else args.n_test
    n_mbpp = 50 if args.n_mbpp is None else args.n_mbpp
    eval_ppl_tokens = (8192 if args.trial_v80 else 32768) if args.eval_ppl_tokens is None else args.eval_ppl_tokens
    usp73._check_int(n_fit, "n_fit", min_val=4, max_val=10000)
    usp73._check_int(n_val, "n_val", min_val=4, max_val=10000)
    usp73._check_int(n_test, "n_test", min_val=4, max_val=10000)
    usp73._check_int(n_mbpp, "n_mbpp", min_val=1, max_val=500)
    usp73._check_int(eval_ppl_tokens, "eval_ppl_tokens", min_val=512, max_val=1000000)

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=1024 if args.k_shared_tokens is None else args.k_shared_tokens,
        num_graft_layers=4 if args.num_graft_layers is None else args.num_graft_layers,
        adapter_rank=32 if args.adapter_rank is None else args.adapter_rank,
        adapter_max_base_kl_budget=0.01 if args.max_base_kl is None else args.max_base_kl,
        vocab_chunk_size=16384 if args.trial_v80 else 4096,
        context_chunk_size=128 if args.trial_v80 else 32,
        max_new_tokens=256 if args.max_new_tokens is None else args.max_new_tokens,
    )
    cfg.validate()
    if is_live:
        usp73._validate_model_locator(args.source_hf, "source_hf")
        usp73._validate_model_locator(args.target_hf, "target_hf")

    live_params = {
        "n_fit": n_fit,
        "n_val": n_val,
        "n_test": n_test,
        "n_mbpp": n_mbpp,
        "eval_ppl_tokens": eval_ppl_tokens,
        "trial_v80": bool(args.trial_v80),
        "n_random_seeds": 5 if args.n_random_seeds is None else int(args.n_random_seeds),
        "decode_batch_size": 32 if args.decode_batch_size is None else int(args.decode_batch_size),
        "n_bootstrap": 10000 if args.n_bootstrap is None else int(args.n_bootstrap),
        "sandbox_workers": 8 if args.sandbox_workers is None else int(args.sandbox_workers),
        "recipient_eta": 0.25 if args.recipient_eta is None else float(args.recipient_eta),
    }
    return parser, args, cfg, live_params


def _tok_id_set(tok_pairs: Sequence[tuple[torch.Tensor, torch.Tensor | None]]) -> set[tuple[int, ...]]:
    return {tuple(int(x) for x in pair[0][0].tolist()) for pair in tok_pairs}


@torch.no_grad()
def run_real_code_port_pipeline_v73(
    mod_a: nn.Module,
    mod_b: nn.Module,
    tok_a: Any,
    tok_b: Any,
    *,
    mbpp_train: Sequence[Mapping[str, Any]],
    mbpp_val: Sequence[Mapping[str, Any]],
    mbpp_full_test: Sequence[Mapping[str, Any]],
    mbpp_san_test: Sequence[Mapping[str, Any]],
    wt_train: Sequence[str],
    wt_val: Sequence[str],
    wt_test: Sequence[str],
    source_hf: str,
    target_hf: str,
    cfg: RealCodePortConfigV73,
    n_fit: int = 128,
    n_val: int = 64,
    n_test: int = 64,
    n_mbpp_eval: int = 50,
    eval_ppl_tokens: int = 32768,
    seq_len: int = 256,
    output_json: str | None = None,
    seed: int = 20260703,
    load_sec: float = 0.0,
    load_dtype: torch.dtype | None = None,
    extra_dependency_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Execute the full zero-backprop real multi-token code skill porting pipeline on loaded models,
    tokenizers, and dataset splits (bijection + Stage 1 FFN graft + Stage 2 large-K adapter +
    enforced UR12 gate + held-out Code/Prose PPL + sandboxed MBPP pass@1 + RFC-8259 report)."""
    usp73, ev73 = load_v73_transport_deps()
    w_a, _ = get_lm_head_weights_v73(mod_a)
    w_b, _ = get_lm_head_weights_v73(mod_b)
    dev = w_b.device
    load_dt = w_b.dtype if load_dtype is None else load_dtype
    v_a, d_a = int(w_a.shape[0]), int(w_a.shape[1])
    v_b, d_b = int(w_b.shape[0]), int(w_b.shape[1])
    cfg.validate(
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        target_hidden_size=d_b,
        target_num_layers=len(get_decoder_layers_v73(mod_b)),
    )

    train_ids = {int(r["task_id"]) for r in mbpp_train}
    val_ids = {int(r["task_id"]) for r in mbpp_val}
    if not train_ids.isdisjoint(val_ids):
        raise RuntimeError("MBPP train and validation task_ids overlap")
    forbidden_test_ids = train_ids | val_ids

    mbpp_eval_tasks: list[Mapping[str, Any]] = []
    seen_eval_ids: set[int] = set()
    for r in mbpp_san_test:
        tid = int(r["task_id"])
        if tid in forbidden_test_ids or tid in seen_eval_ids:
            continue
        seen_eval_ids.add(tid)
        mbpp_eval_tasks.append(r)
        if len(mbpp_eval_tasks) >= n_mbpp_eval:
            break
    if len(mbpp_eval_tasks) == 0:
        raise RuntimeError("No disjoint MBPP sanitized test tasks available")

    code_train_docs = [str(r["code"]) for r in mbpp_train]
    code_val_docs = [str(r["code"]) for r in mbpp_val]
    seen_test_ids: set[int] = set()
    code_test_docs: list[str] = []
    for r in list(mbpp_full_test) + list(mbpp_san_test):
        tid = int(r["task_id"])
        if tid in forbidden_test_ids or tid in seen_test_ids:
            continue
        seen_test_ids.add(tid)
        code_test_docs.append(str(r["code"]))

    bij = build_shared_vocab_bijection_v73(
        tok_a,
        tok_b,
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        k_events=cfg.k_shared_code_tokens,
        code_corpus_texts=code_train_docs,
        device=dev,
    )
    ev_a = bij["source_event_ids"]
    ev_b = bij["target_event_ids"]

    code_fit_p = _slice_code_prefixes(code_train_docs, n_fit, seed)
    code_val_p = _slice_code_prefixes(code_val_docs, n_val, seed + 1, exclude_prefixes=set(code_fit_p))
    code_tst_p = _slice_code_prefixes(
        code_test_docs, n_test, seed + 2, exclude_prefixes=set(code_fit_p) | set(code_val_p)
    )

    base_fit_p = _slice_prose_prefixes(wt_train, len(code_fit_p), seed=seed)
    base_val_p = _slice_prose_prefixes(wt_val, len(code_val_p), seed=seed + 1, exclude_prefixes=set(base_fit_p))
    base_tst_p = _slice_prose_prefixes(
        wt_test, len(code_tst_p), seed=seed + 2, exclude_prefixes=set(base_fit_p) | set(base_val_p)
    )

    used_prompts: set[str] = set()
    used_src_ids: set[tuple[int, ...]] = set()
    used_tgt_ids: set[tuple[int, ...]] = set()

    def _align_split(
        c_ps: Sequence[str], b_ps: Sequence[str]
    ) -> tuple[
        list[tuple[torch.Tensor, torch.Tensor | None]],
        list[tuple[torch.Tensor, torch.Tensor | None]],
        list[str],
        int,
    ]:
        sc_a, sc_b, kc = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, c_ps, exclude_prompts=used_prompts, exclude_src_ids=used_src_ids, exclude_tgt_ids=used_tgt_ids
        )
        cur_p = used_prompts | set(kc)
        cur_s = used_src_ids | _tok_id_set(sc_a)
        cur_t = used_tgt_ids | _tok_id_set(sc_b)
        sb_a, sb_b, kb = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, b_ps, exclude_prompts=cur_p, exclude_src_ids=cur_s, exclude_tgt_ids=cur_t
        )
        n_s = min(len(sc_a), len(sb_a))
        if n_s < 1:
            raise RuntimeError("Aligned split has zero valid skill/base prompt pairs")
        out_a = sc_a[:n_s] + sb_a[:n_s]
        out_b = sc_b[:n_s] + sb_b[:n_s]
        out_p = kc[:n_s] + kb[:n_s]
        used_prompts.update(out_p)
        used_src_ids.update(_tok_id_set(out_a))
        used_tgt_ids.update(_tok_id_set(out_b))
        return out_a, out_b, out_p, n_s

    src_fit_tok, tgt_fit_tok, fit_prompts, n_sf = _align_split(code_fit_p, base_fit_p)
    src_val_tok, tgt_val_tok, val_prompts, n_sv = _align_split(code_val_p, base_val_p)
    src_tst_tok, tgt_tst_tok, tst_prompts, n_st = _align_split(code_tst_p, base_tst_p)

    val_base_ppl_batches = _pack_token_batches(
        tok_b, wt_val, seq_len=seq_len, target_tokens=min(8192, eval_ppl_tokens)
    )
    tst_code_ppl_batches = _pack_token_batches(tok_b, code_test_docs, seq_len=seq_len, target_tokens=eval_ppl_tokens)
    tst_base_ppl_batches = _pack_token_batches(tok_b, wt_test, seq_len=seq_len, target_tokens=eval_ppl_tokens)

    t_base0 = time.perf_counter()
    base_tst_code_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_code_ppl_batches, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    base_tst_prose_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_base_ppl_batches, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    mbpp_base_res = evaluate_mbpp_functional_v73(
        mod_b, tok_b, mbpp_eval_tasks, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    mbpp_src_res = evaluate_mbpp_functional_v73(
        mod_a, tok_a, mbpp_eval_tasks, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    t_base_eval = time.perf_counter() - t_base0

    src_val_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_a, src_val_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    src_tst_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_a, src_tst_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size
    )

    t_s1 = time.perf_counter()
    ffn_report = graft_multilayer_ffn_protected_v73(
        mod_a, mod_b,
        source_fit_prompts=src_fit_tok, target_fit_prompts=tgt_fit_tok, n_skill_fit=n_sf,
        target_val_prompts=tgt_val_tok, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=n_sv,
        target_val_base_ppl_batches=val_base_ppl_batches,
        source_event_ids=ev_a, target_event_ids=ev_b, cfg=cfg,
    )
    t_stage1 = time.perf_counter() - t_s1

    t_s2 = time.perf_counter()
    src_fit_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_a, src_fit_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    tgt_fit_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_b, tgt_fit_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    tgt_val_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_b, tgt_val_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    tgt_tst_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_b, tgt_tst_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size
    )

    raw_s2 = fit_large_k_shared_code_adapter_v73(
        src_fit_cap["final_hidden"],
        tgt_fit_cap["final_hidden"],
        src_fit_cap["event_logits"],
        tgt_fit_cap["event_logits"],
        n_sf,
        tgt_val_cap["final_hidden"],
        src_val_cap["event_logits"],
        tgt_val_cap["event_logits"],
        n_sv,
        tgt_tst_cap["final_hidden"],
        src_tst_cap["event_logits"],
        tgt_tst_cap["event_logits"],
        n_st,
        ev_b,
        v_b,
        cfg,
    )
    adapter = raw_s2["adapter"]
    s2_metrics = export_large_k_adapter_metrics_v73(raw_s2, cfg)
    t_stage2 = time.perf_counter() - t_s2

    w_b_head, b_b_head = get_lm_head_weights_v73(mod_b)
    ur12_full = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
        tgt_tst_cap["final_hidden"][n_st:], w_b_head,
        tgt_tst_cap["final_hidden"][n_st:], w_b_head,
        ref_bias=b_b_head, cand_bias=b_b_head,
        event_token_ids=ev_b, event_delta_logits=adapter.delta_event_logits(tgt_tst_cap["final_hidden"][n_st:]),
        vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size,
    )
    ur12_full_kl = float(ur12_full["kl"].item())
    ev_base_kl = s2_metrics["test_base_kl_post"]
    ur12_abs_diff = (
        abs(ur12_full_kl - ev_base_kl)
        if (math.isfinite(ur12_full_kl) and ev_base_kl is not None and math.isfinite(ev_base_kl))
        else None
    )
    ur12_tol = _ur12_tolerance_for_dtype(w_b_head.dtype, ur12_full_kl, ev_base_kl)
    ur12_verified = bool(ur12_abs_diff is not None and ur12_abs_diff <= ur12_tol)
    overall_cert_valid = bool(s2_metrics["certificate_valid"] and ur12_verified)
    s2_metrics["ur12_verified"] = ur12_verified
    s2_metrics["certificate_valid"] = overall_cert_valid

    t_post0 = time.perf_counter()
    ported_tst_code_ppl = evaluate_full_vocab_ppl_v73(
        mod_b,
        tst_code_ppl_batches,
        adapter=adapter,
        vocab_chunk_size=cfg.vocab_chunk_size,
        context_chunk_size=cfg.context_chunk_size,
    )
    ported_tst_prose_ppl = evaluate_full_vocab_ppl_v73(
        mod_b,
        tst_base_ppl_batches,
        adapter=adapter,
        vocab_chunk_size=cfg.vocab_chunk_size,
        context_chunk_size=cfg.context_chunk_size,
    )
    mbpp_ported_res = evaluate_mbpp_functional_v73(
        mod_b, tok_b, mbpp_eval_tasks, adapter=adapter, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    t_post_eval = time.perf_counter() - t_post0
    mbpp_summary = summarize_problem_flips_v73(mbpp_base_res, mbpp_ported_res, teacher_results=mbpp_src_res)

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0

    src_m_rev = usp73._extract_model_revision(mod_a)
    src_t_rev = usp73._extract_tokenizer_revision(tok_a)
    tgt_m_rev = usp73._extract_model_revision(mod_b)
    tgt_t_rev = usp73._extract_tokenizer_revision(tok_b)
    eval_task_ids = [int(r["task_id"]) for r in mbpp_eval_tasks]
    rev_prov = {
        "source_hf": source_hf, "source_model_revision": src_m_rev, "source_tokenizer_revision": src_t_rev,
        "target_hf": target_hf, "target_model_revision": tgt_m_rev, "target_tokenizer_revision": tgt_t_rev,
        "deployment_dtype": str(load_dt),
    }
    split_prov = {
        "n_skill_fit": n_sf, "n_skill_val": n_sv, "n_skill_test": n_st,
        "requested_n_mbpp": n_mbpp_eval, "evaluated_n_mbpp": len(mbpp_eval_tasks),
        "evaluated_mbpp_task_ids": eval_task_ids,
        "fit_prompts_sha256": usp73._hash_prompt_list(fit_prompts),
        "val_prompts_sha256": usp73._hash_prompt_list(val_prompts),
        "test_prompts_sha256": usp73._hash_prompt_list(tst_prompts),
        "bijection_sha256": bij["bijection_sha256"],
    }
    code_tok_n = int(ported_tst_code_ppl["num_tokens"].item())
    prose_tok_n = int(ported_tst_prose_ppl["num_tokens"].item())
    dataset_descs = _build_live_dataset_provenance(
        code_tokens=code_tok_n, prose_tokens=prose_tok_n,
        code_docs=len(code_train_docs) + len(code_val_docs) + len(code_test_docs),
        prose_docs=len(wt_train) + len(wt_val) + len(wt_test),
    )
    provenance = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={
            "hf_model": source_hf,
            "hidden_size": d_a,
            "vocab_size": v_a,
            "model_revision": src_m_rev,
            "tokenizer_revision": src_t_rev,
            "splits": split_prov,
        },
        student_config={
            "hf_model": target_hf,
            "hidden_size": d_b,
            "vocab_size": v_b,
            "model_revision": tgt_m_rev,
            "tokenizer_revision": tgt_t_rev,
            "port_config": asdict(cfg),
            "splits": split_prov,
        },
        seeds={"main": seed},
        datasets=dataset_descs,
        student_path_label="real_code_skill_porting_live_hf",
        extra_dependency_files=tuple(extra_dependency_files),
        notes={"model_and_tokenizer_revisions": rev_prov, "split_provenance": split_prov},
    )

    report: dict[str, Any] = {
        "schema_version": REAL_CODE_SKILL_PORT_SCHEMA_V73,
        "mode": "live_hf_real_code_porting",
        "certificate_valid": overall_cert_valid,
        "shared_vocab_bijection": {
            "n_shared_total": bij["n_shared_total"],
            "n_selected": bij["n_selected"],
            "bijection_sha256": bij["bijection_sha256"],
            "bijection_verified_exact": bij["bijection_verified_exact"],
            "corpus_covered_tokens": bij["corpus_covered_tokens"],
            "sample_tokens": bij["sample_tokens"],
        },
        "stage1_multilayer_ffn_graft": ffn_report,
        "stage2_shared_code_adapter": s2_metrics,
        "ur12_full_vocab_verification": {
            "full_vocab_test_base_kl": ur12_full_kl if math.isfinite(ur12_full_kl) else None,
            "event_test_base_kl": ev_base_kl,
            "abs_diff": ur12_abs_diff,
            "ur12_tol": ur12_tol,
            "ur12_verified": ur12_verified,
        },
        "heldout_full_vocab_ppl": {
            "requested_eval_ppl_tokens": eval_ppl_tokens,
            "code_tokens_evaluated": code_tok_n,
            "code_tokens_budget_met": bool(code_tok_n >= eval_ppl_tokens),
            "base_code_ppl": float(base_tst_code_ppl["ppl"].item()),
            "ported_code_ppl": float(ported_tst_code_ppl["ppl"].item()),
            "prose_tokens_evaluated": prose_tok_n,
            "prose_tokens_budget_met": bool(prose_tok_n >= eval_ppl_tokens),
            "base_prose_ppl": float(base_tst_prose_ppl["ppl"].item()),
            "ported_prose_ppl": float(ported_tst_prose_ppl["ppl"].item()),
        },
        "functional_mbpp_eval": mbpp_summary,
        "timings_sec": {
            "load": float(load_sec),
            "baseline_eval": t_base_eval,
            "stage1_ffn_graft": t_stage1,
            "stage2_code_adapter": t_stage2,
            "post_eval": t_post_eval,
        },
        "vram_bytes": {"peak_allocated": peak_alloc, "peak_reserved": peak_res},
        "provenance": provenance,
    }
    serialized = dumps_strict_rfc8259(report, indent=2)
    if output_json is not None:
        atomic_write_text(Path(output_json), serialized + "\n")
    return report
