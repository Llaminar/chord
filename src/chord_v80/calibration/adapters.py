# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact consumer adapters A-E binding universal calibration bundles to all 5 Chord v7.3/v8.0 consumers."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import benchmarks.v7_0_transport.oneshot_kld_tuner_v73 as ok73
import torch
from torch import Tensor

from chord_v80.calibration.packing import _tokenize_text_strict_v80
from chord_v80.calibration.reporting import summarize_functional_retention_v80
from chord_v80.calibration.splits import (
    _collect_external_eval_texts_v80,
    _encode_int_seq_bytes,
    canonical_text_v80,
    sha256_fields_v80,
)
from chord_v80.calibration.types import CalibrationTokenBatchV80, UniversalCalibrationBundleV80


def adapt_qwen25_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher: Any,
    t_cfg: Any,
    *,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Adapter A.1 (`§4.16.1`, `B14`): `oneshot_kld_tuner_v73.run_qwen25_oneshot_tuner_v73`.
    Filters empty sparse domains cleanly before invoking consumer so valid sparse-domain
    bundles never crash synchronous held-out evaluation."""
    populated_test_batches = {d: bs for d, bs in bundle.test_batches.items() if len(bs) > 0}
    if not populated_test_batches:
        raise ValueError("bundle.test_batches contains 0 populated evaluation domains")
    inspect.signature(ok73.run_qwen25_oneshot_tuner_v73).bind(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        populated_test_batches,
        bundle.niah_probes,
        t_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        cache_eval_seqlen=bundle.cfg.max_context_tokens,
        sync_diagnostics=sync_diagnostics,
    )
    return ok73.run_qwen25_oneshot_tuner_v73(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        populated_test_batches,
        bundle.niah_probes,
        t_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        cache_eval_seqlen=bundle.cfg.max_context_tokens,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_qwen35_replica_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher: Any,
    tuner_cfg: Any,
    *,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Adapter A.2 (`§4.16.2`): `oneshot_kld_tuner_v73.run_qwen35_oneshot_tuner_v73`."""
    inspect.signature(ok73.run_qwen35_oneshot_tuner_v73).bind(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        bundle.test_ids,
        tuner_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )
    return ok73.run_qwen35_oneshot_tuner_v73(
        teacher,
        bundle.cal_train_ids,
        bundle.cal_val_ids,
        bundle.test_ids,
        tuner_cfg,
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_qwen35_live_v80(
    bundle: UniversalCalibrationBundleV80,
    teacher_q35: Any,
    *,
    vocab_plan: Any = None,
    removed_ffn_groups: int | None = None,
    dyadic_cfg: Any = None,
    drift_cfg: Any = None,
    sync_diagnostics: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Adapter A.3 (`§4.16.3`): `oneshot_kld_tuner_v73.run_qwen35_live_oneshot_tuner_v73`."""
    kwargs = dict(
        cal_train_doc_ids=bundle.cal_train_doc_ids,
        cal_val_doc_ids=bundle.cal_val_doc_ids,
        test_doc_ids=bundle.test_doc_ids,
        vocab_plan=vocab_plan,
        removed_ffn_groups=removed_ffn_groups,
        dyadic_cfg=dyadic_cfg,
        drift_cfg=drift_cfg,
        tok_chunk_size=bundle.cfg.context_chunk_size,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
        seed=bundle.cfg.seed,
        inject_poisoned_dyadic_cal=False,
        sync_diagnostics=sync_diagnostics,
    )
    inspect.signature(ok73.run_qwen35_live_oneshot_tuner_v73).bind(
        teacher_q35, bundle.cal_train_ids, bundle.cal_val_ids, bundle.test_ids, **kwargs
    )
    return ok73.run_qwen35_live_oneshot_tuner_v73(
        teacher_q35, bundle.cal_train_ids, bundle.cal_val_ids, bundle.test_ids, **kwargs
    )


def adapt_certified_kld_v80(
    bundle: UniversalCalibrationBundleV80,
    h_teacher: Tensor,
    h_student: Tensor,
    teacher_head: Any,
    student_head: Any,
    *,
    teacher_bias: Tensor | None = None,
    student_bias: Tensor | None = None,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Adapter A.4 (`§4.16.4`): `oneshot_kld_tuner_v73.evaluate_streamed_certified_kld_v73`."""
    return ok73.evaluate_streamed_certified_kld_v73(
        h_teacher,
        h_student,
        teacher_head,
        student_head,
        tok_chunk_size=bundle.cfg.context_chunk_size,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
        teacher_bias=teacher_bias,
        student_bias=student_bias,
        sync_diagnostics=sync_diagnostics,
    )


def adapt_streaming_ooc_v80(
    bundle: UniversalCalibrationBundleV80,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    *,
    ooc_cfg: Any,
    hw: Any,
    compute_dtype: torch.dtype | None = None,
    hf_model_label: str | None = None,
) -> dict[str, Any]:
    """Adapter B (`§4.17`): `streaming_ooc_transpiler_v80.StreamingOOCTranspilerV80`."""
    import benchmarks.v7_0_transport.streaming_ooc_transpiler_v80 as ooc80

    dev = bundle.cfg.resolved_device()
    inspect.signature(ooc80.StreamingOOCTranspilerV80.__init__).bind(
        None,
        checkpoint_dir,
        output_dir,
        cfg=ooc_cfg,
        hw=hw,
        device=dev,
        compute_dtype=compute_dtype,
    )
    transpiler = ooc80.StreamingOOCTranspilerV80(
        checkpoint_dir,
        output_dir,
        cfg=ooc_cfg,
        hw=hw,
        device=dev,
        compute_dtype=compute_dtype,
    )
    inspect.signature(transpiler.run).bind(
        bundle.cal_train_ids,
        doc_ids=bundle.cal_train_doc_ids,
        calibration_source="universal_calibration_v80",
        hf_model_label=hf_model_label,
        mode_label="ooc_transpile",
    )
    return transpiler.run(
        bundle.cal_train_ids,
        doc_ids=bundle.cal_train_doc_ids,
        calibration_source="universal_calibration_v80",
        hf_model_label=hf_model_label,
        mode_label="ooc_transpile",
    )


@torch.no_grad()
def accumulate_minimax_stats_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    final_hidden_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    teacher_weight: Tensor,
    teacher_bias: Tensor | None = None,
) -> mv80.StreamedMultiDomainStatsV80:
    """Adapter C.1 (`§4.18.2`): Exact next-token shifted `StreamedMultiDomainStatsV80` accumulation."""
    dev = teacher_weight.device
    cfg = bundle.cfg
    names = bundle.domain_names
    stats = mv80.StreamedMultiDomainStatsV80(
        len(names), cfg.vocab_size, cfg.hidden_size, domain_names=names, device=dev
    )
    for domain_idx, name in enumerate(names):
        for batch in bundle.cal_batches[name]:
            ids = batch.input_ids.to(device=dev)
            inp = ids[:, :-1]
            target = ids[:, 1:]
            h = final_hidden_fn(
                inp,
                batch.doc_ids[:, :-1].to(device=dev),
                batch.attention_mask[:, :-1].to(device=dev),
            )
            stats.update_domain_batch(
                domain_idx,
                h.reshape(-1, cfg.hidden_size),
                target.reshape(-1),
                teacher_weight,
                input_ids=inp.reshape(-1),
                lm_head_bias=teacher_bias,
                valid_mask=batch.score_mask.to(device=dev).reshape(-1),
                vocab_chunk_size=cfg.vocab_chunk_size,
                context_chunk_size=cfg.context_chunk_size,
            )
    return stats


def adapt_minimax_hedge_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    teacher_weight: Tensor,
    stats: mv80.StreamedMultiDomainStatsV80,
    cluster_options: Sequence[Sequence[tuple[int, int, int]]],
    max_vocab_params: int,
    min_head_floors: Sequence[int] | None,
    minimax_cfg: mv80.MinimaxVocabConfigV80,
    fixed_core_params: int = 0,
    max_total_params: int | None = None,
    deploy_dtype: torch.dtype | None = None,
    sync_report: bool = False,
) -> dict[str, Any]:
    """Adapter C.2 (`§4.18.5`): `minimax_vocab_coverage_v80.run_minimax_hedge_compiler_v80`."""
    inspect.signature(mv80.run_minimax_hedge_compiler_v80).bind(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        cluster_options,
        max_vocab_params,
        minimax_cfg,
        min_head_floors=min_head_floors,
        fixed_core_params=fixed_core_params,
        max_total_params=max_total_params,
        deploy_dtype=deploy_dtype,
        sync_report=sync_report,
    )
    return mv80.run_minimax_hedge_compiler_v80(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        cluster_options,
        max_vocab_params,
        minimax_cfg,
        min_head_floors=min_head_floors,
        fixed_core_params=fixed_core_params,
        max_total_params=max_total_params,
        deploy_dtype=deploy_dtype,
        sync_report=sync_report,
    )


def adapt_weighted_vocab_plan_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    teacher_weight: Tensor,
    stats: mv80.StreamedMultiDomainStatsV80,
    plan: mv80.StratifiedVocabPlanV80,
    minimax_cfg: mv80.MinimaxVocabConfigV80,
    deploy_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Adapter C.3 (`§4.18.6`): `minimax_vocab_coverage_v80.compile_stratified_vocab_from_plan_v80`
    explicitly consuming `bundle.domain_weights` (shape-checked against `stats.n_domains`)."""
    if int(bundle.domain_weights.numel()) != int(stats.n_domains):
        raise ValueError(
            f"bundle.domain_weights len ({int(bundle.domain_weights.numel())}) != stats.n_domains ({stats.n_domains})"
        )
    return mv80.compile_stratified_vocab_from_plan_v80(
        teacher_weight,
        bundle.vocab_taxonomy,
        stats,
        plan,
        minimax_cfg,
        domain_weights=bundle.domain_weights,
        deploy_dtype=deploy_dtype,
    )


def adapt_real_code_port_bijection_v80(
    bundle: UniversalCalibrationBundleV80,
    tok_source: Any,
    tok_target: Any,
    *,
    source_vocab_size: int,
    target_vocab_size: int,
    k_events: int = 1024,
) -> dict[str, Any]:
    """Adapter D.1 (`§4.19.1`, `B11`): `real_code_skill_porting_v73.build_shared_vocab_bijection_v73`
    strictly using non-empty calibration-only code texts (`bundle.calibration_code_texts`) and
    enforcing cross-tokenizer disjointness against held-out eval texts & functional tasks."""
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73

    if not bundle.calibration_code_texts:
        raise ValueError("bundle.calibration_code_texts is empty; refusing silent fallback to None in Adapter D")

    # Cross-tokenizer disjointness audit (`B11`): shared complete extractor covering BOTH raw fields
    # AND consumer-formatted MBPP headers (`rc73._format_mbpp_prompt`) + whitespace-normalized forms
    # under BOTH source and target tokenizers!
    max_len = bundle.cfg.max_context_tokens
    cal_src_hashes: set[str] = set()
    cal_tgt_hashes: set[str] = set()
    for txt in bundle.calibration_code_texts:
        for variant in (txt, canonical_text_v80(txt)):
            if not variant:
                continue
            cal_src_hashes.add(
                sha256_fields_v80(
                    "x_src",
                    (
                        _encode_int_seq_bytes(
                            _tokenize_text_strict_v80(
                                tok_source, variant, vocab_size=source_vocab_size, max_len=max_len
                            )
                        ),
                    ),
                )
            )
            cal_tgt_hashes.add(
                sha256_fields_v80(
                    "x_tgt",
                    (
                        _encode_int_seq_bytes(
                            _tokenize_text_strict_v80(
                                tok_target, variant, vocab_size=target_vocab_size, max_len=max_len
                            )
                        ),
                    ),
                )
            )
    ext_texts_d, _ = _collect_external_eval_texts_v80(
        functional_tasks=bundle.functional_tasks,
        niah_probes=bundle.niah_probes,
        retrieval_probes=bundle.retrieval_probes,
    )
    eval_texts: list[str] = list(bundle.eval_record_texts) + [t for t, _ in ext_texts_d]
    for et in eval_texts:
        for variant in (et, canonical_text_v80(et)):
            if not variant:
                continue
            h_s = sha256_fields_v80(
                "x_src",
                (
                    _encode_int_seq_bytes(
                        _tokenize_text_strict_v80(tok_source, variant, vocab_size=source_vocab_size, max_len=max_len)
                    ),
                ),
            )
            h_t = sha256_fields_v80(
                "x_tgt",
                (
                    _encode_int_seq_bytes(
                        _tokenize_text_strict_v80(tok_target, variant, vocab_size=target_vocab_size, max_len=max_len)
                    ),
                ),
            )
            if h_s in cal_src_hashes or h_t in cal_tgt_hashes:
                raise ValueError(
                    "Cross-tokenizer leakage audit FAILED CLOSED: calibration_code_texts collides with "
                    "held-out eval/functional task (raw or formatted MBPP header) under source or target tokenizer!"
                )

    return rc73.build_shared_vocab_bijection_v73(
        tok_source,
        tok_target,
        source_vocab_size=source_vocab_size,
        target_vocab_size=target_vocab_size,
        k_events=k_events,
        code_corpus_texts=bundle.calibration_code_texts,
        device=bundle.cfg.resolved_device(),
    )


def evaluate_code_retention_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    source_model: Any,
    source_tokenizer: Any,
    base_model: Any,
    target_model: Any,
    target_tokenizer: Any,
    adapter: Any = None,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Adapter D.2 (`§4.19.6`): `evaluate_mbpp_functional_v73` + `summarize_problem_flips_v73`."""
    import benchmarks.v7_0_transport.real_code_skill_porting_v73 as rc73

    tasks = bundle.functional_tasks
    teacher_results = rc73.evaluate_mbpp_functional_v73(
        source_model,
        source_tokenizer,
        tasks,
        max_new_tokens=max_new_tokens,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
    )
    base_results = rc73.evaluate_mbpp_functional_v73(
        base_model, target_tokenizer, tasks, max_new_tokens=max_new_tokens, vocab_chunk_size=bundle.cfg.vocab_chunk_size
    )
    ported_results = rc73.evaluate_mbpp_functional_v73(
        target_model,
        target_tokenizer,
        tasks,
        adapter=adapter,
        max_new_tokens=max_new_tokens,
        vocab_chunk_size=bundle.cfg.vocab_chunk_size,
    )
    flips = rc73.summarize_problem_flips_v73(base_results, ported_results, teacher_results)
    cp_ret = summarize_functional_retention_v80(
        [bool(r.get("passed", False)) for r in teacher_results],
        [bool(r.get("passed", False)) for r in ported_results],
    )
    return {"problem_flips": flips, "clopper_pearson_retention": cp_ret}


def adapt_retrieval_probes_v80(
    bundle: UniversalCalibrationBundleV80,
    *,
    tokenizer: Any = None,
    context_lengths: Sequence[int] = (2048, 8192),
    depths: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 1,
    page_size: int = 16,
) -> list[Any]:
    """Adapter E.1 (`§4.20.1`): `adaptive_dyadic_retrieval_v80.generate_multidepth_distractor_probes_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.generate_multidepth_distractor_probes_v80(
        context_lengths=context_lengths,
        depths=depths,
        decoy_counts=decoy_counts,
        trials_per_cell=trials_per_cell,
        seed=bundle.cfg.seed + 1009,
        tokenizer=tokenizer,
        page_size=page_size,
    )


def adapt_adaptive_dyadic_attention_v80(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    batch: CalibrationTokenBatchV80,
    adaptive_cfg: Any,
) -> tuple[Tensor, Any]:
    """Adapter E.2 (`§4.20.2`): `adaptive_dyadic_retrieval_v80.adaptive_dyadic_attention_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.adaptive_dyadic_attention_v80(
        q,
        k,
        v,
        adaptive_cfg,
        doc_ids=batch.doc_ids,
        key_valid_mask=batch.attention_mask,
    )


def adapt_score_complete_answer_v80(
    generated_text: str,
    probe: Any,
    *,
    generated_token_ids: Sequence[int] | None = None,
    expected_first_token_id: int | None = None,
    require_period_delimiter: bool = True,
) -> tuple[bool, bool]:
    """Adapter E.3 (`§4.20.3`): `adaptive_dyadic_retrieval_v80.score_complete_answer_v80`."""
    import benchmarks.v7_0_transport.adaptive_dyadic_retrieval_v80 as ad80

    return ad80.score_complete_answer_v80(
        generated_text,
        probe.expected_answer,
        generated_token_ids=generated_token_ids,
        expected_first_token_id=expected_first_token_id,
        require_period_delimiter=require_period_delimiter,
    )
