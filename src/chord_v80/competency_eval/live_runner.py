# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fail-closed live CUDA entrypoint with real ``GPUMonitorThreadV80`` context manager (`P0.1`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    CompetencyBridgeConfigV80,
    DecodeBackendV80,
    load_bucket_calibration_table_v80,
    prepare_calibration_table_for_model_v80,
    resolve_decode_backend_v80,
)
from chord_v80.competency_eval.hf_loaders import (
    load_arc_challenge_dataset_v80,
    load_gsm8k_dataset_v80,
    load_hf_model_and_tokenizer_v80,
    load_humaneval_dataset_v80,
    load_ifeval_dataset_v80,
    load_math500_dataset_v80,
    load_mmlu_dataset_v80,
    load_multidoc_qa_dataset_v80,
)
from chord_v80.competency_eval.long_context_eval import (
    clear_prebuilt_long_context_cache_v80,
    prebuild_long_context_suite_v80,
)
from chord_v80.competency_eval.math_eval import (
    clear_pretokenized_math_cache_v80,
    format_gsm8k_prompt_v80,
    format_math500_prompt_v80,
    pretokenize_math_problems_v80,
)
from chord_v80.competency_eval.mc_eval import (
    clear_pretokenized_mc_cache_v80,
    pretokenize_mc_items_v80,
)
from chord_v80.competency_eval.runner import (
    CompetencyDatasetsV80,
    CompetencySuiteConfigV80,
    _compute_pillar_seq_cap_v80,
    _flush_partial_checkpoint_v80,
    _partial_checkpoint_path_v80,
    _resolve_pad_token_id_v80,
    _summarize_gpu_monitor_v80,
    _validate_suite_config_v80,
    run_paired_competency_suite_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80


def _collect_mc_warmup_lengths_v80(
    prompt_lengths: Sequence[int],
    *,
    sink_len: int,
    local_window: int,
    page_size: int,
    prefill_q_chunk: int,
    batch_size: int,
    pillar_cap: int,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Select minimal exact ``(uniform_(b, len), het_lens)`` covering ALL ``(LVL_TOP, Q_len_spec)`` across ``1..B``."""
    exact_local_cap = int(sink_len) + int(local_window) + int(page_size)
    max_allowed = max(exact_local_cap + 1, int(pillar_cap) - 4)
    q_chunk_het = max(1, int(prefill_q_chunk))
    # Distinct q_chunk values reachable across batch sizes 1..batch_size (e.g. B=3 gives q_chunk=42 non-div16!)
    b_for_qchunk: dict[int, int] = {}
    for b_cand in range(1, max(1, int(batch_size)) + 1):
        qc = max(1, min(int(prefill_q_chunk), max(16, 128 // b_cand)))
        if qc not in b_for_qchunk:
            b_for_qchunk[qc] = b_cand

    def _p_hi(seq_len: int) -> int:
        n_leaves = max(0, (seq_len - int(sink_len)) // int(page_size))
        if n_leaves <= 0:
            return 0
        last_rem = seq_len - 1 - int(local_window) - int(sink_len)
        if last_rem < 0:
            return 0
        return min(n_leaves, (last_rem // int(page_size)) + 1)

    def _q_spec(q_len: int) -> int:
        return 1 if q_len == 1 else (0 if (q_len % 16 == 0) else 2)

    uni_by_key: dict[tuple[int, int], tuple[int, int]] = {}
    het_by_key: dict[tuple[int, int], int] = {}
    for raw_len in prompt_lengths:
        s_len = min(int(raw_len), max_allowed)
        if s_len <= exact_local_cap:
            continue
        p_hi = _p_hi(s_len)
        if p_hi <= 0:
            continue
        lvl = max(1, int(p_hi).bit_length())
        for qc, b_cand in b_for_qchunk.items():
            rem_u = s_len % qc
            tail_u = qc if rem_u == 0 else rem_u
            for q_seen in (qc, tail_u):
                k_u = (lvl, _q_spec(q_seen))
                if k_u not in uni_by_key or s_len < uni_by_key[k_u][1]:
                    uni_by_key[k_u] = (b_cand, s_len)
        for s_eff in (s_len, s_len - 1):
            if s_eff <= exact_local_cap:
                continue
            p_eff = _p_hi(s_eff)
            if p_eff <= 0:
                continue
            lvl_e = max(1, int(p_eff).bit_length())
            rem_h = s_eff % q_chunk_het
            tail_h = q_chunk_het if rem_h == 0 else rem_h
            k_h = (lvl_e, _q_spec(tail_h))
            if k_h not in het_by_key or s_len < het_by_key[k_h]:
                het_by_key[k_h] = s_len

    return sorted(set(uni_by_key.values())), sorted(set(het_by_key.values()))


def _warmup_mc_triton_kernels_v80(
    model: Any,
    tokenizer: Any,
    datasets: CompetencyDatasetsV80,
    suite_cfg: CompetencySuiteConfigV80,
    backend: DecodeBackendV80,
    dev: torch.device,
    pretokenized_mc: Mapping[str, tuple[list[list[int]], list[list[list[int]]]]],
) -> int:
    """Compile ALL dataset ``(LVL_TOP, Q_len_spec, B_OPEN, align)`` Triton MC kernels BEFORE monitor arms."""
    if not backend.is_live_bridge_decode or not pretokenized_mc:
        return 0
    first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    run_dev = first_param.device if first_param is not None else dev
    if dev.type == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() == 0 or run_dev.type != "cuda"
    ):
        return 0

    pad_id = _resolve_pad_token_id_v80(tokenizer)
    base_bridge = suite_cfg.bridge_config
    warmed_uni: set[tuple[str, int, int, int]] = set()
    warmed_het: set[tuple[str, int, int]] = set()
    n_runs = 0
    for pillar in ("mmlu", "arc_challenge"):
        if pillar not in pretokenized_mc:
            continue
        prompt_seqs, choice_rows = pretokenized_mc[pillar]
        if not prompt_seqs:
            continue
        max_ch_len = max((len(c) for row in choice_rows for c in row), default=1)
        all_eff_lens = [len(s) for s in prompt_seqs]
        if max_ch_len > 1:
            all_eff_lens.extend(
                len(p_s) + max(len(c) for c in c_r)
                for p_s, c_r in zip(prompt_seqs, choice_rows, strict=True)
            )
        pillar_cap = _compute_pillar_seq_cap_v80(pillar, tokenizer, datasets, suite_cfg, model=model)
        b_cap = min(int(suite_cfg.batch_size), len(prompt_seqs))
        uni_pairs, het_lens = _collect_mc_warmup_lengths_v80(
            all_eff_lens,
            sink_len=base_bridge.sink_len,
            local_window=base_bridge.local_window,
            page_size=base_bridge.page_size,
            prefill_q_chunk=base_bridge.prefill_q_chunk,
            batch_size=b_cap,
            pillar_cap=pillar_cap,
        )
        if not uni_pairs and not het_lens:
            continue
        # Multi-token choice tasks (ARC) invoke t_new=1 (c=2), N_m_tiles=1 (c=3), non-div16 (c=5) & div16 (c=17)!
        exact_local_cap = int(base_bridge.sink_len) + int(base_bridge.local_window) + int(base_bridge.page_size)
        uni_ch_lens = [2, 3, 5] + ([17] if max_ch_len >= 17 else []) if max_ch_len > 1 else [1, 1]
        h_bsz = min(3, b_cap)
        het_ch_rows = (
            [
                [[int(pad_id)] * (max(1, cl - (r % 2))) for cl in uni_ch_lens]
                for r in range(h_bsz)
            ]
            if max_ch_len > 1
            else [[[int(pad_id)], [int(pad_id)]] for _ in range(h_bsz)]
        )
        for arm in suite_cfg.arms:
            arm_cfg = base_bridge.with_arm(arm, max_seq_len=pillar_cap)
            if str(arm) == "A8" and arm_cfg.calib_table is not None:
                cal_ready = prepare_calibration_table_for_model_v80(arm_cfg.calib_table, model, run_dev)
                b_fields = {f: getattr(arm_cfg, f) for f in arm_cfg.__dataclass_fields__}
                b_fields["calib_table"] = cal_ready
                arm_cfg = CompetencyBridgeConfigV80(**b_fields)
            decode_cfg = arm_cfg.to_decode_config(backend.config_cls)
            max_w = max(1, pillar_cap - max(uni_ch_lens) - 1)
            with torch.no_grad(), backend.transpile_fn(model, config=decode_cfg):
                for b_u, raw_len in uni_pairs:
                    w_len = min(raw_len, max_w)
                    u_key = (str(arm), int(pillar_cap), b_u, w_len)
                    if u_key in warmed_uni:
                        continue
                    warmed_uni.add(u_key)
                    d_ids = torch.full((b_u, w_len), int(pad_id), dtype=torch.int64, device=run_dev)
                    d_mask = torch.ones((b_u, w_len), dtype=torch.int64, device=run_dev)
                    d_ch = [[[int(pad_id)] * cl for cl in uni_ch_lens] for _ in range(b_u)]
                    backend.score_choices_fn(
                        model, d_ids, d_ch, attention_mask=d_mask, pad_token_id=int(pad_id),
                        vocab_chunk_size=int(suite_cfg.vocab_chunk_size), length_normalize=False,
                    )
                    n_runs += 1
                if h_bsz >= 2:
                    for raw_h in het_lens:
                        # Ensure ALL rows b=0..h_bsz-1 (incl. b=2 CONST_div16=F/ROW_LENS_div16=T!) hit p_hi > 0
                        h_len = min(max(raw_h, exact_local_cap + h_bsz), max_w)
                        h_key = (str(arm), int(pillar_cap), h_len)
                        if h_key in warmed_het:
                            continue
                        warmed_het.add(h_key)
                        h_ids = torch.full((h_bsz, h_len), int(pad_id), dtype=torch.int64, device=run_dev)
                        h_mask = torch.ones((h_bsz, h_len), dtype=torch.int64, device=run_dev)
                        for r in range(1, h_bsz):
                            h_mask[r, :r] = 0
                        backend.score_choices_fn(
                            model, h_ids, het_ch_rows, attention_mask=h_mask, pad_token_id=int(pad_id),
                            vocab_chunk_size=int(suite_cfg.vocab_chunk_size), length_normalize=False,
                        )
                        n_runs += 1
            if run_dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
                torch.cuda.synchronize(run_dev)
    return n_runs


def _warmup_freegen_triton_kernels_v80(
    model: Any,
    tokenizer: Any,
    datasets: CompetencyDatasetsV80,
    suite_cfg: CompetencySuiteConfigV80,
    backend: DecodeBackendV80,
    dev: torch.device,
) -> int:
    """Compile ALL free-gen & long-context (GSM8K/HotpotQA/RULER) Triton kernels BEFORE monitor arms."""
    if not backend.is_live_bridge_decode:
        return 0
    first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    run_dev = first_param.device if first_param is not None else dev
    if dev.type == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() == 0 or run_dev.type != "cuda"
    ):
        return 0

    pad_id = _resolve_pad_token_id_v80(tokenizer)
    base_bridge = suite_cfg.bridge_config
    s_len, lw, p_sz = int(base_bridge.sink_len), int(base_bridge.local_window), int(base_bridge.page_size)
    min_cl = int(base_bridge.min_cross_level)
    exact_local_cap = s_len + lw + p_sz
    # Span lvl == min_cross_level AND lvl == min_cross_level + 1 (Chan merge) when pillar cap permits!
    cross_b_len = s_len + (p_sz << min_cl) + lw
    cross_c_len = s_len + (p_sz << (min_cl + 1)) + lw
    max_pos_emb = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    decode_reserve = max(int(suite_cfg.max_new_tokens_long_context), int(suite_cfg.profile_decode_tokens))

    # Build deduplicated (cap, bsizes, need_het, need_non16) specs across ALL requested free-gen + long_context pillars
    specs: list[tuple[int, tuple[int, ...], bool, bool]] = []
    fg_counts: dict[str, int] = {
        "humaneval": len(datasets.humaneval),
        "gsm8k": len(datasets.gsm8k),
        "math500": len(datasets.math500),
        "ifeval": len(datasets.ifeval),
    }
    for pillar in suite_cfg.pillars:
        if pillar in fg_counts:
            n_it = fg_counts[pillar]
            if n_it <= 0:
                continue
            cap = _compute_pillar_seq_cap_v80(pillar, tokenizer, datasets, suite_cfg, model=model)
            b_full = min(int(suite_cfg.batch_size), n_it)
            b_tail = n_it % int(suite_cfg.batch_size)
            bsizes = tuple(sorted({b for b in (b_full, b_tail) if b >= 1}, reverse=True))
            specs.append((cap, bsizes, True, True))
        elif pillar == "long_context":
            n_lc_tot = 4 * max(1, int(suite_cfg.long_context_n_per_task))
            b_lc = min(max(1, int(suite_cfg.long_context_batch_size)), n_lc_tot)
            b_lc_tail = n_lc_tot % b_lc
            # Always include B=1 for profile_context_efficiency_v80 (N_SHARDS coverage!)
            lc_bsizes = tuple(sorted({b for b in (b_lc, b_lc_tail, 1) if b >= 1}, reverse=True))
            for ctx_len in suite_cfg.context_lengths:
                c_tot = int(ctx_len)
                if (type(max_pos_emb) is int and c_tot > max_pos_emb) or (c_tot - decode_reserve < 32):
                    continue
                specs.append((c_tot, lc_bsizes, False, ((c_tot - decode_reserve) % 16) != 0))
    if not specs:
        return 0

    warmed: set[tuple[str, int, int, int, bool]] = set()
    n_runs = 0
    for arm in suite_cfg.arms:
        for cap, bsizes, need_het, need_non16 in specs:
            if cap <= exact_local_cap + 4:
                continue
            arm_cfg = base_bridge.with_arm(arm, max_seq_len=cap)
            if str(arm) == "A8" and arm_cfg.calib_table is not None:
                cal_ready = prepare_calibration_table_for_model_v80(arm_cfg.calib_table, model, run_dev)
                b_fields = {f: getattr(arm_cfg, f) for f in arm_cfg.__dataclass_fields__}
                b_fields["calib_table"] = cal_ready
                arm_cfg = CompetencyBridgeConfigV80(**b_fields)
            decode_cfg = arm_cfg.to_decode_config(backend.config_cls)
            max_w = max(1, cap - 5)
            w_target = min(max_w, max(exact_local_cap + 16, cross_c_len if max_w >= cross_c_len else cross_b_len))
            w_div16 = max(exact_local_cap + 1, (w_target // 16) * 16)
            if w_div16 > max_w:
                w_div16 = max_w
            # Pick a non-div16 length 1 token before a page boundary so decode steps 1..3 warm row_base=0/1/2 tree ops!
            k_pg = max(1, (min(max_w, max(exact_local_cap + p_sz + 3, cross_b_len + 3)) - s_len) // p_sz)
            w_het = s_len + k_pg * p_sz - (2 if (s_len % 16) == 1 else 1)
            if w_het > max_w:
                w_het = max_w if (max_w % 16) != 0 else max(1, max_w - 1)
            het_steps = 5 if (s_len % 16) == 1 else 4
            with torch.no_grad(), backend.transpile_fn(model, config=decode_cfg):
                for b_u in bsizes:
                    u_key = (str(arm), int(cap), int(b_u), int(w_div16), False)
                    if u_key not in warmed:
                        warmed.add(u_key)
                        d_ids = torch.full((b_u, w_div16), int(pad_id), dtype=torch.int64, device=run_dev)
                        d_mask = torch.ones((b_u, w_div16), dtype=torch.int64, device=run_dev)
                        backend.generate_fn(
                            model, d_ids, d_mask, max_new_tokens=2, eos_token_id=None,
                            pad_token_id=int(pad_id), vocab_chunk_size=int(suite_cfg.vocab_chunk_size),
                        )
                        n_runs += 1
                    if need_het and b_u >= 2 and w_het > exact_local_cap + 2 and (w_het + het_steps <= cap):
                        h_key = (str(arm), int(cap), int(b_u), int(w_het), True)
                        if h_key not in warmed:
                            warmed.add(h_key)
                            h_ids = torch.full((b_u, w_het), int(pad_id), dtype=torch.int64, device=run_dev)
                            h_mask = torch.ones((b_u, w_het), dtype=torch.int64, device=run_dev)
                            for r in range(1, b_u):
                                pad_n = r % 3
                                if pad_n > 0:
                                    h_mask[r, :pad_n] = 0
                            backend.generate_fn(
                                model, h_ids, h_mask, max_new_tokens=het_steps, eos_token_id=None,
                                pad_token_id=int(pad_id), vocab_chunk_size=int(suite_cfg.vocab_chunk_size),
                            )
                            n_runs += 1
                    elif need_non16 and (w_het % 16) != 0 and w_het > exact_local_cap and (w_het + 2 <= cap):
                        n_key = (str(arm), int(cap), int(b_u), int(w_het), False)
                        if n_key not in warmed:
                            warmed.add(n_key)
                            n_ids = torch.full((b_u, w_het), int(pad_id), dtype=torch.int64, device=run_dev)
                            n_mask = torch.ones((b_u, w_het), dtype=torch.int64, device=run_dev)
                            backend.generate_fn(
                                model, n_ids, n_mask, max_new_tokens=2, eos_token_id=None,
                                pad_token_id=int(pad_id), vocab_chunk_size=int(suite_cfg.vocab_chunk_size),
                            )
                            n_runs += 1
            if run_dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0:
                torch.cuda.synchronize(run_dev)
    return n_runs


def run_live_hf_competency_v80(
    *,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    model_revision: str | None = None,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    config: CompetencySuiteConfigV80 | None = None,
    calib_table_path: Path | None = None,
    dataset_revisions: Mapping[str, str] | None = None,
    humaneval_n: int | None = None,
    gsm8k_n: int | None = 200,
    math_n: int | None = 200,
    mmlu_n: int | None = 400,
    arc_n: int | None = None,
    ifeval_n: int | None = None,
    multidoc_n: int | None = 16,
    load_dataset_fn: Callable[..., Any] | None = None,
    auto_model_cls: Any | None = None,
    auto_tokenizer_cls: Any | None = None,
    backend: DecodeBackendV80 | None = None,
) -> dict[str, Any]:
    """Fail-closed live CUDA entrypoint running unmodified Dense vs. Transpiled Chord on HF checkpoint."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"Rule 1 fail-closed: --live-hf requires an active CUDA GPU (got device={device!r}, "
            f"cuda_available={torch.cuda.is_available()})"
        )
    base_cfg = config or CompetencySuiteConfigV80()
    if base_cfg.strict_stop_and_fix is not True:
        raise ValueError("Rule 3 fail-closed: --live-hf requires strict_stop_and_fix=True (`P0.1`)")
    bridge_cfg = base_cfg.bridge_config
    cal_sha = base_cfg.calib_table_sha256
    if calib_table_path is not None:
        cal_tbl, cal_sha = load_bucket_calibration_table_v80(calib_table_path)
        b_fields = {f: getattr(bridge_cfg, f) for f in bridge_cfg.__dataclass_fields__}
        b_fields["calib_table"] = cal_tbl
        bridge_cfg = CompetencyBridgeConfigV80(**b_fields)
    out_path = base_cfg.output_path or Path("transpiled_competency_live_result.json")
    s_fields = {f: getattr(base_cfg, f) for f in base_cfg.__dataclass_fields__}
    s_fields.update(
        bridge_config=bridge_cfg,
        calib_table_sha256=cal_sha,
        require_calibrated_a8=True,
        output_path=out_path,
    )
    suite_cfg = CompetencySuiteConfigV80(**s_fields)
    _validate_suite_config_v80(suite_cfg)

    resolved_backend = backend if backend is not None else resolve_decode_backend_v80(require_live=True)
    if not resolved_backend.is_live_bridge_decode:
        raise RuntimeError("Rule 1 fail-closed: --live-hf requires live chord_v80.dense_bridge_decode (zero fallback)")

    model, tokenizer, resolved_rev = load_hf_model_and_tokenizer_v80(
        model_id,
        model_revision=model_revision,
        device=str(dev),
        dtype_str=dtype_str,
        auto_model_cls=auto_model_cls,
        auto_tokenizer_cls=auto_tokenizer_cls,
    )
    p_set = set(suite_cfg.pillars)
    ld = load_dataset_fn
    d_revs = dict(dataset_revisions or {})
    pinned_revs: dict[str, str] = {}
    datasets = CompetencyDatasetsV80(
        humaneval=load_humaneval_dataset_v80(
            max_problems=humaneval_n, revision=d_revs.get("openai/openai_humaneval"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "humaneval" in p_set else (),
        gsm8k=load_gsm8k_dataset_v80(
            max_problems=gsm8k_n, revision=d_revs.get("openai/gsm8k"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "gsm8k" in p_set else (),
        math500=load_math500_dataset_v80(
            max_problems=math_n, revision=d_revs.get("HuggingFaceH4/MATH-500"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "math500" in p_set else (),
        mmlu=load_mmlu_dataset_v80(
            max_items=mmlu_n, revision=d_revs.get("cais/mmlu"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "mmlu" in p_set else (),
        arc_challenge=load_arc_challenge_dataset_v80(
            max_items=arc_n, revision=d_revs.get("allenai/ai2_arc"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "arc_challenge" in p_set else (),
        ifeval=load_ifeval_dataset_v80(
            max_prompts=ifeval_n, revision=d_revs.get("google/IFEval"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "ifeval" in p_set else (),
        multidoc_qa_sources=load_multidoc_qa_dataset_v80(
            max_items=multidoc_n, revision=d_revs.get("hotpotqa/hotpot_qa"),
            load_dataset_fn=ld, revisions_out=pinned_revs,
        ) if "long_context" in p_set else None,
    )

    # Pre-tokenize MC/Math, pre-build HotpotQA/RULER suites & warm ALL Triton kernels BEFORE monitor arms!
    pretokenized_mc: dict[str, tuple[list[list[int]], list[list[list[int]]]]] = {}
    try:
        if "mmlu" in p_set and datasets.mmlu:
            pretokenized_mc["mmlu"] = pretokenize_mc_items_v80(tokenizer, datasets.mmlu, store_cache=True)
        if "arc_challenge" in p_set and datasets.arc_challenge:
            pretokenized_mc["arc_challenge"] = pretokenize_mc_items_v80(
                tokenizer, datasets.arc_challenge, store_cache=True
            )
        if "gsm8k" in p_set and datasets.gsm8k:
            pretokenize_math_problems_v80(
                tokenizer, datasets.gsm8k, benchmark_name="gsm8k", prompt_fn=format_gsm8k_prompt_v80, store_cache=True
            )
        if "math500" in p_set and datasets.math500:
            pretokenize_math_problems_v80(
                tokenizer,
                datasets.math500,
                benchmark_name="math500",
                prompt_fn=format_math500_prompt_v80,
                store_cache=True,
            )
        if "long_context" in p_set:
            max_pos_emb = getattr(getattr(model, "config", None), "max_position_embeddings", None)
            decode_reserve = max(int(suite_cfg.max_new_tokens_long_context), int(suite_cfg.profile_decode_tokens))
            for ctx_len in suite_cfg.context_lengths:
                c_tot = int(ctx_len)
                p_bud = c_tot - decode_reserve
                if p_bud >= 32 and not (type(max_pos_emb) is int and c_tot > max_pos_emb):
                    prebuild_long_context_suite_v80(
                        tokenizer,
                        context_len=p_bud,
                        n_per_task=suite_cfg.long_context_n_per_task,
                        multidoc_sources=datasets.multidoc_qa_sources,
                        seed=suite_cfg.seed,
                        store_cache=True,
                    )
        _warmup_mc_triton_kernels_v80(
            model, tokenizer, datasets, suite_cfg, resolved_backend, dev, pretokenized_mc
        )
        _warmup_freegen_triton_kernels_v80(
            model, tokenizer, datasets, suite_cfg, resolved_backend, dev
        )
        with GPUMonitorThreadV80(
            interval_s=float(suite_cfg.monitor_interval_s),
            strict_stop_and_fix=bool(suite_cfg.strict_stop_and_fix),
        ) as mon:
            res = run_paired_competency_suite_v80(
                model,
                tokenizer,
                datasets,
                config=suite_cfg,
                backend=resolved_backend,
                device=dev,
                model_id=model_id,
                model_revision=resolved_rev,
                dtype_str=dtype_str,
                dataset_revisions=pinned_revs,
                gpu_monitor=mon,
                synthetic_verification_only=False,
            )
    finally:
        clear_pretokenized_mc_cache_v80()
        clear_pretokenized_math_cache_v80()
        clear_prebuilt_long_context_cache_v80()
    # Attach post-exit monitor summary (monitor thread is now joined!) and fail closed if triggered (`P0.1`/`P2.5`)
    res["gpu_monitor"] = _summarize_gpu_monitor_v80(mon)
    if bool(mon.stop_and_fix_triggered):
        res["status"] = "aborted_stop_and_fix"
        res["free_generation_evidence"] = None
        res["free_generation_evidence_by_arm"] = {}
        _flush_partial_checkpoint_v80(_partial_checkpoint_path_v80(suite_cfg.output_path), res)
        atomic_write_text(out_path, dumps_strict_rfc8259(res) + "\n")
        raise RuntimeError(
            f"Rule 3 STOP-AND-FIX triggered during live evaluation/finalization: {list(mon.stop_and_fix_alerts)!r}"
        )
    _flush_partial_checkpoint_v80(_partial_checkpoint_path_v80(suite_cfg.output_path), res)
    atomic_write_text(out_path, dumps_strict_rfc8259(res) + "\n")
    return res
