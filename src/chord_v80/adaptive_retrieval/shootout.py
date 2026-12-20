# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Model-agnostic same-configuration 5-arm retrieval + speed shootout engine."""

from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.adaptive_retrieval.config import (
    _VALID_ARMS,
    AdaptiveDyadicConfigV80,
    _import_eval_suite_v73,
    _validate_bool_strict,
    _validate_int_strict,
    _validate_seed_strict,
)
from chord_v80.adaptive_retrieval.hf_patch import (
    patch_hf_model_adaptive_dyadic_v80,
    unpatch_hf_model_v80,
)
from chord_v80.adaptive_retrieval.hf_utils import (
    _detect_rotary_dim_from_config,
    _forward_last_logit_only,
    _summarize_stats_host,
)
from chord_v80.adaptive_retrieval.probes import (
    generate_multidepth_distractor_probes_v80,
    score_complete_answer_v80,
)


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _reset_and_read_peak_bytes(dev: torch.device, *, reset: bool) -> int:
    if dev.type != "cuda":
        return 0
    if reset:
        torch.cuda.reset_peak_memory_stats(dev)
        return 0
    return int(torch.cuda.max_memory_allocated(dev))


def _timed_call(dev: torch.device, fn: Any) -> tuple[Any, float]:
    if dev.type == "cuda":
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = fn()
        ev1.record()
        torch.cuda.synchronize(dev)
        return out, float(ev0.elapsed_time(ev1))
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def run_same_config_shootout_on_model_v80(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_name: str,
    dev: torch.device,
    run_dtype: torch.dtype,
    gpu_name: str,
    cc_str: str,
    context_lengths: Sequence[int] = (2048, 8192, 16384, 32768, 65536, 131072),
    depths: Sequence[float] = (0.05, 0.25, 0.50, 0.75, 0.95),
    decoy_counts: Sequence[int] = (0, 8, 64),
    trials_per_cell: int = 2,
    extra_page_budget: int = 8,
    beam_width: int = 2,
    page_size: int = 16,
    window_size: int = 256,
    sink_tokens: int = 4,
    max_new_tokens: int = 12,
    seed: int = 20261219,
    arms: Sequence[str] = _VALID_ARMS,
    allow_extrapolation: bool = False,
    synthetic_verification_only: bool = False,
    warmup_len: int = 64,
) -> dict[str, Any]:
    """Run the exact same-configuration 5-arm retrieval + speed shootout on a loaded model."""
    seed_i = _validate_seed_strict(seed, "seed")
    mnt = _validate_int_strict(max_new_tokens, "max_new_tokens", min_val=1, max_val=2048)
    _validate_bool_strict(allow_extrapolation, "allow_extrapolation")
    if len(arms) == 0:
        raise ValueError("arms must be nonempty (`B14`)")
    for a_name in arms:
        if a_name not in _VALID_ARMS:
            raise ValueError(f"Unknown arm {a_name!r}; expected subset of {_VALID_ARMS}")

    eval73 = _import_eval_suite_v73()
    model.eval()
    txt_cfg = getattr(model.config, "text_config", model.config)
    head_dim = int(getattr(txt_cfg, "head_dim", int(txt_cfg.hidden_size) // int(txt_cfg.num_attention_heads)))
    rotary_dim = _detect_rotary_dim_from_config(model.config, head_dim)
    native_max_pos = int(getattr(txt_cfg, "max_position_embeddings", 32768))
    if not allow_extrapolation and max(context_lengths) + mnt > native_max_pos:
        raise ValueError(
            f"Requested max context {max(context_lengths)} + {mnt} > model native "
            f"max_position_embeddings={native_max_pos}; pass allow_extrapolation=True explicitly (`B14`/`B22`)."
        )

    is_partial_rope = rotary_dim < head_dim
    num_dir_inv = 4 if is_partial_rope else 0
    num_dir_full = 4 if is_partial_rope else 8

    probes = generate_multidepth_distractor_probes_v80(
        context_lengths=context_lengths,
        depths=depths,
        decoy_counts=decoy_counts,
        trials_per_cell=trials_per_cell,
        seed=seed_i,
        tokenizer=tokenizer,
        page_size=page_size,
    )

    runtime_id_base = {
        "model_name": model_name,
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "dtype": str(run_dtype),
        "gpu_name": gpu_name,
        "cc": cc_str,
        "max_new_tokens": mnt,
        "rotary_dim": rotary_dim,
        "head_dim": head_dim,
        "seed": seed_i,
    }

    arm_configs: dict[str, AdaptiveDyadicConfigV80] = {}
    for arm_name in arms:
        arm_configs[arm_name] = AdaptiveDyadicConfigV80(
            sink_tokens=sink_tokens,
            window_size=window_size,
            page_size=page_size,
            beam_width=beam_width,
            extra_page_budget=extra_page_budget if arm_name == "adaptive_envelope" else 0,
            envelope_mode="box_ball_pair",
            rotary_dim=rotary_dim,
            rope_layout="split_half",
            routing_mode=arm_name,  # type: ignore[arg-type]
            num_dir_inv=num_dir_inv,
            num_dir_full=num_dir_full,
        )

    records: list[dict[str, Any]] = []
    max_ctx = max(context_lengths) + mnt + 64
    arm_order = list(arm_configs.items())
    random.Random(seed_i).shuffle(arm_order)
    total_prompt_tokens_all = sum(len(p.prompt_token_ids or ()) for p in probes)
    warm_t = min(warmup_len, max(4, native_max_pos))

    with torch.no_grad():
        for arm_name, arm_cfg in arm_order:
            wrappers = patch_hf_model_adaptive_dyadic_v80(model, arm_cfg, max_seqlen=max_ctx)
            try:
                warm_ids = torch.ones((1, warm_t), device=dev, dtype=torch.int64)
                warm_pos = torch.arange(warm_t, device=dev, dtype=torch.int64).unsqueeze(0)
                _forward_last_logit_only(model, input_ids=warm_ids, position_ids=warm_pos, use_cache=True)
                _sync_device(dev)

                for probe in probes:
                    for w in wrappers:
                        w.reset_cache()
                    if probe.prompt_token_ids is None:
                        raise ValueError("Token-exact probe is missing prompt_token_ids")
                    input_ids = torch.tensor([list(probe.prompt_token_ids)], device=dev, dtype=torch.int64)
                    prompt_tokens = int(input_ids.size(1))
                    exp_ans_ids = tokenizer(f"{probe.expected_answer}.", add_special_tokens=False)["input_ids"]
                    exp_first_id = int(exp_ans_ids[0]) if exp_ans_ids else None

                    _sync_device(dev)
                    _reset_and_read_peak_bytes(dev, reset=True)
                    pos_pre = torch.arange(prompt_tokens, device=dev, dtype=torch.int64).unsqueeze(0)
                    (last_lg, past_kv), prefill_ms = _timed_call(
                        dev,
                        lambda ids=input_ids, pos=pos_pre: _forward_last_logit_only(
                            model, input_ids=ids, position_ids=pos, use_cache=True
                        ),
                    )

                    next_tok = last_lg.argmax(dim=-1)
                    first_tid = int(next_tok[0, 0].item())
                    gen_ids = [first_tid]
                    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None

                    def _decode_loop(
                        start_tok: torch.Tensor = next_tok,
                        start_kv: Any = past_kv,
                        start_pos: int = prompt_tokens,
                        first_id: int = first_tid,
                        stop_eos: int | None = eos_id,
                    ) -> list[int]:
                        out_ids: list[int] = []
                        if stop_eos is not None and first_id == stop_eos:
                            return out_ids
                        cur_tok = start_tok
                        cur_kv = start_kv
                        cur_pos = start_pos
                        for _ in range(mnt - 1):
                            pos_dec = torch.full((1, 1), cur_pos, device=dev, dtype=torch.int64)
                            cpos_dec = torch.full((1,), cur_pos, device=dev, dtype=torch.int64)
                            call_kw: dict[str, Any] = {
                                "input_ids": cur_tok,
                                "position_ids": pos_dec,
                                "use_cache": True,
                            }
                            if cur_kv is not None:
                                call_kw["past_key_values"] = cur_kv
                                call_kw["cache_position"] = cpos_dec
                            dec_lg, cur_kv = _forward_last_logit_only(model, **call_kw)
                            cur_pos += 1
                            cur_tok = dec_lg.argmax(dim=-1)
                            tid = int(cur_tok[0, 0].item())
                            out_ids.append(tid)
                            if stop_eos is not None and tid == stop_eos:
                                break
                        return out_ids

                    extra_ids, dec_total_ms = _timed_call(dev, _decode_loop)
                    gen_ids.extend(extra_ids)
                    dec_steps = max(1, len(gen_ids) - 1)
                    dec_ms_tok = dec_total_ms / float(dec_steps)
                    peak_bytes = _reset_and_read_peak_bytes(dev, reset=False)

                    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                    complete_ok, first_ok = score_complete_answer_v80(
                        gen_text,
                        probe.expected_answer,
                        generated_token_ids=gen_ids,
                        expected_first_token_id=exp_first_id,
                        require_period_delimiter=True,
                    )

                    pf_all = [st for w in wrappers for st in w.prefill_stats]
                    dc_all = [st for w in wrappers for st in w.decode_stats]
                    pf_sum = _summarize_stats_host(pf_all, arm_cfg.extra_page_budget)
                    dc_sum = _summarize_stats_host(dc_all, arm_cfg.extra_page_budget)

                    pol_hash = arm_cfg.policy_hash(runtime_id_base)
                    run_hash = hashlib.sha256(f"{pol_hash}:{probe.probe_id}:{probe.prompt_sha256}".encode()).hexdigest()

                    records.append(
                        {
                            "policy_hash": pol_hash,
                            "run_hash": run_hash,
                            "pair_key": probe.probe_id,
                            "model_name": model_name,
                            "backend_actual": wrappers[0].backend_actual,
                            "gpu_name": gpu_name,
                            "dtype": str(run_dtype),
                            "arm": arm_name,
                            "context_length_target": probe.context_length,
                            "prompt_tokens": prompt_tokens,
                            "total_positions": prompt_tokens + len(gen_ids),
                            "extrapolation_beyond_native": (prompt_tokens + len(gen_ids)) > native_max_pos,
                            "depth_target": probe.depth_target,
                            "depth_actual": probe.depth_actual,
                            "needle_token_span": list(probe.needle_token_span) if probe.needle_token_span else None,
                            "page_crossing": probe.page_crossing,
                            "decoys": probe.num_decoys,
                            "decoys_before_target": probe.decoys_before_target,
                            "decoys_after_target": probe.decoys_after_target,
                            "seed": probe.seed,
                            "complete_exact": complete_ok,
                            "first_token_exact": first_ok,
                            "generated_token_ids": gen_ids,
                            "generated_preview": gen_text[:40],
                            "expected_answer": probe.expected_answer,
                            "B_open": arm_cfg.extra_page_budget,
                            "prefill_ms": prefill_ms,
                            "decode_ms_per_token": dec_ms_tok,
                            "peak_bytes": peak_bytes,
                            "prefill_stats": pf_sum,
                            "decode_stats": dc_sum,
                        }
                    )
            finally:
                unpatch_hf_model_v80(model)

    ds_desc = {
        "name": "chord_v80_token_exact_multidepth_distractor_niah",
        "split": "eval",
        "domain": "retrieval_passkey",
        "token_count": int(total_prompt_tokens_all),
        "n_docs": int(len(probes)),
    }
    provenance = eval73.build_provenance_metadata(
        device=str(dev),
        datasets=[ds_desc],
        teacher_config={
            "model_name": model_name,
            "native_max_pos": native_max_pos,
            "rotary_dim": rotary_dim,
            "head_dim": head_dim,
        },
        student_config={
            "arms": list(arms),
            "extra_page_budget": extra_page_budget,
            "beam_width": beam_width,
            "page_size": page_size,
            "dtype": str(run_dtype),
        },
        seeds={"main": seed_i},
        notes={
            "dtype": str(run_dtype),
            "gpu_name": gpu_name,
            "compute_capability": cc_str,
        },
    )

    out_obj = {
        "schema_version": "chord_v80_adaptive_dyadic_live_shootout_v2",
        "synthetic_verification_only": synthetic_verification_only,
        "provenance": provenance,
        "model_name": model_name,
        "gpu_name": gpu_name,
        "compute_capability": cc_str,
        "dtype": str(run_dtype),
        "rotary_dim": rotary_dim,
        "head_dim": head_dim,
        "native_max_position_embeddings": native_max_pos,
        "records": records,
    }
    eval73.assert_strict_rfc8259_json(out_obj)
    return out_obj
