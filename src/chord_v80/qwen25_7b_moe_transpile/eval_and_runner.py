# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B Chord MoE + N-Gram evaluator, smoke & live L4 runner."""

from __future__ import annotations

import importlib
import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.hf_unwrap import unwrap_text_backbone_v80
from chord_v80.hub.provenance import (
    build_run_provenance_v80,
    validate_run_provenance_v80,
)
from chord_v80.neural_upscaling.cli import GPUMonitorThreadV80
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    DEFAULT_QWEN25_7B_MODEL_ID_V80,
    DEFAULT_QWEN25_7B_REV_V80,
    STEP1_SCHEMA_VERSION_V80,
    Step1TranspileConfigV80,
    compute_step1_param_and_vram_ledger_v80,
)
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import (
    compute_chunked_kl_and_top1_v80,
    forward_backbone_hidden_masked_v80,
    masked_mean_nll_v80,
    verify_lean_m61_witness_parity_v80,
)
from chord_v80.qwen25_7b_moe_transpile.transpiler import (
    Qwen25MoETranspileHandleV80,
    transpile_qwen25_to_chord_moe_v80,
)
from chord_v80.transpile_recipe.self_spec_decode import (
    SelfSpecDecodeConfigV80,
    direct_greedy_generate_v80,
    self_speculative_generate_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

__all__ = [
    "check_ozaki_fp64_env_v80",
    "compute_chunked_kl_and_top1_v80",
    "evaluate_step1_student_vs_dense_v80",
    "run_live_hf_step1_v80",
    "run_step1_smoke_v80",
    "write_strict_json_v80",
]


def check_ozaki_fp64_env_v80() -> dict[str, Any]:
    """Verify Rule 5 Ozaki cuBLAS FP64 emulation environment variables."""
    emul = os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION", "")
    strat = os.environ.get("CUBLAS_EMULATION_STRATEGY", "")
    return {
        "CUBLAS_EMULATE_DOUBLE_PRECISION": emul,
        "CUBLAS_EMULATION_STRATEGY": strat,
        "ozaki_enforced": (emul == "1" and strat == "performant"),
    }


def write_strict_json_v80(path: Path, payload: dict[str, Any]) -> None:
    """Write strict RFC-8259 JSON (``allow_nan=False``) creating parent directories automatically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


_masked_mean_nll_v80 = masked_mean_nll_v80


@torch.no_grad()
def evaluate_step1_student_vs_dense_v80(
    model: nn.Module,
    handle: Qwen25MoETranspileHandleV80,
    eval_input_ids: Tensor,
    *,
    h_dense_eval: Tensor,
    dense_nll: float,
    eval_attention_mask: Tensor | None = None,
    max_new_tokens: int = 8,
    vocab_chunk: int = 2048,
    max_batch_tokens: int = 2048,
    require_spec_parity: bool = True,
) -> dict[str, Any]:
    """Evaluate transpiled Step 1 student vs dense reference (masked KL/NLL/top-1 + strict MTP self-spec parity)."""
    bb = unwrap_text_backbone_v80(model)
    dev = bb.lm_head.weight.device
    ev_ids = eval_input_ids.to(device=dev)
    ev_mask = eval_attention_mask.to(device=dev, dtype=torch.bool) if eval_attention_mask is not None else None
    handle.reset_ngram_history()
    h_student_eval = forward_backbone_hidden_masked_v80(
        bb, ev_ids, attention_mask=ev_mask, max_batch_tokens=max_batch_tokens
    )

    kl_stats = compute_chunked_kl_and_top1_v80(
        h_dense_eval.to(device=dev),
        h_student_eval,
        bb.lm_head,
        valid_mask=ev_mask,
        vocab_chunk=vocab_chunk,
    )
    student_nll = _masked_mean_nll_v80(
        h_student_eval,
        ev_ids,
        bb.lm_head.weight.detach(),
        attention_mask=ev_mask,
        vocab_chunk=vocab_chunk,
    )

    spec_report: dict[str, Any] = {"evaluated": False}
    if handle.mtp_head is not None and int(ev_ids.size(0)) >= 1 and int(max_new_tokens) >= 1:
        max_p = max(1, handle.config.max_seq_len - int(max_new_tokens) - 4)
        if ev_mask is not None:
            # Non-nonzero stable compaction of unpadded real prompt tokens (0 aten.nonzero.default!)
            m0 = ev_mask[0].to(torch.int64)
            n_real = int(ev_ids.size(1)) if _is_fake_mode_active() else max(1, int(m0.sum().item()))
            perm0 = torch.argsort(m0, descending=True, stable=True)[: min(n_real, max_p)]
            prompt_1 = ev_ids[0].index_select(0, perm0).unsqueeze(0)
        else:
            prompt_1 = ev_ids[:1, : min(int(ev_ids.size(1)), max_p)]
        handle.reset_ngram_history()
        greedy_ids = direct_greedy_generate_v80(model, prompt_1, max_new_tokens=int(max_new_tokens))
        handle.reset_ngram_history()
        spec_cfg = SelfSpecDecodeConfigV80(
            max_new_tokens=int(max_new_tokens),
            gamma=handle.config.mtp_gamma,
            vocab_cap=min(64, handle.config.vocab_size),
            temperature=0.0,
        )
        spec_res = self_speculative_generate_v80(model, handle.mtp_head, prompt_1, config=spec_cfg)
        exact_match = bool(
            tuple(greedy_ids.shape) == tuple(spec_res.output_ids.shape)
            and bool((greedy_ids == spec_res.output_ids).all().item())
        )
        if require_spec_parity and not exact_match:
            raise RuntimeError(
                f"Self-speculative decode diverged from direct greedy decode: "
                f"greedy={greedy_ids.tolist()} vs spec={spec_res.output_ids.tolist()}"
            )
        spec_report = {
            "evaluated": True,
            "greedy_exact_match": exact_match,
            "mean_emitted_per_cycle": float(spec_res.mean_emitted_per_cycle),
            "verify_cycles": int(spec_res.verify_cycles),
            "generated_tokens": int(spec_res.generated_tokens),
        }

    return {
        "mean_forward_kl": kl_stats["mean_kl"],
        "max_forward_kl": kl_stats["max_kl"],
        "top1_agreement": kl_stats["top1_agreement"],
        "hidden_rel_l2": kl_stats["hidden_rel_l2"],
        "dense_nll": float(dense_nll),
        "student_nll": float(student_nll),
        "delta_nll": float(student_nll - dense_nll),
        "self_spec_decode": spec_report,
    }


def _make_deterministic_token_batch_v80(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    *,
    seed: int,
    device: torch.device,
) -> Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randint(0, int(vocab_size), (int(batch_size), int(seq_len)), generator=gen, dtype=torch.int64).to(
        device=device
    )


def run_step1_smoke_v80(
    *,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    out_json: str | Path | None = None,
    use_dp_heterogeneous_k: bool = False,
) -> dict[str, Any]:
    """Run full end-to-end Step 1 smoke test on ``MiniQwen2ForCausalLMV80`` with strict provenance."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    cfg = Step1TranspileConfigV80.mini_smoke()
    if use_dp_heterogeneous_k:
        cfg = Step1TranspileConfigV80(**{**cfg.__dict__, "use_dp_heterogeneous_k": True})

    m_cfg = MiniQwen2ConfigV80(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff_dense,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_q_heads,
        num_key_value_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
    )
    model = build_mini_qwen2_v80(m_cfg, device=dev, dtype=dtype, seed=cfg.seed)
    cal_ids = _make_deterministic_token_batch_v80(4, 24, cfg.vocab_size, seed=cfg.seed + 1, device=dev)
    eval_ids = _make_deterministic_token_batch_v80(2, 20, cfg.vocab_size, seed=cfg.seed + 2, device=dev)

    lean_m61 = verify_lean_m61_witness_parity_v80(device=dev)

    bb = unwrap_text_backbone_v80(model)
    with torch.no_grad():
        h_dense_eval = forward_backbone_hidden_masked_v80(bb, eval_ids)
        dense_nll = _masked_mean_nll_v80(h_dense_eval, eval_ids, bb.lm_head.weight.detach(), vocab_chunk=128)

    with transpile_qwen25_to_chord_moe_v80(model, cal_ids, cfg, max_cached_tokens=64) as handle:
        summary = handle.summary_dict()
        eval_metrics = evaluate_step1_student_vs_dense_v80(
            model,
            handle,
            eval_ids,
            h_dense_eval=h_dense_eval,
            dense_nll=dense_nll,
            max_new_tokens=6,
            vocab_chunk=128,
            require_spec_parity=True,
        )

    with torch.no_grad():
        h_restored = forward_backbone_hidden_masked_v80(bb, eval_ids)
        restore_max_err = float((h_restored.to(torch.float64) - h_dense_eval.to(torch.float64)).abs().amax().item())

    wall_s = time.perf_counter() - t0
    prov = build_run_provenance_v80(
        source_paths=(Path(__file__).resolve(),),
        model_id="mini_qwen2_step1_smoke",
        model_revision="synthetic_smoke",
        entrypoint="chord_v80.qwen25_7b_moe_transpile.run_step1_smoke_v80",
        seeds={"step1_seed": cfg.seed},
        extra={
            "schema_version": STEP1_SCHEMA_VERSION_V80,
            "mode": "smoke",
            "device": str(dev),
            "dtype": str(dtype).replace("torch.", ""),
        },
        probe_packages=(dev.type == "cuda"),
    )
    validate_run_provenance_v80(prov)

    payload: dict[str, Any] = {
        "schema_version": STEP1_SCHEMA_VERSION_V80,
        "mode": "smoke",
        "device": str(dev),
        "dtype": str(dtype).replace("torch.", ""),
        "wall_seconds": float(wall_s),
        "lean_m61_witness_parity": lean_m61,
        "transpile_summary": summary,
        "eval_metrics": eval_metrics,
        "restore_max_abs_err": restore_max_err,
        "restore_exact": bool(math.isfinite(restore_max_err) and restore_max_err <= 1.0e-5),
        "provenance": prov,
    }
    if out_json is not None:
        write_strict_json_v80(Path(out_json), payload)
    return payload


def _build_live_calibration_batches_v80(
    tokenizer: Any,
    *,
    cal_texts: Sequence[str],
    eval_texts: Sequence[str],
    seq_len: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Encode live calibration & evaluation texts returning ``(cal_ids, cal_mask, eval_ids, eval_mask)``."""

    def _encode_block(texts: Sequence[str]) -> tuple[Tensor, Tensor]:
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        raw_pad = getattr(tokenizer, "pad_token_id", None)
        if raw_pad is not None:
            pad_id = int(raw_pad)
        else:
            raw_eos = getattr(tokenizer, "eos_token_id", None)
            pad_id = int(raw_eos) if raw_eos is not None else 0
        for txt in texts:
            ids = list(tokenizer.encode(txt, add_special_tokens=False))[:seq_len]
            n_real = len(ids)
            if n_real < seq_len:
                ids = ids + [pad_id] * (seq_len - n_real)
            rows.append(ids)
            masks.append([1] * n_real + [0] * (seq_len - n_real))
        return (
            torch.tensor(rows, device=device, dtype=torch.int64),
            torch.tensor(masks, device=device, dtype=torch.int64),
        )

    c_ids, c_m = _encode_block(cal_texts)
    e_ids, e_m = _encode_block(eval_texts)
    return c_ids, c_m, e_ids, e_m


_DEFAULT_LIVE_CAL_TEXTS_V80: tuple[str, ...] = (
    "Derive the Cauchy-Schwarz inequality in an arbitrary real inner-product space by minimizing ||u - t v||^2 "
    "over real t, characterize the exact equality condition, and prove the triangle inequality step by step.",
    "Implement iterative binary search in Python over a sorted list of integers, state the exact loop invariant "
    "maintained at the start of every iteration, prove termination in O(log n) steps, and analyze off-by-one hazards.",
    "Compare multi-head attention, multi-query attention, and grouped-query attention in autoregressive transformers "
    "by computing exact KV-cache memory bytes per token and arithmetic intensity during single-batch decoding.",
    "Solve the second-order linear recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with initial conditions a_0 = 1 and "
    "a_1 = 4 using its characteristic polynomial, verify the closed form for n = 2, 3, 4, and discuss stability.",
    "Explain how rotary positional embeddings encode relative token distances in dot-product attention, why high "
    "frequency planes oscillate rapidly over long spans, and how low-frequency planes preserve long-range retrieval.",
    "Write a self-contained dynamic programming algorithm for the 0-1 knapsack problem with space optimization, "
    "explain why iterating capacities in reverse order prevents item reuse, and trace an example with four items.",
    "Summarize the difference between forward KL divergence D_KL(P || Q) and reverse KL divergence D_KL(Q || P) in "
    "knowledge distillation, including mode-covering versus mode-seeking behavior on sharp next-token distributions.",
    "Analyze virtual memory page tables and translation lookaside buffers in modern operating systems, explaining "
    "multi-level radix page walks, TLB miss penalties, and why large pages reduce address-translation overhead.",
)
_DEFAULT_LIVE_EVAL_TEXTS_V80: tuple[str, ...] = (
    "Prove that every finite integral domain is a field by showing left multiplication by any nonzero element is "
    "injective and hence surjective on a finite set, and illustrate the construction explicitly on Z/7Z.",
    "Explain why single-batch autoregressive transformer decoding is memory-bandwidth bound on modern GPUs and "
    "derive the exact HBM traffic speedup from activating a sparse subset of MLP experts alongside dyadic KV states.",
)


def _estimate_non_swiglu_params_from_cfg_v80(tcfg: Any) -> int:
    """Model-agnostic parameter estimate for non-SwiGLU backbone tensors (embeddings + GQA + norms + lm_head)."""
    nl = int(tcfg.num_hidden_layers)
    d = int(tcfg.hidden_size)
    hq = int(tcfg.num_attention_heads)
    hkv = int(tcfg.num_key_value_heads)
    dh = d // hq
    v = int(tcfg.vocab_size)
    tied = bool(getattr(tcfg, "tie_word_embeddings", False))
    emb = v * d * (1 if tied else 2)
    attn = nl * (2 * d * hq * dh + 2 * d * hkv * dh + hq * dh + 2 * hkv * dh)
    norms = (2 * nl + 1) * d
    return emb + attn + norms


def _check_pre_load_l4_admission_v80(
    model_id: str,
    revision: str,
    *,
    dt: torch.dtype,
    w_keep: int,
    k_active: int,
    beam_width: int,
    use_dp_heterogeneous_k: bool,
    cal_batch_size: int = 8,
    cal_seq_len: int = 128,
) -> None:
    """R2-P0-1(c) + R3-P0-1(a): Fail closed via HF ``AutoConfig`` metadata BEFORE allocating GPU weights!"""
    try:
        tf_mod = importlib.import_module("transformers")
    except ModuleNotFoundError:
        return
    hf_cfg = tf_mod.AutoConfig.from_pretrained(model_id, revision=revision)
    tcfg = getattr(hf_cfg, "text_config", hf_cfg)
    pre_cfg = Step1TranspileConfigV80(
        num_layers=int(tcfg.num_hidden_layers),
        d_model=int(tcfg.hidden_size),
        d_ff_dense=int(tcfg.intermediate_size),
        num_q_heads=int(tcfg.num_attention_heads),
        num_kv_heads=int(tcfg.num_key_value_heads),
        head_dim=int(tcfg.hidden_size) // int(tcfg.num_attention_heads),
        vocab_size=int(tcfg.vocab_size),
        non_swiglu_params=_estimate_non_swiglu_params_from_cfg_v80(tcfg),
        w_keep=int(w_keep),
        k_active=int(k_active),
        beam_width=int(beam_width),
        use_dp_heterogeneous_k=bool(use_dp_heterogeneous_k),
        elem_bytes=int(dt.itemsize),
    )
    pre_led = compute_step1_param_and_vram_ledger_v80(
        pre_cfg,
        kv_dtype=dt,
        cal_batch_size=int(cal_batch_size),
        cal_seq_len=int(cal_seq_len),
    )
    if not pre_led.fits_l4_24gb:
        raise RuntimeError(f"Step 1 pre-load L4 VRAM admission failed before GPU weight load: {pre_led.l4_admission}")


def run_live_hf_step1_v80(
    *,
    model_id: str = DEFAULT_QWEN25_7B_MODEL_ID_V80,
    revision: str = DEFAULT_QWEN25_7B_REV_V80,
    device: str = "cuda",
    dtype_str: str = "bfloat16",
    seq_len: int = 128,
    max_new_tokens: int = 16,
    max_cached_tokens: int = 256,
    beam_width: int = 4,
    w_keep: int = 12_800,
    k_active: int = 6,
    use_dp_heterogeneous_k: bool = True,
    o6_heal_steps: int = 60,
    o6_heal_lr: float = 3.0e-4,
    hadamard_verify_tol: float | None = None,
    out_json: str | Path | None = None,
    enable_gpu_monitor: bool = True,
    enforce_l4_admission: bool = True,
) -> dict[str, Any]:
    """GPU-first live HuggingFace Step 1 runner (`Qwen/Qwen2.5-7B-Instruct` Dense -> ~5.9B Chord MoE + N-Gram)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(
            f"Live HF Step 1 transpilation requires a CUDA GPU (--device cuda); refusing CPU device={device!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Live HF Step 1 transpilation requested CUDA, but torch.cuda.is_available() is False")

    dt_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_str not in dt_map:
        raise ValueError(f"Unsupported dtype={dtype_str!r}; expected one of {tuple(dt_map)}")
    dt = dt_map[dtype_str]

    t0 = time.perf_counter()
    ozaki = check_ozaki_fp64_env_v80()
    lean_m61 = verify_lean_m61_witness_parity_v80(device=dev)
    if enforce_l4_admission:
        _check_pre_load_l4_admission_v80(
            model_id,
            revision,
            dt=dt,
            w_keep=w_keep,
            k_active=k_active,
            beam_width=beam_width,
            use_dp_heterogeneous_k=use_dp_heterogeneous_k,
            cal_batch_size=len(_DEFAULT_LIVE_CAL_TEXTS_V80),
            cal_seq_len=int(seq_len),
        )

    from chord_v80.competency_eval.hf_loaders import load_hf_model_and_tokenizer_v80

    gpu_samples: list[dict[str, Any]] = []
    gpu_alerts: list[dict[str, Any]] = []
    mon = GPUMonitorThreadV80(interval_s=10.0) if enable_gpu_monitor else None
    if mon is not None:
        mon.__enter__()
    try:
        t_load = time.perf_counter()
        model, tokenizer, resolved_rev = load_hf_model_and_tokenizer_v80(
            model_id,
            model_revision=revision,
            device=str(dev),
            dtype_str=dtype_str,
        )
        if mon is not None:
            mon.record_step("load_hf_model", time.perf_counter() - t_load)
        bb = unwrap_text_backbone_v80(model)
        tcfg = bb.text_config
        eff_had_tol = (
            hadamard_verify_tol if hadamard_verify_tol is not None else (0.05 if dt == torch.bfloat16 else None)
        )
        n_l = int(tcfg.num_hidden_layers)
        d_m = int(tcfg.hidden_size)
        d_ff = int(tcfg.intermediate_size)
        actual_non_swiglu = max(0, sum(int(p.numel()) for p in model.parameters()) - n_l * 3 * d_m * d_ff)
        cfg = Step1TranspileConfigV80(
            num_layers=n_l,
            d_model=d_m,
            d_ff_dense=d_ff,
            num_q_heads=int(tcfg.num_attention_heads),
            num_kv_heads=int(tcfg.num_key_value_heads),
            head_dim=d_m // int(tcfg.num_attention_heads),
            vocab_size=int(tcfg.vocab_size),
            non_swiglu_params=actual_non_swiglu,
            w_keep=int(w_keep),
            k_active=int(k_active),
            beam_width=int(beam_width),
            use_dp_heterogeneous_k=bool(use_dp_heterogeneous_k),
            o6_heal_steps=int(o6_heal_steps),
            o6_heal_lr=float(o6_heal_lr),
            hadamard_verify_tol=eff_had_tol,
            elem_bytes=int(dt.itemsize),
        )
        pre_ledger = compute_step1_param_and_vram_ledger_v80(
            cfg,
            kv_dtype=dt,
            cal_batch_size=len(_DEFAULT_LIVE_CAL_TEXTS_V80),
            cal_seq_len=int(seq_len),
        )
        if enforce_l4_admission and not pre_ledger.fits_l4_24gb:
            raise RuntimeError(f"Step 1 L4 VRAM admission failed before transpilation: {pre_ledger.l4_admission}")

        cal_ids, cal_mask, eval_ids, eval_mask = _build_live_calibration_batches_v80(
            tokenizer,
            cal_texts=_DEFAULT_LIVE_CAL_TEXTS_V80,
            eval_texts=_DEFAULT_LIVE_EVAL_TEXTS_V80,
            seq_len=int(seq_len),
            device=dev,
        )
        with torch.no_grad():
            h_dense_eval = forward_backbone_hidden_masked_v80(bb, eval_ids, attention_mask=eval_mask)
            dense_nll = _masked_mean_nll_v80(
                h_dense_eval,
                eval_ids,
                bb.lm_head.weight.detach(),
                attention_mask=eval_mask,
                vocab_chunk=2048,
            )

        t_tr = time.perf_counter()
        with transpile_qwen25_to_chord_moe_v80(
            model,
            cal_ids,
            cfg,
            cal_attention_mask=cal_mask,
            max_cached_tokens=int(max_cached_tokens),
        ) as handle:
            if mon is not None:
                mon.record_step("transpile_step1", time.perf_counter() - t_tr)
            summary = handle.summary_dict()
            t_ev = time.perf_counter()
            eval_metrics = evaluate_step1_student_vs_dense_v80(
                model,
                handle,
                eval_ids,
                h_dense_eval=h_dense_eval,
                dense_nll=dense_nll,
                eval_attention_mask=eval_mask,
                max_new_tokens=int(max_new_tokens),
                vocab_chunk=2048,
                require_spec_parity=(dt == torch.float32),
            )
            if mon is not None:
                mon.record_step("eval_step1", time.perf_counter() - t_ev)
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)
            gpu_samples = list(mon.samples)
            gpu_alerts = list(mon.stop_and_fix_alerts)

    wall_s = time.perf_counter() - t0
    prov = build_run_provenance_v80(
        source_paths=(Path(__file__).resolve(),),
        model_id=model_id,
        model_revision=resolved_rev,
        entrypoint="chord_v80.qwen25_7b_moe_transpile.run_live_hf_step1_v80",
        seeds={"step1_seed": cfg.seed},
        extra={
            "schema_version": STEP1_SCHEMA_VERSION_V80,
            "mode": "live_hf",
            "device": str(dev),
            "dtype": dtype_str,
            "seq_len": int(seq_len),
            "w_keep": int(w_keep),
            "k_active": int(k_active),
            "beam_width": int(beam_width),
            "use_dp_heterogeneous_k": bool(use_dp_heterogeneous_k),
            "ozaki_env": ozaki,
            "gpu_monitor_sample_count": len(gpu_samples),
            "gpu_monitor_alert_count": len(gpu_alerts),
        },
        probe_packages=(dev.type == "cuda"),
    )
    validate_run_provenance_v80(prov)

    payload: dict[str, Any] = {
        "schema_version": STEP1_SCHEMA_VERSION_V80,
        "mode": "live_hf",
        "model_id": model_id,
        "resolved_revision": resolved_rev,
        "device": str(dev),
        "dtype": dtype_str,
        "wall_seconds": float(wall_s),
        "ozaki_env": ozaki,
        "lean_m61_witness_parity": lean_m61,
        "transpile_summary": summary,
        "eval_metrics": eval_metrics,
        "provenance": prov,
    }
    if out_json is not None:
        write_strict_json_v80(Path(out_json), payload)
    return payload
