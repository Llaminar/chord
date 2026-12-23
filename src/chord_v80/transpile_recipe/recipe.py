# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unified Lean-Guided Standard Chord v8.0 Transpile & Zero-Backprop MTP Recipe Orchestrator (Stages 0->3)."""

from __future__ import annotations

import importlib
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Rule 5: enforce Ozaki FP64 emulation BEFORE the first torch import even on direct module imports!
os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_bridge_decode import BridgeDecodeConfigV80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.reasoning_anatomy.live_loader import GPUMonitorThreadV80
from chord_v80.transpile_recipe.mtp_fisher_trainer import (
    MTPConfigV80,
    MTPFitReportV80,
    SharedBasisMTPHeadV80,
    _extract_lm_head_and_hidden_v80,
    fit_shared_basis_mtp_zero_backprop_v80,
    save_mtp_head_v80,
)
from chord_v80.transpile_recipe.offline_hadamard_and_bridge import (
    Stage1BridgeHandleV80,
    apply_offline_value_hadamard_v80,
    build_sylvester_hadamard_v80,
    compose_hadamard_and_chord_bridge_v80,
    verify_h128_spike_bound_v80,
)
from chord_v80.transpile_recipe.runtime_guard import (
    _assert_no_outer_autocast_and_device_match_v80,
    _AutocastFunctionGuardV80,
    _collect_step_storages_v80,
    _ForwardOperandGuardV80,
    _validate_and_measure_backbone_static_v80,
)
from chord_v80.transpile_recipe.self_spec_decode import (
    SelfSpecDecodeConfigV80,
    SelfSpecDecodeResultV80,
    bounded_refresh_v80,
    direct_greedy_generate_v80,
    projected_q_on_support_v80,
    prompt_vocab_slice_v80,
    self_speculative_generate_v80,
    sliced_exact_metrics_v80,
)
from chord_v80.transpile_recipe.spec_and_ledger import (
    Stage0CertificationV80,
    certify_model_hub_and_ledger_v80,
    extract_model_geometry_v80,
    load_lean_recipe_specs_v80,
    verify_module51_specs_parity_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import (
    MiniQwen2ConfigV80,
    MiniQwen2ForCausalLMV80,
    build_mini_qwen2_v80,
)

__all__ = [
    "RECIPE_SCHEMA_VERSION_V80",
    "TranspileRecipeArtifactV80",
    "TranspileRecipeConfigV80",
    "run_lean_guided_transpile_v80",
    "run_live_hf_v80",
    "run_self_test_v80",
    "run_smoke_v80",
]

RECIPE_SCHEMA_VERSION_V80 = "chord.v8_0.transpile_recipe.v1"

_RECIPE_SOURCE_FILES: tuple[str, ...] = (
    "src/chord_v80/transpile_recipe/__init__.py",
    "src/chord_v80/transpile_recipe/cycle_ledger.py",
    "src/chord_v80/transpile_recipe/spec_and_ledger.py",
    "src/chord_v80/transpile_recipe/offline_hadamard_and_bridge.py",
    "src/chord_v80/transpile_recipe/mtp_numerics.py",
    "src/chord_v80/transpile_recipe/mtp_fisher_trainer.py",
    "src/chord_v80/transpile_recipe/span_index.py",
    "src/chord_v80/transpile_recipe/const_and_intervals.py",
    "src/chord_v80/transpile_recipe/op_rules.py",
    "src/chord_v80/transpile_recipe/taint_state.py",
    "src/chord_v80/transpile_recipe/runtime_guard.py",
    "src/chord_v80/transpile_recipe/spec_decode_ops.py",
    "src/chord_v80/transpile_recipe/self_spec_decode.py",
    "src/chord_v80/transpile_recipe/synthetic_qwen2.py",
    "src/chord_v80/transpile_recipe/recipe.py",
    "src/chord_v80/transpile_recipe/cli.py",
)


@dataclass(frozen=True)
class TranspileRecipeConfigV80:
    """Unified configuration for the 4-stage Lean-guided Chord v8.0 transpile & MTP recipe."""

    hub_spec_name: str = "hubQwen2505B"
    context_len: int = 4096
    strict_hub_match: bool = False
    apply_hadamard: bool = True
    hadamard_verify_tol: float | None = None
    bridge_config: BridgeDecodeConfigV80 = field(default_factory=lambda: BridgeDecodeConfigV80(arm="A7"))
    mtp_config: MTPConfigV80 = field(default_factory=MTPConfigV80)
    decode_config: SelfSpecDecodeConfigV80 = field(default_factory=SelfSpecDecodeConfigV80)
    verify_greedy_parity: bool = True
    require_original_dense_parity: bool = False
    require_crossover_pass: bool = False
    mtp_checkpoint_path: str | None = None
    restore_model_after_run: bool = False
    probe_packages: bool = False


@dataclass
class TranspileRecipeArtifactV80:
    """Complete artifact bundle returned by ``run_lean_guided_transpile_v80``."""

    ok: bool
    stage0_cert: Stage0CertificationV80
    stage1_handle: Stage1BridgeHandleV80
    mtp_head: SharedBasisMTPHeadV80
    stage2_report: MTPFitReportV80
    stage3_result: SelfSpecDecodeResultV80
    spec_vs_installed_target_parity_exact: bool | None
    original_dense_parity_exact: bool | None
    checkpoint_meta: dict[str, Any] | None
    provenance: dict[str, Any]
    stage_timings_s: dict[str, float]
    prefill_projection_mode: str = "sliced_last_token"

    @property
    def greedy_parity_exact(self) -> bool | None:
        return self.spec_vs_installed_target_parity_exact

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RECIPE_SCHEMA_VERSION_V80,
            "ok": self.ok,
            "prefill_projection_mode": self.prefill_projection_mode,
            "stage0_certification": self.stage0_cert.to_dict(),
            "stage1_hadamard": (
                self.stage1_handle.hadamard_handle.report.to_dict()
                if self.stage1_handle.hadamard_handle is not None
                else {"applied": False}
            ),
            "stage2_mtp_fit": self.stage2_report.to_dict(),
            "stage3_self_spec_decode": self.stage3_result.to_dict(),
            "spec_vs_installed_target_parity_exact": self.spec_vs_installed_target_parity_exact,
            "original_dense_parity_exact": self.original_dense_parity_exact,
            "greedy_parity_exact": self.spec_vs_installed_target_parity_exact,
            "checkpoint_meta": self.checkpoint_meta,
            "stage_timings_s": dict(self.stage_timings_s),
            "provenance": self.provenance,
        }


def run_lean_guided_transpile_v80(
    model: nn.Module,
    calib_input_ids: Tensor,
    eval_prompt_ids: Tensor,
    *,
    config: TranspileRecipeConfigV80 | None = None,
    specs_path: str | Path | None = None,
    model_id: str | None = None,
    monitor: GPUMonitorThreadV80 | None = None,
) -> TranspileRecipeArtifactV80:
    """Execute the complete Lean-guided Chord v8.0 transpile recipe (Stages 0 -> 1 -> 2 -> 3)."""
    cfg = TranspileRecipeConfigV80() if config is None else config
    if cfg.mtp_config.gamma != cfg.decode_config.gamma:
        raise ValueError(
            f"mtp_config.gamma ({cfg.mtp_config.gamma}) must equal decode_config.gamma ({cfg.decode_config.gamma})"
        )
    # Fail closed on outer autocast, device mismatch, OR cyclic/non-Module graph BEFORE Stage 0/1/2/checkpoint save!
    _assert_no_outer_autocast_and_device_match_v80(model, calib_input_ids, eval_prompt_ids)
    _validate_and_measure_backbone_static_v80(model, 1)
    timings: dict[str, float] = {}

    # Stage 0: Certify source HubSpec + Aligned Module #47/#51 CycleLedger & crossover gate
    t0 = time.perf_counter()
    specs = load_lean_recipe_specs_v80(specs_path)
    geom = extract_model_geometry_v80(model)
    stage0 = certify_model_hub_and_ledger_v80(
        geom,
        specs,
        hub_spec_name=cfg.hub_spec_name,
        gamma=cfg.mtp_config.gamma,
        mtp_rank_r=cfg.mtp_config.rank_r,
        mtp_feat_n=cfg.mtp_config.feat_dim_n,
        prompt_vocab_cap=cfg.decode_config.vocab_cap,
        context_len=cfg.context_len,
        target_speedup=cfg.decode_config.target_speedup,
        strict_hub_match=cfg.strict_hub_match,
    )
    # Capture UNMODIFIED original dense greedy reference BEFORE Stage 1 mutates weights or attention!
    orig_dense_seq: Tensor | None = None
    session_lm_taint: dict[Any, Any] = {}
    ac_ctx = nullcontext() if _is_fake_mode_active() else _AutocastFunctionGuardV80()
    if cfg.verify_greedy_parity and cfg.decode_config.temperature == 0.0:
        with ac_ctx:
            orig_dense_seq = direct_greedy_generate_v80(
                model,
                eval_prompt_ids,
                cfg.decode_config.max_new_tokens,
                eos_token_id=cfg.decode_config.eos_token_id,
                pad_token_id=cfg.decode_config.pad_token_id,
                slice_prefill_logits=cfg.decode_config.slice_prefill_logits,
                _session_lm_taint=session_lm_taint,
            )
    timings["stage0_cert_s"] = time.perf_counter() - t0
    if monitor is not None:
        monitor.record_step("stage0_cert", timings["stage0_cert_s"])

    # Stage 1..3 + monitor callbacks + provenance ALL inside ONE transactional restoration guard!
    stage1_handle: Stage1BridgeHandleV80 | None = None
    try:
        t1 = time.perf_counter()
        stage1_handle = compose_hadamard_and_chord_bridge_v80(
            model,
            cfg.bridge_config,
            apply_hadamard=cfg.apply_hadamard,
            hadamard_verify_tol=cfg.hadamard_verify_tol,
        )
        timings["stage1_bridge_s"] = time.perf_counter() - t1
        if monitor is not None:
            monitor.record_step("stage1_bridge", timings["stage1_bridge_s"])

        # Stage 2: Zero-Backprop GPU Fisher-Optimal Shared-Basis MTP Head (wrapped in persistent session guard!)
        t2 = time.perf_counter()
        s2_guard = _ForwardOperandGuardV80(
            *_collect_step_storages_v80(model, None), session_lm_taint=session_lm_taint
        )
        s2_guard.set_step_input_ids(calib_input_ids)
        with s2_guard:
            calib_h, lm_w, lm_b = _extract_lm_head_and_hidden_v80(model, calib_input_ids)
        mtp_head, stage2_report = fit_shared_basis_mtp_zero_backprop_v80(
            calib_h,
            lm_w,
            lm_b,
            config=cfg.mtp_config,
            output_dtype=lm_w.dtype,
        )
        ckpt_meta = save_mtp_head_v80(mtp_head, cfg.mtp_checkpoint_path) if cfg.mtp_checkpoint_path else None
        timings["stage2_mtp_fit_s"] = time.perf_counter() - t2
        if monitor is not None:
            monitor.record_step("stage2_mtp_fit", timings["stage2_mtp_fit_s"])

        # Stage 3: Lossless Self-Verifying Speculative Decode + Persistent Cache Rollback (actual runtime dtypes!)
        t3 = time.perf_counter()
        lm_elem_b = lm_w.element_size()
        kv_dt = getattr(cfg.bridge_config, "kv_dtype", None) if cfg.bridge_config is not None else None
        kv_elem_b = kv_dt.itemsize if isinstance(kv_dt, torch.dtype) else lm_elem_b
        kv_per_tok = kv_elem_b * geom.n_layers * 2 * geom.num_kv_heads * geom.head_dim
        ver_kvr_rt = (stage0.post_transpile_ledger.verify_kv_read * kv_elem_b) // 2
        ver_kvw_rt = (stage0.post_transpile_ledger.verify_kv_write * kv_elem_b) // 2
        # Baseline backbone uses executed runtime_ledger.verify_backbone (so unused modules cannot inflate speedup!)
        stage3_res = self_speculative_generate_v80(
            model,
            mtp_head,
            eval_prompt_ids,
            config=cfg.decode_config,
            baseline_kv_read_bytes=kv_per_tok * cfg.context_len,
            verify_kv_write_bytes=ver_kvw_rt,
            kv_per_tok_bytes=kv_per_tok,
            analytical_kv_read_bytes=ver_kvr_rt,
            _session_lm_taint=session_lm_taint,
        )
        spec_parity: bool | None = None
        dense_parity: bool | None = None
        if cfg.verify_greedy_parity and cfg.decode_config.temperature == 0.0:
            with ac_ctx:
                installed_ref = direct_greedy_generate_v80(
                    model,
                    eval_prompt_ids,
                    cfg.decode_config.max_new_tokens,
                    eos_token_id=cfg.decode_config.eos_token_id,
                    pad_token_id=cfg.decode_config.pad_token_id,
                    slice_prefill_logits=cfg.decode_config.slice_prefill_logits,
                    _session_lm_taint=session_lm_taint,
                )
            if not _is_fake_mode_active():
                spec_parity = bool(torch.equal(stage3_res.output_ids, installed_ref))
                if not spec_parity:
                    raise RuntimeError("Lossless self-speculative greedy output diverged from installed target decode")
                if orig_dense_seq is not None:
                    dense_parity = bool(torch.equal(stage3_res.output_ids, orig_dense_seq))
                    if cfg.require_original_dense_parity and not dense_parity:
                        raise RuntimeError(
                            "Transpiled model output diverged from unmodified original dense greedy decode"
                        )
        timings["stage3_decode_s"] = time.perf_counter() - t3
        if monitor is not None:
            monitor.record_step("stage3_decode", timings["stage3_decode_s"])

        # Build provenance INSIDE the transactional rollback block so provenance failures restore Stage 1 cleanly!
        repo_root = Path(__file__).resolve().parents[3]
        provenance = build_run_provenance_v80(
            repo_root=repo_root,
            source_paths=[repo_root / p for p in _RECIPE_SOURCE_FILES if (repo_root / p).exists()],
            model_id=model_id,
            seeds={"decode_seed": cfg.decode_config.seed},
            extra={
                "lean_module_count": specs.module_count,
                "hub_spec_name": cfg.hub_spec_name,
                "zero_backprop_certified": stage2_report.zero_backprop_certified,
            },
            probe_packages=cfg.probe_packages,
        )
        gates_ok = (
            stage0.mtp_budget_ok
            and stage2_report.mtp_budget_ok
            and stage2_report.all_horizons_monotone
            and (spec_parity is not False)
            and ((not cfg.require_original_dense_parity) or (dense_parity is True))
            and (
                (not cfg.require_crossover_pass)
                or (
                    bool(stage0.crossover_gate.get("passes"))
                    and bool(stage3_res.crossover_gate.get("passes"))
                    and stage0.valid_cycle_trace_gamma
                    and (stage3_res.valid_cycle_trace or stage3_res.valid_self_draft_cycle_trace)
                )
            )
        )
        artifact = TranspileRecipeArtifactV80(
            ok=gates_ok,
            stage0_cert=stage0,
            stage1_handle=stage1_handle,
            mtp_head=mtp_head,
            stage2_report=stage2_report,
            stage3_result=stage3_res,
            spec_vs_installed_target_parity_exact=spec_parity,
            original_dense_parity_exact=dense_parity,
            checkpoint_meta=ckpt_meta,
            provenance=provenance,
            stage_timings_s=timings,
            prefill_projection_mode="sliced_last_token" if cfg.decode_config.slice_prefill_logits else "full_prompt",
        )
    except Exception:
        if stage1_handle is not None:
            stage1_handle.restore()
        raise

    if cfg.restore_model_after_run:
        stage1_handle.restore()
    return artifact


def _fakecuda_recipe_kernel_v80(dev: torch.device, dt: torch.dtype) -> None:
    """Exercise Stage 1 (Hadamard), Stage 2 (Streamed MTP), & Stage 3 (Actual Decode) on FakeCUDA."""
    _ = build_sylvester_hadamard_v80(16, device=dev, dtype=dt)
    h = torch.randn((2, 16, 16), device=dev, dtype=dt)
    w = torch.randn((64, 16), device=dev, dtype=dt)
    b = torch.randn((64,), device=dev, dtype=dt)
    mtp_cfg = MTPConfigV80(
        gamma=2,
        rank_r=4,
        feat_dim_n=4,
        active_vocab_m=8,
        vocab_chunk_size=16,
        ridge_lambda=1e-1,
        damped_steps=2,
        micro_batch_size=4,
        krylov_steps=2,
    )
    head, _ = fit_shared_basis_mtp_zero_backprop_v80(h, w, b, config=mtp_cfg, output_dtype=dt)
    z = head.predict_logits(h[0, -1, :], 0, w, b)
    prompt = torch.arange(3, device=dev, dtype=torch.int64)
    mask = prompt_vocab_slice_v80(prompt, z, cap=8, init_cap=4)
    mask2 = bounded_refresh_v80(mask, torch.full((1,), 5, device=dev, dtype=torch.int64), cap=8, rejected=True)
    _ = projected_q_on_support_v80(z, mask2)
    _ = sliced_exact_metrics_v80(z, mask2)
    # Exercise actual MiniQwen2 geometry extraction + end-to-end speculative generation on FakeCUDA!
    with torch.device(dev):
        m_fk = MiniQwen2ForCausalLMV80(
            MiniQwen2ConfigV80(
                vocab_size=64, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            ),
            dtype=dt,
        )
    _ = extract_model_geometry_v80(m_fk)
    _ = self_speculative_generate_v80(
        m_fk,
        head,
        prompt.unsqueeze(0),
        config=SelfSpecDecodeConfigV80(max_new_tokens=3, gamma=2, vocab_cap=8, init_vocab_cap=4, temperature=0.0),
    )
    _ = self_speculative_generate_v80(
        m_fk,
        head,
        prompt.unsqueeze(0),
        config=SelfSpecDecodeConfigV80(max_new_tokens=3, gamma=2, vocab_cap=8, init_vocab_cap=4, temperature=1.0),
    )


def run_self_test_v80(*, specs_path: str | Path | None = None) -> dict[str, Any]:
    """Run deterministic self-test: Lean #47-#51 parity, offline Hadamard, zero-backprop MTP, & 4-dtype FakeCUDA."""
    specs = load_lean_recipe_specs_v80(specs_path)
    m51 = verify_module51_specs_parity_v80(specs)
    h128 = verify_h128_spike_bound_v80()

    model = build_mini_qwen2_v80(MiniQwen2ConfigV80(), seed=7, device="cpu", dtype=torch.float64)
    probe_ids = torch.tensor([[1, 5, 9, 13, 17, 21]], dtype=torch.int64)
    with torch.no_grad():
        logits_before = model(probe_ids).logits.clone()
    with apply_offline_value_hadamard_v80(model, verify_tol=1e-11) as h_handle:
        with torch.no_grad():
            logits_after = model(probe_ids).logits.clone()
        hadamard_fwd_err = float((logits_after - logits_before).abs().amax().item())
        hadamard_report = h_handle.report.to_dict()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(11)
    h_cal = torch.randn((2, 12, 16), generator=gen, dtype=torch.float64)
    w_lm = torch.randn((24, 16), generator=gen, dtype=torch.float64) * 0.25
    b_lm = torch.randn((24,), generator=gen, dtype=torch.float64) * 0.1
    mtp_cfg = MTPConfigV80(
        gamma=2, rank_r=4, feat_dim_n=4, active_vocab_m=12, vocab_chunk_size=8, ridge_lambda=5e-2, damped_steps=8
    )
    _, mtp_rep = fit_shared_basis_mtp_zero_backprop_v80(h_cal, w_lm, b_lm, config=mtp_cfg)
    max_grad = max(mtp_rep.horizon_grad_norm)

    # Enforce mv_elem_cap=1500 strictly below [M_eff, V]=28*64=1792 & [B*T, V]=32*64=2048 (and above V*d=1024),
    # AND forbid [V, V] = [64, 64]
    purity = run_fakecuda_purity_audit_v80(
        _fakecuda_recipe_kernel_v80,
        mv_elem_cap=1500,
        forbidden_sq_dims=(64,),
    )

    passed = (
        bool(m51["passed"])
        and bool(h128["passed"])
        and (hadamard_fwd_err < 1e-11)
        and mtp_rep.all_horizons_monotone
        and mtp_rep.mtp_budget_ok
        and (max_grad < 1e-10)
        and purity.passed
    )
    return {
        "schema_version": RECIPE_SCHEMA_VERSION_V80,
        "mode": "self_test",
        "synthetic_verification_only": True,
        "passed": passed,
        "module51_parity": m51,
        "h128_spike": h128,
        "hadamard_forward_err": hadamard_fwd_err,
        "hadamard_report": hadamard_report,
        "mtp_max_grad_norm": max_grad,
        "mtp_all_horizons_monotone": mtp_rep.all_horizons_monotone,
        "fakecuda_purity": {
            "passed": purity.passed,
            "op_counts": purity.op_counts,
            "violations": purity.violations,
            "positive_controls": purity.positive_controls,
        },
    }


def run_smoke_v80(*, output_path: str | Path | None = None, specs_path: str | Path | None = None) -> dict[str, Any]:
    """Run end-to-end Stages 0->3 synthetic mini-Qwen2 transpile smoke test with strict RFC-8259 provenance."""
    mini_cfg = MiniQwen2ConfigV80(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    model = build_mini_qwen2_v80(mini_cfg, seed=101, device="cpu", dtype=torch.float32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(202)
    calib_ids = torch.randint(0, mini_cfg.vocab_size, (2, 16), generator=gen, dtype=torch.int64)
    prompt_ids = torch.randint(0, mini_cfg.vocab_size, (1, 8), generator=gen, dtype=torch.int64)

    recipe_cfg = TranspileRecipeConfigV80(
        hub_spec_name="hubQwen2505B",
        context_len=64,
        apply_hadamard=True,
        bridge_config=BridgeDecodeConfigV80(
            arm="A7",
            max_seq_len=64,
            sink_len=2,
            local_window=4,
            page_size=4,
            middle_b_open=2,
            anchor_b_open=2,
            use_cuda_graph=False,
        ),
        mtp_config=MTPConfigV80(
            gamma=3, rank_r=8, feat_dim_n=8, active_vocab_m=24, vocab_chunk_size=32,
            ridge_lambda=5e-2, damped_steps=4, micro_batch_size=8,
        ),
        decode_config=SelfSpecDecodeConfigV80(
            max_new_tokens=8, gamma=3, vocab_cap=32, init_vocab_cap=16, temperature=0.0
        ),
        verify_greedy_parity=True,
        restore_model_after_run=True,
    )
    artifact = run_lean_guided_transpile_v80(
        model, calib_ids, prompt_ids, config=recipe_cfg, specs_path=specs_path, model_id="synthetic-mini-qwen2"
    )
    result = artifact.to_json_dict()
    result["mode"] = "smoke"
    result["synthetic_verification_only"] = True
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(result))
    return result


def run_live_hf_v80(
    model_id: str,
    *,
    device: str = "cuda",
    output_path: str | Path | None = None,
    gamma: int = 4,
    max_new_tokens: int = 32,
    vocab_cap: int = 4096,
    hub_spec_name: str = "hubQwen2505B",
    specs_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stages 0->3 on a live HuggingFace checkpoint strictly on CUDA (fail-closed on CPU per #666)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(f"--live-hf is fail-closed on non-CUDA devices (got device={device!r}); GPU required (#666)")
    if not torch.cuda.is_available():
        raise RuntimeError("--live-hf requested CUDA but torch.cuda.is_available() is False")
    os.environ["CUBLAS_EMULATE_DOUBLE_PRECISION"] = "1"
    os.environ["CUBLAS_EMULATION_STRATEGY"] = "performant"

    transformers = importlib.import_module("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(model_id)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(dev).eval()
    prompt_text = "Prove why offline orthogonal value transforms preserve attention readouts."
    enc = tok(prompt_text, return_tensors="pt")["input_ids"].to(dev)
    rep_n = max(1, (64 + int(enc.shape[1]) - 1) // int(enc.shape[1]))
    calib_ids = enc.repeat(1, rep_n)[:, : max(32, int(enc.shape[1]))]

    recipe_cfg = TranspileRecipeConfigV80(
        hub_spec_name=hub_spec_name,
        apply_hadamard=True,
        mtp_config=MTPConfigV80(gamma=gamma),
        decode_config=SelfSpecDecodeConfigV80(
            max_new_tokens=max_new_tokens,
            gamma=gamma,
            vocab_cap=vocab_cap,
            eos_token_id=getattr(tok, "eos_token_id", None),
        ),
        verify_greedy_parity=True,
        restore_model_after_run=False,
        probe_packages=True,
    )
    with GPUMonitorThreadV80(interval_s=30.0, strict_stop_and_fix=True) as monitor:
        artifact = run_lean_guided_transpile_v80(
            model, calib_ids, enc, config=recipe_cfg, specs_path=specs_path, model_id=model_id, monitor=monitor
        )
    result = artifact.to_json_dict()
    result["mode"] = "live_hf"
    result["synthetic_verification_only"] = False
    result["gpu_monitor"] = {
        "samples": len(monitor.samples),
        "step_timings": list(monitor.step_timings),
        "stop_and_fix_triggered": monitor.stop_and_fix_triggered,
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(result))
    return result
