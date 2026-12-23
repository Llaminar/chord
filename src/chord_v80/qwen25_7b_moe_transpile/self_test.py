# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Self-test & strict 4-dtype FakeCUDA GPU-purity audit for Step 1 Qwen2.5-7B Chord MoE + N-Gram."""

from __future__ import annotations

from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    compute_optimal_head_budgets_v80,
)
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    Step1HeadBudgetManifestV80,
    Step1TranspileConfigV80,
    compute_step1_param_and_vram_ledger_v80,
    validate_step1_head_budget_manifest_v80,
)
from chord_v80.qwen25_7b_moe_transpile.eval_and_runner import compute_chunked_kl_and_top1_v80
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import verify_lean_m61_witness_parity_v80
from chord_v80.qwen25_7b_moe_transpile.ngram_memory import (
    ResidentNGramConfigV80,
    ResidentNGramMemoryV80,
    fit_lossless_ngram_residual_v80,
)
from chord_v80.qwen25_7b_moe_transpile.transpiler import transpile_qwen25_to_chord_moe_v80
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniQwen2ConfigV80, build_mini_qwen2_v80

__all__ = [
    "FOUR_DTYPES_STEP1_V80",
    "Step1FakeCudaSpyV80",
    "run_fakecuda_4dtype_step1_audit_v80",
    "run_step1_self_test_v80",
    "verify_fakecuda_spy_positive_controls_v80",
]

FOUR_DTYPES_STEP1_V80: tuple[torch.dtype, ...] = (
    torch.float64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
)


class Step1FakeCudaSpyV80(TorchDispatchMode):
    """Strict TorchDispatchMode auditing 0 host syncs & 0 CPU tensor traps under FakeTensorMode(cuda)."""

    def __init__(self) -> None:
        super().__init__()
        self.op_count: int = 0
        self.traps: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        name = str(func)
        self.op_count += 1
        if "local_scalar_dense" in name or "_to_copy" in name and str(kw.get("device", "")).startswith("cpu"):
            self.traps.append(f"host_sync_or_cpu_copy:{name}")
        out = func(*args, **kw)
        if isinstance(out, torch.Tensor) and out.device.type == "cpu":
            self.traps.append(f"cpu_tensor_output:{name}")
        return out


def _require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _lift_module_to_fakecuda_v80(mod: torch.nn.Module, mode: FakeTensorMode, dtype: torch.dtype) -> None:
    """Lift all parameters and buffers of ``mod`` to FakeCUDA tensors of ``dtype`` before auditing."""
    for sub in mod.modules():
        for pname, p in list(sub._parameters.items()):
            if p is not None:
                fk = mode.from_tensor(torch.zeros(p.shape, dtype=dtype)).to("cuda")
                sub._parameters[pname] = torch.nn.Parameter(fk, requires_grad=False)
        for bname, b in list(sub._buffers.items()):
            b_dt = dtype if b.is_floating_point() else b.dtype
            sub._buffers[bname] = mode.from_tensor(torch.zeros(b.shape, dtype=b_dt)).to("cuda")


def verify_fakecuda_spy_positive_controls_v80() -> dict[str, bool]:
    """Verify ``Step1FakeCudaSpyV80`` positively catches CPU escapes and host sync traps."""
    spy_cpu = Step1FakeCudaSpyV80()
    with FakeTensorMode(allow_non_fake_inputs=False), spy_cpu:
        _ = torch.zeros((2,), device="cpu")
    caught_cpu = len(spy_cpu.traps) > 0

    spy_copy = Step1FakeCudaSpyV80()
    with FakeTensorMode(allow_non_fake_inputs=False), spy_copy:
        x_cu = torch.zeros((2,), device="cuda")
        _ = x_cu.to("cpu")
    caught_copy = len(spy_copy.traps) > 0
    _require_ok(caught_cpu and caught_copy, f"Step1FakeCudaSpyV80 positive controls failed: {caught_cpu}/{caught_copy}")
    return {"caught_cpu_escape": caught_cpu, "caught_host_copy": caught_copy}


@torch.no_grad()
def run_fakecuda_4dtype_step1_audit_v80() -> dict[str, Any]:
    """Run Step 1 tensor operators across ALL 4 dtypes under FakeTensorMode(cuda) asserting 0 traps."""
    per_dtype: dict[str, dict[str, Any]] = {}
    total_ops = 0
    total_traps = 0
    base_cfg = Step1TranspileConfigV80.mini_smoke(
        num_layers=1,
        d_model=16,
        d_ff_dense=32,
        num_q_heads=2,
        num_kv_heads=1,
        head_dim=8,
        vocab_size=32,
    )
    cfg = Step1TranspileConfigV80(
        **{
            **base_cfg.__dict__,
            "w_keep": 24,
            "w_shared": 8,
            "n_experts": 2,
            "k_active": 1,
            "router_proj_dim": 2,
            "router_cross_pairs": 1,
            "bg_rank": 2,
            "bg_proj_dim": 2,
            "ngram_num_heads": 2,
            "ngram_num_buckets": 16,
            "ngram_embed_dim": 4,
            "mtp_gamma": 2,
            "mtp_rank_r": 2,
            "mtp_feat_dim_n": 4,
            "mtp_active_vocab_m": 8,
        }
    )
    m_cfg = MiniQwen2ConfigV80(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff_dense,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_q_heads,
        num_key_value_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
    )

    for dt in FOUR_DTYPES_STEP1_V80:
        dt_name = str(dt).replace("torch.", "")
        model = build_mini_qwen2_v80(m_cfg, device="cpu", dtype=dt, seed=cfg.seed)
        fm = FakeTensorMode(allow_non_fake_inputs=False)
        with fm:
            _lift_module_to_fakecuda_v80(model, fm, dt)
        spy = Step1FakeCudaSpyV80()
        with fm, spy:
            dev = torch.device("cuda")
            # 1. Lean Module #61 optimal head budget allocator (validate_values=False -> 0 syncs)
            sens = torch.cat([torch.full((1, 1), v, device=dev, dtype=dt) for v in (1.0, 2.0, 8.0, 64.0)], dim=1)
            hb = compute_optimal_head_budgets_v80(
                sens,
                16,
                exponent_p=2.0,
                min_open=1,
                max_open=16,
                validate_values=False,
            )
            _require_ok(hb.dtype == torch.int32, f"bad_head_budget_dtype:{hb.dtype}")

            # 2. Lossless Resident N-Gram lookup, forward & masked zero-backprop ridge fit (0 aten.nonzero!)
            ng_cfg = ResidentNGramConfigV80(d_model=16, num_heads=2, num_buckets=16, embed_dim=4)
            ng = ResidentNGramMemoryV80(ng_cfg, device=dev, dtype=dt)
            ids = torch.zeros((2, 8), device=dev, dtype=torch.int64)
            vm_ng = torch.ones((2, 8), device=dev, dtype=torch.bool)
            delta = ng(ids, valid_mask=vm_ng)
            _require_ok(delta.dtype == dt, f"bad_ngram_dtype:{delta.dtype}")
            tgt = torch.zeros((2, 8, 16), device=dev, dtype=dt)
            fit_lossless_ngram_residual_v80(ng, ids, tgt, attention_mask=vm_ng)

            # 3. Masked chunked KL/top1 (0 aten.nonzero.default!)
            h_fk = torch.zeros((2, 8, 16), device=dev, dtype=dt)
            compute_chunked_kl_and_top1_v80(h_fk, h_fk, model.lm_head, valid_mask=vm_ng, vocab_chunk=16)

            # 4. Full Step 1 transpilation (Rule 6 calibration + Hadamard + Bridge + MoE + N-Gram + MTP)
            cal_ids = torch.zeros((2, 10), device=dev, dtype=torch.int64)
            with transpile_qwen25_to_chord_moe_v80(model, cal_ids, cfg, max_cached_tokens=8) as hdl:
                out_h = model(cal_ids)
                logits = out_h.logits if hasattr(out_h, "logits") else out_h
                _ = logits.shape
                _require_ok(
                    hdl.head_budget_manifest.budget_policy == BUDGET_POLICY_OPTIMAL_V80,
                    "bad_manifest_policy",
                )

        total_ops += spy.op_count
        total_traps += len(spy.traps)
        per_dtype[dt_name] = {"op_count": spy.op_count, "trap_count": len(spy.traps), "traps": list(spy.traps)}

    _require_ok(total_traps == 0, f"Step 1 4-dtype FakeCUDA audit failed with {total_traps} traps: {per_dtype}")
    return {"passed": True, "total_ops": total_ops, "total_traps": total_traps, "per_dtype": per_dtype}


def run_step1_self_test_v80() -> dict[str, Any]:
    """Run deterministic self-test for Lean #61 parity, ~5.9B ledger, Rule 6 fail-closed, N-Gram & FakeCUDA."""
    # 1. Exact Qwen2.5-7B-Instruct -> ~5.9B L4-Resident ledger verification (BF16 fits; FP32 fails closed!)
    cfg_7b = Step1TranspileConfigV80()
    led_7b = compute_step1_param_and_vram_ledger_v80(cfg_7b)
    led_7b_fp32 = compute_step1_param_and_vram_ledger_v80(Step1TranspileConfigV80(elem_bytes=4), kv_dtype=torch.float32)
    ledger_ok = (
        5_800_000_000 <= led_7b.student_total_params <= 6_000_000_000
        and led_7b.fits_l4_24gb
        and (not led_7b_fp32.fits_l4_24gb)
        and led_7b.moe_bandwidth_ledger["strict_speedup"]
    )
    _require_ok(ledger_ok, f"7B Step 1 ledger check failed: params={led_7b.student_total_params}")

    # 2. Lean Module #61 canonical witness parity
    lean_m61 = verify_lean_m61_witness_parity_v80(device="cpu")

    # 3. Rule 6 Layer 2 fail-closed rejection of uniform fallback on locked production check
    bad_manifest = Step1HeadBudgetManifestV80(
        head_budget_schedule=torch.full((2, 4), 4, dtype=torch.int32),
        budget_policy=BUDGET_POLICY_UNIFORM_V80,
        decay_exponent_p=2.0,
        total_budget=32,
        min_open=1,
        max_open=8,
        optimal_proxy_cost=1.0,
        uniform_proxy_cost=1.0,
        strictly_beats_uniform=False,
        j_summary={"min": 1.0, "mean": 1.0, "max": 1.0, "std": 0.0},
        c_summary={"min": 1.0, "mean": 1.0, "max": 1.0, "std": 0.0},
    )
    rejected_uniform = False
    try:
        validate_step1_head_budget_manifest_v80(bad_manifest, num_layers=2, num_q_heads=4, require_calibrated=True)
    except ValueError:
        rejected_uniform = True
    _require_ok(rejected_uniform, "Rule 6 Layer 2 validator failed to reject uniform_uncalibrated_fallback")

    # 4. Lossless N-Gram zero-init exact identity + strict reduction on correlated residual
    ng_cfg = ResidentNGramConfigV80(d_model=16, num_heads=2, num_buckets=32, embed_dim=8, seed=7)
    ng = ResidentNGramMemoryV80(ng_cfg, device="cpu", dtype=torch.float64)
    ids = torch.arange(32, dtype=torch.int64).reshape(4, 8) % 10
    zero_err = float(ng(ids).abs().amax().item())
    true_w = torch.randn((16, ng.feat_dim), dtype=torch.float64, generator=torch.Generator().manual_seed(11)) * 0.1
    feats = ng.lookup_features(ids, dtype=torch.float64)
    y_corr = feats @ true_w.transpose(0, 1)
    ng_fit = fit_lossless_ngram_residual_v80(ng, ids, y_corr, ridge_lambda=1.0e-4)
    _require_ok(
        zero_err == 0.0 and ng_fit["lossless_gate_accepted"] and ng_fit["val_rel_reduction"] > 0.0,
        f"N-gram self-test failed: zero_err={zero_err}, fit={ng_fit}",
    )

    # 5. Positive trap controls + 4-dtype FakeCUDA audit
    pos_ctrl = verify_fakecuda_spy_positive_controls_v80()
    fakecuda = run_fakecuda_4dtype_step1_audit_v80()

    return {
        "passed": True,
        "qwen25_7b_student_params": led_7b.student_total_params,
        "qwen25_7b_bandwidth_speedup": led_7b.moe_bandwidth_ledger["bandwidth_speedup_s_bw"],
        "qwen25_7b_fits_l4_24gb": led_7b.fits_l4_24gb,
        "qwen25_7b_fp32_rejected_l4": not led_7b_fp32.fits_l4_24gb,
        "lean_m61_witness_parity": lean_m61,
        "rule6_uniform_fallback_rejected": rejected_uniform,
        "ngram_zero_init_exact": True,
        "ngram_correlated_fit_rel_reduction": ng_fit["val_rel_reduction"],
        "spy_positive_controls": pos_ctrl,
        "fakecuda_4dtype_audit": fakecuda,
    }
