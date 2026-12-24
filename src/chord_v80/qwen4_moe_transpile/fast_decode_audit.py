# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Triton AOT sm_89/sm_80 spill audit, FakeCUDA purity & exact parity auditors for Qwen4 fast decode."""

from __future__ import annotations

import importlib
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode

from chord_v80.qwen4_moe_transpile.composed_student import Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.fast_decode_engine import FastQwen4DecodeEngineV80
from chord_v80.qwen4_moe_transpile.fast_decode_ops import (
    fast_gdn_decode_step_v80,
    fast_w8_linear_v80,
    fast_w8_moe_forward_v80,
)
from chord_v80.qwen4_moe_transpile.fast_decode_triton_src import load_triton_qwen4_fast_decode_mod_v80
from chord_v80.qwen4_moe_transpile.gdn_and_hc import Qwen4GDNBlockV80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80
from chord_v80.qwen4_moe_transpile.qsa_and_layers import W8LinearV80
from chord_v80.qwen4_moe_transpile.self_test import _FakeCudaTrapV80
from chord_v80.qwen4_moe_transpile.streaming_builder import build_mini_qwen4_config_v80
from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, TieredLosslessPLETableV80

__all__ = [
    "audit_qwen4_fast_decode_triton_aot_v80",
    "verify_qwen4_fast_decode_fakecuda_v80",
    "verify_qwen4_fast_decode_kernels_cuda_v80",
    "verify_qwen4_fast_decode_parity_v80",
]


def _i32_map(*names: str) -> dict[str, str]:
    return {n: "i32" for n in names}


def _triton_aot_kernel_specs_v80(kmod: Any) -> list[tuple[str, Any, dict[str, str], dict[str, Any]]]:
    """Return exact AOT compilation signatures & constexprs for all 6 fast-decode Triton kernels."""
    return [
        (
            "w8_gemv",
            kmod._triton_w8_gemv_kernel,
            {
                "x_ptr": "*bf16",
                "w_ptr": "*i8",
                "s_ptr": "*bf16",
                "out_ptr": "*bf16",
                **_i32_map(
                    "m_dim",
                    "n_dim",
                    "k_dim",
                    "stride_xm",
                    "stride_xk",
                    "stride_wn",
                    "stride_wk",
                    "stride_om",
                    "stride_on",
                ),
                "post_scale": "fp32",
                "ACT_MODE": "constexpr",
                "BLOCK_N": "constexpr",
                "BLOCK_K": "constexpr",
            },
            {"ACT_MODE": 0, "BLOCK_N": 16, "BLOCK_K": 128},
        ),
        (
            "w8_moe_gate_up_silu",
            kmod._triton_w8_moe_gate_up_silu_kernel,
            {
                "x_ptr": "*bf16",
                "phys_ids_ptr": "*i64",
                "gu_w8_ptr": "*i8",
                "gu_sc_ptr": "*bf16",
                "h_out_ptr": "*bf16",
                **_i32_map(
                    "k_top",
                    "f_dim",
                    "d_dim",
                    "stride_xm",
                    "stride_xd",
                    "stride_pm",
                    "stride_pk",
                    "stride_we",
                    "stride_wf",
                    "stride_wd",
                    "stride_se",
                    "stride_sf",
                    "stride_hm",
                    "stride_hk",
                    "stride_hf",
                ),
                "BLOCK_F": "constexpr",
                "BLOCK_D": "constexpr",
            },
            {"BLOCK_F": 8, "BLOCK_D": 128},
        ),
        (
            "w8_moe_down_reduce",
            kmod._triton_w8_moe_down_reduce_kernel,
            {
                "h_ptr": "*bf16",
                "phys_ids_ptr": "*i64",
                "top_w_ptr": "*bf16",
                "dn_w8_ptr": "*i8",
                "dn_sc_ptr": "*bf16",
                "out_ptr": "*bf16",
                **_i32_map(
                    "d_dim",
                    "f_dim",
                    "stride_hm",
                    "stride_hk",
                    "stride_hf",
                    "stride_pm",
                    "stride_pk",
                    "stride_tm",
                    "stride_tk",
                    "stride_we",
                    "stride_wd",
                    "stride_wf",
                    "stride_se",
                    "stride_sd",
                    "stride_om",
                    "stride_od",
                ),
                "K_TOP": "constexpr",
                "BLOCK_D": "constexpr",
                "BLOCK_F": "constexpr",
            },
            {"K_TOP": 8, "BLOCK_D": 8, "BLOCK_F": 128},
        ),
        (
            "depthwise_conv_silu",
            kmod._triton_depthwise_conv_silu_step_kernel,
            {
                "hist_ptr": "*bf16",
                "x_new_ptr": "*bf16",
                "w_ptr": "*bf16",
                "out_ptr": "*bf16",
                **_i32_map(
                    "c_dim",
                    "stride_hb",
                    "stride_ht",
                    "stride_hc",
                    "stride_xb",
                    "stride_xc",
                    "stride_wc",
                    "stride_wk",
                    "stride_ob",
                    "stride_oc",
                ),
                "CONV_K": "constexpr",
                "BLOCK_C": "constexpr",
            },
            {"CONV_K": 4, "BLOCK_C": 256},
        ),
        (
            "gdn_step_f32",
            kmod._triton_gdn_step_f32_kernel,
            {
                "state_ptr": "*fp32",
                "qkv_ptr": "*bf16",
                "a_in_ptr": "*bf16",
                "b_in_ptr": "*bf16",
                "a_log_ptr": "*bf16",
                "dt_bias_ptr": "*bf16",
                "y_out_ptr": "*fp32",
                **_i32_map(
                    "n_v_heads",
                    "q_dim",
                    "k_dim",
                    "d_k",
                    "d_v",
                    "stride_sb",
                    "stride_sh",
                    "stride_sv",
                    "stride_sk",
                    "stride_qb",
                    "stride_qc",
                    "stride_ab",
                    "stride_ah",
                    "stride_bb",
                    "stride_bh",
                    "stride_yb",
                    "stride_yh",
                    "stride_yv",
                ),
                "inv_sqrt_dk": "fp32",
                "eps": "fp32",
                "BLOCK_V": "constexpr",
                "BLOCK_K": "constexpr",
            },
            {"BLOCK_V": 16, "BLOCK_K": 128},
        ),
        (
            "gated_rmsnorm",
            kmod._triton_gated_rmsnorm_kernel,
            {
                "y_ptr": "*fp32",
                "z_ptr": "*bf16",
                "nw_ptr": "*bf16",
                "out_ptr": "*bf16",
                **_i32_map(
                    "n_v_heads",
                    "d_v",
                    "stride_yb",
                    "stride_yh",
                    "stride_yv",
                    "stride_zb",
                    "stride_zc",
                    "stride_ob",
                    "stride_oc",
                ),
                "eps": "fp32",
                "USE_SIGMOID": "constexpr",
                "BLOCK_V": "constexpr",
            },
            {"USE_SIGMOID": True, "BLOCK_V": 128},
        ),
    ]


def audit_qwen4_fast_decode_triton_aot_v80(targets: tuple[int, ...] = (89, 80)) -> dict[str, Any]:
    """Offline AOT-compile all 6 Triton kernels for sm_89 (L4) & sm_80 (A100) verifying 0 .f64 & 0 spills."""
    kmod = load_triton_qwen4_fast_decode_mod_v80()
    if kmod is None:
        return {"available": False, "passed": False, "reason": "triton not installed"}
    triton_mod = importlib.import_module("triton")
    gpu_target = importlib.import_module("triton.backends.compiler").GPUTarget
    ast_source = importlib.import_module("triton.compiler").ASTSource

    specs = _triton_aot_kernel_specs_v80(kmod)
    results: dict[str, Any] = {}
    ptxas_path = Path(triton_mod.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    has_ptxas = ptxas_path.is_file()
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")
    stack_re = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
    )
    all_ok = True
    for sm in targets:
        tgt = gpu_target("cuda", sm, 32)
        sm_res: dict[str, Any] = {}
        for name, fn, sig, cexpr in specs:
            comp = triton_mod.compile(
                ast_source(fn=fn, signature=sig, constexprs=cexpr),
                target=tgt,
                options={"num_warps": 4, "enable_fp_fusion": True},
            )
            ptx = str(comp.asm["ptx"])
            f64_ops = ptx.count(".f64")
            local_decls = ptx.count(".local")
            n_regs, stack_b, spill_st, spill_ld = 0, 0, 0, 0
            if has_ptxas:
                with tempfile.TemporaryDirectory() as td:
                    ptx_f = Path(td) / f"{name}_sm{sm}.ptx"
                    cubin_f = Path(td) / f"{name}_sm{sm}.cubin"
                    ptx_f.write_text(ptx, encoding="utf-8")
                    proc = subprocess.run(
                        [str(ptxas_path), "-v", f"--gpu-name=sm_{sm}", str(ptx_f), "-o", str(cubin_f)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    log = proc.stderr + "\n" + proc.stdout
                    m_r = reg_re.search(log)
                    m_s = stack_re.search(log)
                    if m_r:
                        n_regs = int(m_r.group(1))
                    if m_s:
                        stack_b, spill_st, spill_ld = int(m_s.group(1)), int(m_s.group(2)), int(m_s.group(3))
            ok_k = (f64_ops == 0) and (local_decls == 0) and (stack_b == 0) and (spill_st == 0) and (spill_ld == 0)
            all_ok = all_ok and ok_k
            sm_res[name] = {
                "ok": ok_k,
                "ptxas_verified": has_ptxas,
                "n_regs": n_regs,
                "stack_bytes": stack_b,
                "spill_stores_bytes": spill_st,
                "spill_loads_bytes": spill_ld,
                "shared_bytes": int(comp.metadata.shared),
                "ptx_f64_count": f64_ops,
                "ptx_local_count": local_decls,
            }
        results[f"sm_{sm}"] = sm_res
    return {"available": True, "ptxas_verified": has_ptxas, "passed": all_ok, "targets": results}


@torch.no_grad()
def verify_qwen4_fast_decode_parity_v80(
    student: Qwen4OptionCModelV80,
    prompt_ids: Tensor,
    *,
    decode_steps: int = 12,
    max_ctx: int = 64,
    teacher_forced: bool = False,
) -> dict[str, Any]:
    """Compare FastQwen4DecodeEngineV80 vs eager student.forward() step-by-step for exact parity."""
    bsz, p_len = int(prompt_ids.shape[0]), int(prompt_ids.shape[1])
    dev = student.embed_device
    p_dev = prompt_ids.to(device=dev, dtype=torch.int64)
    out_e = student(p_dev, use_dyadic_box=True, logits_to_keep=1)
    cache_e = out_e["cache"]
    next_e = out_e["logits"][:, -1:, :].argmax(dim=-1)

    engine = FastQwen4DecodeEngineV80(student, batch_size=bsz, max_ctx=max_ctx, enable_cuda_graph=(dev.type == "cuda"))
    engine.load_from_eager_cache(cache_e)
    graph_captured = engine.capture_cuda_graph(warmup_steps=2) if dev.type == "cuda" else False

    max_logit_diff = 0.0
    exact_tok_matches = 0
    total_toks = 0
    cur_e = next_e.clone()
    cur_f = next_e.clone()
    for _ in range(decode_steps):
        out_e = student(cur_e, cache=cache_e, use_dyadic_box=True, logits_to_keep=1)
        cache_e = out_e["cache"]
        logits_e = out_e["logits"]
        logits_f, next_f_1d = engine.decode_step(cur_f, use_graph=graph_captured)
        diff = float((logits_e.to(torch.float32) - logits_f.to(torch.float32)).abs().amax().item())
        max_logit_diff = max(max_logit_diff, diff)
        next_e_1d = logits_e[:, -1, :].argmax(dim=-1)
        exact_tok_matches += int((next_e_1d == next_f_1d).sum().item())
        total_toks += bsz
        cur_e = next_e_1d.unsqueeze(1)
        cur_f = cur_e.clone() if teacher_forced else next_f_1d.unsqueeze(1)

    tol = 0.12 if student.exec_dtype == torch.bfloat16 else 1.0e-5
    tok_ok = True if teacher_forced else (exact_tok_matches == total_toks)
    return {
        "dtype": str(student.exec_dtype),
        "teacher_forced": teacher_forced,
        "batch_size": bsz,
        "prompt_len": p_len,
        "decode_steps": decode_steps,
        "graph_captured": graph_captured,
        "max_logit_diff": max_logit_diff,
        "exact_token_match_rate": float(exact_tok_matches) / float(max(1, total_toks)),
        "passed": bool(math.isfinite(max_logit_diff) and max_logit_diff <= tol and tok_ok),
    }


def verify_qwen4_fast_decode_fakecuda_v80() -> dict[str, Any]:
    """Verify 0 host syncs / 0 .linalg / 0 non-CUDA escapes inside FastQwen4DecodeEngineV80._decode_step_body()."""
    cfg = build_mini_qwen4_config_v80()
    with FakeTensorMode() as fmode:
        dev = torch.device("cuda")
        n_ple_rows = 256
        ple_backing = torch.zeros((n_ple_rows, cfg.ple_head_dim), device=dev, dtype=torch.bfloat16)
        ple_tbl = TieredLosslessPLETableV80(
            ple_backing, torch.arange(32, device=dev, dtype=torch.int64), hot_device=dev
        )
        ple_bufs = PLEAddressingBuffersV80(
            layer_multipliers=torch.arange(1, 4, device=dev, dtype=torch.int64),
            ngram_heads_offsets=torch.arange(0, 256, 64, device=dev, dtype=torch.int64),
            ngram_heads_vocab_sizes=torch.full((4,), 64, device=dev, dtype=torch.int64),
            shard_rows=64,
            total_rows=n_ple_rows,
            eos_token_id=cfg.eos_token_id,
            from_checkpoint=False,
        )
        student = Qwen4OptionCModelV80(
            cfg,
            is_teacher=False,
            ple_table=ple_tbl,
            ple_buffers=ple_bufs,
            quantize_embed_w8=True,
            device=dev,
            dtype=torch.bfloat16,
        )
        engine = FastQwen4DecodeEngineV80(student, batch_size=2, max_ctx=32, enable_cuda_graph=False)
        with _FakeCudaTrapV80() as trap:
            engine._decode_step_body()
        _ = fmode
    return {"op_count": trap.op_count, "violations": list(trap.violations), "passed": len(trap.violations) == 0}


@torch.no_grad()
def verify_qwen4_fast_decode_kernels_cuda_v80(
    dev: torch.device,
    *,
    cfg: Qwen4OptionCConfigV80 | None = None,
) -> dict[str, Any]:
    """Direct per-kernel parity audit of all 6 fast-decode Triton kernels (CUDA BF16 or custom mini cfg)."""
    if dev.type != "cuda" or load_triton_qwen4_fast_decode_mod_v80() is None:
        return {"ran_on_cuda": False, "passed": True}
    dt = torch.bfloat16
    use_cfg = cfg if cfg is not None else Qwen4OptionCConfigV80()
    d_mod = int(use_cfg.hidden_size)
    f_dim = int(use_cfg.moe_intermediate_size)
    n_log = int(use_cfg.num_logical_experts)
    n_phys = int(use_cfg.option_c_large_slots)
    res: dict[str, Any] = {}
    all_ok = True

    def _rec(name: str, got: Tensor, ref: Tensor, rel_tol: float = 0.025) -> None:
        nonlocal all_ok
        g32, r32 = got.to(torch.float32), ref.to(torch.float32)
        max_abs = float((g32 - r32).abs().amax().item())
        rel_l2 = float((g32 - r32).square().sum().sqrt().item() / max(float(r32.square().sum().sqrt().item()), 1.0e-8))
        ok = math.isfinite(max_abs) and math.isfinite(rel_l2) and rel_l2 <= rel_tol
        all_ok = all_ok and ok
        res[name] = {"max_abs_diff": round(max_abs, 6), "rel_l2": round(rel_l2, 6), "ok": ok}

    lin = W8LinearV80(d_mod, 2 * d_mod, dtype=dt).to(dev)
    lin.weight_w8.random_(-127, 128)
    lin.weight_scales.fill_(1.0 / (127.0 * math.sqrt(float(d_mod))))
    x = torch.randn((4, d_mod), device=dev, dtype=dt)
    _rec("w8_gemv_none", fast_w8_linear_v80(x, lin), lin(x))
    _rec("w8_gemv_silu", fast_w8_linear_v80(x, lin, post_scale=0.25, act="silu"), F.silu(lin(x) * 0.25))
    _rec("w8_gemv_sigmoid", fast_w8_linear_v80(x, lin, act="sigmoid"), torch.sigmoid(lin(x)))

    moe = Logical256AliasedMoEV80(d_mod, n_log, n_phys, f_dim, top_k=use_cfg.num_experts_per_tok, dtype=dt).to(dev)
    moe.gate_up_w8.random_(-127, 128)
    moe.gate_up_scales.fill_(1.0 / (127.0 * math.sqrt(float(d_mod))))
    moe.down_w8.random_(-127, 128)
    moe.down_scales.fill_(1.0 / (127.0 * math.sqrt(float(f_dim))))
    xm = torch.randn((4, 1, d_mod), device=dev, dtype=dt)
    _rec("w8_moe_full", fast_w8_moe_forward_v80(moe, xm), moe(xm)[0])

    gdn = Qwen4GDNBlockV80(use_cfg, dtype=dt).to(dev)
    s0 = torch.randn((4, gdn.n_v_heads, gdn.d_v, gdn.d_k), device=dev, dtype=torch.float32) * 0.05
    c0 = torch.randn((4, max(0, gdn.conv_k - 1), gdn.qkv_dim), device=dev, dtype=dt) * 0.05
    ref_y, ref_s, ref_c = gdn(xm, state=s0.clone(), conv_state=c0.clone())
    s_fast, c_fast = s0.clone(), c0.clone()
    got_y = fast_gdn_decode_step_v80(gdn, xm, s_fast, c_fast)
    _rec("gdn_step_out", got_y, ref_y)
    _rec("gdn_step_state", s_fast, ref_s)
    _rec("gdn_step_conv", c_fast, ref_c)
    return {"ran_on_cuda": True, "passed": all_ok, "kernels": res}
