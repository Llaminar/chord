# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Phase 2B live L4 self-test, CUDAGraph <= 2-launch/layer profiler, and Dense vs Phase 2B benchmark."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
import time
from typing import Any

import torch

from chord_v80.phase2b_megakernel.config import (
    Phase2BMegakernelConfigV80,
    estimate_phase2b_memory_and_roofline_v80,
)
from chord_v80.phase2b_megakernel.cuda_megakernel_src import load_cuda_megakernel_ext_v80
from chord_v80.phase2b_megakernel.fast_prefill import update_dyadic_tree_only_v80
from chord_v80.phase2b_megakernel.megakernel_ops import (
    Phase2BGraphRunnerV80,
    Phase2BLayerWeightsV80,
    compute_rope_cos_sin_half_v80,
    run_phase2b_layer_pytorch_ref_v80,
    run_phase2b_layer_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import ProjectedDyadicStateV80
from chord_v80.phase2b_megakernel.qwen2_adapter import Phase2BQwen2RunnerV80

__all__ = [
    "build_passkey_prompt_ids_v80",
    "main",
    "run_phase2b_cuda_benchmark_v80",
    "run_phase2b_live_hf_v80",
    "run_phase2b_selftest_v80",
]


def build_passkey_prompt_ids_v80(
    tok: Any,
    prompt_tokens: int,
    *,
    needle_depth: float = 0.0,
    passkey: str = "748291",
) -> tuple[torch.Tensor, int]:
    """Build exact-length ``[1, T]`` passkey prompt with needle at fraction ``needle_depth in [0.0, 0.95]``."""
    d_f = float(needle_depth)
    if not (0.0 <= d_f <= 0.95):
        raise ValueError(f"needle_depth must be in [0.0, 0.95], got {needle_depth}")
    p_ids = list(tok("You are verifying long-context exact recall. ", add_special_tokens=True).input_ids)
    n_ids = list(tok(f"The secret passcode for KEY-Z91 is {passkey}. ", add_special_tokens=False).input_ids)
    f_ids = list(
        tok("The quick brown fox jumps over the lazy dog in a quiet forest. ", add_special_tokens=False).input_ids
    )
    q_ids = list(
        tok("\nQuestion: What is the exact 6-digit secret passcode for KEY-Z91? Answer:", add_special_tokens=False)
        .input_ids
    )
    fill_tot = max(0, int(prompt_tokens) - (len(p_ids) + len(n_ids) + len(q_ids)))
    pre_n = int(round(fill_tot * d_f))
    post_n = fill_tot - pre_n
    unit = f_ids if len(f_ids) > 0 else [0]
    pre_fill = (unit * ((pre_n // len(unit)) + 1))[:pre_n]
    post_fill = (unit * ((post_n // len(unit)) + 1))[:post_n]
    return torch.tensor([p_ids + pre_fill + n_ids + post_fill + q_ids], dtype=torch.int64), len(p_ids) + len(pre_fill)


def _make_qwen25_7b_shape_layer(
    *,
    d_model: int = 3584,
    d_ff: int = 18944,
    h_q: int = 28,
    h_kv: int = 4,
    head_dim: int = 128,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 17,
) -> Phase2BLayerWeightsV80:
    g = torch.Generator().manual_seed(seed)
    q_dim, kv_dim = h_q * head_dim, h_kv * head_dim
    sc = 0.02
    return Phase2BLayerWeightsV80(
        rms_attn_w=torch.ones((d_model,), device=device, dtype=dtype),
        w_qkv=(torch.randn((q_dim + 2 * kv_dim, d_model), generator=g) * sc).to(device=device, dtype=dtype),
        b_qkv=(torch.randn((q_dim + 2 * kv_dim,), generator=g) * sc).to(device=device, dtype=dtype),
        w_o=(torch.randn((d_model, q_dim), generator=g) * sc).to(device=device, dtype=dtype),
        rms_mlp_w=torch.ones((d_model,), device=device, dtype=dtype),
        w_gate=(torch.randn((d_ff, d_model), generator=g) * sc).to(device=device, dtype=dtype),
        w_up=(torch.randn((d_ff, d_model), generator=g) * sc).to(device=device, dtype=dtype),
        w_down=(torch.randn((d_model, d_ff), generator=g) * sc).to(device=device, dtype=dtype),
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
    )


@torch.no_grad()
def run_phase2b_selftest_v80(device: str = "cuda", *, max_regs: int = 80) -> dict[str, Any]:
    """Compile Launch A + Launch B on physical CUDA, verify parity (exact & sparse) and CUDAGraph replay."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase 2B hardware self-test requires a physical CUDA GPU")
    ext = load_cuda_megakernel_ext_v80(max_regs=max_regs, verbose=True)
    if ext is None:
        raise RuntimeError("Failed to compile Phase 2B CUDA cooperative megakernels")

    w = _make_qwen25_7b_shape_layer(
        d_model=512, d_ff=1024, h_q=8, h_kv=2, head_dim=64, device=dev, dtype=torch.bfloat16
    )
    results: dict[str, Any] = {"device": torch.cuda.get_device_name(dev), "max_regs": max_regs, "checks": {}}

    for mode_name, kv_q, force_sp, b_op, hbo_init, hbo_swap, env_m, hyb, use_anc in (
        ("bf16_exact_fastpath", "bf16", False, 32, None, None, "m66", False, False),
        ("bf16_force_sparse_m63", "bf16", True, 2, None, None, "m66", False, False),
        ("bf16_force_sparse_rule6_per_head", "bf16", True, 2,
         [0, 1, 2, 4, 2, 1, 0, 3], [3, 2, 1, 0, 4, 2, 1, 0], "m66", False, False),
        ("int8_kv_exact", "int8", False, 32, None, None, "m66", False, False),
        ("bf16_force_sparse_m67_m68", "bf16", True, 4, None, None, "m67_m68", False, False),
        ("int8_force_sparse_m67_m68", "int8", True, 4, None, None, "m67_m68", True, True),
    ):
        cfg_cu = Phase2BMegakernelConfigV80(
            max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
            b_open=b_op, beam_width=4, rank_r=8, t_cross=2048, force_sparse=force_sp, kv_quant=kv_q,
            envelope_mode=env_m, m67_hybrid_routing=hyb, max_regs=max_regs,
            use_cuda_megakernel=True, use_cuda_graph=True,
        )
        cfg_rf = Phase2BMegakernelConfigV80(
            max_seq_len=256, sink_len=4, local_window=32, page_size=16, min_cross_level=0,
            b_open=b_op, beam_width=4, rank_r=8, t_cross=2048, force_sparse=force_sp, kv_quant=kv_q,
            envelope_mode=env_m, m67_hybrid_routing=hyb, max_regs=max_regs,
            use_cuda_megakernel=False, use_cuda_graph=False,
        )
        g = torch.Generator().manual_seed(101)
        ka_t = (torch.randn((2, 64), generator=g).to(device=dev, dtype=torch.float32) * 2.5) if use_anc else None
        va_t = (torch.randn((2, 64), generator=g).to(device=dev, dtype=torch.float32) * 1.5) if use_anc else None
        st_kw = dict(
            batch_size=1, num_kv_heads=2, head_dim=64, device=dev, kv_dtype=torch.bfloat16,
            k_kv_anchor=ka_t, v_kv_anchor=va_t,
        )
        st_cu, st_rf = ProjectedDyadicStateV80(config=cfg_cu, **st_kw), ProjectedDyadicStateV80(config=cfg_rf, **st_kw)
        hbo_t = None if hbo_init is None else torch.tensor(hbo_init, device=dev, dtype=torch.int32)
        # Prefill 132 tokens (>= 128!) so Stage A1c builds leaves+ancestors+R_g+v_norm_max AND decode exercises
        # BOTH Flash-Decoding Split-K (S=48) AND in-kernel beam>=4 + Rule 6 per-head + Lean #63 closed-cell attn!
        x_pf = torch.randn((1, 132, 512), generator=g).to(device=dev, dtype=torch.bfloat16)
        c_pf, s_pf = compute_rope_cos_sin_half_v80(torch.arange(132, device=dev), 64)
        y_cu = run_phase2b_layer_v80(x_pf, w, st_cu, c_pf, s_pf, cfg_cu, head_b_open=hbo_t)
        y_rf = run_phase2b_layer_pytorch_ref_v80(x_pf, w, st_rf, c_pf, s_pf, cfg_rf, head_b_open=hbo_t)
        pf_diff = float((y_cu.float() - y_rf.float()).abs().max().item())
        tree_km_diff = float((st_cu.k_mean[:, :, :8] - st_rf.k_mean[:, :, :8]).abs().max().item())
        tree_r_diff = float((st_cu.r_proj_hi[:, :, :8] - st_rf.r_proj_hi[:, :, :8]).abs().max().item())
        tree_vn_diff = float((st_cu.v_norm_max[:, :, :8] - st_rf.v_norm_max[:, :, :8]).abs().max().item())

        # Decode 18 tokens inside 1 CUDAGraph (crosses a 16-token leaf boundary AND swaps Rule 6 budgets in-place!)
        runner = Phase2BGraphRunnerV80([w], [st_cu], cfg_cu, head_b_open=hbo_t)
        ptr0 = int(runner.head_b_open_per_layer[0].data_ptr())
        max_dec_diff = 0.0
        for step_i in range(18):
            if step_i == 9 and hbo_swap is not None:
                runner.set_head_b_open(0, hbo_swap)
                if int(runner.head_b_open_per_layer[0].data_ptr()) != ptr0:
                    raise RuntimeError("set_head_b_open reallocated GPU buffer instead of in-place copy!")
                hbo_t = torch.tensor(hbo_swap, device=dev, dtype=torch.int32)
            xd = torch.randn((1, 1, 512), generator=g).to(device=dev, dtype=torch.bfloat16)
            cd, sd = compute_rope_cos_sin_half_v80(torch.tensor([132 + step_i], device=dev), 64)
            yd_cu = runner.step(xd, cd, sd)
            yd_rf = run_phase2b_layer_pytorch_ref_v80(xd, w, st_rf, cd, sd, cfg_rf, head_b_open=hbo_t)
            max_dec_diff = max(max_dec_diff, float((yd_cu.float() - yd_rf.float()).abs().max().item()))
        tree_only_diff = 0.0
        if mode_name == "int8_force_sparse_m67_m68":
            st_to_cu = ProjectedDyadicStateV80(config=cfg_cu, **st_kw)
            st_to_rf = ProjectedDyadicStateV80(config=cfg_rf, **st_kw)
            for dst_s, src_s in ((st_to_cu, st_cu), (st_to_rf, st_rf)):
                for attr in ("k_buf", "v_buf", "k_scale", "v_scale"):
                    getattr(dst_s, attr)[:, :, :132].copy_(getattr(src_s, attr)[:, :, :132])
            kw_to = dict(max_regs=max_regs, envelope_mode=env_m)
            update_dyadic_tree_only_v80(st_to_cu, 0, 132, use_cuda_megakernel=True, **kw_to)
            update_dyadic_tree_only_v80(st_to_rf, 0, 132, use_cuda_megakernel=False, **kw_to)
            tree_only_diff = max(
                float((getattr(st_to_cu, a)[:, :, :8].float() - getattr(st_to_rf, a)[:, :, :8].float())
                      .abs().max().item())
                for a in ("k_mean", "v_sum", "r_proj_hi", "pair_r", "cov_proj")
            )
        results["checks"][mode_name] = {
            "prefill_max_abs_diff": pf_diff, "tree_kmean_max_abs_diff": tree_km_diff,
            "tree_rproj_max_abs_diff": tree_r_diff, "tree_vnorm_max_abs_diff": tree_vn_diff,
            "tree_only_kernel_max_abs_diff": tree_only_diff, "decode_graph_max_abs_diff": max_dec_diff,
            "prefill_launches_per_layer": 2, "decode_launches_per_layer": runner.launches_per_layer,
            "pass": bool(
                pf_diff < 0.05 and tree_km_diff < 0.02 and tree_r_diff < 0.1
                and tree_vn_diff < 0.05 and tree_only_diff < 0.1 and max_dec_diff < 0.05
            ),
        }
        if not results["checks"][mode_name]["pass"]:
            raise RuntimeError(f"Phase 2B self-test parity failed on {mode_name}: {results['checks'][mode_name]}")
    return results


@torch.no_grad()
def run_phase2b_cuda_benchmark_v80(
    *,
    context_len: int = 2048,
    n_layers: int = 4,
    decode_steps: int = 32,
    kv_quant: str = "bf16",
    force_sparse: bool = False,
    max_regs: int = 80,
    prefill_len: int = 0,
    b_open: int = 32,
    beam_width: int = 4,
) -> dict[str, Any]:
    """Benchmark Qwen2.5-7B-shape layers (D=3584, D_ff=18944, H_q=28, H_kv=4, D_h=128) in <= 2 launches/layer."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 2B benchmark")
    dev = torch.device("cuda")
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=max(context_len + decode_steps + prefill_len + 64, 4096),
        b_open=b_open,
        beam_width=beam_width,
        kv_quant=kv_quant,
        force_sparse=force_sparse,
        max_regs=max_regs,
        use_cuda_megakernel=True,
        use_cuda_graph=True,
    )
    layers = [_make_qwen25_7b_shape_layer(device=dev, seed=10 + i) for i in range(n_layers)]
    states = [
        ProjectedDyadicStateV80(
            batch_size=1, num_kv_heads=4, head_dim=128, config=cfg, device=dev, kv_dtype=torch.bfloat16
        )
        for _ in range(n_layers)
    ]

    prefill_ms_per_layer: float | None = None
    if prefill_len > 0:
        x_pf = torch.randn((1, prefill_len, 3584), device=dev, dtype=torch.bfloat16) * 0.1
        c_pf, s_pf = compute_rope_cos_sin_half_v80(torch.arange(prefill_len, device=dev), 128)
        _ = run_phase2b_layer_v80(x_pf, layers[0], states[0], c_pf, s_pf, cfg)
        states[0].reset()
        torch.cuda.synchronize(dev)
        tp0 = time.perf_counter()
        cur = x_pf
        for lay, st in zip(layers, states, strict=True):
            cur = run_phase2b_layer_v80(cur, lay, st, c_pf, s_pf, cfg)
        torch.cuda.synchronize(dev)
        prefill_ms_per_layer = ((time.perf_counter() - tp0) * 1.0e3) / float(n_layers)
        for st in states:
            st.reset()

    # Populate context_len tokens into KV + projected dyadic tree (synthetic benchmark state!)
    k_init = torch.randn((1, 4, context_len, 128), device=dev, dtype=torch.bfloat16) * 0.1
    v_init = torch.randn((1, 4, context_len, 128), device=dev, dtype=torch.bfloat16) * 0.1
    for st in states:
        st.append_tokens(k_init, v_init)

    runner = Phase2BGraphRunnerV80(layers, states, cfg)
    xd = torch.randn((1, 1, 3584), device=dev, dtype=torch.bfloat16)
    cd, sd = compute_rope_cos_sin_half_v80(torch.tensor([context_len], device=dev), 128)
    # Warmup & capture 1 single CUDAGraph (2 * n_layers cooperative kernel nodes!)
    _ = runner.step(xd, cd, sd)
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(decode_steps):
        _ = runner.step(xd, cd, sd)
    torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    ms_per_layer = elapsed_ms / float(decode_steps * n_layers)
    est_28l_tok_s = 1000.0 / (ms_per_layer * 28.0)

    rep = estimate_phase2b_memory_and_roofline_v80(config=cfg)
    bw_achieved_gbps = (float(rep.layer_weight_bytes) / (ms_per_layer * 1.0e-3)) / 1.0e9
    return {
        "synthetic_layer_benchmark_only": True,
        "device": torch.cuda.get_device_name(dev),
        "context_len": context_len,
        "n_layers_measured": n_layers,
        "decode_steps": decode_steps,
        "kv_quant": kv_quant,
        "t_cross": int(cfg.t_cross),
        "force_sparse": force_sparse,
        "prefill_len": prefill_len,
        "prefill_launches_per_layer": 2,
        "prefill_ms_per_layer": None if prefill_ms_per_layer is None else round(prefill_ms_per_layer, 4),
        "decode_launches_per_layer": runner.launches_per_layer,
        "launches_per_layer": runner.launches_per_layer,
        "graph_nodes_captured": runner.total_graph_nodes,
        "ms_per_layer": round(ms_per_layer, 4),
        "projected_28layer_tok_s": round(est_28l_tok_s, 2),
        "effective_dram_gbps": round(bw_achieved_gbps, 2),
        "l4_roofline_pct": round(100.0 * bw_achieved_gbps / 300.0, 2),
        "cold_dram_floor_ms_per_layer": round(rep.cold_dram_floor_ms_per_layer, 4),
    }


@torch.no_grad()
def run_phase2b_live_hf_v80(
    *,
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    prompt_tokens: int = 2048,
    max_new_tokens: int = 32,
    kv_quant: str = "bf16",
    force_sparse: bool = False,
    max_regs: int = 80,
    t_cross: int = 4096,
    b_open: int = 32,
    beam_width: int = 4,
    min_cross_level: int = 4,
    prefill_chunk: int = 0,
    skip_dense: bool = False,
    head_b_open: list[int] | None = None,
    decode_exact_control: bool = False,
    yarn_factor: float = 0.0,
    needle_depth: float = 0.0,
    needle_depths: list[float] | None = None,
) -> dict[str, Any]:
    """Run real live 28-layer HF Qwen2ForCausalLM vs Phase2BQwen2RunnerV80 (56 CUDAGraph nodes!) on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 2B --live-hf requires a physical CUDA GPU (fail-closed on CPU)")
    transformers = importlib.import_module("transformers")

    dev = torch.device("cuda")
    tok = transformers.AutoTokenizer.from_pretrained(model_id)
    if float(yarn_factor) > 1.0:
        hf_cfg = transformers.AutoConfig.from_pretrained(model_id)
        orig_ctx = int(getattr(hf_cfg, "max_position_embeddings", 32768))
        raw_rp = getattr(hf_cfg, "rope_parameters", None)
        base_rp = dict(raw_rp) if isinstance(raw_rp, dict) else {}
        raw_theta = base_rp.get("rope_theta", getattr(hf_cfg, "rope_theta", None))
        yarn_rp: dict[str, Any] = {
            **base_rp,
            "rope_type": "yarn",
            "factor": float(yarn_factor),
            "original_max_position_embeddings": orig_ctx,
        }
        if raw_theta is not None:
            yarn_rp["rope_theta"] = float(raw_theta)
        if hasattr(hf_cfg, "rope_parameters"):
            hf_cfg.rope_parameters = yarn_rp
        else:
            hf_cfg.rope_scaling = yarn_rp
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, config=hf_cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(dev)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(dev)
    model.eval()

    depths = list(needle_depths) if needle_depths else [float(needle_depth)]
    for d_chk in depths:
        if not (0.0 <= float(d_chk) <= 0.95):
            raise ValueError(f"needle_depth must be in [0.0, 0.95], got {d_chk}")
    ids, needle_pos = build_passkey_prompt_ids_v80(tok, int(prompt_tokens), needle_depth=depths[0])
    ids = ids.to(dev)
    t_prompt = int(ids.size(1))

    # 1. Dense SDPA reference timing & greedy output (logits_to_keep=1 avoids 9+ GiB 32K logit OOM!)
    dense_pf_ms: float | None = None
    dense_tok_s: float | None = None
    dense_peak_gib: float | None = None
    dense_ids: torch.Tensor | None = None
    if not skip_dense:
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        try:
            dense_out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        except TypeError:
            dense_out = model(input_ids=ids, use_cache=True)
        dense_pkv = dense_out.past_key_values
        next_d = dense_out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize(dev)
        dense_pf_ms = (time.perf_counter() - t0) * 1.0e3
        d_toks = [next_d]
        t1 = time.perf_counter()
        for _ in range(max(0, int(max_new_tokens) - 1)):
            step_out = model(input_ids=next_d, past_key_values=dense_pkv, use_cache=True)
            dense_pkv = step_out.past_key_values
            next_d = step_out.logits[:, -1:, :].argmax(dim=-1)
            d_toks.append(next_d)
        torch.cuda.synchronize(dev)
        dense_dec_ms = max(1.0e-6, (time.perf_counter() - t1) * 1.0e3)
        dense_ids = torch.cat(d_toks, dim=1)
        dense_peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        dense_tok_s = float(max(0, int(max_new_tokens) - 1)) / (dense_dec_ms / 1.0e3)
        del dense_pkv, dense_out
        torch.cuda.empty_cache()

    # 2. Phase 2B <= 2-launch/layer CUDAGraph Runner (56 cooperative kernel nodes, -0.861 GiB source QKV release!)
    cfg = Phase2BMegakernelConfigV80(
        max_seq_len=max(t_prompt + int(max_new_tokens) + 64, 4096),
        min_cross_level=int(min_cross_level),
        b_open=b_open,
        beam_width=beam_width,
        kv_quant=kv_quant,
        t_cross=int(t_cross),
        force_sparse=force_sparse,
        max_regs=max_regs,
        use_cuda_megakernel=True,
        use_cuda_graph=True,
    )
    hbo_arg = None if head_b_open is None else torch.tensor(head_b_open, device=dev, dtype=torch.int32)
    runner = Phase2BQwen2RunnerV80(model, cfg, batch_size=1, head_b_open=hbo_arg, release_source_qkv=True)
    # Warmup graph capture on a tiny 16-token prompt, then reset & time clean run!
    _ = runner.generate_greedy(ids[:, :16], max_new_tokens=3)
    pf_ck = int(prefill_chunk) if int(prefill_chunk) > 0 else None
    def _run_exact_decode_ctrl(prompt_ids: torch.Tensor) -> tuple[float, str]:
        ex_cfg = dataclasses.replace(
            runner.config, t_cross=runner.config.max_seq_len + 1, force_sparse=False, use_cuda_graph=False
        )
        ex_len = int(prompt_ids.size(1)) - 1
        for st in runner.states:
            st.host_row_lens = [ex_len]
            st.host_row_leaves = [max(0, ex_len - st.sink_len) // st.page_size]
            st.row_lens_t.fill_(ex_len)
        ex_toks: list[torch.Tensor] = []
        cur_tok = prompt_ids[:, -1:]
        torch.cuda.synchronize(dev)
        t_ex0 = time.perf_counter()
        for step_i in range(int(max_new_tokens)):
            x_e = runner.embed_tokens(cur_tok)
            pos_e = torch.full((1, 1), ex_len + step_i, device=dev, dtype=torch.int64)
            c_e, s_e = runner.compute_rope_half(x_e, pos_e)
            for lay, st in zip(runner.layer_weights, runner.states, strict=True):
                x_e = run_phase2b_layer_v80(x_e, lay, st, c_e, s_e, ex_cfg, scratch=runner.graph_runner._scratch)
            xf = x_e.float()
            h_f = (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + ex_cfg.rms_eps)).to(x_e.dtype)
            cur_tok = runner.lm_head(h_f * runner.final_norm_w).argmax(dim=-1)
            ex_toks.append(cur_tok)
        torch.cuda.synchronize(dev)
        ex_ms = max(1.0e-6, (time.perf_counter() - t_ex0) * 1.0e3)
        return round(float(max_new_tokens) / (ex_ms / 1.0e3), 2), tok.decode(
            torch.cat(ex_toks, dim=1)[0].tolist(), skip_special_tokens=False
        )

    p2b = runner.generate_greedy(ids, max_new_tokens=max_new_tokens, prefill_chunk_size=pf_ck)
    p2b_ids = p2b["generated_ids"]
    p2b_text = tok.decode(p2b_ids[0].tolist(), skip_special_tokens=False)
    exact_dec_tok_s, exact_dec_text = (
        _run_exact_decode_ctrl(ids) if (decode_exact_control and t_prompt >= 2) else (None, None)
    )
    exact_match_tokens = None if dense_ids is None else int((dense_ids == p2b_ids).sum().item())
    res_d: dict[str, Any] = {
        "synthetic_verification_only": False,
        "model_id": model_id,
        "device": torch.cuda.get_device_name(dev),
        "prompt_tokens": t_prompt,
        "needle_depth": float(depths[0]),
        "needle_token_pos": int(needle_pos),
        "passkey_found": "748291" in p2b_text,
        "max_new_tokens": int(max_new_tokens),
        "kv_quant": kv_quant,
        "yarn_factor": float(yarn_factor),
        "t_cross": int(t_cross),
        "force_sparse": force_sparse,
        "b_open": int(b_open),
        "beam_width": int(beam_width),
        "prefill_chunk": pf_ck,
        "dense_prefill_ms": None if dense_pf_ms is None else round(dense_pf_ms, 2),
        "dense_decode_tok_s": None if dense_tok_s is None else round(dense_tok_s, 2),
        "dense_peak_vram_gib": None if dense_peak_gib is None else round(dense_peak_gib, 3),
        "phase2b_prefill_ms": round(float(p2b["prefill_ms"]), 2),
        "phase2b_decode_tok_s": round(float(p2b["decode_tok_per_s"]), 2),
        "phase2b_peak_vram_gib": round(float(p2b["peak_vram_gib"]), 3),
        "decode_speedup_vs_dense": (
            None
            if dense_tok_s is None
            else round(float(p2b["decode_tok_per_s"]) / max(dense_tok_s, 1.0e-6), 3)
        ),
        "launches_per_layer": int(p2b["launches_per_layer"]),
        "total_graph_nodes": int(p2b["total_graph_nodes"]),
        "greedy_token_agreement": (
            None if exact_match_tokens is None else f"{exact_match_tokens}/{int(max_new_tokens)}"
        ),
        "dense_text": None if dense_ids is None else tok.decode(dense_ids[0].tolist(), skip_special_tokens=False),
        "phase2b_text": p2b_text,
    }
    if decode_exact_control:
        res_d["exact_decode_control_tok_s"] = exact_dec_tok_s
        res_d["exact_decode_control_text"] = exact_dec_text
    if len(depths) > 1:
        sweep: list[dict[str, Any]] = [{
            "needle_depth": float(depths[0]), "needle_token_pos": int(needle_pos),
            "passkey_found": "748291" in p2b_text, "phase2b_decode_tok_s": res_d["phase2b_decode_tok_s"],
            "phase2b_text": p2b_text,
            **({"exact_decode_control_passkey_found": ("748291" in (exact_dec_text or "")),
                "exact_decode_control_text": exact_dec_text} if decode_exact_control else {}),
        }]
        for d_i in depths[1:]:
            ids_i, pos_i = build_passkey_prompt_ids_v80(tok, int(prompt_tokens), needle_depth=d_i)
            ids_i = ids_i.to(dev)
            r_i = runner.generate_greedy(ids_i, max_new_tokens=max_new_tokens, prefill_chunk_size=pf_ck)
            txt_i = tok.decode(r_i["generated_ids"][0].tolist(), skip_special_tokens=False)
            row_i: dict[str, Any] = {
                "needle_depth": float(d_i), "needle_token_pos": int(pos_i), "passkey_found": "748291" in txt_i,
                "phase2b_decode_tok_s": round(float(r_i["decode_tok_per_s"]), 2), "phase2b_text": txt_i,
            }
            if decode_exact_control and int(ids_i.size(1)) >= 2:
                _, ex_t_i = _run_exact_decode_ctrl(ids_i)
                row_i["exact_decode_control_passkey_found"] = "748291" in ex_t_i
                row_i["exact_decode_control_text"] = ex_t_i
            sweep.append(row_i)
        res_d["depth_sweep_recall"] = f"{sum(1 for r in sweep if r['passkey_found'])}/{len(sweep)}"
        res_d["depth_sweep"] = sweep
    return res_d


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2B <= 2-Launch Cooperative Megakernel Self-Test & L4 Benchmark")
    parser.add_argument("--self-test", action="store_true", help="Compile & run CUDA cooperative megakernel self-test")
    parser.add_argument("--bench", action="store_true", help="Run Qwen2.5-7B-shape CUDAGraph roofline benchmark")
    parser.add_argument("--live-hf", action="store_true", help="Run live 28-layer HF Qwen2ForCausalLM vs Phase 2B")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--kv-quant", choices=("bf16", "int8"), default="bf16")
    parser.add_argument("--force-sparse", action="store_true")
    parser.add_argument("--max-regs", type=int, default=80)
    parser.add_argument("--t-cross", type=int, default=4096)
    parser.add_argument("--b-open", type=int, default=32)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--min-cross-level", type=int, default=4)
    parser.add_argument("--head-b-open", type=str, default="", help="Comma-separated int32[H_q] Rule 6 budgets")
    parser.add_argument("--prefill-chunk", type=int, default=0)
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument(
        "--decode-exact-control", action="store_true",
        help="Rewind post-prefill cache to T-1 and run 100% unpruned exact decode over all cached KV (~4s at 128K!)",
    )
    parser.add_argument(
        "--yarn-factor", type=float, default=0.0,
        help="If > 1.0, configure dynamic HF YaRN rope_scaling from model's original_max_position_embeddings",
    )
    parser.add_argument(
        "--needle-depth", type=float, default=0.0,
        help="Fractional haystack depth in [0.0, 0.95] for passkey insertion (default 0.0)",
    )
    parser.add_argument(
        "--needle-depths", type=str, default="",
        help="Optional comma-separated fractional depths (e.g. '0.1,0.3,0.5,0.7,0.9') reusing one loaded runner",
    )
    parser.add_argument(
        "--prefill-len", type=int, default=0, help="If >0, benchmark single-shot 2-launch/layer prefill"
    )
    args = parser.parse_args(argv)
    hbo_raw = args.head_b_open.strip()
    hbo_parsed = [int(x.strip()) for x in hbo_raw.split(",") if x.strip()] if hbo_raw else None
    nd_raw = args.needle_depths.strip()
    nd_parsed = [float(x.strip()) for x in nd_raw.split(",") if x.strip()] if nd_raw else None

    out: dict[str, Any] = {}
    if args.self_test:
        out["self_test"] = run_phase2b_selftest_v80("cuda", max_regs=args.max_regs)
    if args.bench:
        out["bench"] = run_phase2b_cuda_benchmark_v80(
            context_len=args.context_len, n_layers=args.n_layers, decode_steps=args.decode_steps,
            kv_quant=args.kv_quant, force_sparse=args.force_sparse, max_regs=args.max_regs,
            prefill_len=args.prefill_len, b_open=args.b_open, beam_width=args.beam_width,
        )
    if args.live_hf:
        out["live_hf"] = run_phase2b_live_hf_v80(
            model_id=args.model_id, prompt_tokens=args.context_len, max_new_tokens=args.decode_steps,
            kv_quant=args.kv_quant, force_sparse=args.force_sparse, max_regs=args.max_regs, t_cross=args.t_cross,
            b_open=args.b_open, beam_width=args.beam_width, min_cross_level=args.min_cross_level,
            prefill_chunk=args.prefill_chunk, skip_dense=args.skip_dense, head_b_open=hbo_parsed,
            decode_exact_control=args.decode_exact_control, yarn_factor=args.yarn_factor,
            needle_depth=args.needle_depth, needle_depths=nd_parsed,
        )
    if not out:
        rep_32k = estimate_phase2b_memory_and_roofline_v80(
            config=Phase2BMegakernelConfigV80(max_seq_len=32768, kv_quant="bf16", rank_r=8)
        )
        rep_128k_i8 = estimate_phase2b_memory_and_roofline_v80(
            config=Phase2BMegakernelConfigV80(max_seq_len=131072, kv_quant="int8", rank_r=8)
        )
        out = {
            "roofline_32k_bf16": rep_32k.__dict__,
            "roofline_128k_int8": rep_128k_i8.__dict__,
        }
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
