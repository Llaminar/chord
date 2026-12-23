# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streaming L4 construction pipeline for Qwen4-35B-A3B -> 12B Option C + Rule 6 #61 calibration."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4MTPDraftBlockV80,
    Qwen4OptionCModelV80,
    Qwen4QSASparseAttentionV80,
    Qwen4TeacherMoELayerV80,
    W8EmbeddingV80,
    W8LinearV80,
    compute_chunked_kl_and_agree_v80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import (
    Qwen4OptionCConfigV80,
    check_qwen4_admission_v80,
    compute_qwen4_option_c_ledger_v80,
    summarize_qwen4_safetensors_index_v80,
    validate_head_budget_manifest_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    Qwen4TerminalHCMixerV80,
    verify_gdn_two_to_one_fiber_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import (
    Logical256AliasedMoEV80,
    certify_coactivation_variance_v80,
    certify_router_margin_stability_v80,
    dequantize_w8_per_row_v80,
    merge_logical_experts_coactivation_v80,
    quantize_w8_per_row_v80,
    solve_lagrange_dual_slot_allocation_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_and_layers import _is_qsa_layer_type_v80
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import calibrate_qsa_head_budget_schedule_v80
from chord_v80.qwen4_moe_transpile.tiered_ple import (
    PLEAddressingBuffersV80,
    TieredLosslessPLETableV80,
    certify_ple_j1_prefetch_v80,
    verify_ple_prime_sieve_v80,
)

__all__ = [
    "build_mini_qwen4_config_v80",
    "build_mini_qwen4_teacher_v80",
    "build_option_c_student_streaming_v80",
    "collect_streaming_calibration_v80",
    "enforce_qwen4_admission_v80",
    "plan_hf_33shard_streaming_order_v80",
]

_MINI_QWEN4_CFG_JSON = (
    '{"hidden_size":64,"vocab_size":128,"num_hidden_layers":4,"full_attention_interval":4,"num_mtp_layers":1,'
    '"hc_count":4,"hc_lowrank":16,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,'
    '"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"num_attention_heads":4,"num_key_value_heads":2,'
    '"head_dim":16,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":16,"indexer_compress_ratio":2,'
    '"indexer_budget":8,"qsa_box_leaf_size":4,"max_resident_context":64,"num_logical_experts":16,'
    '"num_experts_per_tok":4,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,'
    '"option_c_large_slots":8,"option_c_small_slots":6,"option_c_num_small_layers":1,"mtp_physical_slots":6,'
    '"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":32,"ple_alignment":16,"split_ngram_parts":4,'
    '"ple_embed_dim":64,"ple_conv_kernel_size":4,"ple_conv_dilation":2,"ple_inject_layer":1,"hot_ple_rows":32,'
    '"vision_params":0,"workspace_bytes":16777216}'
)


def enforce_qwen4_admission_v80(
    mode: str = "infer",
    cfg: Qwen4OptionCConfigV80 | None = None,
    *,
    cap_bytes: int | None = None,
    dtype: torch.dtype | str = torch.bfloat16,
) -> dict[str, Any]:
    """Check Lean #60 hardware admission (dtype-aware) and raise ``RuntimeError`` when budget is exceeded."""
    adm = check_qwen4_admission_v80(mode, cfg, dtype=dtype)
    eff_cap = int(adm["limit_bytes"]) if cap_bytes is None else int(cap_bytes)
    if eff_cap <= 0:
        raise ValueError(f"cap_bytes must be positive, got {eff_cap}")
    req = int(adm["required_bytes"])
    ok = req <= eff_cap
    res = {**adm, "limit_bytes": eff_cap, "headroom_bytes": eff_cap - req, "admitted": ok}
    if not ok:
        raise RuntimeError(f"Qwen4 admission rejected for mode={mode!r}: required {req} B > limit {eff_cap} B")
    return res


def plan_hf_33shard_streaming_order_v80(
    index_path: str | Path,
    cfg: Qwen4OptionCConfigV80 | None = None,
    *,
    require_ple_metadata: bool = True,
    dtype: torch.dtype | str = torch.bfloat16,
) -> dict[str, Any]:
    """Plan Pass-0 33-shard streaming construction order for a HuggingFace Qwen4-35B-A3B checkpoint."""
    exp_ple = cfg.split_ngram_parts if (cfg is not None and require_ple_metadata) else None
    summary = summarize_qwen4_safetensors_index_v80(
        index_path, require_complete=require_ple_metadata, expected_ple_shards=exp_ple
    )
    if require_ple_metadata and int(summary["bucket_counts"].get("ple_table_shard", 0)) < 1:
        raise ValueError("Incomplete safetensors index: missing required PLE table shard(s)")
    adm_construct = check_qwen4_admission_v80("construct", cfg, dtype=dtype)
    adm_host = check_qwen4_admission_v80("host_ple", cfg, dtype=dtype)
    adm_infer = check_qwen4_admission_v80("infer", cfg, dtype=dtype)
    return {
        "metadata_plan_only": True,
        "index_summary": summary,
        "streaming_stages": [
            "pass0_verify_manifest_and_exclude_vision",
            "pass1_stage_lossless_bf16_ple_table_and_i64_addressing_to_host",
            "pass2_collect_calibration_coactivations_and_qsa_sensitivities",
            "pass3_solve_lagrange_dual_option_c_and_rule6_m61_head_budgets",
            "pass4_stream_layer_by_layer_merge_ridge_and_w8_pack",
        ],
        "admissions": {"construct": adm_construct, "host_ple": adm_host, "infer": adm_infer},
        "all_admitted": bool(adm_construct["admitted"] and adm_host["admitted"] and adm_infer["admitted"]),
    }


def build_mini_qwen4_config_v80() -> Qwen4OptionCConfigV80:
    """Build deterministic scaled-down Qwen4 Option C config preserving 3:1 GDN:QSA, 2:1 V:K & HC/PLE/MTP ratios."""
    return Qwen4OptionCConfigV80(**json.loads(_MINI_QWEN4_CFG_JSON))


@torch.no_grad()
def build_mini_qwen4_teacher_v80(
    cfg: Qwen4OptionCConfigV80 | None = None,
    *,
    seed: int = 202660,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> Qwen4OptionCModelV80:
    """Build deterministic synthetic Qwen4 BF16 teacher with clustered logical experts & heterogeneous QSA heads."""
    c = cfg or build_mini_qwen4_config_v80()
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    sieve = verify_ple_prime_sieve_v80(
        base=c.ngram_vocab_size_base,
        num_heads=c.num_ple_heads,
        alignment=c.ple_alignment,
        num_shards=c.split_ngram_parts,
    )
    primes = sieve["primes"]
    aligned_rows = int(sieve["aligned_rows"])
    shard_rows = int(sieve["shard_rows"])
    if shard_rows <= 0:
        aligned_rows = ((aligned_rows + c.split_ngram_parts - 1) // c.split_ngram_parts) * c.split_ngram_parts
        shard_rows = aligned_rows // c.split_ngram_parts
    offsets: list[int] = []
    acc = 0
    for p in primes:
        offsets.append(acc)
        acc += p
    mults = torch.tensor([1315423911 + 2654435761 * i for i in range(c.ngram_size)], dtype=torch.int64)
    ple_bufs = PLEAddressingBuffersV80(
        layer_multipliers=mults,
        ngram_heads_offsets=torch.tensor(offsets, dtype=torch.int64),
        ngram_heads_vocab_sizes=torch.tensor(primes, dtype=torch.int64),
        shard_rows=shard_rows,
        total_rows=aligned_rows,
        eos_token_id=c.vocab_size - 1,
        from_checkpoint=True,
    )
    backing = (torch.randn((aligned_rows, c.ple_head_dim), generator=gen, dtype=torch.float32) * 0.08).to(
        device="cpu", dtype=dtype
    )
    hot_ids = torch.arange(min(c.hot_ple_rows, aligned_rows), device=dev, dtype=torch.int64)
    ple_tbl = TieredLosslessPLETableV80(backing, hot_ids, hot_device=dev)

    model = Qwen4OptionCModelV80(
        c,
        slot_schedule=[c.num_logical_experts] * c.num_hidden_layers,
        mtp_slots=c.num_logical_experts,
        is_teacher=True,
        ple_table=ple_tbl,
        ple_buffers=ple_bufs,
        dtype=dtype,
    ).to(device=dev)

    scale = 1.0 / math.sqrt(float(c.hidden_size))
    for name, p in model.named_parameters():
        if "norm" in name:
            continue
        if name.endswith("A_log") or name.endswith("dt_bias"):
            p.zero_()
        elif name.endswith("gate_up_proj") or name.endswith("down_proj"):
            n_clusters = max(4, c.option_c_small_slots)
            e_log = int(p.shape[0])
            centers = torch.randn((n_clusters, *p.shape[1:]), generator=gen, dtype=torch.float32) * scale
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.08 * scale)
            idx_c = torch.arange(e_log, dtype=torch.long) % n_clusters
            p.copy_((centers.index_select(0, idx_c) + noise).to(device=dev, dtype=dtype))
        elif ".attn_block.v_proj.weight" in name:
            w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
            head_scales = (
                torch.linspace(0.25, 2.5, c.num_key_value_heads, dtype=torch.float32)
                .repeat_interleave(c.head_dim)
                .unsqueeze(1)
            )
            p.copy_((w * head_scales).to(device=dev, dtype=dtype))
        else:
            w = torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale
            p.copy_(w.to(device=dev, dtype=dtype))
    return model


@torch.no_grad()
def collect_streaming_calibration_v80(
    teacher: Qwen4OptionCModelV80,
    calib_ids: Tensor,
) -> dict[str, Any]:
    """Single-pass calibration collector for MoE coactivations, PLE hot-row frequencies & QSA sensitivities."""
    if calib_ids.ndim != 2 or int(calib_ids.shape[0]) == 0 or int(calib_ids.shape[1]) < 2:
        raise ValueError("calib_ids must be 2D [B, T] with B >= 1 and T >= 2")
    out = teacher(calib_ids, use_dyadic_box=False, return_traces=True)
    traces = out["layer_traces"]

    j_rows: list[Tensor] = []
    c_rows: list[Tensor] = []
    moe_traces: dict[int, dict[str, Tensor]] = {}
    for l_idx in range(teacher.cfg.num_hidden_layers):
        l_tr = traces[l_idx]
        moe_traces[l_idx] = {
            "x": l_tr["moe_input"].reshape(-1, teacher.cfg.hidden_size),
            "top_ids": l_tr["moe_top_ids"].reshape(-1, teacher.cfg.num_experts_per_tok),
            "top_mass": l_tr["moe_top_mass"].reshape(-1, teacher.cfg.num_experts_per_tok),
            "y": l_tr["moe_output"].reshape(-1, teacher.cfg.hidden_size),
        }
        if _is_qsa_layer_type_v80(teacher.cfg.layer_types[l_idx]):
            j_rows.append(l_tr["qsa_cache"]["head_j"].detach())
            c_rows.append(l_tr["qsa_cache"]["head_c"].detach())

    mtp_trace: dict[str, Tensor] | None = None
    if teacher.mtp_block is not None:
        m_st = teacher.draft_mtp(out["rails"][:, :-1, :, :], calib_ids[:, 1:], use_dyadic_box=False, return_trace=True)[
            "mtp_cache"
        ]
        mtp_trace = {
            "x": m_st["moe_input"].reshape(-1, teacher.cfg.hidden_size),
            "top_ids": m_st["moe_top_ids"].reshape(-1, teacher.cfg.num_experts_per_tok),
            "top_mass": m_st["moe_top_mass"].reshape(-1, teacher.cfg.num_experts_per_tok),
            "y": m_st["moe_output"].reshape(-1, teacher.cfg.hidden_size),
        }
        j_rows.append(m_st["qsa_cache"]["head_j"].detach())
        c_rows.append(m_st["qsa_cache"]["head_c"].detach())

    row_ids = out["ple_row_ids"]
    row_ids_flat = row_ids.reshape(-1).to(device="cpu", dtype=torch.int64)
    n_ple_rows = int(teacher.ple_table.backing_table.shape[0])
    counts = torch.bincount(row_ids_flat, minlength=n_ple_rows)
    n_hot = min(teacher.cfg.hot_ple_rows, n_ple_rows)
    hot_row_ids = torch.topk(counts, k=n_hot, largest=True, sorted=True).indices
    return {
        "teacher_logits": out["logits"].detach(),
        "teacher_hidden": out["hidden"].detach(),
        "moe_traces": moe_traces,
        "mtp_trace": mtp_trace,
        "qsa_j": torch.stack(j_rows, dim=0),
        "qsa_c": torch.stack(c_rows, dim=0),
        "ple_row_ids": row_ids.detach(),
        "hot_row_ids": hot_row_ids,
        "ple_row_counts": counts,
    }


@torch.no_grad()
def _copy_linear_or_w8_v80(dst_parent: nn.Module, attr: str, src_mod: nn.Module, *, quantize_w8: bool) -> None:
    if isinstance(src_mod, nn.Linear):
        if quantize_w8:
            setattr(dst_parent, attr, W8LinearV80.from_linear(src_mod))
        else:
            cast(nn.Linear, getattr(dst_parent, attr)).weight.copy_(src_mod.weight.detach())
    elif isinstance(src_mod, W8LinearV80):
        setattr(dst_parent, attr, copy.deepcopy(src_mod))
    else:
        raise TypeError(f"Unsupported linear source module for {attr}: {type(src_mod).__name__}")


@torch.no_grad()
def _copy_hc_v80(dst_hc: Qwen4TerminalHCMixerV80, src_hc: Qwen4TerminalHCMixerV80, *, quantize_w8: bool) -> None:
    dst_hc.norm_weight.copy_(src_hc.norm_weight.detach())
    _copy_linear_or_w8_v80(dst_hc, "mix_down", src_hc.mix_down, quantize_w8=quantize_w8)
    _copy_linear_or_w8_v80(dst_hc, "mix_up", src_hc.mix_up, quantize_w8=quantize_w8)
    dst_inj = getattr(dst_hc, "inject_proj", None)
    src_inj = getattr(src_hc, "inject_proj", None)
    if isinstance(dst_inj, nn.Linear) and isinstance(src_inj, nn.Linear):
        dst_inj.weight.copy_(src_inj.weight.detach())


@torch.no_grad()
def _copy_qsa_v80(
    dst_qsa: Qwen4QSASparseAttentionV80, src_qsa: Qwen4QSASparseAttentionV80, *, quantize_w8: bool
) -> None:
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _copy_linear_or_w8_v80(dst_qsa, attr, getattr(src_qsa, attr), quantize_w8=quantize_w8)
    dst_qsa.q_norm.copy_(src_qsa.q_norm.detach())
    dst_qsa.k_norm.copy_(src_qsa.k_norm.detach())
    dst_qsa.indexer.index_qk_proj.weight.copy_(src_qsa.indexer.index_qk_proj.weight.detach())
    dst_qsa.indexer.q_layernorm.copy_(src_qsa.indexer.q_layernorm.detach())
    dst_qsa.indexer.k_layernorm.copy_(src_qsa.indexer.k_layernorm.detach())


@torch.no_grad()
def _stream_merge_moe_block_v80(
    dst_moe: Logical256AliasedMoEV80,
    src_moe: Qwen4TeacherMoELayerV80,
    trace: dict[str, Tensor],
    *,
    num_physical: int,
    ridge_lambda: float,
    quantize_w8: bool,
) -> dict[str, Any]:
    dst_moe.router.weight.copy_(src_moe.router.weight.detach())
    dst_moe.shared_gate.weight.copy_(src_moe.shared_gate.weight.detach())
    dst_moe.shared_gate_up.weight.copy_(src_moe.shared_gate_up.weight.detach())
    dst_moe.shared_down.weight.copy_(src_moe.shared_down.weight.detach())

    merged = merge_logical_experts_coactivation_v80(
        src_moe.gate_up_proj.detach(),
        src_moe.down_proj.detach(),
        trace["x"],
        trace["top_ids"],
        trace["top_mass"],
        num_physical=num_physical,
        ridge_lambda=ridge_lambda,
        quantize_w8=quantize_w8,
    )
    if quantize_w8:
        gu_w8, gu_s = merged["gate_up_w8"], merged["gate_up_scales"]
        dn_w8, dn_s = merged["down_w8"], merged["down_scales"]
    else:
        gu_w8, gu_s = quantize_w8_per_row_v80(merged["physical_gate_up"])
        dn_w8, dn_s = quantize_w8_per_row_v80(merged["physical_down"])
    dst_moe.load_merged_experts(merged["alias_map"], gu_w8, gu_s, dn_w8, dn_s)

    x32 = trace["x"].to(torch.float32)
    n_tok, k_top = int(x32.shape[0]), int(trace["top_ids"].shape[1])
    gu_t, dn_t = src_moe.gate_up_proj.detach().to(torch.float32), src_moe.down_proj.detach().to(torch.float32)
    log_outs = torch.empty((n_tok, k_top, src_moe.d_model), device=x32.device, dtype=torch.float32)
    for k_i in range(k_top):
        e_i = trace["top_ids"][:, k_i]
        gi, ui = torch.einsum("nd,nfd->nf", x32, gu_t.index_select(0, e_i)).chunk(2, dim=-1)
        log_outs[:, k_i] = torch.einsum("nf,ndf->nd", F.silu(gi) * ui, dn_t.index_select(0, e_i))
    gu_p = dequantize_w8_per_row_v80(dst_moe.gate_up_w8, dst_moe.gate_up_scales, dtype=torch.float32)
    dn_p = dequantize_w8_per_row_v80(dst_moe.down_w8, dst_moe.down_scales, dtype=torch.float32)
    ga, ua = torch.einsum("nd,cfd->ncf", x32, gu_p).chunk(2, dim=-1)
    phys_outs = torch.einsum("ncf,cdf->ncd", F.silu(ga) * ua, dn_p)
    coact_cert = certify_coactivation_variance_v80(
        trace["top_ids"],
        trace["top_mass"],
        dst_moe.alias_map.to(torch.int64),
        log_outs,
        phys_outs,
        num_physical=num_physical,
    )
    margin_cert = certify_router_margin_stability_v80(
        src_moe.router(trace["x"]), dst_moe.router(trace["x"]), top_k=src_moe.top_k
    )
    return {
        "num_physical": num_physical,
        "rel_routed_l2_error": merged["rel_routed_l2_error"],
        "max_physical_active": merged["max_physical_active"],
        "coactivation_cert": coact_cert,
        "router_margin_cert": margin_cert,
    }


def _reconcile_ledger_for_slots_v80(cfg: Qwen4OptionCConfigV80, slot_schedule: list[int]) -> dict[str, Any]:
    """Reconcile reported Option C ledger strictly to the exact chosen physical slot schedule."""
    small_cnt = sum(1 for s in slot_schedule if s == cfg.option_c_small_slots)
    large_cnt = sum(1 for s in slot_schedule if s == cfg.option_c_large_slots)
    eff_cfg = (
        replace(cfg, option_c_num_small_layers=small_cnt) if (small_cnt + large_cnt == cfg.num_hidden_layers) else cfg
    )
    ledger = compute_qwen4_option_c_ledger_v80(eff_cfg)
    actual_total = sum(slot_schedule) + (cfg.mtp_physical_slots if cfg.num_mtp_layers > 0 else 0)
    ledger.update(actual_slot_schedule=list(slot_schedule), actual_total_slots=actual_total)
    ledger["slot_ledger_reconciled"] = int(ledger["option_c_slots"]) == actual_total
    return ledger


@torch.no_grad()
def build_option_c_student_streaming_v80(
    teacher: Qwen4OptionCModelV80,
    calib_ids: Tensor,
    *,
    quantize_w8: bool = True,
    ridge_lambda: float = 1.0e-2,
    decay_exponent_p: float = 1.5,
    min_head_budget: int = 1,
    total_qsa_budget: int | None = None,
    enforce_admission: bool = True,
    ple_eval_ids: Tensor | None = None,
) -> dict[str, Any]:
    """Stream-transpile Qwen4 BF16 teacher -> Option C student with Lagrange dual, W8 embed & Rule 6 #61 certs."""
    cfg = teacher.cfg
    dev = teacher.embed_device
    dt = teacher.exec_dtype

    adm_construct = (
        enforce_qwen4_admission_v80("construct", cfg, dtype=dt)
        if enforce_admission
        else check_qwen4_admission_v80("construct", cfg, dtype=dt)
    )
    adm_resident = (
        enforce_qwen4_admission_v80("infer", cfg, dtype=dt)
        if enforce_admission
        else check_qwen4_admission_v80("infer", cfg, dtype=dt)
    )

    gdn_fiber_cert = verify_gdn_two_to_one_fiber_v80(cfg.linear_num_key_heads, cfg.linear_num_value_heads)
    cal = collect_streaming_calibration_v80(teacher, calib_ids.to(device=dev))

    layer_curves: list[dict[int, float]] = []
    for l_idx in range(cfg.num_hidden_layers):
        t_layer = teacher.layers[l_idx]
        if not isinstance(t_layer, Qwen4DecoderLayerV80) or not isinstance(t_layer.moe_block, Qwen4TeacherMoELayerV80):
            raise TypeError("Expected Qwen4DecoderLayerV80 with Qwen4TeacherMoELayerV80 in teacher")
        tr = cal["moe_traces"][l_idx]
        curve: dict[int, float] = {}
        for cand_slots in sorted({cfg.option_c_small_slots, cfg.option_c_large_slots}):
            res_c = merge_logical_experts_coactivation_v80(
                t_layer.moe_block.gate_up_proj.detach(),
                t_layer.moe_block.down_proj.detach(),
                tr["x"],
                tr["top_ids"],
                tr["top_mass"],
                num_physical=cand_slots,
                ridge_lambda=ridge_lambda,
                quantize_w8=quantize_w8,
            )
            curve[cand_slots] = float(res_c["rel_routed_l2_error"]) ** 2
        layer_curves.append(curve)

    main_slot_budget = (
        cfg.option_c_num_small_layers * cfg.option_c_small_slots
        + (cfg.num_hidden_layers - cfg.option_c_num_small_layers) * cfg.option_c_large_slots
    )
    dual_alloc = solve_lagrange_dual_slot_allocation_v80(
        layer_curves, total_slot_budget=main_slot_budget, min_slots_per_layer=cfg.num_experts_per_tok, exact_budget=True
    )
    slot_schedule = [int(s) for s in dual_alloc["slot_allocation"]]
    reconciled_ledger = _reconcile_ledger_for_slots_v80(cfg, slot_schedule)

    n_qsa_tot = cfg.num_qsa_total_layers
    default_per_head = max(min_head_budget, cfg.indexer_budget // cfg.indexer_compress_ratio)
    eff_total_b = (
        total_qsa_budget if total_qsa_budget is not None else n_qsa_tot * cfg.num_attention_heads * default_per_head
    )
    max_hb = max(default_per_head * 2, min_head_budget + 1)
    hb_cal = calibrate_qsa_head_budget_schedule_v80(
        cal["qsa_j"],
        cal["qsa_c"],
        total_budget=eff_total_b,
        decay_exponent_p=decay_exponent_p,
        min_head_budget=min_head_budget,
        max_head_budget=min(eff_total_b, max_hb),
    )
    hb_valid = validate_head_budget_manifest_v80(
        hb_cal, num_qsa_layers=n_qsa_tot, num_heads=cfg.num_attention_heads, require_calibrated=True
    )

    # Keep PLE backing table in CPU host RAM and certify REAL cold-row misses on calibration/held-out traffic!
    ple_tbl = TieredLosslessPLETableV80(
        teacher.ple_table.backing_table.detach().to(device="cpu"), cal["hot_row_ids"], hot_device=dev
    )
    eval_ple_rows = (
        teacher(ple_eval_ids.to(device=dev), use_dyadic_box=False)["ple_row_ids"]
        if ple_eval_ids is not None
        else cal["ple_row_ids"]
    )
    ple_lu_chk = ple_tbl.lookup(eval_ple_rows)
    max_cold_tok = int(ple_lu_chk["cold_mask"].sum(dim=-1).amax().item())
    ple_prefetch_cert = certify_ple_j1_prefetch_v80(
        num_cold_rows=max_cold_tok,
        fixed_overhead_us=12.0,
        queue_width=8,
        wave_latency_us=15.0,
        layer0_exec_us=180.0,
        num_ple_heads=cfg.num_ple_heads,
    )
    ple_prefetch_cert["total_cold_accesses"] = int(ple_lu_chk["cold_mask"].sum().item())
    ple_prefetch_cert["max_cold_per_token"] = max_cold_tok

    student = Qwen4OptionCModelV80(
        cfg,
        slot_schedule=slot_schedule,
        mtp_slots=cfg.mtp_physical_slots,
        is_teacher=False,
        ple_table=ple_tbl,
        ple_buffers=teacher.ple_buffers,
        head_budget_schedule=hb_cal["head_budget_schedule_tensor"],
        max_head_budget=int(hb_valid["max_head_budget"]),
        budget_policy=hb_cal["budget_policy"],
        quantize_embed_w8=quantize_w8,
        dtype=dt,
    ).to(device=dev)
    if quantize_w8 and isinstance(teacher.embed_tokens, nn.Embedding):
        student.embed_tokens = W8EmbeddingV80.from_embedding(teacher.embed_tokens)
    elif isinstance(student.embed_tokens, nn.Embedding) and isinstance(teacher.embed_tokens, nn.Embedding):
        student.embed_tokens.weight.copy_(teacher.embed_tokens.weight.detach())
    _copy_linear_or_w8_v80(student, "lm_head", teacher.lm_head, quantize_w8=quantize_w8)
    _copy_hc_v80(student.terminal_hc, teacher.terminal_hc, quantize_w8=quantize_w8)

    layer_merge_certs: list[dict[str, Any]] = []
    for l_idx in range(cfg.num_hidden_layers):
        src_l = cast(Qwen4DecoderLayerV80, teacher.layers[l_idx])
        dst_l = cast(Qwen4DecoderLayerV80, student.layers[l_idx])
        if src_l.ple_inject is not None and dst_l.ple_inject is not None:
            dst_l.ple_inject.load_state_dict(src_l.ple_inject.state_dict())
        _copy_hc_v80(dst_l.attn_hc, src_l.attn_hc, quantize_w8=quantize_w8)
        _copy_hc_v80(dst_l.moe_hc, src_l.moe_hc, quantize_w8=quantize_w8)
        if cfg.layer_types[l_idx] == "linear_attention":
            dst_l.attn_block.load_state_dict(src_l.attn_block.state_dict())
        else:
            _copy_qsa_v80(
                cast(Qwen4QSASparseAttentionV80, dst_l.attn_block),
                cast(Qwen4QSASparseAttentionV80, src_l.attn_block),
                quantize_w8=quantize_w8,
            )
        cert = _stream_merge_moe_block_v80(
            cast(Logical256AliasedMoEV80, dst_l.moe_block),
            cast(Qwen4TeacherMoELayerV80, src_l.moe_block),
            cal["moe_traces"][l_idx],
            num_physical=slot_schedule[l_idx],
            ridge_lambda=ridge_lambda,
            quantize_w8=quantize_w8,
        )
        cert["layer_idx"] = l_idx
        layer_merge_certs.append(cert)

    mtp_merge_cert: dict[str, Any] | None = None
    if isinstance(teacher.mtp_block, Qwen4MTPDraftBlockV80) and isinstance(student.mtp_block, Qwen4MTPDraftBlockV80):
        src_m, dst_m = teacher.mtp_block, student.mtp_block
        dst_m.enorm_w.copy_(src_m.enorm_w.detach())
        dst_m.hnorm_w.copy_(src_m.hnorm_w.detach())
        for attr in ("eh_proj_e", "eh_proj_h"):
            _copy_linear_or_w8_v80(dst_m, attr, getattr(src_m, attr), quantize_w8=quantize_w8)
        for attr in ("attn_hc", "moe_hc", "terminal_hc"):
            _copy_hc_v80(getattr(dst_m, attr), getattr(src_m, attr), quantize_w8=quantize_w8)
        _copy_qsa_v80(dst_m.attn_block, src_m.attn_block, quantize_w8=quantize_w8)
        mtp_merge_cert = _stream_merge_moe_block_v80(
            cast(Logical256AliasedMoEV80, dst_m.moe_block),
            cast(Qwen4TeacherMoELayerV80, src_m.moe_block),
            cal["mtp_trace"],
            num_physical=cfg.mtp_physical_slots,
            ridge_lambda=ridge_lambda,
            quantize_w8=quantize_w8,
        )

    st_out = student(calib_ids.to(device=dev), use_dyadic_box=True, return_logits=False)
    kl_t, agree = compute_chunked_kl_and_agree_v80(
        cal["teacher_hidden"], st_out["hidden"], teacher.lm_head, student.lm_head
    )
    kl_val = float(kl_t.item())
    return {
        "student": student,
        "ledger": reconciled_ledger,
        "admissions": {"construct": adm_construct, "infer": adm_resident},
        "gdn_fiber_cert": gdn_fiber_cert,
        "slot_allocation": dual_alloc,
        "head_budget_manifest": {k: v for k, v in hb_cal.items() if k != "head_budget_schedule_tensor"},
        "head_budget_validation": hb_valid,
        "ple_prefetch_cert": ple_prefetch_cert,
        "layer_merge_certs": layer_merge_certs,
        "mtp_merge_cert": mtp_merge_cert,
        "post_build_kl": kl_val,
        "post_build_greedy_agreement": agree,
        "ok": bool(
            gdn_fiber_cert["exact_two_to_one"]
            and dual_alloc["dual_certified"]
            and reconciled_ledger["slot_ledger_reconciled"]
            and hb_valid["production_certified"]
            and ple_prefetch_cert["cold_rows_bounded"]
            and ple_prefetch_cert["fits"]
            and ple_prefetch_cert["cap_equivalent"]
            and math.isfinite(kl_val)
            and torch.isfinite(st_out["hidden"]).all().item()
        ),
    }
