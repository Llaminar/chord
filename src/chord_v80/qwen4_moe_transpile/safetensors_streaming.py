# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Single-layer streaming Qwen4-35B-A3B -> 12B Option C transpiler over sharded .safetensors."""

from __future__ import annotations

import functools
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
    W8EmbeddingV80,
    compute_chunked_kl_and_agree_v80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import (
    Qwen4OptionCConfigV80,
    compute_qwen4_option_c_ledger_v80,
    summarize_qwen4_safetensors_index_v80,
    validate_head_budget_manifest_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    Qwen4TerminalHCMixerV80,
    verify_gdn_two_to_one_fiber_v80,
)
from chord_v80.qwen4_moe_transpile.margin_weighted_transpile import (
    DEFAULT_GAMMA_FLOOR_M70_V80,
    DEFAULT_MARGIN_HINGE_ALPHA_M70_V80,
    compute_chunked_teacher_margin_weights_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import (
    quantize_w8_per_row_v80,
    solve_lagrange_dual_slot_allocation_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import calibrate_qsa_head_budget_schedule_v80
from chord_v80.qwen4_moe_transpile.safetensors_io import (
    SafetensorsShardReaderV80,
    _assign_linear_or_w8_v80,
    _detect_mtp_prefix_v80,
    _load_hc_from_reader_v80,
    _load_ple_from_reader_v80,
    _load_single_teacher_layer_v80,
    _resolve_lm_head_key_v80,
    _resolve_text_prefix_v80,
    read_safetensors_header_v80,
    write_safetensors_file_v80,
)
from chord_v80.qwen4_moe_transpile.safetensors_layer_ops import (
    _stream_build_mtp_v80,
    _stream_build_single_layer_v80,
    _stream_calib_mtp_v80,
    _stream_calib_single_layer_v80,
)
from chord_v80.qwen4_moe_transpile.selective_o6_healing import run_selective_o6_healing_v80
from chord_v80.qwen4_moe_transpile.streaming_builder import enforce_qwen4_admission_v80
from chord_v80.qwen4_moe_transpile.tiered_ple import (
    TieredLosslessPLETableV80,
    certify_ple_j1_prefetch_v80,
    compute_ple_ngram_row_ids_v80,
)

__all__ = [
    "SafetensorsShardReaderV80",
    "read_safetensors_header_v80",
    "stream_transpile_hf_safetensors_v80",
    "write_safetensors_file_v80",
]


@torch.no_grad()
def stream_transpile_hf_safetensors_v80(
    checkpoint_dir: str | Path,
    calib_ids: Tensor,
    *,
    cfg: Qwen4OptionCConfigV80 | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    ridge_lambda: float = 1.0e-2,
    decay_exponent_p: float = 1.5,
    min_head_budget: int = 1,
    total_qsa_budget: int | None = None,
    quantize_w8: bool = True,
    enforce_admission: bool = True,
    require_complete_index: bool = True,
    require_mtp: bool = False,
    ple_eval_ids: Tensor | None = None,
    heal_ids: Tensor | None = None,
    eval_ids: Tensor | None = None,
    heal_steps: int = 0,
    heal_lr: float = 3.0e-5,
    heal_adapter_rank: int = 8,
    heal_num_adapted_slots: int = 8,
    heal_micro_batch_size: int | None = 4,
    heal_eval_interval: int = 1,
    cascade_pass4: bool = True,
    absorb_shared_residual: bool = True,
    use_margin_weighted_gram: bool = False,
    use_margin_weighted_kl: bool = False,
    margin_gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    margin_hinge_alpha: float = DEFAULT_MARGIN_HINGE_ALPHA_M70_V80,
) -> dict[str, Any]:
    """Stream-transpile an HF sharded ``.safetensors`` Qwen4 checkpoint ONE layer at a time (never 71.8 GB teacher)."""
    ckpt_dir = Path(checkpoint_dir)
    cfg_path = ckpt_dir / "config.json"
    if cfg is None:
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing HuggingFace config.json in {ckpt_dir}")
        cfg = Qwen4OptionCConfigV80.from_hf_config_json(cfg_path)
    for nm, tens in (("calib_ids", calib_ids), ("heal_ids", heal_ids), ("eval_ids", eval_ids)):
        if tens is not None and (tens.ndim != 2 or int(tens.shape[0]) == 0 or int(tens.shape[1]) < 2):
            raise ValueError(f"{nm} must be 2D [B, T] with B >= 1 and T >= 2")
    if heal_steps < 0:
        raise ValueError(f"heal_steps must be non-negative, got {heal_steps}")

    reader = SafetensorsShardReaderV80(ckpt_dir)
    if reader.index_path.is_file():
        has_sharded_ple = any(".ngram_embedding.shard_" in k for k in reader.weight_map)
        exp_ple = cfg.split_ngram_parts if (has_sharded_ple and cfg.split_ngram_parts > 1) else None
        idx_summary = summarize_qwen4_safetensors_index_v80(
            reader.index_path, require_complete=require_complete_index, expected_ple_shards=exp_ple
        )
    else:
        idx_summary = {"num_tensors": len(reader.weight_map), "num_shards": 1, "is_complete": True}

    dev = torch.device(device)
    gdn_cert = verify_gdn_two_to_one_fiber_v80(cfg.linear_num_key_heads, cfg.linear_num_value_heads)
    if enforce_admission:
        for mode in ("construct", "host_ple", "infer"):
            enforce_qwen4_admission_v80(mode, cfg, dtype=dtype)

    text_pfx = _resolve_text_prefix_v80(reader)
    lm_head_key = _resolve_lm_head_key_v80(reader, text_pfx)
    mtp_pfx, mtp_tensor_names = _detect_mtp_prefix_v80(reader)
    has_mtp = mtp_pfx is not None and cfg.num_mtp_layers > 0
    if require_mtp and not has_mtp:
        raise ValueError("Checkpoint missing required MTP tensors for require_mtp=True")
    eff_cfg = cfg if has_mtp else replace(cfg, num_mtp_layers=0)

    # Pass 1: Stage BF16 PLE directly into ONE pre-allocated CPU buffer (0 B GPU VRAM until post-Pass 4 / O6!).
    ple_backing_cpu, ple_bufs = _load_ple_from_reader_v80(eff_cfg, reader)
    c_ids_cpu = calib_ids.to(device="cpu", dtype=torch.int64)
    c_ids = c_ids_cpu.to(device=dev)
    eos_id = int(ple_bufs.eos_token_id) if ple_bufs.eos_token_id is not None else 0
    hist_len = max(0, eff_cfg.ngram_size - 1)

    def _ple_rows_cpu(ids_cpu: Tensor) -> Tensor:
        p_h = torch.full((int(ids_cpu.shape[0]), hist_len), eos_id, device="cpu", dtype=torch.int64)
        return compute_ple_ngram_row_ids_v80(torch.cat([p_h, ids_cpu], dim=1), ple_bufs, pad_token_id=eos_id)[
            "row_ids"
        ][:, -int(ids_cpu.shape[1]) :, :]

    def _gather_ple(rows_cpu: Tensor) -> Tensor:
        return (
            ple_backing_cpu.index_select(0, rows_cpu.reshape(-1))
            .reshape(int(rows_cpu.shape[0]), int(rows_cpu.shape[1]), eff_cfg.ple_embed_dim)
            .to(device=dev, dtype=dtype)
        )

    ple_row_ids_cpu = _ple_rows_cpu(c_ids_cpu)
    n_ple_rows = int(ple_backing_cpu.shape[0])
    counts = torch.bincount(ple_row_ids_cpu.reshape(-1), minlength=n_ple_rows)
    n_hot = min(eff_cfg.hot_ple_rows, n_ple_rows)
    hot_row_ids_cpu = torch.argsort(counts, descending=True, stable=True)[:n_hot].to(dtype=torch.int64)
    ple_embed = _gather_ple(ple_row_ids_cpu)
    extra_ids_dev: dict[str, Tensor] = {}
    extra_ple: dict[str, Tensor] = {}
    ev_r = ple_row_ids_cpu
    for tag, src_ids in (("heal", heal_ids), ("eval", eval_ids)):
        if src_ids is not None:
            scpu = src_ids.to(device="cpu", dtype=torch.int64)
            srows = _ple_rows_cpu(scpu)
            extra_ids_dev[tag] = scpu.to(device=dev)
            extra_ple[tag] = _gather_ple(srows)
            if tag == "eval":
                ev_r = srows
    h_ids = extra_ids_dev.get("heal", c_ids)
    e_ids = extra_ids_dev.get("eval", c_ids)
    is_hot_row = torch.zeros((n_ple_rows,), dtype=torch.bool, device="cpu")
    is_hot_row.index_fill_(0, hot_row_ids_cpu, True)
    eval_rows = _ple_rows_cpu(ple_eval_ids.to(device="cpu", dtype=torch.int64)) if ple_eval_ids is not None else ev_r
    eval_cold_mask = ~is_hot_row.index_select(0, eval_rows.reshape(-1)).reshape(eval_rows.shape)
    del is_hot_row
    max_cold_tok = int(eval_cold_mask.sum(dim=-1).amax().item())
    ple_prefetch_cert = certify_ple_j1_prefetch_v80(
        num_cold_rows=max_cold_tok,
        fixed_overhead_us=12.0,
        queue_width=8,
        wave_latency_us=15.0,
        layer0_exec_us=180.0,
        num_ple_heads=eff_cfg.num_ple_heads,
    )
    ple_prefetch_cert.update(total_cold_accesses=int(eval_cold_mask.sum().item()), max_cold_per_token=max_cold_tok)
    ple_tbl_cpu = TieredLosslessPLETableV80(
        ple_backing_cpu, torch.empty((0,), dtype=torch.int64, device="cpu"), hot_device="cpu"
    )

    # Pass 2: Stream strictly ONE teacher layer at a time (free emb_w immediately; zero lm_w/t_logits retained!).
    emb_w = reader.load_tensor(f"{text_pfx}.embed_tokens.weight", device=dev).to(dtype)
    tok_emb = F.embedding(c_ids, emb_w).detach()
    extra_rails = {
        k: F.embedding(v, emb_w).detach().unsqueeze(2).expand(-1, -1, eff_cfg.hc_count, -1).clone()
        for k, v in extra_ids_dev.items()
    }
    del emb_w
    rails = tok_emb.unsqueeze(2).expand(-1, -1, eff_cfg.hc_count, -1).clone()
    layer_curves, moe_traces, j_rows, c_rows = [], {}, [], []

    io_kw: dict[str, Any] = {
        "device": dev,
        "dtype": dtype,
        "ridge_lambda": ridge_lambda,
        "load_layer_fn": _load_single_teacher_layer_v80,
    }
    for l_idx in range(eff_cfg.num_hidden_layers):
        is_ple_l = l_idx == eff_cfg.ple_inject_layer
        rails, extra_rails, tr, curve, qsa_jc = _stream_calib_single_layer_v80(
            eff_cfg,
            l_idx,
            reader,
            rails,
            ple_embed if is_ple_l else None,
            extra_rails=extra_rails,
            extra_ple=extra_ple if is_ple_l else None,
            text_pfx=text_pfx,
            quantize_w8=quantize_w8,
            keep_trace=not cascade_pass4,
            **io_kw,
        )
        if tr is not None:
            moe_traces[l_idx] = tr
        layer_curves.append(curve)
        if qsa_jc is not None:
            j_rows.append(qsa_jc[0])
            c_rows.append(qsa_jc[1])
    del extra_ple
    if not cascade_pass4:
        del ple_embed
        ple_embed = None

    # Compute compact teacher reference hidden using 8.4 MB terminal HC (zero full logits or student copy!).
    with torch.device(dev):
        t_term_hc = Qwen4TerminalHCMixerV80(eff_cfg, dtype=dtype)
    _load_hc_from_reader_v80(t_term_hc, reader, f"{text_pfx}.hyper_connection_mixer", dev, dtype)
    t_hidden = t_term_hc(rails).detach()
    t_heal_hidden = t_term_hc(extra_rails["heal"]).detach() if "heal" in extra_rails else t_hidden
    t_eval_hidden = t_term_hc(extra_rails["eval"]).detach() if "eval" in extra_rails else t_hidden
    del t_term_hc, extra_rails

    calib_tok_weights: Tensor | None = None
    if use_margin_weighted_gram:
        lm_w_tmp = reader.load_tensor(lm_head_key, device=dev).to(dtype)
        calib_tok_weights, _ = compute_chunked_teacher_margin_weights_v80(
            t_hidden, functools.partial(F.linear, weight=lm_w_tmp), gamma_floor=float(margin_gamma_floor)
        )
        del lm_w_tmp

    n_qsa_main = len(j_rows)
    mtp_tr: dict[str, Tensor] | None = None
    if has_mtp and mtp_pfx is not None:
        mtp_tr, j_m, c_m = _stream_calib_mtp_v80(
            eff_cfg, reader, rails[:8, :-1, :, :], tok_emb[:8, 1:, :], mtp_pfx=mtp_pfx, device=dev, dtype=dtype
        )
        j_rows.append(j_m)
        c_rows.append(c_m)
    del rails, tok_emb

    # Pass 3: Solve exact Option C slot schedule + Rule 6 #61 per-head budgets.
    main_budget = (
        eff_cfg.option_c_num_small_layers * eff_cfg.option_c_small_slots
        + (eff_cfg.num_hidden_layers - eff_cfg.option_c_num_small_layers) * eff_cfg.option_c_large_slots
    )
    dual_alloc = solve_lagrange_dual_slot_allocation_v80(
        layer_curves, total_slot_budget=main_budget, min_slots_per_layer=eff_cfg.num_experts_per_tok, exact_budget=True
    )
    slot_schedule = [int(s) for s in dual_alloc["slot_allocation"]]
    n_qsa_tot = len(j_rows)
    default_ph = max(min_head_budget, eff_cfg.indexer_budget // eff_cfg.indexer_compress_ratio)
    eff_tb = total_qsa_budget if total_qsa_budget is not None else n_qsa_tot * eff_cfg.num_attention_heads * default_ph
    hb_cal = calibrate_qsa_head_budget_schedule_v80(
        torch.stack(j_rows, dim=0),
        torch.stack(c_rows, dim=0),
        total_budget=eff_tb,
        decay_exponent_p=decay_exponent_p,
        min_head_budget=min_head_budget,
        max_head_budget=min(eff_tb, max(default_ph * 2, min_head_budget + 1)),
    )
    hb_valid = validate_head_budget_manifest_v80(
        hb_cal, num_qsa_layers=n_qsa_tot, num_heads=eff_cfg.num_attention_heads, require_calibrated=True
    )

    # Pass 4: Construct student DIRECTLY on device=dev (zero CPU student spike; GPU PLE deferred until post-Pass 4!).
    student = Qwen4OptionCModelV80(
        eff_cfg,
        slot_schedule=slot_schedule,
        mtp_slots=eff_cfg.mtp_physical_slots,
        is_teacher=False,
        ple_table=ple_tbl_cpu,
        ple_buffers=ple_bufs,
        head_budget_schedule=hb_cal["head_budget_schedule_tensor"].to(device=dev),
        max_head_budget=int(hb_valid["max_head_budget"]),
        budget_policy=hb_cal["budget_policy"],
        quantize_embed_w8=quantize_w8,
        device=dev,
        dtype=dtype,
    )
    emb_w = reader.load_tensor(f"{text_pfx}.embed_tokens.weight", device=dev).to(dtype)
    if isinstance(student.embed_tokens, W8EmbeddingV80):
        c_e, s_e = quantize_w8_per_row_v80(emb_w)
        student.embed_tokens.weight_w8.copy_(c_e)
        student.embed_tokens.weight_scales.copy_(s_e)
    else:
        cast(nn.Embedding, student.embed_tokens).weight.copy_(emb_w)
    del emb_w

    _load_hc_from_reader_v80(student.terminal_hc, reader, f"{text_pfx}.hyper_connection_mixer", dev, dtype)

    s_rails: Tensor | None = (
        student.embed_tokens(c_ids).detach().unsqueeze(2).expand(-1, -1, eff_cfg.hc_count, -1).clone()
        if cascade_pass4
        else None
    )
    layer_merge_certs: list[dict[str, Any]] = []
    for l_idx in range(eff_cfg.num_hidden_layers):
        cert, s_rails = _stream_build_single_layer_v80(
            eff_cfg,
            l_idx,
            cast(Qwen4DecoderLayerV80, student.layers[l_idx]),
            reader,
            moe_traces.get(l_idx),
            s_rails=s_rails,
            ple_embed=ple_embed if l_idx == eff_cfg.ple_inject_layer else None,
            num_physical=slot_schedule[l_idx],
            text_pfx=text_pfx,
            absorb_shared_residual=absorb_shared_residual,
            token_weights=calib_tok_weights,
            **io_kw,
        )
        layer_merge_certs.append(cert)
        if l_idx == eff_cfg.ple_inject_layer:
            ple_embed = None
    del s_rails, ple_embed

    mtp_merge_cert: dict[str, Any] | None = None
    if has_mtp and mtp_pfx is not None and mtp_tr is not None and isinstance(student.mtp_block, Qwen4MTPDraftBlockV80):
        mtp_merge_cert = _stream_build_mtp_v80(
            eff_cfg,
            student.mtp_block,
            reader,
            mtp_tr,
            mtp_pfx=mtp_pfx,
            device=dev,
            dtype=dtype,
            ridge_lambda=ridge_lambda,
        )

    moe_traces.clear()
    mtp_tr = None
    lm_w = reader.load_tensor(lm_head_key, device=dev).to(dtype)
    _assign_linear_or_w8_v80(student.lm_head, lm_w, lm_head_key)
    t_lm_head = functools.partial(F.linear, weight=lm_w)

    # Evaluate & run optional O6 healing BEFORE staging 4.935 GB GPU hot-PLE (+4.935 GB headroom on 24GB L4!).
    st_out = student(e_ids, use_dyadic_box=True, return_logits=False)
    kl_t, agree = compute_chunked_kl_and_agree_v80(t_eval_hidden, st_out["hidden"], t_lm_head, student.lm_head)
    kl_val = float(kl_t.item())
    fin_ok = bool(torch.isfinite(st_out["hidden"]).all().item())
    del st_out

    o6_heal: dict[str, Any] | None = None
    if heal_steps > 0:
        with torch.enable_grad():
            o6_heal = run_selective_o6_healing_v80(
                student,
                None,
                h_ids,
                e_ids,
                steps=int(heal_steps),
                lr=float(heal_lr),
                rollback_safe=True,
                attach_down_adapters=True,
                adapter_rank=int(heal_adapter_rank),
                num_adapted_slots=int(heal_num_adapted_slots),
                enforce_admission=enforce_admission,
                teacher_train_hidden=t_heal_hidden,
                teacher_eval_hidden=t_eval_hidden,
                teacher_lm_head=t_lm_head,
                snapshot_on_cpu=(dev.type == "cuda"),
                fp32_master=True,
                lr_schedule="cosine",
                micro_batch_size=heal_micro_batch_size,
                eval_interval=int(heal_eval_interval),
                use_margin_weighted_kl=bool(use_margin_weighted_kl),
                gamma_floor=float(margin_gamma_floor),
                margin_hinge_alpha=float(margin_hinge_alpha),
            )
    del lm_w, t_lm_head, t_hidden, t_heal_hidden, t_eval_hidden
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Deferred GPU hot-PLE staging runs ONLY AFTER freeing teacher layers, lm_w & O6 optimizer!
    student.ple_table = TieredLosslessPLETableV80(ple_backing_cpu, hot_row_ids_cpu.to(device=dev), hot_device=dev)
    mtp_consumed = sum(1 for n in mtp_tensor_names if n in reader.consumed_tensors)
    ok_all = bool(
        gdn_cert["exact_two_to_one"]
        and dual_alloc["dual_certified"]
        and hb_valid["production_certified"]
        and ple_prefetch_cert["fits"]
        and (not has_mtp or (mtp_merge_cert is not None and mtp_consumed == len(mtp_tensor_names)))
        and math.isfinite(kl_val)
        and fin_ok
        and (o6_heal is None or bool(o6_heal["ok"]))
    )
    return {
        "student": student,
        "index_summary": idx_summary,
        "ledger": compute_qwen4_option_c_ledger_v80(eff_cfg),
        "gdn_fiber_cert": gdn_cert,
        "slot_allocation": dual_alloc,
        "head_budget_manifest": {k: v for k, v in hb_cal.items() if k != "head_budget_schedule_tensor"},
        "head_budget_validation": hb_valid,
        "ple_prefetch_cert": ple_prefetch_cert,
        "layer_merge_certs": layer_merge_certs,
        "shared_absorbed_layers": sum(1 for c in layer_merge_certs if c.get("shared_residual_absorbed")),
        "cascade_pass4": bool(cascade_pass4),
        "mtp_transpiled": bool(has_mtp and mtp_merge_cert is not None),
        "mtp_tensors_supplied": len(mtp_tensor_names),
        "mtp_tensors_consumed": mtp_consumed,
        "mtp_merge_cert": mtp_merge_cert,
        "num_qsa_main_streamed": n_qsa_main,
        "post_build_kl": kl_val,
        "post_build_greedy_agreement": agree,
        "use_margin_weighted_gram": bool(use_margin_weighted_gram),
        "use_margin_weighted_kl": bool(use_margin_weighted_kl),
        "selective_o6_healing": o6_heal,
        "ok": ok_all,
    }
