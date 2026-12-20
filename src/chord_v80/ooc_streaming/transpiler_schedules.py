# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""1-pass and 2-pass out-of-core schedule loops for ``StreamingOOCTranspilerV80``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.ooc_streaming.config import (
    CheckpointSemanticsV80,
    OOCTranspileConfigV80,
    _ActivationSpillStoreV80,
)
from chord_v80.ooc_streaming.kernels import _rms_norm_device_v80, solve_global_ffn_dp_device_v80
from chord_v80.ooc_streaming.layer_ops import _compute_obs_distortion_curve_from_salience_v80
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.safetensors_writer import StreamingSafetensorsWriterV80
from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80
from chord_v80.ooc_streaming.transpiler_helpers import (
    run_layer_mixer_gpu_v80,
    run_student_mixer_from_loaded_v80,
    stream_1pass_passthrough_ffn_v80,
    stream_dense_ffn_pass1_obs_v80,
    stream_embed_lookup_v80,
    stream_moe_pass1_gpu_v80,
    stream_tensor_to_gpu_v80,
)
from chord_v80.ooc_streaming.transpiler_ops import (
    build_output_specs_v80,
    compile_dense_ffn_commit_layer_v80,
    stream_moe_and_compress_layer_v80,
    write_tensor_chunked_via_streamer_v80,
)
from chord_v80.ooc_streaming.vocab_kernels import estimate_diagonal_fisher_jvp_device_v80


def run_1pass_schedule_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    spill_store: _ActivationSpillStoreV80 | None,
    *,
    clean_input_ids: Tensor,
    doc_dev: Tensor | None,
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    cfg: OOCTranspileConfigV80,
    tensor_names: set[str],
    chosen_widths: list[int],
    has_lm_head: bool,
    v_head_eff: int,
    r_eff_vocab: int,
    c_v: int,
    f_tile: int,
    e_tile: int,
    microbatch_m: int,
    compute_dtype: torch.dtype,
    device: torch.device,
    obs_all_ok_t: Tensor,
) -> dict[str, Any]:
    """Execute the single-pass exact ``1x`` physical-read OOC schedule."""
    bsz, seq_len = clean_input_ids.shape
    n_cal = bsz * seq_len
    is_moe = prof.num_experts > 0
    act_frame_b = n_cal * prof.hidden_dim * compute_dtype.itemsize
    layer_eff_ridge_commit: list[Tensor] = []

    writer.prepare_planned_shards(
        build_output_specs_v80(
            prof,
            tensor_names,
            chosen_widths,
            compute_dtype=compute_dtype,
            has_lm_head=has_lm_head,
            v_head_eff=v_head_eff,
            r_eff_vocab=r_eff_vocab,
        )
    )
    flat_ids = clean_input_ids.reshape(-1).to(device=device, dtype=torch.long)
    h_emb_flat = torch.zeros((n_cal, prof.hidden_dim), dtype=compute_dtype, device=device)
    byte_off = 0
    for slot_step, r0 in enumerate(range(0, prof.vocab_size, c_v)):
        nr = min(c_v, prof.vocab_size - r0)
        hb = streamer.acquire_host_in_slot(slot_step)
        h_tile = reader.read_slice_2d_into_buffer("model.embed_tokens.weight", r0, nr, 0, prof.hidden_dim, hb)
        with streamer.use_input_slot(slot_step, h_tile) as g_tile_v:
            g_tile = g_tile_v.to(compute_dtype)
            in_rng = (flat_ids >= r0) & (flat_ids < r0 + nr)
            local_idx = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
            gathered = g_tile.index_select(0, local_idx)
            h_emb_flat = h_emb_flat + torch.where(in_rng.unsqueeze(-1), gathered, torch.zeros_like(gathered))
            tile_bytes = g_tile.numel() * g_tile.element_size()
            cur_off = byte_off
            streamer.enqueue_output_write(
                slot_step,
                g_tile,
                lambda hb_out, nb, _off=cur_off: writer.write_tensor_bytes_from_staging(
                    "model.embed_tokens.weight", hb_out, nb, byte_offset_in_tensor=_off, prevalidated_finite=True
                ),
            )
        byte_off += tile_bytes
    streamer.drain_outputs()
    h_tea = h_emb_flat.view(bsz, seq_len, prof.hidden_dim)
    h_stu = h_tea.clone()
    streamer.record_live_bytes(2 * act_frame_b, reader.cache.used_bytes)

    for l_i in range(prof.num_layers):
        if spill_store is not None:
            spill_store.spill(f"1p_in_{l_i}", h_stu, streamer.host_out[0], microbatch_rows=microbatch_m)
            h_stu = spill_store.reload(f"1p_in_{l_i}", device, streamer.host_in[0], microbatch_rows=microbatch_m)
        h_mid_t, mixer_t = run_layer_mixer_gpu_v80(
            reader,
            streamer,
            l_i,
            h_tea,
            prof,
            sem,
            compute_dtype,
            microbatch_m,
            doc_dev,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
        )
        pfx = f"model.layers.{l_i}"
        h_mid_s = (
            h_mid_t.clone()
            if l_i == 0
            else run_student_mixer_from_loaded_v80(
                streamer,
                l_i,
                h_stu,
                mixer_t,
                prof,
                sem,
                microbatch_m,
                doc_dev,
                q_chunk=cfg.q_chunk,
                k_chunk=cfg.k_chunk,
            )
        )
        for mname, mt in mixer_t.items():
            write_tensor_chunked_via_streamer_v80(streamer, writer, mname, mt)
        post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
        x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        x_mlp_s = _rms_norm_device_v80(h_mid_s, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)

        if is_moe:
            y_moe_t, y_moe_s, moe_ok = stream_moe_and_compress_layer_v80(
                reader,
                streamer,
                writer,
                layer_idx=l_i,
                x_t=x_mlp_t,
                x_s=x_mlp_s,
                ew=chosen_widths[l_i],
                e_tile=e_tile,
                prof=prof,
                ridge_mu=cfg.ridge_mu,
                compute_dtype=compute_dtype,
                device=device,
                f_diag=None,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            obs_all_ok_t = obs_all_ok_t & moe_ok
            h_tea = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + y_moe_s.view(bsz, seq_len, prof.hidden_dim)
        elif chosen_widths[l_i] == prof.ffn_dim and cfg.ffn_keep_ratio == 1.0:
            y_pt_t, y_pt_s = stream_1pass_passthrough_ffn_v80(
                reader,
                streamer,
                writer,
                pfx=pfx,
                x_mlp_t=x_mlp_t,
                x_mlp_s=x_mlp_s,
                prof=prof,
                f_tile=f_tile,
                compute_dtype=compute_dtype,
                device=device,
            )
            h_tea = h_mid_t + y_pt_t.view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + y_pt_s.view(bsz, seq_len, prof.hidden_dim)
        else:
            y_tea_m, y_stu_m, l_ok, mu_eff_c = compile_dense_ffn_commit_layer_v80(
                reader,
                streamer,
                writer,
                layer_idx=l_i,
                h_mid_t=h_mid_t,
                h_mid_s=h_mid_s,
                x_t=x_mlp_t,
                x_s=x_mlp_s,
                fw=chosen_widths[l_i],
                f_tile=f_tile,
                prof=prof,
                ridge_mu=cfg.ridge_mu,
                compute_dtype=compute_dtype,
                device=device,
                f_diag=None,
                coupled_target=False,
                base_live_gpu=2 * act_frame_b,
                base_live_host=0,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            layer_eff_ridge_commit.append(mu_eff_c)
            obs_all_ok_t = obs_all_ok_t & l_ok
            h_tea = h_mid_t + y_tea_m.view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + y_stu_m.view(bsz, seq_len, prof.hidden_dim)

    norm_w = stream_tensor_to_gpu_v80(reader, streamer, "model.norm.weight", 0, compute_dtype)
    h_tea_final = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
    h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)
    return {
        "norm_w": norm_w,
        "h_tea_final": h_tea_final,
        "h_stu_pre": h_stu_pre,
        "chosen_widths": chosen_widths,
        "min_dist_t": torch.zeros((), dtype=torch.float64, device=device),
        "dp_ok_t": torch.ones((), dtype=torch.bool, device=device),
        "obs_all_ok_t": obs_all_ok_t,
        "layer_eff_ridge_p1": [],
        "layer_eff_ridge_commit": layer_eff_ridge_commit,
    }


def run_2pass_schedule_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    spill_store: _ActivationSpillStoreV80 | None,
    iter_lm_head_tiles: Callable[..., Iterator[tuple[int, int, Tensor]]],
    *,
    clean_input_ids: Tensor,
    doc_dev: Tensor | None,
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    cfg: OOCTranspileConfigV80,
    tensor_names: set[str],
    width_grid: Sequence[int],
    default_keep: int,
    chosen_widths: list[int],
    has_lm_head: bool,
    v_head_eff: int,
    r_eff_vocab: int,
    c_v: int,
    f_tile: int,
    e_tile: int,
    microbatch_m: int,
    compute_dtype: torch.dtype,
    device: torch.device,
    obs_all_ok_t: Tensor,
) -> dict[str, Any]:
    """Execute the 2-pass cache-aware Fisher-weighted global-DP OOC schedule."""
    bsz, seq_len = clean_input_ids.shape
    n_cal = bsz * seq_len
    is_moe = prof.num_experts > 0
    act_frame_b = n_cal * prof.hidden_dim * compute_dtype.itemsize
    layer_eff_ridge_commit: list[Tensor] = []
    min_dist_t = torch.zeros((), dtype=torch.float64, device=device)
    dp_ok_t = torch.ones((), dtype=torch.bool, device=device)

    h_emb = stream_embed_lookup_v80(
        reader, streamer, clean_input_ids, c_v=c_v, compute_dtype=compute_dtype, device=device
    )
    streamer.record_live_bytes(act_frame_b, reader.cache.used_bytes)
    h_tea = h_emb
    if spill_store is not None:
        spill_store.spill("p1_emb", h_tea, streamer.host_out[0], microbatch_rows=microbatch_m)
    layer_dist_rows: list[Tensor] = []
    layer_eff_ridge_p1: list[Tensor] = []
    layer_eff_ridge_commit: list[Tensor] = []

    for l_i in range(prof.num_layers):
        h_mid_t, mixer_t = run_layer_mixer_gpu_v80(
            reader,
            streamer,
            l_i,
            h_tea,
            prof,
            sem,
            compute_dtype,
            microbatch_m,
            doc_dev,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
        )
        pfx = f"model.layers.{l_i}"
        post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
        x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        if is_moe:
            y_moe_t = stream_moe_pass1_gpu_v80(
                reader, streamer, l_i, x_mlp_t, prof, e_tile=e_tile, compute_dtype=compute_dtype
            )
            h_tea = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
        else:
            y_mlp_t, sal_all, ok_l, mu_eff_p1 = stream_dense_ffn_pass1_obs_v80(
                reader,
                streamer,
                l_i,
                x_mlp_t,
                f_dim=prof.ffn_dim,
                f_tile=f_tile,
                ridge_mu=cfg.ridge_mu,
                compute_dtype=compute_dtype,
                device=device,
                base_live_gpu=act_frame_b,
                base_live_host=0,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            layer_eff_ridge_p1.append(mu_eff_p1)
            obs_all_ok_t = obs_all_ok_t & ok_l
            layer_dist_rows.append(_compute_obs_distortion_curve_from_salience_v80(sal_all, width_grid))
            h_tea = h_mid_t + y_mlp_t.view(bsz, seq_len, prof.hidden_dim)

    norm_w = stream_tensor_to_gpu_v80(reader, streamer, "model.norm.weight", 0, compute_dtype)
    h_tea_final = _rms_norm_device_v80(h_tea, norm_w, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
    fisher_diag = estimate_diagonal_fisher_jvp_device_v80(
        h_tea_final, iter_lm_head_tiles, num_probes=8, seed=cfg.seed
    )
    reader.cache.freeze()

    if not is_moe:
        dist_tbl = torch.stack(layer_dist_rows, dim=0)
        chosen_t, min_dist_t, dp_ok_t = solve_global_ffn_dp_device_v80(
            dist_tbl, width_grid, prof.num_layers * default_keep, return_ok=True
        )
        chosen_widths = [int(v) for v in chosen_t.detach().cpu().tolist()]

    writer.prepare_planned_shards(
        build_output_specs_v80(
            prof,
            tensor_names,
            chosen_widths,
            compute_dtype=compute_dtype,
            has_lm_head=has_lm_head,
            v_head_eff=v_head_eff,
            r_eff_vocab=r_eff_vocab,
        )
    )

    emb_off = 0
    for t_i, r0 in enumerate(range(0, prof.vocab_size, c_v)):
        nr = min(c_v, prof.vocab_size - r0)
        hb = streamer.acquire_host_in_slot(t_i)
        h_e = reader.read_slice_2d_into_buffer("model.embed_tokens.weight", r0, nr, 0, prof.hidden_dim, hb)
        with streamer.use_input_slot(t_i, h_e) as g_ev:
            g_e = g_ev.to(compute_dtype)
            nb = g_e.numel() * g_e.element_size()
            cur_off = emb_off
            streamer.enqueue_output_write(
                t_i,
                g_e,
                lambda hb_o, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                    "model.embed_tokens.weight", hb_o, _nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
        emb_off += nb
    streamer.drain_outputs()

    h_tea_p2 = (
        spill_store.reload("p1_emb", device, streamer.host_in[0], microbatch_rows=microbatch_m)
        if spill_store is not None
        else h_emb
    )
    h_stu = h_tea_p2.clone()
    streamer.record_live_bytes(2 * act_frame_b, reader.cache.used_bytes)

    for l_i in range(prof.num_layers):
        h_mid_t, mixer_t = run_layer_mixer_gpu_v80(
            reader,
            streamer,
            l_i,
            h_tea_p2,
            prof,
            sem,
            compute_dtype,
            microbatch_m,
            doc_dev,
            q_chunk=cfg.q_chunk,
            k_chunk=cfg.k_chunk,
        )
        pfx = f"model.layers.{l_i}"
        h_mid_s = (
            h_mid_t.clone()
            if l_i == 0
            else run_student_mixer_from_loaded_v80(
                streamer,
                l_i,
                h_stu,
                mixer_t,
                prof,
                sem,
                microbatch_m,
                doc_dev,
                q_chunk=cfg.q_chunk,
                k_chunk=cfg.k_chunk,
            )
        )
        for mname, mt in mixer_t.items():
            write_tensor_chunked_via_streamer_v80(streamer, writer, mname, mt)
        post_nw = mixer_t[f"{pfx}.post_attention_layernorm.weight"]
        x_mlp_t = _rms_norm_device_v80(h_mid_t, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        x_mlp_s = _rms_norm_device_v80(h_mid_s, post_nw, eps=sem.rms_norm_eps).reshape(n_cal, prof.hidden_dim)
        if is_moe:
            y_moe_t, y_moe_s, moe_ok = stream_moe_and_compress_layer_v80(
                reader,
                streamer,
                writer,
                layer_idx=l_i,
                x_t=x_mlp_t,
                x_s=x_mlp_s,
                ew=chosen_widths[l_i],
                e_tile=e_tile,
                prof=prof,
                ridge_mu=cfg.ridge_mu,
                compute_dtype=compute_dtype,
                device=device,
                f_diag=fisher_diag,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            obs_all_ok_t = obs_all_ok_t & moe_ok
            h_tea_p2 = h_mid_t + y_moe_t.view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + y_moe_s.view(bsz, seq_len, prof.hidden_dim)
        else:
            y_tea_m, y_stu_m, l_ok, mu_eff_c = compile_dense_ffn_commit_layer_v80(
                reader,
                streamer,
                writer,
                layer_idx=l_i,
                h_mid_t=h_mid_t,
                h_mid_s=h_mid_s,
                x_t=x_mlp_t,
                x_s=x_mlp_s,
                fw=chosen_widths[l_i],
                f_tile=f_tile,
                prof=prof,
                ridge_mu=cfg.ridge_mu,
                compute_dtype=compute_dtype,
                device=device,
                f_diag=fisher_diag,
                coupled_target=True,
                base_live_gpu=2 * act_frame_b,
                base_live_host=0,
                ridge_rel_floor=cfg.ridge_rel_floor,
            )
            layer_eff_ridge_commit.append(mu_eff_c)
            obs_all_ok_t = obs_all_ok_t & l_ok
            h_tea_p2 = h_mid_t + y_tea_m.view(bsz, seq_len, prof.hidden_dim)
            h_stu = h_mid_s + y_stu_m.view(bsz, seq_len, prof.hidden_dim)

    h_stu_pre = h_stu.reshape(n_cal, prof.hidden_dim)
    return {
        "norm_w": norm_w,
        "h_tea_final": h_tea_final,
        "h_stu_pre": h_stu_pre,
        "chosen_widths": chosen_widths,
        "min_dist_t": min_dist_t,
        "dp_ok_t": dp_ok_t,
        "obs_all_ok_t": obs_all_ok_t,
        "layer_eff_ridge_p1": layer_eff_ridge_p1,
        "layer_eff_ridge_commit": layer_eff_ridge_commit,
    }
