# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Streaming transpiler pass operators: output spec planning, MoE/FFN commit, and staged vocab head."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.ooc_streaming.kernels import (
    _deterministic_topk_merge_device_v80,
)
from chord_v80.ooc_streaming.layer_ops import (
    _compress_moe_expert_device_v80,
    _gather_kept_ffn_weights_pure_device_v80,
    _refit_kept_down_proj_device_v80,
    _scaled_tiled_woodbury_obs_v80,
)
from chord_v80.ooc_streaming.ledger import _is_fake_mode_active
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.safetensors_io import _preadv_exact, _tensor_byte_memoryview
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.safetensors_writer import StreamingSafetensorsWriterV80
from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80
from chord_v80.ooc_streaming.vocab_kernels import vocab_row_tile_svd_and_compile_v80


def build_output_specs_v80(
    prof: ModelProfileV80,
    tensor_names: set[str],
    chosen_widths: list[int],
    *,
    compute_dtype: torch.dtype,
    has_lm_head: bool,
    v_head_eff: int,
    r_eff_vocab: int,
) -> list[tuple[str, torch.dtype, tuple[int, ...]]]:
    """Build exact planned output tensor specs for 1x-write multi-shard safetensors output."""
    is_moe = prof.num_experts > 0
    specs: list[tuple[str, torch.dtype, tuple[int, ...]]] = [
        ("model.embed_tokens.weight", compute_dtype, (prof.vocab_size, prof.hidden_dim))
    ]
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        q_dim = prof.num_heads * prof.head_dim
        kv_dim = prof.num_kv_heads * prof.head_dim
        specs.extend(
            [
                (f"{pfx}.input_layernorm.weight", compute_dtype, (prof.hidden_dim,)),
                (f"{pfx}.self_attn.q_proj.weight", compute_dtype, (q_dim, prof.hidden_dim)),
                (f"{pfx}.self_attn.k_proj.weight", compute_dtype, (kv_dim, prof.hidden_dim)),
                (f"{pfx}.self_attn.v_proj.weight", compute_dtype, (kv_dim, prof.hidden_dim)),
                (f"{pfx}.self_attn.o_proj.weight", compute_dtype, (prof.hidden_dim, q_dim)),
                (f"{pfx}.post_attention_layernorm.weight", compute_dtype, (prof.hidden_dim,)),
            ]
        )
        for bname, bdim in (
            (f"{pfx}.self_attn.q_proj.bias", q_dim),
            (f"{pfx}.self_attn.k_proj.bias", kv_dim),
            (f"{pfx}.self_attn.v_proj.bias", kv_dim),
        ):
            if bname in tensor_names:
                specs.append((bname, compute_dtype, (bdim,)))
        if is_moe:
            ew = chosen_widths[l_i]
            specs.extend(
                [
                    (f"{pfx}.mlp.router.weight", compute_dtype, (prof.num_experts, prof.hidden_dim)),
                    (f"{pfx}.mlp.experts.gate_proj.weight", compute_dtype, (prof.num_experts, ew, prof.hidden_dim)),
                    (f"{pfx}.mlp.experts.up_proj.weight", compute_dtype, (prof.num_experts, ew, prof.hidden_dim)),
                    (f"{pfx}.mlp.experts.down_proj.weight", compute_dtype, (prof.num_experts, prof.hidden_dim, ew)),
                ]
            )
        else:
            fw = chosen_widths[l_i]
            specs.extend(
                [
                    (f"{pfx}.mlp.gate_proj.weight", compute_dtype, (fw, prof.hidden_dim)),
                    (f"{pfx}.mlp.up_proj.weight", compute_dtype, (fw, prof.hidden_dim)),
                    (f"{pfx}.mlp.down_proj.weight", compute_dtype, (prof.hidden_dim, fw)),
                ]
            )
    specs.append(("model.norm.weight", compute_dtype, (prof.hidden_dim,)))
    if r_eff_vocab > 0:
        if v_head_eff > 0:
            specs.append(("chord_lm_head.w_head", compute_dtype, (v_head_eff, prof.hidden_dim)))
        if prof.vocab_size > v_head_eff:
            specs.append(("chord_lm_head.v_basis", compute_dtype, (prof.hidden_dim, r_eff_vocab)))
            specs.append(("chord_lm_head.u_tail", compute_dtype, (prof.vocab_size - v_head_eff, r_eff_vocab)))
    elif has_lm_head:
        specs.append(("lm_head.weight", compute_dtype, (prof.vocab_size, prof.hidden_dim)))
    return specs


def write_tensor_chunked_via_streamer_v80(
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    name: str,
    gpu_t: Tensor,
) -> None:
    """Write an arbitrarily sized GPU tensor to ``writer`` in ``<= streamer.slot_bytes`` D2H chunks."""
    t_c = gpu_t.contiguous()
    if t_c.is_floating_point() and t_c.numel() > 0 and not _is_fake_mode_active():
        if not bool(torch.isfinite(t_c).all().item()):
            raise ValueError(f"Non-finite floating-point value detected on device while writing {name!r} (B10)")
    raw_u8 = t_c.reshape(-1).view(torch.uint8)
    total_b = raw_u8.numel()
    pos = 0
    chunk_idx = 0
    while pos < total_b:
        ch = min(streamer.slot_bytes, total_b - pos)
        sub = raw_u8[pos : pos + ch]
        off_cur = pos
        streamer.enqueue_output_write(
            chunk_idx,
            sub,
            lambda host_buf, nb, _n=name, _off=off_cur: writer.write_tensor_bytes_from_staging(
                _n, host_buf, nb, byte_offset_in_tensor=_off, prevalidated_finite=True
            ),
        )
        pos += ch
        chunk_idx += 1
    streamer.drain_outputs()


def stream_moe_and_compress_layer_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    *,
    layer_idx: int,
    x_t: Tensor,
    x_s: Tensor,
    ew: int,
    e_tile: int,
    prof: ModelProfileV80,
    ridge_mu: float,
    compute_dtype: torch.dtype,
    device: torch.device,
    f_diag: Tensor | None,
    ridge_rel_floor: float = 5e-4,
) -> tuple[Tensor, Tensor, Tensor]:
    """``O(E_tile)`` VRAM MoE router+expert streaming compression & direct ``pwritev``."""
    pfx = f"model.layers.{layer_idx}.mlp"
    n_cal = x_t.shape[0]
    xt64, xs64 = x_t.to(torch.float64), x_s.to(torch.float64)

    tv_t = torch.full((n_cal, prof.moe_topk), -float("inf"), dtype=torch.float64, device=device)
    ti_t = torch.full((n_cal, prof.moe_topk), 1 << 60, dtype=torch.long, device=device)
    tv_s = tv_t.clone()
    ti_s = ti_t.clone()
    r_slot = 0
    r_off = 0
    for e0 in range(0, prof.num_experts, e_tile):
        ne = min(e_tile, prof.num_experts - e0)
        hb = streamer.acquire_host_in_slot(r_slot)
        h_rw = reader.read_slice_2d_into_buffer(f"{pfx}.router.weight", e0, ne, 0, prof.hidden_dim, hb)
        with streamer.use_input_slot(r_slot, h_rw) as gv:
            g_rw = gv.to(compute_dtype).clone()
        r_slot += 1
        cur_r_off = r_off
        streamer.enqueue_output_write(
            r_slot,
            g_rw,
            lambda hb_o, nb_o, _ov=cur_r_off: writer.write_tensor_bytes_from_staging(
                f"{pfx}.router.weight", hb_o, nb_o, byte_offset_in_tensor=_ov, prevalidated_finite=True
            ),
        )
        r_off += g_rw.numel() * g_rw.element_size()
        r_slot += 1
        rw_t64 = g_rw.to(torch.float64)
        idx_t = torch.arange(e0, e0 + ne, dtype=torch.long, device=device).unsqueeze(0).expand(n_cal, -1)
        tv_t, ti_t = _deterministic_topk_merge_device_v80(
            tv_t, ti_t, xt64 @ rw_t64.transpose(0, 1), idx_t, prof.moe_topk
        )
        tv_s, ti_s = _deterministic_topk_merge_device_v80(
            tv_s, ti_s, xs64 @ rw_t64.transpose(0, 1), idx_t, prof.moe_topk
        )
    streamer.drain_outputs()

    tw_t, tw_s = F.softmax(tv_t, dim=-1), F.softmax(tv_s, dim=-1)
    out_t64 = torch.zeros_like(xt64)
    out_s64 = torch.zeros_like(xs64)
    layer_ok = torch.ones((), dtype=torch.bool, device=device)

    e_slot = 0
    g_off = u_off = d_off = 0
    for e0 in range(0, prof.num_experts, e_tile):
        ne = min(e_tile, prof.num_experts - e0)
        hb0 = streamer.acquire_host_in_slot(e_slot)
        h_wg = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.gate_proj.weight", e0, ne, hb0)
        with streamer.use_input_slot(e_slot, h_wg) as gv:
            g_wg = gv.to(compute_dtype).clone()
        e_slot += 1

        hb1 = streamer.acquire_host_in_slot(e_slot)
        h_wu = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.up_proj.weight", e0, ne, hb1)
        with streamer.use_input_slot(e_slot, h_wu) as gv:
            g_wu = gv.to(compute_dtype).clone()
        e_slot += 1

        hb2 = streamer.acquire_host_in_slot(e_slot)
        h_wd = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.down_proj.weight", e0, ne, hb2)
        with streamer.use_input_slot(e_slot, h_wd) as gv:
            g_wd = gv.to(compute_dtype).clone()
        e_slot += 1

        wg_k_list: list[Tensor] = []
        wu_k_list: list[Tensor] = []
        wd_k_list: list[Tensor] = []
        with streamer.compute_context():
            for le in range(ne):
                eid = e0 + le
                mt = ti_t == eid
                ms = ti_s == eid
                wt_t = torch.where(mt, tw_t, torch.zeros_like(tw_t)).sum(dim=-1, keepdim=True)
                wt_s = torch.where(ms, tw_s, torch.zeros_like(tw_s)).sum(dim=-1, keepdim=True)
                yt_c, ys_c, wgk, wuk, wdk, e_ok = _compress_moe_expert_device_v80(
                    xt64,
                    xs64,
                    wt_t,
                    wt_s,
                    mt.any(dim=-1, keepdim=True),
                    ms.any(dim=-1, keepdim=True),
                    g_wg[le],
                    g_wu[le],
                    g_wd[le],
                    f_exp_keep=ew,
                    ridge_mu=ridge_mu,
                    compute_dtype=compute_dtype,
                    fisher_diag=f_diag,
                    ridge_rel_floor=ridge_rel_floor,
                )
                layer_ok = layer_ok & e_ok
                out_t64 = out_t64 + yt_c
                out_s64 = out_s64 + ys_c
                wg_k_list.append(wgk)
                wu_k_list.append(wuk)
                wd_k_list.append(wdk)

        wg_tile_out = torch.stack(wg_k_list, dim=0)
        wu_tile_out = torch.stack(wu_k_list, dim=0)
        wd_tile_out = torch.stack(wd_k_list, dim=0)
        for ename, gt, off_v in (
            (f"{pfx}.experts.gate_proj.weight", wg_tile_out, g_off),
            (f"{pfx}.experts.up_proj.weight", wu_tile_out, u_off),
            (f"{pfx}.experts.down_proj.weight", wd_tile_out, d_off),
        ):
            streamer.enqueue_output_write(
                e_slot,
                gt,
                lambda hb, _nb, _en=ename, _ov=off_v: writer.write_tensor_bytes_from_staging(
                    _en, hb, _nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
            e_slot += 1
        streamer.drain_outputs()
        g_off += wg_tile_out.numel() * wg_tile_out.element_size()
        u_off += wu_tile_out.numel() * wu_tile_out.element_size()
        d_off += wd_tile_out.numel() * wd_tile_out.element_size()

    return out_t64.to(compute_dtype), out_s64.to(compute_dtype), layer_ok


def compile_dense_ffn_commit_layer_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    *,
    layer_idx: int,
    h_mid_t: Tensor,
    h_mid_s: Tensor,
    x_t: Tensor,
    x_s: Tensor,
    fw: int,
    f_tile: int,
    prof: ModelProfileV80,
    ridge_mu: float,
    compute_dtype: torch.dtype,
    device: torch.device,
    f_diag: Tensor | None,
    coupled_target: bool,
    base_live_gpu: int,
    base_live_host: int,
    ridge_rel_floor: float = 5e-4,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Commit dense FFN with ``O(f_tile)`` GPU weight VRAM & pure-GPU tiled gather."""
    pfx = f"model.layers.{layer_idx}.mlp"
    n_cal = x_t.shape[0]
    gemm_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
    x_tg = x_t.to(gemm_dt)
    x_sg = x_s.to(gemm_dt)
    fw_vec = (
        f_diag.to(torch.float64).clamp_min(0.0)
        if f_diag is not None
        else torch.ones((prof.hidden_dim,), dtype=torch.float64, device=device)
    )
    dual_work_bytes = (
        8 * (12 * n_cal * n_cal + 4 * n_cal * prof.hidden_dim + 4 * n_cal * prof.ffn_dim)
        + 3 * prof.ffn_dim * prof.hidden_dim * compute_dtype.itemsize
    )
    streamer.record_live_bytes(base_live_gpu + dual_work_bytes, base_live_host + reader.cache.used_bytes)

    y_acc_t = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=device)
    a_t_tiles: list[Tensor] = []
    a_s_tiles_off: list[tuple[int, Tensor]] = []
    norm_sq_tiles: list[Tensor] = []
    single_tile_weights: tuple[Tensor, Tensor, Tensor] | None = None

    slot_f = 0
    for f0 in range(0, prof.ffn_dim, f_tile):
        nf = min(f_tile, prof.ffn_dim - f0)
        hb0 = streamer.acquire_host_in_slot(slot_f)
        h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
        with streamer.use_input_slot(slot_f, h_wg) as gv:
            g_wg = gv.to(compute_dtype).clone()
        slot_f += 1

        hb1 = streamer.acquire_host_in_slot(slot_f)
        h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
        with streamer.use_input_slot(slot_f, h_wu) as gv:
            g_wu = gv.to(compute_dtype).clone()
        slot_f += 1

        hb2 = streamer.acquire_host_in_slot(slot_f)
        h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
        with streamer.use_input_slot(slot_f, h_wd) as gv:
            g_wd = gv.to(compute_dtype).clone()
        slot_f += 1

        if f0 == 0 and nf == prof.ffn_dim:
            single_tile_weights = (g_wg, g_wu, g_wd)

        with streamer.compute_context():
            wgg = g_wg.to(gemm_dt)
            wug = g_wu.to(gemm_dt)
            wdg = g_wd.to(gemm_dt)
            a_tt_g = F.silu(x_tg @ wgg.transpose(0, 1)) * (x_tg @ wug.transpose(0, 1))
            a_ss_g = F.silu(x_sg @ wgg.transpose(0, 1)) * (x_sg @ wug.transpose(0, 1))
            y_acc_t = y_acc_t + (a_tt_g @ wdg.transpose(0, 1)).to(torch.float64)
            a_t_tiles.append(a_tt_g.to(torch.float64))
            a_s_tiles_off.append((f0, a_ss_g.to(torch.float64)))
            norm_sq_tiles.append((g_wd.to(torch.float64).pow(2) * fw_vec.unsqueeze(1)).sum(dim=0))

    obs_res, mu_eff = _scaled_tiled_woodbury_obs_v80(
        a_t_tiles,
        y_acc_t,
        ridge_mu=ridge_mu,
        ridge_rel_floor=ridge_rel_floor,
        w_down_norm_sq_tiles=norm_sq_tiles,
        fisher_diag=f_diag,
        compute_w_ridge=False,
    )
    obs_ok = obs_res["ok"]
    sal_all = torch.cat(obs_res["salience_tiles"], dim=0)
    del a_t_tiles, norm_sq_tiles, obs_res
    _, top_idx = torch.topk(sal_all, fw, largest=True, sorted=True)
    keep_idx, _ = torch.sort(top_idx)

    a_s_kept = torch.zeros((n_cal, fw), dtype=torch.float64, device=device)
    while a_s_tiles_off:
        f0, a_ss = a_s_tiles_off.pop()
        f1 = f0 + a_ss.shape[1]
        in_t = (keep_idx >= f0) & (keep_idx < f1)
        loc = torch.where(in_t, keep_idx - f0, torch.zeros_like(keep_idx))
        sel = a_ss.index_select(1, loc)
        del a_ss
        sel.mul_(in_t.to(torch.float64).unsqueeze(0))
        a_s_kept.add_(sel)
        del sel

    if single_tile_weights is not None:
        sw_g, sw_u, sw_d = single_tile_weights
        wg_kept = sw_g.index_select(0, keep_idx)
        wu_kept = sw_u.index_select(0, keep_idx)
        wd_kept_init = sw_d.index_select(1, keep_idx)
    else:
        def _stream_ffn_tiles_for_gather() -> Iterator[tuple[int, int, Tensor, Tensor, Tensor]]:
            sf = 0
            for f0 in range(0, prof.ffn_dim, f_tile):
                nf = min(f_tile, prof.ffn_dim - f0)
                hb0 = streamer.acquire_host_in_slot(sf)
                h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
                with streamer.use_input_slot(sf, h_wg) as gv:
                    g_wg = gv.to(compute_dtype).clone()
                sf += 1

                hb1 = streamer.acquire_host_in_slot(sf)
                h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
                with streamer.use_input_slot(sf, h_wu) as gv:
                    g_wu = gv.to(compute_dtype).clone()
                sf += 1

                hb2 = streamer.acquire_host_in_slot(sf)
                h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
                with streamer.use_input_slot(sf, h_wd) as gv:
                    g_wd = gv.to(compute_dtype).clone()
                sf += 1
                yield (f0, f0 + nf, g_wg, g_wu, g_wd)

        wg_kept, wu_kept, wd_kept_init = _gather_kept_ffn_weights_pure_device_v80(
            _stream_ffn_tiles_for_gather,
            keep_idx,
            d=prof.hidden_dim,
            compute_dtype=compute_dtype,
            device=device,
        )

    y_tgt = (
        (
            h_mid_t.reshape(n_cal, prof.hidden_dim).to(torch.float64)
            + y_acc_t
            - h_mid_s.reshape(n_cal, prof.hidden_dim).to(torch.float64)
        )
        if coupled_target
        else y_acc_t
    )
    wd_kept, refit_ok = _refit_kept_down_proj_device_v80(
        a_s_kept,
        y_tgt,
        wd_kept_init,
        ridge_mu=ridge_mu,
        orig_dtype=compute_dtype,
        ridge_rel_floor=ridge_rel_floor,
    )
    write_tensor_chunked_via_streamer_v80(streamer, writer, f"{pfx}.gate_proj.weight", wg_kept)
    write_tensor_chunked_via_streamer_v80(streamer, writer, f"{pfx}.up_proj.weight", wu_kept)
    write_tensor_chunked_via_streamer_v80(streamer, writer, f"{pfx}.down_proj.weight", wd_kept)

    y_stu_mlp = (a_s_kept.to(gemm_dt) @ wd_kept.to(gemm_dt).transpose(0, 1)).to(compute_dtype)
    return y_acc_t.to(compute_dtype), y_stu_mlp, (obs_ok & refit_ok), mu_eff


def compile_vocab_and_build_staged_head_v80(
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    iter_lm_head_tiles: Callable[[], Iterator[tuple[int, int, Tensor]]],
    fetch_lm_head_tile: Callable[[int, int], Tensor],
    *,
    prof: ModelProfileV80,
    has_lm_head: bool,
    v_head_eff: int,
    r_eff_vocab: int,
    c_v: int,
    jacobi_sweeps: int,
    compute_dtype: torch.dtype,
    device: torch.device,
    preadv_fn: Callable[[int, Any, int], int],
) -> dict[str, Any]:
    """Compile Head+Tail vocab directly to staged shards and return ``O(c_v * d)`` staged-head evaluators."""
    eig_ok_t = torch.ones((), dtype=torch.bool, device=device)
    v_basis_compiled: Tensor | None = None
    head_byte_off = 0
    tail_u_byte_off = 0
    vocab_tile_step = 0

    if r_eff_vocab > 0:
        def _on_head_tile(r0: int, r1: int, h_sub: Tensor) -> None:
            nonlocal head_byte_off, vocab_tile_step
            nb = h_sub.numel() * h_sub.element_size()
            cur_off = head_byte_off
            streamer.enqueue_output_write(
                vocab_tile_step,
                h_sub,
                lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                    "chord_lm_head.w_head", hb, _nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
            streamer.drain_outputs()
            head_byte_off += nb
            vocab_tile_step += 1

        def _on_tail_u_tile(r0: int, r1: int, u_sub: Tensor) -> None:
            nonlocal tail_u_byte_off, vocab_tile_step
            nb = u_sub.numel() * u_sub.element_size()
            cur_off = tail_u_byte_off
            streamer.enqueue_output_write(
                vocab_tile_step,
                u_sub,
                lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                    "chord_lm_head.u_tail", hb, _nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
            streamer.drain_outputs()
            tail_u_byte_off += nb
            vocab_tile_step += 1

        vocab_compiled = vocab_row_tile_svd_and_compile_v80(
            iter_lm_head_tiles,
            vocab_size=prof.vocab_size,
            hidden_dim=prof.hidden_dim,
            head_size=v_head_eff,
            tail_rank=r_eff_vocab,
            device=device,
            orig_dtype=compute_dtype,
            jacobi_sweeps=jacobi_sweeps,
            on_head_tile=_on_head_tile if v_head_eff > 0 else None,
            on_tail_u_tile=_on_tail_u_tile if prof.vocab_size > v_head_eff else None,
        )
        eig_ok_t = vocab_compiled["eig_ok"]
        if prof.vocab_size > v_head_eff:
            v_basis_compiled = vocab_compiled["v_basis"]
            write_tensor_chunked_via_streamer_v80(streamer, writer, "chord_lm_head.v_basis", v_basis_compiled)
    elif has_lm_head:
        lm_off = 0
        for t_idx, (_, _, g_lm) in enumerate(iter_lm_head_tiles()):
            nb = g_lm.numel() * g_lm.element_size()
            cur_off = lm_off
            streamer.enqueue_output_write(
                t_idx,
                g_lm,
                lambda hb, _nb, _ov=cur_off: writer.write_tensor_bytes_from_staging(
                    "lm_head.weight", hb, _nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
            lm_off += nb
        streamer.drain_outputs()

    staged_head_bytes_read: list[int] = [0]
    staged_head_preadv_calls: list[int] = [0]

    def _read_staged_rows(tensor_key: str, row0: int, nr: int, cols: int) -> Tensor:
        m = writer._entries[tensor_key]
        fd = writer._fds[m.shard_path]
        nb = nr * cols * compute_dtype.itemsize
        hb = streamer.acquire_host_in_slot(0)
        mv = _tensor_byte_memoryview(hb, nb)
        cnt = [0]
        _preadv_exact(
            fd,
            [mv],
            m.data_base_offset + m.start_offset + row0 * cols * compute_dtype.itemsize,
            preadv_fn=preadv_fn,
            call_counter=cnt,
        )
        staged_head_bytes_read[0] += nb
        staged_head_preadv_calls[0] += cnt[0]
        view = hb[:nb].view(compute_dtype).view((nr, cols))
        with streamer.use_input_slot(0, view) as gv:
            out = gv.clone()
        streamer.synchronize_compute_to_current()
        return out

    def _deployed_head_tile_from_stage(v0: int, v1: int) -> Tensor:
        if r_eff_vocab == 0:
            return fetch_lm_head_tile(v0, v1)
        parts: list[Tensor] = []
        if v0 < v_head_eff:
            parts.append(_read_staged_rows("chord_lm_head.w_head", v0, min(v1, v_head_eff) - v0, prof.hidden_dim))
        if v1 > v_head_eff:
            assert v_basis_compiled is not None
            ts = max(v0, v_head_eff)
            g_u = _read_staged_rows("chord_lm_head.u_tail", ts - v_head_eff, v1 - ts, r_eff_vocab)
            parts.append(g_u @ v_basis_compiled.transpose(0, 1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _iter_deployed_head_tiles() -> Iterator[tuple[int, int, Tensor]]:
        for r0 in range(0, prof.vocab_size, c_v):
            r1 = min(prof.vocab_size, r0 + c_v)
            yield (r0, r1, _deployed_head_tile_from_stage(r0, r1))

    def _deployed_logit_fn(h_s: Tensor, v0: int, v1: int) -> Tensor:
        if r_eff_vocab == 0:
            return h_s @ fetch_lm_head_tile(v0, v1).transpose(0, 1)
        parts: list[Tensor] = []
        if v0 < v_head_eff:
            g_h = _read_staged_rows("chord_lm_head.w_head", v0, min(v1, v_head_eff) - v0, prof.hidden_dim)
            parts.append(h_s @ g_h.transpose(0, 1))
        if v1 > v_head_eff:
            assert v_basis_compiled is not None
            ts = max(v0, v_head_eff)
            g_u = _read_staged_rows("chord_lm_head.u_tail", ts - v_head_eff, v1 - ts, r_eff_vocab)
            parts.append((h_s @ v_basis_compiled) @ g_u.transpose(0, 1))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    return {
        "eig_ok_t": eig_ok_t,
        "staged_head_bytes_read": staged_head_bytes_read,
        "staged_head_preadv_calls": staged_head_preadv_calls,
        "iter_deployed_head_tiles": _iter_deployed_head_tiles,
        "deployed_logit_fn": _deployed_logit_fn,
    }
