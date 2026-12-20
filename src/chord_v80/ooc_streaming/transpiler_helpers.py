# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stateless GPU/DMA layer streaming helpers and provenance builder for ``StreamingOOCTranspilerV80``."""

from __future__ import annotations

import datetime
import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from chord_v80.hub.provenance import sha256_file
from chord_v80.ooc_streaming.config import CheckpointSemanticsV80
from chord_v80.ooc_streaming.kernels import (
    moe_expert_tile_forward_device_v80,
)
from chord_v80.ooc_streaming.layer_ops import (
    _run_mixer_microbatched_device_v80,
    _scaled_tiled_woodbury_obs_v80,
)
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.safetensors_writer import StreamingSafetensorsWriterV80
from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_LEAN_COMPANION_FILE = _REPO_ROOT / "Chord" / "OutOfCoreStreamingTranspilerV80.lean"


def build_ooc_provenance_v80(
    *,
    device: torch.device,
    dataset_name: str,
    split: str,
    domain: str,
    token_count: int,
    n_docs: int,
    seeds: dict[str, int],
    student_path_label: str,
    teacher_config: dict[str, Any] | None = None,
    student_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build strict RFC-8259 provenance metadata compatible with Chord v7.3/v8.0 manifests."""
    dep_files = [_THIS_FILE] + ([_LEAN_COMPANION_FILE] if _LEAN_COMPANION_FILE.is_file() else [])
    return {
        "schema_version": "chord.v8_0.provenance.v1",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "device": str(device),
        },
        "evaluation_config": {
            "datasets": [
                {
                    "name": dataset_name,
                    "split": split,
                    "domain": domain,
                    "token_count": int(token_count),
                    "n_docs": int(n_docs),
                }
            ],
            "seeds": dict(seeds),
            "student_path_label": student_path_label,
        },
        "teacher_config": teacher_config,
        "student_config": student_config,
        "dependency_sha256": {p.name: sha256_file(p) for p in dep_files},
    }


def stream_tensor_to_gpu_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    name: str,
    slot_idx: int,
    compute_dtype: torch.dtype,
) -> Tensor:
    """Safe H2D -> compute-stream clone -> input-slot release + caller-stream join."""
    host_buf = streamer.acquire_host_in_slot(slot_idx)
    h_t = reader.read_tensor_into_buffer(name, host_buf)
    with streamer.use_input_slot(slot_idx, h_t) as g_t:
        out = g_t.to(compute_dtype).clone()
    streamer.synchronize_compute_to_current()
    return out


def _run_mixer_graph_or_eager_v80(
    streamer: DoubleBufferedGPUStreamerV80,
    h_in: Tensor,
    in_norm_w: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    bq: Tensor | None,
    bk: Tensor | None,
    bv: Tensor | None,
    *,
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    q_chunk: int,
    k_chunk: int,
    microbatch_m: int,
    doc_ids: Tensor | None,
) -> Tensor:
    """Run microbatched mixer captured in ``CUDAGraphStageCacheV80`` across ALL bias/doc_ids variants."""
    bias_mask = (bq is not None, bk is not None, bv is not None)
    has_doc = doc_ids is not None
    g_key = (
        "mixer",
        tuple(h_in.shape),
        str(h_in.dtype),
        str(wq.dtype),
        bias_mask,
        has_doc,
        str(doc_ids.dtype) if doc_ids is not None else "none",
        q_chunk,
        k_chunk,
        microbatch_m,
        prof.num_heads,
        prof.num_kv_heads,
        prof.head_dim,
        sem.rms_norm_eps,
        sem.rope_theta,
        sem.rope_linear_factor,
    )
    base_in: list[Tensor] = [h_in, in_norm_w, wq, wk, wv, wo]
    for opt_b in (bq, bk, bv):
        if opt_b is not None:
            base_in.append(opt_b)
    if doc_ids is not None:
        base_in.append(doc_ids)

    def _fn(*xs: Tensor) -> tuple[Tensor, ...]:
        _h, _nw, _q, _k, _v, _o = xs[0], xs[1], xs[2], xs[3], xs[4], xs[5]
        idx = 6
        _bq = xs[idx] if bias_mask[0] else None
        idx += int(bias_mask[0])
        _bk = xs[idx] if bias_mask[1] else None
        idx += int(bias_mask[1])
        _bv = xs[idx] if bias_mask[2] else None
        idx += int(bias_mask[2])
        _doc = xs[idx] if has_doc else None
        return (
            _run_mixer_microbatched_device_v80(
                _h,
                _nw,
                _q,
                _k,
                _v,
                _o,
                _bq,
                _bk,
                _bv,
                num_heads=prof.num_heads,
                num_kv_heads=prof.num_kv_heads,
                head_dim=prof.head_dim,
                rms_eps=sem.rms_norm_eps,
                rope_theta=sem.rope_theta,
                rope_linear_factor=sem.rope_linear_factor,
                q_chunk=q_chunk,
                k_chunk=k_chunk,
                microbatch_m=microbatch_m,
                doc_ids=_doc,
            ),
        )

    (out,) = streamer.graph_cache.run(g_key, tuple(base_in), _fn)
    return out


def run_layer_mixer_gpu_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    layer_idx: int,
    h_in: Tensor,
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    compute_dtype: torch.dtype,
    microbatch_m: int,
    doc_ids: Tensor | None,
    *,
    q_chunk: int,
    k_chunk: int,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Stream one layer's mixer safely via ``use_input_slot`` & run microbatched GQA."""
    pfx = f"model.layers.{layer_idx}"
    in_norm_w = stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.input_layernorm.weight", 0, compute_dtype)
    wq = stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.q_proj.weight", 1, compute_dtype)
    wk = stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.k_proj.weight", 0, compute_dtype)
    wv = stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.v_proj.weight", 1, compute_dtype)
    wo = stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.o_proj.weight", 0, compute_dtype)
    bq = (
        stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.q_proj.bias", 1, compute_dtype)
        if reader.has_tensor(f"{pfx}.self_attn.q_proj.bias")
        else None
    )
    bk = (
        stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.k_proj.bias", 0, compute_dtype)
        if reader.has_tensor(f"{pfx}.self_attn.k_proj.bias")
        else None
    )
    bv = (
        stream_tensor_to_gpu_v80(reader, streamer, f"{pfx}.self_attn.v_proj.bias", 1, compute_dtype)
        if reader.has_tensor(f"{pfx}.self_attn.v_proj.bias")
        else None
    )
    post_norm_w = stream_tensor_to_gpu_v80(
        reader, streamer, f"{pfx}.post_attention_layernorm.weight", 0, compute_dtype
    )

    with streamer.compute_context():
        h_mid = _run_mixer_graph_or_eager_v80(
            streamer,
            h_in,
            in_norm_w,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            prof=prof,
            sem=sem,
            q_chunk=q_chunk,
            k_chunk=k_chunk,
            microbatch_m=microbatch_m,
            doc_ids=doc_ids,
        )

    mixer_tensors: dict[str, Tensor] = {
        f"{pfx}.input_layernorm.weight": in_norm_w,
        f"{pfx}.self_attn.q_proj.weight": wq,
        f"{pfx}.self_attn.k_proj.weight": wk,
        f"{pfx}.self_attn.v_proj.weight": wv,
        f"{pfx}.self_attn.o_proj.weight": wo,
        f"{pfx}.post_attention_layernorm.weight": post_norm_w,
    }
    if bq is not None:
        mixer_tensors[f"{pfx}.self_attn.q_proj.bias"] = bq
    if bk is not None:
        mixer_tensors[f"{pfx}.self_attn.k_proj.bias"] = bk
    if bv is not None:
        mixer_tensors[f"{pfx}.self_attn.v_proj.bias"] = bv
    streamer.synchronize_compute_to_current()
    return h_mid, mixer_tensors


def run_student_mixer_from_loaded_v80(
    streamer: DoubleBufferedGPUStreamerV80,
    layer_idx: int,
    h_stu: Tensor,
    mixer_t: dict[str, Tensor],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
    microbatch_m: int,
    doc_dev: Tensor | None,
    *,
    q_chunk: int,
    k_chunk: int,
) -> Tensor:
    """Run microbatched student mixer using weights already resident in ``mixer_t``."""
    pfx = f"model.layers.{layer_idx}"
    with streamer.compute_context():
        return _run_mixer_graph_or_eager_v80(
            streamer,
            h_stu,
            mixer_t[f"{pfx}.input_layernorm.weight"],
            mixer_t[f"{pfx}.self_attn.q_proj.weight"],
            mixer_t[f"{pfx}.self_attn.k_proj.weight"],
            mixer_t[f"{pfx}.self_attn.v_proj.weight"],
            mixer_t[f"{pfx}.self_attn.o_proj.weight"],
            mixer_t.get(f"{pfx}.self_attn.q_proj.bias"),
            mixer_t.get(f"{pfx}.self_attn.k_proj.bias"),
            mixer_t.get(f"{pfx}.self_attn.v_proj.bias"),
            prof=prof,
            sem=sem,
            q_chunk=q_chunk,
            k_chunk=k_chunk,
            microbatch_m=microbatch_m,
            doc_ids=doc_dev,
        )


def stream_embed_lookup_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    input_ids: Tensor,
    *,
    c_v: int,
    compute_dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Stream ``embed_tokens.weight`` in row tiles ``c_v < V`` on GPU."""
    emb_meta = reader.meta("model.embed_tokens.weight")
    v_tot, d = emb_meta.shape
    bsz, seq_len = input_ids.shape
    flat_ids = input_ids.reshape(-1).to(device=device, dtype=torch.long)
    out = torch.zeros((bsz * seq_len, d), dtype=compute_dtype, device=device)
    for slot_step, r0 in enumerate(range(0, v_tot, c_v)):
        nr = min(c_v, v_tot - r0)
        host_buf = streamer.acquire_host_in_slot(slot_step)
        h_tile = reader.read_slice_2d_into_buffer("model.embed_tokens.weight", r0, nr, 0, d, host_buf)
        with streamer.use_input_slot(slot_step, h_tile) as g_tile:
            gt = g_tile.to(compute_dtype)
            in_rng = (flat_ids >= r0) & (flat_ids < r0 + nr)
            local_idx = torch.where(in_rng, flat_ids - r0, torch.zeros_like(flat_ids))
            gathered = gt.index_select(0, local_idx)
            out = out + torch.where(in_rng.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    streamer.synchronize_compute_to_current()
    return out.view(bsz, seq_len, d)


def stream_dense_ffn_pass1_obs_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    layer_idx: int,
    x_mlp_2d: Tensor,
    *,
    f_dim: int,
    f_tile: int,
    ridge_mu: float,
    compute_dtype: torch.dtype,
    device: torch.device,
    base_live_gpu: int,
    base_live_host: int,
    ridge_rel_floor: float = 5e-4,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pass 1 tiled dense FFN: strictly ``O(f_tile)`` weight VRAM & exact dual/Woodbury OBS."""
    pfx = f"model.layers.{layer_idx}.mlp"
    n_cal, d = x_mlp_2d.shape
    gemm_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
    x_g = x_mlp_2d.to(gemm_dt)
    y_acc = torch.zeros((n_cal, d), dtype=torch.float64, device=device)
    a_tiles: list[Tensor] = []
    norm_sq_tiles: list[Tensor] = []

    dual_work_bytes = (
        8 * (12 * n_cal * n_cal + 4 * n_cal * d + 4 * n_cal * f_dim) + 3 * f_dim * d * compute_dtype.itemsize
    )
    streamer.record_live_bytes(base_live_gpu + dual_work_bytes, base_live_host + reader.cache.used_bytes)

    slot_step = 0
    for f0 in range(0, f_dim, f_tile):
        nf = min(f_tile, f_dim - f0)
        hb0 = streamer.acquire_host_in_slot(slot_step)
        h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.gate_proj.weight", f0, nf, 0, d, hb0)
        with streamer.use_input_slot(slot_step, h_wg) as g_wg_v:
            g_wg = g_wg_v.to(gemm_dt).clone()
        slot_step += 1

        hb1 = streamer.acquire_host_in_slot(slot_step)
        h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.up_proj.weight", f0, nf, 0, d, hb1)
        with streamer.use_input_slot(slot_step, h_wu) as g_wu_v:
            g_wu = g_wu_v.to(gemm_dt).clone()
        slot_step += 1

        hb2 = streamer.acquire_host_in_slot(slot_step)
        h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.down_proj.weight", 0, d, f0, nf, hb2)
        with streamer.use_input_slot(slot_step, h_wd) as g_wd_v:
            g_wd = g_wd_v.to(gemm_dt).clone()
        slot_step += 1

        with streamer.compute_context():
            ffn_key = ("ffn_p1", n_cal, d, nf, str(gemm_dt))
            a_t_g, y_blk, nsq_blk = streamer.graph_cache.run(
                ffn_key,
                (x_g, g_wg, g_wu, g_wd),
                lambda _x, _wg, _wu, _wd: (
                    (_a := F.silu(_x @ _wg.transpose(0, 1)) * (_x @ _wu.transpose(0, 1))),
                    (_a @ _wd.transpose(0, 1)).to(torch.float64),
                    _wd.to(torch.float64).pow(2).sum(dim=0),
                ),
            )
            y_acc = y_acc + y_blk
            a_tiles.append(a_t_g.to(torch.float64))
            norm_sq_tiles.append(nsq_blk)

    obs_out, mu_eff = _scaled_tiled_woodbury_obs_v80(
        a_tiles,
        y_acc,
        ridge_mu=ridge_mu,
        ridge_rel_floor=ridge_rel_floor,
        w_down_norm_sq_tiles=norm_sq_tiles,
        compute_w_ridge=False,
    )
    sal_all = torch.cat(obs_out["salience_tiles"], dim=0)
    return y_acc.to(compute_dtype), sal_all, obs_out["ok"], mu_eff


def stream_moe_pass1_gpu_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    layer_idx: int,
    x_mlp_2d: Tensor,
    prof: ModelProfileV80,
    *,
    e_tile: int,
    compute_dtype: torch.dtype,
) -> Tensor:
    """Pass 1 lazy ``O(E_tile)`` MoE forward with streamed ``[E_tile, d]`` router tiles."""
    pfx = f"model.layers.{layer_idx}.mlp"

    def _gen_router_tiles() -> Iterator[tuple[int, int, Tensor]]:
        r_slot = 0
        for e0 in range(0, prof.num_experts, e_tile):
            ne = min(e_tile, prof.num_experts - e0)
            hb = streamer.acquire_host_in_slot(r_slot)
            h_rw = reader.read_slice_2d_into_buffer(f"{pfx}.router.weight", e0, ne, 0, prof.hidden_dim, hb)
            with streamer.use_input_slot(r_slot, h_rw) as gv:
                g_rw = gv.to(compute_dtype).clone()
            r_slot += 1
            yield (e0, e0 + ne, g_rw)

    def _gen_expert_tiles() -> Iterator[tuple[int, int, Tensor, Tensor, Tensor]]:
        slot_step = 0
        for e0 in range(0, prof.num_experts, e_tile):
            ne = min(e_tile, prof.num_experts - e0)
            hb0 = streamer.acquire_host_in_slot(slot_step)
            h_wg = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.gate_proj.weight", e0, ne, hb0)
            with streamer.use_input_slot(slot_step, h_wg) as gv:
                g_wg = gv.to(compute_dtype).clone()
            slot_step += 1

            hb1 = streamer.acquire_host_in_slot(slot_step)
            h_wu = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.up_proj.weight", e0, ne, hb1)
            with streamer.use_input_slot(slot_step, h_wu) as gv:
                g_wu = gv.to(compute_dtype).clone()
            slot_step += 1

            hb2 = streamer.acquire_host_in_slot(slot_step)
            h_wd = reader.read_slice_3d_first_dim_into_buffer(f"{pfx}.experts.down_proj.weight", e0, ne, hb2)
            with streamer.use_input_slot(slot_step, h_wd) as gv:
                g_wd = gv.to(compute_dtype).clone()
            slot_step += 1
            yield (e0, e0 + ne, g_wg, g_wu, g_wd)

    with streamer.compute_context():
        y_moe, _ = moe_expert_tile_forward_device_v80(
            x_mlp_2d, _gen_router_tiles, _gen_expert_tiles(), topk=prof.moe_topk, router_tile_e=e_tile
        )
    streamer.synchronize_compute_to_current()
    return y_moe


def stream_1pass_passthrough_ffn_v80(
    reader: LazySafetensorsReaderV80,
    streamer: DoubleBufferedGPUStreamerV80,
    writer: StreamingSafetensorsWriterV80,
    *,
    pfx: str,
    x_mlp_t: Tensor,
    x_mlp_s: Tensor,
    prof: ModelProfileV80,
    f_tile: int,
    compute_dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Stream 1-pass passthrough FFN (keep_ratio=1.0) directly from SSD through GPU to staged shards."""
    n_cal = x_mlp_t.shape[0]
    gemm_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
    x_tg, x_sg = x_mlp_t.to(gemm_dt), x_mlp_s.to(gemm_dt)
    y_t64 = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=device)
    y_s64 = torch.zeros((n_cal, prof.hidden_dim), dtype=torch.float64, device=device)
    g_off = u_off = 0
    sf = 0
    for f0 in range(0, prof.ffn_dim, f_tile):
        nf = min(f_tile, prof.ffn_dim - f0)
        hb0 = streamer.acquire_host_in_slot(sf)
        h_wg = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.gate_proj.weight", f0, nf, 0, prof.hidden_dim, hb0)
        with streamer.use_input_slot(sf, h_wg) as gv:
            g_wg = gv.to(compute_dtype).clone()
        sf += 1
        hb1 = streamer.acquire_host_in_slot(sf)
        h_wu = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.up_proj.weight", f0, nf, 0, prof.hidden_dim, hb1)
        with streamer.use_input_slot(sf, h_wu) as gv:
            g_wu = gv.to(compute_dtype).clone()
        sf += 1
        hb2 = streamer.acquire_host_in_slot(sf)
        h_wd = reader.read_slice_2d_into_buffer(f"{pfx}.mlp.down_proj.weight", 0, prof.hidden_dim, f0, nf, hb2)
        with streamer.use_input_slot(sf, h_wd) as gv:
            g_wd = gv.to(compute_dtype).clone()
        sf += 1
        wgg, wug, wdg = g_wg.to(gemm_dt), g_wu.to(gemm_dt), g_wd.to(gemm_dt)
        pt_key = ("ffn_pt", n_cal, prof.hidden_dim, nf, str(gemm_dt))
        yt_blk, ys_blk = streamer.graph_cache.run(
            pt_key,
            (x_tg, x_sg, wgg, wug, wdg),
            lambda _xt, _xs, _wg, _wu, _wd: (
                ((F.silu(_xt @ _wg.transpose(0, 1)) * (_xt @ _wu.transpose(0, 1))) @ _wd.transpose(0, 1)).to(
                    torch.float64
                ),
                ((F.silu(_xs @ _wg.transpose(0, 1)) * (_xs @ _wu.transpose(0, 1))) @ _wd.transpose(0, 1)).to(
                    torch.float64
                ),
            ),
        )
        y_t64 = y_t64 + yt_blk
        y_s64 = y_s64 + ys_blk
        for ename, gt, ov in (
            (f"{pfx}.mlp.gate_proj.weight", g_wg, g_off),
            (f"{pfx}.mlp.up_proj.weight", g_wu, u_off),
        ):
            streamer.enqueue_output_write(
                sf,
                gt,
                lambda hb, nb, _en=ename, _ov=ov: writer.write_tensor_bytes_from_staging(
                    _en, hb, nb, byte_offset_in_tensor=_ov, prevalidated_finite=True
                ),
            )
            sf += 1
        streamer.enqueue_output_write(
            sf,
            g_wd,
            lambda hb, _nb, _f0=f0, _nf=nf: writer.write_strided_2d_tile_from_staging(
                f"{pfx}.mlp.down_proj.weight",
                hb,
                rows=prof.hidden_dim,
                cols=_nf,
                col_start=_f0,
                total_cols=prof.ffn_dim,
                prevalidated_finite=True,
            ),
        )
        sf += 1
        streamer.drain_outputs()
        g_off += g_wg.numel() * g_wg.element_size()
        u_off += g_wu.numel() * g_wu.element_size()
    return y_t64.to(compute_dtype), y_s64.to(compute_dtype)
