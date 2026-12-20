# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Optimal 3-tier ``SSD -> pinned RAM -> double-buffered 3-stream GPU`` streaming transpiler."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.ooc_streaming.config import (
    OOCTranspileConfigV80,
    _ActivationSpillStoreV80,
    _extract_checkpoint_semantics_v80,
    _publish_staged_checkpoint_atomically_v80,
    _validate_checkpoint_tensor_inventory_v80,
    _validate_input_ids_v80,
    parse_model_profile_from_config_json_v80,
)
from chord_v80.ooc_streaming.kernels import _rms_norm_device_v80
from chord_v80.ooc_streaming.layer_ops import _ffn_candidate_width_grid
from chord_v80.ooc_streaming.ledger import SCHEMA_VERSION_V80, _validate_int, page_align_bytes
from chord_v80.ooc_streaming.planner import HardwareProfileV80, TileBudgetPlannerV80
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.safetensors_writer import StreamingSafetensorsWriterV80
from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80
from chord_v80.ooc_streaming.transpiler_helpers import build_ooc_provenance_v80
from chord_v80.ooc_streaming.transpiler_ops import (
    compile_vocab_and_build_staged_head_v80,
    write_tensor_chunked_via_streamer_v80,
)
from chord_v80.ooc_streaming.transpiler_schedules import run_1pass_schedule_v80, run_2pass_schedule_v80
from chord_v80.ooc_streaming.triton_ooc_kernels import make_triton_kl_tile_hooks_v80
from chord_v80.ooc_streaming.vocab_kernels import (
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    fit_terminal_rms_gain_streamed_v80,
)


class StreamingOOCTranspilerV80:
    """Optimal 3-tier SSD -> pinned RAM -> double-buffered 3-stream GPU streaming transpiler."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        output_dir: str | Path,
        *,
        cfg: OOCTranspileConfigV80,
        hw: HardwareProfileV80,
        device: torch.device,
        compute_dtype: torch.dtype | None = None,
        pread_fn: Callable[[int, int, int], bytes] = os.pread,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        cfg.validate()
        hw.validate()
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        if (
            self.checkpoint_dir == self.output_dir
            or self.checkpoint_dir in self.output_dir.parents
            or self.output_dir in self.checkpoint_dir.parents
        ):
            raise ValueError(
                f"output_dir ({self.output_dir}) must not equal or overlap checkpoint_dir ({self.checkpoint_dir})"
            )
        self.cfg = cfg
        self.hw = hw
        self.device = device
        self.compute_dtype = compute_dtype
        self._pread_fn = pread_fn
        self._preadv_fn = preadv_fn
        self._pwritev_fn = pwritev_fn

    def run(
        self,
        input_ids: Tensor,
        *,
        doc_ids: Tensor | None = None,
        work_bytes_override: int | None = None,
        cache_cap_override: int | None = None,
        slot_bytes_override: int | None = None,
        f_tile_override: int | None = None,
        e_tile_override: int | None = None,
        c_v_override: int | None = None,
        calibration_source: str = "caller_tensor",
        hf_model_label: str | None = None,
        mode_label: str = "ooc_transpile",
    ) -> dict[str, Any]:
        """Execute full out-of-core streaming transpilation with atomic staged publication."""
        t0 = time.perf_counter()

        with LazySafetensorsReaderV80(
            self.checkpoint_dir,
            host_cache_bytes=0,
            pread_fn=self._pread_fn,
            preadv_fn=self._preadv_fn,
        ) as probe_reader:
            total_w_in = probe_reader.total_weight_bytes
            emb_meta = probe_reader.meta("model.embed_tokens.weight")
            raw_dtype = emb_meta.torch_dtype
            elem_b = emb_meta.elem_bytes
            tensor_names = set(probe_reader.entries.keys())

        compute_dtype = self.compute_dtype or raw_dtype
        out_elem_b = compute_dtype.itemsize
        prof, raw_cfg = parse_model_profile_from_config_json_v80(
            self.checkpoint_dir / "config.json",
            total_w_in_bytes=total_w_in,
            weight_elem_bytes=elem_b,
            out_elem_bytes=out_elem_b,
        )
        sem = _extract_checkpoint_semantics_v80(raw_cfg, self.cfg)
        has_lm_head, lm_head_name = _validate_checkpoint_tensor_inventory_v80(tensor_names, prof, sem)

        clean_input_ids = _validate_input_ids_v80(input_ids, prof.vocab_size)
        bsz, seq_len = clean_input_ids.shape
        n_cal = bsz * seq_len

        plan = TileBudgetPlannerV80().plan(
            prof,
            self.hw,
            n_cal=n_cal,
            min_microbatch=seq_len,
            work_bytes_override=work_bytes_override,
        )
        f_tile = (
            _validate_int(f_tile_override, "f_tile_override", min_val=1, max_val=prof.ffn_dim)
            if f_tile_override is not None
            else plan.f_tile
        )
        e_tile = (
            _validate_int(e_tile_override, "e_tile_override", min_val=1, max_val=max(1, prof.num_experts))
            if e_tile_override is not None
            else plan.e_tile
        )
        c_v = (
            _validate_int(c_v_override, "c_v_override", min_val=1, max_val=prof.vocab_size - 1)
            if c_v_override is not None
            else plan.c_v
        )
        slots = plan.slots
        microbatch_m = plan.microbatch_m

        max_eb = max(elem_b, out_elem_b)
        max_single_tile = max(
            prof.mixer_bytes(max_eb),
            prof.ffn_tile_bytes(f_tile, max_eb) // 3,
            prof.vocab_tile_bytes(c_v, max_eb),
            (e_tile * prof.expert_bytes(max_eb) // 3) if prof.num_experts > 0 else 0,
            prof.hidden_dim * prof.hidden_dim * max_eb,
            4096,
        )
        slot_bytes = (
            _validate_int(slot_bytes_override, "slot_bytes_override", min_val=max_single_tile)
            if slot_bytes_override is not None
            else page_align_bytes(max(plan.slot_p_bytes, max_single_tile))
        )

        arena_host_bytes = 2 * slots * slot_bytes
        max_legal_cache = max(0, self.hw.ram_cap_bytes - arena_host_bytes - self.hw.host_os_overhead_bytes)
        if cache_cap_override is not None:
            cache_cap = _validate_int(cache_cap_override, "cache_cap_override", min_val=0)
            if cache_cap > max_legal_cache:
                raise ValueError(
                    f"cache_cap_override={cache_cap} B exceeds remaining host RAM budget {max_legal_cache} B"
                )
        else:
            cache_cap = min(plan.host_cache_cap_bytes, max_legal_cache)

        use_spill = self.cfg.force_activation_spill or plan.activation_spill_needed
        streamer = DoubleBufferedGPUStreamerV80(
            slot_bytes=slot_bytes,
            device=self.device,
            slots=slots,
            vram_cap_bytes=self.hw.vram_cap_bytes,
            ram_cap_bytes=self.hw.ram_cap_bytes,
        )
        # Live VRAM guard for vocab_kernels working buffers (W+W32+w64+w_c+w_c^2+6 logits) + CUDAGraph (B12)
        vocab_live_b = c_v * prof.hidden_dim * (elem_b + 4 + 24) + 6 * n_cal * c_v * 8
        graph_static_b = 4 * prof.mixer_bytes(compute_dtype.itemsize)
        streamer.record_live_bytes(vocab_live_b + graph_static_b, cache_cap)

        doc_dev = doc_ids.to(device=self.device) if doc_ids is not None else None
        width_grid, default_keep = _ffn_candidate_width_grid(prof.ffn_dim, self.cfg.ffn_keep_ratio)
        is_moe = prof.num_experts > 0
        f_exp_keep = (
            max(1, min(prof.expert_ffn_dim, int(round(prof.expert_ffn_dim * self.cfg.ffn_keep_ratio))))
            if is_moe
            else 0
        )
        r_eff_vocab = min(self.cfg.vocab_tail_rank, prof.hidden_dim) if self.cfg.vocab_tail_rank > 0 else 0
        v_head_eff = min(self.cfg.vocab_head_size, prof.vocab_size) if self.cfg.vocab_tail_rank > 0 else prof.vocab_size

        act_frame_b_pre = n_cal * prof.hidden_dim * compute_dtype.itemsize
        est_spill_bytes = (
            (act_frame_b_pre * (prof.num_layers if self.cfg.schedule == "1pass" else 1)) if use_spill else 0
        )
        est_meta_bytes = (
            len(json.dumps(raw_cfg, indent=2, sort_keys=True).encode("utf-8")) + 128 * len(tensor_names) + 10_240
        )
        if est_spill_bytes + est_meta_bytes >= self.hw.disk_cap_bytes:
            raise OSError(
                f"Estimated metadata+spill disk overhead ({est_spill_bytes + est_meta_bytes} B) "
                f"exceeds disk_cap_bytes ({self.hw.disk_cap_bytes} B) before staging"
            )
        shard_disk_cap = self.hw.disk_cap_bytes - est_spill_bytes - est_meta_bytes

        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=".chord_v80_stage_", dir=str(self.output_dir.parent)))
        spill_store: _ActivationSpillStoreV80 | None = None
        reader: LazySafetensorsReaderV80 | None = None
        writer: StreamingSafetensorsWriterV80 | None = None
        compute_stack = contextlib.ExitStack()

        try:
            compute_stack.enter_context(streamer.compute_context())
            reader = LazySafetensorsReaderV80(
                self.checkpoint_dir,
                host_cache_bytes=cache_cap,
                pread_fn=self._pread_fn,
                preadv_fn=self._preadv_fn,
            )
            if use_spill:
                spill_store = _ActivationSpillStoreV80(
                    stage_dir, preadv_fn=self._preadv_fn, pwritev_fn=self._pwritev_fn
                )
            writer = StreamingSafetensorsWriterV80(
                stage_dir,
                max_shard_bytes=self.cfg.max_shard_bytes,
                max_disk_bytes=shard_disk_cap,
                metadata={"schema_version": SCHEMA_VERSION_V80, "schedule": self.cfg.schedule},
                pwritev_fn=self._pwritev_fn,
            )

            def _iter_lm_head_tiles(*, allow_cache: bool = True) -> Iterator[tuple[int, int, Tensor]]:
                assert reader is not None
                for slot_lm, r0 in enumerate(range(0, prof.vocab_size, c_v)):
                    nr = min(c_v, prof.vocab_size - r0)
                    hb = streamer.acquire_host_in_slot(slot_lm)
                    h_lm = reader.read_slice_2d_into_buffer(
                        lm_head_name, r0, nr, 0, prof.hidden_dim, hb, allow_cache=allow_cache
                    )
                    with streamer.use_input_slot(slot_lm, h_lm) as g_lm:
                        g_tile = g_lm.to(compute_dtype).clone()
                    streamer.synchronize_compute_to_current()
                    yield (r0, r0 + nr, g_tile)

            def _fetch_lm_head_tile(v0: int, v1: int) -> Tensor:
                assert reader is not None
                hb = streamer.acquire_host_in_slot(0)
                h_lm = reader.read_slice_2d_into_buffer(lm_head_name, v0, v1 - v0, 0, prof.hidden_dim, hb)
                with streamer.use_input_slot(0, h_lm) as g_lm:
                    g_tile = g_lm.to(compute_dtype).clone()
                streamer.synchronize_compute_to_current()
                return g_tile

            init_widths: list[int] = [f_exp_keep if is_moe else default_keep] * prof.num_layers
            ids_chk_dev = clean_input_ids.to(device=self.device, dtype=torch.long)
            obs_init_ok = (ids_chk_dev >= 0).all() & (ids_chk_dev < prof.vocab_size).all()
            rms_gain_accepted_t = torch.zeros((), dtype=torch.bool, device=self.device)
            rms_kl_before_t = torch.zeros((), dtype=torch.float64, device=self.device)
            rms_kl_after_t = torch.zeros((), dtype=torch.float64, device=self.device)

            if self.cfg.schedule == "1pass":
                sched_out = run_1pass_schedule_v80(
                    reader,
                    streamer,
                    writer,
                    spill_store,
                    clean_input_ids=clean_input_ids,
                    doc_dev=doc_dev,
                    prof=prof,
                    sem=sem,
                    cfg=self.cfg,
                    tensor_names=tensor_names,
                    chosen_widths=init_widths,
                    has_lm_head=has_lm_head,
                    v_head_eff=v_head_eff,
                    r_eff_vocab=r_eff_vocab,
                    c_v=c_v,
                    f_tile=f_tile,
                    e_tile=e_tile,
                    microbatch_m=microbatch_m,
                    compute_dtype=compute_dtype,
                    device=self.device,
                    obs_all_ok_t=obs_init_ok,
                )
            else:
                sched_out = run_2pass_schedule_v80(
                    reader,
                    streamer,
                    writer,
                    spill_store,
                    _iter_lm_head_tiles,
                    clean_input_ids=clean_input_ids,
                    doc_dev=doc_dev,
                    prof=prof,
                    sem=sem,
                    cfg=self.cfg,
                    tensor_names=tensor_names,
                    width_grid=width_grid,
                    default_keep=default_keep,
                    chosen_widths=init_widths,
                    has_lm_head=has_lm_head,
                    v_head_eff=v_head_eff,
                    r_eff_vocab=r_eff_vocab,
                    c_v=c_v,
                    f_tile=f_tile,
                    e_tile=e_tile,
                    microbatch_m=microbatch_m,
                    compute_dtype=compute_dtype,
                    device=self.device,
                    obs_all_ok_t=obs_init_ok,
                )

            norm_w: Tensor = sched_out["norm_w"]
            h_tea_final: Tensor = sched_out["h_tea_final"]
            h_stu_pre: Tensor = sched_out["h_stu_pre"]
            chosen_widths: list[int] = sched_out["chosen_widths"]
            min_dist_t: Tensor = sched_out["min_dist_t"]
            dp_ok_t: Tensor = sched_out["dp_ok_t"]
            obs_all_ok_t: Tensor = sched_out["obs_all_ok_t"]
            layer_eff_ridge_p1: list[Tensor] = sched_out["layer_eff_ridge_p1"]
            layer_eff_ridge_commit: list[Tensor] = sched_out["layer_eff_ridge_commit"]

            vocab_stage = compile_vocab_and_build_staged_head_v80(
                streamer,
                writer,
                _iter_lm_head_tiles,
                _fetch_lm_head_tile,
                prof=prof,
                has_lm_head=has_lm_head,
                v_head_eff=v_head_eff,
                r_eff_vocab=r_eff_vocab,
                c_v=c_v,
                jacobi_sweeps=self.cfg.jacobi_sweeps,
                compute_dtype=compute_dtype,
                device=self.device,
                preadv_fn=self._preadv_fn,
            )
            eig_ok_t = vocab_stage["eig_ok_t"]
            staged_head_bytes_read = vocab_stage["staged_head_bytes_read"]
            staged_head_preadv_calls = vocab_stage["staged_head_preadv_calls"]
            _iter_deployed_head_tiles = vocab_stage["iter_deployed_head_tiles"]
            _deployed_logit_fn = vocab_stage["deployed_logit_fn"]

            norm_w_out = norm_w
            kld_cert: dict[str, Tensor] | None = None
            if self.cfg.fit_terminal_rms_gain:
                (
                    norm_w_out,
                    rms_gain_accepted_t,
                    rms_kl_before_t,
                    rms_kl_after_t,
                    kld_cert,
                ) = fit_terminal_rms_gain_streamed_v80(
                    h_tea_final,
                    h_stu_pre,
                    norm_w,
                    _iter_lm_head_tiles,
                    _fetch_lm_head_tile,
                    vocab_size=prof.vocab_size,
                    chunk_v=c_v,
                    rms_eps=sem.rms_norm_eps,
                    student_logit_tile_fn=_deployed_logit_fn if r_eff_vocab > 0 else None,
                    student_vocab_tile_iter_fn=_iter_deployed_head_tiles if r_eff_vocab > 0 else None,
                    return_cert=True,
                )
            write_tensor_chunked_via_streamer_v80(streamer, writer, "model.norm.weight", norm_w_out)
            h_stu_final = _rms_norm_device_v80(h_stu_pre, norm_w_out, eps=sem.rms_norm_eps)

            spill_rd_calls = spill_store.preadv_calls if spill_store is not None else 0
            spill_wr_calls = spill_store.pwritev_calls if spill_store is not None else 0
            compile_bytes_read_ssd = reader.bytes_read_ssd + staged_head_bytes_read[0]
            compile_bytes_served_cache = reader.bytes_served_cache
            compile_preadv_calls = reader.preadv_calls + staged_head_preadv_calls[0] + spill_rd_calls

            if kld_cert is None:
                p1_hook, p2_hook = make_triton_kl_tile_hooks_v80(self.device)
                kld_cert = exact_vocab_tiled_kl_and_ooc29_cert_v80(
                    lambda v0, v1: (
                        h_tea_final @ _fetch_lm_head_tile(v0, v1).transpose(0, 1),
                        _deployed_logit_fn(h_stu_final, v0, v1),
                        None,
                    ),
                    num_tokens=n_cal,
                    vocab_size=prof.vocab_size,
                    chunk_v=c_v,
                    device=self.device,
                    pass1_tile_fn=p1_hook,
                    pass2_tile_fn=p2_hook,
                )

            obs_all_ok = bool(obs_all_ok_t.detach().cpu().item())
            eig_ok = bool(eig_ok_t.detach().cpu().item())
            dp_ok = bool(dp_ok_t.detach().cpu().item())
            dp_min_distortion = float(min_dist_t.detach().cpu().item()) if dp_ok else 0.0
            kld_all_finite = bool(kld_cert["all_finite"].detach().cpu().item())
            kld_sandwich_ok = bool(kld_cert["ts_sandwich_ok"].detach().cpu().item())

            if not (obs_all_ok and eig_ok and dp_ok and kld_all_finite and kld_sandwich_ok):
                raise RuntimeError(
                    f"Fail-closed checkpoint publication aborted due to numerical verification failure: "
                    f"obs_all_ok={obs_all_ok}, eig_ok={eig_ok}, dp_ok={dp_ok}, "
                    f"kld_all_finite={kld_all_finite}, kld_sandwich_ok={kld_sandwich_ok}"
                )

            write_info = writer.finalize(write_index_always=True)

            out_cfg = dict(raw_cfg)
            out_cfg["chord_v80_transpiled"] = True
            out_cfg["chord_v80_schedule"] = self.cfg.schedule
            out_cfg["chord_v80_ffn_widths"] = chosen_widths
            out_cfg["chord_v80_vocab_head_size"] = v_head_eff
            out_cfg["chord_v80_vocab_tail_rank"] = r_eff_vocab
            out_cfg["chord_v80_rms_norm_eps"] = sem.rms_norm_eps
            out_cfg["chord_v80_rope_theta"] = sem.rope_theta
            out_cfg["chord_v80_rope_linear_factor"] = sem.rope_linear_factor
            (stage_dir / "config.json").write_text(
                dumps_strict_rfc8259(out_cfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            full_provenance = build_ooc_provenance_v80(
                device=self.device,
                dataset_name=calibration_source,
                split="calibration",
                domain="ooc_transpilation",
                token_count=n_cal,
                n_docs=bsz,
                seeds={"transpile_seed": self.cfg.seed},
                student_path_label=f"ooc_v80_{self.cfg.schedule}",
                teacher_config=raw_cfg,
                student_config=out_cfg,
            )

            write_info_published = dict(write_info)
            write_info_published["output_dir"] = str(self.output_dir)
            write_info_published["index_path"] = str(self.output_dir / "model.safetensors.index.json")

            report: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION_V80,
                "mode": mode_label,
                "hf_model": hf_model_label,
                "resolved_checkpoint_dir": str(self.checkpoint_dir),
                "calibration_source": calibration_source,
                "schedule": self.cfg.schedule,
                "device": str(self.device),
                "compute_dtype": str(compute_dtype),
                "checkpoint_semantics": asdict(sem),
                "model_profile": asdict(prof),
                "tile_plan": asdict(plan),
                "effective_tiles": {
                    "microbatch_m": microbatch_m,
                    "f_tile": f_tile,
                    "e_tile": e_tile,
                    "c_v": c_v,
                    "slots": slots,
                    "slot_bytes": slot_bytes,
                    "cache_cap_bytes": cache_cap,
                    "activation_spill_used": spill_store is not None,
                },
                "chosen_ffn_widths": chosen_widths,
                "effective_ridge_mu": {
                    "base_ridge_mu": float(self.cfg.ridge_mu),
                    "ridge_rel_floor": float(self.cfg.ridge_rel_floor),
                    "pass1_per_layer": [float(t.detach().cpu().item()) for t in layer_eff_ridge_p1],
                    "commit_per_layer": [float(t.detach().cpu().item()) for t in layer_eff_ridge_commit],
                },
                "dp_min_distortion": dp_min_distortion,
                "obs_all_ok": obs_all_ok,
                "eig_ok": eig_ok,
                "dp_ok": dp_ok,
                "terminal_rms_gain": {
                    "accepted": bool(rms_gain_accepted_t.detach().cpu().item()),
                    "kl_before": float(rms_kl_before_t.detach().cpu().item()),
                    "kl_after": float(rms_kl_after_t.detach().cpu().item()),
                },
                "kld_cert": {
                    "kl_ts": float(kld_cert["kl_ts"].detach().cpu().item()),
                    "kl_ts_lb": float(kld_cert["kl_ts_lb"].detach().cpu().item()),
                    "kl_ts_ub": float(kld_cert["kl_ts_ub"].detach().cpu().item()),
                    "ts_sandwich_ok": kld_sandwich_ok,
                    "all_finite": kld_all_finite,
                },
                "io_accounting": {
                    "total_w_in_bytes": total_w_in,
                    "compile_bytes_read_ssd": compile_bytes_read_ssd,
                    "compile_bytes_served_cache": compile_bytes_served_cache,
                    "compile_preadv_calls": compile_preadv_calls,
                    "compile_ssd_read_ratio": compile_bytes_read_ssd / float(max(1, total_w_in)),
                    "total_bytes_read_ssd_incl_eval": reader.bytes_read_ssd + staged_head_bytes_read[0],
                    "staged_head_bytes_read_ssd": staged_head_bytes_read[0],
                    "bytes_served_cache": reader.bytes_served_cache,
                    "preadv_calls": reader.preadv_calls + staged_head_preadv_calls[0] + spill_rd_calls,
                    "staged_head_preadv_calls": staged_head_preadv_calls[0],
                    "bytes_written_payload": write_info["bytes_written_payload"],
                    "bytes_written_headers": write_info["bytes_written_headers"],
                    "pwritev_calls": write_info["pwritev_calls"] + spill_wr_calls,
                    "activation_spill_write_bytes": spill_store.bytes_spilled_write if spill_store is not None else 0,
                    "activation_spill_read_bytes": spill_store.bytes_spilled_read if spill_store is not None else 0,
                    "activation_spill_pwritev_calls": spill_wr_calls,
                    "activation_spill_preadv_calls": spill_rd_calls,
                    "peak_gpu_bytes": streamer.peak_gpu_bytes,
                    "peak_pinned_bytes": streamer.peak_pinned_bytes,
                    "vram_cap_bytes": self.hw.vram_cap_bytes,
                    "ram_cap_bytes": self.hw.ram_cap_bytes,
                    "disk_cap_bytes": self.hw.disk_cap_bytes,
                },
                "output_checkpoint": write_info_published,
                "elapsed_seconds": time.perf_counter() - t0,
                "provenance": full_provenance,
            }
            manifest_json = dumps_strict_rfc8259(report, indent=2, sort_keys=True) + "\n"
            atomic_write_text(stage_dir / "chord_manifest.json", manifest_json)

            total_staged_disk_bytes = sum(p.stat().st_size for p in stage_dir.iterdir() if p.is_file())
            if total_staged_disk_bytes > self.hw.disk_cap_bytes:
                raise OSError(
                    f"Total staged checkpoint + spill bytes ({total_staged_disk_bytes} B) exceeds "
                    f"disk_cap_bytes ({self.hw.disk_cap_bytes} B)"
                )

            if spill_store is not None:
                spill_store.close()
                spill_store = None

            _publish_staged_checkpoint_atomically_v80(stage_dir, self.output_dir)
            return report
        except Exception:
            if writer is not None:
                writer.close_abort()
            raise
        finally:
            streamer.graph_cache.clear()
            compute_stack.close()
            if reader is not None:
                reader.close()
            if spill_store is not None:
                spill_store.close()
            shutil.rmtree(stage_dir, ignore_errors=True)
