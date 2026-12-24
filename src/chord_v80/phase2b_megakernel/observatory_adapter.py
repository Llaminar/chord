# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Phase 2B #66 v2 Observatory Adapter: Native 1M HF Configs, 3-Arm Runner & White-Box Diagnostics."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.phase2b_megakernel import megakernel_ops as _mops
from chord_v80.phase2b_megakernel import qwen2_adapter as _q2a
from chord_v80.phase2b_megakernel.config import Phase2BMegakernelConfigV80
from chord_v80.phase2b_megakernel.hub_calibrator import (
    M69CalibrationReportV80,
    calibrate_hub_heads_m69,
    calibrate_kv_anchor_and_basis_v80,
)
from chord_v80.phase2b_megakernel.m67_m68_cert import _M68_SYM_DIM_V80, allocate_kkt_head_b_open_v80
from chord_v80.phase2b_megakernel.observatory_probe import (
    HFLongContextSpecV80,
    collect_phase2b_whitebox_probe_v80,
    format_observatory_l4_commands_v80,
    inspect_hf_long_context_config_v80,
)

__all__ = [
    "HFLongContextSpecV80", "Phase2BObservatoryAdapterV80", "VALID_OBSERVATORY_ARMS_V80",
    "collect_phase2b_whitebox_probe_v80", "format_observatory_l4_commands_v80",
    "inspect_hf_long_context_config_v80", "load_hf_model_for_observatory_v80",
    "main", "recommend_prefill_chunk_v80",
]

VALID_OBSERVATORY_ARMS_V80: tuple[str, ...] = (
    "phase2b_sparse", "phase2b_m67_m68", "phase2b_m69_calibrated",
    "anchor_centered_int8_kv", "exact_int8_kv", "exact_bf16",
)


def recommend_prefill_chunk_v80(context_len: int, explicit_chunk: int = 0) -> int | None:
    """Pick an L4-safe prefill chunk size (zero OOM on 8K->128K, overridable via ``explicit_chunk``)."""
    if int(explicit_chunk) > 0:
        return int(explicit_chunk)
    return 1024 if int(context_len) > 65536 else (2048 if int(context_len) > 16384 else None)


def load_hf_model_for_observatory_v80(
    model_id: str, *, target_context_len: int, device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16, yarn_factor: float = 0.0, trust_remote_code: bool = False,
) -> tuple[Any, Any, HFLongContextSpecV80]:
    """Load any HF causal LM + tokenizer natively (1M native preserved; YaRN only if needed & requested)."""
    transformers = importlib.import_module("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    hf_cfg = transformers.AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    spec = inspect_hf_long_context_config_v80(hf_cfg)
    if float(yarn_factor) > 1.0 and (
        spec.max_position_embeddings <= 0 or int(target_context_len) > spec.max_position_embeddings
    ):
        raw_rp = getattr(hf_cfg, "rope_parameters", None)
        yarn_rp: dict[str, Any] = {
            **(dict(raw_rp) if isinstance(raw_rp, Mapping) else {}),
            "rope_type": "yarn", "factor": float(yarn_factor),
            "original_max_position_embeddings": max(1, spec.max_position_embeddings),
            "rope_theta": float(spec.rope_theta),
        }
        setattr(hf_cfg, "rope_parameters" if hasattr(hf_cfg, "rope_parameters") else "rope_scaling", yarn_rp)
        spec = inspect_hf_long_context_config_v80(hf_cfg)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, config=hf_cfg, dtype=dtype, attn_implementation="sdpa", trust_remote_code=trust_remote_code
    ).to(torch.device(device))
    model.eval()
    return model, tok, spec


def _normalize_eos_ids_v80(eos_token_id: int | Sequence[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    return {int(eos_token_id)} if isinstance(eos_token_id, int) else {int(x) for x in eos_token_id}


def _strip_left_padding_b1_v80(input_ids: Tensor, attention_mask: Tensor | None) -> Tensor:
    if input_ids.ndim != 2 or int(input_ids.size(0)) != 1:
        raise ValueError(f"Phase2BObservatoryAdapterV80 expects batch=1 [1, T], got {tuple(input_ids.shape)}")
    if attention_mask is None:
        return input_ids
    mask = attention_mask[0].to(dtype=torch.bool)
    if bool(mask.all().item()):
        return input_ids
    active = input_ids[0][mask]
    return active.unsqueeze(0) if int(active.numel()) > 0 else input_ids[:, -1:]


class _ArmTimerV80:
    """Unified CUDA-event / perf_counter timer so all 3 arms share 1 tested telemetry path."""

    def __init__(self, dev: torch.device) -> None:
        self.dev = dev
        self.use_ev = dev.type == "cuda" and torch.cuda.is_available()
        self._ev0, self._ev1, self._t0, self._t1 = None, None, 0.0, 0.0
        if self.use_ev:
            torch.cuda.reset_peak_memory_stats(dev)
            self._ev0, self._ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            self._ev0.record()
        else:
            self._t0 = time.perf_counter()

    def mark_prefill_done(self) -> None:
        if self.use_ev:
            self._ev1.record()  # type: ignore[union-attr]
        else:
            self._t1 = time.perf_counter()

    def finish(
        self, gen: list[Tensor], *, state_bytes: int, launches_per_layer: int, total_graph_nodes: int,
        prefill_backend: str | None = None,
    ) -> dict[str, Any]:
        if self.use_ev:
            ev2 = torch.cuda.Event(True)
            ev2.record()
            torch.cuda.synchronize(self.dev)
            pf_ms = float(self._ev0.elapsed_time(self._ev1))  # type: ignore[union-attr]
            dec_ms = max(1.0e-6, float(self._ev1.elapsed_time(ev2)))  # type: ignore[union-attr]
            peak_gib = float(torch.cuda.max_memory_allocated(self.dev)) / float(1024**3)
        else:
            pf_ms = max(1.0e-6, (self._t1 - self._t0) * 1.0e3)
            dec_ms, peak_gib = max(1.0e-6, (time.perf_counter() - self._t1) * 1.0e3), 0.0
        gen_ids = torch.cat(gen, dim=1)
        out: dict[str, Any] = {
            "generated_ids": gen_ids,
            "gen_lengths": torch.tensor([int(gen_ids.size(1))], device=gen_ids.device, dtype=torch.int64),
            "prefill_ms": pf_ms, "decode_ms": dec_ms,
            "decode_tok_per_s": float(max(0, int(gen_ids.size(1)) - 1)) / (dec_ms / 1.0e3),
            "peak_vram_gib": peak_gib, "state_vram_gib": float(state_bytes) / float(1024**3),
            "launches_per_layer": int(launches_per_layer), "decode_launches_per_layer": int(launches_per_layer),
            "total_graph_nodes": int(total_graph_nodes),
        }
        if prefill_backend is not None:
            out["prefill_backend"] = str(prefill_backend)
        return out


class Phase2BObservatoryAdapterV80:
    """Unified 5-arm adapter (`m66`, `m67_m68`, `m69_calibrated`, `exact_int8_kv`, `exact_bf16`) for Observatory."""

    def __init__(
        self, model: Any, tokenizer: Any, *, max_seq_len: int, kv_quant: str = "int8", b_open: int = 32,
        beam_width: int = 4, max_splits: int = 112, t_cross: int = 4096, min_cross_level: int = 4,
        force_sparse: bool = True, max_regs: int = 80, use_cuda_megakernel: bool = True,
        use_cuda_graph: bool = True, prefill_chunk: int = 0, head_b_open: Tensor | Sequence[int] | None = None,
        release_source_qkv: bool = True, envelope_mode: str = "m66", tail_eps: float = 0.05,
        bennett_closed_cells: bool = True, cal_n_probes: int = 16, cal_context_len: int = 1024,
        cal_delta: float = 0.05, cal_b_min: int = 4, cal_b_max: int = 96, cal_seed: int = 20260919,
        prefill_force_sparse: bool = False, m67_hybrid_routing: bool = False,
        exact_prefill_backend: str = "sdpa_exact_kv",
    ) -> None:
        self.model, self.tokenizer, self.spec = model, tokenizer, inspect_hf_long_context_config_v80(model.config)
        self.prefill_chunk, self.release_source_qkv = int(prefill_chunk), bool(release_source_qkv)
        self.prefill_force_sparse, self._head_b_open_arg, self._source_qkv_released = (
            bool(prefill_force_sparse), head_b_open, False
        )
        self._runner: _q2a.Phase2BQwen2RunnerV80 | None = None
        self.cal_n_probes, self.cal_context_len, self.cal_seed = int(cal_n_probes), int(cal_context_len), int(cal_seed)
        self.cal_delta, self.cal_b_min, self.cal_b_max = float(cal_delta), int(cal_b_min), int(cal_b_max)
        self._m69_report: M69CalibrationReportV80 | None = None
        self._m69_active, self._base_head_b_open_2d = False, None
        self._base_wk_bases: list[Tensor] | None = None
        self._anchor_cal: dict[str, Any] | None = None
        self.base_config = Phase2BMegakernelConfigV80(
            max_seq_len=max(int(max_seq_len), 256), min_cross_level=int(min_cross_level), b_open=int(b_open),
            beam_width=int(beam_width), max_splits=int(max_splits), t_cross=int(t_cross),
            force_sparse=bool(force_sparse), kv_quant=str(kv_quant), max_regs=int(max_regs),
            use_cuda_megakernel=bool(use_cuda_megakernel), use_cuda_graph=bool(use_cuda_graph),
            envelope_mode=str(envelope_mode), tail_eps=float(tail_eps),
            bennett_closed_cells=bool(bennett_closed_cells), m67_hybrid_routing=bool(m67_hybrid_routing),
            exact_prefill_backend=str(exact_prefill_backend),
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def ensure_phase2b_runner(self, *, envelope_mode: str | None = None) -> _q2a.Phase2BQwen2RunnerV80:
        want = self.base_config.envelope_mode if envelope_mode is None else str(envelope_mode)
        if self._runner is None:
            dev, raw = self.device, self._head_b_open_arg
            hbo_t = None if raw is None else (
                raw.to(device=dev, dtype=torch.int32)
                if isinstance(raw, Tensor) else torch.tensor(list(raw), device=dev, dtype=torch.int32)
            )
            cfg0 = dataclasses.replace(self.base_config, envelope_mode=want)
            self._runner = _q2a.Phase2BQwen2RunnerV80(
                self.model, cfg0, batch_size=1, head_b_open=hbo_t, release_source_qkv=self.release_source_qkv,
            )
            if self.release_source_qkv:
                self._source_qkv_released = True
        elif self._runner.config.envelope_mode != want:
            if want == "m67_m68":
                for st in self._runner.states:
                    if st.envelope_mode != "m67_m68":
                        z = (st.batch_size, st.num_kv_heads, st.n_nodes)
                        st.pair_r = torch.zeros((*z, st.head_dim // 2), device=st.device, dtype=st.kv_dtype)
                        st.pair_rho = torch.zeros((*z, st.head_dim // 2), device=st.device, dtype=st.kv_dtype)
                        st.cov_proj = torch.zeros((*z, _M68_SYM_DIM_V80), device=st.device, dtype=st.acc_dtype)
                        st.var_perp = torch.zeros(z, device=st.device, dtype=st.acc_dtype)
                        st.envelope_mode = "m67_m68"
            new_cfg = dataclasses.replace(self._runner.config, envelope_mode=want)
            self._runner.config = new_cfg
            self._runner.graph_runner.config = new_cfg
            self._runner.graph_runner.reset_graph()
        return self._runner

    def apply_kkt_head_b_open_v80(
        self, sensitivities_2d: Sequence[Sequence[float]], *, b_min: int = 4, b_max: int = 96
    ) -> list[list[int]]:
        """Allocate `#68` §1 KKT per-head `b_open[l,h]` at iso-slot total budget and apply in-place on GPU."""
        runner = self.ensure_phase2b_runner()
        flat = [float(w) for row in sensitivities_2d for w in row]
        alloc_flat = allocate_kkt_head_b_open_v80(
            flat, target_mean_b_open=self.base_config.b_open, b_min=b_min, b_max=b_max
        )
        hq = runner.num_q_heads
        budgets_2d = [alloc_flat[i * hq : (i + 1) * hq] for i in range(runner.n_layers)]
        runner.set_all_head_b_open(budgets_2d)
        return budgets_2d

    @torch.no_grad()
    def _generate_phase2b_mode(
        self, mode: str, input_ids: Tensor, attention_mask: Tensor | None, *, max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None,
    ) -> dict[str, Any]:
        ids = _strip_left_padding_b1_v80(input_ids, attention_mask)
        runner, eos_set = self.ensure_phase2b_runner(envelope_mode=mode), _normalize_eos_ids_v80(eos_token_id)
        pf_ck = recommend_prefill_chunk_v80(int(ids.size(1)), self.prefill_chunk)
        runner.reset()
        timer = _ArmTimerV80(runner.device)
        orig_cfg = runner.config
        m66_clamp = (mode == "m66") and (orig_cfg.beam_width > 6) and (orig_cfg.max_splits <= 112)
        run_cfg = dataclasses.replace(orig_cfg, beam_width=6) if m66_clamp else orig_cfg
        try:
            if m66_clamp:
                runner.graph_runner.config = run_cfg
                runner.graph_runner.reset_graph()
            runner.config = (
                run_cfg
                if self.prefill_force_sparse
                else dataclasses.replace(run_cfg, t_cross=run_cfg.max_seq_len + 1, force_sparse=False)
            )
            h_last = runner.prefill(ids, chunk_size=pf_ck)
            runner.config = run_cfg
            next_tok = _q2a._chunked_argmax_lm_head_v80(h_last[:, 0, :], runner.lm_head).unsqueeze(1)
            timer.mark_prefill_done()
            gen = [next_tok]
            for _ in range(max(0, int(max_new_tokens) - 1)):
                if int(next_tok[0, 0].item()) in eos_set:
                    break
                h_step = runner.decode_step(next_tok)
                next_tok = _q2a._chunked_argmax_lm_head_v80(h_step[:, 0, :], runner.lm_head).unsqueeze(1)
                gen.append(next_tok)
        finally:
            runner.config = orig_cfg
            if m66_clamp:
                runner.graph_runner.config = orig_cfg
                runner.graph_runner.reset_graph()
        pf_be = "megakernel_2launch" if self.prefill_force_sparse else orig_cfg.exact_prefill_backend
        return timer.finish(
            gen, state_bytes=runner.state_nbytes(), launches_per_layer=runner.graph_runner.launches_per_layer,
            total_graph_nodes=runner.graph_runner.total_graph_nodes, prefill_backend=pf_be,
        )

    def _restore_base_head_b_open(self) -> None:
        if self._runner is None:
            return
        if self._m69_active and self._base_head_b_open_2d is not None:
            self._runner.set_all_head_b_open(self._base_head_b_open_2d)
            self._m69_active = False
        if self._base_wk_bases is not None:
            for st, wk0 in zip(self._runner.states, self._base_wk_bases, strict=True):
                st.k_kv_anchor.zero_()
                st.v_kv_anchor.zero_()
                st.w_k_basis.copy_(wk0)

    def ensure_kv_anchor_calibration(self) -> dict[str, Any]:
        """Fit (once) and apply causal `#71` `(k_kv_anchor, v_kv_anchor, W_k)` (`0` backprop, KV centering)."""
        runner = self.ensure_phase2b_runner()
        if self._base_wk_bases is None:
            self._base_wk_bases = [st.w_k_basis.detach().clone() for st in runner.states]
        if self._anchor_cal is None:
            self._anchor_cal = calibrate_kv_anchor_and_basis_v80(runner, self.tokenizer, apply_to_runner=True)
        else:
            for st, anc, v_anc, wk in zip(
                runner.states, self._anchor_cal["anchors"], self._anchor_cal["v_anchors"],
                self._anchor_cal["bases"], strict=True,
            ):
                st.k_kv_anchor.copy_(anc)
                st.v_kv_anchor.copy_(v_anc)
                st.k_anchor.zero_()
                st.w_k_basis.copy_(wk)
        return self._anchor_cal

    def ensure_m69_calibration(self) -> M69CalibrationReportV80:
        """Run (once) and apply `#69/#71` `(k_kv_anchor, W_k)` + Empirical-Bernstein UCB-KKT calibration."""
        runner = self.ensure_phase2b_runner(envelope_mode="m67_m68")
        if self._base_head_b_open_2d is None:
            self._base_head_b_open_2d = [
                [int(v) for v in row.detach().to("cpu").tolist()] for row in runner.graph_runner.head_b_open_per_layer
            ]
        anc_res = self.ensure_kv_anchor_calibration()
        if self._m69_report is None:
            rep = calibrate_hub_heads_m69(
                runner, self.tokenizer, n_cal=self.cal_n_probes, cal_context_len=self.cal_context_len,
                delta=self.cal_delta, b_min=self.cal_b_min, b_max=self.cal_b_max, seed=self.cal_seed,
                apply_to_runner=True, calibrate_anchor_basis=False,
                prefill_chunk_size=recommend_prefill_chunk_v80(self.cal_context_len, self.prefill_chunk),
            )
            anc_ks = ("cal_tokens", "key_rank_r", "mean_anchor_norm", "mean_v_anchor_norm", "elapsed_sec")
            self._m69_report = dataclasses.replace(rep, anchor_basis_summary={k: anc_res[k] for k in anc_ks})
        elif not self._m69_active:
            runner.set_all_head_b_open([list(row) for row in self._m69_report.allocation.budgets_2d])
        self._m69_active = True
        return self._m69_report

    @torch.no_grad()
    def generate_phase2b_sparse(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        self._restore_base_head_b_open()
        return self._generate_phase2b_mode(
            "m66", input_ids, attention_mask, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)

    @torch.no_grad()
    def generate_phase2b_m67_m68(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        self._restore_base_head_b_open()
        return self._generate_phase2b_mode(
            "m67_m68", input_ids, attention_mask, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)

    @torch.no_grad()
    def generate_phase2b_m69_calibrated(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        self.ensure_m69_calibration()
        return self._generate_phase2b_mode(
            "m67_m68", input_ids, attention_mask, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)

    @torch.no_grad()
    def generate_anchor_centered_int8_kv(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        self.ensure_kv_anchor_calibration()
        try:
            return self._generate_exact_kv_impl(
                input_ids, attention_mask, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)
        finally:
            self._restore_base_head_b_open()

    @torch.no_grad()
    def generate_exact_int8_kv(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        self._restore_base_head_b_open()
        return self._generate_exact_kv_impl(
            input_ids, attention_mask, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id)

    @torch.no_grad()
    def _generate_exact_kv_impl(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None,
    ) -> dict[str, Any]:
        ids = _strip_left_padding_b1_v80(input_ids, attention_mask)
        runner, eos_set = self.ensure_phase2b_runner(), _normalize_eos_ids_v80(eos_token_id)
        pf_ck = recommend_prefill_chunk_v80(int(ids.size(1)), self.prefill_chunk)
        ex_cfg = dataclasses.replace(
            runner.config, t_cross=runner.config.max_seq_len + 1, force_sparse=False, use_cuda_graph=False
        )
        runner.reset()
        timer = _ArmTimerV80(runner.device)
        ids_dev = ids.to(device=runner.device, dtype=torch.int64)
        t_tot = int(ids_dev.size(1))
        if t_tot > 1:
            orig_cfg = runner.config
            try:
                runner.config = ex_cfg
                _ = runner.prefill(ids_dev[:, :-1], chunk_size=pf_ck)
            finally:
                runner.config = orig_cfg
        cur_tok, cur_pos, lay0 = ids_dev[:, -1:], t_tot - 1, runner.layer_weights[0]
        sc1 = _mops.Phase2BLayerScratchV80.allocate(
            max_m=1, d_model=runner.d_model, q_dim=lay0.q_dim, d_ff=lay0.d_ff, device=runner.device,
            dtype=runner.dtype, kv_dim=lay0.kv_dim, num_q_heads=lay0.num_q_heads,
            head_dim=lay0.head_dim, use_int8=(runner.config.kv_quant == "int8"),
        )
        gen: list[Tensor] = []
        for step_i in range(max(1, int(max_new_tokens))):
            x = runner.embed_tokens(cur_tok)
            cos_h, sin_h = runner.compute_rope_half(
                x, torch.full((1, 1), cur_pos + step_i, device=runner.device, dtype=torch.int64)
            )
            for lay, st in zip(runner.layer_weights, runner.states, strict=True):
                x = _mops.run_phase2b_layer_v80(x, lay, st, cos_h, sin_h, ex_cfg, scratch=sc1)
            h_f = _q2a._rmsnorm_final_v80(x, runner.final_norm_w, ex_cfg.rms_eps)
            cur_tok = _q2a._chunked_argmax_lm_head_v80(h_f[:, 0, :], runner.lm_head).unsqueeze(1)
            gen.append(cur_tok)
            if step_i == 0:
                timer.mark_prefill_done()
            if int(cur_tok[0, 0].item()) in eos_set:
                break
        return timer.finish(
            gen, state_bytes=runner.state_nbytes(), launches_per_layer=2, total_graph_nodes=0,
            prefill_backend=runner.config.exact_prefill_backend,
        )

    @torch.no_grad()
    def generate_exact_bf16(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, *, max_new_tokens: int = 32,
        eos_token_id: int | Sequence[int] | None = None, pad_token_id: int = 0,
    ) -> dict[str, Any]:
        del pad_token_id
        if self._source_qkv_released:
            raise RuntimeError("exact_bf16 HF SDPA arm must run BEFORE phase2b_sparse when release_source_qkv=True.")
        ids = _strip_left_padding_b1_v80(input_ids, attention_mask).to(device=self.device, dtype=torch.int64)
        eos_set, timer, pkv = _normalize_eos_ids_v80(eos_token_id), _ArmTimerV80(self.device), None
        t_tot = int(ids.size(1))
        pf_ck = recommend_prefill_chunk_v80(t_tot, self.prefill_chunk)
        ck = max(1, min(t_tot, int(pf_ck) if pf_ck is not None else 2048))
        try:
            next_tok = ids[:, -1:]
            for t0 in range(0, t_tot, ck):
                t1 = min(t_tot, t0 + ck)
                c_ids = ids[:, t0:t1]
                try:
                    out = self.model(input_ids=c_ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
                except TypeError:
                    out = self.model(input_ids=c_ids, past_key_values=pkv, use_cache=True)
                pkv = out.past_key_values
                if t1 >= t_tot:
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                del out
            timer.mark_prefill_done()
            gen = [next_tok]
            for _ in range(max(0, int(max_new_tokens) - 1)):
                if int(next_tok[0, 0].item()) in eos_set:
                    break
                step = self.model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                pkv, next_tok = step.past_key_values, step.logits[:, -1:, :].argmax(dim=-1)
                gen.append(next_tok)
            kv_b = (2 * self.spec.num_hidden_layers * self.spec.num_key_value_heads * self.spec.head_dim
                    * (t_tot + len(gen)) * int(next(self.model.parameters()).element_size()))
            return timer.finish(
                gen, state_bytes=kv_b, launches_per_layer=0, total_graph_nodes=0, prefill_backend="hf_sdpa"
            )
        finally:
            del pkv
            if timer.use_ev:
                torch.cuda.empty_cache()

    def make_arm_runners(
        self, arms: Sequence[str] = VALID_OBSERVATORY_ARMS_V80
    ) -> dict[str, Callable[..., dict[str, Any]]]:
        """Return ordered arm-runner dict (places ``exact_bf16`` first when ``release_source_qkv=True``)."""
        ordered = list(dict.fromkeys(str(a) for a in arms))
        bad = [a for a in ordered if a not in VALID_OBSERVATORY_ARMS_V80]
        if bad:
            raise ValueError(f"Unknown observatory arm(s) {bad!r}; expected subset of {VALID_OBSERVATORY_ARMS_V80}")
        if "exact_bf16" in ordered and self.release_source_qkv:
            ordered = ["exact_bf16", *[a for a in ordered if a != "exact_bf16"]]
        disp = {
            "exact_bf16": self.generate_exact_bf16, "phase2b_sparse": self.generate_phase2b_sparse,
            "phase2b_m67_m68": self.generate_phase2b_m67_m68,
            "phase2b_m69_calibrated": self.generate_phase2b_m69_calibrated,
            "anchor_centered_int8_kv": self.generate_anchor_centered_int8_kv,
            "exact_int8_kv": self.generate_exact_int8_kv,
        }
        return {a: disp[a] for a in ordered}

    def make_diagnostic_fn(
        self, *, probe_layers: Sequence[int] | None = None, max_tree_levels_probe: int = 8
    ) -> Callable[[Any], dict[str, Any]]:
        """Return `#2751`-compatible ``diagnostic_fn(item) -> dict`` white-box hook."""
        def _diag(item: Any) -> dict[str, Any]:
            runner, raw_ids = self.ensure_phase2b_runner(), getattr(item, "prompt_token_ids", None)
            if raw_ids is None:
                ids_t = torch.tensor(
                    [self.tokenizer.encode(str(getattr(item, "prompt", "")), add_special_tokens=True)],
                    dtype=torch.int64,
                )
            elif isinstance(raw_ids, Tensor):
                ids_t = raw_ids.reshape(1, -1).to(dtype=torch.int64)
            else:
                ids_t = torch.tensor([list(raw_ids)], dtype=torch.int64)
            return collect_phase2b_whitebox_probe_v80(
                runner, ids_t, needle_token_spans=tuple(getattr(item, "needle_token_spans", ())),
                decoy_token_spans=tuple(getattr(item, "decoy_token_spans", ())), probe_layers=probe_layers,
                prefill_chunk_size=recommend_prefill_chunk_v80(int(ids_t.size(1)), self.prefill_chunk),
                max_tree_levels_probe=max_tree_levels_probe,
            )
        return _diag


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2B #66-#69 Native-1M Retrieval Observatory CLI")
    for flag, tp, df in (
        ("--model-id", str, "Qwen/Qwen2.5-7B-Instruct-1M"), ("--context-lens", str, "8192,16384,32768,65536,131072"),
        ("--arms", str, "phase2b_sparse,exact_int8_kv"),
        ("--regimes", str, "s_niah,mk_niah,decoy_niah,multi_hop_vt,closed_cell_agg"),
        ("--n-per-regime", int, 5), ("--b-open", int, 32), ("--beam-width", int, 4), ("--max-splits", int, 112),
        ("--t-cross", int, 4096), ("--min-cross-level", int, 4), ("--yarn-factor", float, 0.0),
        ("--prefill-chunk", int, 0), ("--tail-eps", float, 0.05), ("--cal-n-probes", int, 16),
        ("--cal-context-len", int, 1024), ("--cal-delta", float, 0.05), ("--cal-b-min", int, 4),
        ("--cal-b-max", int, 96), ("--output-json", str, ""),
    ):
        parser.add_argument(flag, type=tp, default=df)
    parser.add_argument("--kv-quant", choices=("bf16", "int8"), default="int8")
    parser.add_argument("--exact-prefill-backend", choices=("sdpa_exact_kv", "megakernel_2launch"),
                        default="sdpa_exact_kv")
    for bflag in ("--release-source-qkv", "--whitebox-probe", "--prefill-force-sparse",
                  "--m67-hybrid-routing", "--print-commands"):
        parser.add_argument(bflag, action="store_true")
    args = parser.parse_args(argv)
    ctx_lens = [int(x.strip()) for x in args.context_lens.split(",") if x.strip()]
    if args.print_commands:
        print(json.dumps(format_observatory_l4_commands_v80(model_id=args.model_id, context_lens=ctx_lens), indent=2))
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 2B observatory live CLI requires a physical CUDA GPU (fail-closed on CPU)")
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]
    max_ctx = max(ctx_lens)
    model, tok, spec = load_hf_model_for_observatory_v80(
        args.model_id, target_context_len=max_ctx, device="cuda", yarn_factor=args.yarn_factor
    )
    rel_qkv = bool(args.release_source_qkv and ("exact_bf16" not in arms))
    env_mode = "m67_m68" if ("phase2b_m67_m68" in arms or "phase2b_m69_calibrated" in arms) else "m66"
    adapter = Phase2BObservatoryAdapterV80(
        model, tok, max_seq_len=max_ctx + 256, kv_quant=args.kv_quant, b_open=args.b_open, beam_width=args.beam_width,
        max_splits=args.max_splits, t_cross=args.t_cross, min_cross_level=args.min_cross_level,
        prefill_chunk=args.prefill_chunk, release_source_qkv=rel_qkv, envelope_mode=env_mode, tail_eps=args.tail_eps,
        cal_n_probes=args.cal_n_probes, cal_context_len=args.cal_context_len, cal_delta=args.cal_delta,
        cal_b_min=args.cal_b_min, cal_b_max=args.cal_b_max, prefill_force_sparse=args.prefill_force_sparse,
        m67_hybrid_routing=args.m67_hybrid_routing, exact_prefill_backend=args.exact_prefill_backend,
    )
    extra_prov: dict[str, Any] = {
        "hf_long_context_spec": dataclasses.asdict(spec),
        "prefill_backend": ("megakernel_2launch" if args.prefill_force_sparse else args.exact_prefill_backend),
        "decode_launches_per_layer": 2,
    }
    if "phase2b_m69_calibrated" in arms:
        extra_prov["calibration_policy"] = "lean_m69_ucb_kkt"
        extra_prov["m69_calibration"] = adapter.ensure_m69_calibration().to_provenance_dict()
        adapter._restore_base_head_b_open()
    obs_mod = importlib.import_module("chord_v80.competency_eval.retrieval_observatory")
    prov_kw = {
        "model_id": args.model_id, "entrypoint": "chord_v80.phase2b_megakernel.observatory_adapter",
        "extra": extra_prov,
        "source_paths": (
            "src/chord_v80/phase2b_megakernel/observatory_adapter.py",
            "src/chord_v80/phase2b_megakernel/hub_calibrator.py",
            "src/chord_v80/competency_eval/retrieval_observatory.py",
            "src/chord_v80/competency_eval/retrieval_diagnostics.py",
        ),
    }
    eos_id = getattr(tok, "eos_token_id", None)
    pad_id = int(getattr(tok, "pad_token_id", 0) or 0)
    report = obs_mod.run_retrieval_observatory_v80(
        adapter.make_arm_runners(arms), tok, context_lengths=ctx_lens, regimes=regimes,
        n_per_regime=args.n_per_regime, device="cuda", pad_token_id=pad_id, eos_token_id=eos_id,
        diagnostic_fn=(adapter.make_diagnostic_fn() if args.whitebox_probe else None),
        output_json=(args.output_json or None), provenance_kwargs=prov_kw, synthetic_verification_only=False,
    )
    print(dumps_strict_rfc8259(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
