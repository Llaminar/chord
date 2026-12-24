# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Full-model HuggingFace Qwen2ForCausalLM adapter for Phase 2B <= 2-launch CUDAGraph execution."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.phase2b_megakernel.config import (
    Phase2BMegakernelConfigV80,
    estimate_phase2b_memory_and_roofline_v80,
)
from chord_v80.phase2b_megakernel.cuda_megakernel_src import can_use_cuda_megakernel_v80
from chord_v80.phase2b_megakernel.fast_prefill import run_phase2b_sdpa_exact_prefill_v80
from chord_v80.phase2b_megakernel.megakernel_ops import (
    Phase2BGraphRunnerV80,
    Phase2BLayerScratchV80,
    Phase2BLayerWeightsV80,
    compute_rope_cos_sin_half_v80,
    extract_qwen2_layer_weights_v80,
    run_phase2b_layer_v80,
)
from chord_v80.phase2b_megakernel.projected_moments import ProjectedDyadicStateV80

__all__ = [
    "Phase2BQwen2RunnerV80",
    "format_nsys_ncu_audit_commands_v80",
]


@torch.no_grad()
def _rmsnorm_final_v80(x: Tensor, w: Tensor, eps: float) -> Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv_rms * w.to(torch.float32)).to(dtype=x.dtype)


@torch.no_grad()
def _chunked_argmax_lm_head_v80(h_last: Tensor, lm_head: nn.Linear, *, vocab_chunk: int = 8192) -> Tensor:
    """Exact GPU argmax over ``h_last @ W_lm^T + b`` without materializing full ``[B, V]`` logits."""
    b_sz, dev = int(h_last.size(0)), h_last.device
    w_lm, b_lm = lm_head.weight, lm_head.bias
    v_sz = int(w_lm.size(0))
    h_c = h_last.to(w_lm.dtype)
    best_v = torch.full((b_sz,), -float("inf"), device=dev, dtype=torch.float32)
    best_i = torch.zeros((b_sz,), device=dev, dtype=torch.int64)
    for v0 in range(0, v_sz, max(1, int(vocab_chunk))):
        v1 = min(v_sz, v0 + int(vocab_chunk))
        c_v, c_i = F.linear(h_c, w_lm[v0:v1], None if b_lm is None else b_lm[v0:v1]).to(torch.float32).max(dim=-1)
        better = c_v > best_v
        best_v = torch.where(better, c_v, best_v)
        best_i = torch.where(better, c_i.to(torch.int64) + v0, best_i)
    return best_i


class Phase2BQwen2RunnerV80:
    """Full-model Phase 2B runner executing ALL L layers in 2*L cooperative megakernel CUDAGraph nodes!"""

    def __init__(
        self,
        model: nn.Module,
        config: Phase2BMegakernelConfigV80,
        *,
        batch_size: int = 1,
        head_b_open: list[Tensor] | list[list[int]] | Tensor | None = None,
        release_source_qkv: bool = False,
    ) -> None:
        config.validate()
        backbone = getattr(model, "model", None)
        lm_head = getattr(model, "lm_head", None)
        if not isinstance(backbone, nn.Module) or not isinstance(lm_head, nn.Linear):
            raise ValueError("Phase2BQwen2RunnerV80 requires a CausalLM with `.model` and `.lm_head`")
        hf_layers = getattr(backbone, "layers", None)
        if not isinstance(hf_layers, (nn.ModuleList, list, tuple)) or len(hf_layers) == 0:
            raise ValueError("Backbone `.layers` must be a non-empty list of decoder layers")

        hf_cfg = getattr(model, "config", getattr(backbone, "config", None))
        h_q = int(getattr(hf_cfg, "num_attention_heads", 0))
        h_kv = int(getattr(hf_cfg, "num_key_value_heads", h_q))
        d_model = int(getattr(hf_cfg, "hidden_size", 0))
        if h_q < 1 or h_kv < 1 or d_model < 1 or d_model % h_q != 0:
            raise ValueError(f"Invalid HF model head geometry: d_model={d_model}, h_q={h_q}, h_kv={h_kv}")
        head_dim = int(getattr(hf_cfg, "head_dim", d_model // h_q))
        rms_eps = float(getattr(hf_cfg, "rms_norm_eps", config.rms_eps))
        raw_rp = getattr(hf_cfg, "rope_parameters", None)
        rp_theta = raw_rp.get("rope_theta") if isinstance(raw_rp, dict) else None
        raw_theta = rp_theta if rp_theta is not None else getattr(hf_cfg, "rope_theta", None)
        rope_theta = float(raw_theta) if raw_theta is not None else config.rope_theta
        partial_rotary_factor = float(getattr(hf_cfg, "partial_rotary_factor", config.partial_rotary_factor))
        rot_emb = getattr(backbone, "rotary_emb", None)
        self.rotary_emb: nn.Module | None = rot_emb if isinstance(rot_emb, nn.Module) else None
        raw_inv = getattr(rot_emb, "inv_freq", None)
        self.rope_inv_freq: Tensor | None = raw_inv.detach().clone() if isinstance(raw_inv, Tensor) else None

        self.model = model
        self.embed_tokens: nn.Embedding = backbone.embed_tokens
        self.final_norm_w: Tensor = backbone.norm.weight.detach().contiguous()
        self.lm_head: nn.Linear = lm_head
        self.config = Phase2BMegakernelConfigV80(
            max_seq_len=config.max_seq_len,
            sink_len=config.sink_len,
            local_window=config.local_window,
            page_size=config.page_size,
            min_cross_level=config.min_cross_level,
            b_open=config.b_open,
            beam_width=config.beam_width,
            rank_r=config.rank_r,
            key_rank_r=config.key_rank_r,
            max_splits=config.max_splits,
            t_cross=config.t_cross,
            force_sparse=config.force_sparse,
            kv_quant=config.kv_quant,
            proj_err_thresh=config.proj_err_thresh,
            rms_eps=rms_eps,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            rope_scaling_factor=float(
                (getattr(hf_cfg, "rope_parameters", None) or {}).get(
                    "factor", (getattr(hf_cfg, "rope_scaling", None) or {}).get("factor", config.rope_scaling_factor)
                )
            ),
            rope_interleaved=config.rope_interleaved,
            envelope_mode=config.envelope_mode,
            tail_eps=config.tail_eps,
            bennett_closed_cells=config.bennett_closed_cells,
            m67_hybrid_routing=config.m67_hybrid_routing,
            exact_prefill_backend=config.exact_prefill_backend,
            max_regs=config.max_regs,
            threads_per_block=config.threads_per_block,
            use_cuda_graph=config.use_cuda_graph,
            use_cuda_megakernel=config.use_cuda_megakernel,
            acc_dtype=config.acc_dtype,
            proj_dtype=config.proj_dtype,
        )
        self.batch_size = int(batch_size)
        self.n_layers = len(hf_layers)
        self.num_q_heads = h_q
        self.num_kv_heads = h_kv
        self.head_dim = head_dim
        self.d_model = d_model

        first_w = self.embed_tokens.weight
        self.device = first_w.device
        self.dtype = first_w.dtype

        self.layer_weights: list[Phase2BLayerWeightsV80] = []
        for lay in hf_layers:
            self.layer_weights.append(
                extract_qwen2_layer_weights_v80(lay, num_q_heads=h_q, num_kv_heads=h_kv, head_dim=head_dim)
            )
            if release_source_qkv:
                attn_m = getattr(lay, "self_attn", None)
                for pname in ("q_proj", "k_proj", "v_proj"):
                    proj = getattr(attn_m, pname, None)
                    if proj is not None:
                        if getattr(proj, "weight", None) is not None:
                            proj.weight = nn.Parameter(
                                torch.empty((0,), device="cpu", dtype=self.dtype), requires_grad=False
                            )
                        if getattr(proj, "bias", None) is not None:
                            proj.bias = None
        if release_source_qkv and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.states: list[ProjectedDyadicStateV80] = [
            ProjectedDyadicStateV80(
                batch_size=self.batch_size,
                num_kv_heads=h_kv,
                head_dim=head_dim,
                config=self.config,
                device=self.device,
                kv_dtype=self.dtype,
                rope_inv_freq=self.rope_inv_freq,
            )
            for _ in range(self.n_layers)
        ]
        self.graph_runner = Phase2BGraphRunnerV80(
            self.layer_weights, self.states, self.config, head_b_open=head_b_open
        )

    @torch.no_grad()
    def set_head_b_open(self, layer_idx: int, budgets: Tensor | list[int] | tuple[int, ...]) -> None:
        """Update Rule 6 per-head budgets for one layer IN PLACE on GPU (0 recompiles, 0 recaptures)."""
        self.graph_runner.set_head_b_open(layer_idx, budgets)

    @torch.no_grad()
    def set_all_head_b_open(self, budgets_2d: Tensor | list[list[int]] | list[Tensor]) -> None:
        """Update Rule 6 per-head budgets for ALL layers IN PLACE on GPU (0 recompiles, 0 recaptures)."""
        self.graph_runner.set_all_head_b_open(budgets_2d)

    def reset(self) -> None:
        """Reset all per-layer KV + projected dyadic states in place (keeps captured CUDAGraph valid!)."""
        for st in self.states:
            st.reset()

    def state_nbytes(self) -> int:
        """Total resident GPU cache bytes across all layers."""
        return sum(st.nbytes() for st in self.states)

    def roofline_report(self) -> dict[str, Any]:
        """Exact analytical VRAM & L4 roofline report for this model & Phase 2B configuration."""
        d_ff = self.layer_weights[0].d_ff
        vocab_sz = int(self.lm_head.weight.size(0))
        rep = estimate_phase2b_memory_and_roofline_v80(
            n_layers=self.n_layers,
            d_model=self.d_model,
            d_ff=d_ff,
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            vocab_size=vocab_sz,
            batch_size=self.batch_size,
            config=self.config,
            weight_bytes_per_elem=int(self.embed_tokens.weight.element_size()),
        )
        return rep.__dict__

    @torch.no_grad()
    def compute_rope_half(self, x: Tensor, pos_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Compute FP32 half-split ``(cos, sin)`` via the loaded model's own ``rotary_emb`` (exact YaRN/NTK/Llama3!)."""
        if self.rotary_emb is not None:
            cos_full, sin_full = self.rotary_emb(x, pos_ids)
            rot_half = int(cos_full.size(-1)) // 2
            return (
                cos_full[..., :rot_half].reshape(-1, rot_half).to(torch.float32).contiguous(),
                sin_full[..., :rot_half].reshape(-1, rot_half).to(torch.float32).contiguous(),
            )
        return compute_rope_cos_sin_half_v80(
            pos_ids, self.head_dim, rope_theta=self.config.rope_theta, rope_inv_freq=self.rope_inv_freq
        )

    @torch.no_grad()
    def prefill(self, input_ids: Tensor, *, chunk_size: int | None = None) -> Tensor:
        """Single-shot (``chunk_size=None``, strictly ``<= 2`` launches/layer!) or chunked prefill."""
        if input_ids.ndim != 2 or int(input_ids.size(0)) != self.batch_size:
            raise ValueError(f"input_ids shape {tuple(input_ids.shape)} != ({self.batch_size}, T)")
        t_tot = int(input_ids.size(1))
        if t_tot < 1:
            raise ValueError("input_ids must have T >= 1")
        ids_dev = input_ids.to(device=self.device, dtype=torch.int64)
        cur_pos = self.states[0].host_row_lens[0]
        use_exact = (not self.config.force_sparse) and (cur_pos + t_tot <= self.config.t_cross)
        if self.config.exact_prefill_backend == "sdpa_exact_kv" and use_exact:
            last_h_sdpa = run_phase2b_sdpa_exact_prefill_v80(self, ids_dev, chunk_size=chunk_size)
            return _rmsnorm_final_v80(last_h_sdpa, self.final_norm_w, self.config.rms_eps)
        last_h: Tensor | None = None
        c_sz = t_tot if chunk_size is None else max(1, int(chunk_size))
        pf_sc: Phase2BLayerScratchV80 | None = None
        if self.config.use_cuda_megakernel and can_use_cuda_megakernel_v80(self.embed_tokens.weight):
            lay0 = self.layer_weights[0]
            pf_sc = Phase2BLayerScratchV80.allocate(
                max_m=self.batch_size * min(c_sz, t_tot),
                d_model=self.d_model,
                q_dim=lay0.q_dim,
                d_ff=lay0.d_ff,
                device=self.device,
                dtype=self.dtype,
                kv_dim=lay0.kv_dim,
                num_q_heads=lay0.num_q_heads,
                head_dim=lay0.head_dim,
                use_int8=(self.config.kv_quant == "int8"),
            )
        try:
            for t0 in range(0, t_tot, c_sz):
                t1 = min(t_tot, t0 + c_sz)
                x = self.embed_tokens(ids_dev[:, t0:t1])
                pos_ids = (
                    torch.arange(cur_pos + t0, cur_pos + t1, device=self.device, dtype=torch.int64)
                    .unsqueeze(0)
                    .expand(self.batch_size, t1 - t0)
                )
                cos_h, sin_h = self.compute_rope_half(x, pos_ids)
                # Launch A fuses Stage A1c (dyadic leaf+ancestor+projected R_g update) in-kernel: <= 2 launches/layer!
                for lay, st, hbo in zip(
                    self.layer_weights, self.states, self.graph_runner.head_b_open_per_layer, strict=True
                ):
                    x = run_phase2b_layer_v80(
                        x, lay, st, cos_h, sin_h, self.config, scratch=pf_sc, head_b_open=hbo
                    )
                last_h = x[:, -1:, :]
        finally:
            if pf_sc is not None:
                del pf_sc
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if last_h is None:
            raise RuntimeError("Prefill produced no hidden states")
        return _rmsnorm_final_v80(last_h, self.final_norm_w, self.config.rms_eps)

    @torch.no_grad()
    def decode_step(self, token_ids: Tensor) -> Tensor:
        """Run 1 decode step across ALL L layers inside 1 CUDAGraph replay (2*L cooperative nodes!)."""
        if token_ids.ndim != 2 or tuple(token_ids.shape) != (self.batch_size, 1):
            raise ValueError(f"token_ids shape {tuple(token_ids.shape)} != {(self.batch_size, 1)}")
        cur_pos = self.states[0].host_row_lens[0]
        x = self.embed_tokens(token_ids.to(device=self.device, dtype=torch.int64))
        pos_ids = torch.full((self.batch_size, 1), cur_pos, device=self.device, dtype=torch.int64)
        cos_h, sin_h = self.compute_rope_half(x, pos_ids)
        h_out = self.graph_runner.step(x, cos_h, sin_h)
        return _rmsnorm_final_v80(h_out, self.final_norm_w, self.config.rms_eps)

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        prefill_chunk_size: int | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Greedy generation with exact CUDA event prefill/decode latency & launch-count telemetry."""
        self.reset()
        use_ev = self.device.type == "cuda" and torch.cuda.is_available()
        if use_ev:
            torch.cuda.reset_peak_memory_stats(self.device)
            ev0, ev1, ev2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
        else:
            t0 = time.perf_counter()

        h_last = self.prefill(input_ids, chunk_size=prefill_chunk_size)
        next_tok = _chunked_argmax_lm_head_v80(h_last[:, 0, :], self.lm_head).unsqueeze(1)
        if use_ev:
            ev1.record()
        else:
            t1 = time.perf_counter()

        gen = [next_tok]
        for _ in range(max(0, int(max_new_tokens) - 1)):
            if eos_token_id is not None and bool((next_tok == int(eos_token_id)).all().item()):
                break
            h_step = self.decode_step(next_tok)
            next_tok = _chunked_argmax_lm_head_v80(h_step[:, 0, :], self.lm_head).unsqueeze(1)
            gen.append(next_tok)

        if use_ev:
            ev2.record()
            torch.cuda.synchronize(self.device)
            prefill_ms = float(ev0.elapsed_time(ev1))
            decode_ms = max(1.0e-6, float(ev1.elapsed_time(ev2)))
            peak_gib = float(torch.cuda.max_memory_allocated(self.device)) / float(1024**3)
        else:
            t2 = time.perf_counter()
            prefill_ms = max(1.0e-6, (t1 - t0) * 1.0e3)
            decode_ms = max(1.0e-6, (t2 - t1) * 1.0e3)
            peak_gib = 0.0

        gen_ids = torch.cat(gen, dim=1)
        dec_toks = max(0, int(gen_ids.size(1)) - 1) * self.batch_size
        return {
            "generated_ids": gen_ids,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "decode_tok_per_s": float(dec_toks) / (decode_ms / 1.0e3),
            "peak_vram_gib": peak_gib,
            "state_vram_gib": float(self.state_nbytes()) / float(1024**3),
            "launches_per_layer": self.graph_runner.launches_per_layer,
            "total_graph_nodes": self.graph_runner.total_graph_nodes,
        }


def format_nsys_ncu_audit_commands_v80(*, context_len: int = 2048, kv_quant: str = "bf16") -> dict[str, str]:
    """Return exact live-L4 `nsys --cuda-graph-trace=node` and `ncu` roofline audit commands."""
    base = (
        f"PYTHONPATH=src python3 -B -m chord_v80.phase2b_megakernel.bench_l4 "
        f"--bench --context-len {int(context_len)} --kv-quant {kv_quant} --n-layers 4 --decode-steps 16"
    )
    return {
        "selftest": "PYTHONPATH=src python3 -B -m chord_v80.phase2b_megakernel.bench_l4 --self-test",
        "nsys_graph_nodes": (
            f"nsys profile --cuda-graph-trace=node --stats=true -o /tmp/p2b_nsys_{int(context_len)} {base}"
        ),
        "ncu_roofline": (
            "ncu --set roofline --kernel-name regex:chord_v80_launch_(a|b) "
            f"--launch-skip 4 --launch-count 2 {base}"
        ),
    }
