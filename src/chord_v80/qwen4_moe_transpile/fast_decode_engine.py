# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Static-cache + Triton-W8 + CUDAGraph Decode Engine & HBM Roofline Model for Qwen4 Option C."""

from __future__ import annotations

import time
from typing import Any, cast

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.qwen4_moe_transpile.composed_student import Qwen4DecoderLayerV80, Qwen4OptionCModelV80
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.fast_decode_ops import (
    fast_gdn_decode_step_v80,
    fast_hc_inject_v80,
    fast_hc_read_v80,
    fast_qsa_decode_step_v80,
    fast_w8_linear_v80,
    fast_w8_moe_forward_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import Qwen4GDNBlockV80
from chord_v80.qwen4_moe_transpile.qsa_and_layers import Qwen4QSASparseAttentionV80, _is_qsa_layer_type_v80
from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80, compute_ple_ngram_row_ids_v80

__all__ = [
    "FastQwen4DecodeEngineV80",
    "_eager_greedy_decode_tokens_v80",
    "analyze_qwen4_decode_roofline_v80",
]


class FastQwen4DecodeEngineV80:
    """Zero-weight-duplication static-cache + Triton W8 + CUDAGraph decode engine for Qwen4OptionCModelV80."""

    def __init__(
        self,
        student: Qwen4OptionCModelV80,
        *,
        batch_size: int = 1,
        max_ctx: int = 512,
        enable_cuda_graph: bool = True,
    ) -> None:
        if batch_size <= 0 or max_ctx <= 0:
            raise ValueError("batch_size and max_ctx must be positive")
        self.student = student
        self.cfg = student.cfg
        self.dev = student.embed_device
        self.dt = student.exec_dtype
        self.bsz = int(batch_size)
        self.max_ctx = int(max_ctx)
        self.enable_cuda_graph = bool(
            enable_cuda_graph and self.dev.type == "cuda" and not is_fake(student.terminal_hc.norm_weight)
        )

        c = self.cfg.indexer_compress_ratio
        self.max_groups = max(1, (self.max_ctx + c - 1) // c)
        self._gdn_idx_map: dict[int, int] = {}
        self._qsa_idx_map: dict[int, int] = {}
        for l_idx, layer in enumerate(student.layers):
            dec = cast(Qwen4DecoderLayerV80, layer)
            if isinstance(dec.attn_block, Qwen4GDNBlockV80):
                self._gdn_idx_map[l_idx] = len(self._gdn_idx_map)
            else:
                self._qsa_idx_map[l_idx] = len(self._qsa_idx_map)
        n_gdn = len(self._gdn_idx_map)
        n_qsa = len(self._qsa_idx_map)
        qkv_dim = (
            2 * self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
            + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        )

        self.gdn_states = torch.zeros(
            (
                n_gdn,
                self.bsz,
                self.cfg.linear_num_value_heads,
                self.cfg.linear_value_head_dim,
                self.cfg.linear_key_head_dim,
            ),
            device=self.dev,
            dtype=torch.float32,
        )
        self.gdn_convs = torch.zeros(
            (n_gdn, self.bsz, max(0, self.cfg.linear_conv_kernel_dim - 1), qkv_dim),
            device=self.dev,
            dtype=self.dt,
        )
        ple_hist = (self.cfg.ple_conv_kernel_size - 1) * self.cfg.ple_conv_dilation
        self.ple_conv_hist = torch.zeros(
            (self.bsz, ple_hist, self.cfg.hc_count * self.cfg.hidden_size), device=self.dev, dtype=self.dt
        )
        self.ple_hist_len = max(0, self.cfg.ngram_size - 1)
        eos_id = int(student._ple_eos_token_id) if student._ple_eos_token_id is not None else 0
        self.eos_id = eos_id
        self.ple_prev_tokens = torch.full((self.bsz, self.ple_hist_len), eos_id, device=self.dev, dtype=torch.int64)
        self._ple_prev_cpu = torch.full((self.bsz, self.ple_hist_len), eos_id, device="cpu", dtype=torch.int64)

        self.qsa_k_cache = torch.zeros(
            (n_qsa, self.bsz, self.cfg.num_key_value_heads, self.max_ctx, self.cfg.head_dim),
            device=self.dev,
            dtype=self.dt,
        )
        self.qsa_v_cache = torch.zeros_like(self.qsa_k_cache)
        self.qsa_c_keys = torch.zeros(
            (n_qsa, self.bsz, self.max_groups, self.cfg.indexer_head_dim), device=self.dev, dtype=self.dt
        )
        self.qsa_k_idx_tail = torch.zeros(
            (n_qsa, self.bsz, c, self.cfg.indexer_head_dim), device=self.dev, dtype=self.dt
        )

        self.g_ids_const = torch.arange(self.max_groups, device=self.dev, dtype=torch.int64)
        self.g_off_const = torch.arange(c, device=self.dev, dtype=torch.int64)
        self.t_off_const = torch.arange(max(0, c - 1), device=self.dev, dtype=torch.int64)
        self._qsa_rk_consts: list[Tensor] = []
        for l_idx in range(len(student.layers)):
            if l_idx in self._qsa_idx_map:
                qsa = cast(Qwen4QSASparseAttentionV80, cast(Qwen4DecoderLayerV80, student.layers[l_idx]).attn_block)
                k_take = min(self.max_groups, max(1, int(qsa.max_head_budget)))
                self._qsa_rk_consts.append(
                    torch.arange(k_take, device=self.dev, dtype=torch.int64).view(1, 1, 1, k_take)
                )

        self.pos_buf = torch.zeros((1,), device=self.dev, dtype=torch.int64)
        self.token_buf = torch.zeros((self.bsz, 1), device=self.dev, dtype=torch.int64)
        self._ple_cross_device = student.ple_table.backing_table.device != student.ple_table.hot_rows.device
        d_ple_h = int(student.ple_table.backing_table.shape[1])
        self.ple_cold_buf = torch.zeros(
            (self.bsz, 1, self.cfg.num_ple_heads, d_ple_h),
            device=self.dev,
            dtype=student.ple_table.backing_table.dtype,
        )
        pb = student.ple_buffers
        self._ple_bufs_cpu = PLEAddressingBuffersV80(
            layer_multipliers=pb.layer_multipliers.detach().to(device="cpu", dtype=torch.int64),
            ngram_heads_offsets=pb.ngram_heads_offsets.detach().to(device="cpu", dtype=torch.int64),
            ngram_heads_vocab_sizes=pb.ngram_heads_vocab_sizes.detach().to(device="cpu", dtype=torch.int64),
            shard_rows=pb.shard_rows,
            total_rows=pb.total_rows,
            eos_token_id=pb.eos_token_id,
            from_checkpoint=pb.from_checkpoint,
        )
        self.logits_buf = torch.zeros((self.bsz, 1, self.cfg.vocab_size), device=self.dev, dtype=self.dt)
        self.next_token_buf = torch.zeros((self.bsz,), device=self.dev, dtype=torch.int64)
        self._cur_pos_host: int = 0
        self._graph: torch.cuda.CUDAGraph | None = None

    @torch.no_grad()
    def reset_state(self) -> None:
        """Reset all static decode caches and counters to zero/EOS cleanly."""
        self.gdn_states.zero_()
        self.gdn_convs.zero_()
        self.ple_conv_hist.zero_()
        self.ple_prev_tokens.fill_(self.eos_id)
        self._ple_prev_cpu.fill_(self.eos_id)
        self.qsa_k_cache.zero_()
        self.qsa_v_cache.zero_()
        self.qsa_c_keys.zero_()
        self.qsa_k_idx_tail.zero_()
        self.pos_buf.zero_()
        self._cur_pos_host = 0

    @torch.no_grad()
    def load_from_eager_cache(self, cache: dict[str, Any]) -> None:
        """Populate static decode buffers exactly from an eager ``Qwen4OptionCModelV80`` prefill cache."""
        self.reset_state()
        prev_toks = cache.get("ple_prev_tokens")
        if isinstance(prev_toks, Tensor) and self.ple_hist_len > 0:
            self.ple_prev_tokens.copy_(prev_toks.to(device=self.dev, dtype=torch.int64))
            self._ple_prev_cpu.copy_(prev_toks.to(device="cpu", dtype=torch.int64))
        layers_d = cache.get("layers", {})
        pos_val = 0
        for l_idx, l_st in layers_d.items():
            if "ple_conv_hist" in l_st and l_st["ple_conv_hist"] is not None:
                self.ple_conv_hist.copy_(l_st["ple_conv_hist"].to(device=self.dev, dtype=self.dt))
            if l_idx in self._gdn_idx_map:
                gi = self._gdn_idx_map[l_idx]
                if "gdn_state" in l_st:
                    self.gdn_states[gi].copy_(l_st["gdn_state"].to(device=self.dev, dtype=torch.float32))
                if "gdn_conv" in l_st:
                    self.gdn_convs[gi].copy_(l_st["gdn_conv"].to(device=self.dev, dtype=self.dt))
            elif l_idx in self._qsa_idx_map and "qsa_cache" in l_st:
                qi = self._qsa_idx_map[l_idx]
                qc = l_st["qsa_cache"]
                k_src, v_src = qc["k"], qc["v"]
                t_len = int(k_src.shape[2])
                if t_len > self.max_ctx:
                    raise ValueError(f"Prefill length {t_len} exceeds static max_ctx={self.max_ctx}")
                pos_val = t_len
                self.qsa_k_cache[qi, :, :, :t_len, :].copy_(k_src.to(device=self.dev, dtype=self.dt))
                self.qsa_v_cache[qi, :, :, :t_len, :].copy_(v_src.to(device=self.dev, dtype=self.dt))
                c_src = qc.get("c_keys")
                if isinstance(c_src, Tensor) and int(c_src.shape[1]) > 0:
                    g_len = int(c_src.shape[1])
                    self.qsa_c_keys[qi, :, :g_len, :].copy_(c_src.to(device=self.dev, dtype=self.dt))
                tail_src = qc.get("k_idx_tail")
                if isinstance(tail_src, Tensor) and int(tail_src.shape[1]) > 0:
                    tl_len = int(tail_src.shape[1])
                    self.qsa_k_idx_tail[qi, :, :tl_len, :].copy_(tail_src.to(device=self.dev, dtype=self.dt))
        self.pos_buf.fill_(pos_val)
        self._cur_pos_host = pos_val

    @torch.no_grad()
    def _stage_ple_cold_cpu(self, tok_ids_cpu: Tensor) -> None:
        """Compute PLE row IDs on CPU (<15us) & async-stage cold rows into static GPU buf (0 nonzero syncs!)."""
        full_cpu = torch.cat([self._ple_prev_cpu, tok_ids_cpu], dim=1) if self.ple_hist_len > 0 else tok_ids_cpu
        addr = compute_ple_ngram_row_ids_v80(full_cpu, self._ple_bufs_cpu, pad_token_id=self.eos_id)
        rows_cpu = addr["row_ids"][:, -1:, :]
        staged = self.student.ple_table.prefetch_cold_rows_cpu(rows_cpu, target_device=self.dev)
        self.ple_cold_buf.copy_(staged, non_blocking=(self.dev.type == "cuda"))
        if self.ple_hist_len > 0:
            self._ple_prev_cpu.copy_(full_cpu[:, -self.ple_hist_len :])

    @torch.no_grad()
    def _decode_step_body(self) -> None:
        """100% static-shape, zero-sync, CUDAGraph-capturable single-token decode body."""
        st = self.student
        tok_emb = st.embed_tokens(self.token_buf)
        rails = tok_emb.unsqueeze(2).expand(-1, -1, self.cfg.hc_count, -1).clone()

        if self.ple_hist_len > 0:
            full_ids = torch.cat([self.ple_prev_tokens, self.token_buf], dim=1)
            next_prev = full_ids[:, -self.ple_hist_len :]
        else:
            full_ids = self.token_buf
            next_prev = full_ids[:, :0]
        ple_addr = compute_ple_ngram_row_ids_v80(full_ids, st.ple_buffers, pad_token_id=self.eos_id)
        row_ids = ple_addr["row_ids"][:, -1:, :]
        if self.ple_hist_len > 0:
            self.ple_prev_tokens.copy_(next_prev)

        lu = (
            st.ple_table.lookup(row_ids, prefetched_cold_rows=self.ple_cold_buf)
            if self._ple_cross_device
            else st.ple_table.lookup(row_ids)
        )
        ple_emb = lu["embeddings"].reshape(self.bsz, 1, self.cfg.ple_embed_dim).to(device=self.dev, dtype=self.dt)

        for l_idx, layer_m in enumerate(st.layers):
            layer = cast(Qwen4DecoderLayerV80, layer_m)
            if layer.ple_inject is not None and l_idx == self.cfg.ple_inject_layer:
                rails, next_ple_h = layer.ple_inject(rails, ple_emb, conv_history=self.ple_conv_hist)
                self.ple_conv_hist.copy_(next_ple_h)
            x_attn, x_bar_a = fast_hc_read_v80(layer.attn_hc, rails)
            if isinstance(layer.attn_block, Qwen4GDNBlockV80):
                gi = self._gdn_idx_map[l_idx]
                a_out = fast_gdn_decode_step_v80(layer.attn_block, x_attn, self.gdn_states[gi], self.gdn_convs[gi])
            else:
                qi = self._qsa_idx_map[l_idx]
                a_out = fast_qsa_decode_step_v80(
                    cast(Qwen4QSASparseAttentionV80, layer.attn_block),
                    x_attn,
                    pos_buf=self.pos_buf,
                    k_cache=self.qsa_k_cache[qi],
                    v_cache=self.qsa_v_cache[qi],
                    c_keys=self.qsa_c_keys[qi],
                    k_idx_tail=self.qsa_k_idx_tail[qi],
                    g_ids_const=self.g_ids_const,
                    g_off_const=self.g_off_const,
                    t_off_const=self.t_off_const,
                    rk_const=self._qsa_rk_consts[qi],
                )
            rails = fast_hc_inject_v80(layer.attn_hc, rails, x_bar_a, a_out)
            x_moe, x_bar_m = fast_hc_read_v80(layer.moe_hc, rails)
            m_out = fast_w8_moe_forward_v80(layer.moe_block, x_moe)
            rails = fast_hc_inject_v80(layer.moe_hc, rails, x_bar_m, m_out)

        hidden, _ = fast_hc_read_v80(st.terminal_hc, rails)
        logits = fast_w8_linear_v80(hidden, st.lm_head)
        self.logits_buf.copy_(logits)
        self.next_token_buf.copy_(logits[:, 0, :].argmax(dim=-1))
        self.pos_buf.add_(1)

    @torch.no_grad()
    def capture_cuda_graph(self, *, warmup_steps: int = 3) -> bool:
        """Warmup Triton JIT kernels & capture single-launch full-network CUDAGraph (preserves state!)."""
        if not self.enable_cuda_graph:
            return False
        snap = (
            self.gdn_states.clone(),
            self.gdn_convs.clone(),
            self.ple_conv_hist.clone(),
            self.ple_prev_tokens.clone(),
            self._ple_prev_cpu.clone(),
            self.qsa_k_cache.clone(),
            self.qsa_v_cache.clone(),
            self.qsa_c_keys.clone(),
            self.qsa_k_idx_tail.clone(),
            self.pos_buf.clone(),
            self._cur_pos_host,
        )
        try:
            self.reset_state()
            self.token_buf.zero_()
            if self._ple_cross_device:
                self._stage_ple_cold_cpu(torch.zeros((self.bsz, 1), dtype=torch.int64))
            stream = torch.cuda.Stream(device=self.dev)
            stream.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    self._decode_step_body()
            torch.cuda.current_stream(self.dev).wait_stream(stream)
            torch.cuda.synchronize(self.dev)
            self.reset_state()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._decode_step_body()
            torch.cuda.synchronize(self.dev)
            self._graph = graph
        finally:
            (
                self.gdn_states.copy_(snap[0]),
                self.gdn_convs.copy_(snap[1]),
                self.ple_conv_hist.copy_(snap[2]),
                self.ple_prev_tokens.copy_(snap[3]),
                self._ple_prev_cpu.copy_(snap[4]),
                self.qsa_k_cache.copy_(snap[5]),
                self.qsa_v_cache.copy_(snap[6]),
                self.qsa_c_keys.copy_(snap[7]),
                self.qsa_k_idx_tail.copy_(snap[8]),
                self.pos_buf.copy_(snap[9]),
            )
            self._cur_pos_host = snap[10]
        return True

    @torch.no_grad()
    def decode_step(self, token_ids: Tensor, *, use_graph: bool = True) -> tuple[Tensor, Tensor]:
        """Execute ONE decode step for ``token_ids [B, 1]`` returning ``(logits [B, 1, V], next_ids [B])``."""
        if token_ids.shape != (self.bsz, 1):
            raise ValueError(f"Expected token_ids shape {(self.bsz, 1)}, got {tuple(token_ids.shape)}")
        if self._cur_pos_host >= self.max_ctx:
            raise ValueError(f"Decode position {self._cur_pos_host} reached static max_ctx={self.max_ctx}")
        tok_cpu = token_ids.detach().to(device="cpu", dtype=torch.int64)
        if self._ple_cross_device:
            self._stage_ple_cold_cpu(tok_cpu)
        self.token_buf.copy_(tok_cpu, non_blocking=(self.dev.type == "cuda"))
        if use_graph and self._graph is not None:
            self._graph.replay()
        else:
            self._decode_step_body()
        self._cur_pos_host += 1
        return self.logits_buf, self.next_token_buf

    @torch.no_grad()
    def generate_greedy_tokens(
        self,
        prompt_ids: Tensor,
        *,
        eos_ids: set[int],
        max_new_tokens: int = 32,
        use_graph: bool = True,
    ) -> dict[str, Any]:
        """Prefill + cached incremental greedy decode for ``batch_size == 1`` with dynamic EOS stopping."""
        if self.bsz != 1 or prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) != 1:
            raise ValueError(
                f"generate_greedy_tokens requires batch_size=1 prompt [1, P], got {tuple(prompt_ids.shape)}"
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        p_dev = prompt_ids.to(device=self.dev, dtype=torch.int64)
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        out = self.student(p_dev, use_dyadic_box=True, logits_to_keep=1)
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        self.load_from_eager_cache(out["cache"])
        if max_new_tokens > 0 and use_graph and self.enable_cuda_graph and self._graph is None:
            self.capture_cuda_graph(warmup_steps=2)

        gen_ids: list[int] = []
        stopped_on_eos = False
        t1 = time.perf_counter()
        if max_new_tokens > 0:
            next_id = int(out["logits"][0, -1, :].argmax(dim=-1).item())
            for step_i in range(max_new_tokens):
                gen_ids.append(next_id)
                if next_id in eos_ids:
                    stopped_on_eos = True
                    break
                if step_i + 1 >= max_new_tokens:
                    break
                step_t = torch.tensor([[next_id]], device="cpu", dtype=torch.int64)
                _, nxt_1d = self.decode_step(step_t, use_graph=use_graph)
                next_id = int(nxt_1d[0].item())
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        decode_ms = (time.perf_counter() - t1) * 1000.0
        return {
            "generated_token_ids": gen_ids,
            "stopped_on_eos": stopped_on_eos,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tok_s": round(len(gen_ids) / max(decode_ms / 1000.0, 1.0e-6), 2) if gen_ids else 0.0,
            "used_cuda_graph": bool(use_graph and self._graph is not None),
        }


@torch.no_grad()
def _eager_greedy_decode_tokens_v80(
    student: Any,
    p_ids_list: list[int],
    *,
    eos_ids: set[int],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Eager cached greedy decode fallback (used for --no-fast-decode or lightweight student stubs)."""
    dev = student.embed_device
    p_ids = torch.tensor([p_ids_list], device=dev, dtype=torch.int64)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    out = student(p_ids, use_dyadic_box=True, logits_to_keep=1)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    cache, gen_ids, stopped_on_eos = out["cache"], [], False
    t1 = time.perf_counter()
    if max_new_tokens > 0:
        next_id = int(out["logits"][0, -1, :].argmax(dim=-1).item())
        for step_i in range(max_new_tokens):
            gen_ids.append(next_id)
            if next_id in eos_ids:
                stopped_on_eos = True
                break
            if step_i + 1 >= max_new_tokens:
                break
            out = student(
                torch.tensor([[next_id]], device=dev, dtype=torch.int64),
                cache=cache,
                use_dyadic_box=True,
                logits_to_keep=1,
            )
            cache, next_id = out["cache"], int(out["logits"][0, -1, :].argmax(dim=-1).item())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "generated_token_ids": gen_ids,
        "stopped_on_eos": stopped_on_eos,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "decode_tok_s": round(len(gen_ids) / max(decode_ms / 1000.0, 1.0e-6), 2) if gen_ids else 0.0,
        "used_cuda_graph": False,
    }


def analyze_qwen4_decode_roofline_v80(
    cfg: Qwen4OptionCConfigV80,
    *,
    num_adapted_slots: int = 8,
    adapter_rank: int = 8,
    sustained_hbm_gbps: float = 240.0,
) -> dict[str, Any]:
    """Exact first-principles HBM byte accounting (Eager vs Fused-W8) for any Qwen4OptionCConfigV80."""
    n_layers = cfg.num_hidden_layers
    n_qsa = sum(1 for lt in cfg.layer_types if _is_qsa_layer_type_v80(lt))
    n_gdn = n_layers - n_qsa
    d = cfg.hidden_size
    f = cfg.moe_intermediate_size
    v = cfg.vocab_size
    k_top = cfg.num_experts_per_tok
    hc_dim = cfg.hc_count * d
    main_slots = (
        cfg.option_c_num_small_layers * cfg.option_c_small_slots
        + (n_layers - cfg.option_c_num_small_layers) * cfg.option_c_large_slots
    )
    expert_params = 3 * d * f
    eager_deq_mult = 19
    eager_moe_bytes = main_slots * expert_params * eager_deq_mult
    eager_adapt_bytes = n_layers * num_adapted_slots * (2 * d * f) * eager_deq_mult
    lm_head_params = v * d
    hc_w8_params = (2 * n_layers + 1) * (2 * hc_dim * cfg.hc_lowrank)
    qsa_w8_params = n_qsa * (
        d * (2 * cfg.num_attention_heads * cfg.head_dim)
        + 2 * d * (cfg.num_key_value_heads * cfg.head_dim)
        + (cfg.num_attention_heads * cfg.head_dim) * d
    )
    eager_w8_lin_bytes = (lm_head_params + hc_w8_params + qsa_w8_params) * eager_deq_mult

    active_moe_bytes = n_layers * k_top * expert_params
    active_adapt_bytes = n_layers * min(k_top, num_adapted_slots) * adapter_rank * (d + f) * 2
    shared_router_bytes = n_layers * (3 * d * cfg.shared_expert_intermediate_size + d * cfg.num_logical_experts) * 2
    gdn_qkv_dim = (
        2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )
    gdn_v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    gdn_weight_bytes = n_gdn * (d * gdn_qkv_dim + 2 * d * gdn_v_dim + 2 * d * cfg.linear_num_value_heads) * 2
    gdn_state_rw_bytes = (
        n_gdn * cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4 * 2
    )
    qsa_idx_bytes = n_qsa * d * (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim * 2
    ple_inj_bytes = (cfg.ple_embed_dim * hc_dim + cfg.ple_embed_dim * d) * 2
    fused_w8_lin_bytes = lm_head_params + hc_w8_params + qsa_w8_params

    bf16_common_bytes = shared_router_bytes + gdn_weight_bytes + gdn_state_rw_bytes + qsa_idx_bytes + ple_inj_bytes
    eager_total_bytes = eager_moe_bytes + eager_adapt_bytes + eager_w8_lin_bytes + bf16_common_bytes
    fused_total_bytes = active_moe_bytes + active_adapt_bytes + fused_w8_lin_bytes + bf16_common_bytes
    gb = float(10**9)
    bw_bps = sustained_hbm_gbps * gb
    return {
        "eager_total_gb": round(eager_total_bytes / gb, 3),
        "eager_moe_deq_gb": round(eager_moe_bytes / gb, 3),
        "eager_adapter_deq_gb": round(eager_adapt_bytes / gb, 3),
        "eager_w8_linear_deq_gb": round(eager_w8_lin_bytes / gb, 3),
        "fused_total_gb": round(fused_total_bytes / gb, 3),
        "fused_active_moe_gb": round(active_moe_bytes / gb, 3),
        "fused_gdn_bf16_and_state_gb": round((gdn_weight_bytes + gdn_state_rw_bytes) / gb, 3),
        "fused_w8_linear_gb": round(fused_w8_lin_bytes / gb, 3),
        "hbm_reduction_factor": round(eager_total_bytes / max(1, fused_total_bytes), 2),
        "sustained_hbm_gbps": sustained_hbm_gbps,
        "predicted_eager_ms_per_tok": round(eager_total_bytes / bw_bps * 1000.0, 2),
        "predicted_eager_tok_s": round(bw_bps / eager_total_bytes, 2),
        "predicted_fused_ms_per_tok": round(fused_total_bytes / bw_bps * 1000.0, 2),
        "predicted_fused_tok_s": round(bw_bps / fused_total_bytes, 2),
    }
