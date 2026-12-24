# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Composed Qwen4 Option C decoder layer, MTP draft block & full executable text model."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from chord_v80.qwen4_moe_transpile.config_and_ledger import (
    Qwen4OptionCConfigV80,
    build_option_c_slot_schedule_v80,
)
from chord_v80.qwen4_moe_transpile.gdn_and_hc import (
    Qwen4GDNBlockV80,
    Qwen4HyperConnectionV80,
    Qwen4TerminalHCMixerV80,
)
from chord_v80.qwen4_moe_transpile.margin_weighted_transpile import (
    DEFAULT_GAMMA_FLOOR_M70_V80,
    DEFAULT_MARGIN_HINGE_ALPHA_M70_V80,
    compute_chunked_teacher_margin_weights_v80,
    margin_weighted_kl_and_hinge_loss_v80,
)
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80
from chord_v80.qwen4_moe_transpile.qsa_and_layers import (
    Qwen4QSASparseAttentionV80,
    Qwen4TeacherMoELayerV80,
    Qwen4TextRoPEV80,
    W8EmbeddingV80,
    W8LinearV80,
    _is_qsa_layer_type_v80,
    _qwen4_rms_norm_v80,
)
from chord_v80.qwen4_moe_transpile.tiered_ple import (
    PLEAddressingBuffersV80,
    Qwen4PLEInjectionV80,
    TieredLosslessPLETableV80,
    compute_ple_ngram_row_ids_v80,
)

__all__ = [
    "Qwen4DecoderLayerV80",
    "Qwen4MTPDraftBlockV80",
    "Qwen4OptionCModelV80",
    "Qwen4QSASparseAttentionV80",
    "Qwen4TeacherMoELayerV80",
    "Qwen4TextRoPEV80",
    "W8EmbeddingV80",
    "W8LinearV80",
    "compute_chunked_kl_and_agree_v80",
    "pack_student_non_expert_w8_v80",
]


def _kl_loss_strict_v80(teacher_logits: Tensor, student_logits: Tensor) -> Tensor:
    """Fail-closed FP32 forward-KL loss (zero silent broadcast allowed!)."""
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"KL shape mismatch: teacher_logits {tuple(teacher_logits.shape)} != "
            f"student_logits {tuple(student_logits.shape)}"
        )
    t_logp = F.log_softmax(teacher_logits.to(torch.float32), dim=-1)
    s_logp = F.log_softmax(student_logits.to(torch.float32), dim=-1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()


def _kl_and_agree_strict_v80(teacher_logits: Tensor, student_logits: Tensor) -> tuple[Tensor, float]:
    """Fail-closed FP32 forward-KL & greedy argmax agreement (zero silent broadcast allowed!)."""
    kl = _kl_loss_strict_v80(teacher_logits, student_logits)
    agree = float((teacher_logits.argmax(dim=-1) == student_logits.argmax(dim=-1)).to(torch.float32).mean().item())
    return kl, agree


def _eval_kl_chunk_v80(
    t_c: Tensor, s_c: Tensor, use_mw: bool, gamma_floor: float, hinge_alpha: float, w_sub: Tensor | None = None
) -> tuple[Tensor, float]:
    if use_mw:
        loss_c, info_c = margin_weighted_kl_and_hinge_loss_v80(
            t_c, s_c, gamma_floor=gamma_floor, margin_hinge_alpha=hinge_alpha, token_weights=w_sub
        )
        return loss_c, float(info_c["agree"].item())
    return _kl_and_agree_strict_v80(t_c, s_c)


def _kl_chunk_ckpt_v80(
    t_sub: Tensor, s_sub: Tensor, t_head: Callable[[Tensor], Tensor], s_head: Callable[[Tensor], Tensor],
    ag: list[float], use_mw: bool = False, gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    hinge_alpha: float = DEFAULT_MARGIN_HINGE_ALPHA_M70_V80, w_sub: Tensor | None = None,
) -> Tensor:
    with torch.no_grad():
        t_c = t_head(t_sub)
    s_c = s_head(s_sub)
    if use_mw or not ag:
        kl_c, ag_c = _eval_kl_chunk_v80(t_c, s_c, use_mw, gamma_floor, hinge_alpha, w_sub)
        if not ag:
            ag.append(ag_c)
        return kl_c
    return _kl_loss_strict_v80(t_c, s_c)


def compute_chunked_kl_and_agree_v80(
    teacher_hidden: Tensor,
    student_hidden: Tensor,
    teacher_lm_head: Callable[[Tensor], Tensor],
    student_lm_head: Callable[[Tensor], Tensor],
    *,
    token_chunk_size: int = 64,
    use_margin_weighted_kl: bool = False,
    gamma_floor: float = DEFAULT_GAMMA_FLOOR_M70_V80,
    margin_hinge_alpha: float = DEFAULT_MARGIN_HINGE_ALPHA_M70_V80,
) -> tuple[Tensor, float]:
    """Exact full-sequence forward-KL (or Lean #70 margin-weighted KL+hinge) in bounded token chunks."""
    if teacher_hidden.shape != student_hidden.shape:
        raise ValueError(f"Hidden shape mismatch: {tuple(teacher_hidden.shape)} != {tuple(student_hidden.shape)}")
    if token_chunk_size <= 0:
        raise ValueError(f"token_chunk_size must be positive, got {token_chunk_size}")
    d_m = int(teacher_hidden.shape[-1])
    t_flat, s_flat = teacher_hidden.reshape(-1, d_m), student_hidden.reshape(-1, d_m)
    n_tok, use_ckpt = int(t_flat.shape[0]), bool(torch.is_grad_enabled() and s_flat.requires_grad)
    mw_all: Tensor | None = None
    if use_margin_weighted_kl:
        mw_all, _ = compute_chunked_teacher_margin_weights_v80(
            t_flat, teacher_lm_head, gamma_floor=gamma_floor, token_chunk_size=token_chunk_size
        )
    kl_acc, agree_acc = torch.zeros((), device=s_flat.device, dtype=torch.float32), 0.0
    for s in range(0, n_tok, token_chunk_size):
        e = min(s + token_chunk_size, n_tok)
        t_sub, s_sub, w = t_flat[s:e], s_flat[s:e], float(e - s) / float(n_tok)
        w_sub = None if mw_all is None else mw_all[s:e]
        if use_ckpt:
            ag_box: list[float] = []
            kl_c = _grad_checkpoint(
                _kl_chunk_ckpt_v80, t_sub, s_sub, teacher_lm_head, student_lm_head, ag_box,
                use_margin_weighted_kl, gamma_floor, margin_hinge_alpha, w_sub, use_reentrant=False,
            )
            ag_c = ag_box[0]
        else:
            with torch.no_grad():
                t_c = teacher_lm_head(t_sub)
            kl_c, ag_c = _eval_kl_chunk_v80(
                t_c, student_lm_head(s_sub), use_margin_weighted_kl, gamma_floor, margin_hinge_alpha, w_sub
            )
        kl_acc, agree_acc = kl_acc + kl_c * w, agree_acc + ag_c * w
    return kl_acc, agree_acc


@torch.no_grad()
def pack_student_non_expert_w8_v80(model: Qwen4OptionCModelV80) -> Qwen4OptionCModelV80:
    """Pack all Lean #60 non-expert W8 projections (embed/lm_head/HC lowrank/QSA qkvo/MTP eh) in place."""

    def _pack(parent: nn.Module, attrs: tuple[str, ...]) -> None:
        for attr in attrs:
            mod = getattr(parent, attr)
            if isinstance(mod, nn.Linear):
                setattr(parent, attr, W8LinearV80.from_linear(mod))

    if isinstance(model.embed_tokens, nn.Embedding):
        model.embed_tokens = W8EmbeddingV80.from_embedding(model.embed_tokens)
    _pack(model, ("lm_head",))
    _pack(model.terminal_hc, ("mix_down", "mix_up"))
    for layer in model.layers:
        if isinstance(layer, Qwen4DecoderLayerV80):
            _pack(layer.attn_hc, ("mix_down", "mix_up"))
            _pack(layer.moe_hc, ("mix_down", "mix_up"))
            if isinstance(layer.attn_block, Qwen4QSASparseAttentionV80):
                _pack(layer.attn_block, ("q_proj", "k_proj", "v_proj", "o_proj"))
    if model.mtp_block is not None:
        _pack(model.mtp_block, ("eh_proj_e", "eh_proj_h"))
        for hc in (model.mtp_block.attn_hc, model.mtp_block.moe_hc, model.mtp_block.terminal_hc):
            _pack(hc, ("mix_down", "mix_up"))
        _pack(model.mtp_block.attn_block, ("q_proj", "k_proj", "v_proj", "o_proj"))
    return model


def _build_moe_block_v80(
    cfg: Qwen4OptionCConfigV80, num_physical_experts: int, *, is_teacher: bool, dtype: torch.dtype
) -> nn.Module:
    if is_teacher:
        return Qwen4TeacherMoELayerV80(
            cfg.hidden_size, cfg.num_logical_experts, cfg.moe_intermediate_size,
            top_k=cfg.num_experts_per_tok, dtype=dtype,
        )
    return Logical256AliasedMoEV80(
        cfg.hidden_size, cfg.num_logical_experts, num_physical_experts, cfg.moe_intermediate_size,
        top_k=cfg.num_experts_per_tok, dtype=dtype,
    )


def _record_moe_trace_v80(dst: dict[str, Any], x_m: Tensor, ids: Tensor, mass: Tensor, out: Tensor) -> None:
    dst["moe_input"], dst["moe_top_ids"] = x_m.detach(), ids.detach()
    dst["moe_top_mass"], dst["moe_output"] = mass.detach(), out.detach()


def _init_hc_w8_slots_v80(hc: Qwen4TerminalHCMixerV80, *, dtype: torch.dtype) -> None:
    """Replace HC low-rank linears with zero-init W8LinearV80 slots directly (zero dummy FP32 quantize scratch)."""
    hc.mix_down = W8LinearV80(hc.hc_dim, hc.lowrank, dtype=dtype)
    hc.mix_up = W8LinearV80(hc.lowrank, hc.hc_dim, dtype=dtype)


class Qwen4DecoderLayerV80(nn.Module):
    """Single Qwen4 Option C decoder layer (optional PLE injection + GDN/QSA HC + MoE HC)."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        layer_idx: int,
        *,
        num_physical_experts: int,
        is_teacher: bool = False,
        head_budget_schedule: Tensor | None = None,
        max_head_budget: int | None = None,
        quantize_w8_linears: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_idx, self.layer_type = layer_idx, cfg.layer_types[layer_idx]
        self.ple_inject = Qwen4PLEInjectionV80(cfg, dtype=dtype) if layer_idx == cfg.ple_inject_layer else None
        self.attn_hc = Qwen4HyperConnectionV80(cfg, dtype=dtype)
        if quantize_w8_linears:
            _init_hc_w8_slots_v80(self.attn_hc, dtype=dtype)
        if self.layer_type == "linear_attention":
            self.attn_block: nn.Module = Qwen4GDNBlockV80(cfg, dtype=dtype)
        else:
            self.attn_block = Qwen4QSASparseAttentionV80(
                cfg,
                head_budget_schedule=head_budget_schedule,
                max_head_budget=max_head_budget,
                quantize_w8_linears=quantize_w8_linears,
                dtype=dtype,
            )
        self.moe_hc = Qwen4HyperConnectionV80(cfg, dtype=dtype)
        if quantize_w8_linears:
            _init_hc_w8_slots_v80(self.moe_hc, dtype=dtype)
        self.moe_block = _build_moe_block_v80(cfg, num_physical_experts, is_teacher=is_teacher, dtype=dtype)

    def forward(
        self,
        rails: Tensor,
        *,
        ple_embed: Tensor | None = None,
        layer_state: dict[str, Any] | None = None,
        use_dyadic_box: bool = True,
        return_trace: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        st_in, next_st = layer_state or {}, {}
        if self.ple_inject is not None and ple_embed is not None:
            rails, next_st["ple_conv_hist"] = self.ple_inject(rails, ple_embed, conv_history=st_in.get("ple_conv_hist"))
        x_attn, x_bar_a = self.attn_hc.read(rails)
        if isinstance(self.attn_block, Qwen4GDNBlockV80):
            a_out, next_st["gdn_state"], next_st["gdn_conv"] = self.attn_block(
                x_attn, state=st_in.get("gdn_state"), conv_state=st_in.get("gdn_conv")
            )
        else:
            a_out, next_st["qsa_cache"] = self.attn_block(
                x_attn, kv_cache=st_in.get("qsa_cache"), use_dyadic_box=use_dyadic_box, return_head_stats=return_trace
            )
        del x_attn
        rails = self.attn_hc.inject(rails, x_bar_a, a_out)
        del x_bar_a, a_out
        x_moe, x_bar_m = self.moe_hc.read(rails)
        m_out, top_ids, top_mass = self.moe_block(x_moe)
        if return_trace:
            _record_moe_trace_v80(next_st, x_moe, top_ids, top_mass, m_out)
        del x_moe, top_ids, top_mass
        rails = self.moe_hc.inject(rails, x_bar_m, m_out)
        del x_bar_m, m_out
        return rails, next_st


class Qwen4MTPDraftBlockV80(nn.Module):
    """Native Qwen4 MTP draft block (exact Lean #60 ``draft`` anatomy: QSA + HC + MoE + terminal mixer)."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        *,
        num_physical_experts: int,
        is_teacher: bool = False,
        head_budget_schedule: Tensor | None = None,
        max_head_budget: int | None = None,
        quantize_w8_linears: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model, self.hc_count, self.eps = cfg.hidden_size, cfg.hc_count, 1.0e-6
        self.enorm_w = nn.Parameter(torch.zeros(self.d_model, dtype=dtype))
        self.hnorm_w = nn.Parameter(torch.zeros(self.hc_count * self.d_model, dtype=dtype))
        if quantize_w8_linears:
            self.eh_proj_e: nn.Module = W8LinearV80(self.d_model, self.d_model, dtype=dtype)
            self.eh_proj_h: nn.Module = W8LinearV80(self.d_model, self.d_model, dtype=dtype)
        else:
            self.eh_proj_e = nn.Linear(self.d_model, self.d_model, bias=False, dtype=dtype)
            self.eh_proj_h = nn.Linear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.attn_hc = Qwen4HyperConnectionV80(cfg, dtype=dtype)
        self.attn_block = Qwen4QSASparseAttentionV80(
            cfg,
            head_budget_schedule=head_budget_schedule,
            max_head_budget=max_head_budget,
            quantize_w8_linears=quantize_w8_linears,
            dtype=dtype,
        )
        self.moe_hc = Qwen4HyperConnectionV80(cfg, dtype=dtype)
        self.moe_block = _build_moe_block_v80(cfg, num_physical_experts, is_teacher=is_teacher, dtype=dtype)
        self.terminal_hc = Qwen4TerminalHCMixerV80(cfg, dtype=dtype)
        if quantize_w8_linears:
            _init_hc_w8_slots_v80(self.attn_hc, dtype=dtype)
            _init_hc_w8_slots_v80(self.moe_hc, dtype=dtype)
            _init_hc_w8_slots_v80(self.terminal_hc, dtype=dtype)

    def forward(
        self,
        prev_hidden: Tensor,
        next_embed: Tensor,
        *,
        mtp_cache: dict[str, Any] | None = None,
        use_dyadic_box: bool = True,
        return_trace: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        if prev_hidden.ndim == 4 and tuple(prev_hidden.shape[2:]) == (self.hc_count, self.d_model):
            prev_rails = prev_hidden
        elif prev_hidden.ndim == 3 and int(prev_hidden.shape[2]) == self.hc_count * self.d_model:
            prev_rails = prev_hidden.reshape(prev_hidden.shape[0], prev_hidden.shape[1], self.hc_count, self.d_model)
        elif prev_hidden.ndim == 3 and int(prev_hidden.shape[2]) == self.d_model:
            prev_rails = prev_hidden.unsqueeze(2).expand(-1, -1, self.hc_count, -1)
        else:
            raise ValueError(f"Unexpected MTP prev_hidden shape {tuple(prev_hidden.shape)}")
        h_norm = _qwen4_rms_norm_v80(prev_rails, self.hnorm_w.view(self.hc_count, self.d_model), self.eps)
        e_norm = _qwen4_rms_norm_v80(next_embed, self.enorm_w, self.eps)
        rails = self.eh_proj_h(h_norm) + self.eh_proj_e(e_norm).unsqueeze(2)
        del prev_rails, h_norm, e_norm
        x_a, xb_a = self.attn_hc.read(rails)
        a_out, qsa_st = self.attn_block(
            x_a,
            kv_cache=(mtp_cache or {}).get("qsa_cache"),
            use_dyadic_box=use_dyadic_box,
            return_head_stats=return_trace,
        )
        del x_a
        rails = self.attn_hc.inject(rails, xb_a, a_out)
        del xb_a, a_out
        x_m, xb_m = self.moe_hc.read(rails)
        m_out, top_ids, top_mass = self.moe_block(x_m)
        st: dict[str, Any] = {"qsa_cache": qsa_st}
        if return_trace:
            _record_moe_trace_v80(st, x_m, top_ids, top_mass, m_out)
        del x_m, top_ids, top_mass
        rails = self.moe_hc.inject(rails, xb_m, m_out)
        del xb_m, m_out
        return self.terminal_hc(rails), st


class Qwen4OptionCModelV80(nn.Module):
    """Complete executable Qwen4-35B-A3B -> 12B Option C student (or exact HF-aligned BF16 teacher)."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        *,
        slot_schedule: list[int] | None = None,
        mtp_slots: int | None = None,
        is_teacher: bool = False,
        ple_table: TieredLosslessPLETableV80,
        ple_buffers: PLEAddressingBuffersV80,
        head_budget_schedule: Tensor | None = None,
        max_head_budget: int | None = None,
        budget_policy: str = "uniform_uncalibrated_fallback",
        quantize_embed_w8: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.cfg, self.is_teacher, self.budget_policy, self.exec_dtype = cfg, is_teacher, budget_policy, dtype
        self.gradient_checkpointing: bool = False
        use_w8 = bool(quantize_embed_w8 and not is_teacher)
        dev_ctx = torch.device(device) if device is not None else contextlib.nullcontext()
        with dev_ctx:
            if use_w8:
                self.embed_tokens: nn.Module = W8EmbeddingV80(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
                self.lm_head: nn.Module = W8LinearV80(cfg.hidden_size, cfg.vocab_size, dtype=dtype)
            else:
                self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
                self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dtype)
            self.ple_table = ple_table
            self.register_buffer(
                "ple_layer_multipliers", ple_buffers.layer_multipliers.detach().to(device=device, dtype=torch.int64)
            )
            self.register_buffer(
                "ple_ngram_heads_offsets", ple_buffers.ngram_heads_offsets.detach().to(device=device, dtype=torch.int64)
            )
            self.register_buffer(
                "ple_ngram_heads_vocab_sizes",
                ple_buffers.ngram_heads_vocab_sizes.detach().to(device=device, dtype=torch.int64),
            )
            self._ple_shard_rows, self._ple_total_rows = int(ple_buffers.shard_rows), int(ple_buffers.total_rows)
            self._ple_eos_token_id, self._ple_from_checkpoint = (
                ple_buffers.eos_token_id,
                bool(ple_buffers.from_checkpoint),
            )

            sched = (
                slot_schedule
                if slot_schedule is not None
                else build_option_c_slot_schedule_v80(cfg)["main_layer_slots"]
            )
            if len(sched) != cfg.num_hidden_layers:
                raise ValueError("slot_schedule length must match num_hidden_layers")
            self.main_slot_schedule = list(sched)
            eff_mtp = (
                cfg.num_logical_experts
                if is_teacher
                else (mtp_slots if mtp_slots is not None else cfg.mtp_physical_slots)
            )
            self.mtp_slots = eff_mtp

            layers: list[nn.Module] = []
            qsa_i = 0
            for l_idx in range(cfg.num_hidden_layers):
                hb = None
                if _is_qsa_layer_type_v80(cfg.layer_types[l_idx]):
                    hb = head_budget_schedule[qsa_i] if head_budget_schedule is not None else None
                    qsa_i += 1
                layers.append(
                    Qwen4DecoderLayerV80(
                        cfg,
                        l_idx,
                        num_physical_experts=cfg.num_logical_experts if is_teacher else sched[l_idx],
                        is_teacher=is_teacher,
                        head_budget_schedule=hb,
                        max_head_budget=max_head_budget,
                        quantize_w8_linears=use_w8,
                        dtype=dtype,
                    )
                )
            self.layers = nn.ModuleList(layers)
            self.terminal_hc = Qwen4TerminalHCMixerV80(cfg, dtype=dtype)
            if use_w8:
                _init_hc_w8_slots_v80(self.terminal_hc, dtype=dtype)
            if cfg.num_mtp_layers > 0:
                hb_mtp = head_budget_schedule[qsa_i] if head_budget_schedule is not None else None
                self.mtp_block: Qwen4MTPDraftBlockV80 | None = Qwen4MTPDraftBlockV80(
                    cfg,
                    num_physical_experts=eff_mtp,
                    is_teacher=is_teacher,
                    head_budget_schedule=hb_mtp,
                    max_head_budget=max_head_budget,
                    quantize_w8_linears=use_w8,
                    dtype=dtype,
                )
            else:
                self.mtp_block = None

    @property
    def embed_device(self) -> torch.device:
        if isinstance(self.embed_tokens, W8EmbeddingV80):
            return self.embed_tokens.weight_w8.device
        return self.embed_tokens.weight.device

    @property
    def ple_buffers(self) -> PLEAddressingBuffersV80:
        return PLEAddressingBuffersV80(
            layer_multipliers=self.ple_layer_multipliers,
            ngram_heads_offsets=self.ple_ngram_heads_offsets,
            ngram_heads_vocab_sizes=self.ple_ngram_heads_vocab_sizes,
            shard_rows=self._ple_shard_rows,
            total_rows=self._ple_total_rows,
            eos_token_id=self._ple_eos_token_id,
            from_checkpoint=self._ple_from_checkpoint,
        )

    def forward(
        self,
        input_ids: Tensor,
        *,
        cache: dict[str, Any] | None = None,
        use_dyadic_box: bool = True,
        return_traces: bool = False,
        logits_to_keep: int | None = None,
        return_logits: bool = True,
        prefetched_ple_cold_rows: Tensor | None = None,
        gradient_checkpointing: bool | None = None,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be 2D [B, T]")
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        tok_emb = self.embed_tokens(input_ids)
        rails = tok_emb.unsqueeze(2).expand(-1, -1, self.cfg.hc_count, -1).clone()
        r_dev, r_dt = rails.device, rails.dtype
        del tok_emb

        # Exact HF PLE trigram history retention across cached decode steps + EOS padding (compact clone!).
        eos_id = int(self._ple_eos_token_id) if self._ple_eos_token_id is not None else 0
        hist_len = max(0, self.cfg.ngram_size - 1)
        prev_toks = (cache or {}).get("ple_prev_tokens")
        if hist_len > 0:
            if isinstance(prev_toks, Tensor):
                p_hist = prev_toks.to(device=input_ids.device, dtype=torch.int64)
            else:
                p_hist = torch.full((bsz, hist_len), eos_id, device=input_ids.device, dtype=torch.int64)
            full_ids = torch.cat([p_hist, input_ids.to(torch.int64)], dim=1)
            next_prev_toks = full_ids[:, -hist_len:].clone()
        else:
            full_ids = input_ids.to(torch.int64)
            next_prev_toks = full_ids[:, :0].clone()

        ple_addr = compute_ple_ngram_row_ids_v80(full_ids, self.ple_buffers, pad_token_id=eos_id)
        row_ids = ple_addr["row_ids"][:, -seq_len:, :].clone()
        del full_ids, ple_addr

        def _lookup_ple() -> tuple[Tensor, Tensor]:
            lu = (
                self.ple_table.lookup(row_ids, prefetched_cold_rows=prefetched_ple_cold_rows)
                if prefetched_ple_cold_rows is not None
                else self.ple_table.lookup(row_ids)
            )
            emb = lu["embeddings"].reshape(bsz, seq_len, self.cfg.ple_embed_dim).to(device=r_dev, dtype=r_dt)
            return emb, lu["cold_mask"]

        use_ckpt = (
            (self.gradient_checkpointing if gradient_checkpointing is None else bool(gradient_checkpointing))
            and torch.is_grad_enabled()
            and not return_traces
            and cache is None
        )
        ple_cold_mask: Tensor | None = None
        prev_layers = (cache or {}).get("layers", {})
        next_layers: dict[int, dict[str, Any]] = {}
        for l_idx, layer in enumerate(self.layers):
            ple_in: Tensor | None = None
            if l_idx == self.cfg.ple_inject_layer:
                ple_in, ple_cold_mask = _lookup_ple()
            if use_ckpt:

                def _ckpt_layer(r_in: Tensor, p_in: Tensor | None, _ly: nn.Module = layer) -> Tensor:
                    return _ly(r_in, ple_embed=p_in, use_dyadic_box=use_dyadic_box, return_trace=False)[0]

                rails = _grad_checkpoint(_ckpt_layer, rails, ple_in, use_reentrant=False)
                next_layers[l_idx] = {}
            else:
                rails, next_layers[l_idx] = layer(
                    rails,
                    ple_embed=ple_in,
                    layer_state=prev_layers.get(l_idx),
                    use_dyadic_box=use_dyadic_box,
                    return_trace=return_traces,
                )
            del ple_in

        hidden = self.terminal_hc(rails)
        final_rails = rails if return_traces else None
        del rails
        if not return_logits:
            eff_keep = 0
            logits: Tensor | None = None
        else:
            if logits_to_keep is None:
                est_logit_bytes = bsz * seq_len * self.cfg.vocab_size * int(hidden.element_size())
                eff_keep = 1 if (not self.is_teacher and est_logit_bytes > 256 * (1 << 20)) else seq_len
            else:
                if logits_to_keep < 0:
                    raise ValueError(f"logits_to_keep must be >= 0, got {logits_to_keep}")
                # Exact HF Qwen4MoeForCausalLM semantics: 0 keeps ALL seq_len logits; k > 0 keeps last min(k, seq_len).
                eff_keep = seq_len if logits_to_keep == 0 else min(int(logits_to_keep), seq_len)
            logits = self.lm_head(hidden[:, -eff_keep:, :])
        return {
            "logits": logits, "hidden": hidden,
            "cache": {"layers": next_layers, "ple_prev_tokens": next_prev_toks},
            "ple_cold_mask": ple_cold_mask, "ple_row_ids": row_ids, "logits_to_keep_applied": eff_keep,
            **({"layer_traces": next_layers, "rails": final_rails} if return_traces else {}),
        }

    def draft_mtp(
        self,
        prev_hidden: Tensor,
        next_token_ids: Tensor,
        *,
        mtp_cache: dict[str, Any] | None = None,
        use_dyadic_box: bool = True,
        return_trace: bool = False,
    ) -> dict[str, Any]:
        if self.mtp_block is None:
            raise ValueError("Model was built without an MTP draft block")
        h_draft, st = self.mtp_block(
            prev_hidden,
            self.embed_tokens(next_token_ids),
            mtp_cache=mtp_cache,
            use_dyadic_box=use_dyadic_box,
            return_trace=return_trace,
        )
        return {"draft_logits": self.lm_head(h_draft), "draft_hidden": h_draft, "mtp_cache": st}
