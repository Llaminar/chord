# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 MacroBlock/Model, Qwen3.5/3.8 Hybrid Teacher & official HF weight adapter.

Modularized from `benchmarks/v7_0_transport/chord_v70_macroblock.py` with zero behavioral or
numerical changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .config_and_norms import (
    AlternatingRailSwiGLUV70,
    ChordV70Config,
    QwenHybridTeacherConfig,
    RMSNormV70,
    SwiGLUFFNV70,
    _has_ieee_subnormal_or_nonfinite,
)
from .delta_net import (
    ChordV70DeltaSubLayer,
    QwenDeltaSubLayer,
)
from .grouped_paged import (
    PositiveNullAnchorPagedAttentionV70,
)


# ============================================================================
# SECTION 1: Chord v7.0 Attention Sub-Layer, Macro-Block & Student Model
# ============================================================================

class ChordV70AttnSubLayer(nn.Module):
    """Boundary intermediate semantic paged-attention sub-layer inside a `ChordV70MacroBlock`."""

    def __init__(self, cfg: ChordV70Config, macro_idx: int = 0) -> None:
        super().__init__()
        ffn_w = cfg.ffn_size_for_layer(macro_idx, cfg.delta_per_macro)
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mixer = PositiveNullAnchorPagedAttentionV70(
            cfg.hidden_size,
            cfg.attn_num_q_heads,
            cfg.attn_num_kv_heads,
            cfg.attn_head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            qk_norm_gain_free=False,
            qk_norm_unit_offset=False,
            use_clos3_o_proj=cfg.use_clos3,
            strict_clos3=cfg.strict_clos3,
            clos_b=cfg.clos_b,
            clos_a_mid=cfg.clos_a_mid,
            default_mode=cfg.attn_mode,
            window_size=cfg.window_size,
            page_size=cfg.page_size,
            secant_rank=cfg.secant_rank,
            page_open_tol=cfg.page_open_tol,
            sink_tokens=cfg.sink_tokens,
            page_outliers=cfg.page_outliers,
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, ffn_w)
        self.use_reversible_rails = bool(cfg.use_reversible_rails)
        if self.use_reversible_rails:
            self.rail_ffn: AlternatingRailSwiGLUV70 | None = AlternatingRailSwiGLUV70(
                cfg.hidden_size,
                ffn_w,
                n_stages=cfg.ffn_stages_per_rail,
                rms_norm_eps=cfg.rms_norm_eps,
                gain_free=cfg.absorbed_rms_gains,
            )
            with torch.no_grad():
                # Zero-init down_proj of auxiliary reversible stages so Step 0 preserves exact zero-shot transport
                for stg in self.rail_ffn.stages:
                    stg.down_proj.weight.zero_()
        else:
            self.rail_ffn = None

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_out, m_info = self.mixer(
            xn,
            doc_ids=doc_ids,
            positions=positions,
            mode=attn_mode,
            return_trace=return_trace,
            _need_cert=return_trace,
        )
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        rail_traces: list[dict[str, torch.Tensor]] | None = None
        if self.use_reversible_rails and self.rail_ffn is not None:
            if return_trace:
                u_r, v_r, rail_traces = self.rail_ffn.forward_rails(h_out, h_out, return_trace=True)  # type: ignore[misc]
            else:
                u_r, v_r = self.rail_ffn.forward_rails(h_out, h_out)  # type: ignore[misc]
            work_dtype = torch.float64 if h_out.dtype == torch.float64 else torch.float32
            with torch.amp.autocast(device_type=h_out.device.type, enabled=False):
                h_out = (0.5 * u_r.to(dtype=work_dtype) + 0.5 * v_r.to(dtype=work_dtype)).to(dtype=h_out.dtype)
        if return_trace:
            assert f_tr is not None
            tr_a: dict[str, Any] = {
                "h_in": h,
                "x_norm": xn,
                **m_info,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
            if rail_traces is not None:
                tr_a["rail_ffn_traces"] = rail_traces
            return h_out, tr_a
        return h_out


class ChordV70MacroBlock(nn.Module):
    """Qwen3.5/3.8-isomorphic Chord v7.0 Macro-Block: `delta_per_macro` Delta banks + 1 Paged Attn boundary."""

    def __init__(self, cfg: ChordV70Config, macro_idx: int) -> None:
        super().__init__()
        self.macro_idx = int(macro_idx)
        self.deltas = nn.ModuleList([ChordV70DeltaSubLayer(cfg, macro_idx, j) for j in range(cfg.delta_per_macro)])
        self.attn = ChordV70AttnSubLayer(cfg, macro_idx)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h_in = h
        delta_traces: list[dict[str, Any]] = []
        for d_layer in self.deltas:
            res = d_layer(h, doc_ids=doc_ids, return_trace=return_trace)
            if return_trace:
                h, d_tr = res  # type: ignore[misc]
                delta_traces.append(d_tr)
            else:
                h = res  # type: ignore[assignment]
        a_res = self.attn(h, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=return_trace)
        if return_trace:
            h, a_tr = a_res  # type: ignore[misc]
            return h, {
                "macro_idx": self.macro_idx,
                "h_in": h_in,
                "delta_traces": delta_traces,
                "attn_trace": a_tr,
                "h_out": h,
            }
        return a_res  # type: ignore[return-value]


class ChordV70Model(nn.Module):
    """Complete Chord v7.0 Macro-Block Student Model (exact Lean `Chord.V70` correspondence)."""

    def __init__(self, cfg: ChordV70Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.macro_blocks = nn.ModuleList([ChordV70MacroBlock(cfg, m) for m in range(cfg.n_macro_blocks)])
        self.final_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=cfg.absorbed_rms_gains, unit_offset=False
        )
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
        if doc_ids is not None and tuple(doc_ids.shape) != tuple(input_ids.shape):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {tuple(input_ids.shape)}")
        if positions is not None and tuple(positions.shape) != tuple(input_ids.shape):
            raise ValueError(f"positions shape {tuple(positions.shape)} != input_ids shape {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        h_embed = h
        macro_traces: list[dict[str, Any]] = []
        for blk in self.macro_blocks:
            res = blk(h, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=return_trace)
            if return_trace:
                h, m_tr = res  # type: ignore[misc]
                macro_traces.append(m_tr)
            else:
                h = res  # type: ignore[assignment]
        h_final_pre = h
        h_final_post = self.final_norm(h)
        logits = self.lm_head(h_final_post)
        if return_trace:
            return logits, {
                "h_embed": h_embed,
                "macro_traces": macro_traces,
                "h_final_pre_norm": h_final_pre,
                "h_final_post_norm": h_final_post,
                "logits": logits,
            }
        return logits

    def forward_with_traces(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mode: str | None = None,
    ) -> dict[str, Any]:
        _, trace = self.forward(
            input_ids, doc_ids=doc_ids, positions=positions, attn_mode=attn_mode, return_trace=True
        )
        return trace  # type: ignore[return-value]


# ============================================================================
# SECTION 2: Qwen3.5 / Qwen3.8 Hybrid Teacher Attention Sub-Layer & Model
# ============================================================================

class QwenAttnSubLayer(nn.Module):
    """Single Qwen3.5/3.8 Gated Full-Attention decoder layer (`1+w` RMSNorm + partial-RoPE attn + `SwiGLU`)."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.input_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mixer = PositiveNullAnchorPagedAttentionV70(
            cfg.hidden_size,
            cfg.attn_num_q_heads,
            cfg.attn_num_kv_heads,
            cfg.attn_head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            qk_norm_gain_free=False,
            qk_norm_unit_offset=cfg.rmsnorm_unit_offset,
            use_clos3_o_proj=False,
            default_mode="exact",
        )
        self.post_attn_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.mlp = SwiGLUFFNV70(cfg.hidden_size, cfg.ffn_size)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        xn = self.input_norm(h)
        m_out, m_info = self.mixer(xn, doc_ids=doc_ids, positions=positions, mode="exact", return_trace=return_trace)
        h_mid = h + m_out
        fn = self.post_attn_norm(h_mid)
        f_res = self.mlp(fn, return_trace=return_trace)
        if return_trace:
            f_out, f_tr = f_res  # type: ignore[misc]
        else:
            f_out = f_res  # type: ignore[assignment]
            f_tr = None
        h_out = h_mid + f_out
        if return_trace:
            assert f_tr is not None
            return h_out, {
                "h_in": h,
                "x_norm": xn,
                **m_info,
                "h_mid": h_mid,
                "ffn_x_norm": fn,
                "ffn_gate_pre": f_tr["gate_pre"],
                "ffn_up_pre": f_tr["up_pre"],
                "ffn_out": f_tr["out"],
                "h_out": h_out,
            }
        return h_out


class QwenHybridTeacherBlock(nn.Module):
    """One teacher macro-block: `3x Gated DeltaNet + 1x Partial-RoPE Gated Full Attention`."""

    def __init__(self, cfg: QwenHybridTeacherConfig, macro_idx: int) -> None:
        super().__init__()
        self.macro_idx = int(macro_idx)
        self.deltas = nn.ModuleList([QwenDeltaSubLayer(cfg) for _ in range(cfg.delta_per_macro)])
        self.attn = QwenAttnSubLayer(cfg)

    def forward(
        self,
        h: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h_in = h
        delta_traces: list[dict[str, Any]] = []
        for d_layer in self.deltas:
            res = d_layer(h, doc_ids=doc_ids, return_trace=return_trace)
            if return_trace:
                h, d_tr = res  # type: ignore[misc]
                delta_traces.append(d_tr)
            else:
                h = res  # type: ignore[assignment]
        a_res = self.attn(h, doc_ids=doc_ids, positions=positions, return_trace=return_trace)
        if return_trace:
            h, a_tr = a_res  # type: ignore[misc]
            return h, {
                "macro_idx": self.macro_idx,
                "h_in": h_in,
                "delta_traces": delta_traces,
                "attn_trace": a_tr,
                "h_out": h,
            }
        return a_res  # type: ignore[return-value]


class QwenHybridTeacher(nn.Module):
    """Clean reference Qwen3.5/3.8 hybrid teacher for Stage 1 (`128->64`) and Stage 2 (`512->256`) validation."""

    def __init__(self, cfg: QwenHybridTeacherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.macro_blocks = nn.ModuleList([QwenHybridTeacherBlock(cfg, m) for m in range(cfg.n_macro_blocks)])
        self.final_norm = RMSNormV70(
            cfg.hidden_size, eps=cfg.rms_norm_eps, gain_free=False, unit_offset=cfg.rmsnorm_unit_offset
        )
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
        if doc_ids is not None and tuple(doc_ids.shape) != tuple(input_ids.shape):
            raise ValueError(f"doc_ids shape {tuple(doc_ids.shape)} != input_ids shape {tuple(input_ids.shape)}")
        if positions is not None and tuple(positions.shape) != tuple(input_ids.shape):
            raise ValueError(f"positions shape {tuple(positions.shape)} != input_ids shape {tuple(input_ids.shape)}")
        h = self.embed_tokens(input_ids)
        h_embed = h
        macro_traces: list[dict[str, Any]] = []
        for blk in self.macro_blocks:
            res = blk(h, doc_ids=doc_ids, positions=positions, return_trace=return_trace)
            if return_trace:
                h, m_tr = res  # type: ignore[misc]
                macro_traces.append(m_tr)
            else:
                h = res  # type: ignore[assignment]
        h_final_pre = h
        h_final_post = self.final_norm(h)
        logits = self.lm_head(h_final_post)
        if return_trace:
            return logits, {
                "h_embed": h_embed,
                "macro_traces": macro_traces,
                "h_final_pre_norm": h_final_pre,
                "h_final_post_norm": h_final_post,
                "logits": logits,
            }
        return logits

    def forward_with_traces(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _, trace = self.forward(input_ids, doc_ids=doc_ids, positions=positions, return_trace=True)
        return trace  # type: ignore[return-value]


# Alias matching #357
QwenHybridTeacherModel = QwenHybridTeacher


# ============================================================================
# SECTION 7: Canonical Weight Dataclasses & Official HF Qwen3.5/3.8 Adapter
# ============================================================================

@dataclass
class CanonicalDeltaSubLayerWeights:
    """Canonical extracted weights for one Qwen3.5/3.8 Gated DeltaNet decoder layer (`1+w` resolved!)."""

    input_norm_gain: torch.Tensor        # [d_T] effective gain (1 + w already applied!)
    in_proj_qkv: torch.Tensor            # [2*key_dim + value_dim, d_T]
    in_proj_z: torch.Tensor              # [value_dim, d_T]
    in_proj_a: torch.Tensor              # [num_v_heads, d_T]
    in_proj_b: torch.Tensor              # [num_v_heads, d_T]
    conv1d_weight: torch.Tensor          # [2*key_dim + value_dim, 1, conv_kernel_size]
    conv1d_bias: torch.Tensor | None     # optional [2*key_dim + value_dim]
    A_log: torch.Tensor                  # [num_v_heads]
    dt_bias: torch.Tensor                # [num_v_heads]
    norm_weight: torch.Tensor            # [head_v_dim] (RMSNormGated weight)
    out_proj: torch.Tensor               # [d_T, value_dim]
    post_attn_norm_gain: torch.Tensor    # [d_T] effective gain (1 + w already applied!)
    gate_proj: torch.Tensor              # [ffn_size, d_T]
    up_proj: torch.Tensor                # [ffn_size, d_T]
    down_proj: torch.Tensor              # [d_T, ffn_size]


@dataclass
class CanonicalAttnSubLayerWeights:
    """Canonical extracted weights for one Qwen3.5/3.8 Gated Full-Attention layer (`1+w` resolved!)."""

    input_norm_gain: torch.Tensor        # [d_T] effective gain
    q_proj: torch.Tensor                 # [2 * num_q_heads * head_dim, d_T]
    k_proj: torch.Tensor                 # [num_kv_heads * head_dim, d_T]
    v_proj: torch.Tensor                 # [num_kv_heads * head_dim, d_T]
    q_norm_gain: torch.Tensor            # [head_dim] effective gain
    k_norm_gain: torch.Tensor            # [head_dim] effective gain
    o_proj: torch.Tensor                 # [d_T, num_q_heads * head_dim]
    post_attn_norm_gain: torch.Tensor    # [d_T] effective gain
    gate_proj: torch.Tensor              # [ffn_size, d_T]
    up_proj: torch.Tensor                # [ffn_size, d_T]
    down_proj: torch.Tensor              # [d_T, ffn_size]


@dataclass
class CanonicalMacroBlockWeights:
    """Canonical weights for one macro-block (`3x DeltaNet + 1x Gated Full Attention`)."""

    macro_idx: int
    deltas: tuple[CanonicalDeltaSubLayerWeights, ...]
    attn: CanonicalAttnSubLayerWeights


@dataclass
class CanonicalTeacherWeights:
    """Complete canonical teacher weight bundle ready for `atg_transport_v70.py`."""

    config: QwenHybridTeacherConfig
    embed_tokens: torch.Tensor           # [vocab_size, d_T]
    final_norm_gain: torch.Tensor        # [d_T] effective gain (1 + w already applied!)
    lm_head: torch.Tensor                # [vocab_size, d_T]
    macro_blocks: tuple[CanonicalMacroBlockWeights, ...]
    source_format: str                   # "hf_vlm" | "hf_text" | "chord_teacher"


def _resolve_teacher_config(config: QwenHybridTeacherConfig | dict[str, Any]) -> QwenHybridTeacherConfig:
    if isinstance(config, QwenHybridTeacherConfig):
        return config
    if not isinstance(config, dict):
        raise TypeError(f"config must be QwenHybridTeacherConfig or dict, got {type(config).__name__}")
    # Support official HuggingFace Qwen3_5ForConditionalGeneration nested `text_config` dicts!
    tc = dict(config.get("text_config", config))
    if "hidden_act" in tc and tc["hidden_act"] is not None and str(tc["hidden_act"]) != "silu":
        raise ValueError(f"Unsupported hidden_act={tc['hidden_act']!r}; Qwen3.5/3.8 Chord v7.0 requires 'silu'")
    n_layers = int(tc["num_hidden_layers"])
    # Official Qwen3.5/3.8 `full_attention_interval` (default 4 -> 3 DeltaNet + 1 Full Attn)
    interval = int(tc.get("full_attention_interval", 4))
    if interval < 2 or (n_layers % interval != 0):
        raise ValueError(f"num_hidden_layers={n_layers} not divisible by full_attention_interval={interval}")
    if "layer_types" in tc and tc["layer_types"] is not None:
        ltypes = list(tc["layer_types"])
        if len(ltypes) != n_layers:
            raise ValueError(f"layer_types length {len(ltypes)} != num_hidden_layers {n_layers}")
        for idx, lt in enumerate(ltypes):
            exp = "full_attention" if ((idx + 1) % interval == 0) else "linear_attention"
            if lt != exp:
                raise ValueError(f"layer_types[{idx}]={lt!r} != expected {exp!r} for interval={interval}")
    rope_params = tc.get("rope_parameters", {}) if isinstance(tc.get("rope_parameters"), dict) else {}
    return QwenHybridTeacherConfig(
        vocab_size=int(tc["vocab_size"]),
        hidden_size=int(tc["hidden_size"]),
        n_macro_blocks=n_layers // interval,
        delta_per_macro=interval - 1,
        ffn_size=int(tc["intermediate_size"]),
        delta_num_k_heads=int(tc["linear_num_key_heads"]),
        delta_num_v_heads=int(tc["linear_num_value_heads"]),
        delta_head_k_dim=int(tc["linear_key_head_dim"]),
        delta_head_v_dim=int(tc["linear_value_head_dim"]),
        conv_kernel_size=int(tc.get("linear_conv_kernel_dim", 4)),
        attn_num_q_heads=int(tc["num_attention_heads"]),
        attn_num_kv_heads=int(tc["num_key_value_heads"]),
        attn_head_dim=int(tc["head_dim"]),
        partial_rotary_factor=float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))),
        rope_theta=float(rope_params.get("rope_theta", tc.get("rope_theta", 1.0e7))),
        rms_norm_eps=float(tc.get("rms_norm_eps", 1.0e-6)),
        rmsnorm_unit_offset=bool(tc.get("rmsnorm_unit_offset", True)),
        tie_word_embeddings=bool(tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
    )


def _check_tensor(
    sd: dict[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    if key not in sd:
        raise KeyError(f"Missing required checkpoint tensor {key!r}")
    t = sd[key]
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"Checkpoint entry {key!r} must be a Tensor, got {type(t).__name__}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"Tensor {key!r} has shape {tuple(t.shape)}, expected {expected_shape}")
    if (not t.is_meta) and (not bool(torch.isfinite(t).all().item())):
        raise ValueError(f"Tensor {key!r} contains nonfinite values")
    return t


def _resolve_norm_gain(w: torch.Tensor, unit_offset: bool) -> torch.Tensor:
    """Resolve Qwen3.5/3.8 `1 + w` RMSNorm gain in `>= FP32` (`FP64` if `w.dtype == float64`)."""
    if not unit_offset:
        return w
    work_dtype = torch.float64 if w.dtype == torch.float64 else torch.float32
    return 1.0 + w.to(dtype=work_dtype)


def _resolve_tied_or_untied_lm_head(
    state_dict: dict[str, torch.Tensor],
    emb: torch.Tensor,
    cfg: QwenHybridTeacherConfig,
) -> torch.Tensor:
    d_t = cfg.hidden_size
    if "lm_head.weight" in state_dict:
        lm_w = _check_tensor(state_dict, "lm_head.weight", (cfg.vocab_size, d_t))
        if cfg.tie_word_embeddings:
            if (not emb.is_meta) and (not lm_w.is_meta):
                if (lm_w.dtype != emb.dtype) or (not bool(torch.equal(lm_w, emb))):
                    raise ValueError(
                        "tie_word_embeddings=True but 'lm_head.weight' does not match 'embed_tokens.weight'"
                    )
            return emb
        return lm_w
    if cfg.tie_word_embeddings:
        return emb
    raise KeyError("Missing 'lm_head.weight' for untied checkpoint (tie_word_embeddings=False)")


def extract_qwen35_or_38_macroblocks(
    state_dict: dict[str, torch.Tensor],
    config: QwenHybridTeacherConfig | dict[str, Any],
) -> CanonicalTeacherWeights:
    """Extract canonical macro-block tensors from EITHER HuggingFace `Qwen3_5ForConditionalGeneration`
    (`Qwen3.5-0.8B` / `Qwen3.8-27B`) OR `QwenHybridTeacher.state_dict()`.

    Resolves Qwen3.5/3.8 `1 + w` RMSNorm gains into explicit multiplicative gains, handles
    tied vs untied `lm_head`, and strictly validates every single tensor shape & finiteness.
    """
    cfg = _resolve_teacher_config(config)
    d_t = cfg.hidden_size
    ffn = cfg.ffn_size
    qkv_dim = 2 * cfg.delta_key_dim + cfg.delta_value_dim
    val_dim = cfg.delta_value_dim
    attn_q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
    attn_kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
    u_off = cfg.rmsnorm_unit_offset

    # Auto-detect checkpoint layout prefix
    if "macro_blocks.0.deltas.0.input_norm.weight" in state_dict:
        src_fmt = "chord_teacher"
        emb = _check_tensor(state_dict, "embed_tokens.weight", (cfg.vocab_size, d_t))
        f_norm = _resolve_norm_gain(_check_tensor(state_dict, "final_norm.weight", (d_t,)), u_off)
        lm_w = _resolve_tied_or_untied_lm_head(state_dict, emb, cfg)
        macros: list[CanonicalMacroBlockWeights] = []
        for m_idx in range(cfg.n_macro_blocks):
            deltas: list[CanonicalDeltaSubLayerWeights] = []
            for j in range(cfg.delta_per_macro):
                pfx = f"macro_blocks.{m_idx}.deltas.{j}"
                cb_key = f"{pfx}.mixer.conv1d.bias"
                cb = _check_tensor(state_dict, cb_key, (qkv_dim,)) if cb_key in state_dict else None
                deltas.append(
                    CanonicalDeltaSubLayerWeights(
                        input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{pfx}.input_norm.weight", (d_t,)), u_off),
                        in_proj_qkv=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_qkv.weight", (qkv_dim, d_t)),
                        in_proj_z=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_z.weight", (val_dim, d_t)),
                        in_proj_a=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_a.weight", (cfg.delta_num_v_heads, d_t)),
                        in_proj_b=_check_tensor(state_dict, f"{pfx}.mixer.in_proj_b.weight", (cfg.delta_num_v_heads, d_t)),
                        conv1d_weight=_check_tensor(state_dict, f"{pfx}.mixer.conv1d.weight", (qkv_dim, 1, cfg.conv_kernel_size)),
                        conv1d_bias=cb,
                        A_log=_check_tensor(state_dict, f"{pfx}.mixer.A_log", (cfg.delta_num_v_heads,)),
                        dt_bias=_check_tensor(state_dict, f"{pfx}.mixer.dt_bias", (cfg.delta_num_v_heads,)),
                        norm_weight=_check_tensor(state_dict, f"{pfx}.mixer.norm.weight", (cfg.delta_head_v_dim,)),
                        out_proj=_check_tensor(state_dict, f"{pfx}.mixer.out_proj.weight", (d_t, val_dim)),
                        post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{pfx}.post_attn_norm.weight", (d_t,)), u_off),
                        gate_proj=_check_tensor(state_dict, f"{pfx}.mlp.gate_proj.weight", (ffn, d_t)),
                        up_proj=_check_tensor(state_dict, f"{pfx}.mlp.up_proj.weight", (ffn, d_t)),
                        down_proj=_check_tensor(state_dict, f"{pfx}.mlp.down_proj.weight", (d_t, ffn)),
                    )
                )
            ap = f"macro_blocks.{m_idx}.attn"
            attn_w = CanonicalAttnSubLayerWeights(
                input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.input_norm.weight", (d_t,)), u_off),
                q_proj=_check_tensor(state_dict, f"{ap}.mixer.q_proj.weight", (2 * attn_q_dim, d_t)),
                k_proj=_check_tensor(state_dict, f"{ap}.mixer.k_proj.weight", (attn_kv_dim, d_t)),
                v_proj=_check_tensor(state_dict, f"{ap}.mixer.v_proj.weight", (attn_kv_dim, d_t)),
                q_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.mixer.q_norm.weight", (cfg.attn_head_dim,)), u_off),
                k_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.mixer.k_norm.weight", (cfg.attn_head_dim,)), u_off),
                o_proj=_check_tensor(state_dict, f"{ap}.mixer.o_proj.weight", (d_t, attn_q_dim)),
                post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.post_attn_norm.weight", (d_t,)), u_off),
                gate_proj=_check_tensor(state_dict, f"{ap}.mlp.gate_proj.weight", (ffn, d_t)),
                up_proj=_check_tensor(state_dict, f"{ap}.mlp.up_proj.weight", (ffn, d_t)),
                down_proj=_check_tensor(state_dict, f"{ap}.mlp.down_proj.weight", (d_t, ffn)),
            )
            macros.append(CanonicalMacroBlockWeights(macro_idx=m_idx, deltas=tuple(deltas), attn=attn_w))
        return CanonicalTeacherWeights(
            config=cfg,
            embed_tokens=emb,
            final_norm_gain=f_norm,
            lm_head=lm_w,
            macro_blocks=tuple(macros),
            source_format=src_fmt,
        )

    # HuggingFace VLM (`model.language_model.*`) or Text (`model.*`) layout
    if "model.language_model.embed_tokens.weight" in state_dict:
        base = "model.language_model"
        src_fmt = "hf_vlm"
    elif "model.embed_tokens.weight" in state_dict:
        base = "model"
        src_fmt = "hf_text"
    else:
        raise KeyError(
            "Unrecognized state_dict layout: expected 'macro_blocks.0.deltas.0.input_norm.weight', "
            "'model.language_model.embed_tokens.weight', or 'model.embed_tokens.weight'"
        )

    # Official HF Qwen3_5RMSNorm ALWAYS uses `1 + w` unit-offset parameterization for ordinary RMSNorms
    # (and direct multiplicative weight for `linear_attn.norm`), matching `export_teacher_to_hf_state_dict` (B9.2)!
    hf_u_off = True
    emb = _check_tensor(state_dict, f"{base}.embed_tokens.weight", (cfg.vocab_size, d_t))
    f_norm = _resolve_norm_gain(_check_tensor(state_dict, f"{base}.norm.weight", (d_t,)), hf_u_off)
    lm_w = _resolve_tied_or_untied_lm_head(state_dict, emb, cfg)

    interval = cfg.delta_per_macro + 1
    macros = []
    for m_idx in range(cfg.n_macro_blocks):
        deltas = []
        for j in range(cfg.delta_per_macro):
            l_idx = m_idx * interval + j
            lp = f"{base}.layers.{l_idx}"
            cb_key = f"{lp}.linear_attn.conv1d.bias"
            cb = _check_tensor(state_dict, cb_key, (qkv_dim,)) if cb_key in state_dict else None
            deltas.append(
                CanonicalDeltaSubLayerWeights(
                    input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{lp}.input_layernorm.weight", (d_t,)), hf_u_off),
                    in_proj_qkv=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_qkv.weight", (qkv_dim, d_t)),
                    in_proj_z=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_z.weight", (val_dim, d_t)),
                    in_proj_a=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_a.weight", (cfg.delta_num_v_heads, d_t)),
                    in_proj_b=_check_tensor(state_dict, f"{lp}.linear_attn.in_proj_b.weight", (cfg.delta_num_v_heads, d_t)),
                    conv1d_weight=_check_tensor(state_dict, f"{lp}.linear_attn.conv1d.weight", (qkv_dim, 1, cfg.conv_kernel_size)),
                    conv1d_bias=cb,
                    A_log=_check_tensor(state_dict, f"{lp}.linear_attn.A_log", (cfg.delta_num_v_heads,)),
                    dt_bias=_check_tensor(state_dict, f"{lp}.linear_attn.dt_bias", (cfg.delta_num_v_heads,)),
                    norm_weight=_check_tensor(state_dict, f"{lp}.linear_attn.norm.weight", (cfg.delta_head_v_dim,)),
                    out_proj=_check_tensor(state_dict, f"{lp}.linear_attn.out_proj.weight", (d_t, val_dim)),
                    post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{lp}.post_attention_layernorm.weight", (d_t,)), hf_u_off),
                    gate_proj=_check_tensor(state_dict, f"{lp}.mlp.gate_proj.weight", (ffn, d_t)),
                    up_proj=_check_tensor(state_dict, f"{lp}.mlp.up_proj.weight", (ffn, d_t)),
                    down_proj=_check_tensor(state_dict, f"{lp}.mlp.down_proj.weight", (d_t, ffn)),
                )
            )
        a_idx = m_idx * interval + cfg.delta_per_macro
        ap = f"{base}.layers.{a_idx}"
        attn_w = CanonicalAttnSubLayerWeights(
            input_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.input_layernorm.weight", (d_t,)), hf_u_off),
            q_proj=_check_tensor(state_dict, f"{ap}.self_attn.q_proj.weight", (2 * attn_q_dim, d_t)),
            k_proj=_check_tensor(state_dict, f"{ap}.self_attn.k_proj.weight", (attn_kv_dim, d_t)),
            v_proj=_check_tensor(state_dict, f"{ap}.self_attn.v_proj.weight", (attn_kv_dim, d_t)),
            q_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.self_attn.q_norm.weight", (cfg.attn_head_dim,)), hf_u_off),
            k_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.self_attn.k_norm.weight", (cfg.attn_head_dim,)), hf_u_off),
            o_proj=_check_tensor(state_dict, f"{ap}.self_attn.o_proj.weight", (d_t, attn_q_dim)),
            post_attn_norm_gain=_resolve_norm_gain(_check_tensor(state_dict, f"{ap}.post_attention_layernorm.weight", (d_t,)), hf_u_off),
            gate_proj=_check_tensor(state_dict, f"{ap}.mlp.gate_proj.weight", (ffn, d_t)),
            up_proj=_check_tensor(state_dict, f"{ap}.mlp.up_proj.weight", (ffn, d_t)),
            down_proj=_check_tensor(state_dict, f"{ap}.mlp.down_proj.weight", (d_t, ffn)),
        )
        macros.append(CanonicalMacroBlockWeights(macro_idx=m_idx, deltas=tuple(deltas), attn=attn_w))

    return CanonicalTeacherWeights(
        config=cfg,
        embed_tokens=emb,
        final_norm_gain=f_norm,
        lm_head=lm_w,
        macro_blocks=tuple(macros),
        source_format=src_fmt,
    )


def _export_hf_rmsnorm_weight(norm_mod: RMSNormV70) -> torch.Tensor:
    """Serialize an ordinary RMSNorm into official HF `Qwen3_5RMSNorm` (`1 + w`) convention.

    Official HF `Qwen3_5RMSNorm.forward` always resolves the multiplicative gain in FP32 via
    `(1.0 + self.weight.float())`. For `unit_offset=False` (standard multiplicative gains `g`),
    this helper validates EVERY source dtype (`FP16`/`BF16`/`FP32`/`FP64`) against live HF's
    actual FP32 `1.0 + offset.float()` evaluation, keeping `FP32` offsets when a reduced-precision
    cast would lose gain fidelity, and raising `ValueError` if HF's FP32 `1 + w.float()` would
    erase a nonzero gain or incur > `1e-3` relative error (B9).

    Loading note: when reduced-precision (`FP16`/`BF16`) standard gains are promoted to `FP32`
    offsets, retain `FP32` storage for those norm parameters in the destination HF model; casting
    such offsets back down to `BF16` will round `-0.999` to `-1.0` and erase the effective gain.
    While all `FP16` subnormals (`±k * 2^-24`) widen bit-exactly to `FP32`, `1.0 + w` is asymmetric
    around `-1.0` (`ulp` is `2^-24` just above `-1.0` vs `2^-23` just below `-1.0`), so tiny odd
    negative `FP16` subnormal standard gains whose `1 + (g - 1)` error exceeds `1e-3` are rejected.
    """
    if norm_mod.weight is None:
        return torch.zeros(norm_mod.dim, dtype=torch.float32)
    w = norm_mod.weight.detach()
    if not bool(torch.isfinite(w).all().item()):
        raise ValueError("Cannot export nonfinite RMSNorm weight to HF state_dict")
    if norm_mod.unit_offset:
        return w.clone()
    # Flush-independent IEEE-754 bit check BEFORE float conversion so stored subnormals cannot be erased (B9)!
    if _has_ieee_subnormal_or_nonfinite(w):
        raise ValueError(
            "Standard-gain RMSNorm weight contains flushable IEEE subnormal or nonfinite values "
            "that cannot be losslessly converted to HF FP32 `1 + w.float()` parameterization"
        )

    w_f64 = w.double()
    w_f32 = w.float()
    w_off_f32 = w_f32 - 1.0
    if not bool(torch.isfinite(w_off_f32).all().item()):
        raise ValueError("Standard-gain RMSNorm weight overflows HF FP32 1+w offset conversion")

    if w.dtype in (torch.float16, torch.bfloat16):
        w_off_cast = w_off_f32.to(dtype=w.dtype)
        candidate = w_off_cast if bool(torch.equal(1.0 + w_off_cast.float(), w_f32)) else w_off_f32
    elif w.dtype == torch.float32:
        candidate = w_off_f32
    else:
        candidate = w_f64 - 1.0
        if not bool(torch.isfinite(candidate).all().item()):
            raise ValueError("Standard-gain RMSNorm weight overflows HF 1+w offset conversion")

    # Validate EVERY source dtype against live HF's actual FP32 evaluation `1.0 + candidate.float()` (B9)!
    cand_f32 = candidate.float()
    if not bool(torch.isfinite(cand_f32).all().item()):
        raise ValueError("Exported HF 1+w offset overflows live HF FP32 evaluation")
    hf_eff_gain = (1.0 + cand_f32).double()
    erased_nonzero = bool(((w_f64 != 0.0) & (hf_eff_gain == 0.0)).any().item())
    bad_rel = bool(((hf_eff_gain - w_f64).abs() > 1.0e-3 * w_f64.abs()).any().item())
    if erased_nonzero or bad_rel:
        raise ValueError(
            "Standard-gain RMSNorm weight cannot be converted to HF FP32 `1 + w.float()` "
            "parameterization without erasing nonzero gain or exceeding 1e-3 relative gain error"
        )
    return candidate


def export_teacher_to_hf_state_dict(
    teacher: QwenHybridTeacher,
    *,
    vlm_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    """Export a `QwenHybridTeacher` into the language-backbone + LM-head `state_dict` of official
    HuggingFace `Qwen3_5ForConditionalGeneration` (converting standard-gain ordinary RMSNorms to
    HF's `w_hf = g_effective - 1` parameterization while keeping `linear_attn.norm` direct).

    Note: when exporting reduced-precision (`FP16`/`BF16`) teachers with small standard gains
    (`rmsnorm_unit_offset=False`), converted norm offsets may be stored in `FP32` to preserve
    effective gain fidelity under HF's `1 + w.float()`; load into an `FP32` HF model (or keep
    those norm weights in `FP32`) rather than casting them back down to `BF16`.
    """
    cfg = teacher.cfg
    base = "model.language_model" if vlm_prefix else "model"
    sd: dict[str, torch.Tensor] = {
        f"{base}.embed_tokens.weight": teacher.embed_tokens.weight.detach().clone(),
        f"{base}.norm.weight": _export_hf_rmsnorm_weight(teacher.final_norm),
    }
    if not cfg.tie_word_embeddings:
        sd["lm_head.weight"] = teacher.lm_head.weight.detach().clone()
    interval = cfg.delta_per_macro + 1
    for m_idx, blk in enumerate(teacher.macro_blocks):
        for j, dl in enumerate(blk.deltas):
            lp = f"{base}.layers.{m_idx * interval + j}"
            sd[f"{lp}.input_layernorm.weight"] = _export_hf_rmsnorm_weight(dl.input_norm)
            sd[f"{lp}.linear_attn.in_proj_qkv.weight"] = dl.mixer.in_proj_qkv.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_z.weight"] = dl.mixer.in_proj_z.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_a.weight"] = dl.mixer.in_proj_a.weight.detach().clone()
            sd[f"{lp}.linear_attn.in_proj_b.weight"] = dl.mixer.in_proj_b.weight.detach().clone()
            sd[f"{lp}.linear_attn.conv1d.weight"] = dl.mixer.conv1d.weight.detach().clone()
            if dl.mixer.conv1d.bias is not None:
                sd[f"{lp}.linear_attn.conv1d.bias"] = dl.mixer.conv1d.bias.detach().clone()
            sd[f"{lp}.linear_attn.A_log"] = dl.mixer.A_log.detach().clone()
            sd[f"{lp}.linear_attn.dt_bias"] = dl.mixer.dt_bias.detach().clone()
            sd[f"{lp}.linear_attn.norm.weight"] = dl.mixer.norm.weight.detach().clone()
            sd[f"{lp}.linear_attn.out_proj.weight"] = dl.mixer.out_proj.weight.detach().clone()
            sd[f"{lp}.post_attention_layernorm.weight"] = _export_hf_rmsnorm_weight(dl.post_attn_norm)
            sd[f"{lp}.mlp.gate_proj.weight"] = dl.mlp.gate_proj.weight.detach().clone()
            sd[f"{lp}.mlp.up_proj.weight"] = dl.mlp.up_proj.weight.detach().clone()
            sd[f"{lp}.mlp.down_proj.weight"] = dl.mlp.down_proj.weight.detach().clone()
        ap = f"{base}.layers.{m_idx * interval + cfg.delta_per_macro}"
        al = blk.attn
        sd[f"{ap}.input_layernorm.weight"] = _export_hf_rmsnorm_weight(al.input_norm)
        sd[f"{ap}.self_attn.q_proj.weight"] = al.mixer.q_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.k_proj.weight"] = al.mixer.k_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.v_proj.weight"] = al.mixer.v_proj.weight.detach().clone()
        sd[f"{ap}.self_attn.q_norm.weight"] = _export_hf_rmsnorm_weight(al.mixer.q_norm)
        sd[f"{ap}.self_attn.k_norm.weight"] = _export_hf_rmsnorm_weight(al.mixer.k_norm)
        sd[f"{ap}.self_attn.o_proj.weight"] = al.mixer.o_proj.weight.detach().clone()
        sd[f"{ap}.post_attention_layernorm.weight"] = _export_hf_rmsnorm_weight(al.post_attn_norm)
        sd[f"{ap}.mlp.gate_proj.weight"] = al.mlp.gate_proj.weight.detach().clone()
        sd[f"{ap}.mlp.up_proj.weight"] = al.mlp.up_proj.weight.detach().clone()
        sd[f"{ap}.mlp.down_proj.weight"] = al.mlp.down_proj.weight.detach().clone()
    return sd


def expected_hf_qwen_tensor_shapes(
    config: QwenHybridTeacherConfig | dict[str, Any],
    *,
    vlm_prefix: bool = True,
) -> dict[str, tuple[int, ...]]:
    """Return the exact HuggingFace language-backbone + LM-head serialized `state_dict` key -> shape
    schema for ANY Qwen3.5/3.8 config (excludes vision encoder and MTP auxiliary heads; usable for
    zero-RAM schema verification of full `Qwen3.5-0.8B` and `Qwen3.8-27B` configs!).
    """
    cfg = _resolve_teacher_config(config)
    base = "model.language_model" if vlm_prefix else "model"
    d_t = cfg.hidden_size
    ffn = cfg.ffn_size
    qkv_dim = 2 * cfg.delta_key_dim + cfg.delta_value_dim
    val_dim = cfg.delta_value_dim
    attn_q_dim = cfg.attn_num_q_heads * cfg.attn_head_dim
    attn_kv_dim = cfg.attn_num_kv_heads * cfg.attn_head_dim
    shapes: dict[str, tuple[int, ...]] = {
        f"{base}.embed_tokens.weight": (cfg.vocab_size, d_t),
        f"{base}.norm.weight": (d_t,),
    }
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab_size, d_t)
    interval = cfg.delta_per_macro + 1
    for m_idx in range(cfg.n_macro_blocks):
        for j in range(cfg.delta_per_macro):
            lp = f"{base}.layers.{m_idx * interval + j}"
            shapes.update({
                f"{lp}.input_layernorm.weight": (d_t,),
                f"{lp}.linear_attn.in_proj_qkv.weight": (qkv_dim, d_t),
                f"{lp}.linear_attn.in_proj_z.weight": (val_dim, d_t),
                f"{lp}.linear_attn.in_proj_a.weight": (cfg.delta_num_v_heads, d_t),
                f"{lp}.linear_attn.in_proj_b.weight": (cfg.delta_num_v_heads, d_t),
                f"{lp}.linear_attn.conv1d.weight": (qkv_dim, 1, cfg.conv_kernel_size),
                f"{lp}.linear_attn.A_log": (cfg.delta_num_v_heads,),
                f"{lp}.linear_attn.dt_bias": (cfg.delta_num_v_heads,),
                f"{lp}.linear_attn.norm.weight": (cfg.delta_head_v_dim,),
                f"{lp}.linear_attn.out_proj.weight": (d_t, val_dim),
                f"{lp}.post_attention_layernorm.weight": (d_t,),
                f"{lp}.mlp.gate_proj.weight": (ffn, d_t),
                f"{lp}.mlp.up_proj.weight": (ffn, d_t),
                f"{lp}.mlp.down_proj.weight": (d_t, ffn),
            })
        ap = f"{base}.layers.{m_idx * interval + cfg.delta_per_macro}"
        shapes.update({
            f"{ap}.input_layernorm.weight": (d_t,),
            f"{ap}.self_attn.q_proj.weight": (2 * attn_q_dim, d_t),
            f"{ap}.self_attn.k_proj.weight": (attn_kv_dim, d_t),
            f"{ap}.self_attn.v_proj.weight": (attn_kv_dim, d_t),
            f"{ap}.self_attn.q_norm.weight": (cfg.attn_head_dim,),
            f"{ap}.self_attn.k_norm.weight": (cfg.attn_head_dim,),
            f"{ap}.self_attn.o_proj.weight": (d_t, attn_q_dim),
            f"{ap}.post_attention_layernorm.weight": (d_t,),
            f"{ap}.mlp.gate_proj.weight": (ffn, d_t),
            f"{ap}.mlp.up_proj.weight": (ffn, d_t),
            f"{ap}.mlp.down_proj.weight": (d_t, ffn),
        })
    return shapes


def count_parameters(module: nn.Module) -> int:
    """Count unique trainable parameters (handling tied embeddings cleanly)."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += int(p.numel())
    return total
