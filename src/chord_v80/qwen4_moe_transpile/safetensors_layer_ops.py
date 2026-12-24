# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Single-layer streaming calibration, Pass-4 cascade build & MTP helpers for Qwen4 Option C."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4MTPDraftBlockV80,
    Qwen4QSASparseAttentionV80,
    Qwen4TeacherMoELayerV80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.gdn_and_hc import Qwen4TerminalHCMixerV80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import (
    Logical256AliasedMoEV80,
    absorb_shared_down_residual_v80,
    merge_logical_experts_coactivation_v80,
)
from chord_v80.qwen4_moe_transpile.qsa_and_layers import _is_qsa_layer_type_v80
from chord_v80.qwen4_moe_transpile.safetensors_io import (
    SafetensorsShardReaderV80,
    _assign_linear_or_w8_v80,
    _load_single_teacher_layer_v80,
    _load_teacher_mtp_block_v80,
)

__all__ = [
    "_copy_hc_into_student_v80",
    "_copy_qsa_into_student_v80",
    "_merge_moe_into_student_v80",
    "_run_layer_pre_moe_chunked_v80",
    "_stream_build_mtp_v80",
    "_stream_build_single_layer_v80",
    "_stream_calib_mtp_v80",
    "_stream_calib_single_layer_v80",
]


@torch.no_grad()
def _copy_hc_into_student_v80(dst_hc: Qwen4TerminalHCMixerV80, src_hc: Qwen4TerminalHCMixerV80) -> None:
    dst_hc.norm_weight.copy_(src_hc.norm_weight.detach())
    _assign_linear_or_w8_v80(dst_hc.mix_down, cast(nn.Linear, src_hc.mix_down).weight.detach())
    _assign_linear_or_w8_v80(dst_hc.mix_up, cast(nn.Linear, src_hc.mix_up).weight.detach())
    dst_inj = getattr(dst_hc, "inject_proj", None)
    src_inj = getattr(src_hc, "inject_proj", None)
    if isinstance(dst_inj, nn.Linear) and isinstance(src_inj, nn.Linear):
        dst_inj.weight.copy_(src_inj.weight.detach())


@torch.no_grad()
def _copy_qsa_into_student_v80(dst_q: Qwen4QSASparseAttentionV80, src_q: Qwen4QSASparseAttentionV80) -> None:
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _assign_linear_or_w8_v80(getattr(dst_q, attr), cast(nn.Linear, getattr(src_q, attr)).weight.detach())
    dst_q.q_norm.copy_(src_q.q_norm.detach())
    dst_q.k_norm.copy_(src_q.k_norm.detach())
    dst_q.indexer.index_qk_proj.weight.copy_(src_q.indexer.index_qk_proj.weight.detach())
    dst_q.indexer.q_layernorm.copy_(src_q.indexer.q_layernorm.detach())
    dst_q.indexer.k_layernorm.copy_(src_q.indexer.k_layernorm.detach())


@torch.no_grad()
def _merge_moe_into_student_v80(
    dst_m: Logical256AliasedMoEV80,
    src_m: Qwen4TeacherMoELayerV80,
    tr: dict[str, Tensor],
    *,
    num_physical: int,
    ridge_lambda: float,
    absorb_shared_residual: bool = False,
    token_weights: Tensor | None = None,
) -> dict[str, Any]:
    dst_m.router.weight.copy_(src_m.router.weight.detach())
    dst_m.shared_gate.weight.copy_(src_m.shared_gate.weight.detach())
    dst_m.shared_gate_up.weight.copy_(src_m.shared_gate_up.weight.detach())
    dst_m.shared_down.weight.copy_(src_m.shared_down.weight.detach())
    merged = merge_logical_experts_coactivation_v80(
        src_m.gate_up_proj.detach(),
        src_m.down_proj.detach(),
        tr["x"],
        tr["top_ids"],
        tr["top_mass"],
        num_physical=num_physical,
        ridge_lambda=ridge_lambda,
        quantize_w8=True,
        token_weights=token_weights,
    )
    dst_m.load_merged_experts(
        merged["alias_map"],
        merged["gate_up_w8"],
        merged["gate_up_scales"],
        merged["down_w8"],
        merged["down_scales"],
    )
    sh_acc = False
    if absorb_shared_residual:
        x_3d = tr["x"].unsqueeze(0)
        y_t = src_m(x_3d)[0].reshape(-1, dst_m.d_model)
        y_s = dst_m(x_3d)[0].reshape(-1, dst_m.d_model)
        sh = absorb_shared_down_residual_v80(
            tr["x"], y_t - y_s, dst_m.shared_gate.weight, dst_m.shared_gate_up.weight, dst_m.shared_down.weight,
            token_weights=token_weights,
        )
        if bool(sh["accepted"]):
            dst_m.shared_down.weight.copy_(sh["shared_down_weight"])
            sh_acc = True
    return {
        "num_physical": int(num_physical),
        "rel_routed_l2_error": float(merged["rel_routed_l2_error"]),
        "val_rel_routed_l2_error": float(merged.get("val_rel_routed_l2_error", merged["rel_routed_l2_error"])),
        "shared_residual_absorbed": sh_acc,
    }


@torch.no_grad()
def _run_layer_pre_moe_chunked_v80(
    layer: Qwen4DecoderLayerV80,
    s_rails: Tensor,
    ple_embed: Tensor | None,
    *,
    is_gdn: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run pre-MoE sublayer (PLE + attn_hc + GDN/QSA + moe_hc.read) in <=8-row chunks (bounded VRAM!)."""
    rm_l, xm_l, xbm_l = [], [], []
    for s in range(0, int(s_rails.shape[0]), 8):
        rc = s_rails[s : s + 8]
        if layer.ple_inject is not None and ple_embed is not None:
            rc, _ = layer.ple_inject(rc, ple_embed[s : s + 8])
        xa, xba = layer.attn_hc.read(rc)
        ao = layer.attn_block(xa)[0] if is_gdn else layer.attn_block(xa, use_dyadic_box=True)[0]
        rc = layer.attn_hc.inject(rc, xba, ao)
        xm, xbm = layer.moe_hc.read(rc)
        rm_l.append(rc.detach())
        xm_l.append(xm.detach())
        xbm_l.append(xbm.detach())
    if len(rm_l) == 1:
        return rm_l[0], xm_l[0], xbm_l[0]
    return torch.cat(rm_l, dim=0), torch.cat(xm_l, dim=0), torch.cat(xbm_l, dim=0)


@torch.no_grad()
def _stream_calib_single_layer_v80(
    cfg: Qwen4OptionCConfigV80,
    l_idx: int,
    reader: SafetensorsShardReaderV80,
    rails: Tensor,
    ple_embed: Tensor | None,
    *,
    extra_rails: dict[str, Tensor] | None = None,
    extra_ple: dict[str, Tensor] | None = None,
    text_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
    ridge_lambda: float,
    quantize_w8: bool,
    keep_trace: bool = True,
    load_layer_fn: Any = _load_single_teacher_layer_v80,
) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor] | None, dict[int, float], tuple[Tensor, Tensor] | None]:
    """Load strictly ONE teacher layer, collect chunked trace + held-out CV distortion curve, and destroy."""
    t_layer = load_layer_fn(cfg, l_idx, reader, text_pfx=text_pfx, device=device, dtype=dtype)
    n_cal, is_qsa = int(rails.shape[0]), _is_qsa_layer_type_v80(cfg.layer_types[l_idx])
    nr_l, x_l, id_l, wm_l, j_acc, lc_acc = [], [], [], [], None, None
    for s in range(0, n_cal, 8):
        pe_c = None if ple_embed is None else ple_embed[s : s + 8]
        nr_c, lt_c = t_layer(rails[s : s + 8], ple_embed=pe_c, use_dyadic_box=False, return_trace=True)
        nr_l.append(nr_c.detach())
        x_l.append(lt_c["moe_input"].reshape(-1, cfg.hidden_size).detach())
        id_l.append(lt_c["moe_top_ids"].reshape(-1, cfg.num_experts_per_tok).detach())
        wm_l.append(lt_c["moe_top_mass"].reshape(-1, cfg.num_experts_per_tok).detach())
        if is_qsa:
            w_c = float(nr_c.shape[0]) / float(n_cal)
            jc, cc = lt_c["qsa_cache"]["head_j"].detach(), lt_c["qsa_cache"]["head_c"].detach().clamp_min(1.0e-4).log()
            j_acc = jc * w_c if j_acc is None else j_acc + jc * w_c
            lc_acc = cc * w_c if lc_acc is None else lc_acc + cc * w_c
        del lt_c
    next_rails = nr_l[0] if len(nr_l) == 1 else torch.cat(nr_l, dim=0)
    next_extra: dict[str, Tensor] = {}
    for ek, er in (extra_rails or {}).items():
        ep = (extra_ple or {}).get(ek)
        chunks = [
            t_layer(er[s : s + 8], ple_embed=None if ep is None else ep[s : s + 8], use_dyadic_box=False)[0].detach()
            for s in range(0, int(er.shape[0]), 8)
        ]
        next_extra[ek] = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    tr_cur = {
        "x": x_l[0] if len(x_l) == 1 else torch.cat(x_l, dim=0),
        "top_ids": id_l[0] if len(id_l) == 1 else torch.cat(id_l, dim=0),
        "top_mass": wm_l[0] if len(wm_l) == 1 else torch.cat(wm_l, dim=0),
    }
    qsa_jc = (
        (j_acc, torch.exp(lc_acc).clamp_min(1.0e-4)) if (is_qsa and j_acc is not None and lc_acc is not None) else None
    )
    t_moe = cast(Qwen4TeacherMoELayerV80, t_layer.moe_block)
    curve: dict[int, float] = {}
    for cand_slots in sorted({cfg.option_c_small_slots, cfg.option_c_large_slots}):
        res_c = merge_logical_experts_coactivation_v80(
            t_moe.gate_up_proj.detach(),
            t_moe.down_proj.detach(),
            tr_cur["x"],
            tr_cur["top_ids"],
            tr_cur["top_mass"],
            num_physical=cand_slots,
            ridge_lambda=ridge_lambda,
            quantize_w8=quantize_w8,
        )
        curve[cand_slots] = float(res_c.get("val_rel_routed_l2_error", res_c["rel_routed_l2_error"])) ** 2
    del t_moe, t_layer
    return next_rails, next_extra, (tr_cur if keep_trace else None), curve, qsa_jc


@torch.no_grad()
def _stream_build_single_layer_v80(
    cfg: Qwen4OptionCConfigV80,
    l_idx: int,
    dst_l: Qwen4DecoderLayerV80,
    reader: SafetensorsShardReaderV80,
    tr: dict[str, Tensor] | None,
    *,
    s_rails: Tensor | None = None,
    ple_embed: Tensor | None = None,
    num_physical: int,
    text_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
    ridge_lambda: float,
    absorb_shared_residual: bool = True,
    token_weights: Tensor | None = None,
    load_layer_fn: Any = _load_single_teacher_layer_v80,
) -> tuple[dict[str, Any], Tensor | None]:
    """Load strictly ONE teacher layer, transfer + cascade-merge (+ CV shared_down) into student, and destroy."""
    t_layer = load_layer_fn(cfg, l_idx, reader, text_pfx=text_pfx, device=device, dtype=dtype)
    if t_layer.ple_inject is not None and dst_l.ple_inject is not None:
        dst_l.ple_inject.load_state_dict(t_layer.ple_inject.state_dict())
    _copy_hc_into_student_v80(dst_l.attn_hc, t_layer.attn_hc)
    _copy_hc_into_student_v80(dst_l.moe_hc, t_layer.moe_hc)
    is_gdn = cfg.layer_types[l_idx] == "linear_attention"
    if is_gdn:
        dst_l.attn_block.load_state_dict(t_layer.attn_block.state_dict())
    else:
        _copy_qsa_into_student_v80(
            cast(Qwen4QSASparseAttentionV80, dst_l.attn_block),
            cast(Qwen4QSASparseAttentionV80, t_layer.attn_block),
        )
    dst_m = cast(Logical256AliasedMoEV80, dst_l.moe_block)
    t_moe = cast(Qwen4TeacherMoELayerV80, t_layer.moe_block)
    next_s_rails: Tensor | None = None
    if s_rails is not None:
        s_mid, xm, xbm = _run_layer_pre_moe_chunked_v80(dst_l, s_rails, ple_embed, is_gdn=is_gdn)
        x_s = xm.reshape(-1, cfg.hidden_size)
        top_w, top_ids = torch.topk(
            F.softmax(F.linear(x_s, t_moe.router.weight.detach()).to(torch.float32), dim=-1),
            k=cfg.num_experts_per_tok,
            dim=-1,
            sorted=True,
        )
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        tr_use = {"x": x_s, "top_ids": top_ids, "top_mass": top_w}
        cert = _merge_moe_into_student_v80(
            dst_m,
            t_moe,
            tr_use,
            num_physical=num_physical,
            ridge_lambda=ridge_lambda,
            absorb_shared_residual=absorb_shared_residual,
            token_weights=token_weights,
        )
        next_s_rails = dst_l.moe_hc.inject(s_mid, xbm, dst_m(xm)[0]).detach()
        del s_mid, xm, xbm, x_s
    else:
        if tr is None:
            raise ValueError("Missing calibration trace when cascade_pass4 is disabled")
        cert = _merge_moe_into_student_v80(
            dst_m,
            t_moe,
            tr,
            num_physical=num_physical,
            ridge_lambda=ridge_lambda,
            absorb_shared_residual=absorb_shared_residual,
            token_weights=token_weights,
        )
    cert["layer_idx"] = l_idx
    del t_layer
    return cert, next_s_rails


@torch.no_grad()
def _stream_calib_mtp_v80(
    cfg: Qwen4OptionCConfigV80,
    reader: SafetensorsShardReaderV80,
    prev_hidden: Tensor,
    next_embed: Tensor,
    *,
    mtp_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Load native teacher MTP block once, collect real MTP MoE trace & QSA (J, C), and destroy immediately."""
    t_mtp = _load_teacher_mtp_block_v80(cfg, reader, mtp_pfx=mtp_pfx, device=device, dtype=dtype)
    _, m_st = t_mtp(prev_hidden, next_embed, use_dyadic_box=False, return_trace=True)
    mtp_tr = {
        "x": m_st["moe_input"].reshape(-1, cfg.hidden_size).detach(),
        "top_ids": m_st["moe_top_ids"].reshape(-1, cfg.num_experts_per_tok).detach(),
        "top_mass": m_st["moe_top_mass"].reshape(-1, cfg.num_experts_per_tok).detach(),
    }
    j_m = m_st["qsa_cache"]["head_j"].detach()
    c_m = m_st["qsa_cache"]["head_c"].detach()
    del t_mtp, m_st
    return mtp_tr, j_m, c_m


@torch.no_grad()
def _stream_build_mtp_v80(
    cfg: Qwen4OptionCConfigV80,
    dst_m: Qwen4MTPDraftBlockV80,
    reader: SafetensorsShardReaderV80,
    mtp_tr: dict[str, Tensor],
    *,
    mtp_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
    ridge_lambda: float,
) -> dict[str, Any]:
    """Load native teacher MTP block once, copy & W8-pack fixed projections, merge 64 slots, and destroy."""
    src_m = _load_teacher_mtp_block_v80(cfg, reader, mtp_pfx=mtp_pfx, device=device, dtype=dtype)
    dst_m.enorm_w.copy_(src_m.enorm_w.detach())
    dst_m.hnorm_w.copy_(src_m.hnorm_w.detach())
    _assign_linear_or_w8_v80(dst_m.eh_proj_e, cast(nn.Linear, src_m.eh_proj_e).weight.detach())
    _assign_linear_or_w8_v80(dst_m.eh_proj_h, cast(nn.Linear, src_m.eh_proj_h).weight.detach())
    _copy_hc_into_student_v80(dst_m.attn_hc, src_m.attn_hc)
    _copy_hc_into_student_v80(dst_m.moe_hc, src_m.moe_hc)
    _copy_hc_into_student_v80(dst_m.terminal_hc, src_m.terminal_hc)
    _copy_qsa_into_student_v80(dst_m.attn_block, src_m.attn_block)
    cert = _merge_moe_into_student_v80(
        cast(Logical256AliasedMoEV80, dst_m.moe_block),
        cast(Qwen4TeacherMoELayerV80, src_m.moe_block),
        mtp_tr,
        num_physical=cfg.mtp_physical_slots,
        ridge_lambda=ridge_lambda,
    )
    del src_m
    return cert
