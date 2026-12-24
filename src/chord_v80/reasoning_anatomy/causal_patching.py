# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3: Zero-copy pointer-shared swaps, direct-injection surgical patches, and B=L causal sweep."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.reasoning_anatomy.mixer_ops import (
    step_full_attn_mixer_v80,
    step_gdn_mixer_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import (
    StatefulHybridDecoderV80,
    chunked_greedy_argmax_v80,
)
from chord_v80.reasoning_anatomy.types import (
    HybridLayerRefV80,
    extract_hybrid_layers_v80,
    get_vocab_affine_rows_f64_v80,
    resolve_vocab_components_v80,
)


class PointerSharedHybridViewV80(nn.Module):
    """Zero-copy pointer-shared hybrid model view combining Teacher & Student components without copying weights."""

    def __init__(
        self,
        *,
        embed_tokens: nn.Module,
        final_norm: nn.Module,
        lm_head: Any,
        hybrid_layers: tuple[HybridLayerRefV80, ...],
        arm_name: str,
    ) -> None:
        super().__init__()
        self.embed_tokens = embed_tokens
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.hybrid_layers = hybrid_layers
        self.arm_name = str(arm_name)


def build_pointer_shared_swap_models_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
) -> dict[str, nn.Module]:
    """Build all 6 Stage-3.1 macro-swap arms via zero-copy module pointer references (0 bytes cloned!)."""
    t_layers = extract_hybrid_layers_v80(teacher_model)
    s_layers = extract_hybrid_layers_v80(student_model)
    if len(t_layers) != len(s_layers):
        raise ValueError(f"Teacher layers ({len(t_layers)}) != Student layers ({len(s_layers)})")
    t_emb, t_fn, t_head, _, _ = resolve_vocab_components_v80(teacher_model)
    s_emb, s_fn, s_head, _, _ = resolve_vocab_components_v80(student_model)

    def _compose_layers(
        *, use_student_gdn: bool, use_student_attn: bool, use_student_ffn: bool
    ) -> tuple[HybridLayerRefV80, ...]:
        out: list[HybridLayerRefV80] = []
        for tl, sl in zip(t_layers, s_layers, strict=True):
            mx_src = sl if ((tl.kind == "gdn" and use_student_gdn) or (tl.kind == "attn" and use_student_attn)) else tl
            ffn_src = sl if use_student_ffn else tl
            out.append(
                HybridLayerRefV80(
                    layer_idx=tl.layer_idx,
                    macro_idx=tl.macro_idx,
                    kind=tl.kind,
                    module=mx_src.module,
                    input_norm=mx_src.input_norm,
                    mixer=mx_src.mixer,
                    post_attn_norm=ffn_src.post_attn_norm,
                    mlp=ffn_src.mlp,
                )
            )
        return tuple(out)

    return {
        "T": teacher_model,
        "S": student_model,
        "Swap_VocabOnly": PointerSharedHybridViewV80(
            embed_tokens=s_emb, final_norm=t_fn, lm_head=s_head, hybrid_layers=t_layers, arm_name="Swap_VocabOnly"
        ),
        "Swap_BackboneOnly": PointerSharedHybridViewV80(
            embed_tokens=t_emb, final_norm=s_fn, lm_head=t_head, hybrid_layers=s_layers, arm_name="Swap_BackboneOnly"
        ),
        "Swap_FFNOnly": PointerSharedHybridViewV80(
            embed_tokens=t_emb,
            final_norm=t_fn,
            lm_head=t_head,
            hybrid_layers=_compose_layers(use_student_gdn=False, use_student_attn=False, use_student_ffn=True),
            arm_name="Swap_FFNOnly",
        ),
        "Swap_AttnOnly": PointerSharedHybridViewV80(
            embed_tokens=t_emb,
            final_norm=t_fn,
            lm_head=t_head,
            hybrid_layers=_compose_layers(use_student_gdn=False, use_student_attn=True, use_student_ffn=False),
            arm_name="Swap_AttnOnly",
        ),
    }


def _logit_margin_at_pair_f64(head: Any, h_post: Tensor, top1_id: Tensor, runner_id: Tensor) -> Tensor:
    """Exact affine FP64 logit margin ``z(top1) - z(runner)`` (exact on biased/scaled 4-tier heads!)."""
    e1, b1 = get_vocab_affine_rows_f64_v80(head, top1_id)
    e2, b2 = get_vocab_affine_rows_f64_v80(head, runner_id)
    h64 = h_post.detach().to(device=e1.device, dtype=torch.float64)
    return (h64 * (e1 - e2)).sum(dim=-1) + (b1 - b2)


def _cache_compatibility_v80(t_snap: dict[str, Any], s_snap: dict[str, Any]) -> tuple[bool, bool]:
    """Return ``(gdn_compatible, attn_kv_compatible)`` between Teacher and Student cache snapshots (`B16`)."""

    def _maps_match(names: tuple[str, ...]) -> bool:
        for nm in names:
            if set(t_snap[nm].keys()) != set(s_snap[nm].keys()):
                return False
            for k, vt in t_snap[nm].items():
                if vt.shape != s_snap[nm][k].shape or vt.dtype != s_snap[nm][k].dtype:
                    return False
        return True

    return _maps_match(("gdn_states", "conv_states")), _maps_match(("k_caches", "v_caches"))


def _build_gdn_transferred_snap(base_snap: dict[str, Any], donor_snap: dict[str, Any]) -> dict[str, Any]:
    """Transfer exact GDN recurrent + conv prefix states from ``donor_snap`` while preserving ``base_snap`` Attn KV."""
    return {
        "gdn_states": {k: v.clone() for k, v in donor_snap["gdn_states"].items()},
        "conv_states": {k: v.clone() for k, v in donor_snap["conv_states"].items()},
        "k_caches": {k: v.clone() for k, v in base_snap["k_caches"].items()},
        "v_caches": {k: v.clone() for k, v in base_snap["v_caches"].items()},
        "seq_pos": base_snap["seq_pos"].clone(),
        "kv_valid": base_snap["kv_valid"].clone(),
        "host_max_pos": int(base_snap["host_max_pos"]),
    }


@torch.no_grad()
def run_surgical_causal_patches_gpu_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    prefix_ids: Tensor,
    pivot_input_token: Tensor,
    teacher_top1_id: Tensor,
    teacher_runnerup_id: Tensor,
    *,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Pure-GPU direct-activation-injection surgical patches at ``t*`` (ZERO ``.item()``, 4-dtype FakeCUDA pure)."""
    pref = prefix_ids.to(device=device, dtype=torch.int64)
    bsz, t_pref = int(pref.shape[0]), int(pref.shape[1])
    piv_in = pivot_input_token.to(device=device, dtype=torch.int64).reshape(bsz)
    t1 = teacher_top1_id.to(device=device, dtype=torch.int64).reshape(bsz)
    t2 = teacher_runnerup_id.to(device=device, dtype=torch.int64).reshape(bsz)

    t_dec = StatefulHybridDecoderV80(
        teacher_model, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
    )
    s_dec = StatefulHybridDecoderV80(
        student_model, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
    )

    t_cache = t_dec.allocate_cache(bsz, device=device, dtype=dtype)
    s_cache = s_dec.allocate_cache(bsz, device=device, dtype=dtype)
    if t_pref > 0:
        t_dec.prefill(pref, t_cache)
        s_dec.prefill(pref, s_cache)
    t_snap = t_cache.snapshot()
    s_snap = s_cache.snapshot()
    gdn_compat, attn_compat = _cache_compatibility_v80(t_snap, s_snap)
    compat_cache = gdn_compat and attn_compat
    unavailable: list[str] = []

    # Record Teacher exact per-layer mixer_out & ffn_out at step t* in 1 forward pass (B16 direct activation injection!)
    t_mix_out: dict[int, Tensor] = {}
    t_ffn_out: dict[int, Tensor] = {}

    def _rec_t(l_i: int, name: str, ten: Tensor) -> None:
        if l_i < 0:
            return
        if name == "mixer_out":
            t_mix_out[l_i] = ten.detach().clone()
        elif name == "ffn_out":
            t_ffn_out[l_i] = ten.detach().clone()

    h_t = t_dec.step_hidden(piv_in, t_cache, layer_hook=_rec_t)
    h_s = s_dec.step_hidden(piv_in, s_cache)
    gamma_t = _logit_margin_at_pair_f64(t_dec.lm_head, h_t, t1, t2)
    gamma_s = _logit_margin_at_pair_f64(s_dec.lm_head, h_s, t1, t2)
    denom = (gamma_t - gamma_s).abs().clamp_min(1e-12)
    sign_gap = torch.where(gamma_t >= gamma_s, torch.ones_like(denom), -torch.ones_like(denom))

    def _eval_gpu(h_p: Tensor, head_p: Any) -> dict[str, Tensor]:
        gp = _logit_margin_at_pair_f64(head_p, h_p, t1, t2)
        rec = ((gp - gamma_s) * sign_gap / denom).mean()
        arg_p, _ = chunked_greedy_argmax_v80(
            head_p,
            h_p,
            vocab_size=t_dec.vocab_size,
            vocab_chunk_size=vocab_chunk_size,
            compute_dtype=torch.float64,
        )
        rev = (arg_p == t1).to(dtype=torch.float64).mean()
        return {"margin_recovery_fraction": rec, "flip_reversal_rate": rev, "mean_patched_margin": gp.mean()}

    patches: dict[str, dict[str, Tensor]] = {}
    if compat_cache:
        state_scope = "full_gdn_and_attn"
        c_tmp = s_dec.allocate_cache(bsz, device=device, dtype=dtype)
        c_tmp.restore(t_snap)
        patches["Patch_PrefixState"] = _eval_gpu(s_dec.step_hidden(piv_in, c_tmp), s_dec.lm_head)
        c_tmp.restore(s_snap)
        patches["Patch_LocalStep"] = _eval_gpu(t_dec.step_hidden(piv_in, c_tmp), t_dec.lm_head)
    elif gdn_compat:
        # Unequal Full-Attn KV heads (e.g. 16Q/4KV vs 12Q/3KV): transfer exact compatible 24-layer GDN state (`B16`).
        state_scope = "gdn_only_unequal_attn_kv"
        unavailable.extend(["Patch_PrefixState_AttnKV", "Patch_LocalStep_AttnKV"])
        c_s_gdn = s_dec.allocate_cache(bsz, device=device, dtype=dtype)
        c_s_gdn.restore(_build_gdn_transferred_snap(s_snap, t_snap))
        patches["Patch_PrefixState"] = _eval_gpu(s_dec.step_hidden(piv_in, c_s_gdn), s_dec.lm_head)
        c_t_gdn = t_dec.allocate_cache(bsz, device=device, dtype=dtype)
        c_t_gdn.restore(_build_gdn_transferred_snap(t_snap, s_snap))
        patches["Patch_LocalStep"] = _eval_gpu(t_dec.step_hidden(piv_in, c_t_gdn), t_dec.lm_head)
    else:
        state_scope = "incompatible_gdn_and_attn"
        unavailable.extend(["Patch_PrefixState", "Patch_LocalStep"])

    # 3. Patch_Vocab: Teacher embed + Teacher lm_head around Student backbone
    t_emb, _, t_head, _, _ = resolve_vocab_components_v80(teacher_model)
    _, s_fn, _, _, _ = resolve_vocab_components_v80(student_model)
    voc_view = PointerSharedHybridViewV80(
        embed_tokens=t_emb, final_norm=s_fn, lm_head=t_head, hybrid_layers=s_dec.layers, arm_name="Patch_Vocab"
    )
    voc_dec = StatefulHybridDecoderV80(
        voc_view, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
    )
    c_v = voc_dec.allocate_cache(bsz, device=device, dtype=dtype)
    c_v.restore(s_snap)
    patches["Patch_Vocab"] = _eval_gpu(voc_dec.step_hidden(piv_in, c_v), t_head)

    # 4-7. Direct activation injection of recorded Teacher mixer_out / ffn_out into Student forward at step t*!
    c_inj = s_dec.allocate_cache(bsz, device=device, dtype=dtype)
    gdn_idxs = [lay.layer_idx for lay in s_dec.layers if lay.kind == "gdn"]
    attn_idxs = [lay.layer_idx for lay in s_dec.layers if lay.kind == "attn"]
    n_l = len(s_dec.layers)

    c_inj.restore(s_snap)
    patches["Patch_GDN24"] = _eval_gpu(
        s_dec.step_hidden(piv_in, c_inj, mixer_patch={li: t_mix_out[li] for li in gdn_idxs}), s_dec.lm_head
    )
    c_inj.restore(s_snap)
    patches["Patch_FullAttn8"] = _eval_gpu(
        s_dec.step_hidden(piv_in, c_inj, mixer_patch={li: t_mix_out[li] for li in attn_idxs}), s_dec.lm_head
    )
    c_inj.restore(s_snap)
    patches["Patch_FFN32"] = _eval_gpu(
        s_dec.step_hidden(piv_in, c_inj, ffn_patch={li: t_ffn_out[li] for li in range(n_l)}), s_dec.lm_head
    )

    band_sz = max(1, (n_l + 3) // 4)
    for b_i in range(4):
        lo, hi = min(n_l, b_i * band_sz), min(n_l, (b_i + 1) * band_sz)
        if lo < hi:
            c_inj.restore(s_snap)
            b_name = f"Patch_FFN_Band{b_i}_L{lo}to{hi - 1}"
            patches[b_name] = _eval_gpu(
                s_dec.step_hidden(piv_in, c_inj, ffn_patch={li: t_ffn_out[li] for li in range(lo, hi)}), s_dec.lm_head
            )

    return {
        "cache_compatible": compat_cache,
        "gdn_cache_compatible": gdn_compat,
        "attn_kv_cache_compatible": attn_compat,
        "state_transfer_scope": state_scope,
        "unavailable_interventions": unavailable,
        "mean_teacher_margin": gamma_t.mean(),
        "mean_student_margin": gamma_s.mean(),
        "patches": patches,
    }


@torch.no_grad()
def run_surgical_causal_patches_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    prefix_ids: Tensor,
    pivot_input_token: Tensor,
    teacher_top1_id: Tensor,
    teacher_runnerup_id: Tensor,
    *,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Host-JSON wrapper around ``run_surgical_causal_patches_gpu_v80``."""
    raw = run_surgical_causal_patches_gpu_v80(
        teacher_model,
        student_model,
        prefix_ids,
        pivot_input_token,
        teacher_top1_id,
        teacher_runnerup_id,
        max_seq_len=max_seq_len,
        vocab_chunk_size=vocab_chunk_size,
        device=device,
        dtype=dtype,
    )
    return {
        "cache_compatible": bool(raw["cache_compatible"]),
        "gdn_cache_compatible": bool(raw["gdn_cache_compatible"]),
        "attn_kv_cache_compatible": bool(raw["attn_kv_cache_compatible"]),
        "state_transfer_scope": str(raw["state_transfer_scope"]),
        "unavailable_interventions": list(raw["unavailable_interventions"]),
        "mean_teacher_margin": float(raw["mean_teacher_margin"].item()),
        "mean_student_margin": float(raw["mean_student_margin"].item()),
        "patches": {
            nm: {
                "patch": nm,
                "margin_recovery_fraction": float(vals["margin_recovery_fraction"].item()),
                "flip_reversal_rate": float(vals["flip_reversal_rate"].item()),
                "mean_patched_margin": float(vals["mean_patched_margin"].item()),
            }
            for nm, vals in raw["patches"].items()
        },
    }


@torch.no_grad()
def run_single_layer_causal_sweep_gpu_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    prefix_ids: Tensor,
    pivot_input_token: Tensor,
    teacher_top1_id: Tensor,
    teacher_runnerup_id: Tensor,
    *,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Pure-GPU single-batch ``B = L`` causal sweep at ``t*`` (ZERO ``.item()``, 100% 4-dtype FakeCUDA pure!)."""
    pref = prefix_ids.to(device=device, dtype=torch.int64)
    if int(pref.shape[0]) != 1:
        raise ValueError(f"Expected single pivot prefix [1, T], got {tuple(pref.shape)}")
    t_pref = int(pref.shape[1])
    piv_in = pivot_input_token.to(device=device, dtype=torch.int64).reshape(1)
    t1 = teacher_top1_id.to(device=device, dtype=torch.int64).reshape(1)
    t2 = teacher_runnerup_id.to(device=device, dtype=torch.int64).reshape(1)

    t_dec = StatefulHybridDecoderV80(
        teacher_model, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
    )
    s_dec = StatefulHybridDecoderV80(
        student_model, max_seq_len=max_seq_len, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
    )
    n_l = len(t_dec.layers)

    t_cache = t_dec.allocate_cache(1, device=device, dtype=dtype)
    s_cache = s_dec.allocate_cache(1, device=device, dtype=dtype)
    if t_pref > 0:
        t_dec.prefill(pref, t_cache)
        s_dec.prefill(pref, s_cache)
    s_snap = s_cache.snapshot()

    t_layer_out: dict[int, Tensor] = {}
    t_h_in: dict[int, Tensor] = {}
    t_mix: dict[int, Tensor] = {}

    def _cap_all(l_i: int, name: str, ten: Tensor) -> None:
        if l_i < 0:
            return
        if name == "h_in":
            t_h_in[l_i] = ten.detach().clone()
        elif name == "mixer_out":
            t_mix[l_i] = ten.detach().clone()
        elif name == "ffn_out":
            t_layer_out[l_i] = t_h_in[l_i] + t_mix[l_i] + ten.detach().clone()

    h_t = t_dec.step_hidden(piv_in, t_cache, layer_hook=_cap_all)
    h_s = s_dec.step_hidden(piv_in, s_cache)
    gamma_t = _logit_margin_at_pair_f64(t_dec.lm_head, h_t, t1, t2)[0]
    gamma_s = _logit_margin_at_pair_f64(s_dec.lm_head, h_s, t1, t2)[0]
    denom = (gamma_t - gamma_s).abs().clamp_min(1e-12)
    sign_gap = torch.where(gamma_t >= gamma_s, torch.ones_like(denom), -torch.ones_like(denom))

    b_cache = s_dec.allocate_cache(n_l, device=device, dtype=dtype)
    for l_i, st in s_snap["gdn_states"].items():
        b_cache.gdn_states[l_i].copy_(st.expand(n_l, -1, -1, -1))
    for l_i, st in s_snap["conv_states"].items():
        b_cache.conv_states[l_i].copy_(st.expand(n_l, -1, -1))
    for l_i, st in s_snap["k_caches"].items():
        b_cache.k_caches[l_i].copy_(st.expand(n_l, -1, -1, -1))
    for l_i, st in s_snap["v_caches"].items():
        b_cache.v_caches[l_i].copy_(st.expand(n_l, -1, -1, -1))
    b_cache.seq_pos.copy_(s_snap["seq_pos"].expand(n_l))
    b_cache.kv_valid.copy_(s_snap["kv_valid"].expand(n_l, -1))

    h = s_dec.embed_tokens(piv_in.expand(n_l).reshape(n_l, 1))
    act_all = torch.ones((n_l,), device=device, dtype=torch.bool)
    row_ar = torch.arange(n_l, device=device, dtype=torch.int64)
    for lay in s_dec.layers:
        xn = lay.input_norm(h)
        if lay.kind == "gdn":
            m_out = step_gdn_mixer_v80(
                lay.mixer,
                xn,
                b_cache.gdn_states[lay.layer_idx],
                b_cache.conv_states[lay.layer_idx],
                active_mask=act_all,
            )
        else:
            m_out = step_full_attn_mixer_v80(
                lay.mixer,
                xn,
                b_cache.k_caches[lay.layer_idx],
                b_cache.v_caches[lay.layer_idx],
                b_cache.seq_pos,
                b_cache.kv_valid,
                active_mask=act_all,
            )  # type: ignore[assignment]
        h_mid = h + m_out
        f_out = lay.mlp(lay.post_attn_norm(h_mid))
        if isinstance(f_out, tuple):
            f_out = f_out[0]
        h_next = h_mid + f_out
        t_rep = t_layer_out[lay.layer_idx].to(device=device, dtype=h_next.dtype).view(1, 1, -1).expand_as(h_next)
        h = torch.where((row_ar == lay.layer_idx).view(n_l, 1, 1), t_rep, h_next)

    h_post_b = s_dec.final_norm(h).squeeze(1)
    gammas_b = _logit_margin_at_pair_f64(s_dec.lm_head, h_post_b, t1.expand(n_l), t2.expand(n_l))
    args_b, _ = chunked_greedy_argmax_v80(
        s_dec.lm_head,
        h_post_b,
        vocab_size=s_dec.vocab_size,
        vocab_chunk_size=vocab_chunk_size,
        compute_dtype=torch.float64,
    )
    recs = (gammas_b - gamma_s) * sign_gap / denom
    revs = args_b == t1.expand(n_l)
    return {
        "n_layers": n_l,
        "layer_kinds": [lay.kind for lay in s_dec.layers],
        "margin_recovery_by_layer": recs,
        "flip_reversed_by_layer": revs,
    }


@torch.no_grad()
def run_single_layer_causal_sweep_v80(
    teacher_model: nn.Module,
    student_model: nn.Module,
    prefix_ids: Tensor,
    pivot_input_token: Tensor,
    teacher_top1_id: Tensor,
    teacher_runnerup_id: Tensor,
    *,
    max_seq_len: int = 2048,
    vocab_chunk_size: int = 16384,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Host-JSON wrapper around ``run_single_layer_causal_sweep_gpu_v80``."""
    raw = run_single_layer_causal_sweep_gpu_v80(
        teacher_model,
        student_model,
        prefix_ids,
        pivot_input_token,
        teacher_top1_id,
        teacher_runnerup_id,
        max_seq_len=max_seq_len,
        vocab_chunk_size=vocab_chunk_size,
        device=device,
        dtype=dtype,
    )
    recs = [float(x) for x in raw["margin_recovery_by_layer"].detach().to("cpu").tolist()]
    revs = [bool(x) for x in raw["flip_reversed_by_layer"].detach().to("cpu").tolist()]
    return {
        "n_layers": int(raw["n_layers"]),
        "layer_kinds": list(raw["layer_kinds"]),
        "margin_recovery_by_layer": recs,
        "flip_reversed_by_layer": revs,
        "most_sensitive_layer": int(max(range(len(recs)), key=lambda i: recs[i])),
    }


def compute_macro_swap_interaction_v80(arm_accuracies: dict[str, float]) -> dict[str, float]:
    """Compute exact additive vs super-additive reasoning interaction ``DeltaAcc_S - (DeltaAcc_Voc + DeltaAcc_BB)``."""
    acc_t = float(arm_accuracies["T"])
    acc_s = float(arm_accuracies["S"])
    acc_v = float(arm_accuracies["Swap_VocabOnly"])
    acc_b = float(arm_accuracies["Swap_BackboneOnly"])
    d_s, d_v, d_b = acc_s - acc_t, acc_v - acc_t, acc_b - acc_t
    return {
        "delta_acc_full_S": d_s,
        "delta_acc_vocab_only": d_v,
        "delta_acc_backbone_only": d_b,
        "delta_acc_ffn_only": float(arm_accuracies.get("Swap_FFNOnly", acc_t)) - acc_t,
        "delta_acc_attn_only": float(arm_accuracies.get("Swap_AttnOnly", acc_t)) - acc_t,
        "reasoning_interaction_residual": d_s - (d_v + d_b),
    }
