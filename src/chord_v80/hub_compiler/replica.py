# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Scaled hybrid structural LM replica & deterministic 4-pillar validation harness."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.hub.derived_ledger import NVIDIA_L4_PROFILE_V80, DeploymentPolicyV80
from chord_v80.hub.specs_schema import DEFAULT_SPECS_PATH, load_lean_certified_specs
from chord_v80.hub_compiler.covariance_compiler import (
    BackboneOptionV80,
    VocabOptionV80,
    apply_compressed_embed_hook_v80,
    apply_weight_patches_v80,
    build_ffn_band_pruning_option_v80,
    build_mixer_lowrank_option_v80,
    build_vocab_compression_option_v80,
    run_covariance_aware_compiler_experiment_v80,
)
from chord_v80.hub_compiler.hub_model_verifier import (
    build_synthetic_hub_model_pair_v80,
    verify_hub_model_masterhub_v80,
    verify_real_layer_slice_masterhub_v80,
)
from chord_v80.hub_compiler.iso_budget_ablations import (
    run_canonical_seven_ablation_pareto_v80,
    run_hnoret_iso_budget_test_v80,
    run_hrank1_iso_budget_test_v80,
    run_htied_iso_storage_test_v80,
)

SCHEMA_VERSION_HUB_COMPILER_V80 = "chord.v8_0.hub_compiler_validation.v1"


class _ScaledSelfAttnV80(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        bsz, seq_len, d_m = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(d_m))
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            key_pad = ~attention_mask.to(device=x.device, dtype=torch.bool)
            # Never mask the diagonal self-position so pad rows stay finite without NaN softmax
            pad_mat = key_pad.unsqueeze(1).expand(bsz, seq_len, seq_len)
            diag_keep = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(pad_mat & ~diag_keep, -1e9)
        return self.o_proj(torch.matmul(torch.softmax(scores, dim=-1), v))


class _ScaledSwiGLUV80(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_inter, bias=False)
        self.up_proj = nn.Linear(d_model, d_inter, bias=False)
        self.down_proj = nn.Linear(d_inter, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _ScaledLayerV80(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.self_attn = _ScaledSelfAttnV80(d_model)
        self.mlp = _ScaledSwiGLUV80(d_model, d_inter)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        h = x + 0.25 * self.self_attn(F.rms_norm(x, (x.shape[-1],)), attention_mask=attention_mask)
        return h + 0.25 * self.mlp(F.rms_norm(h, (h.shape[-1],)))


class ScaledHybridReplicaLMV80(nn.Module):
    """Faithful scaled LM replica exercising attention masks & every hub-compiler path deterministically."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        d_model: int = 32,
        d_inter: int = 64,
        n_layers: int = 4,
        tie_word_embeddings: bool = True,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_ScaledLayerV80(d_model, d_inter) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * (1.0 / math.sqrt(float(d_model))))
            if tie_word_embeddings:
                self.lm_head.weight = self.embed_tokens.weight
        self.tie_word_embeddings = bool(tie_word_embeddings)

    def forward_hidden(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        return self.norm(h)


def load_canonical_seven_specs_v80(*, verify_hashes: bool = True) -> dict[str, dict[str, Any]]:
    """Load ``v80ParetoHubCanonical`` + its 6 Lean-certified ablations from ``_lean_certified_specs.json``."""
    raw = load_lean_certified_specs(DEFAULT_SPECS_PATH, verify_hashes=verify_hashes)
    hub_s = raw["hub_specs"]
    out: dict[str, dict[str, Any]] = {
        "v80ParetoHubCanonical": dict(hub_s["canonical"]["v80ParetoHubCanonical"])
    }
    for name, spec in sorted(hub_s["ablations"].items()):
        out[str(name)] = dict(spec)
    return out


def _left_pad_align(prompts: Tensor, attention_mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Static-shape GPU left-pad alignment (ZERO ``aten.nonzero`` / dynamic compaction, B18/B26)."""
    bsz, width = prompts.shape
    dev = prompts.device
    if attention_mask is None:
        return prompts.clone(), torch.ones((bsz, width), dtype=torch.long, device=dev)
    mask_l = (attention_mask.to(device=dev, dtype=torch.long) > 0).to(torch.long)
    # Stable ascending sort on {0,1} packs valid tokens flush-right in original order with zero host sync!
    order = torch.argsort(mask_l, dim=1, descending=False, stable=True)
    out_mask = torch.gather(mask_l, 1, order)
    out_ids = torch.where(out_mask.bool(), torch.gather(prompts, 1, order), torch.zeros_like(prompts))
    return out_ids, out_mask


@torch.no_grad()
def greedy_student_rollout_v80(
    forward_hidden_fn: Any,
    prompts: Tensor,
    attention_mask: Tensor | None,
    vocab_opt: VocabOptionV80,
    ffn_opt: BackboneOptionV80,
    mixer_opt: BackboneOptionV80,
    *,
    vocab_size: int,
    chunk_v: int,
    max_new_tokens: int,
    embed_mod: nn.Module | None = None,
    apply_vocab_to_embed: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate autoregressive student reasoning rollout tokens with factorized tiled readout (B18/B27/N03).

    Returns ``(full_ids, full_attention_mask, continuation_only_mask)`` strictly enforcing
    ``1 <= chunk_v < vocab_size`` (ZERO ``[M, V]`` allocations and ZERO pad-position corruption).
    """
    if chunk_v < 1 or chunk_v >= vocab_size:
        raise ValueError(f"greedy_student_rollout_v80 requires 1 <= chunk_v < vocab_size={vocab_size}, got {chunk_v}")
    seq, mask = _left_pad_align(prompts, attention_mask)
    bsz, init_len = seq.shape
    dev = seq.device
    e_hook = embed_mod if apply_vocab_to_embed else None

    with apply_compressed_embed_hook_v80(e_hook, vocab_opt), apply_weight_patches_v80(
        (*ffn_opt.patch_specs, *mixer_opt.patch_specs)
    ):
        for _ in range(max_new_tokens):
            h_last = forward_hidden_fn(seq, mask)[:, -1, :].to(torch.float64)
            best_val = torch.full((bsz,), -float("inf"), dtype=torch.float64, device=dev)
            best_idx = torch.zeros((bsz,), dtype=torch.long, device=dev)
            for v0 in range(0, vocab_size, chunk_v):
                v1 = min(vocab_size, v0 + chunk_v)
                blk_val, blk_rel = vocab_opt.score_tile_fn(h_last, v0, v1).max(dim=-1)
                better = blk_val > best_val
                best_val = torch.where(better, blk_val, best_val)
                best_idx = torch.where(better, blk_rel + v0, best_idx)
            seq = torch.cat([seq, best_idx.unsqueeze(1)], dim=1)
            mask = torch.cat([mask, torch.ones((bsz, 1), dtype=torch.long, device=dev)], dim=1)

    # B18: causal logits predicting generated tokens [init_len..init_len+K-1] sit at [init_len-1..init_len+K-2]!
    cont_pred_mask = torch.zeros_like(mask)
    if max_new_tokens > 0 and init_len >= 1:
        cont_pred_mask[:, init_len - 1 : init_len - 1 + max_new_tokens] = 1
    return seq, mask, cont_pred_mask


def build_option_menu_v80(
    lm_head_w: Tensor,
    layers: Sequence[nn.Module],
    h_t_cal: Tensor,
) -> tuple[list[VocabOptionV80], list[BackboneOptionV80], list[BackboneOptionV80], int]:
    """Construct rich 3x3x2 strictly-saving ``(vocab, ffn, mixer)`` menu & matched total byte budget (B24)."""
    v_size, d_m = int(lm_head_w.shape[0]), int(lm_head_w.shape[1])
    n_l = len(layers)
    h1 = max(1, min(v_size - 1, v_size // 8))
    h2 = max(1, min(v_size - 1, v_size // 16))
    r1 = max(1, min(d_m // 8, v_size - h1))
    r2 = max(1, min(d_m // 4, v_size - h2))

    v_opts = [
        build_vocab_compression_option_v80(
            lm_head_w, name="vocab_head_heavy_unweighted", head_size=h1, tail_rank=r1, fisher_weighted=False
        ),
        build_vocab_compression_option_v80(
            lm_head_w, name="vocab_head_heavy_fisher", head_size=h1, tail_rank=r1,
            cal_hidden=h_t_cal, fisher_weighted=True,
        ),
        build_vocab_compression_option_v80(
            lm_head_w, name="vocab_rank_heavy_fisher", head_size=h2, tail_rank=r2,
            cal_hidden=h_t_cal, fisher_weighted=True,
        ),
    ]

    mid = max(1, n_l // 2)
    f_opts = [
        build_ffn_band_pruning_option_v80(layers, name="ffn_uniform_75", keep_frac_by_layer=[0.75] * n_l),
        build_ffn_band_pruning_option_v80(
            layers, name="ffn_early_heavy", keep_frac_by_layer=[0.85 if i < mid else 0.65 for i in range(n_l)]
        ),
        build_ffn_band_pruning_option_v80(
            layers, name="ffn_late_heavy", keep_frac_by_layer=[0.65 if i < mid else 0.85 for i in range(n_l)]
        ),
    ]

    # B24: rank_frac < 1.0 scales strictly saving max_saving_r = (m*n - 1) // (m + n), so params_saved > 0 ALWAYS!
    m_opts = [
        build_mixer_lowrank_option_v80(layers, name="mixer_uniform_save", rank_frac_by_layer=[0.75] * n_l),
        build_mixer_lowrank_option_v80(
            layers, name="mixer_late_preserve", rank_frac_by_layer=[0.60 if i < mid else 0.90 for i in range(n_l)]
        ),
    ]
    # B24: binding iso-storage budget below sum of family maxima (so expensive triples are genuinely filtered!)
    min_sum = (
        min(v.storage_bytes for v in v_opts)
        + min(f.storage_bytes for f in f_opts)
        + min(m.storage_bytes for m in m_opts)
    )
    max_sum = (
        max(v.storage_bytes for v in v_opts)
        + max(f.storage_bytes for f in f_opts)
        + max(m.storage_bytes for m in m_opts)
    )
    budget_bytes = max(min_sum, (min_sum + 2 * max_sum) // 3)
    return v_opts, f_opts, m_opts, budget_bytes


@torch.no_grad()
def run_replica_validation_v80(
    *,
    mode: str,
    device: torch.device,
    seed: int = 2026,
    use_triton: bool = True,
    verify_lean_hashes: bool = True,
) -> dict[str, Any]:
    """Run complete 4-pillar hub-compiler validation on the scaled replica (synthetic_verification_only=True)."""
    t0 = time.perf_counter()
    replica = ScaledHybridReplicaLMV80(
        vocab_size=256 if mode == "self_test" else 512,
        d_model=32,
        d_inter=64,
        n_layers=4,
        tie_word_embeddings=True,
        seed=seed,
    ).to(device)
    v_size = int(replica.lm_head.weight.shape[0])
    d_m = int(replica.lm_head.weight.shape[1])
    chunk_v = min(64, v_size - 1)
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    cal_ids = torch.randint(0, v_size, (4, 24), generator=gen, dtype=torch.long, device=device)
    eval_ids = torch.randint(0, v_size, (4, 24), generator=gen, dtype=torch.long, device=device)
    roll_prompts = torch.randint(0, v_size, (2, 12), generator=gen, dtype=torch.long, device=device)
    cal_mask = torch.ones_like(cal_ids)
    eval_mask = torch.ones_like(eval_ids)
    roll_mask = torch.ones_like(roll_prompts)
    roll_mask[0, :3] = 0  # Exercise left-padded non-uniform prompt lengths (B18)

    t_hub, s_hub = build_synthetic_hub_model_pair_v80(d_model=16, vocab_size=128, seed=seed, device=device)
    x_hub = torch.randn((2, 16, 16), generator=gen, dtype=torch.float64, device=device) * 0.5
    hub_oracle_res = verify_hub_model_masterhub_v80(t_hub, s_hub, x_hub, chunk_v=32, use_triton=use_triton)

    h_t_seq: list[Tensor] = [replica.embed_tokens(eval_ids)]
    for layer in replica.layers[:2]:
        h_t_seq.append(layer(h_t_seq[-1], attention_mask=eval_mask))
    slice_opt = build_ffn_band_pruning_option_v80(
        list(replica.layers[:2]), name="slice_prune_75", keep_frac_by_layer=[0.75, 0.75]
    )
    with apply_weight_patches_v80(slice_opt.patch_specs):
        h_s_seq: list[Tensor] = [h_t_seq[0]]
        h_st_seq: list[Tensor] = []
        for idx, layer in enumerate(replica.layers[:2]):
            h_st_seq.append(layer(h_t_seq[idx], attention_mask=eval_mask))
            h_s_seq.append(layer(h_s_seq[-1], attention_mask=eval_mask))
    layer_slice_res = verify_real_layer_slice_masterhub_v80(
        h_t_seq, h_s_seq, h_st_seq, replica.lm_head.weight.detach().clone(),
        final_norm_fn=replica.norm, token_mask=eval_mask, chunk_v=chunk_v, use_triton=use_triton,
    )

    lm_head_ref = replica.lm_head.weight.detach().clone()
    h_t_cal = replica.forward_hidden(cal_ids, cal_mask).reshape(-1, d_m).to(torch.float64)
    v_opts, f_opts, m_opts, budget_b = build_option_menu_v80(lm_head_ref, list(replica.layers), h_t_cal)

    def _roll_fn(
        pr: Tensor, pm: Tensor | None, vo: VocabOptionV80, fo: BackboneOptionV80, mo: BackboneOptionV80
    ) -> tuple[Tensor, Tensor, Tensor]:
        return greedy_student_rollout_v80(
            replica.forward_hidden, pr, pm, vo, fo, mo,
            vocab_size=v_size, chunk_v=chunk_v, max_new_tokens=6,
            embed_mod=replica.embed_tokens, apply_vocab_to_embed=replica.tie_word_embeddings,
        )

    cov_res = run_covariance_aware_compiler_experiment_v80(
        replica.forward_hidden, lm_head_ref, cal_input_ids=cal_ids, eval_input_ids=eval_ids,
        rollout_input_ids=roll_prompts, cal_attention_mask=cal_mask, eval_attention_mask=eval_mask,
        rollout_attention_mask=roll_mask, vocab_options=v_opts, ffn_options=f_opts, mixer_options=m_opts,
        embed_mod=replica.embed_tokens, apply_vocab_to_embed=replica.tie_word_embeddings,
        total_budget_bytes=budget_b, chunk_v=chunk_v, use_triton=use_triton, rollout_fn=_roll_fn,
    )

    htied_res = run_htied_iso_storage_test_v80(
        replica.forward_hidden, replica.embed_tokens, lm_head_ref, list(replica.layers),
        cal_input_ids=cal_ids, eval_input_ids=eval_ids, cal_attention_mask=cal_mask, eval_attention_mask=eval_mask,
        native_tie_word_embeddings=replica.tie_word_embeddings, chunk_v=chunk_v, use_triton=use_triton,
    )
    h_eval_seq = replica.forward_hidden(eval_ids, eval_mask)
    hrank1_res = run_hrank1_iso_budget_test_v80(
        h_eval_seq, lm_head_ref, n_heads=2, head_dim=8, seed=seed, chunk_v=chunk_v, use_triton=use_triton
    )
    hnoret_res = run_hnoret_iso_budget_test_v80(
        h_eval_seq, lm_head_ref, local_window=4, sink_tokens=2, page_size=4,
        seed=seed, chunk_v=chunk_v, use_triton=use_triton,
    )

    canon_specs = load_canonical_seven_specs_v80(verify_hashes=verify_lean_hashes)
    pol = DeploymentPolicyV80(seq_len=4096, batch_size=1)
    # B16: NO fabricated canonical KLs! Mark 126B unmeasured canonical ablations explicitly unavailable.
    kl_map: dict[str, tuple[float, str, str] | None] = {k: None for k in canon_specs}
    pareto_res = run_canonical_seven_ablation_pareto_v80(
        canon_specs, kl_map, policy=pol, hw=NVIDIA_L4_PROFILE_V80, enforce_hw_vram=True
    )

    return {
        "schema_version": SCHEMA_VERSION_HUB_COMPILER_V80,
        "synthetic_verification_only": True,
        "lean_specs_hash_verified": bool(verify_lean_hashes),
        "mode": mode,
        "device": str(device),
        "wall_s": time.perf_counter() - t0,
        "executable_hub_oracle": hub_oracle_res,
        "layer_slice_masterhub": layer_slice_res,
        "covariance_compiler": cov_res,
        "iso_budget_ablations": {"hTied": htied_res, "hRank1": hrank1_res, "hNoRet": hnoret_res},
        "canonical_seven_ablation_pareto": pareto_res,
    }


__all__ = [
    "SCHEMA_VERSION_HUB_COMPILER_V80",
    "ScaledHybridReplicaLMV80",
    "build_option_menu_v80",
    "greedy_student_rollout_v80",
    "load_canonical_seven_specs_v80",
    "run_replica_validation_v80",
]
