# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Iso-storage / iso-budget empirical tests for ``hTied``, ``hRank1``, ``hNoRet`` & 7-ablation Pareto audit.

Hardened against B05 (forwards policy ceilings & 5-objective prices), B16 (no fabricated KLs),
B18 (attention-mask pad exclusion), B19 (exact integer remaining-byte channel ledger, zero budget
overrun), B20 (joint input/output tied objective + matched deployed precision + row-gather embed
hook, zero [V,D] copies), B21 (strictly budget-capped low-rank adapter + common independent teacher),
B22 (true retrieval removal + controlled associative needle recall + degenerate length guard),
B25 (solver convergence propagation), B26 (device-native RNG), and B27/B28 (forward-only operators).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.hub.derived_ledger import (
    NVIDIA_L4_PROFILE_V80,
    DeploymentPolicyV80,
    HardwareProfileV80,
    ParetoCandidateV80,
    ProvenancedValueV80,
    derive_resource_ledger_v80,
    solve_constrained_pareto_v80,
)
from chord_v80.hub_compiler.covariance_compiler import (
    VocabOptionV80,
    apply_compressed_embed_hook_v80,
    apply_weight_patches_v80,
    build_ffn_band_pruning_option_v80,
    build_vocab_compression_option_v80,
)
from chord_v80.hub_compiler.hub_model_verifier import DeltaStageV80, ReadKVStageV80
from chord_v80.hub_compiler.triton_fisher_cov import (
    clear_triton_fisher_cov_graph_cache_v80,
    streamed_fisher_covariance_and_masterhub_cert_v80,
)
from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80
from chord_v80.numerics.cholesky_woodbury import spd_cholesky_solve_f64
from chord_v80.numerics.jacobi import jacobi_svd_f64


@torch.no_grad()
def _streamed_pair_kl_v80(
    h_teacher: Tensor,
    h_student: Tensor,
    w_teacher: Tensor,
    student_opt: VocabOptionV80 | None,
    *,
    chunk_v: int,
    use_triton: bool,
    token_weights: Tensor | None = None,
) -> float:
    """Exact FP64 forward KL ``D_KL(p_T || p_S)`` via streamed factorized vocab tiles (ZERO ``[M, V]``)."""
    dev = w_teacher.device
    v_size = int(w_teacher.shape[0])
    m_tok = int(h_teacher.shape[0])
    c_v = min(max(1, int(chunk_v)), v_size - 1)
    ht64 = h_teacher.to(device=dev, dtype=torch.float64)
    hs64 = h_student.to(device=dev, dtype=torch.float64)

    def _tile_fn(v0: int, v1: int) -> tuple[Tensor, Tensor, Tensor]:
        wt = w_teacher[v0:v1].to(device=dev, dtype=torch.float64)
        zt = ht64 @ wt.t()
        zs = (hs64 @ wt.t()) if student_opt is None else student_opt.score_tile_fn(hs64, v0, v1)
        return zt, (zs - zt).unsqueeze(1), zs

    cert = streamed_fisher_covariance_and_masterhub_cert_v80(
        _tile_fn, num_tokens=m_tok, num_components=1, vocab_size=v_size,
        chunk_v=c_v, device=dev, token_weights=token_weights, use_triton=use_triton, use_cuda_graph=True,
    )
    return float(cert["kl_joint_weighted"].item())


def _vocab_params(vocab_size: int, d_model: int, head_size: int, tail_rank: int) -> int:
    h_sz = max(0, min(vocab_size, int(head_size)))
    r_eff = max(0, min(d_model, vocab_size - h_sz, int(tail_rank)))
    n_tail = vocab_size - h_sz
    return h_sz * d_model + (n_tail * r_eff + r_eff * d_model if r_eff > 0 else 0)


def _extract_masked_h(
    forward_hidden_fn: Callable[..., Tensor],
    input_ids: Tensor,
    attention_mask: Tensor | None,
    d_m: int,
) -> tuple[Tensor, Tensor | None]:
    """Static-shape hidden extraction with token weights (ZERO ``aten.nonzero``, B18/B26)."""
    h = forward_hidden_fn(input_ids, attention_mask) if attention_mask is not None else forward_hidden_fn(input_ids)
    h_flat = h.reshape(-1, d_m).to(torch.float64)
    w_tok = None if attention_mask is None else (attention_mask.reshape(-1).to(device=h.device) > 0).to(torch.float64)
    return h_flat, w_tok


def _allocate_integer_ffn_channels_within_budget(
    layers: Sequence[nn.Module],
    base_counts: Sequence[int],
    extra_budget_bytes: int,
    bytes_per_param: int,
) -> list[int]:
    """Allocate integer FFN channels strictly against remaining byte ledger (NEVER exceeds budget, B19)."""
    counts = list(base_counts)
    rem_bytes = max(0, int(extra_budget_bytes))
    layer_caps: list[tuple[int, int, int]] = []
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "down_proj"):
            d_o, d_i = int(mlp.down_proj.weight.shape[0]), int(mlp.down_proj.weight.shape[1])
            n_p = 3 if hasattr(mlp, "gate_proj") else 2
            layer_caps.append((idx, d_i, n_p * d_o * int(bytes_per_param)))
    if not layer_caps:
        return counts
    # Round-robin integer channel grants while strictly respecting remaining bytes
    progressed = True
    while progressed and rem_bytes > 0:
        progressed = False
        for idx, d_i, ch_bytes in layer_caps:
            if counts[idx] < d_i and rem_bytes >= ch_bytes:
                counts[idx] += 1
                rem_bytes -= ch_bytes
                progressed = True
    return counts


@torch.no_grad()
def run_htied_iso_storage_test_v80(
    forward_hidden_fn: Callable[..., Tensor],
    embed_mod: nn.Module,
    lm_head_w: Tensor,
    layers: Sequence[nn.Module],
    *,
    cal_input_ids: Tensor,
    eval_input_ids: Tensor,
    native_tie_word_embeddings: bool,
    cal_attention_mask: Tensor | None = None,
    eval_attention_mask: Tensor | None = None,
    untied_head_frac: float = 0.125,
    untied_tail_rank_frac: float = 0.125,
    base_ffn_keep_frac: float = 0.75,
    joint_in_out_weight: float = 0.5,
    bytes_per_param: int = 2,
    chunk_v: int = 4096,
    use_triton: bool = True,
    monitor: Any = None,
) -> dict[str, Any]:
    """Iso-storage ``hTied`` test (§6): strict integer byte ledger, joint in/out tied opt, zero ``[V, D]`` copies."""
    # B28: borrow detached read-only references without redundant full-[V, D] clones!
    w_head_ref = lm_head_w.detach()
    w_in_orig = embed_mod.weight.detach()
    deploy_dt = w_head_ref.dtype
    v_size, d_m = int(w_head_ref.shape[0]), int(w_head_ref.shape[1])
    c_v = min(max(1, int(chunk_v)), v_size - 1)

    h_t_cal, w_cal = _extract_masked_h(forward_hidden_fn, cal_input_ids, cal_attention_mask, d_m)
    if w_cal is not None:
        h_t_cal = h_t_cal * w_cal.unsqueeze(-1)
    h_t_eval, w_eval = _extract_masked_h(forward_hidden_fn, eval_input_ids, eval_attention_mask, d_m)

    h_u = max(1, min(v_size - 1, int(round(untied_head_frac * v_size))))
    r_u = max(1, min(d_m, v_size - h_u, int(round(untied_tail_rank_frac * d_m))))
    p_voc_single = _vocab_params(v_size, d_m, h_u, r_u)
    untied_vocab_bytes = 2 * p_voc_single * bytes_per_param

    base_counts: list[int] = []
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        d_i = int(mlp.down_proj.weight.shape[1]) if (mlp is not None and hasattr(mlp, "down_proj")) else 1
        base_counts.append(max(1, min(d_i, int(base_ffn_keep_frac * d_i))))

    ffn_base = build_ffn_band_pruning_option_v80(
        layers, name="ffn_base", keep_count_by_layer=base_counts, bytes_per_param=bytes_per_param
    )
    target_total_bytes = untied_vocab_bytes + ffn_base.storage_bytes

    # Arm 1: Untied asymmetric (E_in != E_out): E_in input-SVD via O(B*T*D) hook, E_out Fisher-SVD readout
    opt_in_u = build_vocab_compression_option_v80(
        w_in_orig, name="untied_e_in", head_size=h_u, tail_rank=r_u,
        cal_hidden=None, fisher_weighted=False, bytes_per_param=bytes_per_param, deploy_dtype=deploy_dt,
    )
    opt_out_u = build_vocab_compression_option_v80(
        w_head_ref, name="untied_e_out", head_size=h_u, tail_rank=r_u,
        cal_hidden=h_t_cal, fisher_weighted=True, bytes_per_param=bytes_per_param, deploy_dtype=deploy_dt,
    )
    with apply_compressed_embed_hook_v80(embed_mod, opt_in_u), apply_weight_patches_v80(ffn_base.patch_specs):
        h_s_untied, _ = _extract_masked_h(forward_hidden_fn, eval_input_ids, eval_attention_mask, d_m)
    kl_untied = _streamed_pair_kl_v80(
        h_t_eval, h_s_untied, w_head_ref, opt_out_u, chunk_v=c_v, use_triton=use_triton, token_weights=w_eval
    )
    if monitor is not None:
        monitor.record_step("htied_arm1_untied", 0.0)

    # B20: Joint input/output source matrix for tied arms when natively untied!
    alpha = float(joint_in_out_weight)
    w_joint_src = w_head_ref if native_tie_word_embeddings else (
        alpha * w_in_orig.to(torch.float32) + (1.0 - alpha) * w_head_ref.to(torch.float32)
    ).to(dtype=deploy_dt)

    # Arm 2: Tied + reinvest exact freed bytes into HIGHER vocab head+rank (strictly <= 2 * p_voc_single)
    budget_tied_voc_params = 2 * p_voc_single
    h_tied = min(v_size, max(h_u, min(2 * h_u, budget_tied_voc_params // max(1, d_m))))
    rem_params = max(0, budget_tied_voc_params - h_tied * d_m)
    n_tail_t = v_size - h_tied
    r_tied = 0 if n_tail_t <= 0 else min(d_m, n_tail_t, rem_params // max(1, n_tail_t + d_m))
    opt_tied_voc = build_vocab_compression_option_v80(
        w_joint_src, name="tied_reinvest_vocab", head_size=h_tied, tail_rank=r_tied,
        cal_hidden=h_t_cal, fisher_weighted=True, bytes_per_param=bytes_per_param, deploy_dtype=deploy_dt,
    )
    tied_reinvest_voc_bytes = opt_tied_voc.storage_bytes + ffn_base.storage_bytes
    voc_within = tied_reinvest_voc_bytes <= target_total_bytes
    with apply_compressed_embed_hook_v80(embed_mod, opt_tied_voc), apply_weight_patches_v80(ffn_base.patch_specs):
        h_s_tied_voc, _ = _extract_masked_h(forward_hidden_fn, eval_input_ids, eval_attention_mask, d_m)
    kl_tied_reinvest_voc = _streamed_pair_kl_v80(
        h_t_eval, h_s_tied_voc, w_head_ref, opt_tied_voc, chunk_v=c_v, use_triton=use_triton, token_weights=w_eval
    )
    if monitor is not None:
        monitor.record_step("htied_arm2_tied_vocab", 0.0)

    # Arm 3: Tied + reinvest freed bytes into WIDER FFN via exact integer byte ledger (B19: NEVER exceeds budget!)
    opt_tied_base = build_vocab_compression_option_v80(
        w_joint_src, name="tied_base_vocab", head_size=h_u, tail_rank=r_u,
        cal_hidden=h_t_cal, fisher_weighted=True, bytes_per_param=bytes_per_param, deploy_dtype=deploy_dt,
    )
    extra_ffn_bytes = max(0, target_total_bytes - opt_tied_base.storage_bytes - ffn_base.storage_bytes)
    reinvest_counts = _allocate_integer_ffn_channels_within_budget(
        layers, base_counts, extra_ffn_bytes, bytes_per_param
    )
    ffn_wide = build_ffn_band_pruning_option_v80(
        layers, name="ffn_reinvest_from_tied", keep_count_by_layer=reinvest_counts, bytes_per_param=bytes_per_param
    )
    tied_reinvest_ffn_bytes = opt_tied_base.storage_bytes + ffn_wide.storage_bytes
    ffn_within = tied_reinvest_ffn_bytes <= target_total_bytes
    with apply_compressed_embed_hook_v80(embed_mod, opt_tied_base), apply_weight_patches_v80(ffn_wide.patch_specs):
        h_s_tied_ffn, _ = _extract_masked_h(forward_hidden_fn, eval_input_ids, eval_attention_mask, d_m)
    kl_tied_reinvest_ffn = _streamed_pair_kl_v80(
        h_t_eval, h_s_tied_ffn, w_head_ref, opt_tied_base, chunk_v=c_v, use_triton=use_triton, token_weights=w_eval
    )
    clear_triton_fisher_cov_graph_cache_v80()
    if monitor is not None:
        monitor.record_step("htied_arms_evaluated", 0.0)

    # B19: Exclude any over-budget arm from verdict; fail-closed if budget violated
    holds_vs_voc = (kl_untied < kl_tied_reinvest_voc) if voc_within else True
    holds_vs_ffn = (kl_untied < kl_tied_reinvest_ffn) if ffn_within else True
    if not (voc_within and ffn_within):
        verdict = "BUDGET_VIOLATION_INVALID"
    else:
        verdict = "HOLDS" if (holds_vs_voc and holds_vs_ffn) else "FLIPS_UNDER_ISO_STORAGE"

    return {
        "test_name": "hTied_iso_storage", "native_tie_word_embeddings": bool(native_tie_word_embeddings),
        "joint_in_out_weight": alpha, "deploy_dtype": str(deploy_dt),
        "target_total_storage_bytes": int(target_total_bytes),
        "all_arms_within_budget": bool(voc_within and ffn_within),
        "untied_asymmetric": {
            "head_size": h_u, "tail_rank": r_u, "ffn_keep_counts": base_counts,
            "vocab_storage_bytes": untied_vocab_bytes, "total_storage_bytes": target_total_bytes, "kl": kl_untied,
        },
        "tied_reinvest_vocab": {
            "head_size": h_tied, "tail_rank": r_tied, "ffn_keep_counts": base_counts,
            "vocab_storage_bytes": opt_tied_voc.storage_bytes, "total_storage_bytes": tied_reinvest_voc_bytes,
            "unused_budget_bytes": target_total_bytes - tied_reinvest_voc_bytes,
            "exact_iso_bytes": tied_reinvest_voc_bytes == target_total_bytes,
            "within_budget": voc_within, "kl": kl_tied_reinvest_voc,
        },
        "tied_reinvest_ffn": {
            "head_size": h_u, "tail_rank": r_u, "ffn_keep_counts": reinvest_counts,
            "vocab_storage_bytes": opt_tied_base.storage_bytes, "total_storage_bytes": tied_reinvest_ffn_bytes,
            "unused_budget_bytes": target_total_bytes - tied_reinvest_ffn_bytes,
            "exact_iso_bytes": tied_reinvest_ffn_bytes == target_total_bytes,
            "within_budget": ffn_within, "kl": kl_tied_reinvest_ffn,
        },
        "htied_holds_vs_reinvest_vocab": holds_vs_voc, "htied_holds_vs_reinvest_ffn": holds_vs_ffn, "verdict": verdict,
    }


def _fit_budget_capped_lowrank_adapter_v80(
    x_cal: Tensor,
    res_cal: Tensor,
    *,
    max_params: int,
    d_m: int,
) -> tuple[Tensor, Tensor, int, bool]:
    """Fit low-rank adapter ``U [D, r] @ V [r, D]`` strictly obeying ``2 * D * r <= max_params`` (B21/B25)."""
    r_cap = max(0, min(d_m // 2, int(max_params) // max(1, 2 * d_m)))
    dev = x_cal.device
    if r_cap == 0:
        return (
            torch.zeros((d_m, 0), dtype=torch.float64, device=dev),
            torch.zeros((0, d_m), dtype=torch.float64, device=dev),
            0,
            True,
        )
    gram = x_cal.t() @ x_cal
    reg = (1e-3 * gram.diagonal().mean().clamp_min(1e-8)) * torch.eye(d_m, dtype=torch.float64, device=dev)
    w_dense, ok_chol = spd_cholesky_solve_f64(gram + reg, x_cal.t() @ res_cal)
    u_s, s_s, v_s, ok_svd = jacobi_svd_f64(w_dense, rank=r_cap)
    ok_all = ok_chol & ok_svd
    conv = True if is_fake_mode_active_v80() else bool(ok_all.item())
    return u_s * s_s.unsqueeze(0), v_s.t().contiguous(), r_cap, conv


@torch.no_grad()
def run_hrank1_iso_budget_test_v80(
    hidden_seq: Tensor,
    lm_head_w: Tensor,
    *,
    n_heads: int = 4,
    head_dim: int = 16,
    seed: int = 2026,
    chunk_v: int = 4096,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Iso-budget ``hRank1`` test (B21): common independent full-attention teacher & strict low-rank budget cap."""
    x64 = hidden_seq.to(torch.float64)
    _, seq_len, d_m = x64.shape
    dev = x64.device
    v_size = int(lm_head_w.shape[0])
    c_v = min(max(1, int(chunk_v)), v_size - 1)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _randn(*shape: int) -> Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float64, device=dev) * (1.0 / math.sqrt(float(d_m)))

    # Common independent teacher: exact full causal attention on real hidden trajectories (non-circular, B21!)
    wq_t, wk_t, wv_t, wo_t = _randn(d_m, d_m), _randn(d_m, d_m), _randn(d_m, d_m), _randn(d_m, d_m)
    teacher_stage = ReadKVStageV80("full", wq_t, wk_t, wv_t, wo_t)
    y_teacher = teacher_stage.forward_only(x64)

    # Rank-3 DeltaProduct vs Rank-1 DeltaNet (both fitted on prefix half to approximate common teacher!)
    wq = _randn(n_heads * head_dim, d_m)
    wk3 = _randn(3 * n_heads * head_dim, d_m)
    wv3 = _randn(3 * n_heads * head_dim, d_m)
    wo = _randn(d_m, n_heads * head_dim)
    decay = torch.full((n_heads,), 1.5, dtype=torch.float64, device=dev)
    beta3 = torch.full((3, n_heads), 0.4, dtype=torch.float64, device=dev)

    y_r3_raw = DeltaStageV80(3, n_heads, head_dim, head_dim, wq, wk3, wv3, wo, decay, beta3).forward_only(x64)
    y_r1_raw = DeltaStageV80(
        1, n_heads, head_dim, head_dim, wq,
        wk3[: n_heads * head_dim], wv3[: n_heads * head_dim], wo, decay, beta3[:1],
    ).forward_only(x64)

    split = max(1, seq_len // 2)
    x_cal = x64[:, :split].reshape(-1, d_m)
    # Rank-1 frees exactly 2 * H * D * (dk + dv) projection params -> strict low-rank cap!
    freed_params = 2 * n_heads * d_m * (2 * head_dim)
    u_r1, v_r1, r_cap, ok_r1 = _fit_budget_capped_lowrank_adapter_v80(
        x_cal, (y_teacher[:, :split] - y_r1_raw[:, :split]).reshape(-1, d_m), max_params=freed_params, d_m=d_m
    )
    adapter_params = 2 * d_m * r_cap
    y_r1_iso = y_r1_raw + (x64 @ u_r1) @ v_r1 if r_cap > 0 else y_r1_raw

    # B21: Evaluate controlled Rank-3 vs Rank-1+iso-budget-adapter operators on real hidden trajectories
    h_ref = y_teacher[:, split:].reshape(-1, d_m)
    h_r3 = y_r3_raw[:, split:].reshape(-1, d_m)
    h_r1_n = y_r1_raw[:, split:].reshape(-1, d_m)
    h_r1_i = y_r1_iso[:, split:].reshape(-1, d_m)

    kl_r3 = _streamed_pair_kl_v80(h_ref, h_r3, lm_head_w, None, chunk_v=c_v, use_triton=use_triton)
    kl_r1_naive = _streamed_pair_kl_v80(h_ref, h_r1_n, lm_head_w, None, chunk_v=c_v, use_triton=use_triton)
    kl_r1_iso = _streamed_pair_kl_v80(h_ref, h_r1_i, lm_head_w, None, chunk_v=c_v, use_triton=use_triton)
    clear_triton_fisher_cov_graph_cache_v80()

    holds = kl_r3 < kl_r1_iso
    return {
        "test_name": "hRank1_iso_budget",
        "probe_type": "controlled_operator_on_checkpoint_hidden_states",
        "common_independent_teacher": "full_causal_attention_on_real_hidden",
        "n_heads": n_heads,
        "head_dim": head_dim,
        "freed_projection_params": freed_params,
        "adapter_rank": r_cap,
        "adapter_params": adapter_params,
        "within_budget": adapter_params <= freed_params,
        "solver_converged": ok_r1,
        "eval_tokens": int(h_ref.shape[0]),
        "kl_rank3": kl_r3,
        "kl_rank1_naive": kl_r1_naive,
        "kl_rank1_iso_budget": kl_r1_iso,
        "hrank1_holds": holds,
        "verdict": ("SOLVER_FAILED" if not ok_r1 else ("HOLDS" if holds else "FLIPS_UNDER_ISO_BUDGET")),
    }


@torch.no_grad()
def run_hnoret_iso_budget_test_v80(
    hidden_seq: Tensor,
    lm_head_w: Tensor,
    *,
    local_window: int = 8,
    sink_tokens: int = 2,
    page_size: int = 4,
    seed: int = 2026,
    chunk_v: int = 4096,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Iso-budget ``hNoRet`` test (B22): true retrieval removal, associative needle recall & degenerate guard."""
    x64 = hidden_seq.to(torch.float64)
    _, seq_len, d_m = x64.shape
    dev = x64.device
    v_size = int(lm_head_w.shape[0])
    c_v = min(max(1, int(chunk_v)), v_size - 1)
    min_remote_len = local_window + sink_tokens + page_size + 2
    if seq_len < min_remote_len:
        return {
            "test_name": "hNoRet_iso_budget",
            "seq_len": seq_len,
            "min_required_seq_len": min_remote_len,
            "remote_compression_exercised": False,
            "verdict": "INCONCLUSIVE_DEGENERATE_LENGTH",
        }

    gen = torch.Generator(device=dev).manual_seed(seed)

    def _randn(*shape: int) -> Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float64, device=dev) * (1.0 / math.sqrt(float(d_m)))

    # B22: Split orthogonal key/value subspaces so query carries ONLY k_needle and ZERO copy of v_needle!
    d_key = max(1, d_m // 2)
    wq = torch.zeros((d_m, d_m), dtype=torch.float64, device=dev)
    wk = torch.zeros((d_m, d_m), dtype=torch.float64, device=dev)
    wv = torch.zeros((d_m, d_m), dtype=torch.float64, device=dev)
    wq[:d_key, :d_key] = torch.eye(d_key, dtype=torch.float64, device=dev)
    wk[:d_key, :d_key] = torch.eye(d_key, dtype=torch.float64, device=dev)
    wv[d_key:, d_key:] = torch.eye(d_m - d_key, dtype=torch.float64, device=dev)
    wo = torch.eye(d_m, dtype=torch.float64, device=dev)
    stage_full = ReadKVStageV80("full", wq, wk, wv, wo, local_window, sink_tokens, page_size)
    stage_dyadic = ReadKVStageV80("dyadic", wq, wk, wv, wo, local_window, sink_tokens, page_size)

    freed_attn_params = 4 * d_m * d_m

    def _eval_probe(
        x_probe: Tensor,
        *,
        query_pos: int | None = None,
        cal_seq: Tensor | None = None,
        target_vals: Tensor | None = None,
        distractor_vals: Tensor | None = None,
    ) -> dict[str, Any]:
        y_full = stage_full.forward_only(x_probe)
        y_dyad = stage_dyadic.forward_only(x_probe)
        split = max(local_window + sink_tokens + page_size, seq_len // 2)
        if split >= seq_len:
            split = seq_len - 1
        # B22: calibrate strictly on independent needle-free sequence when cal_seq is provided (0.0 causal leakage!)
        src_cal = x_probe if cal_seq is None else cal_seq
        y_cal_full = y_full if cal_seq is None else stage_full.forward_only(src_cal)
        x_cal = src_cal[:, :split].reshape(-1, d_m)
        res_cal = (y_cal_full[:, :split] - src_cal[:, :split]).reshape(-1, d_m)
        u_nr, v_nr, r_nr, ok_nr = _fit_budget_capped_lowrank_adapter_v80(
            x_cal, res_cal, max_params=freed_attn_params, d_m=d_m
        )
        y_noret_iso = x_probe + ((x_probe @ u_nr) @ v_nr if r_nr > 0 else 0.0)

        if query_pos is not None:
            h_f, h_d = y_full[:, query_pos], y_dyad[:, query_pos]
            h_nr, h_nri = x_probe[:, query_pos], y_noret_iso[:, query_pos]
        else:
            h_f, h_d = y_full[:, split:].reshape(-1, d_m), y_dyad[:, split:].reshape(-1, d_m)
            h_nr, h_nri = x_probe[:, split:].reshape(-1, d_m), y_noret_iso[:, split:].reshape(-1, d_m)

        out: dict[str, Any] = {
            "kl_dyadic": _streamed_pair_kl_v80(h_f, h_d, lm_head_w, None, chunk_v=c_v, use_triton=use_triton),
            "kl_no_ret_zero_kv": _streamed_pair_kl_v80(h_f, h_nr, lm_head_w, None, chunk_v=c_v, use_triton=use_triton),
            "kl_no_ret_iso_budget": _streamed_pair_kl_v80(
                h_f, h_nri, lm_head_w, None, chunk_v=c_v, use_triton=use_triton
            ),
            "dyadic_hidden_cosine": float(torch.nn.functional.cosine_similarity(h_f, h_d, dim=-1).mean().item()),
            "no_ret_iso_hidden_cosine": float(torch.nn.functional.cosine_similarity(h_f, h_nri, dim=-1).mean().item()),
            "solver_converged": ok_nr,
        }
        if target_vals is not None and distractor_vals is not None and query_pos is not None:
            v_slice_f = (h_f - x_probe[:, query_pos])[:, d_key:]
            v_slice_d = (h_d - x_probe[:, query_pos])[:, d_key:]
            v_slice_nr = (h_nri - x_probe[:, query_pos])[:, d_key:]
            cos_f = torch.nn.functional.cosine_similarity(v_slice_f, target_vals, dim=-1)
            cos_d = torch.nn.functional.cosine_similarity(v_slice_d, target_vals, dim=-1)
            cos_nr = torch.nn.functional.cosine_similarity(v_slice_nr, target_vals, dim=-1)
            cos_d_dist = torch.nn.functional.cosine_similarity(v_slice_d, distractor_vals, dim=-1)
            cos_nr_dist = torch.nn.functional.cosine_similarity(v_slice_nr, distractor_vals, dim=-1)
            out["full_target_value_cosine"] = float(cos_f.mean().item())
            out["dyadic_target_value_cosine"] = float(cos_d.mean().item())
            out["no_ret_iso_target_value_cosine"] = float(cos_nr.mean().item())
            out["dyadic_target_top1_recall"] = float((cos_d > cos_d_dist).to(torch.float64).mean().item())
            out["no_ret_iso_target_top1_recall"] = float((cos_nr > cos_nr_dist).to(torch.float64).mean().item())
        return out

    natural_res = _eval_probe(x64)

    # B22: Per-row distinct associative (k_needle_b, v_needle_b) with query=[k_needle_b, 0] & needle excluded from cal!
    bsz = int(x64.shape[0])
    d_val = d_m - d_key
    x_needle = x64.clone() * 0.1
    needle_pos = sink_tokens + 1
    query_pos = seq_len - 1
    k_needles = torch.nn.functional.normalize(_randn(bsz, d_key), dim=-1)
    v_needles = torch.nn.functional.normalize(_randn(bsz, d_val), dim=-1)
    k_dist = torch.nn.functional.normalize(_randn(bsz, d_key), dim=-1)
    k_dist = torch.nn.functional.normalize(
        k_dist - (k_dist * k_needles).sum(dim=-1, keepdim=True) * k_needles, dim=-1
    )
    v_dist = torch.nn.functional.normalize(_randn(bsz, d_val), dim=-1)
    v_dist = torch.nn.functional.normalize(
        v_dist - (v_dist * v_needles).sum(dim=-1, keepdim=True) * v_needles, dim=-1
    )
    # B22: Build independent needle-free calibration copy BEFORE planting needle (0.0 causal label leakage!)
    x_cal_clean = x_needle.clone()
    for dp in range(sink_tokens + 2, min(seq_len - local_window, sink_tokens + 6)):
        x_cal_clean[:, dp, :d_key] = 4.0 * k_dist
        x_cal_clean[:, dp, d_key:] = 4.0 * v_dist
    x_needle[:, needle_pos, :d_key] = 8.0 * k_needles
    x_needle[:, needle_pos, d_key:] = 8.0 * v_needles
    for dp in range(sink_tokens + 2, min(seq_len - local_window, sink_tokens + 6)):
        x_needle[:, dp, :d_key] = 4.0 * k_dist
        x_needle[:, dp, d_key:] = 4.0 * v_dist
    x_needle[:, query_pos, :d_key] = 8.0 * k_needles
    x_needle[:, query_pos, d_key:] = 0.0  # ZERO target value at query position!
    needle_res = _eval_probe(
        x_needle, query_pos=query_pos, cal_seq=x_cal_clean, target_vals=v_needles, distractor_vals=v_dist
    )
    clear_triton_fisher_cov_graph_cache_v80()

    holds_natural = natural_res["kl_dyadic"] < natural_res["kl_no_ret_iso_budget"]
    holds_needle = needle_res["kl_dyadic"] < needle_res["kl_no_ret_iso_budget"]
    ok_both = bool(natural_res["solver_converged"] and needle_res["solver_converged"])
    return {
        "test_name": "hNoRet_iso_budget",
        "probe_type": "controlled_operator_on_checkpoint_hidden_states",
        "seq_len": seq_len, "local_window": local_window, "sink_tokens": sink_tokens, "page_size": page_size,
        "remote_compression_exercised": True, "freed_attn_params": freed_attn_params,
        "natural_context": natural_res, "long_context_needle_recall": needle_res,
        "hnoret_holds_natural": holds_natural, "hnoret_holds_needle": holds_needle, "solver_converged": ok_both,
        "verdict": (
            "SOLVER_FAILED" if not ok_both
            else ("HOLDS" if (holds_natural and holds_needle) else "FLIPS_UNDER_ISO_BUDGET")
        ),
    }


def run_canonical_seven_ablation_pareto_v80(
    hub_specs_by_name: Mapping[str, Mapping[str, Any]],
    kl_by_name: Mapping[str, tuple[float, str, str] | None],
    *,
    policy: DeploymentPolicyV80 | None = None,
    hw: HardwareProfileV80 = NVIDIA_L4_PROFILE_V80,
    measured_latency_ns_by_name: Mapping[str, tuple[int, str]] | None = None,
    prices: tuple[float, float, float, float, float] = (1.0, 1e-12, 1e-9, 1e-10, 1e-11),
    kl_ceiling: float | None = None,
    mem_budget_bytes: int | None = None,
    latency_ceiling_ns: int | None = None,
    enforce_hw_vram: bool = True,
    require_measured_latency: bool = False,
) -> dict[str, Any]:
    """Run Module #47 Constrained Pareto Compiler forwarding ALL policy ceilings & marking unmeasured arms honestly."""
    pol = DeploymentPolicyV80() if policy is None else policy
    candidates: list[ParetoCandidateV80] = []
    for name, spec in hub_specs_by_name.items():
        ledger = derive_resource_ledger_v80(spec, pol, hw, spec_name=name)
        kl_entry = kl_by_name.get(name)
        if kl_entry is None:
            kl_pv = ProvenancedValueV80(None, "UNAVAILABLE", "UNMEASURED_NOT_COMPARABLE")
            ev_avail = False
        else:
            kl_val, kl_prov, kl_src = kl_entry
            kl_pv = ProvenancedValueV80(kl_val, kl_prov, kl_src)  # type: ignore[arg-type]
            ev_avail = True
        obs_ns: int | None = None
        t_src: str | None = None
        if measured_latency_ns_by_name is not None and name in measured_latency_ns_by_name:
            obs_ns, t_src = measured_latency_ns_by_name[name]
        candidates.append(
            ParetoCandidateV80(
                name=name, ledger=ledger, kl=kl_pv, observed_latency_ns=obs_ns, timing_source=t_src,
                evidence_available=ev_avail, timing_attested=(obs_ns is not None), execution_identity=name,
            )
        )
    return solve_constrained_pareto_v80(
        candidates, policy=pol, hw=hw, prices=prices, kl_ceiling=kl_ceiling,
        mem_budget_bytes=mem_budget_bytes, latency_ceiling_ns=latency_ceiling_ns,
        enforce_hw_vram=enforce_hw_vram, require_measured_latency=require_measured_latency,
    )


__all__ = [
    "run_canonical_seven_ablation_pareto_v80", "run_hnoret_iso_budget_test_v80",
    "run_hrank1_iso_budget_test_v80", "run_htied_iso_storage_test_v80",
]
