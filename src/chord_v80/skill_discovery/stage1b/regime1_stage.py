# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1B Regime 1: Genuine tangent-regime rank-8 source LoRA L, per-site transport & dose-matched nulls."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.triton_eigh import clear_eigh_graph_cache
from chord_v80.skill_discovery.byte_align import align_packed_histories_v80, extract_token_raw_bytes_v80
from chord_v80.skill_discovery.config import DEFAULT_NULL_SEEDS_V80
from chord_v80.skill_discovery.hf_hooks import (
    capture_layer_site_io_v80,
    extract_hf_backbone_hidden_v80,
    forward_with_residual_injections_v80,
)
from chord_v80.skill_discovery.live_helpers import (
    build_flat_alignment_indices_v80,
    eval_completion_nll_per_byte_v80,
    gather_verified_byte_aligned_rows_tensor_v80,
    pack_completion_masked_ids_v80,
    task_to_prompt_completion_v80,
)
from chord_v80.skill_discovery.recomputing_losses import chunked_completion_ce_loss_v80
from chord_v80.skill_discovery.stage1b.config import Stage1BConfigV80
from chord_v80.skill_discovery.stage1b.evaluation import evaluate_source_lora_eligibility_v80
from chord_v80.skill_discovery.stage1b.full_input_adapter import (
    attach_full_input_lora_v80,
    detach_full_input_lora_v80,
    resolve_stage1b_layer_indices_v80,
)
from chord_v80.skill_discovery.stage1b.local_transport import (
    build_dose_matched_transport_and_nulls_v80,
    clear_chol_panel_graph_cache_v80,
    fit_per_site_alignments_v80,
    fit_sample_normalized_transport_v80,
    verify_source_identity_and_refit_v80,
)
from chord_v80.skill_discovery.stage1b.panels import (
    make_balanced_stage1b_batches_v80,
    pack_complete_code_buckets_v80,
)
from chord_v80.skill_discovery.stage1b.tangent_observatory import (
    measure_fisher_tangent_and_barrier_v80,
    measure_signed_logprob_agreement_v80,
)
from chord_v80.skill_discovery.stage1b.tiled_token_kd import tiled_token_kd_loss_v80
from chord_v80.skill_discovery.stage1b.train_engine import train_stage1b_adapter_v80
from chord_v80.skill_discovery.synthetic_models import discover_decoder_projections_v80
from chord_v80.skill_discovery.vocab_graph_cache import (
    clear_vocab_cuda_graph_cache_v80,
    is_fake_mode_active_v80,
)


def _flush_r1_cuda_cache_v80() -> None:
    """Release cached eigh/Cholesky/vocab CUDA graphs & transient FP64 slabs (no-op in FakeTensorMode)."""
    if is_fake_mode_active_v80():
        return
    clear_eigh_graph_cache()
    clear_chol_panel_graph_cache_v80()
    clear_vocab_cuda_graph_cache_v80()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _capture_ffn_io_v80(
    model: nn.Module, pk: Mapping[str, Any], layers: Sequence[int]
) -> dict[tuple[int, str], dict[str, Tensor]]:
    """Capture and retain only FFN site tensors, freeing unused mixer activations immediately."""
    cap = capture_layer_site_io_v80(model, pk["input_ids"], layers, attention_mask=pk["attention_mask"])[1]
    return {k: v for k, v in cap.items() if k[1] == "ffn"}


def _as_bool_v80(val: Any) -> bool:
    return bool(val.all().item()) if isinstance(val, Tensor) else bool(val)


def _as_float_v80(val: Any) -> float:
    return float(val.item()) if isinstance(val, Tensor) else float(val)


def _obs_all_finite_v80(obs: Mapping[str, Any]) -> bool:
    return all(
        math.isfinite(_as_float_v80(v))
        for sp_d in obs.values()
        for v in sp_d.values()
        if not (isinstance(v, bool) or (isinstance(v, Tensor) and v.dtype == torch.bool))
    )


@torch.no_grad()
def _per_example_nll_v80(
    model: nn.Module,
    pk: Mapping[str, Any],
    lm_w: Tensor,
    lm_b: Tensor | None,
    vocab_tile_size: int,
) -> Tensor:
    ids = pk["input_ids"]
    att = pk["attention_mask"]
    msk = pk["completion_mask"]
    h = extract_hf_backbone_hidden_v80(model, ids, attention_mask=att)
    vals: list[Tensor] = []
    for i in range(int(ids.shape[0])):
        nll_i = chunked_completion_ce_loss_v80(
            h[i, :-1, :], ids[i, 1:], msk[i, 1:], lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_tile_size
        )
        vals.append(nll_i.detach().to(torch.float64))
    return torch.stack(vals, dim=0)


def run_regime1_tangent_stage_v80(
    *,
    mod_r: nn.Module,
    tok_r: Any,
    r_lm_w: Tensor,
    r_lm_b: Tensor | None,
    raw_bytes_r: Sequence[bytes | None] | Mapping[int, bytes | None],
    r_sites: Sequence[tuple[int, str]],
    sp: Mapping[str, Any],
    prose_sel_pk: Mapping[str, Any],
    diag_pk: Mapping[str, Any],
    prose_tr_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    syn_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
    loader: Callable[..., tuple[nn.Module, Any]],
    base_hf: str,
    base_rev: str,
    dev: torch.device,
    load_dt: torch.dtype,
    cfg: Stage1BConfigV80,
    eval_bsz: int,
    g_all_p: int,
    run_exploratory_alignments: bool,
    eval_tasks_fn: Callable[..., tuple[list[bool], list[bool], list[str], list[dict[str, Any]]]],
    build_prose_fn: Callable[..., list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]]],
    sel_eval_r_fn: Callable[[int], dict[str, Any]],
    eval_and_record_arm_fn: Callable[[str, int, int], dict[str, Any]],
    arm_diag: dict[str, dict[str, Any]],
    arm_gates: dict[str, dict[str, Any]],
    arm_passes: dict[str, int],
    poll_stop_fn: Callable[[int], None],
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None,
) -> dict[str, Any]:
    """Execute Regime 1: source rank-8 LoRA L -> source identity/refit -> per-site transport -> T/N/W/J."""
    mod_b, tok_b = loader(base_hf, device=dev, dtype=load_dt, revision=base_rev)
    mod_b.eval()
    b_info = discover_decoder_projections_v80(mod_b)
    b_lm_w, b_lm_b = b_info["lm_head"].weight, getattr(b_info["lm_head"], "bias", None)
    raw_bytes_b = extract_token_raw_bytes_v80(tok_b, int(b_lm_w.shape[0]))
    b_layer_idxs = resolve_stage1b_layer_indices_v80(mod_b, cfg.source_ffn_layers)
    r_layer_idxs = [li for li, _ in r_sites]
    n_pairs = min(len(b_layer_idxs), len(r_layer_idxs))
    layer_pairs = [(b_layer_idxs[i], r_layer_idxs[i]) for i in range(n_pairs)]
    b_sites = [(sl, "ffn") for sl, _ in layer_pairs]

    b_scr_p, _, _, _ = eval_tasks_fn(
        mod_b, tok_b, sp["donor_screen_val"], max_new_tokens=cfg.max_new_tokens,
        vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
    )
    b_scr_pk = pack_complete_code_buckets_v80(
        [task_to_prompt_completion_v80(t) for t in sp["donor_screen_val"]], tok_b, device=dev,
        max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
        append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_b,
    )
    b_psel_pk = pack_complete_code_buckets_v80(
        [("", s) for s in sp["prose_sel"]], tok_b, device=dev,
        max_prompt_tokens=8, max_completion_tokens=128, append_eos=False, bucket_step=16, raw_bytes_map=raw_bytes_b,
    )
    b_diag_sign_pk = pack_complete_code_buckets_v80(
        [task_to_prompt_completion_v80(t) for t in sp["internal_val_diag"][: min(16, len(sp["internal_val_diag"]))]],
        tok_b, device=dev, max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
        append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_b,
    )
    with torch.no_grad():
        b_scr_base = eval_completion_nll_per_byte_v80(mod_b, b_scr_pk, b_lm_w, b_lm_b, chunk_size=cfg.vocab_tile_size)
        b_psel_base = eval_completion_nll_per_byte_v80(mod_b, b_psel_pk, b_lm_w, b_lm_b, chunk_size=cfg.vocab_tile_size)
        b_psel_h = b_psel_base["hidden_seq"]
        b_psel_ref_h = b_psel_h[:, :-1, :].reshape(-1, int(b_psel_h.shape[-1])).detach()
        b_diag_nll_base = _per_example_nll_v80(mod_b, b_diag_sign_pk, b_lm_w, b_lm_b, cfg.vocab_tile_size)
        b_cal_pk = pack_completion_masked_ids_v80(
            [task_to_prompt_completion_v80(t) for t in sp["recip_cal"][: min(32, len(sp["recip_cal"]))]],
            tok_b, max_len=128, device=dev, raw_bytes_map=raw_bytes_b,
        )
        diag_sub = sp["internal_val_diag"][: min(24, len(sp["internal_val_diag"]))]
        b_diag_pk = pack_completion_masked_ids_v80(
            [task_to_prompt_completion_v80(t) for t in diag_sub],
            tok_b, max_len=128, device=dev, raw_bytes_map=raw_bytes_b,
        )
        src_l_list = [sl for sl, _ in layer_pairs]
        cap_b_cal = _capture_ffn_io_v80(mod_b, b_cal_pk, src_l_list)
        cap_b_diag = _capture_ffn_io_v80(mod_b, b_diag_pk, src_l_list)
        b_ptrain_pk = pack_complete_code_buckets_v80(
            [("", s) for s in sp["prose_train"][: min(16, len(sp["prose_train"]))]], tok_b, device=dev,
            max_prompt_tokens=8, max_completion_tokens=128, append_eos=False, bucket_step=16, raw_bytes_map=raw_bytes_b,
        )
        cap_b_prose = _capture_ffn_io_v80(mod_b, b_ptrain_pk, src_l_list)

    src_batches, src_st = make_balanced_stage1b_batches_v80(
        [task_to_prompt_completion_v80(t) for t in sp["source_train"]], tok_b,
        batch_size=cfg.source_batch_size, device=dev, seed=cfg.seed + 11,
        max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
        max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_b,
    )
    r1_train_trunc_events = int(src_st["truncation_events"])
    b_prose_batches = build_prose_fn(
        mod_b, tok_b, sp["prose_train"][: min(32, len(sp["prose_train"]))],
        batch_size=cfg.prose_docs_per_step, lm_w=b_lm_w, lm_b=b_lm_b, vocab_tile_size=cfg.vocab_tile_size, device=dev,
    )
    ads_l, rb_l = attach_full_input_lora_v80(
        mod_b, b_sites, rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + 13
    )
    source_identity_ok = True
    try:
        def _fwd_b(inp: Tensor, att: Tensor | None = None) -> Tensor:
            return extract_hf_backbone_hidden_v80(mod_b, inp, attention_mask=att)

        train_stage1b_adapter_v80(
            _fwd_b,
            ads_l, b_lm_w, prose_batches=b_prose_batches, n_steps=cfg.source_n_train_steps,
            eval_checkpoints=(0, cfg.source_n_train_steps), peak_lr=cfg.source_lr, min_lr=cfg.min_lr,
            warmup_steps=cfg.source_warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective="native_ce",
            code_batches=src_batches, syntax_anchor_weight=0.0, lm_bias=b_lm_b,
            row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
            owner_model=mod_b, poll_stop_fn=poll_stop_fn,
        )
        l_scr_p, _, _, _ = eval_tasks_fn(
            mod_b, tok_b, sp["donor_screen_val"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        _, _, _, l_ver_recs = eval_tasks_fn(
            mod_b, tok_b, sp["recip_cal"], max_new_tokens=cfg.max_new_tokens,
            vocab_tile_size=cfg.vocab_tile_size, device=dev, batch_size=eval_bsz, sandbox_eval_fn=sandbox_eval_fn,
        )
        with torch.no_grad():
            l_scr_m = eval_completion_nll_per_byte_v80(mod_b, b_scr_pk, b_lm_w, b_lm_b, chunk_size=cfg.vocab_tile_size)
            l_psel_m = eval_completion_nll_per_byte_v80(
                mod_b, b_psel_pk, b_lm_w, b_lm_b, chunk_size=cfg.vocab_tile_size
            )
            l_diag_nll = _per_example_nll_v80(mod_b, b_diag_sign_pk, b_lm_w, b_lm_b, cfg.vocab_tile_size)
            s_donor_vec = b_diag_nll_base - l_diag_nll  # positive = donor log-prob improved!
            l_prose_kl = float(
                tiled_token_kd_loss_v80(
                    l_psel_m["hidden_seq"][:, :-1, :].reshape(-1, int(l_psel_m["hidden_seq"].shape[-1])),
                    b_psel_ref_h,
                    b_lm_w, b_lm_w, b_student=b_lm_b, b_teacher=b_lm_b,
                    row_mask=b_psel_pk["completion_mask"][:, 1:].reshape(-1), objective="fwd_kl",
                    row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                ).item()
            )
        spec_l = [ad.spectral_metrics_f64() for ad in ads_l.values()]
        max_rel_d = max(float(m["rel_displacement"].item()) for m in spec_l)
        max_eff_r = max(float(m["effective_rank"].item()) for m in spec_l)

        def _eval_src_tan() -> tuple[Tensor, Tensor]:
            em = eval_completion_nll_per_byte_v80(mod_b, b_scr_pk, b_lm_w, b_lm_b, chunk_size=cfg.vocab_tile_size)
            return em["hidden_seq"][:, :-1, :].contiguous(), em["nll_per_token_tensor"]

        src_tan = measure_fisher_tangent_and_barrier_v80(
            _eval_src_tan, list(ads_l.values()), b_lm_w, lm_bias=b_lm_b, alphas=cfg.tangent_alphas,
            row_mask=b_scr_pk["completion_mask"][:, 1:].reshape(-1), row_tile_size=cfg.row_tile_size,
            vocab_tile_size=cfg.vocab_tile_size, max_deriv_disagree=cfg.source_max_deriv_disagree,
        )
        src_elig = evaluate_source_lora_eligibility_v80(
            max_rel_disp=max_rel_d, max_eff_rank=max_eff_r,
            source_barrier=src_tan["interpolation_barrier"], max_tangent_err=src_tan["max_tangent_error_fisher"],
            deriv_rel_disagreement=src_tan["deriv_rel_disagreement"], deriv_unresolved=src_tan["unresolved"],
            base_outcomes=b_scr_p, lora_outcomes=l_scr_p,
            base_code_nll_per_byte=b_scr_base["nll_per_byte"], lora_code_nll_per_byte=l_scr_m["nll_per_byte"],
            source_prose_kl_sel=l_prose_kl, cfg=cfg,
        )
        d_b_cal: dict[int, Tensor] = {}
        d_b_diag: dict[int, Tensor] = {}
        id_checks: dict[str, Any] = {}
        for sl, _ in layer_pairs:
            a_s, b_s = ads_l[(sl, "ffn")].active_factors_f64()
            xb_c = cap_b_cal[(sl, "ffn")].pop("x").to(torch.float64)
            xb_d = cap_b_diag[(sl, "ffn")].pop("x").to(torch.float64)
            xp_b = cap_b_prose.pop((sl, "ffn"))["x"].reshape(-1, int(xb_c.shape[-1])).to(torch.float64)
            d_b_cal[sl] = (xb_c @ a_s) @ b_s.transpose(0, 1)
            d_b_diag[sl] = (xb_d @ a_s) @ b_s.transpose(0, 1)
            idc = verify_source_identity_and_refit_v80(
                xb_c.reshape(-1, int(xb_c.shape[-1])),
                xp_b,
                a_s, b_s, x_src_diag=xb_d.reshape(-1, int(xb_d.shape[-1])),
                rank=cfg.rank, exact_gram_dim_limit=cfg.effective_gram_dim_limit(),
            )
            id_err_f = _as_float_v80(idc["identity_max_err"])
            ref_er_f = _as_float_v80(idc["refit_e_rank"])
            ref_rel_f = _as_float_v80(idc.get("refit_rel_err", 0.0))
            ref_ok_b = _as_bool_v80(idc["refit_ok"]) and math.isfinite(ref_er_f) and math.isfinite(ref_rel_f)
            source_identity_ok = (
                source_identity_ok and _as_bool_v80(idc["identity_ok"]) and ref_ok_b and math.isfinite(id_err_f)
            )
            id_checks[str(sl)] = {"identity_max_err": id_err_f, "refit_e_rank": ref_er_f, "refit_ok": ref_ok_b}
            del xb_c, xb_d, xp_b, idc
            _flush_r1_cuda_cache_v80()
    finally:
        detach_full_input_lora_v80(rb_l)
        ads_l.clear()
        rb_l.clear()
    mod_b = None  # type: ignore[assignment]
    b_info = None  # type: ignore[assignment]
    b_lm_w = None  # type: ignore[assignment]
    b_lm_b = None
    _flush_r1_cuda_cache_v80()

    # Recipient per-site alignment, direct mapped injection & sample-normalized transport
    r_cal_pk = pack_completion_masked_ids_v80(
        [task_to_prompt_completion_v80(t) for t in sp["recip_cal"][: min(32, len(sp["recip_cal"]))]],
        tok_r, max_len=128, device=dev, raw_bytes_map=raw_bytes_r,
    )
    r_diag_pk = pack_completion_masked_ids_v80(
        [task_to_prompt_completion_v80(t) for t in diag_sub],
        tok_r, max_len=128, device=dev, raw_bytes_map=raw_bytes_r,
    )
    r_diag_sign_pk = pack_complete_code_buckets_v80(
        [task_to_prompt_completion_v80(t) for t in sp["internal_val_diag"][: min(16, len(sp["internal_val_diag"]))]],
        tok_r, device=dev, max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
        append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_r,
    )
    rec_l_list = [rl for _, rl in layer_pairs]
    with torch.no_grad():
        r_diag_nll_base = _per_example_nll_v80(mod_r, r_diag_sign_pk, r_lm_w, r_lm_b, cfg.vocab_tile_size)
        cap_r_cal = _capture_ffn_io_v80(mod_r, r_cal_pk, rec_l_list)
        cap_r_diag = _capture_ffn_io_v80(mod_r, r_diag_pk, rec_l_list)
        r_ptrain_pk = pack_complete_code_buckets_v80(
            [("", s) for s in sp["prose_train"][: min(16, len(sp["prose_train"]))]], tok_r, device=dev,
            max_prompt_tokens=8, max_completion_tokens=128, append_eos=False, bucket_step=16, raw_bytes_map=raw_bytes_r,
        )
        cap_r_prose = _capture_ffn_io_v80(mod_r, r_ptrain_pk, rec_l_list)

    cal_s_i, cal_r_i = build_flat_alignment_indices_v80(
        align_packed_histories_v80(b_cal_pk["prefix_bytes"], r_cal_pk["prefix_bytes"]),
        b_src=int(b_cal_pk["input_ids"].shape[0]), t_src=int(b_cal_pk["input_ids"].shape[1]),
        b_rec=int(r_cal_pk["input_ids"].shape[0]), t_rec=int(r_cal_pk["input_ids"].shape[1]), device=dev,
    )
    diag_s_i, diag_r_i = build_flat_alignment_indices_v80(
        align_packed_histories_v80(b_diag_pk["prefix_bytes"], r_diag_pk["prefix_bytes"]),
        b_src=int(b_diag_pk["input_ids"].shape[0]), t_src=int(b_diag_pk["input_ids"].shape[1]),
        b_rec=int(r_diag_pk["input_ids"].shape[0]), t_rec=int(r_diag_pk["input_ids"].shape[1]), device=dev,
    )
    hb_c_m, hr_c_m, hb_d_m, hr_d_m = {}, {}, {}, {}
    for sl, rl in layer_pairs:
        hb_c_m[sl], hr_c_m[rl] = gather_verified_byte_aligned_rows_tensor_v80(
            cap_b_cal.pop((sl, "ffn"))["y"], cap_r_cal[(rl, "ffn")]["y"], cal_s_i, cal_r_i
        )
        hb_d_m[sl], hr_d_m[rl] = gather_verified_byte_aligned_rows_tensor_v80(
            cap_b_diag.pop((sl, "ffn"))["y"], cap_r_diag[(rl, "ffn")]["y"], diag_s_i, diag_r_i
        )

    site_al = fit_per_site_alignments_v80(
        hb_c_m, hr_c_m, hb_d_m, hr_d_m, layer_pairs, include_exploratory=run_exploratory_alignments
    )
    all_align_ok = all(_as_bool_v80(v.get("ok", False)) for v in site_al.values())
    _flush_r1_cuda_cache_v80()

    # Direct mapped recipient injection diagnostic at top matched site (Astra §5.5)
    top_sl, top_rl = layer_pairs[-1]
    q_top = site_al[(top_sl, top_rl)]["q_mat"]
    n_df = int(r_diag_pk["input_ids"].shape[0]) * int(r_diag_pk["input_ids"].shape[1])
    y_inj_f = torch.zeros((n_df, int(q_top.shape[1])), dtype=torch.float64, device=dev)
    d_top_al = d_b_diag[top_sl].reshape(-1, int(d_b_diag[top_sl].shape[-1])).index_select(0, diag_s_i)
    y_inj_f.index_copy_(0, diag_r_i, d_top_al @ q_top)
    y_inj_3d = y_inj_f.view(int(r_diag_pk["input_ids"].shape[0]), int(r_diag_pk["input_ids"].shape[1]), -1)
    with torch.no_grad():
        diag_r_base_nll = float(
            eval_completion_nll_per_byte_v80(
                mod_r, r_diag_pk, r_lm_w, r_lm_b, chunk_size=cfg.vocab_tile_size
            )["nll_per_token"]
        )
        h_inj = forward_with_residual_injections_v80(
            mod_r, r_diag_pk["input_ids"], {(top_rl, "ffn"): y_inj_3d}, attention_mask=r_diag_pk["attention_mask"]
        )
        inj_nll = float(
            chunked_completion_ce_loss_v80(
                h_inj[:, :-1, :].reshape(-1, int(h_inj.shape[-1])),
                r_diag_pk["input_ids"][:, 1:].reshape(-1), r_diag_pk["completion_mask"][:, 1:].reshape(-1),
                r_lm_w, lm_bias=r_lm_b, vocab_chunk_size=cfg.vocab_tile_size,
            ).item()
        )
    direct_inj_gain = diag_r_base_nll - inj_nll

    site_fits: dict[tuple[int, str], dict[str, Any]] = {}
    site_x_cal: dict[tuple[int, str], Tensor] = {}
    site_y_base: dict[tuple[int, str], Tensor] = {}
    for sl, rl in layer_pairs:
        q_l = site_al[(sl, rl)]["q_mat"]
        db_al, xr_al = gather_verified_byte_aligned_rows_tensor_v80(
            d_b_cal[sl], cap_r_cal[(rl, "ffn")].pop("x"), cal_s_i, cal_r_i
        )
        db_dal, xr_dal = gather_verified_byte_aligned_rows_tensor_v80(
            d_b_diag[sl], cap_r_diag.pop((rl, "ffn"))["x"], diag_s_i, diag_r_i
        )
        xp_r = cap_r_prose.pop((rl, "ffn"))["x"].reshape(-1, int(xr_al.shape[-1]))
        fit_l = fit_sample_normalized_transport_v80(
            xr_al, db_al.to(torch.float64) @ q_l, xp_r,
            x_code_diag=xr_dal, y_code_diag=db_dal.to(torch.float64) @ q_l,
            rank=cfg.rank, lambda_prose=cfg.ridge_lambda_prose, rho=cfg.ridge_rho,
            exact_gram_dim_limit=cfg.effective_gram_dim_limit(),
        )
        site_fits[(rl, "ffn")] = fit_l
        site_x_cal[(rl, "ffn")] = xr_al
        site_y_base[(rl, "ffn")] = hr_c_m[rl]
        del db_al, db_dal, xr_dal, xp_r
        _flush_r1_cuda_cache_v80()

    all_fits_ok = all(_as_bool_v80(f.get("ok", False)) for f in site_fits.values())
    raw_eranks = [_as_float_v80(f["obstructions"]["cal_full"]["e_rank"]) for f in site_fits.values()]
    raw_eaccs = [_as_float_v80(f["obstructions"]["heldout_full"]["e_access"]) for f in site_fits.values()]
    obs_valid = all_fits_ok and all(_obs_all_finite_v80(f["obstructions"]) for f in site_fits.values())
    admission_ok = bool(source_identity_ok) and all_align_ok and obs_valid
    selected_dose: float | None = None
    admissible_dose_found = False
    best_bundle: dict[str, Any] | None = None
    for cand_d in (cfg.dose_grid if admission_ok else ()):
        bnd = build_dose_matched_transport_and_nulls_v80(
            site_fits, site_y_base, site_x_cal, target_dose=float(cand_d),
            null_seeds=DEFAULT_NULL_SEEDS_V80, seed=cfg.seed, rms_tol=cfg.null_rms_tol,
        )
        if not bool(bnd["ok"]):
            continue
        ads_d, rb_d = attach_full_input_lora_v80(
            mod_r, list(bnd["t_factors"].keys()), rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad,
            seed=cfg.seed, init_factors=bnd["t_factors"],
        )
        try:
            if sel_eval_r_fn(0)["feasible"]:
                admissible_dose_found = True
                selected_dose = float(cand_d)
                best_bundle = bnd
        finally:
            detach_full_input_lora_v80(rb_d)

    sign_agree: dict[str, Tensor] | None = None
    rec_tan: dict[str, Any] | None = None
    if admissible_dose_found and best_bundle is not None:
        ads_t, rb_t = attach_full_input_lora_v80(
            mod_r, list(best_bundle["t_factors"].keys()), rank=cfg.rank,
            tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed, init_factors=best_bundle["t_factors"],
        )
        try:
            eval_and_record_arm_fn("T", g_all_p, g_all_p)
            with torch.no_grad():
                r_diag_nll_t = _per_example_nll_v80(mod_r, r_diag_sign_pk, r_lm_w, r_lm_b, cfg.vocab_tile_size)
            sign_agree = measure_signed_logprob_agreement_v80(s_donor_vec, r_diag_nll_base - r_diag_nll_t)

            def _eval_rec_tan() -> tuple[Tensor, Tensor]:
                em = eval_completion_nll_per_byte_v80(mod_r, diag_pk, r_lm_w, r_lm_b, chunk_size=cfg.vocab_tile_size)
                return em["hidden_seq"][:, :-1, :].contiguous(), em["nll_per_token_tensor"]

            rec_tan = measure_fisher_tangent_and_barrier_v80(
                _eval_rec_tan, list(ads_t.values()), r_lm_w, lm_bias=r_lm_b, alphas=cfg.tangent_alphas,
                row_mask=diag_pk["completion_mask"][:, 1:].reshape(-1),
                row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
            )
        finally:
            detach_full_input_lora_v80(rb_t)

        best_n_p = -1
        for s_off in DEFAULT_NULL_SEEDS_V80:
            ads_n, rb_n = attach_full_input_lora_v80(
                mod_r, list(best_bundle["null_factors_by_seed"][s_off].keys()),
                rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + s_off,
                init_factors=best_bundle["null_factors_by_seed"][s_off],
            )
            try:
                res_n = eval_and_record_arm_fn(f"N_s{s_off}", g_all_p, g_all_p)
                if res_n["diag"]["cand_passed"] > best_n_p:
                    best_n_p = int(res_n["diag"]["cand_passed"])
                    arm_diag["N"], arm_gates["N"], arm_passes["N"] = res_n["diag"], res_n["gate"], best_n_p
            finally:
                detach_full_input_lora_v80(rb_n)

    if l_ver_recs:
        gl_b, gl_st = make_balanced_stage1b_batches_v80(
            [task_to_prompt_completion_v80(r["ref_task"]) for r in l_ver_recs], tok_r,
            batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 21,
            max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
            max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
        )
        cl_b, cl_st = make_balanced_stage1b_batches_v80(
            [(r["prompt_header"], r["body"]) for r in l_ver_recs], tok_r,
            batch_size=cfg.code_tasks_per_step, device=dev, seed=cfg.seed + 21,
            max_prompt_tokens=cfg.max_prompt_tokens, max_completion_tokens=cfg.max_new_tokens,
            max_scored_positions=cfg.max_scored_train_pos, raw_bytes_map=raw_bytes_r,
        )
        r1_train_trunc_events += int(gl_st["truncation_events"]) + int(cl_st["truncation_events"])

        def _fwd_r(inp: Tensor, att: Tensor | None = None) -> Tensor:
            return extract_hf_backbone_hidden_v80(mod_r, inp, attention_mask=att)

        r_site_keys = list(site_fits.keys())
        arm_specs: list[tuple[str, Any, Any]] = [("G_L", gl_b, None), ("C_L", cl_b, None)]
        if admissible_dose_found and best_bundle is not None:
            arm_specs.append(("W", cl_b, best_bundle["t_factors"]))
        for arm_t, batches_t, init_f in arm_specs:
            ads_x, rb_x = attach_full_input_lora_v80(
                mod_r, r_site_keys,
                rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + 23, init_factors=init_f,
            )
            try:
                train_stage1b_adapter_v80(
                    _fwd_r, ads_x, r_lm_w, prose_batches=prose_tr_batches, n_steps=cfg.n_train_steps,
                    eval_checkpoints=cfg.eval_checkpoints, peak_lr=cfg.learning_rate, min_lr=cfg.min_lr,
                    warmup_steps=cfg.warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective="native_ce",
                    code_batches=batches_t, syntax_anchor_batches=syn_batches,
                    syntax_anchor_weight=cfg.syntax_anchor_weight, lm_bias=r_lm_b,
                    row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                    owner_model=mod_r, selection_eval_fn=sel_eval_r_fn, poll_stop_fn=poll_stop_fn,
                )
                g_m = arm_passes.get("R") if arm_t == "G_L" else arm_passes.get("G_L")
                eval_and_record_arm_fn(arm_t, g_all_p, g_m)
            finally:
                detach_full_input_lora_v80(rb_x)
        if admissible_dose_found and best_bundle is not None:
            best_j_p = -1
            for s_off in DEFAULT_NULL_SEEDS_V80:
                ads_j, rb_j = attach_full_input_lora_v80(
                    mod_r, list(best_bundle["null_factors_by_seed"][s_off].keys()),
                    rank=cfg.rank, tc_rank_pad=cfg.tc_rank_pad, seed=cfg.seed + s_off,
                    init_factors=best_bundle["null_factors_by_seed"][s_off],
                )
                try:
                    train_stage1b_adapter_v80(
                        _fwd_r, ads_j, r_lm_w, prose_batches=prose_tr_batches, n_steps=cfg.n_train_steps,
                        eval_checkpoints=cfg.eval_checkpoints, peak_lr=cfg.learning_rate, min_lr=cfg.min_lr,
                        warmup_steps=cfg.warmup_steps, grad_clip_norm=cfg.grad_clip_norm, objective="native_ce",
                        code_batches=cl_b, syntax_anchor_batches=syn_batches,
                        syntax_anchor_weight=cfg.syntax_anchor_weight, lm_bias=r_lm_b,
                        row_tile_size=cfg.row_tile_size, vocab_tile_size=cfg.vocab_tile_size,
                        owner_model=mod_r, selection_eval_fn=sel_eval_r_fn, poll_stop_fn=poll_stop_fn,
                    )
                    res_j = eval_and_record_arm_fn(f"J_s{s_off}", g_all_p, arm_passes.get("G_L"))
                    if res_j["diag"]["cand_passed"] > best_j_p:
                        best_j_p = int(res_j["diag"]["cand_passed"])
                        arm_diag["J"], arm_gates["J"], arm_passes["J"] = res_j["diag"], res_j["gate"], best_j_p
                finally:
                    detach_full_input_lora_v80(rb_j)

    n_sf = float(max(1, len(site_fits)))
    mean_erank_cal: float | None = (sum(raw_eranks) / n_sf) if admission_ok else None
    mean_eacc_ho: float | None = (sum(raw_eaccs) / n_sf) if admission_ok else None
    _flush_r1_cuda_cache_v80()
    return {
        "source_stage": {
            "eligibility": src_elig, "source_tangent": src_tan,
            "source_identity_and_refit": id_checks, "n_verified_l_trajectories": len(l_ver_recs),
        },
        "source_identity_ok": bool(source_identity_ok),
        "regime1": {
            "layer_pairs": [list(p) for p in layer_pairs], "selected_dose": selected_dose,
            "admissible_dose_found": bool(admissible_dose_found),
            "per_site_alignment_ok": bool(all_align_ok), "recipient_fits_ok": bool(all_fits_ok),
            "direct_injection_gain": float(direct_inj_gain), "recipient_tangent": rec_tan,
            "signed_logprob_agreement": (
                None if sign_agree is None else {k: float(v.item()) for k, v in sign_agree.items()}
            ),
            "per_site_alignment": {
                f"{k[0]}->{k[1]}": {kk: vv for kk, vv in v.items() if not isinstance(vv, Tensor)}
                for k, v in site_al.items()
            },
            "mean_e_rank_cal_full": mean_erank_cal, "mean_e_access_heldout_full": mean_eacc_ho,
        },
        "observables": {
            "source_max_rel_disp": float(max_rel_d), "source_max_eff_rank": float(max_eff_r),
            "source_barrier": float(src_tan["interpolation_barrier"]),
            "source_tangent_error": float(src_tan["max_tangent_error_fisher"]),
            "recipient_barrier": None if rec_tan is None else float(rec_tan["interpolation_barrier"]),
            "recipient_tangent_error": None if rec_tan is None else float(rec_tan["max_tangent_error_fisher"]),
            "direct_injection_gain": float(direct_inj_gain),
            "regime1_mean_e_rank_cal_full": mean_erank_cal, "regime1_mean_e_access_heldout_full": mean_eacc_ho,
            "signed_logprob_cosine": None if sign_agree is None else float(sign_agree["weighted_cosine"].item()),
            "regime1_train_truncation_events": int(r1_train_trunc_events),
        },
    }
