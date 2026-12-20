# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Diverse disjoint calibration loader, split-disjointness gate (`B06`), and multi-window bank."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.design_d import DesignDRankPParamsV80
from chord_v80.dense_to_hybrid.design_d_cal import (
    ITER2_BETA0_GRID,
    ITER2_DECAY_GRID,
    ITER2_GAMMA_EXTRA_GRID,
    calibrate_design_d_rank_p_group_v80,
)
from chord_v80.dense_to_hybrid.hf_wrapper import (
    IntraLayerSplitHFAttentionWrapperV80,
    _extract_model_final_hidden_v80,
    _remove_compact_mask_hook_v80,
    _resolve_hf_layers_v80,
    _shift_target_mask_to_pred_positions_v80,
    patch_hf_model_dense_to_hybrid_v80,
    unpatch_hf_model_dense_to_hybrid_v80,
)
from chord_v80.dense_to_hybrid.iter2_ledgers import ITER2_CANDIDATE_WINDOWS
from chord_v80.dense_to_hybrid.kl_interactions import (
    compute_signed_pairwise_interaction_matrix_v80,
    streamed_terminal_kl_from_hidden_v80,
)
from chord_v80.dense_to_hybrid.ledgers import DenseToHybridRecipeConfigV80, GroupRoutingSpecV80
from chord_v80.dense_to_hybrid.seq_ridge import _embed_and_pos_emb_v80
from chord_v80.dense_to_hybrid.validators import (
    _validate_bool_strict,
    _validate_int_strict,
    _validate_seed_strict,
)

_BUILTIN_PROSE_TRAIN_DOCS: tuple[str, ...] = (
    (
        "Orbital mechanics governs how spacecraft transfer between elliptical trajectories around planets. "
        "By timing propulsive burns near periapsis, mission planners minimize propellant consumption while "
        "maintaining thermal margins across sunlit and eclipsed segments of each revolution. "
        "Navigation filters fuse star-tracker quaternions with radiometric Doppler measurements to refine "
        "position estimates before mid-course corrections."
    ),
    (
        "Coastal estuaries mix saline tidal currents with freshwater river runoff, creating stratified "
        "habitats that sustain migratory birds, bivalves, and juvenile fish. Seasonal sediment transport "
        "reshapes barrier islands and marshes, buffering inland towns against storm surges while cycling "
        "dissolved nutrients through benthic microbial communities."
    ),
)

_BUILTIN_PROSE_VAL_DOCS: tuple[str, ...] = (
    (
        "Modern compiler backends lower typed intermediate representations through static single assignment "
        "passes before register allocation and instruction scheduling. Loop-invariant code motion, "
        "polyhedral tiling, and vectorization align arithmetic intensity with cache hierarchy bandwidth "
        "without altering observable program semantics."
    ),
    (
        "Historical cartographers surveyed mountain passes using triangulation chains anchored to "
        "astronomical latitude observations and barometric altitude tables. Copperplate engravings "
        "translated field notebooks into contour maps that guided railway engineers and geologists "
        "across alpine watersheds."
    ),
)

_BUILTIN_PROSE_PROT_DOCS: tuple[str, ...] = (
    (
        "Botanical conservatories regulate humidity, spectral irradiance, and soil drainage to cultivate "
        "cloud-forest orchids, ferns, and highland palms beneath glazed iron domes. Archivists catalog "
        "herbarium specimens alongside seed viability logs for long-term alpine flora preservation."
    ),
    (
        "Acoustic luthiers season spruce soundboards and maple ribs in climate-controlled workshops before "
        "tap-tuning bridge plates and bass bars. Fine varnish layers protect the carved grain while allowing "
        "resonant overtones to project evenly across concert halls."
    ),
)


def verify_batch_disjointness_v80(
    splits: dict[str, Tensor],
    *,
    ngram_len: int = 16,
) -> None:
    """Fail-closed verifier proving exact row-hash AND contiguous ``ngram_len``-gram disjointness (`B06`)."""
    k_req = _validate_int_strict(ngram_len, "ngram_len", min_val=4)
    row_hashes: dict[str, set[str]] = {}
    ngrams: dict[str, set[tuple[int, ...]]] = {}
    min_len = min(int(t.size(-1)) for t in splits.values() if t.numel() > 0) if splits else k_req
    k_eff = min(k_req, max(4, min_len))

    for name, tok_t in splits.items():
        if tok_t.ndim != 2:
            raise ValueError(f"Split {name!r} must be 2D [B, T], got shape {tuple(tok_t.shape)}")
        rows = tok_t.detach().cpu().tolist()
        h_set: set[str] = set()
        g_set: set[tuple[int, ...]] = set()
        for row in rows:
            ints = [int(x) for x in row]
            h_set.add(hashlib.sha256(",".join(str(x) for x in ints).encode("ascii")).hexdigest())
            if len(ints) >= k_eff:
                for pos in range(0, len(ints) - k_eff + 1):
                    g_set.add(tuple(ints[pos : pos + k_eff]))
        row_hashes[name] = h_set
        ngrams[name] = g_set

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            if row_hashes[na] & row_hashes[nb]:
                raise ValueError(f"Split disjointness violated (`B06`): identical token sequence in {na!r} and {nb!r}")
            if ngrams[na] & ngrams[nb]:
                raise ValueError(
                    f"Split disjointness violated (`B06`): shared {k_eff}-gram between {na!r} and {nb!r}"
                )


def _encode_to_fixed_len(tokenizer: Any, text: str, seqlen: int, offset: int) -> list[int]:
    toks = list(tokenizer.encode(text, add_special_tokens=False))
    if not toks:
        toks = [1, 2, 3, 4, 5, 6, 7, 8]
    out: list[int] = []
    n = len(toks)
    for i in range(seqlen):
        out.append(int(toks[(offset + i) % n]))
    return out


def build_diverse_disjoint_calibration_batches_v80(
    tokenizer: Any,
    *,
    seqlen_cal: int = 256,
    cal_train_texts: Sequence[str] | None = None,
    cal_val_texts: Sequence[str] | None = None,
    prot_haystack_texts: Sequence[str] | None = None,
    forbidden_eval_ids: Sequence[Tensor] = (),
    seed: int = 20261219,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build strictly disjoint diverse-prose ``cal_train``, ``cal_val``, and retrieval-val batches (`B06`)."""
    seq_i = _validate_int_strict(seqlen_cal, "seqlen_cal", min_val=32)
    seed_i = _validate_seed_strict(seed, "seed")
    dev = torch.device(device)

    train_docs = tuple(cal_train_texts) if cal_train_texts else _BUILTIN_PROSE_TRAIN_DOCS
    val_docs = tuple(cal_val_texts) if cal_val_texts else _BUILTIN_PROSE_VAL_DOCS
    prot_docs = tuple(prot_haystack_texts) if prot_haystack_texts else _BUILTIN_PROSE_PROT_DOCS
    prose_src = "external_prose" if (cal_train_texts and cal_val_texts) else "builtin_diverse_prose"

    tr_rows = [
        _encode_to_fixed_len(tokenizer, doc, seq_i, (seed_i + idx * 17) % 97)
        for idx, doc in enumerate(train_docs)
    ]
    va_rows = [
        _encode_to_fixed_len(tokenizer, doc, seq_i, (seed_i + idx * 29) % 97)
        for idx, doc in enumerate(val_docs)
    ]

    ret_cases = (("R0", "91", "E0", "36"), ("R1", "47", "E1", "82"))
    prot_rows: list[list[int]] = []
    prot_masks: list[list[bool]] = []
    for ci, (rk, rv, dk, dv) in enumerate(ret_cases):
        n_ids = list(tokenizer.encode(f" Record {rk}={rv}.", add_special_tokens=False))
        d_ids = list(tokenizer.encode(f" Note {dk}={dv}.", add_special_tokens=False))
        q_pre = list(tokenizer.encode(f" Recall {rk}=", add_special_tokens=False))
        q_ans = list(tokenizer.encode(f"{rv}", add_special_tokens=False))
        if not n_ids or not d_ids or not q_pre or not q_ans:
            raise ValueError("Tokenizer produced empty segment for disjoint retrieval calibration batch")
        core = len(n_ids) + len(d_ids) + len(q_pre) + len(q_ans)
        if core + 4 > seq_i:
            raise ValueError(f"seqlen_cal={seq_i} too short for disjoint retrieval calibration batch (core={core})")
        fill_toks = _encode_to_fixed_len(tokenizer, prot_docs[ci % len(prot_docs)], seq_i - core, seed_i + ci * 41)
        pre_n = max(2, (seq_i - core) // 4)
        mid_n = max(1, (seq_i - core - pre_n) // 2)
        post_n = (seq_i - core) - pre_n - mid_n
        seq = (
            fill_toks[:pre_n]
            + n_ids
            + fill_toks[pre_n : pre_n + mid_n]
            + d_ids
            + fill_toks[pre_n + mid_n : pre_n + mid_n + post_n]
            + q_pre
            + q_ans
        )
        pm = [False] * (len(seq) - len(q_ans)) + [True] * len(q_ans)
        prot_rows.append(seq)
        prot_masks.append(pm)

    cal_tr_t = torch.tensor(tr_rows, dtype=torch.int64, device=dev)
    cal_va_t = torch.tensor(va_rows, dtype=torch.int64, device=dev)
    prot_va_t = torch.tensor(prot_rows, dtype=torch.int64, device=dev)
    prot_t = torch.tensor(prot_masks, dtype=torch.bool, device=dev)

    check_map: dict[str, Tensor] = {"cal_train": cal_tr_t, "cal_val": cal_va_t, "prot_val": prot_va_t}
    for e_idx, ev_t in enumerate(forbidden_eval_ids):
        check_map[f"forbidden_eval_{e_idx}"] = ev_t
    verify_batch_disjointness_v80(check_map)

    return {
        "cal_train_ids": cal_tr_t,
        "cal_val_ids": cal_va_t,
        "prot_val_ids": prot_va_t,
        "prot_token_mask": prot_t,
        "prot_pred_mask": _shift_target_mask_to_pred_positions_v80(prot_t),
        "prose_source": prose_src,
    }


def _slice_design_d_group_params(p: DesignDRankPParamsV80, g_idx: int) -> DesignDRankPParamsV80:
    return DesignDRankPParamsV80(
        window_size=p.window_size,
        sink_tokens=p.sink_tokens,
        write_rank=p.write_rank,
        decay_lambda=p.decay_lambda[g_idx : g_idx + 1].contiguous(),
        beta0=p.beta0[g_idx : g_idx + 1].contiguous(),
        gamma_extra=p.gamma_extra[g_idx : g_idx + 1, :].contiguous(),
        target_scale_extra=p.target_scale_extra[g_idx : g_idx + 1, :].contiguous(),
        s_y=p.s_y[g_idx : g_idx + 1, :].contiguous(),
        s_z=p.s_z[g_idx : g_idx + 1, :].contiguous(),
        b_z=p.b_z[g_idx : g_idx + 1, :].contiguous(),
        key_norm_eps=p.key_norm_eps,
        s_z2=None if p.s_z2 is None else p.s_z2[g_idx : g_idx + 1, :].contiguous(),
        include_trace_cumulant=p.include_trace_cumulant,
    )


@torch.no_grad()
def calibrate_iter2_design_d_bank_v80(
    model: nn.Module,
    cal_train_ids: Tensor,
    cal_val_ids: Tensor,
    cfg: DenseToHybridRecipeConfigV80,
    *,
    prot_val_ids: Tensor | None = None,
    prot_pred_mask: Tensor | None = None,
    candidate_windows: Sequence[int] = ITER2_CANDIDATE_WINDOWS,
    write_rank: int = 3,
    decay_grid: Sequence[float] = ITER2_DECAY_GRID,
    beta0_grid: Sequence[float] = ITER2_BETA0_GRID,
    gamma_extra_grid: Sequence[float] = ITER2_GAMMA_EXTRA_GRID,
    rho_weighted: bool = True,
    include_trace_cumulant: bool = True,
    max_layers: int | None = None,
    pair_sites: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Calibrate Iter-2 Design-D bank across all ``candidate_windows`` and measure held-out ``[L, G, K_w]`` KL.

    When ``pair_sites`` is provided, executes 100% on device with ZERO D2H copies / host syncs (``B12``).
    """
    text_mod, layers = _resolve_hf_layers_v80(model)
    n_layers = len(layers)
    n_probe = (
        n_layers
        if max_layers is None
        else min(n_layers, _validate_int_strict(max_layers, "max_layers", min_val=1))
    )
    cand_w = tuple(_validate_int_strict(w, "candidate_window", min_val=0) for w in candidate_windows)
    p_rank = _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)
    use_rho = _validate_bool_strict(rho_weighted, "rho_weighted")
    use_tau = _validate_bool_strict(include_trace_cumulant, "include_trace_cumulant")

    a0 = layers[0].self_attn
    if isinstance(a0, IntraLayerSplitHFAttentionWrapperV80):
        a0 = a0.orig_attn
    head_dim = int(getattr(a0, "head_dim", int(a0.q_proj.out_features) // int(getattr(a0, "num_heads", 1))))
    n_q_heads = int(a0.q_proj.out_features) // head_dim
    n_kv_heads = int(a0.k_proj.out_features) // head_dim
    dev = cal_train_ids.device
    lm_head_w = model.get_output_embeddings().weight.detach()

    exact_spec = GroupRoutingSpecV80(
        op_mode="exact",
        window_size=cfg.adaptive_window,
        sink_tokens=cfg.sink_tokens,
        page_size=cfg.page_size,
        rotary_dim=head_dim,
    )
    base_exact = [[exact_spec for _ in range(n_kv_heads)] for _ in range(n_layers)]

    captured_qkv: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    hooks: list[Any] = []

    def _make_qkv_hook(l_idx: int) -> Any:
        def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            if not isinstance(hs, Tensor):
                return
            orig_m = mod.orig_attn if isinstance(mod, IntraLayerSplitHFAttentionWrapperV80) else mod
            bsz_l, t_l, _ = hs.shape
            q_l = orig_m.q_proj(hs).view(bsz_l, t_l, n_q_heads, head_dim)
            k_l = orig_m.k_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            v_l = orig_m.v_proj(hs).view(bsz_l, t_l, n_kv_heads, head_dim)
            if pos_emb is not None:
                cos_l, sin_l = pos_emb
                qb, kb = IntraLayerSplitHFAttentionWrapperV80._apply_rotary_pos_emb(
                    q_l.transpose(1, 2), k_l.transpose(1, 2), cos_l, sin_l
                )
                q_l = qb.transpose(1, 2).contiguous()
                k_l = kb.transpose(1, 2).contiguous()
            captured_qkv[l_idx] = (q_l.detach(), k_l.detach(), v_l.detach())

        return _hook

    h_in_val: list[Tensor] = []
    h_in_prot: list[Tensor] = []
    _, pos_val = _embed_and_pos_emb_v80(text_mod, layers, cal_val_ids)
    pos_prot = (
        _embed_and_pos_emb_v80(text_mod, layers, prot_val_ids)[1]
        if (prot_val_ids is not None and prot_pred_mask is not None)
        else None
    )

    def _run_suffix_hidden(h_start: Tensor, pos_e: tuple[Tensor, Tensor], start_l: int) -> Tensor:
        h_c = h_start
        for li in range(start_l, n_layers):
            out_l = layers[li](h_c, position_embeddings=pos_e)
            h_c = out_l[0] if isinstance(out_l, tuple) else out_l
        norm_m = getattr(text_mod, "norm", None)
        if norm_m is not None:
            h_c = norm_m(h_c)
        return h_c.reshape(-1, int(h_c.size(-1))).contiguous()

    # Snapshot caller's existing attention modules & compact-mask hook so both are preserved (`B11`).
    prev_attns = [layer.self_attn for layer in layers]
    had_prior_wrap = any(isinstance(a, IntraLayerSplitHFAttentionWrapperV80) for a in prev_attns)
    had_prior_mask_hook = getattr(text_mod, "_chord_d2h_v80_mask_hook", None) is not None

    def _restore_caller_wrappers() -> None:
        if had_prior_wrap:
            for lyr, prev_a in zip(layers, prev_attns, strict=True):
                lyr.self_attn = prev_a
            if not had_prior_mask_hook:
                _remove_compact_mask_hook_v80(text_mod)
        else:
            unpatch_hf_model_dense_to_hybrid_v80(model)

    wrappers = patch_hf_model_dense_to_hybrid_v80(model, base_exact, query_tile=cfg.query_tile)
    try:
        for l_idx in range(n_probe):
            hooks.append(layers[l_idx].self_attn.register_forward_pre_hook(_make_qkv_hook(l_idx), with_kwargs=True))
        try:
            _extract_model_final_hidden_v80(model, cal_train_ids)
        finally:
            for h in hooks:
                h.remove()

        # Capture teacher layer inputs on cal_val (and prot_val) ONCE for 2x prefix-cached suffix eval (`#1288`).
        val_rec: dict[int, Tensor] = {}
        v_hooks: list[Any] = []
        for l_idx in range(n_probe):

            def _make_in_hook(li: int, dst: dict[int, Tensor]) -> Any:
                def _h(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    hs: Tensor = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    dst[li] = hs.detach()

                return _h

            v_hooks.append(layers[l_idx].register_forward_pre_hook(_make_in_hook(l_idx, val_rec), with_kwargs=True))
        try:
            h_teacher_val = _extract_model_final_hidden_v80(model, cal_val_ids)
        finally:
            for h in v_hooks:
                h.remove()
        h_in_val = [val_rec[li] for li in range(n_probe)]

        if prot_val_ids is not None and prot_pred_mask is not None:
            prot_rec: dict[int, Tensor] = {}
            p_hooks: list[Any] = []
            for l_idx in range(n_probe):
                p_hooks.append(
                    layers[l_idx].register_forward_pre_hook(_make_in_hook(l_idx, prot_rec), with_kwargs=True)
                )
            try:
                h_teacher_prot = _extract_model_final_hidden_v80(model, prot_val_ids)
            finally:
                for h in p_hooks:
                    h.remove()
            h_in_prot = [prot_rec[li] for li in range(n_probe)]
        else:
            h_teacher_prot = None

        cal_by_win: dict[int, list[list[DesignDRankPParamsV80 | None]]] = {
            w: [[None for _ in range(n_kv_heads)] for _ in range(n_layers)] for w in cand_w
        }
        for l_idx in range(n_probe):
            q_l, k_l, v_l = captured_qkv[l_idx]
            for w in cand_w:
                p_layer, _ = calibrate_design_d_rank_p_group_v80(
                    q_l,
                    k_l,
                    v_l,
                    window_size=w,
                    sink_tokens=cfg.sink_tokens,
                    write_rank=p_rank,
                    decay_grid=decay_grid,
                    beta0_grid=beta0_grid,
                    gamma_extra_grid=gamma_extra_grid,
                    query_tile=cfg.query_tile,
                    key_tile=cfg.key_tile,
                    rho_weighted=use_rho,
                    include_trace_cumulant=use_tau,
                )
                for g_idx in range(n_kv_heads):
                    cal_by_win[w][l_idx][g_idx] = _slice_design_d_group_params(p_layer, g_idx)
        captured_qkv.clear()

        n_win = len(cand_w)
        win_kl = torch.zeros((n_probe, n_kv_heads, n_win), device=dev, dtype=torch.float64)
        win_ret = torch.zeros((n_probe, n_kv_heads, n_win), device=dev, dtype=torch.float64)
        pm_f = (
            prot_pred_mask.reshape(-1).to(device=dev, dtype=torch.float64)
            if (prot_val_ids is not None and prot_pred_mask is not None and h_teacher_prot is not None)
            else None
        )

        for w_idx, w in enumerate(cand_w):
            dd_spec = GroupRoutingSpecV80(
                op_mode="design_d",
                window_size=w,
                sink_tokens=cfg.sink_tokens,
                write_rank=p_rank,
                page_size=cfg.page_size,
                rotary_dim=head_dim,
            )
            for l_idx in range(n_probe):
                for g_idx in range(n_kv_heads):
                    row_specs = list(base_exact[l_idx])
                    row_specs[g_idx] = dd_spec
                    row_params: list[DesignDRankPParamsV80 | None] = [None] * n_kv_heads
                    row_params[g_idx] = cal_by_win[w][l_idx][g_idx]
                    wrappers[l_idx].group_specs = tuple(row_specs)
                    wrappers[l_idx].design_d_params = tuple(row_params)
                    try:
                        h_v = _run_suffix_hidden(h_in_val[l_idx], pos_val, l_idx)
                        kl_v, _ = streamed_terminal_kl_from_hidden_v80(
                            h_teacher_val, h_v, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                        )
                        win_kl[l_idx, g_idx, w_idx] = kl_v
                        if (
                            pm_f is not None
                            and prot_val_ids is not None
                            and h_teacher_prot is not None
                            and pos_prot is not None
                        ):
                            h_p = _run_suffix_hidden(h_in_prot[l_idx], pos_prot, l_idx)
                            kl_p, _ = streamed_terminal_kl_from_hidden_v80(
                                h_teacher_prot, h_p, lm_head_w,
                                vocab_chunk_size=cfg.vocab_chunk_size, token_weights=pm_f,
                            )
                            win_ret[l_idx, g_idx, w_idx] = kl_p
                        else:
                            win_ret[l_idx, g_idx, w_idx] = kl_v
                    finally:
                        wrappers[l_idx].group_specs = tuple(base_exact[l_idx])
                        wrappers[l_idx].design_d_params = None

        ref_w_idx = min(n_win - 1, max(0, (n_win - 1) // 2))
        ref_w = cand_w[ref_w_idx]
        ref_spec = GroupRoutingSpecV80(
            op_mode="design_d",
            window_size=ref_w,
            sink_tokens=cfg.sink_tokens,
            write_rank=p_rank,
            page_size=cfg.page_size,
            rotary_dim=head_dim,
        )
        risk_score = cfg.price_kl * win_kl[:, :, ref_w_idx] + cfg.price_retrieval * win_ret[:, :, ref_w_idx]
        n_sites = n_probe * n_kv_heads
        if pair_sites is not None:
            top_pairs = [(int(li), int(gi)) for li, gi in pair_sites[: min(8, len(pair_sites))]]
            top_indices = [li * n_kv_heads + gi for li, gi in top_pairs]
            w_top = len(top_pairs)
        else:
            w_top = min(cfg.top_risk_sites, 8, n_sites)
            _, top_idx_t = torch.topk(risk_score.reshape(-1), k=w_top, largest=True, sorted=True)
            top_indices = [int(x) for x in top_idx_t.detach().cpu().tolist()]
            top_pairs = [(idx // n_kv_heads, idx % n_kv_heads) for idx in top_indices]

        k_single_top = torch.stack([win_kl[li, gi, ref_w_idx] for li, gi in top_pairs], dim=0)
        k_pair = torch.zeros((w_top, w_top), device=dev, dtype=torch.float64)
        for a in range(w_top):
            k_pair[a, a] = k_single_top[a]
            la, ga = top_pairs[a]
            for b in range(a + 1, w_top):
                lb, gb = top_pairs[b]
                touched = sorted({la, lb})
                for tl in touched:
                    rs = list(base_exact[tl])
                    rp: list[DesignDRankPParamsV80 | None] = [None] * n_kv_heads
                    if tl == la:
                        rs[ga] = ref_spec
                        rp[ga] = cal_by_win[ref_w][la][ga]
                    if tl == lb:
                        rs[gb] = ref_spec
                        rp[gb] = cal_by_win[ref_w][lb][gb]
                    wrappers[tl].group_specs = tuple(rs)
                    wrappers[tl].design_d_params = tuple(rp)
                try:
                    l_start = min(la, lb)
                    h_ab = _run_suffix_hidden(h_in_val[l_start], pos_val, l_start)
                    kl_ab, _ = streamed_terminal_kl_from_hidden_v80(
                        h_teacher_val, h_ab, lm_head_w, vocab_chunk_size=cfg.vocab_chunk_size
                    )
                    k_pair[a, b] = kl_ab
                    k_pair[b, a] = kl_ab
                finally:
                    for tl in touched:
                        wrappers[tl].group_specs = tuple(base_exact[tl])
                        wrappers[tl].design_d_params = None
    finally:
        _restore_caller_wrappers()

    i_mat = compute_signed_pairwise_interaction_matrix_v80(
        torch.zeros((), device=dev, dtype=torch.float64), k_single_top, k_pair
    )
    return {
        "n_layers": n_probe,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "candidate_windows": cand_w,
        "calibrated_by_window": cal_by_win,
        "window_kl_table": win_kl,
        "window_ret_table": win_ret,
        "risk_site_indices": top_indices,
        "risk_site_coords": [[li, gi] for li, gi in top_pairs],
        "interaction_matrix": i_mat,
        "h_teacher_val": h_teacher_val,
        "h_teacher_prot": h_teacher_prot,
    }
