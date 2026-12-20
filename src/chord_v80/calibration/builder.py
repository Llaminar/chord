# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Frozen provenance-linked GPU-pure universal calibration bundle builder (`§4.4.3`, `§4.14`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import benchmarks.v7_0_transport.minimax_vocab_coverage_v80 as mv80
import torch
from torch import Tensor

from chord_v80.calibration.audit_core import _audit_parts_v80
from chord_v80.calibration.builder_helpers import (
    _collect_on_policy_rollouts_v80,
    _compute_hedge_domain_and_cell_weights_v80,
    _run_active_spectral_selection_v80,
)
from chord_v80.calibration.catalogue import (
    CalibrationAxisSpec,
    CalibrationRecordV80,
    build_canonical_111_axes_v80,
    validate_axes_catalogue_v80,
)
from chord_v80.calibration.constants import (
    UNIVERSAL_CALIBRATION_SCHEMA_V80,
    SplitName,
    _build_1d_int64_on_device,
    _is_fake_tensor_v80,
)
from chord_v80.calibration.fingerprints import (
    _batch_row_fp_host_v80,
    _fp_sets_disjoint_gpu_v80,
    _tensor_rows_fp_gpu_v80,
)
from chord_v80.calibration.packing import (
    _pack_records_to_batch_v80,
    _pack_unpadded_doc_blocks_v80,
    _tokenize_text_strict_v80,
)
from chord_v80.calibration.selection import (
    _select_exposure_floor_flags_host_v80,
    _select_exposure_floor_records_gpu_v80,
)
from chord_v80.calibration.splits import (
    _build_external_eval_identities_v80,
    _encode_int_seq_bytes,
    extract_protected_identities_v80,
    partition_records_disjoint_v80,
    sha256_fields_v80,
)
from chord_v80.calibration.types import (
    CalibrationTokenBatchV80,
    StageFeatureProviderV80,
    TeacherRolloutProviderV80,
    UniversalCalibrationBundleV80,
    UniversalCalibrationConfigV80,
)


@torch.no_grad()
def build_universal_calibration_v80(
    records: Iterable[CalibrationRecordV80],
    *,
    tokenizer: Any,
    cfg: UniversalCalibrationConfigV80,
    feature_provider: StageFeatureProviderV80,
    rollout_provider: TeacherRolloutProviderV80 | None = None,
    axes: Sequence[CalibrationAxisSpec] | None = None,
    reference_records: Iterable[CalibrationRecordV80] | None = None,
    niah_probes: Sequence[Any] = (),
    retrieval_probes: Sequence[Any] = (),
    functional_tasks: Sequence[Mapping[str, Any]] = (),
    explicit_splits: Mapping[str, SplitName] | None = None,
    active_selection_budget: int | None = None,
    target_tokenizer: Any = None,
) -> UniversalCalibrationBundleV80:
    """Build a frozen, provenance-linked, GPU-pure `UniversalCalibrationBundleV80` (`§4.4.3`, `§4.14`).

    Strictly enforces:
      1. Config & canonical Hub validation (refusing CPU in production; enforcing `workspace_cap_bytes`!),
      2. Strict record validation (`B13`), full post-truncation token hashing, cross-tokenizer & external-eval
         identity closure (`B11`), and deterministic SHA-256 connected-component split partitioning,
      3. Zero `val`/`eval` leakage into vocabulary reference counts, active selection, or Hedge weighting (`B12`),
      4. Pure-GPU vocabulary exposure-floor subset selection (`B18`), validated on-policy teacher rollouts (`B10`),
         stage-streamed / budget-bounded Mahalanobis active selection (`B05`, `B06`, `B19`), and shared-scale
         fixed-catalogue Hedge minimax domain weights (`B07`),
      5. Unpadded zero-padding document-block consumer views (`B14`, `B15`) and persisted design state (`B06`).
    """
    ax_tup = (
        build_canonical_111_axes_v80(min_feature_rows=cfg.min_rows_per_cell)
        if axes is None
        else validate_axes_catalogue_v80(axes)
    )
    cfg.validate(axes=ax_tup)
    dev = cfg.resolved_device()
    rec_list = list(records)
    if not rec_list:
        raise ValueError("records must be non-empty")
    for r in rec_list:
        r.validate(max_cell_id=len(ax_tup) - 1)

    tok_id = str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__))
    pad_id = getattr(tokenizer, "eos_token_id", None)
    if not isinstance(pad_id, int) or isinstance(pad_id, bool) or not (0 <= pad_id < cfg.vocab_size):
        pad_id = 0

    tgt_tok_id = (
        str(getattr(target_tokenizer, "name_or_path", type(target_tokenizer).__name__))
        if target_tokenizer is not None
        else None
    )
    tgt_vocab_sz = (
        int(getattr(target_tokenizer, "vocab_size", cfg.vocab_size)) if target_tokenizer is not None else cfg.vocab_size
    )

    # Tokenize all records once on host & capture full post-truncation sequence digest (`B11`)
    # Also tokenize `rec.prompt` separately whenever it differs from `rec.text` (`B11b`)!
    tok_seqs: dict[str, list[int]] = {}
    tgt_tok_seqs: dict[str, list[int]] = {}
    prompt_tok_seqs: dict[str, list[int]] = {}
    prompt_tgt_tok_seqs: dict[str, list[int]] = {}
    post_trunc: dict[str, str] = {}
    for rec in rec_list:
        ids = _tokenize_text_strict_v80(tokenizer, rec.text, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        tok_seqs[rec.record_id] = ids
        post_trunc[rec.record_id] = sha256_fields_v80(
            "post_trunc_full_toks", (tok_id.encode("utf-8"), _encode_int_seq_bytes(ids))
        )
        if rec.prompt is not None and rec.prompt.strip() and rec.prompt != rec.text:
            prompt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                tokenizer, rec.prompt, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if target_tokenizer is not None:
            tgt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                target_tokenizer, rec.text, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
            )
            if rec.prompt is not None and rec.prompt.strip() and rec.prompt != rec.text:
                prompt_tgt_tok_seqs[rec.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rec.prompt, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )

    ext_eval_ids, ext_eval_tok_seqs, probe_device_tensors = _build_external_eval_identities_v80(
        cfg=cfg,
        tokenizer=tokenizer,
        tok_id=tok_id,
        target_tokenizer=target_tokenizer,
        tgt_tok_id=tgt_tok_id,
        tgt_vocab_sz=tgt_vocab_sz,
        functional_tasks=functional_tasks,
        niah_probes=niah_probes,
        retrieval_probes=retrieval_probes,
        tokenize_fn=_tokenize_text_strict_v80,
    )

    split_info = partition_records_disjoint_v80(
        rec_list,
        cfg,
        tokenizer_id=tok_id,
        token_seqs_by_record=tok_seqs,
        target_seqs_by_record=tgt_tok_seqs if target_tokenizer is not None else None,
        prompt_token_seqs_by_record=prompt_tok_seqs if prompt_tok_seqs else None,
        prompt_target_seqs_by_record=prompt_tgt_tok_seqs if prompt_tgt_tok_seqs else None,
        post_trunc_by_record=post_trunc,
        external_eval_identities=ext_eval_ids if ext_eval_ids else None,
        explicit_splits=explicit_splits,
    )
    if not split_info["pairwise_disjoint"]:
        raise ValueError(
            f"Split overlap audit FAILED CLOSED across protected identity classes: {split_info['overlaps']}"
        )

    cal_recs: list[CalibrationRecordV80] = split_info["by_split"]["cal"]
    val_recs: list[CalibrationRecordV80] = split_info["by_split"]["val"]
    eval_recs: list[CalibrationRecordV80] = split_info["by_split"]["eval"]
    if not cal_recs or not val_recs or not eval_recs:
        raise ValueError(
            f"Strict disjoint partitioning requires non-empty cal/val/eval splits; "
            f"got cal={len(cal_recs)}, val={len(val_recs)}, eval={len(eval_recs)}"
        )

    # Reference records strictly from `reference_records` or calibration split (never `val`/`eval`, `B11c`/`B12`)
    ref_recs = list(reference_records) if reference_records is not None else list(cal_recs)
    if not ref_recs:
        raise ValueError("reference_records must be non-empty when supplied")
    ref_tok_seqs: dict[str, list[int]] = dict(tok_seqs)
    ref_tgt_tok_seqs: dict[str, list[int]] = dict(tgt_tok_seqs)
    ref_prompt_tok_seqs: dict[str, list[int]] = dict(prompt_tok_seqs)
    ref_prompt_tgt_tok_seqs: dict[str, list[int]] = dict(prompt_tgt_tok_seqs)
    for rr in ref_recs:
        rr.validate(max_cell_id=len(ax_tup) - 1)
        if rr.record_id not in ref_tok_seqs:
            ref_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                tokenizer, rr.text, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if (
            rr.prompt is not None
            and rr.prompt.strip()
            and rr.prompt != rr.text
            and rr.record_id not in ref_prompt_tok_seqs
        ):
            ref_prompt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                tokenizer, rr.prompt, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens
            )
        if target_tokenizer is not None:
            if rr.record_id not in ref_tgt_tok_seqs:
                ref_tgt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rr.text, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )
            if (
                rr.prompt is not None
                and rr.prompt.strip()
                and rr.prompt != rr.text
                and rr.record_id not in ref_prompt_tgt_tok_seqs
            ):
                ref_prompt_tgt_tok_seqs[rr.record_id] = _tokenize_text_strict_v80(
                    target_tokenizer, rr.prompt, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens
                )
    if reference_records is not None:
        # Fail-closed check: `reference_records` must not overlap `val_recs`, `eval_recs`, or external eval
        # under EITHER `tokenizer` OR `target_tokenizer` (`B11c` & `B12`)!
        forbidden_id_sets: dict[str, set[str]] = {}
        for fr in val_recs + eval_recs:
            for cat, digs in extract_protected_identities_v80(
                fr,
                tokenizer_id=tok_id,
                source_token_ids=tok_seqs[fr.record_id],
                target_token_ids=tgt_tok_seqs.get(fr.record_id) if target_tokenizer is not None else None,
                prompt_source_token_ids=prompt_tok_seqs.get(fr.record_id),
                prompt_target_token_ids=prompt_tgt_tok_seqs.get(fr.record_id) if target_tokenizer is not None else None,
            ).items():
                forbidden_id_sets.setdefault(cat, set()).update(digs)
        for cat, digs in ext_eval_ids.items():
            forbidden_id_sets.setdefault(cat, set()).update(digs)
        for rr in ref_recs:
            for cat, digs in extract_protected_identities_v80(
                rr,
                tokenizer_id=tok_id,
                source_token_ids=ref_tok_seqs[rr.record_id],
                target_token_ids=ref_tgt_tok_seqs.get(rr.record_id) if target_tokenizer is not None else None,
                prompt_source_token_ids=ref_prompt_tok_seqs.get(rr.record_id),
                prompt_target_token_ids=ref_prompt_tgt_tok_seqs.get(rr.record_id)
                if target_tokenizer is not None
                else None,
            ).items():
                if forbidden_id_sets.get(cat, set()) & set(digs):
                    raise ValueError(
                        f"Design reference_records overlaps with val/eval split on protected identity class {cat!r} "
                        f"(record_id={rr.record_id!r}); val/eval sets must NEVER enter calibration design!"
                    )

    # Freeze reference counts strictly from `ref_recs` (NEVER `val` or `eval`!)
    ref_counts = [0.0] * cfg.vocab_size
    for rr in ref_recs:
        for tid in ref_tok_seqs[rr.record_id]:
            ref_counts[tid] += 1.0
    taxonomy = mv80.build_vocab_taxonomy_v80(
        cfg.vocab_size, tokenizer=tokenizer, reference_counts=ref_counts, device=dev
    )
    cfg.validate(axes=ax_tup, cluster_sizes=taxonomy.cluster_sizes)

    # Pure-GPU greedy vocabulary exposure-floor subset selection (`§4.6.4`, `B18`):
    # STRICTLY ZERO `.to("cpu").tolist()` and ZERO `_is_fake_tensor_v80` control-flow bypass!
    # The device `selected_record_mask [N_cal]` is applied on device to `cal_batches`, AND the
    # exact IEEE-754-identical host selector filters `selected_cal_recs` for ALL consumer views
    # (`cal_train_ids`, `cal_train_doc_ids`, `calibration_code_texts`, `selected_record_ids`) with
    # an on-device parity check `(selected_record_mask == host_mask_dev).all()`!
    selected_record_mask: Tensor | None = None
    selected_cal_recs: list[CalibrationRecordV80] = list(cal_recs)
    extra_disjoint_ok_t = torch.ones((), device=dev, dtype=torch.bool)
    if cfg.exposure_floors:
        if len(cfg.exposure_floors) != int(taxonomy.n_clusters):
            raise ValueError(
                f"len(exposure_floors)={len(cfg.exposure_floors)} must equal "
                f"taxonomy.n_clusters={int(taxonomy.n_clusters)}"
            )
        if len(cal_recs) > 1:
            cal_raw_batch = _pack_records_to_batch_v80(
                cal_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev, pad_token_id=pad_id
            )
            selected_record_mask = _select_exposure_floor_records_gpu_v80(
                cal_raw_batch, taxonomy, cfg.exposure_floors, device=dev
            )
            keep_flags_host = _select_exposure_floor_flags_host_v80(
                cal_recs, tok_seqs, tokenizer, cfg.vocab_size, cfg.exposure_floors, cfg.max_context_tokens
            )
            host_mask_dev = torch.tensor(keep_flags_host, device=dev, dtype=torch.bool)
            extra_disjoint_ok_t = extra_disjoint_ok_t & (selected_record_mask == host_mask_dev).all()
            filtered_cal = [r for r, kf in zip(cal_recs, keep_flags_host, strict=True) if kf]
            if filtered_cal and sum(len(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in filtered_cal) >= 2:
                selected_cal_recs = filtered_cal
        else:
            selected_record_mask = torch.ones((len(cal_recs),), device=dev, dtype=torch.bool)

    # Group packed batches by canonical domain (`prose`, `math`, `code`, `json`, `multilingual`)
    domain_names = mv80.CANONICAL_DOMAINS_V80
    cal_rec_pos_map = {r.record_id: i for i, r in enumerate(cal_recs)}

    def _group_batches(
        r_seq: Sequence[CalibrationRecordV80],
        seq_map: Mapping[str, Sequence[int]],
        *,
        rec_keep_mask: Tensor | None = None,
    ) -> tuple[dict[str, tuple[CalibrationTokenBatchV80, ...]], list[CalibrationTokenBatchV80]]:
        by_dom: dict[str, list[CalibrationRecordV80]] = {d: [] for d in domain_names}
        for r in r_seq:
            dom = ax_tup[r.cell_id].canonical_domain
            by_dom.setdefault(dom, []).append(r)
        dom_batches: dict[str, tuple[CalibrationTokenBatchV80, ...]] = {}
        flat_list: list[CalibrationTokenBatchV80] = []
        for d in domain_names:
            recs_d = by_dom.get(d, [])
            if recs_d:
                b_d = _pack_records_to_batch_v80(
                    recs_d, seq_map, max_seq_len=cfg.max_context_tokens, device=dev, pad_token_id=pad_id
                )
                if rec_keep_mask is not None:
                    # Apply exposure-floor selection mask 100% ON DEVICE (0 host copies, identical in FakeCUDA & prod!)
                    pos_d = _build_1d_int64_on_device([cal_rec_pos_map[r.record_id] for r in recs_d], dev)
                    keep_d = rec_keep_mask.index_select(0, pos_d).unsqueeze(1)  # [B_d, 1]
                    new_att = b_d.attention_mask & keep_d
                    new_sm = new_att[:, :-1] & new_att[:, 1:] & (b_d.doc_ids[:, :-1] == b_d.doc_ids[:, 1:])
                    b_d = CalibrationTokenBatchV80(
                        input_ids=b_d.input_ids,
                        doc_ids=b_d.doc_ids,
                        attention_mask=new_att,
                        score_mask=new_sm,
                        cell_ids=b_d.cell_ids,
                        behavior_ids=b_d.behavior_ids,
                        record_ids=b_d.record_ids,
                        has_padding=True,
                    )
                dom_batches[d] = (b_d,)
                flat_list.append(b_d)
            else:
                dom_batches[d] = ()
        return dom_batches, flat_list

    cal_batches, cal_flat = _group_batches(cal_recs, tok_seqs, rec_keep_mask=selected_record_mask)
    val_batches, _ = _group_batches(val_recs, tok_seqs)
    eval_batches, _ = _group_batches(eval_recs, tok_seqs)
    _, ref_flat = _group_batches(ref_recs, ref_tok_seqs)

    # Zero-padding lossless unpadded rectangular 2D token & doc tensors for consumer adapters A & B (`B15`, `B18`)!
    # Strictly bound to `selected_cal_recs` (the exposure-floor-selected calibration population)!
    cal_train_ids, cal_train_doc_ids = _pack_unpadded_doc_blocks_v80(
        selected_cal_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )
    cal_val_ids, cal_val_doc_ids = _pack_unpadded_doc_blocks_v80(
        val_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )
    test_ids, test_doc_ids = _pack_unpadded_doc_blocks_v80(
        eval_recs, tok_seqs, max_seq_len=cfg.max_context_tokens, device=dev
    )

    # Pure-GPU device-probe leakage audit (`B11`, `B18`: ZERO `.to("cpu")`, ZERO `_is_fake_tensor_v80` bypass!)
    if probe_device_tensors:
        cal_ref_fp_rows = [
            _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in cal_recs
        ] + [_batch_row_fp_host_v80(ref_tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in ref_recs]
        cal_ref_fp_gpu = torch.tensor(cal_ref_fp_rows, device=dev, dtype=torch.int64)
        for p_dev_t in probe_device_tensors:
            p_fp = _tensor_rows_fp_gpu_v80(p_dev_t, max_len=cfg.max_context_tokens, device=dev)
            p_disj_t = _fp_sets_disjoint_gpu_v80(p_fp, cal_ref_fp_gpu)
            extra_disjoint_ok_t = extra_disjoint_ok_t & p_disj_t
            if dev.type == "cpu" and not _is_fake_tensor_v80(p_disj_t) and not bool(p_disj_t.item()):
                raise ValueError(
                    "External eval tensor probe overlaps calibration/reference split (leakage rejected fail-closed!)"
                )

    # Unpadded per-record `test_batches_view` containing ONLY populated eval domains (`B14` & `B15`)!
    eval_recs_by_dom: dict[str, list[CalibrationRecordV80]] = {}
    for r in eval_recs:
        eval_recs_by_dom.setdefault(ax_tup[r.cell_id].canonical_domain, []).append(r)
    test_batches_view: dict[str, tuple[Mapping[str, Tensor], ...]] = {}
    for d in domain_names:
        recs_ed = eval_recs_by_dom.get(d, [])
        if recs_ed:
            per_rec_dicts: list[Mapping[str, Tensor]] = []
            for r_i, rec_e in enumerate(recs_ed, start=1):
                s_e = list(tok_seqs[rec_e.record_id])[: cfg.max_context_tokens]
                t_in = torch.tensor([s_e], device=dev, dtype=torch.int64)
                t_doc = torch.full((1, len(s_e)), r_i, device=dev, dtype=torch.int64)
                t_mask = torch.ones((1, len(s_e)), device=dev, dtype=torch.bool)
                per_rec_dicts.append(
                    {"input_ids": t_in, "target_ids": t_in, "doc_ids": t_doc, "attention_mask": t_mask}
                )
            test_batches_view[d] = tuple(per_rec_dicts)

    (
        extra_cal_beh,
        extra_cal_trans,
        rollout_valid_ok,
        rollout_token_disjoint,
        extra_disjoint_ok_t,
    ) = _collect_on_policy_rollouts_v80(
        cfg=cfg,
        dev=dev,
        tokenizer=tokenizer,
        cal_flat=cal_flat,
        val_recs=val_recs,
        eval_recs=eval_recs,
        tok_seqs=tok_seqs,
        prompt_tok_seqs=prompt_tok_seqs,
        ext_eval_tok_seqs=ext_eval_tok_seqs,
        probe_device_tensors=probe_device_tensors,
        rollout_provider=rollout_provider,
        extra_disjoint_ok_t=extra_disjoint_ok_t,
    )

    sel_state = _run_active_spectral_selection_v80(
        cfg=cfg,
        ax_tup=ax_tup,
        dev=dev,
        cal_flat=cal_flat,
        ref_flat=ref_flat,
        feature_provider=feature_provider,
        active_selection_budget=active_selection_budget,
    )
    use_stage_streaming = bool(sel_state["use_stage_streaming"])
    selected_feature_mask_shared = sel_state["selected_feature_mask_shared"]
    selected_feature_indices_shared = sel_state["selected_feature_indices_shared"]
    selected_masks_by_stage = sel_state["selected_masks_by_stage"]
    selected_indices_by_stage = sel_state["selected_indices_by_stage"]
    selection_num_ok_by_stage = sel_state["selection_num_ok_by_stage"]
    meters_by_stage_for_audit = sel_state["meters_by_stage_for_audit"]
    precomputed_stage_reports = sel_state["precomputed_stage_reports"]
    residual_by_stage_for_audit = sel_state["residual_by_stage_for_audit"]

    hedge_res, domain_weights, cell_weights = _compute_hedge_domain_and_cell_weights_v80(
        cfg=cfg,
        ax_tup=ax_tup,
        domain_names=domain_names,
        cal_batches=cal_batches,
        dev=dev,
    )

    # Initial design-phase audit (STRICTLY against design reference `ref_flat` — NEVER `val` or `eval`!)
    design_audit = _audit_parts_v80(
        cfg=cfg,
        axes=ax_tup,
        taxonomy=taxonomy,
        cal_batches_flat=cal_flat,
        target_batches_flat=ref_flat,
        feature_provider=feature_provider,
        split_disjoint=bool(split_info["pairwise_disjoint"]) and rollout_token_disjoint,
        split_disjoint_ok=extra_disjoint_ok_t,
        meters_by_stage=meters_by_stage_for_audit,
        precomputed_stage_reports=precomputed_stage_reports,
        residual_candidates_by_stage=residual_by_stage_for_audit,
        selected_feature_mask=selected_feature_mask_shared,
        selected_feature_indices=selected_feature_indices_shared,
        selected_feature_masks_by_stage=selected_masks_by_stage,
        selected_feature_indices_by_stage=selected_indices_by_stage,
        selection_numerical_ok_by_stage=selection_num_ok_by_stage,
        hedge_certificate_ok=hedge_res["ok"],
        extra_cal_behavior_counts=extra_cal_beh,
        extra_cal_transition_counts=extra_cal_trans,
        rollout_valid_ok=rollout_valid_ok,
        phase="design",
    )

    # B12: Cryptographically bind actual batch & reference row token sequences + 93-bit pure-GPU
    # algebraic fingerprints `(h1, h2, h3, len)` into the frozen manifest (ZERO GPU->CPU transfers!)
    def _row_tok_sha(seq: Sequence[int]) -> str:
        return sha256_fields_v80("batch-row-toks-v80", (_encode_int_seq_bytes(seq[: cfg.max_context_tokens]),))

    batch_row_token_digests: dict[str, dict[str, str]] = {
        "cal": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in cal_recs},
        "val": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in val_recs},
        "eval": {r.record_id: _row_tok_sha(tok_seqs[r.record_id]) for r in eval_recs},
        "ref": {r.record_id: _row_tok_sha(ref_tok_seqs[r.record_id]) for r in ref_recs},
    }
    batch_row_fingerprints: dict[str, dict[str, tuple[int, int, int, int]]] = {
        "cal": {r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in cal_recs},
        "val": {r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in val_recs},
        "eval": {
            r.record_id: _batch_row_fp_host_v80(tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in eval_recs
        },
        "ref": {
            r.record_id: _batch_row_fp_host_v80(ref_tok_seqs[r.record_id][: cfg.max_context_tokens]) for r in ref_recs
        },
    }
    bundle_bind_fields: list[bytes] = [str(split_info["manifest_sha256"]).encode("ascii")]
    for sp_nm in ("cal", "val", "eval", "ref"):
        for rid_k in sorted(batch_row_token_digests[sp_nm].keys()):
            fp_t = batch_row_fingerprints[sp_nm][rid_k]
            bundle_bind_fields.append(
                f"{sp_nm}:{rid_k}:{batch_row_token_digests[sp_nm][rid_k]}:{fp_t[0]}:{fp_t[1]}:{fp_t[2]}:{fp_t[3]}".encode()
            )
    bundle_content_sha256 = sha256_fields_v80("bundle-content-v80", tuple(bundle_bind_fields))

    frozen_split_manifest = {k: v for k, v in split_info.items() if k != "by_split"}
    frozen_split_manifest["batch_row_token_digests"] = batch_row_token_digests
    frozen_split_manifest["batch_row_fingerprints"] = batch_row_fingerprints
    frozen_split_manifest["bundle_content_sha256"] = bundle_content_sha256

    chat_tpl = getattr(tokenizer, "chat_template", None)
    tpl_digest = (
        sha256_fields_v80("chat_template", (str(chat_tpl).encode("utf-8"),))
        if isinstance(chat_tpl, str) and chat_tpl
        else "none"
    )
    tok_rev = cfg.tokenizer_revision
    if tok_rev is None:
        tok_rev = getattr(tokenizer, "revision", None)
        if tok_rev is None and isinstance(getattr(tokenizer, "init_kwargs", None), Mapping):
            rv = tokenizer.init_kwargs.get("revision")
            tok_rev = str(rv) if isinstance(rv, str) else None

    # B18: `calibration_code_texts` & `selected_record_ids` strictly bound to exposure-selected population!
    cal_code_texts = tuple(r.text for r in selected_cal_recs if ax_tup[r.cell_id].canonical_domain == "code")
    eval_rec_texts = tuple(r.text for r in eval_recs)
    provenance = {
        "schema": UNIVERSAL_CALIBRATION_SCHEMA_V80,
        "hub_name": cfg.hub_name,
        "canonical_hub_exact": cfg.is_canonical_hub_exact(),
        "model_revision": cfg.model_revision,
        "tokenizer_id": tok_id,
        "tokenizer_revision": tok_rev,
        "template_digest": tpl_digest,
        "seed": cfg.seed,
        "split_salt": cfg.split_salt,
        "split_manifest_sha256": split_info["manifest_sha256"],
        "bundle_content_sha256": bundle_content_sha256,
        "n_cal_records": len(cal_recs),
        "n_val_records": len(val_recs),
        "n_eval_records": len(eval_recs),
        "n_ref_records": len(ref_recs),
        "stage_streaming_used": bool(use_stage_streaming),
        "feature_scaling": {
            "feature_norm_bound": cfg.feature_norm_bound,
            "ridge_mu": cfg.ridge_mu,
            "innovation_delta": cfg.innovation_delta,
        },
        "solver_tolerances": {
            "eig_residual_tol": cfg.eig_residual_tol,
            "eig_orth_tol": cfg.eig_orth_tol,
            "inverse_residual_tol": cfg.inverse_residual_tol,
            "max_condition_bound": cfg.max_condition_bound,
            "refresh_every": cfg.refresh_every,
        },
        "sampling_policy": {
            "rollout_mode": cfg.rollout_mode,
            "rollout_temperature": cfg.rollout_temperature,
            "rollout_max_new_tokens": cfg.rollout_max_new_tokens,
            "seed": cfg.seed,
        },
        "provenance_limitations": split_info["provenance_limitations"],
    }

    return UniversalCalibrationBundleV80(
        cfg=cfg,
        axes=ax_tup,
        cal_train_ids=cal_train_ids,
        cal_val_ids=cal_val_ids,
        test_ids=test_ids,
        cal_train_doc_ids=cal_train_doc_ids,
        cal_val_doc_ids=cal_val_doc_ids,
        test_doc_ids=test_doc_ids,
        cal_batches=cal_batches,
        val_batches=val_batches,
        eval_batches=eval_batches,
        test_batches=test_batches_view,
        niah_probes=tuple(niah_probes),
        retrieval_probes=tuple(retrieval_probes),
        functional_tasks=tuple(functional_tasks),
        calibration_code_texts=cal_code_texts,
        vocab_taxonomy=taxonomy,
        domain_names=domain_names,
        domain_weights=domain_weights,
        cell_weights=cell_weights,
        selected_record_ids=tuple(r.record_id for r in selected_cal_recs),
        split_manifest=frozen_split_manifest,
        provenance=provenance,
        audit=design_audit,
        selected_feature_mask=selected_feature_mask_shared,
        selected_feature_indices=selected_feature_indices_shared,
        selected_feature_masks_by_stage=selected_masks_by_stage,
        selected_feature_indices_by_stage=selected_indices_by_stage,
        selection_numerical_ok_by_stage=selection_num_ok_by_stage,
        selected_record_mask=selected_record_mask,
        ref_batches=tuple(ref_flat),
        rollout_cal_behavior_counts=extra_cal_beh,
        rollout_cal_transition_counts=extra_cal_trans,
        rollout_valid_ok=rollout_valid_ok,
        rollout_token_disjoint=rollout_token_disjoint,
        rollout_token_disjoint_ok=extra_disjoint_ok_t,
        eval_record_texts=eval_rec_texts,
    )
