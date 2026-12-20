# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Cryptographic protected-identity extraction, disjoint splitting, and external eval collection."""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationRecordV80
from chord_v80.calibration.constants import (
    SplitName,
    _check_int,
    _is_fake_tensor_v80,
    _validate_sha256_hex_v80,
)
from chord_v80.calibration.types import UniversalCalibrationConfigV80


def sha256_fields_v80(tag: str, fields: Sequence[bytes]) -> str:
    """Length-delimited SHA-256 digest preventing concatenation ambiguity (`§4.5.1`)."""
    h = hashlib.sha256()
    tag_bytes = tag.encode("utf-8")
    h.update(len(tag_bytes).to_bytes(8, "big"))
    h.update(tag_bytes)
    for value in fields:
        h.update(len(value).to_bytes(8, "big"))
        h.update(value)
    return h.hexdigest()


def canonical_text_v80(text: str) -> str:
    """Line-ending canonicalization + Unicode NFC normalization (preserves indentation!)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def _encode_int_seq_bytes(seq: Sequence[int]) -> bytes:
    buf = bytearray(len(seq) * 8)
    for i, x in enumerate(seq):
        xi = _check_int(x, f"token_seq[{i}]")
        buf[8 * i : 8 * (i + 1)] = int(xi).to_bytes(8, "big", signed=True)
    return bytes(buf)


def extract_protected_identities_v80(
    record: CalibrationRecordV80,
    *,
    tokenizer_id: str = "default",
    source_token_ids: Sequence[int] | None = None,
    target_token_ids: Sequence[int] | None = None,
    prompt_source_token_ids: Sequence[int] | None = None,
    prompt_target_token_ids: Sequence[int] | None = None,
    templated_prompt: str | None = None,
    post_trunc_prompt: str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build all protected identity keys for `record` across canonical identity classes (`§4.5.2`)."""
    record.validate()
    ns = record.source_id.encode("utf-8")
    tok_ns = tokenizer_id.encode("utf-8")
    out: dict[str, list[str]] = {}

    def _add(cat: str, digest: str) -> None:
        out.setdefault(cat, []).append(digest)

    _add("source_record_id", sha256_fields_v80("rec_id", (ns, record.record_id.encode("utf-8"))))
    if record.repo_id is not None and record.repo_id.strip():
        _add("repo_id", sha256_fields_v80("repo_id", (record.repo_id.strip().lower().encode("utf-8"),)))
    if record.file_id is not None and record.file_id.strip():
        repo_b = (record.repo_id or "").strip().lower().encode("utf-8")
        _add("repo_path", sha256_fields_v80("repo_path", (repo_b, record.file_id.strip().encode("utf-8"))))

    raw_b = record.text.encode("utf-8")
    norm_b = canonical_text_v80(record.text).encode("utf-8")
    canon_csha = _validate_sha256_hex_v80(record.content_sha256, f"record[{record.record_id}].content_sha256")
    _add(
        "file_content_digest",
        canon_csha if canon_csha is not None else sha256_fields_v80("content_raw", (raw_b,)),
    )
    _add("content_norm_digest", sha256_fields_v80("content_norm", (norm_b,)))

    prompt_str = record.prompt if record.prompt is not None else record.text
    _add("raw_prompt_digest", sha256_fields_v80("prompt_raw", (prompt_str.encode("utf-8"),)))
    _add("norm_prompt_digest", sha256_fields_v80("prompt_norm", (canonical_text_v80(prompt_str).encode("utf-8"),)))

    if record.task_id is not None and record.task_id.strip():
        _add("task_id", sha256_fields_v80("task_id", (record.task_id.strip().encode("utf-8"),)))
    sol = record.metadata.get("solution") if isinstance(record.metadata, Mapping) else None
    if isinstance(sol, str) and sol:
        _add("solution_digest", sha256_fields_v80("solution_norm", (canonical_text_v80(sol).encode("utf-8"),)))
    if templated_prompt is not None:
        _add(
            "templated_prompt_digest",
            sha256_fields_v80("templated_prompt", (canonical_text_v80(templated_prompt).encode("utf-8"),)),
        )
    if post_trunc_prompt is not None:
        _add(
            "post_trunc_prompt_digest",
            sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(post_trunc_prompt).encode("utf-8"),)),
        )
    if source_token_ids is not None:
        _add(
            "source_token_seq_digest",
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(source_token_ids))),
        )
    if prompt_source_token_ids is not None:
        _add(
            "source_token_seq_digest",
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(prompt_source_token_ids))),
        )
    if target_token_ids is not None:
        _add(
            "target_token_seq_digest",
            sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(target_token_ids))),
        )
    if prompt_target_token_ids is not None:
        _add(
            "target_token_seq_digest",
            sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(prompt_target_token_ids))),
        )
    # Parent/augmentation lineage links child to parent under the same protected key space!
    _add("lineage_id", sha256_fields_v80("lineage", (record.record_id.encode("utf-8"),)))
    for pid in record.parent_ids:
        if pid:
            _add("lineage_id", sha256_fields_v80("lineage", (str(pid).encode("utf-8"),)))

    return {k: tuple(sorted(set(v))) for k, v in out.items()}


def assign_component_split_v80(
    component_digest: str,
    cfg: UniversalCalibrationConfigV80,
) -> SplitName:
    """Deterministic SHA-256 bucket split (`Chord.V80.CalibrationCoverage.splitDisjoint`, `§4.5.3`)."""
    digest = sha256_fields_v80(
        "chord-v80-split",
        (
            cfg.split_salt.encode("utf-8"),
            component_digest.encode("ascii"),
        ),
    )
    bucket = int(digest, 16) % cfg.split_modulus
    if bucket < cfg.cal_cut:
        return "cal"
    if bucket < cfg.val_cut:
        return "val"
    return "eval"


def partition_records_disjoint_v80(
    records: Sequence[CalibrationRecordV80],
    cfg: UniversalCalibrationConfigV80,
    *,
    tokenizer_id: str = "default",
    token_seqs_by_record: Mapping[str, Sequence[int]] | None = None,
    target_seqs_by_record: Mapping[str, Sequence[int]] | None = None,
    prompt_token_seqs_by_record: Mapping[str, Sequence[int]] | None = None,
    prompt_target_seqs_by_record: Mapping[str, Sequence[int]] | None = None,
    templated_by_record: Mapping[str, str] | None = None,
    post_trunc_by_record: Mapping[str, str] | None = None,
    external_eval_identities: Mapping[str, Iterable[str]] | None = None,
    explicit_splits: Mapping[str, SplitName] | None = None,
) -> dict[str, Any]:
    """Connected-component union-find split assignment + fail-closed cross-split overlap audit (`§4.5.3–§4.5.4`).

    If `explicit_splits` is supplied, validates those split assignments fail-closed rather than
    reassigning them (used to catch injected cross-split leakage or post-tokenization collisions!).
    """
    rec_list = list(records)
    if not rec_list:
        raise ValueError("records must be non-empty")

    # 1. Extract protected identities per record
    rec_ids: list[str] = []
    seen_rids: set[str] = set()
    id_maps: dict[str, dict[str, tuple[str, ...]]] = {}
    for rec in rec_list:
        if rec.record_id in seen_rids:
            raise ValueError(f"Duplicate record_id in input records: {rec.record_id!r}")
        seen_rids.add(rec.record_id)
        rec_ids.append(rec.record_id)
        id_maps[rec.record_id] = extract_protected_identities_v80(
            rec,
            tokenizer_id=tokenizer_id,
            source_token_ids=None if token_seqs_by_record is None else token_seqs_by_record.get(rec.record_id),
            target_token_ids=None if target_seqs_by_record is None else target_seqs_by_record.get(rec.record_id),
            prompt_source_token_ids=None
            if prompt_token_seqs_by_record is None
            else prompt_token_seqs_by_record.get(rec.record_id),
            prompt_target_token_ids=None
            if prompt_target_seqs_by_record is None
            else prompt_target_seqs_by_record.get(rec.record_id),
            templated_prompt=None if templated_by_record is None else templated_by_record.get(rec.record_id),
            post_trunc_prompt=None if post_trunc_by_record is None else post_trunc_by_record.get(rec.record_id),
        )

    # 2. Union-find over all protected (category, digest) keys
    parent: dict[str, str] = {rid: rid for rid in rec_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    owner: dict[tuple[str, str], str] = {}
    for rid in rec_ids:
        for cat, digests in id_maps[rid].items():
            for d_hex in digests:
                key = (cat, d_hex)
                prev = owner.get(key)
                if prev is None:
                    owner[key] = rid
                else:
                    _union(rid, prev)

    # 3. Group components and assign deterministic split per component
    comp_members: dict[str, list[str]] = {}
    for rid in rec_ids:
        comp_members.setdefault(_find(rid), []).append(rid)

    comp_digest_by_root: dict[str, str] = {}
    rec_split: dict[str, SplitName] = {}
    if explicit_splits is not None:
        for rid in rec_ids:
            sp = explicit_splits.get(rid)
            if sp not in ("cal", "val", "eval"):
                raise ValueError(f"explicit_splits missing or invalid split for {rid!r}: {sp!r}")
            rec_split[rid] = sp
        for root, members in comp_members.items():
            ms = sorted(members)
            comp_digest_by_root[root] = sha256_fields_v80("component", tuple(m.encode("utf-8") for m in ms))
    else:
        for root, members in comp_members.items():
            ms = sorted(members)
            c_dig = sha256_fields_v80("component", tuple(m.encode("utf-8") for m in ms))
            comp_digest_by_root[root] = c_dig
            sp = assign_component_split_v80(c_dig, cfg)
            for m in ms:
                rec_split[m] = sp

    # 4. Fail-closed pairwise overlap audit across ALL checked protected identity classes
    split_sets: dict[SplitName, dict[str, set[str]]] = {"cal": {}, "val": {}, "eval": {}}
    checked_cats: set[str] = set()
    for rid in rec_ids:
        sp = rec_split[rid]
        for cat, digests in id_maps[rid].items():
            checked_cats.add(cat)
            split_sets[sp].setdefault(cat, set()).update(digests)

    if external_eval_identities is not None:
        for cat, digests in external_eval_identities.items():
            checked_cats.add(cat)
            split_sets["eval"].setdefault(cat, set()).update(str(d) for d in digests)

    overlaps: dict[str, dict[str, int]] = {}
    pairwise_disjoint = True
    for cat in sorted(checked_cats):
        s_cal = split_sets["cal"].get(cat, set())
        s_val = split_sets["val"].get(cat, set())
        s_eval = split_sets["eval"].get(cat, set())
        cv = len(s_cal & s_val)
        ce = len(s_cal & s_eval)
        ve = len(s_val & s_eval)
        if cv > 0 or ce > 0 or ve > 0:
            pairwise_disjoint = False
            overlaps[cat] = {"cal_val": cv, "cal_eval": ce, "val_eval": ve}

    # Check repo/file provenance completeness (report limitation honestly if absent!)
    has_repo_prov = all(rec.repo_id is not None for rec in rec_list)
    has_file_prov = all(rec.file_id is not None for rec in rec_list)

    # Bind manifest digest strictly to record content + normalized content + token sequence (`B12`)!
    record_content_digests: dict[str, str] = {}
    for rid in sorted(rec_ids):
        c_raw = id_maps[rid]["file_content_digest"][0]
        c_norm = id_maps[rid]["content_norm_digest"][0]
        c_tok = id_maps[rid]["source_token_seq_digest"][0] if "source_token_seq_digest" in id_maps[rid] else ""
        record_content_digests[rid] = sha256_fields_v80(
            "rec-content-v80",
            (c_raw.encode("ascii"), c_norm.encode("ascii"), c_tok.encode("ascii")),
        )

    manifest_fields = tuple(
        f"{rid}:{rec_split[rid]}:{comp_digest_by_root[_find(rid)]}:{record_content_digests[rid]}".encode()
        for rid in sorted(rec_ids)
    )
    manifest_sha256 = sha256_fields_v80("split-manifest-v80", manifest_fields)

    by_split: dict[SplitName, list[CalibrationRecordV80]] = {"cal": [], "val": [], "eval": []}
    for rec in rec_list:
        by_split[rec_split[rec.record_id]].append(rec)

    return {
        "by_split": by_split,
        "record_split": rec_split,
        "component_count": len(comp_members),
        "components": {comp_digest_by_root[r]: sorted(ms) for r, ms in comp_members.items()},
        "record_content_digests": record_content_digests,
        "pairwise_disjoint": pairwise_disjoint,
        "overlaps": overlaps,
        "protected_identity_classes": sorted(checked_cats),
        "provenance_limitations": {
            "repo_provenance_complete": has_repo_prov,
            "file_provenance_complete": has_file_prov,
        },
        "manifest_sha256": manifest_sha256,
    }


def _collect_external_eval_texts_v80(
    functional_tasks: Sequence[Any] = (),
    niah_probes: Sequence[Any] = (),
    retrieval_probes: Sequence[Any] = (),
) -> tuple[list[tuple[str, bool]], list[str]]:
    """Shared complete external-evaluation text & task-ID collector (`B11`):
    extracts raw task/probe texts, solutions, AND actual consumer-formatted MBPP headers via
    `rc73._format_mbpp_prompt` identically across builder, late code-port adapter, and rollouts."""
    texts: list[tuple[str, bool]] = []
    task_ids: list[str] = []
    _rc73_fmt_mbpp = None
    if functional_tasks:
        try:
            import benchmarks.v7_0_transport.real_code_skill_porting_v73 as _rc73_mod

            _rc73_fmt_mbpp = getattr(_rc73_mod, "_format_mbpp_prompt", None)
        except Exception:
            _rc73_fmt_mbpp = None
    for t_obj in functional_tasks:
        if isinstance(t_obj, Mapping):
            tid_val = t_obj.get("task_id")
            if tid_val is not None:
                task_ids.append(str(tid_val).strip())
            for tkey in ("text", "prompt"):
                tstr = t_obj.get(tkey)
                if isinstance(tstr, str) and tstr.strip():
                    texts.append((tstr, False))
            for skey in ("solution", "code", "reference_solution", "canonical_solution"):
                sstr = t_obj.get(skey)
                if isinstance(sstr, str) and sstr.strip():
                    texts.append((sstr, True))
            if callable(_rc73_fmt_mbpp) and (
                isinstance(t_obj.get("prompt"), str) or isinstance(t_obj.get("text"), str)
            ):
                try:
                    mbpp_hdr, _ = _rc73_fmt_mbpp(t_obj)
                    if isinstance(mbpp_hdr, str) and mbpp_hdr.strip():
                        texts.append((mbpp_hdr, False))
                except Exception:
                    pass
    for prb in tuple(retrieval_probes) + tuple(niah_probes):
        for attr in ("prompt_text", "prompt", "text"):
            p_txt = getattr(prb, attr, None)
            if p_txt is None and isinstance(prb, Mapping):
                p_txt = prb.get(attr)
            if isinstance(p_txt, str) and p_txt.strip():
                texts.append((p_txt, False))
    return texts, task_ids


def _extract_probe_token_rows_v80(probe: Any, *, max_len: int) -> tuple[list[list[int]], list[Tensor]]:
    """Extract token-ID sequences from NIAH / retrieval probes (`B11`, `B18`):
    returns `(host_rows, device_tensors)` with ZERO CUDA->CPU transfers and ZERO `_is_fake_tensor_v80`
    control-flow bypasses! CPU non-fake tensors & Python lists go to `host_rows`; CUDA/fake tensors
    stay on device in `device_tensors` for pure-GPU 93-bit algebraic fingerprint auditing."""
    host_rows: list[list[int]] = []
    dev_tensors: list[Tensor] = []
    for attr in ("prompt_ids", "input_ids", "token_ids"):
        val = getattr(probe, attr, None)
        if val is None and isinstance(probe, Mapping):
            val = probe.get(attr)
        if val is None:
            continue
        if isinstance(val, Tensor):
            if val.device.type == "cpu" and not _is_fake_tensor_v80(val):
                t_cpu = val.detach()
                if t_cpu.ndim == 1:
                    host_rows.append([int(x) for x in t_cpu.tolist()[:max_len]])
                elif t_cpu.ndim == 2:
                    for row in t_cpu.tolist():
                        host_rows.append([int(x) for x in row[:max_len]])
            else:
                dev_tensors.append(val.detach())
        elif isinstance(val, (list, tuple)) and len(val) > 0:
            if isinstance(val[0], (list, tuple)):
                for row in val:
                    host_rows.append([int(x) for x in row[:max_len]])
            else:
                host_rows.append([int(x) for x in val[:max_len]])
    return host_rows, dev_tensors


def _build_external_eval_identities_v80(
    *,
    cfg: UniversalCalibrationConfigV80,
    tokenizer: Any,
    tok_id: str,
    target_tokenizer: Any,
    tgt_tok_id: str | None,
    tgt_vocab_sz: int,
    functional_tasks: Sequence[Any],
    niah_probes: Sequence[Any],
    retrieval_probes: Sequence[Any],
    tokenize_fn: Any,
) -> tuple[dict[str, list[str]], list[list[int]], list[Tensor]]:
    """Build complete external-eval identity digests, token sequences, and device probe tensors (`B11`, `B18`)."""
    ext_eval_ids: dict[str, list[str]] = {}
    tok_ns = tok_id.encode("utf-8")

    def _add_ext_text(tstr: str, *, as_solution: bool = False) -> None:
        norm_s = canonical_text_v80(tstr)
        if as_solution:
            ext_eval_ids.setdefault("solution_digest", []).append(
                sha256_fields_v80("solution_norm", (norm_s.encode("utf-8"),))
            )
            ext_eval_ids.setdefault("content_norm_digest", []).append(
                sha256_fields_v80("content_norm", (norm_s.encode("utf-8"),))
            )
        else:
            ext_eval_ids.setdefault("norm_prompt_digest", []).append(
                sha256_fields_v80("prompt_norm", (norm_s.encode("utf-8"),))
            )
            ext_eval_ids.setdefault("content_norm_digest", []).append(
                sha256_fields_v80("content_norm", (norm_s.encode("utf-8"),))
            )
        e_ids = tokenize_fn(tokenizer, tstr, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        ext_eval_ids.setdefault("source_token_seq_digest", []).append(
            sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(e_ids)))
        )
        pt_h = sha256_fields_v80("post_trunc_full_toks", (tok_ns, _encode_int_seq_bytes(e_ids)))
        ext_eval_ids.setdefault("post_trunc_prompt_digest", []).append(
            sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(pt_h).encode("utf-8"),))
        )
        if target_tokenizer is not None and tgt_tok_id is not None:
            e_t_ids = tokenize_fn(target_tokenizer, tstr, vocab_size=tgt_vocab_sz, max_len=cfg.max_context_tokens)
            ext_eval_ids.setdefault("target_token_seq_digest", []).append(
                sha256_fields_v80("tgt_toks", (tok_ns, _encode_int_seq_bytes(e_t_ids)))
            )

    ext_eval_texts, ext_task_ids = _collect_external_eval_texts_v80(
        functional_tasks=functional_tasks,
        niah_probes=niah_probes,
        retrieval_probes=retrieval_probes,
    )
    ext_eval_tok_seqs: list[list[int]] = []
    for tid_s in ext_task_ids:
        ext_eval_ids.setdefault("task_id", []).append(sha256_fields_v80("task_id", (tid_s.encode("utf-8"),)))
    for tstr, is_sol in ext_eval_texts:
        _add_ext_text(tstr, as_solution=is_sol)
        ext_eval_tok_seqs.append(
            tokenize_fn(tokenizer, tstr, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
        )
        norm_t = canonical_text_v80(tstr)
        if norm_t and norm_t != tstr:
            ext_eval_tok_seqs.append(
                tokenize_fn(tokenizer, norm_t, vocab_size=cfg.vocab_size, max_len=cfg.max_context_tokens)
            )

    probe_device_tensors: list[Tensor] = []
    for prb in tuple(retrieval_probes) + tuple(niah_probes):
        p_host_rows, p_dev_ts = _extract_probe_token_rows_v80(prb, max_len=cfg.max_context_tokens)
        probe_device_tensors.extend(p_dev_ts)
        for p_ids in p_host_rows:
            if p_ids:
                ext_eval_tok_seqs.append(p_ids)
                ext_eval_ids.setdefault("source_token_seq_digest", []).append(
                    sha256_fields_v80("src_toks", (tok_ns, _encode_int_seq_bytes(p_ids)))
                )
                pt_h = sha256_fields_v80("post_trunc_full_toks", (tok_ns, _encode_int_seq_bytes(p_ids)))
                ext_eval_ids.setdefault("post_trunc_prompt_digest", []).append(
                    sha256_fields_v80("post_trunc_prompt", (canonical_text_v80(pt_h).encode("utf-8"),))
                )
    return ext_eval_ids, ext_eval_tok_seqs, probe_device_tensors
