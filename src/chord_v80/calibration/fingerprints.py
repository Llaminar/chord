# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""93-bit pure-GPU algebraic token-row fingerprinting and live split-manifest binding."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from chord_v80.calibration.constants import _FP_PRIMES_V80, _canonicalize_device_v80
from chord_v80.calibration.splits import sha256_fields_v80
from chord_v80.calibration.types import CalibrationTokenBatchV80, UniversalCalibrationBundleV80


def _batch_row_fp_host_v80(toks: Sequence[int]) -> tuple[int, int, int, int]:
    """Deterministic 93-bit algebraic token-sequence fingerprint `(h1, h2, h3, len)` computed on host
    with exact parity to `_batch_row_fp_gpu_v80` (`B12`, `B18`: ZERO GPU->CPU transfers!)."""
    out: list[int] = []
    for p_mod, base in _FP_PRIMES_V80:
        acc = 0
        pw = 1
        for tk in toks:
            acc = (acc + (((int(tk) % p_mod) + 1) * pw) % p_mod) % p_mod
            pw = (pw * base) % p_mod
        out.append(acc)
    out.append(len(toks))
    return (out[0], out[1], out[2], out[3])


@torch.no_grad()
def _tensor_rows_fp_gpu_v80(
    tokens: Tensor,
    *,
    valid_mask: Tensor | None = None,
    max_len: int | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """Compute exact `[B, 4]` int64 93-bit algebraic fingerprints `(h1, h2, h3, valid_len)` 100% ON
    DEVICE for any 1D/2D token tensor with optional validity mask & max-length truncation (`B12`, `B18`:
    ZERO `.to('cpu')`, ZERO `.item()`, ZERO int64 overflow for any `T <= 2^31`!)."""
    dev = tokens.device if device is None else _canonicalize_device_v80(device)
    t2d = tokens.to(device=dev, dtype=torch.int64)
    if t2d.ndim == 1:
        t2d = t2d.unsqueeze(0)
    elif t2d.ndim != 2:
        t2d = t2d.reshape(1, -1)
    if valid_mask is None:
        v2d = torch.ones_like(t2d, dtype=torch.bool)
    else:
        v2d = valid_mask.to(device=dev, dtype=torch.bool)
        if v2d.ndim == 1:
            v2d = v2d.unsqueeze(0)
        if v2d.shape != t2d.shape:
            v2d = v2d.reshape(t2d.shape)
    pos_raw = v2d.to(dtype=torch.int64).cumsum(dim=1) - 1
    if max_len is not None:
        v2d = v2d & (pos_raw < int(max_len))
    t_len = int(t2d.shape[1])
    eff_max_p = max(1, min(t_len, int(max_len)) if max_len is not None else t_len)
    pos = pos_raw.clamp(0, eff_max_p - 1)
    cols: list[Tensor] = []
    for p_mod, base in _FP_PRIMES_V80:
        pows: list[int] = [1] * eff_max_p
        pw = 1
        for i in range(eff_max_p):
            pows[i] = pw
            pw = (pw * base) % p_mod
        pow_t = torch.tensor(pows, device=dev, dtype=torch.int64)
        w = pow_t.index_select(0, pos.reshape(-1)).reshape(pos.shape)
        tok_v = torch.where(v2d, t2d.remainder(p_mod) + 1, torch.zeros_like(t2d))
        h = (tok_v * w).remainder(p_mod).sum(dim=1).remainder(p_mod)
        cols.append(h)
    cols.append(v2d.to(dtype=torch.int64).sum(dim=1))
    return torch.stack(cols, dim=-1)


@torch.no_grad()
def _batch_row_fp_gpu_v80(batch: CalibrationTokenBatchV80) -> Tensor:
    """Compute exact `[B, 4]` int64 fingerprints `(h1, h2, h3, valid_len)` 100% ON DEVICE from
    `(batch.input_ids, batch.doc_ids > 0)` (`B12`, `B18`: ZERO `.to('cpu')`, ZERO `.item()`!)."""
    return _tensor_rows_fp_gpu_v80(batch.input_ids, valid_mask=(batch.doc_ids > 0))


@torch.no_grad()
def _collect_batches_fp_gpu_v80(
    batches: Sequence[CalibrationTokenBatchV80],
    device: torch.device,
) -> tuple[list[str], Tensor]:
    """Collect `(record_ids, [N, 4] int64 fingerprints)` across a sequence of batches 100% ON DEVICE."""
    rids: list[str] = []
    fps: list[Tensor] = []
    for b in batches:
        rids.extend(b.record_ids)
        fps.append(_batch_row_fp_gpu_v80(b).to(device=device, dtype=torch.int64))
    if not fps:
        return [], torch.empty((0, 4), device=device, dtype=torch.int64)
    return rids, torch.cat(fps, dim=0)


@torch.no_grad()
def _fp_sets_disjoint_gpu_v80(fp_a: Tensor, fp_b: Tensor, *, ignore_zero_len: bool = False) -> Tensor:
    """Return 0-D bool tensor True iff NO row in `fp_a [Na, 4]` equals any row in `fp_b [Nb, 4]` (100% GPU)."""
    dev = fp_a.device
    if int(fp_a.shape[0]) == 0 or int(fp_b.shape[0]) == 0:
        return torch.ones((), device=dev, dtype=torch.bool)
    chunk = 256
    any_eq = torch.zeros((), device=dev, dtype=torch.bool)
    n_a = int(fp_a.shape[0])
    b_nonempty = (
        (fp_b[:, 3] > 0) if ignore_zero_len else torch.ones((int(fp_b.shape[0]),), device=dev, dtype=torch.bool)
    )
    for st in range(0, n_a, chunk):
        fa = fp_a[st : st + chunk]
        a_ne = (fa[:, 3] > 0) if ignore_zero_len else torch.ones((int(fa.shape[0]),), device=dev, dtype=torch.bool)
        eq_mat = (fa.unsqueeze(1) == fp_b.unsqueeze(0)).all(dim=-1) & a_ne.unsqueeze(1) & b_nonempty.unsqueeze(0)
        any_eq = any_eq | eq_mat.any()
    return ~any_eq


@torch.no_grad()
def _verify_split_manifest_integrity_v80(bundle: UniversalCalibrationBundleV80) -> tuple[bool, Tensor]:
    """Fail-closed verification of `bundle.split_manifest` integrity & live GPU batch binding (`B12`, `B18`):
    returns `(host_ok: bool, live_ok_gpu: 0-D bool Tensor)` with ZERO CUDA->CPU transfers!
    Verifies `pairwise_disjoint`, empty `overlaps`, recomputed `manifest_sha256` + `bundle_content_sha256`,
    provenance cross-binding (blocks manifest transplant!), live on-device token-sequence fingerprints
    across `cal`/`val`/`eval`/`ref` (blocks token swapping & `ref_batches` substitution!),
    and strict live pairwise disjointness across splits."""
    cal_bs = [b for bs in bundle.cal_batches.values() for b in bs]
    val_bs = [b for bs in bundle.val_batches.values() for b in bs]
    eval_bs = [b for bs in bundle.eval_batches.values() for b in bs]
    ref_bs = list(bundle.ref_batches)
    dev = cal_bs[0].input_ids.device if cal_bs else _canonicalize_device_v80(bundle.cfg.device)
    false_t = torch.zeros((), device=dev, dtype=torch.bool)

    man = bundle.split_manifest
    if not isinstance(man, Mapping):
        return False, false_t
    if man.get("pairwise_disjoint") is not True:
        return False, false_t
    if not bundle.rollout_token_disjoint:
        return False, false_t
    overlaps = man.get("overlaps")
    if not isinstance(overlaps, Mapping) or len(overlaps) > 0:
        return False, false_t
    rec_split = man.get("record_split")
    comps = man.get("components")
    content_digs = man.get("record_content_digests")
    man_sha = man.get("manifest_sha256")
    row_digs_man = man.get("batch_row_token_digests")
    row_fps_man = man.get("batch_row_fingerprints")
    bundle_sha_man = man.get("bundle_content_sha256")
    if (
        not isinstance(rec_split, Mapping)
        or not isinstance(comps, Mapping)
        or not isinstance(content_digs, Mapping)
        or not isinstance(man_sha, str)
        or len(man_sha) != 64
        or not isinstance(row_digs_man, Mapping)
        or not isinstance(row_fps_man, Mapping)
        or not isinstance(bundle_sha_man, str)
        or len(bundle_sha_man) != 64
    ):
        return False, false_t
    # Provenance consistency (blocks transplanting a valid manifest from another build!)
    if bundle.provenance.get("split_manifest_sha256") != man_sha:
        return False, false_t
    if bundle.provenance.get("bundle_content_sha256") != bundle_sha_man:
        return False, false_t

    # Recompute `manifest_sha256` from record splits, components, and content digests
    rec_to_comp: dict[str, str] = {}
    for c_dig, members in comps.items():
        if not isinstance(c_dig, str) or not isinstance(members, (list, tuple)):
            return False, false_t
        for m in members:
            if not isinstance(m, str) or m in rec_to_comp:
                return False, false_t
            rec_to_comp[m] = c_dig
    if set(rec_to_comp.keys()) != set(rec_split.keys()) or set(content_digs.keys()) != set(rec_split.keys()):
        return False, false_t
    fields: list[bytes] = []
    for rid in sorted(rec_split.keys()):
        sp = rec_split[rid]
        cd = content_digs[rid]
        if sp not in ("cal", "val", "eval") or not isinstance(cd, str) or len(cd) != 64:
            return False, false_t
        fields.append(f"{rid}:{sp}:{rec_to_comp[rid]}:{cd}".encode())
    if sha256_fields_v80("split-manifest-v80", tuple(fields)) != man_sha:
        return False, false_t

    # Recompute `bundle_content_sha256` from frozen `batch_row_token_digests` + `batch_row_fingerprints`
    bind_fields: list[bytes] = [man_sha.encode("ascii")]
    for sp_nm in ("cal", "val", "eval", "ref"):
        sp_map = row_digs_man.get(sp_nm)
        fp_map = row_fps_man.get(sp_nm)
        if not isinstance(sp_map, Mapping) or len(sp_map) == 0 or not isinstance(fp_map, Mapping):
            return False, false_t
        if set(sp_map.keys()) != set(fp_map.keys()):
            return False, false_t
        for rid_k in sorted(sp_map.keys()):
            dv = sp_map[rid_k]
            fp_v = fp_map[rid_k]
            if (
                not isinstance(rid_k, str)
                or not isinstance(dv, str)
                or len(dv) != 64
                or not isinstance(fp_v, (list, tuple))
                or len(fp_v) != 4
            ):
                return False, false_t
            bind_fields.append(
                f"{sp_nm}:{rid_k}:{dv}:{int(fp_v[0])}:{int(fp_v[1])}:{int(fp_v[2])}:{int(fp_v[3])}".encode()
            )
    if sha256_fields_v80("bundle-content-v80", tuple(bind_fields)) != bundle_sha_man:
        return False, false_t

    # Check batch record IDs (host)
    cal_rids_l, fp_cal = _collect_batches_fp_gpu_v80(cal_bs, dev)
    val_rids_l, fp_val = _collect_batches_fp_gpu_v80(val_bs, dev)
    eval_rids_l, fp_eval = _collect_batches_fp_gpu_v80(eval_bs, dev)
    ref_rids_l, fp_ref = _collect_batches_fp_gpu_v80(ref_bs, dev)
    cal_rids, val_rids, eval_rids = set(cal_rids_l), set(val_rids_l), set(eval_rids_l)
    if (cal_rids & val_rids) or (cal_rids & eval_rids) or (val_rids & eval_rids):
        return False, false_t
    if (
        len(cal_rids_l) != len(cal_rids)
        or len(val_rids_l) != len(val_rids)
        or len(eval_rids_l) != len(eval_rids)
        or cal_rids != set(row_fps_man["cal"].keys())
        or val_rids != set(row_fps_man["val"].keys())
        or eval_rids != set(row_fps_man["eval"].keys())
    ):
        return False, false_t
    # B12: Unconditionally require complete frozen `ref_batches` membership (NO empty-ref bypass!)
    if (
        len(ref_rids_l) == 0
        or len(ref_rids_l) != len(set(ref_rids_l))
        or set(ref_rids_l) != set(row_fps_man["ref"].keys())
    ):
        return False, false_t
    if any(rec_split.get(r) != "cal" for r in cal_rids):
        return False, false_t
    if any(rec_split.get(r) != "val" for r in val_rids):
        return False, false_t
    if any(rec_split.get(r) != "eval" for r in eval_rids):
        return False, false_t

    # 100% pure-GPU live token-sequence binding & pairwise disjointness (ZERO `.to("cpu")`!)
    exp_cal = torch.tensor([list(row_fps_man["cal"][r]) for r in cal_rids_l], device=dev, dtype=torch.int64)
    exp_val = torch.tensor([list(row_fps_man["val"][r]) for r in val_rids_l], device=dev, dtype=torch.int64)
    exp_eval = torch.tensor([list(row_fps_man["eval"][r]) for r in eval_rids_l], device=dev, dtype=torch.int64)
    exp_ref = torch.tensor([list(row_fps_man["ref"][r]) for r in ref_rids_l], device=dev, dtype=torch.int64)
    live_ok = (
        (fp_cal == exp_cal).all()
        & (fp_val == exp_val).all()
        & (fp_eval == exp_eval).all()
        & (fp_ref == exp_ref).all()
        & _fp_sets_disjoint_gpu_v80(fp_ref, fp_val)
        & _fp_sets_disjoint_gpu_v80(fp_ref, fp_eval)
        & _fp_sets_disjoint_gpu_v80(fp_cal, fp_val)
        & _fp_sets_disjoint_gpu_v80(fp_cal, fp_eval)
        & _fp_sets_disjoint_gpu_v80(fp_val, fp_eval)
    )
    if bundle.rollout_token_disjoint_ok is not None:
        live_ok = live_ok & bundle.rollout_token_disjoint_ok.to(device=dev, dtype=torch.bool)
    return True, live_ok
