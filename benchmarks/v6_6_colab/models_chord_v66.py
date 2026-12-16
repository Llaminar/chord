# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6: Multimodal + Unified Semantic Evidence + Reversible Q30 Architecture.

Strict 1-to-1 PyTorch implementation of the Lean 4 v6.6 specification
(`Chord/SemanticPagingV66.lean` and `Chord/MultimodalAndSemanticV66.lean`,
2,269 verified declarations, `trustLevel = 0`, zero `sorry`):

  1. Immutable `MultimodalBatchMeta` (`PreparedMultimodalInput` in Lean):
     decouples `states()`, `_compute_v0()`, `advance()`, and `invert()` completely from
     `self.emb(ids)`. Supports arbitrary packed multi-document text+image streams while
     offering a zero-overhead `model(ids)` wrapper for pure-text tasks.
  2. External `BidirectionalVisionStemV66` (strictly outside reversible Q30 rails):
     2D patchify + separable 2D positional embeddings + compact bidirectional ViT block(s)
     emitting BOTH:
       (a) compressed summary tokens normalized via stabilized RMSNorm to init scale `0.02`
           (`|coord| <= 0.32 << 128`, exact `400x` packed Q30 headroom), and
       (b) full high-resolution patch features into the shared external `FineEvidenceMemory`.
  3. `MixerV66` with full completed-event & multi-document isolation:
     - Document-masked width-4 causal ShortConv (`docMaskedShortConv_local`).
     - Document & completed-event masked `W=24` Window attention (`docMaskedWindow_local`).
     - Protected Householder Delta (`segmentedDeltaFrom_eq_deltaFrom_masked`,
       `protectedEffectiveGates`): explicit pre-read document reset (`q_eff=0, a_eff=0`
       taking strict precedence over identity hold) + exact `(a=1, beta=0)` identity holds
       on protected instruction heads across media spans + segmented lag-1 support.
     - Pre-truncation typed lexical `SuffixCopyPointerV66` (`typedGpuSuffixPlan_eq_spec`,
       `typedContextValid`, `v66MixerPointer_local`) + document-segmented frozen media
       lexical retention clock (`frozen_lex_clock_over_media_span`).
  4. Unified Terminal `SemanticEvidenceHeadV66` (strictly outside `invert()`):
     modality-aware `(W_Q^m, W_K^m, W_V^m)`, learned inverse temperature `tau = exp(log_tau)`,
     positive null weight `u = exp(null_logit) > 0`, `SoftBall` payload bounding,
     multi-read (`K_read=4`) + zero-init nonlinear terminal fusion MLP
     (`terminalFusedLogits`), plus exact `DeepTerminalCopyReadoutV66`.
     Supports BOTH `semantic_mode="dense"` (exact visible positive retrieval + grounding
     supervision) AND `semantic_mode="paged"` (actual geometric page partition, box+ball
     envelope `[l_c, h_c]`, capped midpoint proxy, weighted Jensen `Z_lb`, and computable
     Euclidean error certificate `||y_paged - y_dense||_2 <= min(2M, 2M * E_tail / Z_lb)`)
     sharing 100% identical weights!
  5. Checked lossless FP16 shared-residue Q30 lattice rails (`9 B/elem` packed, `0`-bit-flip
     `invert()`) with full parameter/buffer/metadata version-checked replay.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import hmac
import json
import math
import os
import struct
import sys
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V64_DIR, V65_DIR, V66_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v61 as v61  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v64 as v64  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402
import optim_chord_v66 as opt66  # noqa: E402


CAP = v65.CAP
BETA_MAX = v65.BETA_MAX
LATTICE_SCALE = v65.LATTICE_SCALE
PACK_BITS = v65.PACK_BITS
SLOT_MASK = v65.SLOT_MASK
MAX_SEQ_LEN = v65.MAX_SEQ_LEN
SUFFIX_LANE_BITS = v65.SUFFIX_LANE_BITS
MAX_VOCAB = v65.MAX_VOCAB

MODALITY_TEXT = 0
MODALITY_IMAGE = 1
MODALITY_AUDIO = 2


def _autocast_disabled(device: torch.device):
    """Device-aware autocast disable context (covers BOTH CUDA and CPU FP16/BF16 autocast!)."""
    return torch.amp.autocast(device_type=device.type, enabled=False)


# ---------------- 1. Immutable Multimodal Metadata & Fine Evidence Memory ----------------

_I64_MAX = (1 << 63) - 1
_I64_MIN = -(1 << 63)


def _select_v66(x: torch.Tensor, positions) -> torch.Tensor:
    """Batch-safe position selector supporting None, int, slice, list/tuple, 1D [B], and 2D [B, Q] tensors."""
    if positions is None:
        return x
    if isinstance(positions, (int, slice, tuple, list)):
        return x[:, positions]
    if isinstance(positions, torch.Tensor):
        if positions.dtype == torch.bool or positions.is_floating_point() or positions.is_complex():
            raise TypeError(f"Tensor positions must have integer dtype, got {positions.dtype}")
        pos_i64 = positions.to(device=x.device, dtype=torch.int64)
        if pos_i64.ndim == 0:
            return x[:, int(pos_i64.item())]
        if pos_i64.ndim == 1:
            if pos_i64.size(0) != x.size(0):
                raise ValueError(f"1D tensor positions length {pos_i64.size(0)} must match batch size {x.size(0)}")
            return x[torch.arange(x.size(0), device=x.device), pos_i64]
        if pos_i64.ndim == 2:
            if pos_i64.size(0) != x.size(0):
                raise ValueError(f"2D tensor positions batch {pos_i64.size(0)} must match batch size {x.size(0)}")
            return x[torch.arange(x.size(0), device=x.device).unsqueeze(1), pos_i64]
        raise ValueError(f"Unsupported tensor positions ndim={pos_i64.ndim}; expected 0, 1, or 2")
    raise TypeError(f"Unsupported positions type {type(positions).__name__}")


def _quantize_q30_checked(x: torch.Tensor) -> torch.Tensor:
    """Exact checked Q30 quantization preserving FP64 precision through rounding (closes R8-P6!).

    Matches Lean `checkedRoundQ30_exact` (half-unit rounding bound across FP16, BF16, FP32, & FP64):
    e.g., FP64 `0.5 + 2^-30` rounds cleanly to exact `536870913` instead of losing 1 Q30 unit via FP32 cast.
    """
    scaled = x.double() * float(LATTICE_SCALE)
    if scaled.numel() > 0:
        bad = (~torch.isfinite(scaled)) | (scaled.abs() >= float(v65.QUANT_MAX_ABS_SCALED))
        if bool(bad.any().item()):
            raise FloatingPointError(
                "Nonfinite or out-of-range activation encountered before Q30 lattice quantization"
            )
    return scaled.round().to(torch.int64)


def _checked_i64_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact signed int64 addition raising OverflowError on wraparound (matches Lean `Int64AddInRange`!)."""
    ovf = ((b > 0) & (a > (_I64_MAX - b))) | ((b < 0) & (a < (_I64_MIN - b)))
    if bool(ovf.any().item()):
        raise OverflowError("Signed int64 Q30 rail addition overflow (would wrap around 2^64)")
    return a + b


def _checked_i64_sub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact signed int64 subtraction raising OverflowError on wraparound (safe even for b == INT64_MIN!)."""
    ovf = ((b < 0) & (a > (_I64_MAX + b))) | ((b > 0) & (a < (_I64_MIN + b)))
    if bool(ovf.any().item()):
        raise OverflowError("Signed int64 Q30 rail subtraction overflow (would wrap around 2^64)")
    return a - b


def _checked_update_packed_rail(pair: v65.PackedRailPair, rail_key: str, q_inc: torch.Tensor, sign: int) -> v65.PackedRailPair:
    """Checked signed-int64 wrapper around `v65.update_packed_rail` (closes R5-L2 & INT64_MIN sub edge case!)."""
    dst_q = v65.unpack_rail(pair, rail_key)
    if sign == 1:
        _checked_i64_add(dst_q, q_inc)
    elif sign == -1:
        _checked_i64_sub(dst_q, q_inc)
    else:
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    return v65.update_packed_rail(pair, rail_key, q_inc, sign=sign)


_FINE_MEM_HMAC_KEY: bytes = os.urandom(32)


def _tensor_fingerprint(t: torch.Tensor) -> tuple:
    """Exact bitwise content digest immune to `.detach()`, `.clone()`, and same-shape transplants (closes R6-P1!)."""
    if t.is_cuda:
        raw_u8 = t.detach().contiguous().reshape(-1).view(torch.uint8)
        nbytes = int(raw_u8.numel())
        if nbytes == 0:
            return (tuple(t.shape), t.dtype, b"\x00" * 32)
        rem = nbytes & 7
        if rem != 0:
            raw_u8 = F.pad(raw_u8, (0, 8 - rem), value=0)
        w = raw_u8.view(torch.int64)
        idx = torch.arange(1, int(w.numel()) + 1, device=t.device, dtype=torch.int64)
        # 4 independent SplitMix64-style position-mixed lanes (256-bit GPU-resident content digest; 32-byte D2H)
        def _mix_lane(c_pos: int, c_m1: int, c_m2: int) -> torch.Tensor:
            z = w.bitwise_xor(idx * c_pos) * c_m1
            z = z.bitwise_xor(z.bitwise_right_shift(30).bitwise_and(0x3FFFFFFFF)) * c_m2
            z = z.bitwise_xor(z.bitwise_right_shift(31).bitwise_and(0x1FFFFFFFF))
            return z.sum(dtype=torch.int64)
        h = torch.stack((
            _mix_lane(-7046029254386353131, -4658895280553007687, -7723592293110705685),
            _mix_lane(6364136223846793005, -2792038927512679923, 2862933555777941757),
            _mix_lane(3202034522624059733, -4417276706812531889, 7664345821815920749),
            _mix_lane(-3919002153084376731, 614540362697595703, -2451843235050473931),
        ))
        return (tuple(t.shape), t.dtype, h.cpu().numpy().tobytes())
    raw = t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
    return (tuple(t.shape), t.dtype, hashlib.blake2b(raw, digest_size=16).digest())


def _compute_fine_mem_seal(
    feats: torch.Tensor,
    pos_yx: torch.Tensor | None,
    doc_id: torch.Tensor,
    event_id: torch.Tensor,
    modality: torch.Tensor,
    valid: torch.Tensor,
) -> bytes:
    """Unforgeable process-keyed HMAC-SHA256 seal binding all 6 FineEvidenceMemory tensors together (closes R7-P1!)."""
    mac = hmac.new(_FINE_MEM_HMAC_KEY, b"chord_v66_fine_mem_v1", hashlib.sha256)
    for tag, t in (
        (b"feats", feats),
        (b"pos_yx", pos_yx),
        (b"doc_id", doc_id),
        (b"event_id", event_id),
        (b"modality", modality),
        (b"valid", valid),
    ):
        mac.update(tag)
        if t is None:
            mac.update(b":NONE:")
        else:
            shape, dtype, dig = _tensor_fingerprint(t)
            mac.update(f":{shape}:{dtype}:".encode("ascii"))
            mac.update(dig)
    return mac.digest()


def _verify_fine_mem_seal(fm: FineEvidenceMemory) -> None:
    """Verify complete sealed origin provenance + unforgeable HMAC seal on `FineEvidenceMemory`."""
    if fm._origin_digest is not None and _tensor_fingerprint(fm.feats) != fm._origin_digest:
        raise ValueError("fine_mem provenance tampered: feats content does not match sealed _origin_digest")
    if (
        not fm._origin_sealed
        or fm._origin_digest is None
        or fm._origin_seal is None
        or not isinstance(fm._origin_seal, bytes)
        or fm._origin_provenance is None
        or len(fm._origin_provenance) != 3
    ):
        raise ValueError(
            "Untrusted FineEvidenceMemory without complete sealed origin provenance; "
            "construct via prepare_text_and_image(), FineEvidenceMemory.concat(), "
            "or FineEvidenceMemory.from_trusted_external()"
        )
    o_doc, o_ev, o_mod = fm._origin_provenance
    if not (
        _tensor_exact_match(fm.doc_id, o_doc)
        and _tensor_exact_match(fm.event_id, o_ev)
        and _tensor_exact_match(fm.modality, o_mod)
    ):
        raise ValueError("fine_mem provenance tampered: (doc_id, event_id, modality) modified after origin sealing")
    expected_seal = _compute_fine_mem_seal(fm.feats, fm.pos_yx, fm.doc_id, fm.event_id, fm.modality, fm.valid)
    if not hmac.compare_digest(fm._origin_seal, expected_seal):
        raise ValueError("fine_mem provenance tampered: origin HMAC seal mismatch")


@dataclass(frozen=True)
class FineEvidenceMemory:
    """External fine-resolution visual/audio patch memory strictly outside reversible Q30 rails.

    Every instance accepted by `validate_schedule_meta` MUST carry a complete origin seal created via:
      - `ChordV66.prepare_text_and_image(...)`,
      - `FineEvidenceMemory.concat(...)` (preserves independently established image boundaries), or
      - `FineEvidenceMemory.from_trusted_external(...)` (explicit trusted external evidence import).
    """
    feats: torch.Tensor       # [B, M, D_fine]
    doc_id: torch.Tensor      # [B, M] int64
    event_id: torch.Tensor    # [B, M] int64
    modality: torch.Tensor    # [B, M] int64 (1 = image, 2 = audio)
    valid: torch.Tensor       # [B, M] bool
    pos_yx: torch.Tensor | None = None  # [B, M, 2] float32 normalized (y, x) in [0, 1]
    # Private origin seal (unforgeable process-keyed HMAC; immune to eviction, slice retagging & field transplants!)
    _origin_feats_id: int | None = None
    _origin_digest: tuple | None = None
    _origin_provenance: tuple | None = None
    _origin_seal: bytes | None = None
    _origin_sealed: bool = False
    _trusted_external: bool = False

    @classmethod
    def from_trusted_external(
        cls,
        feats: torch.Tensor,
        doc_id: torch.Tensor,
        event_id: torch.Tensor,
        modality: torch.Tensor,
        valid: torch.Tensor,
        pos_yx: torch.Tensor | None = None,
    ) -> FineEvidenceMemory:
        """Explicit trusted constructor for externally supplied fine evidence (closes R6-P1 & R7-P1!)."""
        d_c = doc_id.detach().clone()
        e_c = event_id.detach().clone()
        m_c = modality.detach().clone()
        v_c = valid.detach().clone()
        return cls(
            feats=feats,
            doc_id=d_c,
            event_id=e_c,
            modality=m_c,
            valid=v_c,
            pos_yx=pos_yx,
            _origin_feats_id=id(feats),
            _origin_digest=_tensor_fingerprint(feats),
            _origin_provenance=(d_c.clone(), e_c.clone(), m_c.clone()),
            _origin_seal=_compute_fine_mem_seal(feats, pos_yx, d_c, e_c, m_c, v_c),
            _origin_sealed=True,
            _trusted_external=True,
        )

    @classmethod
    def concat(cls, mems: list[FineEvidenceMemory] | tuple[FineEvidenceMemory, ...]) -> FineEvidenceMemory:
        """Concatenate sealed `FineEvidenceMemory` objects while preserving independent origin boundaries (closes R7-P1!)."""
        if not mems:
            raise ValueError("FineEvidenceMemory.concat requires at least one FineEvidenceMemory")
        for idx, fm in enumerate(mems):
            try:
                _verify_fine_mem_seal(fm)
            except ValueError as exc:
                raise ValueError(f"FineEvidenceMemory.concat input {idx} invalid: {exc}") from exc
        feats = torch.cat([fm.feats for fm in mems], dim=1)
        doc_id = torch.cat([fm.doc_id.detach().clone() for fm in mems], dim=1)
        event_id = torch.cat([fm.event_id.detach().clone() for fm in mems], dim=1)
        modality = torch.cat([fm.modality.detach().clone() for fm in mems], dim=1)
        valid = torch.cat([fm.valid.detach().clone() for fm in mems], dim=1)
        if all(fm.pos_yx is None for fm in mems):
            pos_yx = None
        elif all(fm.pos_yx is not None for fm in mems):
            pos_yx = torch.cat([fm.pos_yx for fm in mems], dim=1)
        else:
            raise ValueError("FineEvidenceMemory.concat inputs must either all have pos_yx or all have pos_yx=None")
        return cls(
            feats=feats,
            doc_id=doc_id,
            event_id=event_id,
            modality=modality,
            valid=valid,
            pos_yx=pos_yx,
            _origin_feats_id=id(feats),
            _origin_digest=_tensor_fingerprint(feats),
            _origin_provenance=(doc_id.clone(), event_id.clone(), modality.clone()),
            _origin_seal=_compute_fine_mem_seal(feats, pos_yx, doc_id, event_id, modality, valid),
            _origin_sealed=True,
            _trusted_external=all(fm._trusted_external for fm in mems),
        )


@dataclass(frozen=True)
class MultimodalBatchMeta:
    """Immutable prepared multimodal stream bundle matching Lean `PreparedMultimodalInput`."""
    lexical_id: torch.Tensor  # [B, N] int64 (valid token ID where is_lex=True, else 0)
    is_lex: torch.Tensor      # [B, N] bool
    modality: torch.Tensor    # [B, N] int64 (0=text, 1=image, 2=audio)
    doc_id: torch.Tensor      # [B, N] int64 (contiguous per packed doc)
    event_id: torch.Tensor    # [B, N] int64 (completed event within doc; singleton for text)
    span_id: torch.Tensor     # [B, N] int64 (unique span ID)
    route: torch.Tensor | None = None
    fine_mem: FineEvidenceMemory | None = None
    _verified_order: int | None = None
    _verified_vocab: int | None = None
    _verified_route: bool = False
    _verified_snapshot: tuple | None = None


def _capture_meta_snapshot(meta: MultimodalBatchMeta) -> tuple:
    """Capture private detached clones + structural signatures of ALL schedule & fine-memory metadata.

    Unlike tensor `_version` counters, content comparison against private detached clones:
      - Works cleanly inside `torch.inference_mode()` (zero `_version` access!),
      - Detects `dataclasses.replace(meta, doc_id=...)` even when the new tensor has version 0,
      - Detects NumPy alias mutations (`meta.doc_id.numpy()[...] = ...`),
      - Covers external `fine_mem` discrete metadata AND `feats`/`pos_yx` shape/dtype/device (closes R5-P3)!
    """
    def _snap(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.detach().clone()

    fm = meta.fine_mem
    fm_snap = (
        None
        if fm is None
        else (
            _snap(fm.doc_id),
            _snap(fm.event_id),
            _snap(fm.modality),
            _snap(fm.valid),
            _tensor_fingerprint(fm.feats),
            fm.feats.device,
            None if fm.pos_yx is None else (_tensor_fingerprint(fm.pos_yx), fm.pos_yx.device),
            fm._origin_digest,
            bool(fm._origin_sealed),
            bool(fm._trusted_external),
            None
            if fm._origin_provenance is None
            else tuple(_snap(t) for t in fm._origin_provenance),
            fm._origin_seal,
        )
    )
    return (
        _snap(meta.lexical_id),
        _snap(meta.is_lex),
        _snap(meta.modality),
        _snap(meta.doc_id),
        _snap(meta.event_id),
        _snap(meta.span_id),
        _snap(meta.route),
        fm_snap,
    )


def _tensor_exact_match(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a.device != b.device or a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a, b))


def _snapshot_matches_meta(snap: tuple, meta: MultimodalBatchMeta) -> bool:
    s_lex_id, s_is_lex, s_mod, s_doc, s_ev, s_sp, s_route, s_fm = snap
    if not (
        _tensor_exact_match(meta.lexical_id, s_lex_id)
        and _tensor_exact_match(meta.is_lex, s_is_lex)
        and _tensor_exact_match(meta.modality, s_mod)
        and _tensor_exact_match(meta.doc_id, s_doc)
        and _tensor_exact_match(meta.event_id, s_ev)
        and _tensor_exact_match(meta.span_id, s_sp)
        and _tensor_exact_match(meta.route, s_route)
    ):
        return False
    fm = meta.fine_mem
    if fm is None or s_fm is None:
        return fm is None and s_fm is None
    pos_sig = None if fm.pos_yx is None else (_tensor_fingerprint(fm.pos_yx), fm.pos_yx.device)
    if not (
        _tensor_exact_match(fm.doc_id, s_fm[0])
        and _tensor_exact_match(fm.event_id, s_fm[1])
        and _tensor_exact_match(fm.modality, s_fm[2])
        and _tensor_exact_match(fm.valid, s_fm[3])
        and _tensor_fingerprint(fm.feats) == s_fm[4]
        and fm.feats.device == s_fm[5]
        and pos_sig == s_fm[6]
        and fm._origin_digest == s_fm[7]
        and bool(fm._origin_sealed) == s_fm[8]
        and bool(fm._trusted_external) == s_fm[9]
        and fm._origin_seal == s_fm[11]
    ):
        return False
    if fm._origin_provenance is None or s_fm[10] is None:
        return fm._origin_provenance is None and s_fm[10] is None
    if len(fm._origin_provenance) != 3 or len(s_fm[10]) != 3:
        return False
    return all(_tensor_exact_match(a, b) for a, b in zip(fm._origin_provenance, s_fm[10]))


def _is_meta_fast_verified(
    meta: MultimodalBatchMeta,
    max_order: int,
    vocab: int | None,
    require_route: bool = True,
) -> bool:
    snap = meta._verified_snapshot
    if snap is None or meta._verified_order != int(max_order):
        return False
    if vocab is not None and (meta._verified_vocab is None or meta._verified_vocab > int(vocab)):
        return False
    # Never accept an unverified route as fast-verified (closes R5-P1 & M2!)
    if require_route and (meta.route is None or not meta._verified_route):
        return False
    if meta.route is not None and not meta._verified_route:
        return False
    return _snapshot_matches_meta(snap, meta)


def _clone_meta_schedule(meta: MultimodalBatchMeta, route: torch.Tensor | None) -> MultimodalBatchMeta:
    """Return a copy of `meta` owning freshly cloned discrete schedule tensors (immune to caller NumPy alias writes!)."""
    fm = meta.fine_mem
    if fm is not None:
        fm = FineEvidenceMemory(
            feats=fm.feats,
            doc_id=fm.doc_id.detach().clone(),
            event_id=fm.event_id.detach().clone(),
            modality=fm.modality.detach().clone(),
            valid=fm.valid.detach().clone(),
            pos_yx=fm.pos_yx,
            _origin_feats_id=fm._origin_feats_id,
            _origin_digest=fm._origin_digest,
            _origin_provenance=fm._origin_provenance,
            _origin_seal=fm._origin_seal,
            _origin_sealed=fm._origin_sealed,
            _trusted_external=fm._trusted_external,
        )
    return MultimodalBatchMeta(
        lexical_id=meta.lexical_id.detach().clone(),
        is_lex=meta.is_lex.detach().clone(),
        modality=meta.modality.detach().clone(),
        doc_id=meta.doc_id.detach().clone(),
        event_id=meta.event_id.detach().clone(),
        span_id=meta.span_id.detach().clone(),
        route=None if route is None else route.detach().clone(),
        fine_mem=fm,
    )


def _seal_meta(
    meta: MultimodalBatchMeta,
    max_order: int,
    vocab: int | None,
    route: torch.Tensor | None,
    *,
    route_verified: bool = False,
) -> MultimodalBatchMeta:
    eff_vocab = MAX_VOCAB if vocab is None else min(MAX_VOCAB, int(vocab))
    cloned = _clone_meta_schedule(meta, route=route)
    r_ver = bool(route_verified and cloned.route is not None)
    return MultimodalBatchMeta(
        lexical_id=cloned.lexical_id,
        is_lex=cloned.is_lex,
        modality=cloned.modality,
        doc_id=cloned.doc_id,
        event_id=cloned.event_id,
        span_id=cloned.span_id,
        route=cloned.route,
        fine_mem=cloned.fine_mem,
        _verified_order=int(max_order),
        _verified_vocab=eff_vocab,
        _verified_route=r_ver,
        _verified_snapshot=_capture_meta_snapshot(cloned),
    )


@dataclass(frozen=True)
class _RailBinding:
    """Execution-time rail provenance binding schedule, role, stack depth, model, anchor, storage & mutation state (closes R7-P2, M1-R4, R8-M2!)."""
    meta_snap: tuple
    role: str                    # "u", "v", "uq", or "vq"
    layer_pos: int               # exact layer position in [0, depth]
    model_id: int                # id(ChordV66)
    anchor_fp: tuple             # _tensor_fingerprint(x0) (exact shape, dtype & bytes!)
    orig_skey: tuple             # _rail_storage_key(t) at binding time
    orig_version: int | None     # t._version at binding time (None in inference_mode)
    content_fp: tuple | None     # bitwise CPU content digest catching copy_/NumPy writes


_RAIL_EXEC_SNAPSHOTS: dict[int, tuple[weakref.ref, _RailBinding]] = {}
_RAIL_STORAGE_SNAPSHOTS: dict[tuple, tuple[weakref.ref, _RailBinding]] = {}


def _rail_storage_key(t: torch.Tensor) -> tuple:
    return (int(t.data_ptr()), int(t.storage_offset()), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _bind_rail_exec_snapshot(
    t: torch.Tensor,
    snap: tuple,
    *,
    role: str,
    layer_pos: int,
    model_id: int,
    anchor_fp: tuple,
) -> _RailBinding:
    """Bind full execution provenance to a live rail tensor AND record its exact storage view & content/version (closes R7-P2, M1-R4, M1-R5, R8-M2!)."""
    tid = id(t)
    skey = _rail_storage_key(t)
    has_storage = t.numel() > 0
    orig_ver = None if t.is_inference() else int(t._version)
    c_fp = _tensor_fingerprint(t) if (t.device.type == "cpu" and has_storage) else None
    binding = _RailBinding(
        meta_snap=snap,
        role=str(role),
        layer_pos=int(layer_pos),
        model_id=int(model_id),
        anchor_fp=anchor_fp,
        orig_skey=skey,
        orig_version=orig_ver,
        content_fp=c_fp,
    )
    ref = weakref.ref(t)
    _RAIL_EXEC_SNAPSHOTS[tid] = (ref, binding)
    if has_storage:
        _RAIL_STORAGE_SNAPSHOTS[skey] = (ref, binding)

    def _cleanup(_tid=tid, _skey=skey, _ref=ref, _has_storage=has_storage):
        cur = _RAIL_EXEC_SNAPSHOTS.get(_tid)
        if cur is not None and cur[0] is _ref:
            _RAIL_EXEC_SNAPSHOTS.pop(_tid, None)
        if _has_storage:
            scur = _RAIL_STORAGE_SNAPSHOTS.get(_skey)
            if scur is not None and scur[0] is _ref:
                _RAIL_STORAGE_SNAPSHOTS.pop(_skey, None)

    weakref.finalize(t, _cleanup)
    return binding


def _lookup_rail_binding_checked(t: torch.Tensor) -> tuple[_RailBinding | None, bool]:
    """Cross-check tensor-identity, storage/stride, version & content bindings independently (closes `set_()`, `copy_()`, NumPy & alias bypasses!).

    Returns `(binding, is_detached_alias)`:
      - Raises `ValueError` immediately if a bound tensor's storage/stride/content was mutated after execution binding,
        OR if identity and storage bindings disagree!
    """
    id_entry = _RAIL_EXEC_SNAPSHOTS.get(id(t))
    id_b = id_entry[1] if (id_entry is not None and id_entry[0]() is t) else None
    cur_skey = _rail_storage_key(t)
    has_storage = t.numel() > 0
    if has_storage:
        st_entry = _RAIL_STORAGE_SNAPSHOTS.get(cur_skey)
        st_b = st_entry[1] if (st_entry is not None and st_entry[0]() is not None) else None
    else:
        st_b = None

    if id_b is not None:
        if cur_skey != id_b.orig_skey:
            raise ValueError("Rail tensor storage or stride was mutated via set_/resize_ after execution binding")
        if id_b.orig_version is not None and (t.is_inference() or int(t._version) != id_b.orig_version):
            raise ValueError("Rail tensor was mutated in-place (e.g. copy_()) after execution binding")
        if id_b.content_fp is not None and _tensor_fingerprint(t) != id_b.content_fp:
            raise ValueError("Rail tensor content was mutated via alias/NumPy write after execution binding")
        if st_b is not None and (
            st_b.role != id_b.role
            or st_b.layer_pos != id_b.layer_pos
            or st_b.model_id != id_b.model_id
            or st_b.anchor_fp != id_b.anchor_fp
            or st_b.orig_skey != id_b.orig_skey
        ):
            raise ValueError("Conflicting identity and storage execution bindings on rail tensor")
        return id_b, False
    if st_b is not None:
        return st_b, True
    return None, False


def _resolve_rail_exec_snapshot(
    rails: tuple[torch.Tensor, ...],
    roles: tuple[str, ...],
    state_snap: tuple | None,
    meta: MultimodalBatchMeta,
    *,
    model_id: int,
    expected_layer_pos: int | None = None,
    x0: torch.Tensor | None = None,
    allow_unbound: bool = False,
) -> tuple[tuple | None, int | None, tuple | None]:
    """Cross-check EVERY rail tensor, role, stack layer, model, anchor & storage view (closes R7-P2 & M1-R4!).

    Returns `(meta_snap, resolved_layer_pos, resolved_anchor_fp)`.
    """
    checked_snaps: set[int] = set()
    if state_snap is not None:
        if not _snapshot_matches_meta(state_snap, meta):
            raise ValueError("State execution-time schedule snapshot disagrees with provided meta")
        checked_snaps.add(id(state_snap))
    bindings: list[_RailBinding | None] = []
    for idx, (r, exp_role) in enumerate(zip(rails, roles)):
        b, is_alias = _lookup_rail_binding_checked(r)
        if is_alias and not allow_unbound:
            raise ValueError(
                f"Detached or aliased rail tensor for role '{exp_role}' requires explicit `allow_unbound_rails=True`"
            )
        if b is not None:
            sid = id(b.meta_snap)
            if sid not in checked_snaps:
                if not _snapshot_matches_meta(b.meta_snap, meta):
                    raise ValueError(f"Rail '{exp_role}' (idx {idx}) schedule binding disagrees with provided meta")
                checked_snaps.add(sid)
            if b.role != exp_role:
                raise ValueError(f"Rail role mismatch: expected '{exp_role}', got rail bound as '{b.role}'")
            if b.model_id != int(model_id):
                raise ValueError(f"Rail '{exp_role}' belongs to a different ChordV66 model instance")
            if expected_layer_pos is not None and b.layer_pos != int(expected_layer_pos):
                raise ValueError(
                    f"Rail '{exp_role}' is at layer position {b.layer_pos}, expected {expected_layer_pos}"
                )
        bindings.append(b)

    n_bound = sum(b is not None for b in bindings)
    if state_snap is not None and n_bound < len(bindings):
        raise ValueError("State carries an execution snapshot but one or more rail tensors lack matching binding")
    if 0 < n_bound < len(bindings):
        raise ValueError("Mixed bound and unbound rail tensors in state")
    if n_bound == 0:
        if not allow_unbound:
            raise ValueError(
                "Unbound or externally detached/cloned rail tensors require explicit `allow_unbound_rails=True`"
            )
        return None, expected_layer_pos, (None if x0 is None else _tensor_fingerprint(x0))

    b0 = bindings[0]
    assert b0 is not None
    for b in bindings[1:]:
        assert b is not None
        if b.layer_pos != b0.layer_pos or b.anchor_fp != b0.anchor_fp or b.model_id != b0.model_id:
            raise ValueError("Mixed rail tensors from different stack positions or anchor inputs")
    if x0 is not None and _tensor_fingerprint(x0) != b0.anchor_fp:
        raise ValueError("Anchor x0 content or dtype does not match the execution-bound rail anchor")
    return b0.meta_snap, b0.layer_pos, b0.anchor_fp


@dataclass(frozen=True)
class ChordV66State:
    """Terminal or intermediate reversible rail state bound to its execution-time multimodal schedule."""
    u: torch.Tensor
    v: torch.Tensor
    uq: torch.Tensor
    vq: torch.Tensor
    x0: torch.Tensor
    meta: MultimodalBatchMeta
    _exec_snapshot: tuple | None = None

    def __iter__(self):
        return iter((self.u, self.v, self.uq, self.vq, self.x0, self.meta))

    def __len__(self) -> int:
        return 6

    def __getitem__(self, idx):
        return (self.u, self.v, self.uq, self.vq, self.x0, self.meta)[idx]


def doc_start_mask(doc_id: torch.Tensor) -> torch.Tensor:
    """Return `[B, N]` bool mask True at `t > 0` whenever `doc_id[:, t] != doc_id[:, t - 1]`."""
    b, n = doc_id.shape
    out = torch.zeros((b, n), dtype=torch.bool, device=doc_id.device)
    if n > 1:
        out[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
    return out


def validate_schedule_meta(
    meta: MultimodalBatchMeta,
    max_order: int = 3,
    vocab: int | None = None,
    check_route: bool = True,
) -> None:
    """Validate ALL Lean `ValidSchedule` + `PreparedMultimodalInput` structural & route invariants."""
    b, n = meta.lexical_id.shape
    for name, t in (
        ("is_lex", meta.is_lex),
        ("modality", meta.modality),
        ("doc_id", meta.doc_id),
        ("event_id", meta.event_id),
        ("span_id", meta.span_id),
    ):
        if t.shape != (b, n):
            raise ValueError(f"meta.{name} shape {tuple(t.shape)} != {(b, n)}")
    if n >= MAX_SEQ_LEN:
        raise ValueError(f"Sequence length {n} exceeds 20-bit packing limit {MAX_SEQ_LEN}")
    lex_b = meta.is_lex.bool()
    mod_i = meta.modality.to(torch.int64)
    doc_i = meta.doc_id.to(torch.int64)
    ev_i = meta.event_id.to(torch.int64)
    sp_i = meta.span_id.to(torch.int64)

    if b > 0 and n > 0:
        # 1. Exact modality <-> lexical eligibility alignment
        if bool((lex_b != (mod_i == MODALITY_TEXT)).any().item()):
            raise ValueError("meta.is_lex must match (meta.modality == MODALITY_TEXT) at every position")
        # 2. Vocabulary range guard on ALL positions + safe zero filler on non-lexical positions
        max_v = MAX_VOCAB if vocab is None else min(MAX_VOCAB, int(vocab))
        all_ids = meta.lexical_id.to(torch.int64)
        lo = int(all_ids.min().item())
        hi = int(all_ids.max().item())
        if lo < 0 or hi >= max_v:
            raise ValueError(f"meta.lexical_id entries must lie in [0, {max_v - 1}], got [{lo}, {hi}]")
        if bool((~lex_b).any().item()):
            nonlex_nonzero = bool((all_ids[~lex_b] != 0).any().item())
            if nonlex_nonzero:
                raise ValueError("Non-lexical positions in meta.lexical_id must use safe filler 0")

    if n > 1 and b > 0:
        same_doc = doc_i[:, 1:] == doc_i[:, :-1]
        # 3. Contiguous document IDs (no document ID may reappear after ending)
        # Fast sufficient check: monotone nondecreasing doc IDs are always contiguous;
        # fall back to exact per-row set scan only if doc IDs decrease anywhere.
        if not bool((doc_i[:, 1:] >= doc_i[:, :-1]).all().item()):
            for row in doc_i.tolist():
                seen: set[int] = set()
                prev = row[0]
                seen.add(prev)
                for cur in row[1:]:
                    if cur != prev:
                        if cur in seen:
                            raise ValueError(f"Non-contiguous document IDs in meta.doc_id: {cur} reappeared")
                        seen.add(cur)
                        prev = cur
        # 4. Monotone nondecreasing event_id within a document
        if bool((same_doc & (ev_i[:, 1:] < ev_i[:, :-1])).any().item()):
            raise ValueError("meta.event_id is not monotone nondecreasing within a document")
        # 5. Text positions must occupy singleton strictly increasing completed events
        text_cur = lex_b[:, 1:]
        text_prv = lex_b[:, :-1]
        if bool((same_doc & (text_cur | text_prv) & (ev_i[:, 1:] <= ev_i[:, :-1])).any().item()):
            raise ValueError("Text positions must occupy singleton completed events within a document")
        # 6. Shared-event non-text spans must share span_id and modality
        same_ev = same_doc & (ev_i[:, 1:] == ev_i[:, :-1])
        if bool((same_ev & ((sp_i[:, 1:] != sp_i[:, :-1]) | (mod_i[:, 1:] != mod_i[:, :-1]))).any().item()):
            raise ValueError("Positions sharing (doc_id, event_id) must share span_id and modality")

    # 7. External fine evidence memory shape, device & completed-event provenance consistency
    if meta.fine_mem is not None:
        fm = meta.fine_mem
        dev0 = meta.lexical_id.device
        if fm.feats.ndim != 3 or fm.feats.size(0) != b:
            raise ValueError(f"fine_mem.feats shape {tuple(fm.feats.shape)} incompatible with batch {b}")
        if fm.feats.device != dev0:
            raise ValueError(f"fine_mem.feats device {fm.feats.device} != {dev0}")
        m_f = fm.feats.size(1)
        for name, t in (
            ("doc_id", fm.doc_id),
            ("event_id", fm.event_id),
            ("modality", fm.modality),
            ("valid", fm.valid),
        ):
            if t.shape != (b, m_f):
                raise ValueError(f"fine_mem.{name} shape {tuple(t.shape)} != {(b, m_f)}")
            if t.device != dev0:
                raise ValueError(f"fine_mem.{name} device {t.device} != {dev0}")
        if fm.pos_yx is not None:
            if fm.pos_yx.shape != (b, m_f, 2):
                raise ValueError(f"fine_mem.pos_yx shape {tuple(fm.pos_yx.shape)} != {(b, m_f, 2)}")
            if fm.pos_yx.device != dev0:
                raise ValueError(f"fine_mem.pos_yx device {fm.pos_yx.device} != {dev0}")
        # Complete sealed origin provenance check — immune to multi-image concat retagging,
        # partial slices, eviction, detached/cloned wrappers, transplants, and empty tuples (closes R6-P1 & R7-P1!)
        _verify_fine_mem_seal(fm)
        # Event provenance guard (closes Astra R4 §4.1 fine-memory retagging leak!):
        # Every valid fine-memory record MUST match an existing non-text media event
        # `(doc_id, event_id, modality)` present in the stream `meta`!
        if b > 0 and m_f > 0:
            fm_val = fm.valid.bool()
            if bool(fm_val.any().item()):
                fm_doc = fm.doc_id.to(torch.int64)
                fm_ev = fm.event_id.to(torch.int64)
                fm_mod = fm.modality.to(torch.int64)
                if bool((fm_val & (fm_mod == MODALITY_TEXT)).any().item()):
                    raise ValueError("Valid fine_mem records cannot carry MODALITY_TEXT")
                # Vectorized per-batch provenance match: [B, M_f, N] or compact set check per batch
                non_text_mask = ~lex_b  # [B, N]
                if not bool(non_text_mask.any().item()):
                    raise ValueError("Valid fine_mem records require matching non-text media events in meta")
                match = (
                    non_text_mask.unsqueeze(1)
                    & (fm_doc.unsqueeze(2) == doc_i.unsqueeze(1))
                    & (fm_ev.unsqueeze(2) == ev_i.unsqueeze(1))
                    & (fm_mod.unsqueeze(2) == mod_i.unsqueeze(1))
                ).any(dim=2)  # [B, M_f]
                if bool((fm_val & (~match)).any().item()):
                    raise ValueError(
                        "fine_mem contains valid record(s) whose (doc_id, event_id, modality) "
                        "do not match any non-text media event in meta"
                    )

    # 8. Route dtype, shape, device, and stale/tampered route rejection (closes R5-P1, R5-P3!)
    if meta.route is not None:
        if meta.route.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"meta.route must have integer dtype int64/int32, got {meta.route.dtype}")
        if meta.route.device != meta.lexical_id.device:
            raise ValueError(f"meta.route device {meta.route.device} != {meta.lexical_id.device}")
        if meta.route.shape != (b, n, 2):
            raise ValueError(f"meta.route shape {tuple(meta.route.shape)} != {(b, n, 2)}")
        if check_route:
            expected = typed_suffix_backoff_plan(
                meta.lexical_id, lex_b, doc_i, max_order=max_order, validate_ids=False
            )
            if not torch.equal(meta.route.to(torch.int64), expected):
                raise ValueError("Stale or inconsistent meta.route does not match (lexical_id, is_lex, doc_id)")


def make_pure_text_meta(
    ids: torch.Tensor,
    doc_id: torch.Tensor | None = None,
    max_order: int = 3,
    compute_route: bool = True,
    vocab: int | None = None,
) -> MultimodalBatchMeta:
    """Checked builder for pure-text streams (`is_lex=True`, singleton events)."""
    v65._check_ids_tensor(ids)
    b, n = ids.shape
    device = ids.device
    ids_i64 = ids.to(torch.int64)
    is_lex = torch.ones((b, n), dtype=torch.bool, device=device)
    modality = torch.zeros((b, n), dtype=torch.int64, device=device)
    if doc_id is None:
        doc = torch.zeros((b, n), dtype=torch.int64, device=device)
    else:
        doc = doc_id.to(dtype=torch.int64, device=device)
        if doc.shape != (b, n):
            raise ValueError(f"doc_id shape {tuple(doc.shape)} != {(b, n)}")
    pos = torch.arange(n, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n)
    route = (
        typed_suffix_backoff_plan(ids_i64, is_lex, doc, max_order=max_order, validate_ids=False)
        if compute_route
        else None
    )
    meta = MultimodalBatchMeta(
        lexical_id=ids_i64,
        is_lex=is_lex,
        modality=modality,
        doc_id=doc,
        event_id=pos,
        span_id=pos,
        route=route,
        fine_mem=None,
    )
    validate_schedule_meta(meta, max_order=max_order, vocab=vocab, check_route=False)
    return _seal_meta(meta, max_order=max_order, vocab=vocab, route=route, route_verified=(route is not None))


# ---------------- 2. Pre-Truncation Typed Lexical Suffix-Backoff Planner ----------------

def typed_suffix_backoff_spec_ref(
    ids: torch.Tensor,
    is_lex: torch.Tensor,
    doc_id: torch.Tensor,
    max_order: int = 3,
) -> torch.Tensor:
    """Exact Python brute-force reference matching Lean `typedSuffixSpec` literally."""
    v65._check_ids_tensor(ids)
    if max_order not in (1, 2, 3):
        raise ValueError(f"max_order must be in {{1, 2, 3}}, got {max_order}")
    b, n = ids.shape
    rows = []
    for seq_ids, seq_lex, seq_doc in zip(ids.tolist(), is_lex.tolist(), doc_id.tolist()):
        row = []
        for t in range(n):
            if not seq_lex[t]:
                row.append((-1, -1))
                continue
            dt = seq_doc[t]
            cands = []
            for j in range(max(0, t - 1)):
                if (not seq_lex[j + 1]) or (seq_doc[j + 1] != dt):
                    continue
                if (not seq_lex[j]) or (seq_doc[j] != dt) or (seq_ids[j] != seq_ids[t]):
                    continue
                m = 1
                if (
                    max_order >= 2
                    and j >= 1
                    and t >= 1
                    and seq_lex[j - 1]
                    and seq_lex[t - 1]
                    and seq_doc[j - 1] == dt
                    and seq_doc[t - 1] == dt
                    and seq_ids[j - 1] == seq_ids[t - 1]
                ):
                    m = 2
                    if (
                        max_order >= 3
                        and j >= 2
                        and t >= 2
                        and seq_lex[j - 2]
                        and seq_lex[t - 2]
                        and seq_doc[j - 2] == dt
                        and seq_doc[t - 2] == dt
                        and seq_ids[j - 2] == seq_ids[t - 2]
                    ):
                        m = 3
                cands.append((m, j + 1))
            if not cands:
                row.append((-1, -1))
            else:
                cands.sort(reverse=True)
                p0 = (cands[0][0] << PACK_BITS) | cands[0][1]
                p1 = ((cands[1][0] << PACK_BITS) | cands[1][1]) if len(cands) >= 2 else -1
                row.append((p0, p1))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64, device=ids.device).view(b, n, 2)


def _typed_suffix_backoff_plan_unchecked(
    ids: torch.Tensor,
    is_lex: torch.Tensor,
    doc_id: torch.Tensor,
    max_order: int = 3,
) -> torch.Tensor:
    """Zero-sync pure-GPU pre-truncation typed suffix planner matching Lean `typedGpuSuffixPlan`.

    Handles arbitrarily many consecutive ineligible media predecessors (`5 7 5 [M] ... [M] 5`)
    AND arbitrary packed multi-document IDs in O(N log N) without any host synchronization:
      1. Compute per-order valid codes (`0` reserved for incomplete/non-lexical/cross-doc prefixes).
      2. Stable 2-key sort by `(doc_id, code, t)` (grouping identical `(doc, code)` ascending in `t`).
      3. Pre-filter ONLY eligible sources (`is_src`: `code > 0` and `succ` is lexical & same doc)
         into a compact rank table via `cumsum(is_src)` so ineligible media occurrences NEVER occupy
         lookback slots. Look back `d_off ∈ {1, 2, 3}` in the compact eligible-source table!
      4. Merge the per-order top-2 pairs via exact deduplicated top-2 merge (`mergeTop2_hom`).
    """
    b, n = ids.shape
    device = ids.device
    if n <= 2 or b == 0:
        return torch.full((b, n, 2), -1, dtype=torch.int64, device=device)

    lex = is_lex.bool()
    doc = doc_id.to(torch.int64)
    z = torch.where(lex, ids.to(torch.int64) + 1, 0)  # 0 strictly reserved for invalid/media

    # Order-1 valid prefix codes
    c1 = z
    code_list = [c1]
    if max_order >= 2:
        c2 = torch.zeros_like(z)
        ok2 = lex[:, 1:] & lex[:, :-1] & (doc[:, 1:] == doc[:, :-1])
        c2[:, 1:] = torch.where(ok2, z[:, 1:] | (z[:, :-1] << SUFFIX_LANE_BITS), 0)
        code_list.append(c2)
    if max_order >= 3:
        c3 = torch.zeros_like(z)
        ok3 = (
            lex[:, 2:]
            & lex[:, 1:-1]
            & lex[:, :-2]
            & (doc[:, 2:] == doc[:, 1:-1])
            & (doc[:, 2:] == doc[:, :-2])
        )
        c3[:, 2:] = torch.where(
            ok3,
            z[:, 2:]
            | (z[:, 1:-1] << SUFFIX_LANE_BITS)
            | (z[:, :-2] << (2 * SUFFIX_LANE_BITS)),
            0,
        )
        code_list.append(c3)

    # Eligibility of position j as a source: j + 1 < N, succ is lexical, and succ is in same doc
    succ_ok = torch.zeros((b, n), dtype=torch.bool, device=device)
    succ_ok[:, :-1] = lex[:, 1:] & (doc[:, 1:] == doc[:, :-1])

    mb = max_order * b
    codes = torch.cat(code_list, dim=0)                              # [mb, N]
    docs_rep = doc.repeat(max_order, 1)                              # [mb, N]
    succ_rep = succ_ok.repeat(max_order, 1)                          # [mb, N]
    t_idx = torch.arange(n, dtype=torch.int64, device=device).unsqueeze(0)
    keys = (codes << PACK_BITS) | t_idx                              # nonnegative 62-bit int64

    # Stable 2-key sort by (doc, code, t)
    ord1 = torch.argsort(keys, dim=-1)
    docs_after1 = docs_rep.gather(1, ord1)
    ord2 = torch.argsort(docs_after1, dim=-1, stable=True)
    order = ord1.gather(1, ord2)                                     # [mb, N]

    s_codes = codes.gather(1, order)                                 # [mb, N]
    s_docs = docs_rep.gather(1, order)                               # [mb, N]
    s_succ = succ_rep.gather(1, order)                               # [mb, N]
    is_src = (s_codes > 0) & s_succ                                  # [mb, N]

    # Compact eligible-source tables per row using cumsum (size N + 1, slot 0 = dummy invalid)
    # Count of eligible sources strictly before index k in row r is `src_before[r, k]`.
    src_cum = is_src.to(torch.int64).cumsum(dim=-1)                  # [mb, N] in [0, N]
    src_before = src_cum - is_src.to(torch.int64)                    # [mb, N] in [0, N]
    # Write each eligible source to its 1-based slot `src_cum`; ineligible rows write to dummy slot 0.
    write_idx = torch.where(is_src, src_cum, 0)                      # [mb, N]
    src_pos_tbl = torch.full((mb, n + 1), -1, dtype=torch.int64, device=device)
    src_code_tbl = torch.zeros((mb, n + 1), dtype=torch.int64, device=device)
    src_doc_tbl = torch.full((mb, n + 1), -1, dtype=torch.int64, device=device)
    # Mask non-sources to dummy values so dummy slot 0 stays invalid (pos=-1, code=0)
    src_pos_tbl.scatter_(1, write_idx, torch.where(is_src, order, -1))
    src_code_tbl.scatter_(1, write_idx, torch.where(is_src, s_codes, 0))
    src_doc_tbl.scatter_(1, write_idx, torch.where(is_src, s_docs, -1))
    src_pos_tbl[:, 0] = -1
    src_code_tbl[:, 0] = 0

    # Look back d_off in {1, 2, 3} in the COMPACT eligible-source table (pre-truncation exact!)
    cands = []
    for d_off in (1, 2, 3):
        lu = (src_before - (d_off - 1)).clamp_min(0)                 # 0 -> dummy invalid entry
        cand_pos = src_pos_tbl.gather(1, lu)
        cand_code = src_code_tbl.gather(1, lu)
        cand_doc = src_doc_tbl.gather(1, lu)
        valid = (
            (s_codes > 0)
            & (cand_pos >= 0)
            & (cand_code == s_codes)
            & (cand_doc == s_docs)
            & (cand_pos <= order - 2)
        )
        cands.append(torch.where(valid, cand_pos + 1, -1))

    c0, c1_slot, c2_slot = cands
    first = torch.where(c0 >= 0, c0, c1_slot)
    second = torch.where(c0 >= 0, c1_slot, c2_slot)
    packed_ord = torch.stack((first, second), dim=-1)                # [mb, N, 2]
    slots_ord = torch.empty_like(packed_ord)
    slots_ord.scatter_(1, order.unsqueeze(-1).expand(-1, -1, 2), packed_ord)

    if max_order == 1:
        return torch.where(slots_ord >= 0, (1 << PACK_BITS) | slots_ord, -1)

    slots_m = slots_ord.view(max_order, b, n, 2)
    m_vals = torch.arange(1, max_order + 1, dtype=torch.int64, device=device).view(max_order, 1, 1, 1)
    cand_pack = torch.where(slots_m >= 0, (m_vals << PACK_BITS) | slots_m, -1)
    cand_pack = cand_pack.permute(1, 2, 0, 3).reshape(b, n, 2 * max_order)

    best1 = cand_pack.amax(dim=-1)
    best1_slot = torch.where(best1 >= 0, best1 & SLOT_MASK, -1)
    cand_slots = torch.where(cand_pack >= 0, cand_pack & SLOT_MASK, -1)
    rem = torch.where(
        (cand_pack >= 0) & (cand_slots != best1_slot.unsqueeze(-1)), cand_pack, -1
    )
    best2 = rem.amax(dim=-1)
    return torch.stack((best1, best2), dim=-1)


def typed_suffix_backoff_plan(
    ids: torch.Tensor,
    is_lex: torch.Tensor,
    doc_id: torch.Tensor,
    max_order: int = 3,
    validate_ids: bool = True,
) -> torch.Tensor:
    """Checked public typed pre-truncation suffix-backoff planner (`typedGpuSuffixPlan`)."""
    v65._check_ids_tensor(ids)
    if max_order not in (1, 2, 3):
        raise ValueError(f"max_order must be in {{1, 2, 3}}, got {max_order}")
    if is_lex.shape != ids.shape or doc_id.shape != ids.shape:
        raise ValueError("ids, is_lex, and doc_id must have identical [B, N] shape")
    n = ids.size(1)
    if n >= MAX_SEQ_LEN:
        raise ValueError(f"Sequence length {n} exceeds 20-bit packing limit {MAX_SEQ_LEN}")
    ids_i64 = ids.to(torch.int64)
    if validate_ids and ids.numel() > 0:
        lex_mask = is_lex.bool()
        if bool(lex_mask.any().item()):
            lex_vals = ids_i64[lex_mask]
            lo = int(lex_vals.min().item())
            hi = int(lex_vals.max().item())
            if lo < 0 or hi >= MAX_VOCAB:
                raise ValueError(
                    f"Lexical token IDs must lie in [0, {MAX_VOCAB - 1}], got [{lo}, {hi}]"
                )
    return _typed_suffix_backoff_plan_unchecked(ids_i64, is_lex, doc_id, max_order=max_order)


# ---------------- 3. Frozen-Clock Segmented Lexical Erasure & Document-Safe Pointer ----------------

def frozen_segmented_erase_weights(
    keep: torch.Tensor,
    slots: torch.Tensor,
    is_lex: torch.Tensor,
    doc_id: torch.Tensor,
) -> torch.Tensor:
    """Exact document-segmented frozen-media-clock retention weights (`tiledSegScan` / `segOp`).

    For every valid slot `s` at query `t` (in the same contiguous document):
      log_step[i] = log(max(keep[i], 1e-6)) if is_lex[i] else 0.0
      erase(s, t) = exp(clamp(sum_{i=s+1}^t log_step[i], -30.0, 0.0))

    Uses a genuinely segmented prefix scan (`segOp` Hillis–Steele doubling over `⌈log₂ N⌉` steps)
    that resets the FP32 accumulator BEFORE incorporating new-document terms — NEVER global
    `csum - doc_base` subtraction! This guarantees:
      - 0 ULPs / 0 Q30 units of cross-document FP32 leakage (verified against Astra R2 §4.5),
      - 0 ULPs of future FP32 leakage (strictly causal prefix reads `t - stride < t`),
      - Zero host-device synchronization and full PyTorch autograd support.
    """
    b, n = keep.shape
    if n == 0 or b == 0:
        return keep.new_zeros(slots.shape, dtype=torch.float32)
    # Accumulate segmented log-prefix in FP64 so long-document `L_t - L_s` subtraction
    # never suffers FP32 cancellation or frozen-media-span ULP drift (closes V4 H3 & M2)!
    # Use strict-outside `torch.where` clamps so exact boundary endpoints (`1e-6`, `-30.0`, `0.0`)
    # carry inclusive derivative 1.0 matching Megakernel V4 (closes H2-R3!).
    kf = keep.float()
    k_clamped = torch.where(kf < 1e-6, kf.new_full((), 1e-6), kf)
    log_step = torch.where(
        is_lex.bool(),
        k_clamped.log().to(torch.float64),
        keep.new_zeros((b, n), dtype=torch.float64),
    )
    # Mark every document start (`i = 0` or `doc_id[i] != doc_id[i - 1]`)
    r = doc_start_mask(doc_id)
    r = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=keep.device), r[:, 1:]], dim=1)
    seg_csum = log_step
    stride = 1
    while stride < n:
        r_prev = r[:, :-stride]
        s_prev = seg_csum[:, :-stride]
        r_cur = r[:, stride:]
        s_cur = seg_csum[:, stride:]
        new_s_cur = torch.where(r_cur, s_cur, s_prev + s_cur)
        new_r_cur = r_prev | r_cur
        seg_csum = torch.cat([seg_csum[:, :stride], new_s_cur], dim=1)
        r = torch.cat([r[:, :stride], new_r_cur], dim=1)
        stride <<= 1

    valid = slots >= 0
    s_safe = slots.clamp_min(0)
    s_csum = seg_csum.gather(1, s_safe.flatten(1)).view_as(slots)
    raw_diff = seg_csum.unsqueeze(-1) - s_csum
    diff = torch.where(
        raw_diff < -30.0,
        raw_diff.new_full((), -30.0),
        torch.where(raw_diff > 0.0, raw_diff.new_full((), 0.0), raw_diff),
    ).to(torch.float32)
    return torch.where(valid, diff.exp(), torch.zeros_like(diff))


class SuffixCopyPointerV66(nn.Module):
    """Document-safe, media-frozen Chord v6.6 contextual lexical pointer (`v66MixerPointer`).

    Matches Lean `v66ContextualScore` + `typedContextValid` + `frozenLexEraseWeight`:
      - Identical `2d + 7` parameters to `SuffixCopyPointerV65`.
      - Zeroes outside-suffix agreement `rho_{ts}` whenever `t - m < 0`, `s - 1 - m < 0`,
        EITHER context position is non-lexical (`~is_lex`), OR EITHER context position belongs
        to a different document (`doc_id != doc_id[t]`)!
      - Freezes lexical erasure clock (`log k_i = 0`) across all non-lexical media positions.
    """

    def __init__(self, dim: int, bias_offset: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        with torch.random.fork_rng(devices=v65._fork_rng_devices()):
            self.keep = nn.Linear(dim, 1)
            self.read = nn.Linear(dim, 1, bias=False)
        log2 = math.log(2.0)
        b_init = torch.tensor(
            [
                [-3.0, -5.0 - log2],
                [-3.0, -3.0 - log2],
                [-3.0, -1.0 - log2],
            ],
            dtype=torch.float32,
        ) + float(bias_offset)
        self.bias_table = nn.Parameter(b_init)
        with torch.no_grad():
            self.keep.weight.zero_()
            self.keep.bias.fill_(4.5)
            self.read.weight.zero_()

    def weights_with_probs(
        self,
        x: torch.Tensor,
        meta: MultimodalBatchMeta,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _autocast_disabled(x.device):
            xf = x.float()
            b, n, d = xf.shape
            route = meta.route
            if n == 0 or b == 0 or route is None:
                return (
                    xf.new_zeros(b, n, 2),
                    xf.new_ones(b, n),
                    xf.new_zeros(b, n, 2),
                )
            raw_valid = route >= 0
            raw_slots = torch.where(raw_valid, route & SLOT_MASK, -1)
            raw_mlens = torch.where(raw_valid, route >> PACK_BITS, 0)
            t_pos = torch.arange(n, dtype=torch.int64, device=xf.device).view(1, n, 1)
            is_lex = meta.is_lex.bool()
            doc = meta.doc_id.to(torch.int64)
            cur_doc = doc.unsqueeze(-1)

            # Enforce strict candidate slot causality, lexicality & same-doc safety (closes V4 H4!)
            in_seq = raw_valid & (raw_slots >= 0) & (raw_slots < t_pos) & (raw_mlens >= 1) & (raw_mlens <= 3)
            slot_safe = raw_slots.clamp(0, max(0, n - 1))
            slot_lex = is_lex.gather(1, slot_safe.flatten(1)).view(b, n, 2)
            slot_doc = doc.gather(1, slot_safe.flatten(1)).view(b, n, 2)
            valid = in_seq & is_lex.unsqueeze(-1) & slot_lex & (slot_doc == cur_doc)
            slots = torch.where(valid, raw_slots, -1)
            match_lens = torch.where(valid, raw_mlens, 0)

            read_term = self.read(xf)  # [B, N, 1]
            c_idx = (valid[..., 0] & valid[..., 1]).long().unsqueeze(-1).expand(-1, -1, 2)
            m_idx = (match_lens - 1).clamp(0, 2)
            bias_term = self.bias_table.float()[m_idx, c_idx]

            q_ctx_idx = t_pos - match_lens
            s_ctx_idx = slots - 1 - match_lens
            in_bounds = valid & (q_ctx_idx >= 0) & (s_ctx_idx >= 0)

            q_safe = q_ctx_idx.clamp_min(0)
            s_safe = s_ctx_idx.clamp_min(0)
            q_ctx_lex = is_lex.gather(1, q_safe.flatten(1)).view(b, n, 2)
            s_ctx_lex = is_lex.gather(1, s_safe.flatten(1)).view(b, n, 2)
            q_ctx_doc = doc.gather(1, q_safe.flatten(1)).view(b, n, 2)
            s_ctx_doc = doc.gather(1, s_safe.flatten(1)).view(b, n, 2)

            # Exact Lean `typedContextValid` (closes P0-4 cross-document context leak!)
            ctx_valid = (
                in_bounds
                & q_ctx_lex
                & s_ctx_lex
                & (q_ctx_doc == cur_doc)
                & (s_ctx_doc == cur_doc)
            )

            q_ctx = v65._gather_2slot(xf, q_safe)
            s_ctx = v65._gather_2slot(xf, s_safe)
            rho = (q_ctx * s_ctx).sum(dim=-1) / float(d)
            rho = rho.masked_fill(~ctx_valid, 0.0)

            scores = read_term + bias_term + rho
            masked_scores = scores.masked_fill(~valid, -math.inf)
            null_col = xf.new_zeros(b, n, 1)
            probs = F.softmax(torch.cat((null_col, masked_scores), dim=-1), dim=-1)
            pi_null = probs[..., 0]
            pi_slots = probs[..., 1:]

            keep = self.keep(xf).squeeze(-1).sigmoid()
            erase = frozen_segmented_erase_weights(keep, slots, is_lex, doc)
            return pi_slots * erase, pi_null, pi_slots

    def weights(self, x: torch.Tensor, meta: MultimodalBatchMeta) -> torch.Tensor:
        w, _, _ = self.weights_with_probs(x, meta)
        return w

    def forward(self, x: torch.Tensor, meta: MultimodalBatchMeta) -> torch.Tensor:
        weights = self.weights(x, meta)
        with _autocast_disabled(x.device):
            xf = x.float()
            if xf.size(0) == 0 or xf.size(1) == 0 or meta.route is None:
                return xf.new_zeros(xf.shape)
            slots = torch.where(meta.route >= 0, meta.route & SLOT_MASK, -1)
            vals = v65._gather_2slot(xf, slots.clamp_min(0))
            return (weights.unsqueeze(-1) * vals).sum(dim=2)


class DeepTerminalCopyReadoutV66(nn.Module):
    """Deep terminal typed lexical copy readout (`v66DeepBonus`, strictly outside `invert()`)."""

    def __init__(self, dim: int, bias_offset: float = 3.0, gamma_init: float = 0.1):
        super().__init__()
        self.scorer = SuffixCopyPointerV66(dim, bias_offset=bias_offset)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        h_full: torch.Tensor,
        meta: MultimodalBatchMeta,
        positions=None,
    ) -> torch.Tensor:
        if h_full.size(0) == 0 or h_full.size(1) == 0 or meta.route is None:
            return logits
        weights = self.scorer.weights(h_full, meta)
        b, n = meta.lexical_id.shape
        raw_slots = torch.where(meta.route >= 0, meta.route & SLOT_MASK, -1)
        t_pos = torch.arange(n, dtype=torch.int64, device=h_full.device).view(1, n, 1)
        slot_valid = (meta.route >= 0) & (raw_slots >= 0) & (raw_slots < t_pos)
        safe_slots = torch.where(slot_valid, raw_slots, torch.zeros_like(raw_slots))
        target_ids = meta.lexical_id.to(torch.int64).gather(1, safe_slots.flatten(1)).view_as(raw_slots)
        # Zero invalid candidate token indices BEFORE scatter_add (closes V4 M12!)
        target_ids = torch.where(slot_valid, target_ids, torch.zeros_like(target_ids))
        target_ids = _select_v66(target_ids, positions)
        weights_sel = _select_v66(weights, positions)
        bonus = (self.gamma.float() * weights_sel).to(logits.dtype)
        return logits.scatter_add(-1, target_ids, bonus)


# ---------------- 4. External Bidirectional Vision Stem (Outside Q30 Rails) ----------------

class _VisionBlock(nn.Module):
    """Compact bidirectional 2D Transformer layer inside the external vision stem."""

    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.heads = int(heads)
        self.d_head = dim // heads
        self.norm1 = md.RMSNorm(dim)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm2 = md.RMSNorm(dim)
        self.ffn = md.SwiGLUFFN(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q, k, v = self.wqkv(h).chunk(3, dim=-1)
        q = q.view(b, n, self.heads, self.d_head).transpose(1, 2)
        k = k.view(b, n, self.heads, self.d_head).transpose(1, 2)
        v = v.view(b, n, self.heads, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.wo(attn.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.norm2(x))


class BidirectionalVisionStemV66(nn.Module):
    """External bidirectional 2D vision stem (strictly outside reversible Q30 rails!).

    Emits:
      - `summaries`: `[B_img, n_summary, rail_dim]` compressed summary tokens passed through
        stabilized RMSNorm scaled to init RMS `rail_rms_scale=0.02` (guaranteeing exact
        `400x` packed Q30 headroom `|coord| <= 0.32 << 128` at `d=256`).
      - `fine_feats`: `[B_img, H_p * W_p, fine_dim]` full high-resolution spatial patch
        features routed into external `FineEvidenceMemory` for terminal grounding.
      - `pos_yx`: `[B_img, H_p * W_p, 2]` normalized 2D patch coordinates in `[0, 1]`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 4,
        max_grid: int = 32,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        rail_dim: int = 256,
        fine_dim: int = 128,
        n_summary: int = 16,
        rail_rms_scale: float = 0.02,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.max_grid = int(max_grid)
        self.vis_dim = int(vis_dim)
        self.rail_dim = int(rail_dim)
        self.fine_dim = int(fine_dim)
        self.n_summary = int(n_summary)
        self.rail_rms_scale = float(rail_rms_scale)

        self.patch_embed = nn.Conv2d(
            in_channels, vis_dim, kernel_size=patch_size, stride=patch_size
        )
        self.pos_y = nn.Parameter(torch.randn(max_grid, vis_dim // 2) * 0.02)
        self.pos_x = nn.Parameter(torch.randn(max_grid, vis_dim - vis_dim // 2) * 0.02)
        self.blocks = nn.ModuleList(
            _VisionBlock(vis_dim, vis_heads, hidden=3 * vis_dim) for _ in range(vis_depth)
        )
        self.norm_out = md.RMSNorm(vis_dim)
        self.fine_proj = nn.Linear(vis_dim, fine_dim, bias=False)

        # Learned cross-attention summary compressor (`n_summary` tokens into 1D causal rails)
        self.summary_queries = nn.Parameter(torch.randn(1, n_summary, vis_dim) * 0.02)
        self.sum_q = nn.Linear(vis_dim, vis_dim, bias=False)
        self.sum_kv = nn.Linear(vis_dim, 2 * vis_dim, bias=False)
        self.sum_proj = nn.Linear(vis_dim, rail_dim, bias=False)
        # Per-modality stabilized RMSNorm with init weight = `rail_rms_scale` (Lean `scaled_rmsNorm_sq_le`)
        self.rail_norm = md.RMSNorm(rail_dim)
        with torch.no_grad():
            self.rail_norm.weight.fill_(rail_rms_scale)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `[B_img, C, H, W]` -> `(summaries [B_img, S, D], fine [B_img, P, D_fine], pos_yx [B_img, P, 2])`."""
        b = images.size(0)
        patches = self.patch_embed(images)  # [B, D_vis, H_p, W_p]
        hp, wp = patches.size(2), patches.size(3)
        if hp > self.max_grid or wp > self.max_grid:
            raise ValueError(f"Patch grid {(hp, wp)} exceeds max_grid {self.max_grid}")

        # Separable 2D positional embedding
        py = self.pos_y[:hp].unsqueeze(1).expand(hp, wp, -1)
        px = self.pos_x[:wp].unsqueeze(0).expand(hp, wp, -1)
        pos2d = torch.cat((py, px), dim=-1).reshape(1, hp * wp, self.vis_dim)

        x = patches.flatten(2).transpose(1, 2) + pos2d  # [B, H_p*W_p, D_vis]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_out(x)

        fine_feats = self.fine_proj(x)  # [B, H_p*W_p, fine_dim]

        # Summary compression via bidirectional cross-attention over completed image patches
        q = self.sum_q(self.summary_queries.expand(b, -1, -1))
        k, v = self.sum_kv(x).chunk(2, dim=-1)
        # 4-head cross-attention
        nh = 4
        dh = self.vis_dim // nh
        qh = q.view(b, self.n_summary, nh, dh).transpose(1, 2)
        kh = k.view(b, hp * wp, nh, dh).transpose(1, 2)
        vh = v.view(b, hp * wp, nh, dh).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
        pooled = pooled.transpose(1, 2).reshape(b, self.n_summary, self.vis_dim)
        summaries = self.rail_norm(self.sum_proj(pooled))

        # Normalized 2D coordinates in [0, 1]
        yy = torch.linspace(0.0, 1.0, hp, device=images.device, dtype=torch.float32)
        xx = torch.linspace(0.0, 1.0, wp, device=images.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        pos_yx = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1).unsqueeze(0).expand(b, -1, -1)
        return summaries, fine_feats, pos_yx


# ---------------- 5. Document-Safe ShortConv, Window, Protected Delta, & MixerV66 ----------------

def _doc_masked_depthwise_conv4(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_id: torch.Tensor,
) -> torch.Tensor:
    """Exact future-independent document-masked causal width-4 depthwise conv (`docMaskedShortConv_local`).

    NEVER branches on future document boundaries or other batch members (closes Astra R3 §5.4):
    every position `t` always evaluates the exact same FP32 tap reduction order `t, t-1, t-2, t-3`.
    """
    b, n, d = x.shape
    with _autocast_disabled(x.device):
        xf = x.float()
        wf = weight.float().squeeze(1)  # [D, 4], tap order: [t-3, t-2, t-1, t]
        out = xf * wf[:, 3].view(1, 1, d)
        if bias is not None:
            out = out + bias.float().view(1, 1, d)
        for lag in (1, 2, 3):
            if n > lag:
                same = (doc_id[:, lag:] == doc_id[:, :-lag]).unsqueeze(-1)
                term = torch.where(same, xf[:, :-lag] * wf[:, 3 - lag].view(1, 1, d), xf.new_zeros((1, 1, 1)))
                out = torch.cat((out[:, :lag], out[:, lag:] + term), dim=1)
        return out.to(x.dtype)


class DocMaskedConjunctiveShortConv(nn.Module):
    """Document-safe signed conjunctive degree-3 ShortConv (`docMaskedShortConv_local`)."""

    def __init__(self, dim: int, kernel: int = 4):
        super().__init__()
        if kernel != 4:
            raise ValueError("DocMaskedConjunctiveShortConv supports kernel=4")
        self.conv_a = nn.Conv1d(dim, dim, kernel, groups=dim, bias=True)
        self.conv_b = nn.Conv1d(dim, dim, kernel, groups=dim, bias=True)
        self.conv_c = nn.Conv1d(dim, dim, kernel, groups=dim, bias=True)
        self.mix2 = nn.Parameter(torch.full((dim,), 0.25))
        self.mix3 = nn.Parameter(torch.full((dim,), 0.125))
        with torch.no_grad():
            for c in (self.conv_a, self.conv_b, self.conv_c):
                c.weight.zero_()
                c.bias.zero_()
            self.conv_a.weight[:, 0, -1] = 1.0
            self.conv_b.weight[:, 0, -1] = 0.5
            self.conv_b.weight[:, 0, -2] = 0.5
            self.conv_c.weight[:, 0, -1] = 0.25
            self.conv_c.weight[:, 0, -2] = 0.5
            self.conv_c.weight[:, 0, -3] = 0.25

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        a = _doc_masked_depthwise_conv4(x, self.conv_a.weight, self.conv_a.bias, doc_id)
        b = _doc_masked_depthwise_conv4(x, self.conv_b.weight, self.conv_b.bias, doc_id)
        c = _doc_masked_depthwise_conv4(x, self.conv_c.weight, self.conv_c.bias, doc_id)
        d = x.size(-1)
        m2 = self.mix2.to(x.dtype).view(1, 1, d)
        m3 = self.mix3.to(x.dtype).view(1, 1, d)
        return a + m2 * (a * torch.tanh(b)) + m3 * (a * torch.tanh(b) * torch.tanh(c))


class DocMaskedSignedShortConv(nn.Module):
    """Document-safe signed linear width-4 ShortConv (`docMaskedShortConv_local`)."""

    def __init__(self, dim: int, kernel: int = 4):
        super().__init__()
        if kernel != 4:
            raise ValueError("DocMaskedSignedShortConv supports kernel=4")
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        return _doc_masked_depthwise_conv4(x, self.conv.weight, self.conv.bias, doc_id)


class AffineDeltaGatesV66(nn.Module):
    """Strictly affine sub-quadratic Delta (a, beta) gate projection matching Lean `Chord/MultimodalAndSemanticV66.lean` (closes R11-P4!).

    Preserves the low-rank O(d*r) factored parameter structure (`dim -> r -> 2*H` whenever
    `r*(d_h + 2) < 2*d`, else direct `dim -> 2*H`) with purely linear `up(down(x))` so the
    resulting map `x -> W_eff x + b` is strictly affine for ALL `(dim, heads)` configurations.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        d_h = dim // heads
        r = min(32, max(8, 2 * heads))
        if r * (d_h + 2) < 2 * dim:
            self.down = nn.Linear(dim, r, bias=False)
            self.up = nn.Linear(r, 2 * heads, bias=True)
            with torch.no_grad():
                nn.init.normal_(self.down.weight, std=dim ** -0.5)
                nn.init.zeros_(self.up.weight)
            self.bias_param = self.up.bias
        else:
            self.down = None
            self.up = nn.Linear(dim, 2 * heads, bias=True)
            nn.init.zeros_(self.up.weight)
            self.bias_param = self.up.bias
        with torch.no_grad():
            if heads > 1:
                a_biases = torch.linspace(2.2, 6.9, heads)
            else:
                a_biases = torch.tensor([4.5])
            self.bias_param[:heads].copy_(a_biases)
            self.bias_param[heads:].fill_(-0.6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x) if self.down is not None else x
        return self.up(h)


class MixerV66(nn.Module):
    """Chord v6.6 Mixer: Doc/Event-masked Window + Protected Segmented Delta + Typed Pointer."""

    def __init__(
        self,
        dim: int,
        heads: int,
        length: int,
        window: int,
        proj_mode: str,
        pointer: bool,
        chunk_size: int,
        delta_solver: str = "triangular",
        target_sigma: float = 0.065,
        value_residual: bool = False,
        conjunctive_keys: bool = True,
        delta_lag_keys: bool = False,
        n_protected_heads: int = 1,
    ):
        super().__init__()
        if dim % (2 * heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        if not (0 <= n_protected_heads <= heads):
            raise ValueError(f"n_protected_heads {n_protected_heads} must lie in [0, {heads}]")
        self.heads = int(heads)
        self.d = dim // heads
        self.window = int(window)
        self.chunk_size = int(chunk_size)
        self.delta_solver = delta_solver
        self.proj_mode = proj_mode
        self.conjunctive_keys = bool(conjunctive_keys)
        self.delta_lag_keys = bool(delta_lag_keys)
        self.n_protected_heads = int(n_protected_heads)

        def make_proj(in_f: int, out_f: int):
            if proj_mode == "clos3":
                return v62.ClosMonarchLinear(in_f, out_f, factors=3)
            return nn.Linear(in_f, out_f, bias=False)

        self.wqkv = make_proj(dim, 3 * dim)
        self.wo = make_proj(dim, dim)
        if conjunctive_keys:
            self.delta_q_conv = DocMaskedConjunctiveShortConv(dim, 4)
            self.delta_k_conv = DocMaskedConjunctiveShortConv(dim, 4)
            self.delta_v_conv = DocMaskedSignedShortConv(dim, 4)
        else:
            self.delta_q_conv = DocMaskedSignedShortConv(dim, 4)
            self.delta_k_conv = DocMaskedSignedShortConv(dim, 4)
            self.delta_v_conv = DocMaskedSignedShortConv(dim, 4)

        self.null_key = nn.Parameter(torch.zeros(heads, self.d))
        freq = 10000.0 ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)
        angles = torch.outer(torch.arange(length, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

        self.delta_gates = AffineDeltaGatesV66(dim, heads)
        self.delta_norm = v63.PerHeadRMSNorm(heads, self.d)
        self.delta_gate = v63.CalibratedDeltaGate(
            dim, rank=v64.capped_delta_gate_rank(dim, heads), target_sigma=target_sigma
        )
        self.pointer = SuffixCopyPointerV66(dim, bias_offset=0.0) if pointer else None
        self.v0_logit = nn.Parameter(torch.full((heads,), -4.0)) if value_residual else None

    def split(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.heads, self.d)).transpose(1, 2)

    def window_read(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: MultimodalBatchMeta,
    ) -> torch.Tensor:
        """Document & completed-event masked W-token causal window (`docMaskedWindow_local`).

        Computes RoPE, scores, null key, and softmax in FP64 so large finite FP32 Q/K values
        (up to 3.4e38, product <= 1.2e80 << 1.79e308) never overflow to inf/NaN (closes R12 #4!).
        """
        with _autocast_disabled(q.device):
            w, n = self.window, q.size(2)
            if n == 0 or q.size(0) == 0:
                return q.float().clone()
            pad = -n % w
            q_d = md.apply_rope(q.double(), self.cos, self.sin)
            k_d = md.apply_rope(k.double(), self.cos, self.sin)

            def unfold_kv(x: torch.Tensor) -> torch.Tensor:
                return F.pad(x, (0, 0, w - 1, pad)).unfold(2, 2 * w - 1, w).transpose(-1, -2)

            queries = F.pad(q_d, (0, 0, 0, pad)).unflatten(2, (-1, w))
            scores = queries @ unfold_kv(k_d).mT  # [B, H, n_blk, w, 2w-1] FP64
            row = torch.arange(w, device=q.device)[:, None]
            col = torch.arange(2 * w - 1, device=q.device)
            start = torch.arange(0, n, w, device=q.device)[:, None, None]
            valid = (col >= row) & (col < row + w) & (col + start >= w - 1)  # [n_blk, w, 2w-1]

            # Exact completed-event & document mask: doc[j] == doc[t] & event[j] <= event[t]
            doc = meta.doc_id.to(torch.int64)
            ev = meta.event_id.to(torch.int64)
            doc_q = F.pad(doc, (0, pad), value=-1).unflatten(1, (-1, w)).unsqueeze(-1)     # [B, n_blk, w, 1]
            doc_k = F.pad(doc, (w - 1, pad), value=-2).unfold(1, 2 * w - 1, w).unsqueeze(2)  # [B, n_blk, 1, 2w-1]
            ev_q = F.pad(ev, (0, pad), value=-1).unflatten(1, (-1, w)).unsqueeze(-1)
            ev_k = F.pad(ev, (w - 1, pad), value=(1 << 60)).unfold(1, 2 * w - 1, w).unsqueeze(2)
            permits = (doc_k == doc_q) & (ev_k <= ev_q)  # [B, n_blk, w, 2w-1]
            full_valid = valid[None, None, :, :, :] & permits.unsqueeze(1)

            null = (queries * self.null_key.double()[None, :, None, None]).sum(-1, keepdim=True)
            logits = torch.cat((null, scores.masked_fill(~full_valid, -math.inf)), -1)
            weights = (logits * (self.d ** -0.5)).softmax(-1)
            return (weights[..., 1:] @ unfold_kv(v.double())).flatten(2, 3)[:, :, :n].float()

    def forward(
        self,
        x: torch.Tensor,
        meta: MultimodalBatchMeta,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.size(0) == 0 or x.size(1) == 0:
            return self.wo(x)
        q_raw, k_raw, v_raw = self.wqkv(x).chunk(3, dim=-1)
        if v0 is not None and self.v0_logit is not None:
            lam = self.v0_logit.float().sigmoid()[None, :, None, None]
            v_split = (1.0 - lam) * self.split(v_raw).float() + lam * self.split(v0).float()
            v_raw_eff = v_split.transpose(1, 2).reshape_as(v_raw).to(v_raw.dtype)
        else:
            v_raw_eff = v_raw

        q = self.split(q_raw)
        k = self.split(k_raw)
        v = self.split(v_raw_eff)
        window = self.window_read(q, k, v, meta)

        qd = self.split(self.delta_q_conv(q_raw, meta.doc_id))
        kd = self.split(self.delta_k_conv(k_raw, meta.doc_id))
        vd = self.split(self.delta_v_conv(v_raw_eff, meta.doc_id))

        with _autocast_disabled(x.device):
            a_raw, beta_raw = self.delta_gates(x.float()).transpose(1, 2).chunk(2, dim=1)
            a = CAP * a_raw.sigmoid()
            beta = BETA_MAX * beta_raw.sigmoid()
            q_norm = _safe_l2_normalize(qd.float(), eps=1e-6)
            k_norm = _safe_l2_normalize(kd.float(), eps=1e-6)
            v_ball = _safe_soft_ball(vd.float())

            # Exact Lean `protectedEffectiveGates` + `segmentedDeltaFrom_eq_deltaFrom_masked`!
            # 1. Protected instruction heads hold exact (a=1, beta=0) over media spans (~is_lex).
            if self.n_protected_heads > 0:
                is_media = (~meta.is_lex.bool()).unsqueeze(1)  # [B, 1, N]
                h_prot = (
                    torch.arange(self.heads, device=x.device).view(1, self.heads, 1)
                    < self.n_protected_heads
                )
                prot_mask = h_prot & is_media  # [B, H, N]
                a = torch.where(prot_mask, torch.ones_like(a), a)
                beta = torch.where(prot_mask, torch.zeros_like(beta), beta)

            # 2. Pre-read document reset takes STRICT precedence over identity hold:
            #    q_eff[t] = 0, a_eff[t] = 0 whenever doc_id[t] != doc_id[t-1].
            dstart = doc_start_mask(meta.doc_id)  # [B, N]
            ds_h = dstart.unsqueeze(1)  # [B, 1, N]
            a = torch.where(ds_h, torch.zeros_like(a), a)
            q_norm = torch.where(ds_h.unsqueeze(-1), torch.zeros_like(q_norm), q_norm)

            if self.delta_lag_keys:
                # Exact Lean `segmentedLagKey` & `segmentedLagBeta` (zeroed at t=0 AND doc_start)
                k_write = F.pad(k_norm[:, :, :-1], (0, 0, 1, 0))
                beta_write = F.pad(beta[:, :, 1:], (1, 0))
                k_write = torch.where(ds_h.unsqueeze(-1), torch.zeros_like(k_write), k_write)
                beta_write = torch.where(ds_h, torch.zeros_like(beta_write), beta_write)
            else:
                k_write = k_norm
                beta_write = beta

        delta = v63.chunkwise_gated_delta_v63(
            q_norm, k_write, v_ball, a, beta_write, self.chunk_size, solver=self.delta_solver
        )
        with _autocast_disabled(x.device):
            delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
            delta = self.delta_gate(x.float()) * delta
            mixed = window.transpose(1, 2).reshape_as(x) + delta
        if self.pointer is not None and meta.route is not None:
            mixed = mixed + self.pointer(x, meta)
        return self.wo(mixed.to(x.dtype))


class BlockV66(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        length: int,
        window: int,
        proj_mode: str,
        pointer: bool,
        chunk_size: int,
        hidden: int,
        delta_solver: str = "triangular",
        target_sigma: float = 0.065,
        value_residual: bool = False,
        conjunctive_keys: bool = True,
        delta_lag_keys: bool = False,
        n_protected_heads: int = 1,
    ):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = MixerV66(
            dim,
            heads,
            length,
            window,
            proj_mode,
            pointer,
            chunk_size,
            delta_solver=delta_solver,
            target_sigma=target_sigma,
            value_residual=value_residual,
            conjunctive_keys=conjunctive_keys,
            delta_lag_keys=delta_lag_keys,
            n_protected_heads=n_protected_heads,
        )
        self.norm2 = md.RMSNorm(dim)
        if proj_mode == "clos3":
            self.ffn = v62.StructuredSwiGLUV62(dim, hidden, proj_mode="clos3")
        else:
            self.ffn = md.SwiGLUFFN(dim, hidden)
        # Version-tracked replay generation buffer invalidated whenever execution backend switches
        self.register_buffer("_v66_replay_gen", torch.zeros(1, dtype=torch.int64), persistent=False)

    def f(self, x: torch.Tensor, meta: MultimodalBatchMeta, alpha: float, v0=None) -> torch.Tensor:
        out = self.mixer(self.norm1(x), meta, v0=v0)
        return out if alpha == 1.0 else out * alpha

    def g(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        out = self.ffn(self.norm2(x))
        return out if alpha == 1.0 else out * alpha


# ---------------- 6. Unified Multimodal Semantic Evidence Head (Dense + Certified Paged) ----------------

def _safe_l2_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = True) -> torch.Tensor:
    """Exact L2 norm with 100% NaN-free backward at zero even under `detect_anomaly(True)`."""
    sq = (x * x).sum(dim=dim, keepdim=keepdim)
    pos = sq > 0.0
    safe_sq = torch.where(pos, sq, torch.ones_like(sq))
    return torch.where(pos, safe_sq.sqrt(), torch.zeros_like(sq))


def _shape_invariant_dot_f64(
    q_d: torch.Tensor,
    k_d: torch.Tensor,
    vis_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `[B, K, Q, P]` dot products in FP64 via inner-dim `sum(dim=-1)` (chunked over Q).

    Unlike BLAS `bmm`/`einsum`, `sum(dim=-1)` uses an identical inner reduction tree for every
    `(b, k, q, p)` regardless of `P` (number of pages) or `Q`, guaranteeing exact bitwise
    invariance to invisible page padding. When `vis_pages` (`[B, Q, P]` bool) is supplied,
    per-query invisible pages are zeroed BEFORE multiplying so cross-query invisible NaNs
    never leak in forward OR backward (closes R5-P4!).
    """
    b, k_r, q_len, d_m = q_d.shape
    n_p = k_d.size(2)
    budget = 2_097_152  # <= 16 MiB FP64
    p_chunk = max(1, min(n_p, budget // max(1, b * k_r * d_m)))
    p_eff = min(n_p, p_chunk)
    q_chunk = max(1, min(q_len, budget // max(1, b * k_r * p_eff * d_m)))
    zeros_1 = k_d.new_zeros((1,))
    q_parts = []
    for q0 in range(0, q_len, q_chunk):
        q1 = min(q_len, q0 + q_chunk)
        q_sl = q_d[:, :, q0:q1].unsqueeze(3)  # [B, K, qc, 1, d_m]
        if p_chunk >= n_p:
            k_exp = k_d.unsqueeze(2)  # [B, K, 1, P, d_m]
            if vis_pages is not None:
                vp_sl = vis_pages[:, q0:q1, :].unsqueeze(1).unsqueeze(-1)
                k_exp = torch.where(vp_sl, k_exp, zeros_1)
            q_parts.append((q_sl * k_exp).sum(dim=-1))
        else:
            p_parts = []
            for p0 in range(0, n_p, p_chunk):
                p1 = min(n_p, p0 + p_chunk)
                k_exp = k_d[:, :, p0:p1].unsqueeze(2)
                if vis_pages is not None:
                    vp_sl = vis_pages[:, q0:q1, p0:p1].unsqueeze(1).unsqueeze(-1)
                    k_exp = torch.where(vp_sl, k_exp, zeros_1)
                p_parts.append((q_sl * k_exp).sum(dim=-1))
            q_parts.append(p_parts[0] if len(p_parts) == 1 else torch.cat(p_parts, dim=3))
    return q_parts[0] if len(q_parts) == 1 else torch.cat(q_parts, dim=2)


def _canonical_tree_sum(val: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Query-independent canonical power-of-2 binary-tree reduction along `dim` (closes R6-P6!).

    Masking inactive lanes BEFORE every pairwise step guarantees that appending ANY number of
    trailing invisible pages (even when another query in the batch makes them visible globally!)
    never changes the IEEE-754 reduction tree or sign bit of any earlier query (0.0 bitwise diff!).
    """
    dim = dim % val.ndim
    n_len = val.size(dim)
    if n_len == 0:
        out_shape = list(val.shape)
        out_shape.pop(dim)
        return val.new_zeros(out_shape)
    cur = torch.where(mask, val, torch.zeros_like(val))
    cur_act = mask
    if dim != val.ndim - 1:
        cur = cur.movedim(dim, -1)
        cur_act = cur_act.movedim(dim, -1)
    while cur.size(-1) > 1:
        if cur.size(-1) % 2 == 1:
            cur = F.pad(cur, (0, 1), value=0.0)
            cur_act = F.pad(cur_act, (0, 1), value=False)
        v_l = cur[..., 0::2]
        v_r = cur[..., 1::2]
        a_l = cur_act[..., 0::2]
        a_r = cur_act[..., 1::2]
        cur = torch.where(a_l & a_r, v_l + v_r, torch.where(a_r, v_r, v_l))
        cur_act = a_l | a_r
    return cur.squeeze(-1)


def _canonical_tree_logsumexp(val: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Query-independent canonical power-of-2 binary-tree logsumexp along `dim` (closes R6-P6 diagnostic drift!)."""
    dim = dim % val.ndim
    n_len = val.size(dim)
    if n_len == 0:
        out_shape = list(val.shape)
        out_shape.pop(dim)
        return torch.full(out_shape, -math.inf, dtype=val.dtype, device=val.device)
    cur = torch.where(mask, val, torch.full_like(val, -math.inf))
    cur_act = mask
    if dim != val.ndim - 1:
        cur = cur.movedim(dim, -1)
        cur_act = cur_act.movedim(dim, -1)
    while cur.size(-1) > 1:
        if cur.size(-1) % 2 == 1:
            cur = F.pad(cur, (0, 1), value=-math.inf)
            cur_act = F.pad(cur_act, (0, 1), value=False)
        v_l = cur[..., 0::2]
        v_r = cur[..., 1::2]
        a_l = cur_act[..., 0::2]
        a_r = cur_act[..., 1::2]
        both = a_l & a_r
        vl_s = torch.where(both, v_l, torch.zeros_like(v_l))
        vr_s = torch.where(both, v_r, torch.zeros_like(v_r))
        merged = torch.logaddexp(vl_s, vr_s)
        cur = torch.where(both, merged, torch.where(a_r, v_r, v_l))
        cur_act = a_l | a_r
    return cur.squeeze(-1)


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Overflow-safe & zero-grad-safe L2 normalization via detached max-abs prescaling (closes R8-P2 & R11-P5!)."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    xs = xf / scale
    norm = _safe_l2_norm(xs, dim=-1, keepdim=True)
    return xs / norm.clamp_min(eps / scale)


def _safe_soft_ball(v: torch.Tensor) -> torch.Tensor:
    """Overflow-safe SoftBall `v / sqrt(1 + ||v||_2^2 / d)` via detached max-abs prescaling (closes R8-P2 & R11-P5!)."""
    vf = v.float()
    d = float(vf.size(-1))
    scale = vf.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    vs = vf / scale
    inv_s = 1.0 / scale
    denom = torch.sqrt(inv_s * inv_s + (vs * vs).sum(dim=-1, keepdim=True) / d)
    return vs / denom


def _f64_to_ord_u64(x: float) -> int:
    """Gap-free strictly order-preserving bijection from finite IEEE-754 FP64 real values to uint64 (closes R16 Blocker 1!)."""
    if x == 0.0:
        return 0x8000000000000000
    bits = struct.unpack(">Q", struct.pack(">d", x))[0]
    if (bits & 0x8000000000000000) == 0:
        return bits ^ 0x8000000000000000
    return ((~bits) & 0xFFFFFFFFFFFFFFFF) + 1


def _ord_u64_to_f64(o: int) -> float:
    """Exact inverse of `_f64_to_ord_u64`."""
    if o == 0x8000000000000000:
        return 0.0
    if o > 0x8000000000000000:
        bits = o ^ 0x8000000000000000
    else:
        bits = (~(o - 1)) & 0xFFFFFFFFFFFFFFFF
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def _cmp_exact_quad(a1: Fraction, s1: Fraction, a2: Fraction, s2: Fraction) -> int:
    """Exact real-valued comparison of `a1 + sqrt(s1)` vs `a2 + sqrt(s2)` for `a1, a2 in Q`, `s1, s2 in Q>=0` (closes R11-P1!)."""
    if s1 == s2:
        return 1 if a1 > a2 else (-1 if a1 < a2 else 0)
    d = a1 - a2
    if d == 0:
        return 1 if s1 > s2 else -1
    if d > 0 and s1 > s2:
        return 1
    if d < 0 and s1 < s2:
        return -1
    if d < 0:
        return -_cmp_exact_quad(a2, s2, a1, s1)
    # Now d > 0 and 0 <= s1 < s2: compare d + sqrt(s1) vs sqrt(s2) <=> 2*d*sqrt(s1) vs (s2 - s1 - d^2).
    rhs = s2 - s1 - d * d
    if rhs < 0:
        return 1
    if rhs == 0:
        return 0 if s1 == 0 else 1
    lhs_sq = 4 * d * d * s1
    rhs_sq = rhs * rhs
    return 1 if lhs_sq > rhs_sq else (-1 if lhs_sq < rhs_sq else 0)


def _exact_page_upper_quad(
    q_row: list[float], k_rows: list[list[float]], tau_val: float
) -> tuple[Fraction, Fraction]:
    """Exact Lean real-valued page upper bound `min(h_box, m + sqrt(tau^2 * ||q||^2 * r^2))` as `(a, s)` for `a + sqrt(s)`."""
    d = len(q_row)
    n = len(k_rows)
    tau_f = Fraction(tau_val)
    q_f = [Fraction(x) for x in q_row]
    k_f = [[Fraction(x) for x in row] for row in k_rows]
    inv_n = Fraction(1, n)
    k_bar = [sum(k_f[i][j] for i in range(n)) * inv_n for j in range(d)]
    k_lo = [min(k_f[i][j] for i in range(n)) for j in range(d)]
    k_hi = [max(k_f[i][j] for i in range(n)) for j in range(d)]
    m_ex = tau_f * sum(q_f[j] * k_bar[j] for j in range(d))
    h_box_ex = tau_f * sum(q_f[j] * (k_hi[j] if q_f[j] >= 0 else k_lo[j]) for j in range(d))
    q_sq = sum(qj * qj for qj in q_f)
    r_sq = Fraction(0)
    for i in range(n):
        dist_sq = sum((k_f[i][j] - k_bar[j]) ** 2 for j in range(d))
        if dist_sq > r_sq:
            r_sq = dist_sq
    s_ex = tau_f * tau_f * q_sq * r_sq
    diff_box = h_box_ex - m_ex
    if diff_box <= 0 or diff_box * diff_box <= s_ex:
        return h_box_ex, Fraction(0)
    return m_ex, s_ex


def _exact_page_upper_quad_streamed(
    q_row: list[float],
    kp_page: torch.Tensor,
    vis_1d: torch.Tensor,
    tau_val: float,
) -> tuple[Fraction, Fraction] | None:
    """Memory-bounded streamed exact real upper bound `min(h_box, m + sqrt(tau^2*||q||^2*r^2))` (<= 2 MiB FP64, closes R11-M2!)."""
    p_sz, d = int(kp_page.size(0)), int(kp_page.size(1))
    n_vis = int(vis_1d.sum().item())
    if n_vis == 0:
        return None
    tau_f = Fraction(tau_val)
    q_f = [Fraction(x) for x in q_row]
    # 262,144 float64 elements = exact 2.00 MiB (2,097,152 bytes) strict sub-budget!
    m_chunk = max(1, min(4096, 262_144 // max(1, d)))
    k_sum = [Fraction(0)] * d
    k_lo: list[Fraction] | None = None
    k_hi: list[Fraction] | None = None
    for m0 in range(0, p_sz, m_chunk):
        m1 = min(p_sz, m0 + m_chunk)
        v_sl = vis_1d[m0:m1]
        if not bool(v_sl.any().item()):
            continue
        k_sl = kp_page[m0:m1][v_sl].detach().double()
        if not bool(torch.isfinite(k_sl).all().item()):
            return None
        for row in k_sl.cpu().tolist():
            r_f = [Fraction(x) for x in row]
            if k_lo is None or k_hi is None:
                k_lo = list(r_f)
                k_hi = list(r_f)
            else:
                for j, vj in enumerate(r_f):
                    if vj < k_lo[j]:
                        k_lo[j] = vj
                    if vj > k_hi[j]:
                        k_hi[j] = vj
            for j, vj in enumerate(r_f):
                k_sum[j] += vj
    assert k_lo is not None and k_hi is not None
    inv_n = Fraction(1, n_vis)
    k_bar = [s * inv_n for s in k_sum]
    m_ex = tau_f * sum(q_f[j] * k_bar[j] for j in range(d))
    h_box_ex = tau_f * sum(q_f[j] * (k_hi[j] if q_f[j] >= 0 else k_lo[j]) for j in range(d))
    q_sq = sum(qj * qj for qj in q_f)
    r_sq = Fraction(0)
    for m0 in range(0, p_sz, m_chunk):
        m1 = min(p_sz, m0 + m_chunk)
        v_sl = vis_1d[m0:m1]
        if not bool(v_sl.any().item()):
            continue
        k_sl = kp_page[m0:m1][v_sl].detach().double()
        for row in k_sl.cpu().tolist():
            dist_sq = sum((Fraction(row[j]) - k_bar[j]) ** 2 for j in range(d))
            if dist_sq > r_sq:
                r_sq = dist_sq
    s_ex = tau_f * tau_f * q_sq * r_sq
    diff_box = h_box_ex - m_ex
    if diff_box <= 0 or diff_box * diff_box <= s_ex:
        return h_box_ex, Fraction(0)
    return m_ex, s_ex


class _MemoryBoundedDenseRetrievalFn(torch.autograd.Function):
    """Flash-style O(B*K*(Q+M)*D) memory-bounded FP64 dense semantic retrieval (closes C1-R4!).

    NEVER allocates or saves 5D `[B, K, Q, M, D]` tensors: uses chunked FP64 GEMMs over `Q`
    (peak working memory < 32 MB, saved memory ~20 MB at N=2048 and ~96 MB at N=4096 vs 128 GiB!).
    Supports both `need_weights=False` (default training, zero `[B, K, Q, M]` output) and
    `need_weights=True` (exact differentiable grounding supervision!).
    """

    @staticmethod
    def forward(ctx, q_d, k_d, v_d, tau_d, null_l_d, vis_eff, need_weights: bool):
        b, k_r, q_len, d_m = q_d.shape
        m_len = k_d.size(2)
        q_chunk = max(1, min(q_len, 2_000_000 // max(1, b * k_r * max(m_len, 1))))
        q_chunk = min(q_chunk, 256)

        out_d = torch.empty((b, k_r, q_len, d_m), dtype=torch.float64, device=q_d.device)
        log_z_d = torch.empty((b, k_r, q_len, 1), dtype=torch.float64, device=q_d.device)
        w_out = (
            torch.empty((b, k_r, q_len, m_len), dtype=q_d.dtype, device=q_d.device)
            if need_weights
            else q_d.new_empty((0,), dtype=q_d.dtype)
        )
        kt_d = k_d.transpose(-1, -2)  # [B, K, D, M]
        zeros_1 = q_d.new_zeros((1,))
        neg_inf = -math.inf

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            qc = q1 - q0
            q_sl = q_d[:, :, q0:q1, :]  # [B, K, qc, D]
            vis_q = vis_eff[:, :, q0:q1, :]  # [B, 1 or K, qc, M]
            s_raw = torch.matmul(q_sl, kt_d)  # [B, K, qc, M]
            scores = (tau_d * s_raw).masked_fill(~vis_q, neg_inf)
            row_max = torch.maximum(null_l_d.expand(b, k_r, qc, 1), scores.amax(dim=-1, keepdim=True))
            e_null = (null_l_d - row_max).exp()  # [B, K, qc, 1]
            s_safe = torch.where(vis_q, scores - row_max, torch.full_like(scores, -1e9))
            e_m = torch.where(vis_q, s_safe.exp(), zeros_1)
            z = e_null + e_m.sum(dim=-1, keepdim=True)  # >= 1.0
            log_z_d[:, :, q0:q1, :] = row_max + z.log()
            w_m = e_m / z  # [B, K, qc, M]
            out_d[:, :, q0:q1, :] = torch.matmul(w_m, v_d)
            if need_weights:
                w_out[:, :, q0:q1, :] = w_m

        ctx.save_for_backward(q_d, k_d, v_d, tau_d, null_l_d, vis_eff, out_d, log_z_d)
        ctx.need_weights = bool(need_weights)
        ctx.q_chunk = int(q_chunk)
        return out_d, w_out

    @staticmethod
    def backward(ctx, d_out, d_w):
        q_d, k_d, v_d, tau_d, null_l_d, vis_eff, out_d, log_z_d = ctx.saved_tensors
        b, k_r, q_len, d_m = q_d.shape
        has_do = d_out is not None
        has_dw = ctx.need_weights and (d_w is not None) and (d_w.numel() > 0)
        if not has_do and not has_dw:
            return None, None, None, None, None, None, None

        dq = torch.zeros_like(q_d) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k_d) if ctx.needs_input_grad[1] else None
        dv = torch.zeros_like(v_d) if ctx.needs_input_grad[2] else None
        dtau = torch.zeros_like(tau_d) if ctx.needs_input_grad[3] else None
        dnull = torch.zeros_like(null_l_d) if ctx.needs_input_grad[4] else None

        kt_d = k_d.transpose(-1, -2)
        vt_d = v_d.transpose(-1, -2)
        zeros_1 = q_d.new_zeros((1,))
        q_chunk = ctx.q_chunk

        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            q_sl = q_d[:, :, q0:q1, :]
            vis_q = vis_eff[:, :, q0:q1, :]
            lz_sl = log_z_d[:, :, q0:q1, :]
            s_raw = torch.matmul(q_sl, kt_d)
            scores = tau_d * s_raw
            w_m = torch.where(
                vis_q,
                torch.where(vis_q, scores - lz_sl, zeros_1).clamp_min(-1e9).exp(),
                zeros_1,
            )
            w_null = (null_l_d - lz_sl).exp()

            if has_do:
                do_sl = d_out[:, :, q0:q1, :].double()
                o_sl = out_d[:, :, q0:q1, :]
                if dv is not None:
                    dv.add_(torch.matmul(w_m.transpose(-1, -2), do_sl))
                dw_m = torch.matmul(do_sl, vt_d)
                d_dot = (o_sl * do_sl).sum(dim=-1, keepdim=True)
            else:
                dw_m = None
                d_dot = torch.zeros((b, k_r, q1 - q0, 1), dtype=torch.float64, device=q_d.device)

            if has_dw:
                dw_ext = d_w[:, :, q0:q1, :].double()
                dw_m = dw_ext if dw_m is None else (dw_m + dw_ext)
                d_dot = d_dot + (w_m * dw_ext).sum(dim=-1, keepdim=True)

            ds_m = w_m * (dw_m - d_dot)  # exact 0.0 where ~vis_q
            if dnull is not None:
                dnull.add_((-w_null * d_dot).sum(dim=(0, 2, 3), keepdim=True))
            if dtau is not None:
                dtau.add_((ds_m * s_raw).sum(dim=(0, 2, 3), keepdim=True))
            if dq is not None:
                dq[:, :, q0:q1, :] = tau_d * torch.matmul(ds_m, k_d)
            if dk is not None:
                dk.add_(tau_d * torch.matmul(ds_m.transpose(-1, -2), q_sl))

        return dq, dk, dv, dtau, dnull, None, None


class SemanticEvidenceHeadV66(nn.Module):
    """Unified terminal Semantic Evidence Memory & Nonlinear Fusion Head (Lean `SemanticPagingV66`).

    Strictly outside reversible `advance()` / `invert()`:
      - Modality-aware key/value projections for BOTH rail states (`text/summary`, dim `D`)
        and external `FineEvidenceMemory` (`fine_dim`, e.g. high-res 2D image patches).
      - `K_read` independent semantic read heads (`d_mem` per head, default `K_read=4, d_mem=64`).
      - Learned inverse temperature `tau = exp(log_tau)` (init `8.0`, fixing `1/sqrt(64)` collapse)
        and learned positive null weight `u = exp(null_logit) > 0` per read head.
      - `SoftBall` payload bounding (`||v_j||_2 <= sqrt(d_mem)` -> exact `M = sqrt(d_mem)`).
      - Nonlinear terminal fusion MLP `DeltaH = MLP(H_t, r_t^1..K)` initialized with zero output
        projection so Step 0 recovers the exact v6.5 baseline (`terminalFusedLogits_zero_fusion`).
      - Supports BOTH `mode="dense"` (`visibleDenseRetrieval`) AND `mode="paged"`
        (`pagedRetrieval` with exact geometric box+ball interval `[l_c, h_c]`, capped midpoint
        proxy `min((exp lo + exp hi)/2, 2*exp m)`, weighted Jensen `Z_lb`, and computable
        Euclidean error certificate `||y_paged - y_dense||_2 <= min(2M, 2M * E_tail / Z_lb)`)
        on 100% identical trained weights!
    """

    def __init__(
        self,
        rail_dim: int,
        fine_dim: int = 128,
        k_reads: int = 4,
        d_mem: int = 64,
        init_tau: float = 8.0,
        init_null_logit: float = 0.0,
        page_size: int = 16,
        open_pages: int = 4,
        include_rail_memory: bool = True,
    ):
        super().__init__()
        self.rail_dim = int(rail_dim)
        self.fine_dim = int(fine_dim)
        self.k_reads = int(k_reads)
        self.d_mem = int(d_mem)
        self.page_size = int(page_size)
        self.open_pages = int(open_pages)
        self.include_rail_memory = bool(include_rail_memory)

        # Query projection from terminal rail state H_L -> [B, N, K_read, d_mem]
        self.wq = nn.Linear(rail_dim, k_reads * d_mem, bias=False)
        # Modality-specific K/V projections: text/rail branch vs fine visual patch branch
        self.wk_rail = nn.Linear(rail_dim, k_reads * d_mem, bias=False)
        self.wv_rail = nn.Linear(rail_dim, k_reads * d_mem, bias=False)
        self.wk_fine = nn.Linear(fine_dim, k_reads * d_mem, bias=False)
        self.wv_fine = nn.Linear(fine_dim, k_reads * d_mem, bias=False)
        # 2D spatial coord encoding added into fine visual keys for spatial grounding
        self.fine_pos_proj = nn.Linear(2, k_reads * d_mem, bias=False)

        # Learned inverse temperature `tau = exp(log_tau)` & positive null weight `u = exp(null_logit)`
        self.log_tau = nn.Parameter(torch.full((k_reads,), math.log(float(init_tau))))
        self.null_logit = nn.Parameter(torch.full((k_reads,), float(init_null_logit)))

        # Nonlinear multi-read terminal fusion MLP (zero-init output -> exact v6.5 start!)
        fus_in = rail_dim + k_reads * d_mem
        fus_hid = max(rail_dim, k_reads * d_mem)
        self.fusion_in = nn.Linear(fus_in, fus_hid, bias=True)
        self.fusion_out = nn.Linear(fus_hid, rail_dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.wq.weight, std=0.02)
            nn.init.normal_(self.wk_rail.weight, std=0.02)
            nn.init.normal_(self.wv_rail.weight, std=0.02)
            nn.init.normal_(self.wk_fine.weight, std=0.02)
            nn.init.normal_(self.wv_fine.weight, std=0.02)
            nn.init.normal_(self.fine_pos_proj.weight, std=0.02)
            nn.init.zeros_(self.fusion_out.weight)

    def _build_memory(
        self,
        h_full: torch.Tensor,
        meta: MultimodalBatchMeta,
        *,
        rail_nonfin: torch.Tensor | None = None,
        return_nonfin: bool = False,
    ) -> tuple:
        """Assemble unified evidence memory `(k_mem, v_mem, mem_doc, mem_ev, mem_valid, n_fine[, mem_nonfin])`.

        Casts inputs to projection weight dtypes BEFORE finiteness checks and sanitizes BOTH
        invalid AND nonfinite/overflowing features/coordinates/rails BEFORE linear projections
        so valid future NaN/FP64-overflow patches never contaminate gradients (closes R5-P4 & R7-P5!).
        When `return_nonfin=False`, nonfinite valid entries are marked as NaN on the returned
        `(k_mem, v_mem)` views so direct 6-tuple callers preserve nonfinite detection semantics.
        """
        b, n, _ = h_full.shape
        k_parts, v_parts, d_parts, e_parts, val_parts, nf_parts = [], [], [], [], [], []
        n_fine = 0

        if meta.fine_mem is not None and meta.fine_mem.feats.size(1) > 0:
            fm = meta.fine_mem
            m_f = fm.feats.size(1)
            n_fine = m_f
            f_val_b = fm.valid.bool()
            f_cast = fm.feats.to(self.wk_fine.weight.dtype)
            f_fin_b = torch.isfinite(fm.feats).all(dim=-1) & torch.isfinite(f_cast).all(dim=-1)  # [B, M_f]
            if fm.pos_yx is not None:
                p_cast = fm.pos_yx.to(self.fine_pos_proj.weight.dtype)
                p_fin_b = torch.isfinite(fm.pos_yx).all(dim=-1) & torch.isfinite(p_cast).all(dim=-1)
            else:
                p_cast = None
                p_fin_b = torch.ones_like(f_fin_b)
            f_clean_mask = f_val_b & f_fin_b & p_fin_b
            f_clean_u = f_clean_mask.unsqueeze(-1)
            f_in = torch.where(f_clean_u, f_cast, torch.zeros_like(f_cast))
            kf_raw = self.wk_fine(f_in)
            if p_cast is not None:
                p_in = torch.where(f_clean_u, p_cast, torch.zeros_like(p_cast))
                kf_raw = kf_raw + self.fine_pos_proj(p_in)
            vf_raw = self.wv_fine(f_in)
            kf_f32 = kf_raw.float()
            vf_f32 = vf_raw.float()
            # Catch projection-generated overflow (FP16/FP32/FP64 -> +inf) BEFORE normalization/SoftBall (closes R8-P2!)
            kf_fin = torch.isfinite(kf_raw).all(dim=-1) & torch.isfinite(kf_f32).all(dim=-1)
            vf_fin = torch.isfinite(vf_raw).all(dim=-1) & torch.isfinite(vf_f32).all(dim=-1)
            f_proj_fin = kf_fin & vf_fin
            kf_safe = torch.where(f_proj_fin.unsqueeze(-1), kf_f32, torch.zeros_like(kf_f32))
            vf_safe = torch.where(f_proj_fin.unsqueeze(-1), vf_f32, torch.zeros_like(vf_f32))
            kf = _safe_l2_normalize(kf_safe.view(b, m_f, self.k_reads, self.d_mem), eps=1e-6)
            vf = _safe_soft_ball(vf_safe.view(b, m_f, self.k_reads, self.d_mem))
            k_parts.append(kf)
            v_parts.append(vf)
            d_parts.append(fm.doc_id.to(torch.int64))
            e_parts.append(fm.event_id.to(torch.int64))
            val_parts.append(f_val_b)
            nf_parts.append(f_val_b & (~(f_fin_b & p_fin_b & f_proj_fin)))

        if self.include_rail_memory and n > 0:
            h_cast = h_full.to(self.wk_rail.weight.dtype)
            h_fin_b = torch.isfinite(h_full).all(dim=-1) & torch.isfinite(h_cast).all(dim=-1)  # [B, N]
            if rail_nonfin is not None:
                h_fin_b = h_fin_b & (~rail_nonfin.bool())
            h_in = torch.where(h_fin_b.unsqueeze(-1), h_cast, torch.zeros_like(h_cast))
            kr_raw = self.wk_rail(h_in)
            vr_raw = self.wv_rail(h_in)
            kr_f32 = kr_raw.float()
            vr_f32 = vr_raw.float()
            r_proj_fin = (
                torch.isfinite(kr_raw).all(dim=-1)
                & torch.isfinite(kr_f32).all(dim=-1)
                & torch.isfinite(vr_raw).all(dim=-1)
                & torch.isfinite(vr_f32).all(dim=-1)
            )
            kr_safe = torch.where(r_proj_fin.unsqueeze(-1), kr_f32, torch.zeros_like(kr_f32))
            vr_safe = torch.where(r_proj_fin.unsqueeze(-1), vr_f32, torch.zeros_like(vr_f32))
            kr = _safe_l2_normalize(kr_safe.view(b, n, self.k_reads, self.d_mem), eps=1e-6)
            vr = _safe_soft_ball(vr_safe.view(b, n, self.k_reads, self.d_mem))
            k_parts.append(kr)
            v_parts.append(vr)
            d_parts.append(meta.doc_id.to(torch.int64))
            e_parts.append(meta.event_id.to(torch.int64))
            val_parts.append(torch.ones((b, n), dtype=torch.bool, device=h_full.device))
            nf_parts.append(~(h_fin_b & r_proj_fin))

        if not k_parts:
            empty_k = h_full.new_zeros((b, 0, self.k_reads, self.d_mem), dtype=torch.float32)
            empty_i = h_full.new_zeros((b, 0), dtype=torch.int64)
            empty_b = h_full.new_zeros((b, 0), dtype=torch.bool)
            if return_nonfin:
                return empty_k, empty_k, empty_i, empty_i, empty_b, 0, empty_b
            return empty_k, empty_k, empty_i, empty_i, empty_b, 0

        k_cat = torch.cat(k_parts, dim=1)
        v_cat = torch.cat(v_parts, dim=1)
        d_cat = torch.cat(d_parts, dim=1)
        e_cat = torch.cat(e_parts, dim=1)
        val_cat = torch.cat(val_parts, dim=1)
        nf_cat = torch.cat(nf_parts, dim=1)
        if return_nonfin:
            return k_cat, v_cat, d_cat, e_cat, val_cat, n_fine, nf_cat
        if bool(nf_cat.any().item()):
            nf_u = nf_cat.unsqueeze(-1).unsqueeze(-1)
            nan_k = torch.full_like(k_cat, float("nan"))
            k_cat = torch.where(nf_u, nan_k, k_cat)
            v_cat = torch.where(nf_u, nan_k, v_cat)
        return k_cat, v_cat, d_cat, e_cat, val_cat, n_fine

    def retrieve_dense(
        self,
        q_norm: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        vis_mask: torch.Tensor,
        *,
        need_weights: bool = True,
        mem_nonfin_bm: torch.Tensor | None = None,
        return_bad_mask: bool = False,
    ):
        """Exact Lean `visibleDenseRetrieval` in memory-bounded FP64 arithmetic (closes R5-P4, R6-P5, R7-P5, C1-R4!)."""
        with _autocast_disabled(q_norm.device):
            b, q_len, k_r, d_m = q_norm.shape
            m_len = k_mem.size(1)
            if m_len == 0 or b == 0 or q_len == 0:
                empty_r = q_norm.new_zeros((b, q_len, k_r, d_m), dtype=torch.float32)
                empty_w = q_norm.new_zeros((b, k_r, q_len, m_len), dtype=torch.float32)
                if return_bad_mask:
                    return empty_r, empty_w, q_norm.new_zeros((b, k_r, q_len), dtype=torch.bool)
                return empty_r, empty_w
            tau_d = self.log_tau.float().clamp(-4.0, 4.0).exp().double().view(1, k_r, 1, 1)
            null_l_d = self.null_logit.float().clamp(-10.0, 10.0).double().view(1, k_r, 1, 1)

            q_f32 = q_norm.float()
            k_f32 = k_mem.float()
            v_f32 = v_mem.float()
            q_fin_bqk = torch.isfinite(q_f32).all(dim=-1)  # [B, Q, K]
            rec_fin_bmk = torch.isfinite(k_f32).all(dim=-1) & torch.isfinite(v_f32).all(dim=-1)  # [B, M, K]
            if mem_nonfin_bm is not None:
                rec_fin_bmk = rec_fin_bmk & (~mem_nonfin_bm).unsqueeze(-1)
            rec_fin_bkm = rec_fin_bmk.permute(0, 2, 1)  # [B, K, M]
            q_clean = torch.where(q_fin_bqk.unsqueeze(-1), q_f32, torch.zeros_like(q_f32))
            k_clean = torch.where(rec_fin_bmk.unsqueeze(-1), k_f32, torch.zeros_like(k_f32))
            v_clean = torch.where(rec_fin_bmk.unsqueeze(-1), v_f32, torch.zeros_like(v_f32))
            q_bad_bkq = (
                (vis_mask.unsqueeze(1) & (~rec_fin_bkm).unsqueeze(2)).any(dim=-1)
                | (~q_fin_bqk.permute(0, 2, 1))
            )  # [B, K, Q]
            # Always save a privately owned visibility snapshot independent of caller/aux storage (closes R8-P1!)
            if bool(rec_fin_bkm.all().item()):
                vis_eff = vis_mask.detach().clone().unsqueeze(1)
            else:
                vis_eff = (vis_mask.unsqueeze(1) & rec_fin_bkm.unsqueeze(2)).detach().clone()

            q_d = q_clean.double().permute(0, 2, 1, 3)  # [B, K, Q, d_m]
            k_d = k_clean.double().permute(0, 2, 1, 3)  # [B, K, M, d_m]
            v_d = v_clean.double().permute(0, 2, 1, 3)  # [B, K, M, d_m]

            out_d, w_d = _MemoryBoundedDenseRetrievalFn.apply(
                q_d, k_d, v_d, tau_d, null_l_d, vis_eff, bool(need_weights)
            )
            reads = out_d.to(torch.float32).permute(0, 2, 1, 3)
            w_mem = w_d.to(torch.float32)
            if return_bad_mask:
                return reads, w_mem, q_bad_bkq
            if bool(q_bad_bkq.any().item()):
                reads = torch.where(
                    q_bad_bkq.permute(0, 2, 1).unsqueeze(-1),
                    torch.full_like(reads, float("nan")),
                    reads,
                )
                if need_weights and w_mem.numel() > 0:
                    w_mem = torch.where(
                        q_bad_bkq.unsqueeze(-1),
                        torch.full_like(w_mem, float("nan")),
                        w_mem,
                    )
            return reads, w_mem

    def retrieve_paged(
        self,
        q_norm: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        vis_mask: torch.Tensor,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        mem_nonfin_bm: torch.Tensor | None = None,
        return_bad_mask: bool = False,
        need_cert: bool = True,
    ):
        """Exact log-domain Lean `pagedRetrieval` + `paged_euclidean_error_cert` on identical weights.

        Guarantees (closing Astra R3 §6.2–§6.3, R4 §4.3–§4.4, R5-P4/P5/P6, R6-P3/P5/P6, R7-P5, & C1-R4):
          - Memory-bounded chunked checkpointing along `Q` when `Q > 256` under autograd -> `< 150 MB`
            saved VRAM even at `N = 4096, B = 2`!
          - Query-independent canonical power-of-2 tree reductions for BOTH outputs AND `log_e_tail`
            certificates + sorted ascending opened-page IDs -> 0.0 bitwise multi-query invariance!
          - End-to-end nonfinite isolation (`mem_nonfin_bm` + per-row sanitization -> 0 NaN grad leaks!).
          - Accumulation-aware outward-rounded FP32 numerical certificate valid even at saturation & M=65,536.
        """
        b, q_len, k_r, d_m = q_norm.shape
        m_len = k_mem.size(1)
        p_sz = self.page_size if page_size is None else int(page_size)
        p_open = self.open_pages if open_pages is None else int(open_pages)

        if m_len == 0 or b == 0 or q_len == 0:
            empty_r = q_norm.new_zeros((b, q_len, k_r, d_m), dtype=torch.float32)
            if not need_cert:
                info = {}
            else:
                empty_cert = q_norm.new_zeros((b, k_r, q_len), dtype=torch.float32)
                keep_exact_cert = (b * k_r * q_len <= 2_097_152)
                info = {
                    "mean_cert_l2": 0.0,
                    "max_cert_l2": 0.0,
                    "mean_e_tail": 0.0,
                    "mean_e_tail_rel": 0.0,
                    "open_fraction": 0.0,
                    "cert_l2_tensor": empty_cert,
                    "cert_l2_exact_real_tensor": empty_cert.double() if keep_exact_cert else None,
                    "cert_l2_fp32_safe_tensor": empty_cert,
                }
                if not keep_exact_cert:
                    info["cert_l2_exact_real_omitted"] = True
            if return_bad_mask:
                return empty_r, info, q_norm.new_zeros((b, k_r, q_len), dtype=torch.bool)
            return empty_r, info

        # Memory-bounded (B, K, Q) chunking for BOTH training (checkpointed with immutable mask snapshots!)
        # AND inference, strictly bounding ALL page-summary, mask-count, and opened-page FP64 tensors <= 16 MiB (closes R11-M2!).
        vis_snap = vis_mask.detach().clone()
        nf_snap = None if mem_nonfin_bm is None else mem_nonfin_bm.detach().clone()
        page_budget = 2_097_152  # <= 16 MiB FP64 strictly enforced!
        n_pages_est = max(1, (m_len + p_sz - 1) // p_sz)
        n_pages_pad = n_pages_est + (n_pages_est & 1)  # account for odd-length canonical tree padding
        k_open_est = min(p_open, n_pages_est)
        b_blk = max(1, min(b, page_budget // max(1, k_r * n_pages_pad * d_m)))
        b_eff = min(b, b_blk)
        k_blk = max(1, min(k_r, page_budget // max(1, b_eff * n_pages_pad * d_m)))
        k_eff = min(k_r, k_blk)
        q_blk_q = page_budget // max(1, b_eff * k_eff * d_m)
        q_blk_pages = min(65536, page_budget) // max(1, b_eff * k_eff * n_pages_pad)
        q_blk_part = page_budget // max(1, b_eff * k_eff * n_pages_est * d_m)
        q_blk_open = (page_budget // max(1, b_eff * k_eff * k_open_est * p_sz * d_m)) if k_open_est > 0 else 256
        q_blk = max(1, min(q_len, q_blk_q, q_blk_pages, q_blk_part, q_blk_open, 256))
        needs_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (q_norm, k_mem, v_mem, self.log_tau, self.null_logit)
        )
        if (b > b_blk) or (k_r > k_blk) or (q_len > q_blk):
            nf_dummy = q_norm.new_zeros((0,), dtype=torch.bool)
            has_nf = nf_snap is not None

            def _chunk_fn(_q, _k, _v, _lt, _nl, _vis, _nf):
                y_c, _, _ = self._retrieve_paged_single(
                    _q, _k, _v, _vis, p_sz, p_open,
                    mem_nonfin_bm=(_nf if has_nf else None), need_cert=False,
                    log_tau_override=_lt, null_logit_override=_nl,
                )
                return y_c

            keep_exact_cert = bool(need_cert) and (b * k_r * q_len <= page_budget)
            y_b_parts, bad_b_parts = [], []
            cl2_b, cd_b, cs_b = [], [], []
            cert_sum = 0.0
            cert_max = 0.0
            et_sum = 0.0
            etr_sum = 0.0
            of_sum = 0.0
            tot_bkq = 0
            for b0 in range(0, b, b_blk):
                b1 = min(b, b0 + b_blk)
                bc = b1 - b0
                nf_b = nf_snap[b0:b1].contiguous() if has_nf else nf_dummy
                y_k_parts, bad_k_parts = [], []
                cl2_k, cd_k, cs_k = [], [], []
                for k0 in range(0, k_r, k_blk):
                    k1 = min(k_r, k0 + k_blk)
                    kc = k1 - k0
                    k_sl = k_mem[b0:b1, :, k0:k1]
                    v_sl = v_mem[b0:b1, :, k0:k1]
                    lt_sl = self.log_tau[k0:k1]
                    nl_sl = self.null_logit[k0:k1]
                    y_q_parts, bad_q_parts = [], []
                    cl2_q, cd_q, cs_q = [], [], []
                    for q0 in range(0, q_len, q_blk):
                        q1 = min(q_len, q0 + q_blk)
                        qc = q1 - q0
                        q_sl = q_norm[b0:b1, q0:q1, k0:k1]
                        vis_sl = vis_snap[b0:b1, q0:q1].contiguous()
                        if needs_grad:
                            y_c = torch.utils.checkpoint.checkpoint(
                                _chunk_fn, q_sl, k_sl, v_sl, lt_sl, nl_sl, vis_sl, nf_b,
                                use_reentrant=False,
                            )
                            y_q_parts.append(y_c)
                            with torch.no_grad():
                                _, c_info, b_c = self._retrieve_paged_single(
                                    q_sl.detach(), k_sl.detach(), v_sl.detach(), vis_sl, p_sz, p_open,
                                    mem_nonfin_bm=(nf_b if has_nf else None), need_cert=need_cert,
                                    log_tau_override=lt_sl.detach(), null_logit_override=nl_sl.detach(),
                                )
                        else:
                            y_c, c_info, b_c = self._retrieve_paged_single(
                                q_sl, k_sl, v_sl, vis_sl, p_sz, p_open,
                                mem_nonfin_bm=(nf_b if has_nf else None), need_cert=need_cert,
                                log_tau_override=lt_sl, null_logit_override=nl_sl,
                            )
                            y_q_parts.append(y_c)
                        bad_q_parts.append(b_c)
                        if need_cert:
                            w_bkq = bc * kc * qc
                            tot_bkq += w_bkq
                            # Exact FP64 scalar sum (0 extra FP64 array allocation — closes R15 #5!)
                            cert_sum += float(c_info["cert_l2_tensor"].sum(dtype=torch.float64).item())
                            cert_max = max(cert_max, float(c_info["max_cert_l2"]))
                            et_sum += c_info["mean_e_tail"] * w_bkq
                            etr_sum += c_info["mean_e_tail_rel"] * w_bkq
                            of_sum += c_info["open_fraction"] * w_bkq
                            cl2_q.append(c_info["cert_l2_tensor"])
                            if keep_exact_cert:
                                cd_q.append(c_info["cert_l2_exact_real_tensor"])
                            cs_q.append(c_info["cert_l2_fp32_safe_tensor"])
                    y_k_parts.append(y_q_parts[0] if len(y_q_parts) == 1 else torch.cat(y_q_parts, dim=1))
                    bad_k_parts.append(bad_q_parts[0] if len(bad_q_parts) == 1 else torch.cat(bad_q_parts, dim=2))
                    if need_cert:
                        cl2_k.append(cl2_q[0] if len(cl2_q) == 1 else torch.cat(cl2_q, dim=2))
                        if keep_exact_cert:
                            cd_k.append(cd_q[0] if len(cd_q) == 1 else torch.cat(cd_q, dim=2))
                        cs_k.append(cs_q[0] if len(cs_q) == 1 else torch.cat(cs_q, dim=2))
                y_b_parts.append(y_k_parts[0] if len(y_k_parts) == 1 else torch.cat(y_k_parts, dim=2))
                bad_b_parts.append(bad_k_parts[0] if len(bad_k_parts) == 1 else torch.cat(bad_k_parts, dim=1))
                if need_cert:
                    cl2_b.append(cl2_k[0] if len(cl2_k) == 1 else torch.cat(cl2_k, dim=1))
                    if keep_exact_cert:
                        cd_b.append(cd_k[0] if len(cd_k) == 1 else torch.cat(cd_k, dim=1))
                    cs_b.append(cs_k[0] if len(cs_k) == 1 else torch.cat(cs_k, dim=1))

            y_all = y_b_parts[0] if len(y_b_parts) == 1 else torch.cat(y_b_parts, dim=0)
            q_bad_all = bad_b_parts[0] if len(bad_b_parts) == 1 else torch.cat(bad_b_parts, dim=0)
            if need_cert:
                c_l2 = cl2_b[0] if len(cl2_b) == 1 else torch.cat(cl2_b, dim=0)
                c_d = (cd_b[0] if len(cd_b) == 1 else torch.cat(cd_b, dim=0)) if keep_exact_cert else None
                c_s = cs_b[0] if len(cs_b) == 1 else torch.cat(cs_b, dim=0)
                denom_bkq = float(max(1, tot_bkq))
                mean_c_f64 = min(float(cert_max), float(cert_sum / denom_bkq))
                cert_info = {
                    "mean_cert_l2": mean_c_f64,
                    "max_cert_l2": float(cert_max),
                    "mean_e_tail": float(et_sum / denom_bkq),
                    "mean_e_tail_rel": float(etr_sum / denom_bkq),
                    "open_fraction": float(of_sum / denom_bkq),
                    "cert_l2_tensor": c_l2,
                    "cert_l2_exact_real_tensor": c_d,
                    "cert_l2_fp32_safe_tensor": c_s,
                }
                if not keep_exact_cert:
                    cert_info["cert_l2_exact_real_omitted"] = True
            else:
                cert_info = {}
            if return_bad_mask:
                return y_all, cert_info, q_bad_all
            if bool(q_bad_all.any().item()):
                y_all = torch.where(
                    q_bad_all.permute(0, 2, 1).unsqueeze(-1),
                    torch.full_like(y_all, float("nan")),
                    y_all,
                )
            return y_all, cert_info

        y_clean, cert_info, q_bad_bkq = self._retrieve_paged_single(
            q_norm, k_mem, v_mem, vis_snap, p_sz, p_open,
            mem_nonfin_bm=nf_snap, need_cert=need_cert,
        )
        if return_bad_mask:
            return y_clean, cert_info, q_bad_bkq
        if bool(q_bad_bkq.any().item()):
            y_clean = torch.where(
                q_bad_bkq.permute(0, 2, 1).unsqueeze(-1),
                torch.full_like(y_clean, float("nan")),
                y_clean,
            )
        return y_clean, cert_info

    def _retrieve_paged_single(
        self,
        q_norm: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        vis_mask: torch.Tensor,
        p_sz: int,
        p_open: int,
        *,
        mem_nonfin_bm: torch.Tensor | None = None,
        need_cert: bool = True,
        log_tau_override: torch.Tensor | None = None,
        null_logit_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        with _autocast_disabled(q_norm.device):
            q_norm = q_norm.float()
            k_mem = k_mem.float()
            v_mem = v_mem.float()
            b, q_len, k_r, d_m = q_norm.shape
            m_len = k_mem.size(1)

            lt_p = self.log_tau if log_tau_override is None else log_tau_override
            nl_p = self.null_logit if null_logit_override is None else null_logit_override
            tau_f = lt_p.float().clamp(-4.0, 4.0).exp().view(1, k_r, 1, 1)
            null_l_f = nl_p.float().clamp(-10.0, 10.0).view(1, k_r, 1, 1)
            tau_d = tau_f.double()
            null_l_d = null_l_f.double()

            # Sanitize nonfinite rows BEFORE page summaries & shared reductions so visible NaNs on
            # query B NEVER contaminate query A's backward gradients via `0 * NaN` (closes R6-P5 & R7-P5!).
            q_fin_bqk = torch.isfinite(q_norm).all(dim=-1)  # [B, Q, K]
            rec_fin_bmk = torch.isfinite(k_mem).all(dim=-1) & torch.isfinite(v_mem).all(dim=-1)  # [B, M, K]
            if mem_nonfin_bm is not None:
                rec_fin_bmk = rec_fin_bmk & (~mem_nonfin_bm).unsqueeze(-1)
            q_bad_bkq = (
                (vis_mask.unsqueeze(1) & (~rec_fin_bmk.permute(0, 2, 1)).unsqueeze(2)).any(dim=-1)
                | (~q_fin_bqk.permute(0, 2, 1))
            )  # [B, K, Q]
            q_norm = torch.where(q_fin_bqk.unsqueeze(-1), q_norm, torch.zeros_like(q_norm))
            k_mem = torch.where(rec_fin_bmk.unsqueeze(-1), k_mem, torch.zeros_like(k_mem))
            v_mem = torch.where(rec_fin_bmk.unsqueeze(-1), v_mem, torch.zeros_like(v_mem))

            # Pad memory dimension M to multiple of page_size `p_sz`
            pad_m = (-m_len) % p_sz
            n_pages = (m_len + pad_m) // p_sz
            if pad_m > 0:
                k_pad = F.pad(k_mem, (0, 0, 0, 0, 0, pad_m))
                v_pad = F.pad(v_mem, (0, 0, 0, 0, 0, pad_m))
                vis_pad = F.pad(vis_mask, (0, pad_m), value=False)
            else:
                k_pad, v_pad, vis_pad = k_mem, v_mem, vis_mask

            # Reshape into pages: [B, K, P, p_sz, d_m] and vis [B, Q, P, p_sz]
            kp = k_pad.permute(0, 2, 1, 3).view(b, k_r, n_pages, p_sz, d_m)
            vp = v_pad.permute(0, 2, 1, 3).view(b, k_r, n_pages, p_sz, d_m)
            vis_p = vis_pad.view(b, q_len, n_pages, p_sz)  # [B, Q, P, p_sz]

            # Strip trailing completely-invisible pages BEFORE any page reduction (closes R5-P5!)
            any_vis_page = vis_p.any(dim=(0, 1, 3))  # [P]
            vis_page_indices = any_vis_page.nonzero(as_tuple=False)
            if vis_page_indices.numel() == 0:
                # Return graph-connected zero tensor matching retrieve_dense differentiability (closes R8-M3!)
                y_zero = (
                    (q_norm * 0.0)
                    + (k_mem[:, :1] * 0.0).sum()
                    + (v_mem[:, :1] * 0.0).sum()
                    + (lt_p * 0.0).sum()
                    + (nl_p * 0.0).sum()
                )
                if not need_cert:
                    return y_zero, {}, q_bad_bkq
                empty_cert = q_norm.new_zeros((b, k_r, q_len), dtype=torch.float32)
                keep_exact_cert = (b * k_r * q_len <= 2_097_152)
                z_info = {
                    "mean_cert_l2": 0.0,
                    "max_cert_l2": 0.0,
                    "mean_e_tail": 0.0,
                    "mean_e_tail_rel": 0.0,
                    "open_fraction": 0.0,
                    "cert_l2_tensor": empty_cert,
                    "cert_l2_exact_real_tensor": empty_cert.double() if keep_exact_cert else None,
                    "cert_l2_fp32_safe_tensor": empty_cert,
                }
                if not keep_exact_cert:
                    z_info["cert_l2_exact_real_omitted"] = True
                return y_zero, z_info, q_bad_bkq
            eff_n_pages = int(vis_page_indices[-1].item()) + 1
            if eff_n_pages < n_pages:
                kp = kp[:, :, :eff_n_pages]
                vp = vp[:, :, :eff_n_pages]
                vis_p = vis_p[:, :, :eff_n_pages]
                n_pages = eff_n_pages

            full_budget = 2_097_152  # <= 16 MiB FP64 strictly enforced
            n_pages_pad = n_pages + (n_pages & 1)
            if b * k_r * q_len * n_pages_pad > full_budget:
                return self._retrieve_paged_huge_pages(
                    q_norm, kp, vp, vis_p, tau_d, null_l_d, q_bad_bkq,
                    m_len=m_len, p_sz=p_sz, p_open=p_open, need_cert=need_cert,
                )

            # Sum bool mask directly (zero intermediate FP64 [B, Q, P, p_sz] allocation — closes R11-M2!)
            w_cnt = vis_p.sum(dim=-1).to(torch.float64)  # [B, Q, P]
            has_vis = w_cnt > 0  # [B, Q, P]
            is_partial = has_vis & (w_cnt < float(p_sz))  # [B, Q, P]
            is_full_vis = has_vis & (~is_partial)  # [B, Q, P]

            q_t = q_norm.permute(0, 2, 1, 3)  # [B, K, Q, d_m] FP32
            q_d = q_t.double()
            q_l2_d = _safe_l2_norm(q_d, dim=-1, keepdim=True)  # [B, K, Q, 1] FP64
            zeros_d = q_d.new_zeros((1,))
            # Explicit Lean `q >= 0` sign split preserves exact analytical derivative at q_i == 0 (closes R8-P3!)
            q_pos_d = torch.where(q_d >= 0.0, q_d, zeros_d)
            q_neg_d = torch.where(q_d >= 0.0, zeros_d, q_d)

            # 1 & 2. Memory-bounded (<= 16 MiB FP64) full-page geometry, value sums & page bounds (closes R5-P4 & R11-M2!)
            any_full_vis_bp = is_full_vis.any(dim=1)  # [B, P]
            stream_full_pages = (b * k_r * n_pages_pad * d_m > full_budget)
            full_v_sum_d: torch.Tensor | None = None

            def _compute_full_tile_stats(kp_sl, vp_sl, m_bp_sl, m_fs_loc: int):
                _m5 = m_bp_sl.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                if m_fs_loc >= p_sz:
                    _kd = torch.where(_m5, kp_sl.double(), torch.zeros_like(kp_sl, dtype=torch.float64))
                    _vd = torch.where(_m5, vp_sl.double(), torch.zeros_like(vp_sl, dtype=torch.float64))
                    _kb = _kd.mean(dim=3)
                    _vs = _vd.sum(dim=3)
                    _rb = _safe_l2_norm(_kd - _kb.unsqueeze(3), dim=-1, keepdim=False).amax(dim=-1)
                    return _kb, _vs, _rb, _kd.amin(dim=3), _kd.amax(dim=3)
                _bc, _kc, _pc = kp_sl.shape[:3]
                _ksum = kp_sl.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64)
                _vs = kp_sl.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64)
                _lo = None
                _hi = None
                for m0 in range(0, p_sz, m_fs_loc):
                    m1 = min(p_sz, m0 + m_fs_loc)
                    _kd = torch.where(_m5, kp_sl[:, :, :, m0:m1, :].double(), kp_sl.new_zeros((1,), dtype=torch.float64))
                    _vd = torch.where(_m5, vp_sl[:, :, :, m0:m1, :].double(), kp_sl.new_zeros((1,), dtype=torch.float64))
                    _ksum = _ksum + _kd.sum(dim=3)
                    _vs = _vs + _vd.sum(dim=3)
                    _tlo = _kd.amin(dim=3)
                    _thi = _kd.amax(dim=3)
                    _lo = _tlo if _lo is None else torch.minimum(_lo, _tlo)
                    _hi = _thi if _hi is None else torch.maximum(_hi, _thi)
                _kb = _ksum / float(p_sz)
                _rb = kp_sl.new_zeros((_bc, _kc, _pc), dtype=torch.float64)
                for m0 in range(0, p_sz, m_fs_loc):
                    m1 = min(p_sz, m0 + m_fs_loc)
                    _kd = torch.where(_m5, kp_sl[:, :, :, m0:m1, :].double(), kp_sl.new_zeros((1,), dtype=torch.float64))
                    _rm = _safe_l2_norm(_kd - _kb.unsqueeze(3), dim=-1, keepdim=False).amax(dim=-1)
                    _rb = torch.maximum(_rb, _rm)
                return _kb, _vs, _rb, _lo, _hi

            def _bounds_from_full_stats(kb_d, rb_d, klo_d, khi_d, fv_bqp):
                _mc = tau_d * _shape_invariant_dot_f64(q_d, kb_d, vis_pages=fv_bqp)
                _lb = tau_d * (
                    _shape_invariant_dot_f64(q_pos_d, klo_d, vis_pages=fv_bqp)
                    + _shape_invariant_dot_f64(q_neg_d, khi_d, vis_pages=fv_bqp)
                )
                _hb = tau_d * (
                    _shape_invariant_dot_f64(q_pos_d, khi_d, vis_pages=fv_bqp)
                    + _shape_invariant_dot_f64(q_neg_d, klo_d, vis_pages=fv_bqp)
                )
                _rad_safe = torch.where(fv_bqp.unsqueeze(1), rb_d.unsqueeze(2), zeros_d)
                _rad = tau_d * q_l2_d * _rad_safe
                _lc = torch.maximum(_lb, _mc - _rad)
                _hc = torch.minimum(_hb, _mc + _rad)
                _kabs = torch.maximum(klo_d.abs(), khi_d.abs())
                _kabs_l2 = torch.where(
                    fv_bqp.unsqueeze(1),
                    _safe_l2_norm(_kabs, dim=-1, keepdim=False).unsqueeze(2),
                    zeros_d,
                )
                _asc = (
                    tau_d * (_shape_invariant_dot_f64(q_d.abs(), _kabs, vis_pages=fv_bqp) + q_l2_d * _kabs_l2)
                    + _rad
                )
                return _mc, _lc, _hc, _asc

            if not bool(any_full_vis_bp.any().item()):
                m_c = q_norm.new_zeros((b, k_r, q_len, n_pages), dtype=torch.float64)
                l_c = q_norm.new_zeros((b, k_r, q_len, n_pages), dtype=torch.float64)
                h_c = q_norm.new_zeros((b, k_r, q_len, n_pages), dtype=torch.float64)
                abs_scale = q_norm.new_zeros((b, k_r, q_len, n_pages), dtype=torch.float64)
                if not stream_full_pages:
                    full_v_sum_d = q_norm.new_zeros((b, k_r, n_pages, d_m), dtype=torch.float64)
            elif stream_full_pages:
                # Stream page tiles so [B, K, P, d_m] is NEVER allocated > 16 MiB even for huge singleton-page counts!
                p_tile_raw = max(1, full_budget // max(1, b * k_r * d_m))
                p_tile_bounds = max(1, min(p_tile_raw, full_budget // max(1, b * k_r * p_sz * d_m)))
                m_fs_s = max(1, full_budget // max(1, b * k_r * min(n_pages, p_tile_bounds) * d_m))
                full_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (kp, vp, q_d, q_l2_d, tau_d))
                mc_ps, lc_ps, hc_ps, as_ps = [], [], [], []
                for p0 in range(0, n_pages, p_tile_bounds):
                    p1 = min(n_pages, p0 + p_tile_bounds)
                    m_sl = any_full_vis_bp[:, p0:p1]
                    fv_sl = is_full_vis[:, :, p0:p1]
                    if not bool(m_sl.any().item()):
                        _pc = p1 - p0
                        z4 = q_norm.new_zeros((b, k_r, q_len, _pc), dtype=torch.float64)
                        mc_ps.append(z4); lc_ps.append(z4); hc_ps.append(z4); as_ps.append(z4)
                        continue
                    kp_sl = kp[:, :, p0:p1]
                    vp_sl = vp[:, :, p0:p1]
                    if full_ckpt:
                        def _tile_b(_kp_s, _vp_s, _mbp, _fv):
                            _kb, _, _rb, _lo, _hi = _compute_full_tile_stats(_kp_s, _vp_s, _mbp, m_fs_s)
                            return _bounds_from_full_stats(_kb, _rb, _lo, _hi, _fv)
                        _mc, _lc, _hc, _asc = torch.utils.checkpoint.checkpoint(
                            _tile_b, kp_sl, vp_sl, m_sl.detach().clone(), fv_sl.detach().clone(),
                            use_reentrant=False,
                        )
                    else:
                        _kb, _, _rb, _lo, _hi = _compute_full_tile_stats(kp_sl, vp_sl, m_sl, m_fs_s)
                        _mc, _lc, _hc, _asc = _bounds_from_full_stats(_kb, _rb, _lo, _hi, fv_sl)
                    mc_ps.append(_mc); lc_ps.append(_lc); hc_ps.append(_hc); as_ps.append(_asc)
                m_c = mc_ps[0] if len(mc_ps) == 1 else torch.cat(mc_ps, dim=3)
                l_c = lc_ps[0] if len(lc_ps) == 1 else torch.cat(lc_ps, dim=3)
                h_c = hc_ps[0] if len(hc_ps) == 1 else torch.cat(hc_ps, dim=3)
                abs_scale = as_ps[0] if len(as_ps) == 1 else torch.cat(as_ps, dim=3)
            elif b * k_r * n_pages * p_sz * d_m <= full_budget:
                full_k_bar_d, full_v_sum_d, full_r_ball_d, full_k_lo_d, full_k_hi_d = _compute_full_tile_stats(
                    kp, vp, any_full_vis_bp, p_sz
                )
                m_c, l_c, h_c, abs_scale = _bounds_from_full_stats(
                    full_k_bar_d, full_r_ball_d, full_k_lo_d, full_k_hi_d, is_full_vis
                )
            else:
                p_fs = max(1, full_budget // max(1, b * k_r * p_sz * d_m))
                p_fe = min(n_pages, p_fs)
                b_fs = max(1, full_budget // max(1, k_r * p_fe * p_sz * d_m))
                b_fe = min(b, b_fs)
                k_fs = max(1, full_budget // max(1, b_fe * p_fe * p_sz * d_m))
                k_fe = min(k_r, k_fs)
                m_fs = max(1, full_budget // max(1, b_fe * k_fe * p_fe * d_m))
                full_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (kp, vp))

                def _full_tile_fn(_kp_sl, _vp_sl, _mask_bp):
                    return _compute_full_tile_stats(_kp_sl, _vp_sl, _mask_bp, m_fs)

                kb_b, vs_b, rb_b, lo_b, hi_b = [], [], [], [], []
                for b0 in range(0, b, b_fs):
                    b1 = min(b, b0 + b_fs)
                    kb_k, vs_k, rb_k, lo_k, hi_k = [], [], [], [], []
                    for k0 in range(0, k_r, k_fs):
                        k1 = min(k_r, k0 + k_fs)
                        kb_p, vs_p, rb_p, lo_p, hi_p = [], [], [], [], []
                        for p0 in range(0, n_pages, p_fs):
                            p1 = min(n_pages, p0 + p_fs)
                            m_sl = any_full_vis_bp[b0:b1, p0:p1]
                            if not bool(m_sl.any().item()):
                                _bc, _kc, _pc = b1 - b0, k1 - k0, p1 - p0
                                kb_p.append(q_norm.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64))
                                vs_p.append(q_norm.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64))
                                rb_p.append(q_norm.new_zeros((_bc, _kc, _pc), dtype=torch.float64))
                                lo_p.append(q_norm.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64))
                                hi_p.append(q_norm.new_zeros((_bc, _kc, _pc, d_m), dtype=torch.float64))
                                continue
                            kp_sl = kp[b0:b1, k0:k1, p0:p1]
                            vp_sl = vp[b0:b1, k0:k1, p0:p1]
                            if full_ckpt:
                                _kb, _vs, _rb, _lo, _hi = torch.utils.checkpoint.checkpoint(
                                    _full_tile_fn, kp_sl, vp_sl, m_sl.detach().clone(),
                                    use_reentrant=False,
                                )
                            else:
                                _kb, _vs, _rb, _lo, _hi = _full_tile_fn(kp_sl, vp_sl, m_sl)
                            kb_p.append(_kb); vs_p.append(_vs); rb_p.append(_rb); lo_p.append(_lo); hi_p.append(_hi)
                        kb_k.append(kb_p[0] if len(kb_p) == 1 else torch.cat(kb_p, dim=2))
                        vs_k.append(vs_p[0] if len(vs_p) == 1 else torch.cat(vs_p, dim=2))
                        rb_k.append(rb_p[0] if len(rb_p) == 1 else torch.cat(rb_p, dim=2))
                        lo_k.append(lo_p[0] if len(lo_p) == 1 else torch.cat(lo_p, dim=2))
                        hi_k.append(hi_p[0] if len(hi_p) == 1 else torch.cat(hi_p, dim=2))
                    kb_b.append(kb_k[0] if len(kb_k) == 1 else torch.cat(kb_k, dim=1))
                    vs_b.append(vs_k[0] if len(vs_k) == 1 else torch.cat(vs_k, dim=1))
                    rb_b.append(rb_k[0] if len(rb_k) == 1 else torch.cat(rb_k, dim=1))
                    lo_b.append(lo_k[0] if len(lo_k) == 1 else torch.cat(lo_k, dim=1))
                    hi_b.append(hi_k[0] if len(hi_k) == 1 else torch.cat(hi_k, dim=1))
                full_k_bar_d = kb_b[0] if len(kb_b) == 1 else torch.cat(kb_b, dim=0)
                full_v_sum_d = vs_b[0] if len(vs_b) == 1 else torch.cat(vs_b, dim=0)
                full_r_ball_d = rb_b[0] if len(rb_b) == 1 else torch.cat(rb_b, dim=0)
                full_k_lo_d = lo_b[0] if len(lo_b) == 1 else torch.cat(lo_b, dim=0)
                full_k_hi_d = hi_b[0] if len(hi_b) == 1 else torch.cat(hi_b, dim=0)
                m_c, l_c, h_c, abs_scale = _bounds_from_full_stats(
                    full_k_bar_d, full_r_ball_d, full_k_lo_d, full_k_hi_d, is_full_vis
                )

            # 3. Element-bounded sparse exact visible override ONLY for partial boundary pages (closes H2-R5 & R11-M2!)
            part_idx = is_partial.nonzero(as_tuple=False)  # [N_part, 3]: (pb, pq, pp)
            pb = pq = pp = part_v_sum_d = None
            if part_idx.numel() > 0:
                pb = part_idx[:, 0]
                pq = part_idx[:, 1]
                pp = part_idx[:, 2]
                n_part = int(part_idx.size(0))
                part_budget = 2_097_152  # <= 16 MiB FP64 strictly enforced on ALL partial-page gathers & sums!
                store_part_v = (not stream_full_pages) and (n_part * k_r * d_m <= part_budget)
                part_chunk = max(1, part_budget // max(1, k_r * p_sz * d_m))
                part_ckpt = (
                    n_part > part_chunk
                    and torch.is_grad_enabled()
                    and any(t.requires_grad for t in (kp, vp, q_d, q_l2_d, tau_d))
                )

                def _partial_chunk_fn(_kp, _vp, _qd, _ql2, _td, _pb, _pq, _pp, _vp_mask):
                    pc_len = int(_pb.size(0))
                    # Sum bool mask directly (zero intermediate FP64 [pc, p_sz] allocation — closes R11-M2!)
                    w_part_d = _vp_mask.sum(dim=-1).to(torch.float64).clamp_min(1.0).view(pc_len, 1, 1)
                    inf_big = 1e300
                    pv_sum_c = None
                    if pc_len * k_r * p_sz * d_m <= part_budget:
                        vm_p = _vp_mask.unsqueeze(1).unsqueeze(-1)  # [pc, 1, p_sz, 1]
                        kp_s = _kp[_pb, :, _pp].double()
                        kp_part_d = torch.where(vm_p, kp_s, torch.zeros_like(kp_s))
                        k_bar_p = kp_part_d.sum(dim=2) / w_part_d  # [pc, K, d_m] FP64
                        if store_part_v:
                            vp_s = _vp[_pb, :, _pp].double()
                            vp_part_d = torch.where(vm_p, vp_s, torch.zeros_like(vp_s))
                            pv_sum_c = vp_part_d.sum(dim=2)  # [pc, K, d_m] FP64 differentiable
                        diff_p = torch.where(vm_p, kp_part_d - k_bar_p.unsqueeze(2), torch.zeros_like(kp_part_d))
                        r_ball_p = _safe_l2_norm(diff_p, dim=-1, keepdim=False).amax(dim=-1)  # [pc, K] FP64
                        k_lo_p = torch.where(vm_p, kp_part_d, torch.full_like(kp_part_d, inf_big)).amin(dim=2)
                        k_hi_p = torch.where(vm_p, kp_part_d, torch.full_like(kp_part_d, -inf_big)).amax(dim=2)
                    else:
                        # Strict <= 16 MiB tiling along (k_step_p, m_step_p) for oversized partial pages (closes R11-M2!)
                        k_step_p = max(1, part_budget // max(1, pc_len * p_sz * d_m))
                        k_eff_p = min(k_r, k_step_p)
                        m_step_p = max(1, part_budget // max(1, pc_len * k_eff_p * d_m))
                        k_bar_parts, pv_parts, r_parts, lo_parts, hi_parts = [], [], [], [], []
                        for k0 in range(0, k_r, k_step_p):
                            k1 = min(k_r, k0 + k_step_p)
                            kc = k1 - k0
                            k_sum_k = _qd.new_zeros((pc_len, kc, d_m), dtype=torch.float64)
                            pv_k = _qd.new_zeros((pc_len, kc, d_m), dtype=torch.float64) if store_part_v else None
                            k_lo_k = _qd.new_full((pc_len, kc, d_m), inf_big, dtype=torch.float64)
                            k_hi_k = _qd.new_full((pc_len, kc, d_m), -inf_big, dtype=torch.float64)
                            seen_any = torch.zeros((pc_len, 1, 1), dtype=torch.bool, device=_qd.device)
                            for m0 in range(0, p_sz, m_step_p):
                                m1 = min(p_sz, m0 + m_step_p)
                                vm_m = _vp_mask[:, m0:m1].unsqueeze(1).unsqueeze(-1)  # [pc, 1, mc, 1]
                                tile_has = vm_m.any(dim=2)  # [pc, 1, 1]
                                kp_m = _kp[:, k0:k1, :, m0:m1, :][_pb, :, _pp].double()
                                kp_m_z = torch.where(vm_m, kp_m, torch.zeros_like(kp_m))
                                k_sum_k = k_sum_k + kp_m_z.sum(dim=2)
                                if store_part_v and pv_k is not None:
                                    vp_m = _vp[:, k0:k1, :, m0:m1, :][_pb, :, _pp].double()
                                    vp_m_z = torch.where(vm_m, vp_m, torch.zeros_like(vp_m))
                                    pv_k = pv_k + vp_m_z.sum(dim=2)
                                t_lo = torch.where(vm_m, kp_m, torch.full_like(kp_m, inf_big)).amin(dim=2)
                                t_hi = torch.where(vm_m, kp_m, torch.full_like(kp_m, -inf_big)).amax(dim=2)
                                k_lo_k = torch.where(tile_has, torch.where(seen_any, torch.minimum(k_lo_k, t_lo), t_lo), k_lo_k)
                                k_hi_k = torch.where(tile_has, torch.where(seen_any, torch.maximum(k_hi_k, t_hi), t_hi), k_hi_k)
                                seen_any = seen_any | tile_has
                            k_bar_k = k_sum_k / w_part_d
                            r_k = _qd.new_zeros((pc_len, kc), dtype=torch.float64)
                            for m0 in range(0, p_sz, m_step_p):
                                m1 = min(p_sz, m0 + m_step_p)
                                vm_m = _vp_mask[:, m0:m1].unsqueeze(1).unsqueeze(-1)
                                kp_m = _kp[:, k0:k1, :, m0:m1, :][_pb, :, _pp].double()
                                diff_m = torch.where(vm_m, kp_m - k_bar_k.unsqueeze(2), torch.zeros_like(kp_m))
                                r_m = _safe_l2_norm(diff_m, dim=-1, keepdim=False).amax(dim=-1)
                                r_k = torch.maximum(r_k, r_m)
                            k_bar_parts.append(k_bar_k)
                            if store_part_v and pv_k is not None:
                                pv_parts.append(pv_k)
                            r_parts.append(r_k)
                            lo_parts.append(k_lo_k)
                            hi_parts.append(k_hi_k)
                        k_bar_p = k_bar_parts[0] if len(k_bar_parts) == 1 else torch.cat(k_bar_parts, dim=1)
                        if store_part_v:
                            pv_sum_c = pv_parts[0] if len(pv_parts) == 1 else torch.cat(pv_parts, dim=1)
                        r_ball_p = r_parts[0] if len(r_parts) == 1 else torch.cat(r_parts, dim=1)
                        k_lo_p = lo_parts[0] if len(lo_parts) == 1 else torch.cat(lo_parts, dim=1)
                        k_hi_p = hi_parts[0] if len(hi_parts) == 1 else torch.cat(hi_parts, dim=1)

                    q_part_d = _qd[_pb, :, _pq]      # [pc, K, d_m]
                    q_l2_p = _ql2[_pb, :, _pq, 0]    # [pc, K]
                    tau_kd = _td.view(1, k_r)
                    m_p_c = tau_kd * (q_part_d * k_bar_p).sum(dim=-1)
                    qp_pos = q_part_d >= 0.0
                    l_box_p = tau_kd * (q_part_d * torch.where(qp_pos, k_lo_p, k_hi_p)).sum(dim=-1)
                    h_box_p = tau_kd * (q_part_d * torch.where(qp_pos, k_hi_p, k_lo_p)).sum(dim=-1)
                    rad_p = tau_kd * q_l2_p * r_ball_p
                    l_p_c = torch.maximum(l_box_p, m_p_c - rad_p)
                    h_p_c = torch.minimum(h_box_p, m_p_c + rad_p)
                    k_abs_p = torch.maximum(k_lo_p.abs(), k_hi_p.abs())
                    abs_sc_p = (
                        tau_kd * ((q_part_d.abs() * k_abs_p).sum(dim=-1) + q_l2_p * _safe_l2_norm(k_abs_p, dim=-1, keepdim=False))
                        + rad_p
                    )
                    if store_part_v:
                        assert pv_sum_c is not None
                        return m_p_c, l_p_c, h_p_c, abs_sc_p, pv_sum_c
                    return m_p_c, l_p_c, h_p_c, abs_sc_p

                if n_part <= part_chunk:
                    vis_part = vis_p[pb, pq, pp]
                    res_p = _partial_chunk_fn(kp, vp, q_d, q_l2_d, tau_d, pb, pq, pp, vis_part)
                    if store_part_v:
                        m_p, l_p, h_p, abs_sc_p, part_v_sum_d = res_p
                    else:
                        m_p, l_p, h_p, abs_sc_p = res_p
                else:
                    mp_list, lp_list, hp_list, as_list, pv_list = [], [], [], [], []
                    for p0 in range(0, n_part, part_chunk):
                        p1 = min(n_part, p0 + part_chunk)
                        pb_c = pb[p0:p1]
                        pq_c = pq[p0:p1]
                        pp_c = pp[p0:p1]
                        vp_c = vis_p[pb_c, pq_c, pp_c].detach().clone()
                        if part_ckpt:
                            res_i = torch.utils.checkpoint.checkpoint(
                                _partial_chunk_fn, kp, vp, q_d, q_l2_d, tau_d, pb_c, pq_c, pp_c, vp_c,
                                use_reentrant=False,
                            )
                        else:
                            res_i = _partial_chunk_fn(
                                kp, vp, q_d, q_l2_d, tau_d, pb_c, pq_c, pp_c, vp_c
                            )
                        mp_list.append(res_i[0]); lp_list.append(res_i[1]); hp_list.append(res_i[2]); as_list.append(res_i[3])
                        if store_part_v:
                            pv_list.append(res_i[4])
                    m_p = torch.cat(mp_list, dim=0)
                    l_p = torch.cat(lp_list, dim=0)
                    h_p = torch.cat(hp_list, dim=0)
                    abs_sc_p = torch.cat(as_list, dim=0)
                    part_v_sum_d = torch.cat(pv_list, dim=0) if store_part_v else None

                m_c = m_c.permute(0, 2, 3, 1).index_put((pb, pq, pp), m_p).permute(0, 3, 1, 2)
                l_c = l_c.permute(0, 2, 3, 1).index_put((pb, pq, pp), l_p).permute(0, 3, 1, 2)
                h_c = h_c.permute(0, 2, 3, 1).index_put((pb, pq, pp), h_p).permute(0, 3, 1, 2)
                abs_scale = abs_scale.permute(0, 2, 3, 1).index_put((pb, pq, pp), abs_sc_p).permute(0, 3, 1, 2)

            # Guard rounding so l_c <= m_c <= h_c always holds tightly
            l_c = torch.minimum(l_c, m_c)
            h_c = torch.maximum(h_c, m_c)

            # 4. Exact deterministic descending-h_c + ascending-page-ID tie-breaking (Lean `selectTopPages`, closes R11-P1!)
            h_rank = h_c.masked_fill(~has_vis.unsqueeze(1), -math.inf)
            k_open = min(p_open, n_pages)
            open_mask = torch.zeros((b, k_r, q_len, n_pages), dtype=torch.bool, device=q_norm.device)
            top_idx = None
            if k_open > 0:
                order_pages = torch.argsort(h_rank, dim=-1, descending=True, stable=True)
                top_idx = order_pages[..., :k_open].clone()  # [B, K, Q, k_open]
                open_mask.scatter_(-1, top_idx, True)
                open_mask = open_mask & has_vis.unsqueeze(1)
                unref_pre = has_vis.unsqueeze(1) & (~open_mask)
                # Resolve any numerically ambiguous boundary cutoffs over exact Q + sqrt(Q) matching Lean R!
                h_err = torch.maximum(1e-8 * abs_scale.detach(), 1e-11 * (1.0 + h_c.detach().abs()))
                lo_in = (h_c.detach() - h_err).masked_fill(~open_mask, math.inf).amin(dim=-1)
                hi_out = (h_c.detach() + h_err).masked_fill(~unref_pre, -math.inf).amax(dim=-1)
                need_exact = (
                    unref_pre.any(dim=-1)
                    & ((lo_in <= hi_out) | (~torch.isfinite(lo_in)) | (~torch.isfinite(hi_out)))
                )
                if bool(need_exact.any().item()):
                    with torch.no_grad():
                        amb_coords = need_exact.nonzero(as_tuple=False).tolist()
                        tau_cpu = tau_d.detach().view(k_r).cpu().tolist()
                        for b_i, k_i, q_i in amb_coords:
                            tau_val = float(tau_cpu[k_i])
                            if not math.isfinite(tau_val):
                                continue
                            q_row_t = q_d[b_i, k_i, q_i].detach()
                            if not bool(torch.isfinite(q_row_t).all().item()):
                                continue
                            vis_ps = has_vis[b_i, q_i].nonzero(as_tuple=False).flatten().tolist()
                            if len(vis_ps) <= k_open:
                                continue
                            lo_v = float(lo_in[b_i, k_i, q_i].item())
                            hi_v = float(hi_out[b_i, k_i, q_i].item())
                            hc_row = h_c[b_i, k_i, q_i].detach().cpu().tolist()
                            he_row = h_err[b_i, k_i, q_i].detach().cpu().tolist()
                            if math.isfinite(lo_v) and math.isfinite(hi_v):
                                sure_in = [
                                    p for p in vis_ps
                                    if math.isfinite(hc_row[p]) and math.isfinite(he_row[p]) and (hc_row[p] - he_row[p] > hi_v)
                                ]
                                sure_in_set = set(sure_in)
                                sure_out_set = {
                                    p for p in vis_ps
                                    if math.isfinite(hc_row[p]) and math.isfinite(he_row[p]) and (hc_row[p] + he_row[p] < lo_v)
                                }
                                ambig = [p for p in vis_ps if (p not in sure_in_set) and (p not in sure_out_set)]
                            else:
                                sure_in = []
                                ambig = vis_ps
                            if len(sure_in) > k_open:
                                sure_in = []
                                ambig = vis_ps
                            q_row_f = q_row_t.cpu().tolist()
                            exact_items: list[tuple[Fraction, Fraction, int]] = []
                            ok_slice = True
                            for p in ambig:
                                res_quad = _exact_page_upper_quad_streamed(
                                    q_row_f, kp[b_i, k_i, p], vis_p[b_i, q_i, p], tau_val
                                )
                                if res_quad is None:
                                    ok_slice = False
                                    break
                                exact_items.append((res_quad[0], res_quad[1], p))
                            if not ok_slice:
                                continue

                            def _cmp_item(it1: tuple[Fraction, Fraction, int], it2: tuple[Fraction, Fraction, int]) -> int:
                                c = _cmp_exact_quad(it1[0], it1[1], it2[0], it2[1])
                                if c != 0:
                                    return -c  # descending real upper bound
                                return -1 if it1[2] < it2[2] else (1 if it1[2] > it2[2] else 0)  # ascending page ID

                            exact_items.sort(key=functools.cmp_to_key(_cmp_item))
                            rem_k = k_open - len(sure_in)
                            chosen = sorted(sure_in + [it[2] for it in exact_items[:rem_k]])
                            top_idx[b_i, k_i, q_i] = torch.tensor(chosen, dtype=torch.int64, device=q_norm.device)
                            open_mask[b_i, k_i, q_i].zero_()
                            open_mask[b_i, k_i, q_i, chosen] = True
                # Sort selected page IDs ascending so opened-page accumulation is strictly canonical (closes R6-P6!)
                top_idx, _ = torch.sort(top_idx, dim=-1)
            unref_mask = has_vis.unsqueeze(1) & (~open_mask)  # [B, K, Q, P]

            # 5. Element-bounded SPARSE exact member scoring ONLY on k_open selected pages (closes H2-R6, R8-M4, H1-R7, R9-M1!)
            open_budget_elems = 2_097_152  # <= 16 MiB FP64 per gathered 6D opened-page tensor!
            total_open_elems = b * k_r * q_len * max(1, k_open) * p_sz * d_m
            chunk_open = (k_open > 0 and top_idx is not None and total_open_elems > open_budget_elems)
            open_step = max(1, open_budget_elems // max(1, b * k_r * q_len * p_sz * d_m))
            b_step = max(1, open_budget_elems // max(1, k_r * q_len * open_step * p_sz * d_m))
            b_eff = min(b, b_step)
            k_step = max(1, open_budget_elems // max(1, b_eff * q_len * open_step * p_sz * d_m))
            k_eff = min(k_r, k_step)
            m_step = max(1, open_budget_elems // max(1, b_eff * k_eff * q_len * open_step * d_m))
            s_open = None
            vp_open_d = None
            open_mem_vis = None
            open_page_vis = None
            b_idx = torch.arange(b, device=q_norm.device).view(b, 1, 1, 1)
            k_idx = torch.arange(k_r, device=q_norm.device).view(1, k_r, 1, 1)
            q_idx = torch.arange(q_len, device=q_norm.device).view(1, 1, q_len, 1)

            if k_open > 0 and top_idx is not None and not chunk_open:
                vis_open = vis_p[b_idx, q_idx, top_idx]  # [B, K, Q, k_open, p_sz]
                open_page_vis = has_vis[b_idx, q_idx, top_idx]  # [B, K, Q, k_open]
                open_mem_vis = vis_open & open_page_vis.unsqueeze(-1)
                omv_u = open_mem_vis.unsqueeze(-1)
                kp_open_d = torch.where(
                    omv_u,
                    kp[b_idx, k_idx, top_idx].double(),
                    torch.zeros((b, k_r, q_len, k_open, p_sz, d_m), dtype=torch.float64, device=q_norm.device),
                )
                vp_open_d = torch.where(
                    omv_u,
                    vp[b_idx, k_idx, top_idx].double(),
                    torch.zeros((b, k_r, q_len, k_open, p_sz, d_m), dtype=torch.float64, device=q_norm.device),
                )
                # Shape-independent FP64 inner-dim dot product
                s_open = tau_d.unsqueeze(-1) * (q_d.unsqueeze(3).unsqueeze(4) * kp_open_d).sum(dim=-1)
                max_open = (
                    s_open.masked_fill(~open_mem_vis, -math.inf).amax(dim=(-1, -2)).unsqueeze(-1)
                )  # [B, K, Q, 1] FP64
            elif chunk_open:
                max_open = torch.full((b, k_r, q_len, 1), -math.inf, dtype=torch.float64, device=q_norm.device)
                with torch.no_grad():
                    for b0 in range(0, b, b_step):
                        b1 = min(b, b0 + b_step)
                        bc = b1 - b0
                        b_loc = torch.arange(bc, device=q_norm.device).view(bc, 1, 1, 1)
                        vis_b = vis_p[b0:b1]
                        hv_b = has_vis[b0:b1]
                        for k0 in range(0, k_r, k_step):
                            k1 = min(k_r, k0 + k_step)
                            kc = k1 - k0
                            k_loc = torch.arange(kc, device=q_norm.device).view(1, kc, 1, 1)
                            kp_bk = kp[b0:b1, k0:k1]
                            qd_bk = q_d[b0:b1, k0:k1]
                            td_bk = tau_d[:, k0:k1]
                            for o0 in range(0, k_open, open_step):
                                o1 = min(k_open, o0 + open_step)
                                t_sl = top_idx[b0:b1, k0:k1, :, o0:o1]
                                pv_sl_o = hv_b[b_loc, q_idx, t_sl]
                                for m0 in range(0, p_sz, m_step):
                                    m1 = min(p_sz, m0 + m_step)
                                    v_sl_m = vis_b[:, :, :, m0:m1][b_loc, q_idx, t_sl]
                                    omv_m = v_sl_m & pv_sl_o.unsqueeze(-1)
                                    kp_m = kp_bk[:, :, :, m0:m1, :]
                                    kp_sl = torch.where(omv_m.unsqueeze(-1), kp_m[b_loc, k_loc, t_sl].double(), zeros_d)
                                    s_sl = td_bk.unsqueeze(-1) * (qd_bk.unsqueeze(3).unsqueeze(4) * kp_sl).sum(dim=-1)
                                    m_sl_o = s_sl.masked_fill(~omv_m, -math.inf).amax(dim=(-1, -2)).unsqueeze(-1)
                                    max_open[b0:b1, k0:k1] = torch.maximum(max_open[b0:b1, k0:k1], m_sl_o)
            else:
                max_open = torch.full((b, k_r, q_len, 1), -math.inf, dtype=torch.float64, device=q_norm.device)

            # 6. Log-domain capped midpoint proxy in FP64 (zero underflow, zero NaN gradients!)
            ln2 = math.log(2.0)
            l_u = torch.where(unref_mask, l_c, torch.zeros_like(l_c))
            h_u = torch.where(unref_mask, h_c, torch.zeros_like(h_c))
            m_u = torch.where(unref_mask, m_c, torch.zeros_like(m_c))
            log_mid = torch.logaddexp(l_u, h_u) - ln2
            log_cap = m_u + ln2
            log_a_u = torch.minimum(log_mid, log_cap)

            max_unref_a = log_a_u.masked_fill(~unref_mask, -math.inf).amax(dim=-1, keepdim=True)
            max_unref_m = m_u.masked_fill(~unref_mask, -math.inf).amax(dim=-1, keepdim=True)

            null_exp = null_l_d.expand(b, k_r, q_len, 1)
            shift_y = torch.maximum(null_exp, torch.maximum(max_open, max_unref_a))  # [B, K, Q, 1] FP64
            shift_lb = torch.maximum(null_exp, torch.maximum(max_open, max_unref_m)) if need_cert else None

            # Shape-independent opened-page reduction: reduce fixed p_sz per page FIRST, then sum
            # active pages in canonical ascending order (closes R5-P5, H2-R6, R8-M4, H1-R7, R9-M1!)
            z_open = q_norm.new_zeros((b, k_r, q_len), dtype=torch.float64)
            num_open = q_norm.new_zeros((b, k_r, q_len, d_m), dtype=torch.float64)
            z_open_lb_pre = q_norm.new_zeros((b, k_r, q_len), dtype=torch.float64) if need_cert else None
            if k_open > 0 and top_idx is not None and not chunk_open:
                assert s_open is not None and vp_open_d is not None and open_mem_vis is not None and open_page_vis is not None
                s_open_safe = torch.where(
                    open_mem_vis,
                    s_open - shift_y.unsqueeze(-1),
                    torch.full_like(s_open, -1e9),
                )
                w_open_mem = torch.where(open_mem_vis, s_open_safe.exp(), torch.zeros_like(s_open))
                z_per_page = w_open_mem.sum(dim=-1)  # [B, K, Q, k_open]
                num_per_page = (w_open_mem.unsqueeze(-1) * vp_open_d).sum(dim=-2)  # [B, K, Q, k_open, d_m]
                for p_i in range(k_open):
                    p_act = open_page_vis[:, :, :, p_i]  # [B, K, Q]
                    z_open = torch.where(p_act, z_open + z_per_page[:, :, :, p_i], z_open)
                    num_open = torch.where(p_act.unsqueeze(-1), num_open + num_per_page[:, :, :, p_i, :], num_open)
                if need_cert and shift_lb is not None and z_open_lb_pre is not None:
                    with torch.no_grad():
                        s_lb_safe = torch.where(
                            open_mem_vis,
                            s_open - shift_lb.unsqueeze(-1),
                            torch.full_like(s_open, -1e9),
                        )
                        z_lb_pp = torch.where(open_mem_vis, s_lb_safe.exp(), torch.zeros_like(s_open)).sum(dim=-1)
                        for p_i in range(k_open):
                            p_act = open_page_vis[:, :, :, p_i]
                            z_open_lb_pre = torch.where(p_act, z_open_lb_pre + z_lb_pp[:, :, :, p_i], z_open_lb_pre)
            elif chunk_open and top_idx is not None:
                open_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (kp, vp, q_d, tau_d, shift_y))

                def _open_tile_fn(_kp_m, _vp_m, _qd_bk, _td_bk, _sy_bk, _b_loc, _k_loc, _t_sl, _omv_m):
                    omv_u_c = _omv_m.unsqueeze(-1)
                    kp_c = torch.where(omv_u_c, _kp_m[_b_loc, _k_loc, _t_sl].double(), zeros_d)
                    vp_c = torch.where(omv_u_c, _vp_m[_b_loc, _k_loc, _t_sl].double(), zeros_d)
                    s_c = _td_bk.unsqueeze(-1) * (_qd_bk.unsqueeze(3).unsqueeze(4) * kp_c).sum(dim=-1)
                    s_safe_c = torch.where(_omv_m, s_c - _sy_bk.unsqueeze(-1), torch.full_like(s_c, -1e9))
                    w_c = torch.where(_omv_m, s_safe_c.exp(), torch.zeros_like(s_c))
                    z_pp_c = w_c.sum(dim=-1)
                    n_pp_c = (w_c.unsqueeze(-1) * vp_c).sum(dim=-2)
                    return z_pp_c, n_pp_c

                z_b_parts = []
                n_b_parts = []
                for b0 in range(0, b, b_step):
                    b1 = min(b, b0 + b_step)
                    bc = b1 - b0
                    b_loc = torch.arange(bc, device=q_norm.device).view(bc, 1, 1, 1)
                    vis_b = vis_p[b0:b1]
                    hv_b = has_vis[b0:b1]
                    z_k_parts = []
                    n_k_parts = []
                    for k0 in range(0, k_r, k_step):
                        k1 = min(k_r, k0 + k_step)
                        kc = k1 - k0
                        k_loc = torch.arange(kc, device=q_norm.device).view(1, kc, 1, 1)
                        kp_bk = kp[b0:b1, k0:k1]
                        vp_bk = vp[b0:b1, k0:k1]
                        qd_bk = q_d[b0:b1, k0:k1]
                        td_bk = tau_d[:, k0:k1]
                        sy_bk = shift_y[b0:b1, k0:k1]
                        z_bk = q_norm.new_zeros((bc, kc, q_len), dtype=torch.float64)
                        n_bk = q_norm.new_zeros((bc, kc, q_len, d_m), dtype=torch.float64)
                        for o0 in range(0, k_open, open_step):
                            o1 = min(k_open, o0 + open_step)
                            oc = o1 - o0
                            t_sl = top_idx[b0:b1, k0:k1, :, o0:o1].detach().clone()
                            pv_sl_o = hv_b[b_loc, q_idx, t_sl].detach().clone()
                            z_pp_c = q_norm.new_zeros((bc, kc, q_len, oc), dtype=torch.float64)
                            n_pp_c = q_norm.new_zeros((bc, kc, q_len, oc, d_m), dtype=torch.float64)
                            z_lb_pp_c = q_norm.new_zeros((bc, kc, q_len, oc), dtype=torch.float64) if need_cert else None
                            for m0 in range(0, p_sz, m_step):
                                m1 = min(p_sz, m0 + m_step)
                                v_sl_m = vis_b[:, :, :, m0:m1][b_loc, q_idx, t_sl]
                                omv_m = (v_sl_m & pv_sl_o.unsqueeze(-1)).detach().clone()
                                kp_m = kp_bk[:, :, :, m0:m1, :]
                                vp_m = vp_bk[:, :, :, m0:m1, :]
                                if open_ckpt:
                                    zm, nm = torch.utils.checkpoint.checkpoint(
                                        _open_tile_fn, kp_m, vp_m, qd_bk, td_bk, sy_bk, b_loc, k_loc, t_sl, omv_m,
                                        use_reentrant=False,
                                    )
                                else:
                                    zm, nm = _open_tile_fn(kp_m, vp_m, qd_bk, td_bk, sy_bk, b_loc, k_loc, t_sl, omv_m)
                                z_pp_c = z_pp_c + zm
                                n_pp_c = n_pp_c + nm
                                if need_cert and shift_lb is not None and z_lb_pp_c is not None:
                                    with torch.no_grad():
                                        kp_c = torch.where(omv_m.unsqueeze(-1), kp_m[b_loc, k_loc, t_sl].double(), zeros_d)
                                        s_c = td_bk.unsqueeze(-1) * (qd_bk.unsqueeze(3).unsqueeze(4) * kp_c).sum(dim=-1)
                                        s_lb_c = torch.where(omv_m, s_c - shift_lb[b0:b1, k0:k1].unsqueeze(-1), torch.full_like(s_c, -1e9))
                                        z_lb_pp_c = z_lb_pp_c + torch.where(omv_m, s_lb_c.exp(), torch.zeros_like(s_c)).sum(dim=-1)
                            for p_j in range(oc):
                                p_act = pv_sl_o[:, :, :, p_j]
                                z_bk = torch.where(p_act, z_bk + z_pp_c[:, :, :, p_j], z_bk)
                                n_bk = torch.where(p_act.unsqueeze(-1), n_bk + n_pp_c[:, :, :, p_j, :], n_bk)
                            if need_cert and z_open_lb_pre is not None and z_lb_pp_c is not None:
                                with torch.no_grad():
                                    for p_j in range(oc):
                                        p_act = pv_sl_o[:, :, :, p_j]
                                        z_open_lb_pre[b0:b1, k0:k1] = torch.where(
                                            p_act, z_open_lb_pre[b0:b1, k0:k1] + z_lb_pp_c[:, :, :, p_j], z_open_lb_pre[b0:b1, k0:k1]
                                        )
                        z_k_parts.append(z_bk)
                        n_k_parts.append(n_bk)
                    z_b_parts.append(z_k_parts[0] if len(z_k_parts) == 1 else torch.cat(z_k_parts, dim=1))
                    n_b_parts.append(n_k_parts[0] if len(n_k_parts) == 1 else torch.cat(n_k_parts, dim=1))
                z_open = z_b_parts[0] if len(z_b_parts) == 1 else torch.cat(z_b_parts, dim=0)
                num_open = n_b_parts[0] if len(n_b_parts) == 1 else torch.cat(n_b_parts, dim=0)

            a_safe = torch.where(unref_mask, log_a_u - shift_y, torch.full_like(log_a_u, -1e9))
            a_c_y = torch.where(unref_mask, a_safe.exp(), torch.zeros_like(log_a_u))
            w_unref_c = torch.where(unref_mask, w_cnt.unsqueeze(1), torch.zeros_like(a_c_y))
            # Query-independent canonical tree reduction for unopened pages (0.0 bitwise invariance — closes R6-P6!)
            z_unref = _canonical_tree_sum(w_unref_c * a_c_y, unref_mask, dim=-1)  # [B, K, Q] FP64

            # Per-query masked unopened full & partial page reduction via canonical tree (closes R5-P4, R6-P6, R11-M2!)
            unref_full_mask = unref_mask & (~is_partial.unsqueeze(1))  # [B, K, Q, P]
            num_unref = q_norm.new_zeros((b, k_r, q_len, d_m), dtype=torch.float64)
            if bool(unref_mask.any().item()):
                can_fast_unref = (
                    (not stream_full_pages)
                    and (full_v_sum_d is not None)
                    and (pb is None or part_v_sum_d is not None)
                )
                if can_fast_unref:
                    q_ch = max(1, min(q_len, full_budget // max(1, b * k_r * n_pages_pad * d_m)))
                    parts_nu = []
                    for q0 in range(0, q_len, q_ch):
                        q1 = min(q_len, q0 + q_ch)
                        m_sl = unref_mask[:, :, q0:q1, :]  # [B, K, qc, P]
                        mf_sl = unref_full_mask[:, :, q0:q1, :]
                        a_sl = torch.where(m_sl, a_c_y[:, :, q0:q1, :], zeros_d)
                        v_sl = torch.where(mf_sl.unsqueeze(-1), full_v_sum_d.unsqueeze(2), zeros_d)
                        if pb is not None and part_v_sum_d is not None:
                            in_sl = (pq >= q0) & (pq < q1)
                            if bool(in_sl.any().item()):
                                pb_s = pb[in_sl]
                                pq_s = pq[in_sl] - q0
                                pp_s = pp[in_sl]
                                pv_s = part_v_sum_d[in_sl]  # [N_ps, K, d_m]
                                v_sl_bqpkd = v_sl.permute(0, 2, 3, 1, 4).index_put((pb_s, pq_s, pp_s), pv_s)
                                v_sl = v_sl_bqpkd.permute(0, 3, 1, 2, 4)
                        parts_nu.append(_canonical_tree_sum(a_sl.unsqueeze(-1) * v_sl, m_sl.unsqueeze(-1), dim=3))
                    num_unref = parts_nu[0] if len(parts_nu) == 1 else torch.cat(parts_nu, dim=2)
                else:
                    # Power-of-two page-tile streaming unifies full + partial pages under strict <= 16 MiB cap (forward & backward)!
                    p_tile_raw = max(1, full_budget // max(1, b * k_r * d_m))
                    p_tile_pow2 = 1 << max(0, p_tile_raw.bit_length() - 1)
                    while p_tile_pow2 > 1 and (b * k_r * p_tile_pow2 * d_m > full_budget):
                        p_tile_pow2 >>= 1
                    m_fs_u = max(1, full_budget // max(1, b * k_r * p_tile_pow2 * d_m))
                    unref_ckpt = torch.is_grad_enabled() and any(t.requires_grad for t in (vp, a_c_y))

                    def _unref_tile_fn(_vp_tile, _vis_tile_q, _m_sl, _a_sl):
                        _pc = int(_vp_tile.size(2))
                        _vs_tile = _vp_tile.new_zeros((b, k_r, _pc, d_m), dtype=torch.float64)
                        for m0 in range(0, p_sz, m_fs_u):
                            m1 = min(p_sz, m0 + m_fs_u)
                            _vm = _vis_tile_q[:, :, m0:m1].unsqueeze(1).unsqueeze(-1)  # [B, 1, pc, mc, 1]
                            _vp_m = _vp_tile[:, :, :, m0:m1, :].double()
                            _vs_tile = _vs_tile + torch.where(_vm, _vp_m, zeros_d).sum(dim=3)
                        _v_sl = torch.where(_m_sl.unsqueeze(-1), _vs_tile.unsqueeze(2), zeros_d)
                        return _canonical_tree_sum(_a_sl.unsqueeze(-1) * _v_sl, _m_sl.unsqueeze(-1), dim=3)

                    parts_nu = []
                    for q0 in range(q_len):
                        q1 = q0 + 1
                        tile_vals, tile_acts = [], []
                        for p0 in range(0, n_pages, p_tile_pow2):
                            p1 = min(n_pages, p0 + p_tile_pow2)
                            m_sl = unref_mask[:, :, q0:q1, p0:p1]
                            t_act = m_sl.any(dim=3)  # [B, K, 1]
                            if not bool(t_act.any().item()):
                                tile_vals.append(q_norm.new_zeros((b, k_r, 1, d_m), dtype=torch.float64))
                                tile_acts.append(t_act)
                                continue
                            a_sl = torch.where(m_sl, a_c_y[:, :, q0:q1, p0:p1], zeros_d)
                            vp_tile = vp[:, :, p0:p1]
                            vis_tile_q = vis_p[:, q0, p0:p1]  # [B, pc, p_sz]
                            if unref_ckpt:
                                tv_i = torch.utils.checkpoint.checkpoint(
                                    _unref_tile_fn, vp_tile, vis_tile_q.detach().clone(), m_sl.detach().clone(), a_sl,
                                    use_reentrant=False,
                                )
                            else:
                                tv_i = _unref_tile_fn(vp_tile, vis_tile_q, m_sl, a_sl)
                            tile_vals.append(tv_i)
                            tile_acts.append(t_act)
                        tv_cat = torch.stack(tile_vals, dim=3)  # [B, K, 1, n_tiles, d_m]
                        ta_cat = torch.stack(tile_acts, dim=3).unsqueeze(-1)
                        parts_nu.append(_canonical_tree_sum(tv_cat, ta_cat, dim=3))
                    num_unref = parts_nu[0] if len(parts_nu) == 1 else torch.cat(parts_nu, dim=2)

            u_y = (null_exp - shift_y).exp().squeeze(-1)  # [B, K, Q] FP64 > 0
            z_paged = u_y + z_open + z_unref  # GUARANTEED >= 1.0
            y_paged = ((num_open + num_unref) / z_paged.unsqueeze(-1)).to(torch.float32).permute(0, 2, 1, 3)

            if not need_cert:
                return y_paged, {}, q_bad_bkq

            # 7. Exact FP64 Lean certificate + accumulation-aware FP64/FP32 numerical upper bound (closes R5-P6, R6-P3, R8-M5!)
            with torch.no_grad():
                assert shift_lb is not None and z_open_lb_pre is not None
                z_open_lb = z_open_lb_pre
                m_lb_safe = torch.where(unref_mask, m_u - shift_lb, torch.full_like(m_u, -1e9))
                z_unref_lb = _canonical_tree_sum(
                    w_unref_c * torch.where(unref_mask, m_lb_safe.exp(), torch.zeros_like(m_u)),
                    unref_mask,
                    dim=-1,
                )
                u_lb = (null_exp - shift_lb).exp().squeeze(-1)
                log_z_lb = shift_lb.squeeze(-1) + (u_lb + z_open_lb + z_unref_lb).log()

                delta_ha = (log_a_u - h_u).clamp_max(0.0)
                gap = (-torch.expm1(delta_ha)).clamp_min(0.0)
                tail_pos = unref_mask & (gap > 0.0)
                has_tail = tail_pos.any(dim=-1)  # [B, K, Q]
                log_tail_terms = (
                    w_cnt.unsqueeze(1).clamp_min(1.0).log() + h_u + gap.clamp_min(1e-300).log()
                )
                log_e_tail = _canonical_tree_logsumexp(log_tail_terms, tail_pos, dim=-1)

                m_val = math.sqrt(float(d_m))  # Exact SoftBall radius M = sqrt(d_mem)
                log_ratio = log_e_tail - log_z_lb
                cert_l2_d = torch.where(
                    ~has_tail,
                    torch.zeros_like(log_z_lb),
                    torch.where(
                        log_ratio >= 0.0,
                        torch.full_like(log_z_lb, 2.0 * m_val),
                        2.0 * m_val * log_ratio.clamp_max(0.0).exp(),
                    ),
                )
                bad_cert = (~torch.isfinite(cert_l2_d)) | q_bad_bkq | (~torch.isfinite(y_paged).all(dim=-1).permute(0, 2, 1))
                cert_l2_d = torch.where(bad_cert, torch.full_like(cert_l2_d, 2.0 * m_val), cert_l2_d)

                # Accumulation-aware IEEE-754 upper bound (NEVER re-clamped down to exact 2*M after
                # adding numerical allowances, and outward-rounded to FP32 via nextafter — closes R6-P3!):
                u64 = 2.0 ** -53
                u32 = 2.0 ** -24
                q_norm_cap = q_l2_d.squeeze(-1).clamp_min(1.0)  # [B, K, Q]
                delta_s64 = 4.0 * tau_d.squeeze(-1) * q_norm_cap * float(d_m + 4) * u64
                gamma_acc64 = 8.0 * float(m_len + n_pages + d_m + 16) * u64
                fp64_err_d = (
                    2.0 * m_val * (-torch.expm1(-delta_s64))
                    + m_val * gamma_acc64
                    + cert_l2_d * gamma_acc64
                )
                fp32_cast_d = 2.0 * math.sqrt(float(d_m)) * u32 * m_val
                payload_slack_d = 2.0 * m_val * (4.0 * float(d_m) * u32)
                cert_l2_safe_d = cert_l2_d + fp64_err_d + fp32_cast_d + payload_slack_d

                cert_l2 = cert_l2_d.to(torch.float32)
                cert_l2_safe = cert_l2_safe_d.to(torch.float32)
                # Strict IEEE-754 upward rounding for FP64 -> FP32 certificate conversion
                needs_up = cert_l2_safe.double() < cert_l2_safe_d
                if bool(needs_up.any().item()):
                    inf_f32 = torch.full_like(cert_l2_safe, math.inf)
                    cert_l2_safe = torch.where(needs_up, torch.nextafter(cert_l2_safe, inf_f32), cert_l2_safe)
                e_tail_abs = torch.where(
                    has_tail, log_e_tail.exp(), torch.zeros_like(log_e_tail)
                )
                e_tail_rel = torch.where(
                    has_tail, log_ratio.clamp_max(80.0).exp(), torch.zeros_like(log_z_lb)
                )
                vis_pages_total = has_vis.float().sum(dim=-1).clamp_min(1.0)
                open_frac = (open_mask.float().sum(dim=-1) / vis_pages_total.unsqueeze(1)).mean()

                c_max_val = float(cert_l2.max().item())
                c_mean_val = min(c_max_val, float(cert_l2.sum(dtype=torch.float64).item()) / float(max(1, cert_l2.numel())))

            cert_info = {
                "mean_cert_l2": c_mean_val,
                "max_cert_l2": c_max_val,
                "mean_e_tail": float(e_tail_abs.mean().item()),
                "mean_e_tail_rel": float(e_tail_rel.mean().item()),
                "open_fraction": float(open_frac.item()),
                "cert_l2_tensor": cert_l2.detach(),
                "cert_l2_exact_real_tensor": cert_l2_d.detach(),
                "cert_l2_fp32_safe_tensor": cert_l2_safe.detach(),
            }
            return y_paged, cert_info, q_bad_bkq

    def _retrieve_paged_huge_pages(
        self,
        q_norm: torch.Tensor,
        kp: torch.Tensor,
        vp: torch.Tensor,
        vis_p: torch.Tensor,
        tau_d: torch.Tensor,
        null_l_d: torch.Tensor,
        q_bad_bkq: torch.Tensor,
        *,
        m_len: int,
        p_sz: int,
        p_open: int,
        need_cert: bool,
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        """Strict <= 16 MiB FP64 page-axis streaming retrieval for huge page counts (`n_pages > 2,097,152`, closes R14 #1!).

        Never allocates ANY `[..., n_pages]` FP64 tensor in forward OR backward: streams over power-of-two
        page tiles (`P_tile <= 131,072`, `<= 16 MiB` FP64) preserving exact canonical binary-tree reduction order
        and exact Lean real-valued page tie-breaking.
        """
        b, q_len, k_r, d_m = q_norm.shape
        n_pages = int(kp.size(2))
        dev = q_norm.device
        full_budget = 2_097_152  # <= 16 MiB FP64
        p_raw = max(1, min(131_072, full_budget // max(1, d_m)))
        p_tile = 1 << max(0, p_raw.bit_length() - 1)
        while p_tile > 1 and (p_tile * d_m > full_budget):
            p_tile >>= 1
        m_tile = max(1, full_budget // max(1, p_tile * d_m))
        k_open = min(p_open, n_pages)
        ln2 = math.log(2.0)
        zeros_d = q_norm.new_zeros((1,), dtype=torch.float64)
        inf_big = 1e300

        def _tile_page_bounds(kp_t, vis_t, qd_1, ql2_1, td_1):
            # kp_t: [1, 1, pc, p_sz, d_m] FP32; vis_t: [1, 1, pc, p_sz] bool; qd_1: [1, 1, 1, d_m] FP64
            pc = int(kp_t.size(2))
            w_t = vis_t.sum(dim=-1).to(torch.float64)  # [1, 1, pc]
            hv_t = w_t > 0  # [1, 1, pc]
            if p_sz == 1:
                vm1 = vis_t[:, 0, :, 0].view(1, 1, pc, 1)
                km1 = torch.where(vm1, kp_t[:, :, :, 0, :].double(), zeros_d)
                k_bar = km1
                k_lo = km1
                k_hi = km1
                r_ball = qd_1.new_zeros((1, 1, pc), dtype=torch.float64)
            else:
                k_sum = qd_1.new_zeros((1, 1, pc, d_m), dtype=torch.float64)
                k_lo = qd_1.new_full((1, 1, pc, d_m), inf_big, dtype=torch.float64)
                k_hi = qd_1.new_full((1, 1, pc, d_m), -inf_big, dtype=torch.float64)
                seen = torch.zeros((1, 1, pc, 1), dtype=torch.bool, device=dev)
                for m0 in range(0, p_sz, m_tile):
                    m1 = min(p_sz, m0 + m_tile)
                    vm = vis_t[:, 0, :, m0:m1].unsqueeze(1).unsqueeze(-1)  # [1, 1, pc, mc, 1]
                    km = kp_t[:, :, :, m0:m1, :].double()
                    k_sum = k_sum + torch.where(vm, km, zeros_d).sum(dim=3)
                    t_has = vm.any(dim=3)
                    t_lo = torch.where(vm, km, qd_1.new_full((1,), inf_big)).amin(dim=3)
                    t_hi = torch.where(vm, km, qd_1.new_full((1,), -inf_big)).amax(dim=3)
                    k_lo = torch.where(t_has, torch.where(seen, torch.minimum(k_lo, t_lo), t_lo), k_lo)
                    k_hi = torch.where(t_has, torch.where(seen, torch.maximum(k_hi, t_hi), t_hi), k_hi)
                    seen = seen | t_has
                hv4 = hv_t.view(1, 1, pc, 1)
                k_lo = torch.where(hv4, k_lo, zeros_d)
                k_hi = torch.where(hv4, k_hi, zeros_d)
                k_bar = k_sum / w_t.clamp_min(1.0).view(1, 1, pc, 1)
                r_ball = qd_1.new_zeros((1, 1, pc), dtype=torch.float64)
                for m0 in range(0, p_sz, m_tile):
                    m1 = min(p_sz, m0 + m_tile)
                    vm = vis_t[:, 0, :, m0:m1].unsqueeze(1).unsqueeze(-1)
                    km = kp_t[:, :, :, m0:m1, :].double()
                    dm_t = torch.where(vm, km - k_bar.unsqueeze(3), zeros_d)
                    r_ball = torch.maximum(r_ball, _safe_l2_norm(dm_t, dim=-1, keepdim=False).amax(dim=-1))

            q_pos = torch.where(qd_1 >= 0.0, qd_1, zeros_d)
            q_neg = torch.where(qd_1 >= 0.0, zeros_d, qd_1)
            m_t = td_1 * (qd_1 * k_bar).sum(dim=-1).unsqueeze(2)  # [1, 1, 1, pc]
            l_box = td_1 * ((q_pos * k_lo).sum(dim=-1) + (q_neg * k_hi).sum(dim=-1)).unsqueeze(2)
            h_box = td_1 * ((q_pos * k_hi).sum(dim=-1) + (q_neg * k_lo).sum(dim=-1)).unsqueeze(2)
            rad_t = td_1 * ql2_1 * torch.where(hv_t.unsqueeze(1), r_ball.unsqueeze(2), zeros_d)
            l_t = torch.minimum(torch.maximum(l_box, m_t - rad_t), m_t)
            h_t = torch.maximum(torch.minimum(h_box, m_t + rad_t), m_t)
            k_abs = torch.maximum(k_lo.abs(), k_hi.abs())
            k_abs_l2 = torch.where(hv_t.unsqueeze(1), _safe_l2_norm(k_abs, dim=-1, keepdim=False).unsqueeze(2), zeros_d)
            abs_sc = td_1 * ((qd_1.abs() * k_abs).sum(dim=-1).unsqueeze(2) + ql2_1 * k_abs_l2) + rad_t
            return w_t.unsqueeze(1), hv_t.unsqueeze(1), m_t, l_t, h_t, abs_sc

        y_b_list = []
        cl2_b, cd_b, cs_b = [], [], []
        et_sum, etr_sum, of_sum, c_sum, c_max = 0.0, 0.0, 0.0, 0.0, 0.0
        keep_exact_cert = bool(need_cert) and (b * k_r * q_len <= full_budget)

        for b_i in range(b):
            y_k_list = []
            cl2_k, cd_k, cs_k = [], [], []
            for k_i in range(k_r):
                td_1 = tau_d[:, k_i : k_i + 1]
                nl_1 = null_l_d[:, k_i : k_i + 1]
                kp_bk = kp[b_i : b_i + 1, k_i : k_i + 1]
                vp_bk = vp[b_i : b_i + 1, k_i : k_i + 1]
                y_q_list = []
                cl2_q, cd_q, cs_q = [], [], []
                for q_i in range(q_len):
                    qd_1 = q_norm[b_i : b_i + 1, q_i : q_i + 1, k_i : k_i + 1].permute(0, 2, 1, 3).double()
                    ql2_1 = _safe_l2_norm(qd_1, dim=-1, keepdim=True)
                    vis_bq = vis_p[b_i : b_i + 1, q_i : q_i + 1]  # [1, 1, P, p_sz] bool
                    req_g = torch.is_grad_enabled() and any(
                        t.requires_grad for t in (qd_1, kp_bk, vp_bk, td_1, nl_1)
                    )

                    # Pass 1 (no_grad): exact streaming top-k_open selection & global stability shifts
                    with torch.no_grad():
                        open_mask_1d = torch.zeros((n_pages,), dtype=torch.bool, device=dev)
                        n_vis_pages = 0
                        for p0 in range(0, n_pages, p_tile):
                            p1 = min(n_pages, p0 + p_tile)
                            n_vis_pages += int(vis_bq[0, 0, p0:p1].any(dim=-1).sum().item())

                        if k_open >= n_vis_pages and k_open > 0:
                            for p0 in range(0, n_pages, p_tile):
                                p1 = min(n_pages, p0 + p_tile)
                                open_mask_1d[p0:p1] = vis_bq[0, 0, p0:p1].any(dim=-1)
                        elif 0 < k_open < n_vis_pages:
                            # Bounded exact streaming selection (<= 2 MiB FP64 even under 100% ties & sub-ULP rounding; closes R15 #1 & #2!)
                            q_row_f = qd_1.view(d_m).cpu().tolist()
                            tau_val = float(td_1.item())
                            exact_cache: dict[bytes, tuple[Fraction, Fraction]] = {}

                            def _eval_exact_unique_groups(pids_t: torch.Tensor):
                                m_cnt = int(pids_t.numel())
                                if m_cnt == 0:
                                    return [], torch.empty((0,), dtype=torch.int64, device=dev)
                                if m_cnt * p_sz * (d_m + 1) <= 2_097_152:
                                    kp_s = kp_bk[0, 0, pids_t]   # [m, p_sz, d_m] FP32
                                    vs_s = vis_bq[0, 0, pids_t]  # [m, p_sz] bool
                                    k_clean = torch.where(vs_s.unsqueeze(-1), kp_s, torch.zeros_like(kp_s)) + 0.0
                                    sig = torch.cat((k_clean.reshape(m_cnt, p_sz * d_m), vs_s.to(torch.float32)), dim=-1)
                                    uniq_sig, inv = torch.unique(sig, dim=0, return_inverse=True)
                                    n_u = int(uniq_sig.size(0))
                                    rep_pos = torch.empty((n_u,), dtype=torch.int64, device=dev)
                                    rep_pos.scatter_(0, inv, torch.arange(m_cnt, dtype=torch.int64, device=dev))
                                    rep_pids = pids_t[rep_pos].cpu().tolist()
                                    uniq_np = uniq_sig.detach().contiguous().cpu().numpy()
                                    quads_out: list[tuple[Fraction, Fraction]] = []
                                    for u_i, r_pid in enumerate(rep_pids):
                                        bkey = uniq_np[u_i].tobytes()
                                        qv = exact_cache.get(bkey)
                                        if qv is None:
                                            rq = _exact_page_upper_quad_streamed(
                                                q_row_f, kp_bk[0, 0, r_pid], vis_bq[0, 0, r_pid], tau_val
                                            )
                                            assert rq is not None
                                            qv = rq
                                            if len(exact_cache) < 65_536:
                                                exact_cache[bkey] = qv
                                        quads_out.append(qv)
                                    return quads_out, inv
                                pids_list = pids_t.cpu().tolist()
                                quads_out = []
                                for r_pid in pids_list:
                                    rq = _exact_page_upper_quad_streamed(
                                        q_row_f, kp_bk[0, 0, r_pid], vis_bq[0, 0, r_pid], tau_val
                                    )
                                    assert rq is not None
                                    quads_out.append(rq)
                                return quads_out, torch.arange(m_cnt, dtype=torch.int64, device=dev)

                            def _prune_exact_to_k(
                                h_vec: torch.Tensor, e_vec: torch.Tensor, id_vec: torch.Tensor, k_keep: int, pick_top_flag: bool
                            ):
                                n_c = int(h_vec.numel())
                                if n_c <= k_keep:
                                    return h_vec, e_vec, id_vec
                                # Canonical ID order before stable FP64 sort: ascending ID for top-k, descending ID for bottom-k
                                id_ord = torch.argsort(id_vec, descending=(not pick_top_flag))
                                h_s = h_vec[id_ord]
                                e_s = e_vec[id_ord]
                                id_s = id_vec[id_ord]
                                ord_c = torch.argsort(h_s, descending=pick_top_flag, stable=True)
                                sel_in = ord_c[:k_keep]
                                sel_out = ord_c[k_keep:]
                                if pick_top_flag:
                                    lo_v = float((h_s[sel_in] - e_s[sel_in]).min().item())
                                    hi_v = float((h_s[sel_out] + e_s[sel_out]).max().item())
                                    separated = math.isfinite(lo_v) and math.isfinite(hi_v) and (lo_v > hi_v)
                                else:
                                    hi_v = float((h_s[sel_in] + e_s[sel_in]).max().item())
                                    lo_v = float((h_s[sel_out] - e_s[sel_out]).min().item())
                                    separated = math.isfinite(hi_v) and math.isfinite(lo_v) and (hi_v < lo_v)
                                if separated:
                                    return h_s[sel_in], e_s[sel_in], id_s[sel_in]
                                if math.isfinite(lo_v) and math.isfinite(hi_v):
                                    if pick_top_flag:
                                        sure_in_m = (h_s - e_s) > hi_v
                                        sure_out_m = (h_s + e_s) < lo_v
                                    else:
                                        sure_in_m = (h_s + e_s) < lo_v
                                        sure_out_m = (h_s - e_s) > hi_v
                                else:
                                    sure_in_m = torch.zeros((n_c,), dtype=torch.bool, device=dev)
                                    sure_out_m = torch.zeros((n_c,), dtype=torch.bool, device=dev)
                                n_sure = int(sure_in_m.sum().item())
                                if n_sure > k_keep:
                                    sure_in_m = torch.zeros((n_c,), dtype=torch.bool, device=dev)
                                    sure_out_m = torch.zeros((n_c,), dtype=torch.bool, device=dev)
                                    n_sure = 0
                                rem_k = k_keep - n_sure
                                amb_pos = (~sure_in_m & ~sure_out_m).nonzero(as_tuple=False).flatten()
                                quads_u, inv_u = _eval_exact_unique_groups(id_s[amb_pos])
                                n_u = len(quads_u)
                                g_order = list(range(n_u))

                                def _cmp_grp(g1: int, g2: int) -> int:
                                    c = _cmp_exact_quad(quads_u[g1][0], quads_u[g1][1], quads_u[g2][0], quads_u[g2][1])
                                    if c != 0:
                                        return -c if pick_top_flag else c
                                    return -1 if g1 < g2 else (1 if g1 > g2 else 0)

                                g_order.sort(key=functools.cmp_to_key(_cmp_grp))
                                # Group consecutive equal-real values (`_cmp_exact_quad == 0`) so ties across
                                # distinct (a, s) representations break strictly by canonical page ID!
                                chosen_amb_parts = []
                                gi_idx = 0
                                while gi_idx < len(g_order) and rem_k > 0:
                                    g0 = g_order[gi_idx]
                                    eq_groups = [g0]
                                    gi_next = gi_idx + 1
                                    while gi_next < len(g_order) and _cmp_exact_quad(
                                        quads_u[g0][0], quads_u[g0][1],
                                        quads_u[g_order[gi_next]][0], quads_u[g_order[gi_next]][1],
                                    ) == 0:
                                        eq_groups.append(g_order[gi_next])
                                        gi_next += 1
                                    gi_idx = gi_next
                                    if len(eq_groups) == 1:
                                        g_pos = amb_pos[inv_u == g0]
                                    else:
                                        eq_m = torch.zeros_like(inv_u, dtype=torch.bool)
                                        for eg in eq_groups:
                                            eq_m |= (inv_u == eg)
                                        g_pos = amb_pos[eq_m]
                                    g_cnt = int(g_pos.numel())
                                    if g_cnt == 0:
                                        continue
                                    if rem_k >= g_cnt:
                                        chosen_amb_parts.append(g_pos)
                                        rem_k -= g_cnt
                                    else:
                                        # amb_pos is already ordered by id_s (ascending for pick_top, descending for bottom-k)!
                                        chosen_amb_parts.append(g_pos[:rem_k])
                                        rem_k = 0
                                        break
                                win_parts = [sure_in_m.nonzero(as_tuple=False).flatten()] + chosen_amb_parts
                                win_idx = torch.cat(win_parts, dim=0)
                                return h_s[win_idx], e_s[win_idx], id_s[win_idx]

                            k_small = min(k_open, n_vis_pages - k_open)
                            pick_top = (k_open <= n_vis_pages - k_open)
                            if k_small <= 65_536:
                                run_h = torch.empty((0,), dtype=torch.float64, device=dev)
                                run_e = torch.empty((0,), dtype=torch.float64, device=dev)
                                run_id = torch.empty((0,), dtype=torch.int64, device=dev)
                                for p0 in range(0, n_pages, p_tile):
                                    p1 = min(n_pages, p0 + p_tile)
                                    _, hv_t, _, _, h_t, asc_t = _tile_page_bounds(
                                        kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                    )
                                    hv_1 = hv_t.view(-1)
                                    if not bool(hv_1.any().item()):
                                        continue
                                    h_1 = h_t.view(-1)[hv_1]
                                    e_1 = torch.maximum(1e-8 * asc_t.view(-1)[hv_1], 1e-11 * (1.0 + h_1.abs()))
                                    id_1 = torch.arange(p0, p1, dtype=torch.int64, device=dev)[hv_1]
                                    # Prune tile to <= k_small first, then merge & prune to EXACT k_small (<= 1.00 MiB FP64!)
                                    h_1, e_1, id_1 = _prune_exact_to_k(h_1, e_1, id_1, k_small, pick_top)
                                    comb_h = torch.cat((run_h, h_1), dim=0)
                                    comb_e = torch.cat((run_e, e_1), dim=0)
                                    comb_id = torch.cat((run_id, id_1), dim=0)
                                    run_h, run_e, run_id = _prune_exact_to_k(comb_h, comb_e, comb_id, k_small, pick_top)
                                if pick_top:
                                    open_mask_1d[run_id] = True
                                else:
                                    for p0 in range(0, n_pages, p_tile):
                                        p1 = min(n_pages, p0 + p_tile)
                                        open_mask_1d[p0:p1] = vis_bq[0, 0, p0:p1].any(dim=-1)
                                    open_mask_1d[run_id] = False
                            else:
                                # Exact-cardinality FP64 bisection + bounded exact-boundary resolution (<= 1.00 MiB FP64; closes R15 #2!)
                                h_lo_g, h_hi_g = math.inf, -math.inf
                                for p0 in range(0, n_pages, p_tile):
                                    p1 = min(n_pages, p0 + p_tile)
                                    _, hv_t, _, _, h_t, _ = _tile_page_bounds(
                                        kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                    )
                                    hv_1 = hv_t.view(-1)
                                    if bool(hv_1.any().item()):
                                        h_1 = h_t.view(-1)[hv_1]
                                        h_lo_g = min(h_lo_g, float(h_1.min().item()))
                                        h_hi_g = max(h_hi_g, float(h_1.max().item()))
                                cnt_hi = 0
                                for p0 in range(0, n_pages, p_tile):
                                    p1 = min(n_pages, p0 + p_tile)
                                    _, hv_t, _, _, h_t, _ = _tile_page_bounds(
                                        kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                    )
                                    cnt_hi += int((hv_t & (h_t >= h_hi_g)).sum().item())
                                if cnt_hi >= k_open:
                                    theta = h_hi_g
                                else:
                                    # Exact ordered IEEE-754 FP64 bit-space bisection (<= 64 steps GUARANTEED to reach adjacent floats!)
                                    ord_lo = _f64_to_ord_u64(h_lo_g)
                                    ord_hi = _f64_to_ord_u64(h_hi_g)
                                    while ord_lo + 1 < ord_hi:
                                        ord_mid = (ord_lo + ord_hi) >> 1
                                        mid = _ord_u64_to_f64(ord_mid)
                                        cnt_ge = 0
                                        for p0 in range(0, n_pages, p_tile):
                                            p1 = min(n_pages, p0 + p_tile)
                                            _, hv_t, _, _, h_t, _ = _tile_page_bounds(
                                                kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                            )
                                            cnt_ge += int((hv_t & (h_t >= mid)).sum().item())
                                        if cnt_ge >= k_open:
                                            ord_lo = ord_mid
                                        else:
                                            ord_hi = ord_mid
                                    theta = _ord_u64_to_f64(ord_lo)

                                # Count strict > theta (guaranteed < k_open!) and build exact-cardinality provisional mask
                                n_strict_gt = 0
                                for p0 in range(0, n_pages, p_tile):
                                    p1 = min(n_pages, p0 + p_tile)
                                    _, hv_t, _, _, h_t, _ = _tile_page_bounds(
                                        kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                    )
                                    n_strict_gt += int((hv_t & (h_t > theta)).sum().item())
                                rem_eq = k_open - n_strict_gt
                                lo_in_g, hi_out_g = math.inf, -math.inf
                                for p0 in range(0, n_pages, p_tile):
                                    p1 = min(n_pages, p0 + p_tile)
                                    _, hv_t, _, _, h_t, asc_t = _tile_page_bounds(
                                        kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                    )
                                    hv_1 = hv_t.view(-1)
                                    h_1 = h_t.view(-1)
                                    e_1 = torch.maximum(1e-8 * asc_t.view(-1), 1e-11 * (1.0 + h_1.abs()))
                                    prov_in = hv_1 & (h_1 > theta)
                                    if rem_eq > 0:
                                        eq_pos = (hv_1 & (h_1 == theta)).nonzero(as_tuple=False).flatten()
                                        if eq_pos.numel() > 0:
                                            take = eq_pos[:rem_eq]
                                            prov_in[take] = True
                                            rem_eq -= int(take.numel())
                                    open_mask_1d[p0:p1] = prov_in
                                    prov_out = hv_1 & (~prov_in)
                                    if bool(prov_in.any().item()):
                                        lo_in_g = min(lo_in_g, float((h_1[prov_in] - e_1[prov_in]).min().item()))
                                    if bool(prov_out.any().item()):
                                        hi_out_g = max(hi_out_g, float((h_1[prov_out] + e_1[prov_out]).max().item()))

                                # If uncertainty intervals overlap, resolve boundary pages using exact Q + sqrt(Q)!
                                if (not math.isfinite(lo_in_g)) or (not math.isfinite(hi_out_g)) or (lo_in_g <= hi_out_g):
                                    open_mask_1d.zero_()
                                    amb_mask_1d = torch.zeros((n_pages,), dtype=torch.bool, device=dev)
                                    sure_cnt = 0
                                    for p0 in range(0, n_pages, p_tile):
                                        p1 = min(n_pages, p0 + p_tile)
                                        _, hv_t, _, _, h_t, asc_t = _tile_page_bounds(
                                            kp_bk[:, :, p0:p1], vis_bq[:, :, p0:p1], qd_1, ql2_1, td_1
                                        )
                                        hv_1 = hv_t.view(-1)
                                        h_1 = h_t.view(-1)
                                        e_1 = torch.maximum(1e-8 * asc_t.view(-1), 1e-11 * (1.0 + h_1.abs()))
                                        if math.isfinite(lo_in_g) and math.isfinite(hi_out_g):
                                            s_in = hv_1 & ((h_1 - e_1) > hi_out_g)
                                            s_out = hv_1 & ((h_1 + e_1) < lo_in_g)
                                        else:
                                            s_in = torch.zeros_like(hv_1)
                                            s_out = torch.zeros_like(hv_1)
                                        open_mask_1d[p0:p1] = s_in
                                        amb_mask_1d[p0:p1] = hv_1 & (~s_in) & (~s_out)
                                        sure_cnt += int(s_in.sum().item())
                                    if sure_cnt > k_open:
                                        open_mask_1d.zero_()
                                        sure_cnt = 0
                                        for p0 in range(0, n_pages, p_tile):
                                            p1 = min(n_pages, p0 + p_tile)
                                            amb_mask_1d[p0:p1] = vis_bq[0, 0, p0:p1].any(dim=-1)
                                    rem_open = k_open - sure_cnt
                                    if rem_open > 0:
                                        # Fast path: aggregate exact unique-value counts across tiles (<= 65,536 distinct exact values)
                                        val_counts: dict[tuple[Fraction, Fraction], int] = {}
                                        too_many_distinct = False
                                        for p0 in range(0, n_pages, p_tile):
                                            p1 = min(n_pages, p0 + p_tile)
                                            amb_loc = amb_mask_1d[p0:p1].nonzero(as_tuple=False).flatten()
                                            if amb_loc.numel() == 0:
                                                continue
                                            quads_u, inv_u = _eval_exact_unique_groups(amb_loc + p0)
                                            g_cnts = torch.bincount(inv_u, minlength=len(quads_u)).tolist()
                                            for qv, gc in zip(quads_u, g_cnts):
                                                if gc > 0:
                                                    val_counts[qv] = val_counts.get(qv, 0) + gc
                                            if len(val_counts) > 65_536:
                                                too_many_distinct = True
                                                break
                                        if not too_many_distinct:
                                            uniq_vals = list(val_counts.keys())
                                            uniq_vals.sort(
                                                key=functools.cmp_to_key(
                                                    lambda q1, q2: -_cmp_exact_quad(q1[0], q1[1], q2[0], q2[1])
                                                )
                                            )
                                            strict_set: set[tuple[Fraction, Fraction]] = set()
                                            cutoff_set: set[tuple[Fraction, Fraction]] = set()
                                            rem_cut = 0
                                            ui = 0
                                            while ui < len(uniq_vals) and rem_open > 0:
                                                q0 = uniq_vals[ui]
                                                eq_cls = [q0]
                                                cnt_v = val_counts[q0]
                                                uj = ui + 1
                                                while uj < len(uniq_vals) and _cmp_exact_quad(
                                                    q0[0], q0[1], uniq_vals[uj][0], uniq_vals[uj][1]
                                                ) == 0:
                                                    eq_cls.append(uniq_vals[uj])
                                                    cnt_v += val_counts[uniq_vals[uj]]
                                                    uj += 1
                                                ui = uj
                                                if rem_open >= cnt_v:
                                                    strict_set.update(eq_cls)
                                                    rem_open -= cnt_v
                                                else:
                                                    cutoff_set.update(eq_cls)
                                                    rem_cut = rem_open
                                                    rem_open = 0
                                                    break
                                            for p0 in range(0, n_pages, p_tile):
                                                p1 = min(n_pages, p0 + p_tile)
                                                amb_loc = amb_mask_1d[p0:p1].nonzero(as_tuple=False).flatten()
                                                if amb_loc.numel() == 0:
                                                    continue
                                                pids_tile = amb_loc + p0
                                                quads_u, inv_u = _eval_exact_unique_groups(pids_tile)
                                                strict_g = torch.tensor([qv in strict_set for qv in quads_u], dtype=torch.bool, device=dev)
                                                s_m = strict_g[inv_u]
                                                if bool(s_m.any().item()):
                                                    open_mask_1d[pids_tile[s_m]] = True
                                                if cutoff_set and rem_cut > 0:
                                                    cut_g = torch.tensor([qv in cutoff_set for qv in quads_u], dtype=torch.bool, device=dev)
                                                    c_m = cut_g[inv_u]
                                                    if bool(c_m.any().item()):
                                                        eq_pids = pids_tile[c_m]
                                                        take_pids = eq_pids[:rem_cut]
                                                        open_mask_1d[take_pids] = True
                                                        rem_cut -= int(take_pids.numel())
                                        else:
                                            # General >65,536 distinct exact values: exact-pivot Quickselect on bool mask (0 large FP64!)
                                            act_m = amb_mask_1d.clone()
                                            while rem_open > 0:
                                                act_ids_cnt = int(act_m.sum().item())
                                                if act_ids_cnt <= rem_open:
                                                    open_mask_1d |= act_m
                                                    rem_open = 0
                                                    break
                                                target_ord = act_ids_cnt // 2
                                                piv_pid = -1
                                                seen_ord = 0
                                                for p0 in range(0, n_pages, p_tile):
                                                    p1 = min(n_pages, p0 + p_tile)
                                                    c_t = int(act_m[p0:p1].sum().item())
                                                    if seen_ord + c_t > target_ord:
                                                        loc_ids = act_m[p0:p1].nonzero(as_tuple=False).flatten()
                                                        piv_pid = int(loc_ids[target_ord - seen_ord].item()) + p0
                                                        break
                                                    seen_ord += c_t
                                                piv_q = _exact_page_upper_quad_streamed(
                                                    q_row_f, kp_bk[0, 0, piv_pid], vis_bq[0, 0, piv_pid], tau_val
                                                )
                                                assert piv_q is not None
                                                n_gt, n_eq = 0, 0
                                                for p0 in range(0, n_pages, p_tile):
                                                    p1 = min(n_pages, p0 + p_tile)
                                                    loc = act_m[p0:p1].nonzero(as_tuple=False).flatten()
                                                    if loc.numel() == 0:
                                                        continue
                                                    quads_u, inv_u = _eval_exact_unique_groups(loc + p0)
                                                    g_cnts = torch.bincount(inv_u, minlength=len(quads_u)).tolist()
                                                    for qv, gc in zip(quads_u, g_cnts):
                                                        c = _cmp_exact_quad(qv[0], qv[1], piv_q[0], piv_q[1])
                                                        if c > 0:
                                                            n_gt += gc
                                                        elif c == 0:
                                                            n_eq += gc
                                                if n_gt >= rem_open:
                                                    for p0 in range(0, n_pages, p_tile):
                                                        p1 = min(n_pages, p0 + p_tile)
                                                        loc = act_m[p0:p1].nonzero(as_tuple=False).flatten()
                                                        if loc.numel() == 0:
                                                            continue
                                                        pids_t = loc + p0
                                                        quads_u, inv_u = _eval_exact_unique_groups(pids_t)
                                                        keep_g = torch.tensor(
                                                            [_cmp_exact_quad(qv[0], qv[1], piv_q[0], piv_q[1]) > 0 for qv in quads_u],
                                                            dtype=torch.bool, device=dev,
                                                        )
                                                        act_m[pids_t[~keep_g[inv_u]]] = False
                                                elif n_gt + n_eq >= rem_open:
                                                    rem_eq_p = rem_open - n_gt
                                                    for p0 in range(0, n_pages, p_tile):
                                                        p1 = min(n_pages, p0 + p_tile)
                                                        loc = act_m[p0:p1].nonzero(as_tuple=False).flatten()
                                                        if loc.numel() == 0:
                                                            continue
                                                        pids_t = loc + p0
                                                        quads_u, inv_u = _eval_exact_unique_groups(pids_t)
                                                        gt_g = torch.tensor(
                                                            [_cmp_exact_quad(qv[0], qv[1], piv_q[0], piv_q[1]) > 0 for qv in quads_u],
                                                            dtype=torch.bool, device=dev,
                                                        )
                                                        gt_m = gt_g[inv_u]
                                                        if bool(gt_m.any().item()):
                                                            open_mask_1d[pids_t[gt_m]] = True
                                                        if rem_eq_p > 0:
                                                            eq_g = torch.tensor(
                                                                [_cmp_exact_quad(qv[0], qv[1], piv_q[0], piv_q[1]) == 0 for qv in quads_u],
                                                                dtype=torch.bool, device=dev,
                                                            )
                                                            eq_m = eq_g[inv_u]
                                                            if bool(eq_m.any().item()):
                                                                eq_pids = pids_t[eq_m]
                                                                take_p = eq_pids[:rem_eq_p]
                                                                open_mask_1d[take_p] = True
                                                                rem_eq_p -= int(take_p.numel())
                                                    rem_open = 0
                                                else:
                                                    for p0 in range(0, n_pages, p_tile):
                                                        p1 = min(n_pages, p0 + p_tile)
                                                        loc = act_m[p0:p1].nonzero(as_tuple=False).flatten()
                                                        if loc.numel() == 0:
                                                            continue
                                                        pids_t = loc + p0
                                                        quads_u, inv_u = _eval_exact_unique_groups(pids_t)
                                                        ge_g = torch.tensor(
                                                            [_cmp_exact_quad(qv[0], qv[1], piv_q[0], piv_q[1]) >= 0 for qv in quads_u],
                                                            dtype=torch.bool, device=dev,
                                                        )
                                                        ge_m = ge_g[inv_u]
                                                        open_mask_1d[pids_t[ge_m]] = True
                                                        act_m[pids_t[ge_m]] = False
                                                    rem_open -= (n_gt + n_eq)
                            assert int(open_mask_1d.sum().item()) == k_open, (
                                f"Exact streaming selection cardinality mismatch: {int(open_mask_1d.sum().item())} != {k_open}"
                            )

                        max_open_v = -math.inf
                        max_unref_a_v = -math.inf
                        max_unref_m_v = -math.inf
                        for p0 in range(0, n_pages, p_tile):
                            p1 = min(n_pages, p0 + p_tile)
                            om_t = open_mask_1d[p0:p1]
                            vis_t = vis_bq[:, :, p0:p1]
                            kp_t = kp_bk[:, :, p0:p1]
                            if bool(om_t.any().item()):
                                om_idx = om_t.nonzero(as_tuple=False).flatten()
                                n_om = int(om_idx.numel())
                                om_step = max(1, full_budget // max(1, p_sz * d_m))
                                for o0 in range(0, n_om, om_step):
                                    o1 = min(n_om, o0 + om_step)
                                    oi = om_idx[o0:o1]
                                    for m0 in range(0, p_sz, m_tile):
                                        m1 = min(p_sz, m0 + m_tile)
                                        vm_o = vis_t[0, 0, oi, m0:m1]  # [oc, mc]
                                        km_o = torch.where(vm_o.unsqueeze(-1), kp_t[0, 0, oi, m0:m1, :].double(), zeros_d)
                                        s_o = td_1.view(1, 1) * (qd_1.view(1, 1, d_m) * km_o).sum(dim=-1)
                                        mo = float(s_o.masked_fill(~vm_o, -math.inf).max().item())
                                        if mo > max_open_v:
                                            max_open_v = mo
                            if bool((~om_t).any().item()):
                                _, hv_t, m_t, l_t, h_t, _ = _tile_page_bounds(kp_t, vis_t, qd_1, ql2_1, td_1)
                                un_t = hv_t & (~om_t.view(1, 1, 1, -1))
                                if bool(un_t.any().item()):
                                    l_u = torch.where(un_t, l_t, zeros_d)
                                    h_u = torch.where(un_t, h_t, zeros_d)
                                    m_u = torch.where(un_t, m_t, zeros_d)
                                    log_a_u = torch.minimum(torch.logaddexp(l_u, h_u) - ln2, m_u + ln2)
                                    ma = float(log_a_u.masked_fill(~un_t, -math.inf).max().item())
                                    if ma > max_unref_a_v:
                                        max_unref_a_v = ma
                                    if need_cert:
                                        mm = float(m_u.masked_fill(~un_t, -math.inf).max().item())
                                        if mm > max_unref_m_v:
                                            max_unref_m_v = mm

                        null_v = float(nl_1.item())
                        shift_y_val = max(null_v, max_open_v, max_unref_a_v)
                        shift_y_t = qd_1.new_full((1, 1, 1, 1), shift_y_val, dtype=torch.float64)
                        shift_lb_t = (
                            qd_1.new_full((1, 1, 1, 1), max(null_v, max_open_v, max_unref_m_v), dtype=torch.float64)
                            if need_cert
                            else None
                        )

                    # Pass 2: Checkpointed differentiable accumulation across power-of-two tiles (<= 16 MiB FP64)
                    z_open_1 = qd_1.new_zeros((1, 1, 1), dtype=torch.float64)
                    num_open_1 = qd_1.new_zeros((1, 1, 1, d_m), dtype=torch.float64)
                    z_open_lb_1 = qd_1.new_zeros((1, 1, 1), dtype=torch.float64) if need_cert else None

                    def _open_huge_fn(_kp_o, _vp_o, _qd, _td, _sy, _vm_o):
                        _km = torch.where(_vm_o.unsqueeze(-1), _kp_o.double(), zeros_d)
                        _vm = torch.where(_vm_o.unsqueeze(-1), _vp_o.double(), zeros_d)
                        _s = _td.view(1, 1) * (_qd.view(1, 1, d_m) * _km).sum(dim=-1)
                        _ss = torch.where(_vm_o, _s - _sy.view(1, 1), torch.full_like(_s, -1e9))
                        _w = torch.where(_vm_o, _ss.exp(), zeros_d)
                        return _w.sum().view(1, 1, 1), (_w.unsqueeze(-1) * _vm).sum(dim=(0, 1)).view(1, 1, 1, d_m)

                    def _unref_huge_fn(_kp_t, _vp_t, _qd, _ql2, _td, _sy, _vis_t, _om_t):
                        _w_t, _hv_t, _m_t, _l_t, _h_t, _ = _tile_page_bounds(_kp_t, _vis_t, _qd, _ql2, _td)
                        _un_t = _hv_t & (~_om_t.view(1, 1, 1, -1))
                        _l_u = torch.where(_un_t, _l_t, zeros_d)
                        _h_u = torch.where(_un_t, _h_t, zeros_d)
                        _m_u = torch.where(_un_t, _m_t, zeros_d)
                        _log_a = torch.minimum(torch.logaddexp(_l_u, _h_u) - ln2, _m_u + ln2)
                        _a_s = torch.where(_un_t, _log_a - _sy, torch.full_like(_log_a, -1e9))
                        _a_y = torch.where(_un_t, _a_s.exp(), zeros_d)
                        _w_u = torch.where(_un_t, _w_t, zeros_d)
                        _zt = _canonical_tree_sum(_w_u * _a_y, _un_t, dim=-1)  # [1, 1, 1]
                        _pc = int(_vp_t.size(2))
                        if p_sz == 1:
                            _vm1 = _vis_t[:, 0, :, 0].view(1, 1, _pc, 1)
                            _vs = torch.where(_vm1, _vp_t[:, :, :, 0, :].double(), zeros_d)
                        else:
                            _vs = _qd.new_zeros((1, 1, _pc, d_m), dtype=torch.float64)
                            for m0 in range(0, p_sz, m_tile):
                                m1 = min(p_sz, m0 + m_tile)
                                _vm = _vis_t[:, 0, :, m0:m1].unsqueeze(1).unsqueeze(-1)
                                _vs = _vs + torch.where(_vm, _vp_t[:, :, :, m0:m1, :].double(), zeros_d).sum(dim=3)
                        _v_sl = torch.where(_un_t.unsqueeze(-1), _vs.unsqueeze(2), zeros_d)
                        _nt = _canonical_tree_sum(_a_y.unsqueeze(-1) * _v_sl, _un_t.unsqueeze(-1), dim=3)  # [1, 1, 1, d_m]
                        return _zt, _nt

                    z_tiles, n_tiles, act_tiles = [], [], []
                    zlb_tiles, tail_tiles, tail_acts = [], [], []
                    for p0 in range(0, n_pages, p_tile):
                        p1 = min(n_pages, p0 + p_tile)
                        om_t = open_mask_1d[p0:p1]
                        vis_t = vis_bq[:, :, p0:p1]
                        kp_t = kp_bk[:, :, p0:p1]
                        vp_t = vp_bk[:, :, p0:p1]
                        if bool(om_t.any().item()):
                            om_idx = om_t.nonzero(as_tuple=False).flatten()
                            n_om = int(om_idx.numel())
                            om_step = max(1, full_budget // max(1, p_sz * d_m))
                            for o0 in range(0, n_om, om_step):
                                o1 = min(n_om, o0 + om_step)
                                oi = om_idx[o0:o1]
                                for m0 in range(0, p_sz, m_tile):
                                    m1 = min(p_sz, m0 + m_tile)
                                    vm_o = vis_t[0, 0, oi, m0:m1].detach().clone()
                                    kp_o = kp_t[0, 0, oi, m0:m1, :]
                                    vp_o = vp_t[0, 0, oi, m0:m1, :]
                                    if req_g:
                                        zo, no = torch.utils.checkpoint.checkpoint(
                                            _open_huge_fn, kp_o, vp_o, qd_1, td_1, shift_y_t, vm_o,
                                            use_reentrant=False,
                                        )
                                    else:
                                        zo, no = _open_huge_fn(kp_o, vp_o, qd_1, td_1, shift_y_t, vm_o)
                                    z_open_1 = z_open_1 + zo
                                    num_open_1 = num_open_1 + no
                                    if need_cert and shift_lb_t is not None and z_open_lb_1 is not None:
                                        with torch.no_grad():
                                            km_o = torch.where(vm_o.unsqueeze(-1), kp_o.double(), zeros_d)
                                            s_o = td_1.view(1, 1) * (qd_1.view(1, 1, d_m) * km_o).sum(dim=-1)
                                            ss_lb = torch.where(vm_o, s_o - shift_lb_t.view(1, 1), torch.full_like(s_o, -1e9))
                                            z_open_lb_1 = z_open_lb_1 + torch.where(vm_o, ss_lb.exp(), zeros_d).sum().view(1, 1, 1)

                        t_has_un = bool((vis_t[0, 0].any(dim=-1) & (~om_t)).any().item())
                        if not t_has_un:
                            z_tiles.append(qd_1.new_zeros((1, 1, 1), dtype=torch.float64))
                            n_tiles.append(qd_1.new_zeros((1, 1, 1, d_m), dtype=torch.float64))
                            act_tiles.append(torch.zeros((1, 1, 1), dtype=torch.bool, device=dev))
                            if need_cert:
                                zlb_tiles.append(qd_1.new_zeros((1, 1, 1), dtype=torch.float64))
                                tail_tiles.append(qd_1.new_full((1, 1, 1), -math.inf, dtype=torch.float64))
                                tail_acts.append(torch.zeros((1, 1, 1), dtype=torch.bool, device=dev))
                            continue

                        if req_g:
                            zt, nt = torch.utils.checkpoint.checkpoint(
                                _unref_huge_fn, kp_t, vp_t, qd_1, ql2_1, td_1, shift_y_t,
                                vis_t.detach().clone(), om_t.detach().clone(),
                                use_reentrant=False,
                            )
                        else:
                            zt, nt = _unref_huge_fn(kp_t, vp_t, qd_1, ql2_1, td_1, shift_y_t, vis_t, om_t)
                        z_tiles.append(zt)
                        n_tiles.append(nt)
                        act_tiles.append(torch.ones((1, 1, 1), dtype=torch.bool, device=dev))
                        if need_cert and shift_lb_t is not None:
                            with torch.no_grad():
                                w_t, hv_t, m_t, l_t, h_t, _ = _tile_page_bounds(kp_t, vis_t, qd_1, ql2_1, td_1)
                                un_t = hv_t & (~om_t.view(1, 1, 1, -1))
                                l_u = torch.where(un_t, l_t, zeros_d)
                                h_u = torch.where(un_t, h_t, zeros_d)
                                m_u = torch.where(un_t, m_t, zeros_d)
                                log_a = torch.minimum(torch.logaddexp(l_u, h_u) - ln2, m_u + ln2)
                                m_lb_s = torch.where(un_t, m_u - shift_lb_t, torch.full_like(m_u, -1e9))
                                zlb_tiles.append(
                                    _canonical_tree_sum(
                                        torch.where(un_t, w_t, zeros_d) * torch.where(un_t, m_lb_s.exp(), zeros_d),
                                        un_t, dim=-1,
                                    )
                                )
                                gap_t = (-torch.expm1((log_a - h_u).clamp_max(0.0))).clamp_min(0.0)
                                tp_t = un_t & (gap_t > 0.0)
                                lt_t = w_t.clamp_min(1.0).log() + h_u + gap_t.clamp_min(1e-300).log()
                                tail_tiles.append(_canonical_tree_logsumexp(lt_t, tp_t, dim=-1))
                                tail_acts.append(tp_t.any(dim=-1))

                    z_unref_1 = _canonical_tree_sum(torch.stack(z_tiles, dim=-1), torch.stack(act_tiles, dim=-1), dim=-1)
                    num_unref_1 = _canonical_tree_sum(
                        torch.stack(n_tiles, dim=3), torch.stack(act_tiles, dim=3).unsqueeze(-1), dim=3
                    )
                    u_y_1 = (nl_1 - shift_y_t).exp().squeeze(-1)
                    z_tot_1 = u_y_1 + z_open_1 + z_unref_1
                    y_1 = ((num_open_1 + num_unref_1) / z_tot_1.unsqueeze(-1)).to(torch.float32).permute(0, 2, 1, 3)
                    y_q_list.append(y_1)

                    if need_cert and shift_lb_t is not None and z_open_lb_1 is not None:
                        with torch.no_grad():
                            z_unref_lb_1 = _canonical_tree_sum(
                                torch.stack(zlb_tiles, dim=-1), torch.stack(act_tiles, dim=-1), dim=-1
                            )
                            u_lb_1 = (nl_1 - shift_lb_t).exp().squeeze(-1)
                            log_z_lb_1 = shift_lb_t.squeeze(-1) + (u_lb_1 + z_open_lb_1 + z_unref_lb_1).log()
                            ta_stack = torch.stack(tail_acts, dim=-1)
                            has_tail_1 = ta_stack.any(dim=-1)
                            log_e_tail_1 = _canonical_tree_logsumexp(torch.stack(tail_tiles, dim=-1), ta_stack, dim=-1)
                            m_val = math.sqrt(float(d_m))
                            log_ratio_1 = log_e_tail_1 - log_z_lb_1
                            cert_d_1 = torch.where(
                                ~has_tail_1,
                                torch.zeros_like(log_z_lb_1),
                                torch.where(
                                    log_ratio_1 >= 0.0,
                                    torch.full_like(log_z_lb_1, 2.0 * m_val),
                                    2.0 * m_val * log_ratio_1.clamp_max(0.0).exp(),
                                ),
                            )
                            qb_1 = q_bad_bkq[b_i : b_i + 1, k_i : k_i + 1, q_i : q_i + 1]
                            bad_1 = (~torch.isfinite(cert_d_1)) | qb_1 | (~torch.isfinite(y_1).all(dim=-1).permute(0, 2, 1))
                            cert_d_1 = torch.where(bad_1, torch.full_like(cert_d_1, 2.0 * m_val), cert_d_1)
                            u64, u32 = 2.0 ** -53, 2.0 ** -24
                            q_cap_1 = ql2_1.squeeze(-1).clamp_min(1.0)
                            ds64 = 4.0 * td_1.squeeze(-1) * q_cap_1 * float(d_m + 4) * u64
                            ga64 = 8.0 * float(m_len + n_pages + d_m + 16) * u64
                            fp64_e = 2.0 * m_val * (-torch.expm1(-ds64)) + m_val * ga64 + cert_d_1 * ga64
                            cert_safe_d = cert_d_1 + fp64_e + 2.0 * math.sqrt(float(d_m)) * u32 * m_val + 2.0 * m_val * (4.0 * float(d_m) * u32)
                            c32 = cert_d_1.to(torch.float32)
                            cs32 = cert_safe_d.to(torch.float32)
                            nu = cs32.double() < cert_safe_d
                            if bool(nu.any().item()):
                                cs32 = torch.where(nu, torch.nextafter(cs32, torch.full_like(cs32, math.inf)), cs32)
                            c_v = float(c32.item())
                            c_sum += c_v
                            c_max = max(c_max, c_v)
                            et_sum += float(torch.where(has_tail_1, log_e_tail_1.exp(), torch.zeros_like(log_e_tail_1)).item())
                            etr_sum += float(torch.where(has_tail_1, log_ratio_1.clamp_max(80.0).exp(), torch.zeros_like(log_z_lb_1)).item())
                            of_sum += float(open_mask_1d.sum().item()) / float(max(1, n_vis_pages))
                            cl2_q.append(c32.detach())
                            if keep_exact_cert:
                                cd_q.append(cert_d_1.detach())
                            cs_q.append(cs32.detach())

                y_k_list.append(y_q_list[0] if len(y_q_list) == 1 else torch.cat(y_q_list, dim=1))
                if need_cert:
                    cl2_k.append(cl2_q[0] if len(cl2_q) == 1 else torch.cat(cl2_q, dim=2))
                    if keep_exact_cert:
                        cd_k.append(cd_q[0] if len(cd_q) == 1 else torch.cat(cd_q, dim=2))
                    cs_k.append(cs_q[0] if len(cs_q) == 1 else torch.cat(cs_q, dim=2))
            y_b_list.append(y_k_list[0] if len(y_k_list) == 1 else torch.cat(y_k_list, dim=2))
            if need_cert:
                cl2_b.append(cl2_k[0] if len(cl2_k) == 1 else torch.cat(cl2_k, dim=1))
                if keep_exact_cert:
                    cd_b.append(cd_k[0] if len(cd_k) == 1 else torch.cat(cd_k, dim=1))
                cs_b.append(cs_k[0] if len(cs_k) == 1 else torch.cat(cs_k, dim=1))

        y_out = y_b_list[0] if len(y_b_list) == 1 else torch.cat(y_b_list, dim=0)
        if not need_cert:
            return y_out, {}, q_bad_bkq
        denom = float(max(1, b * k_r * q_len))
        c_l2 = cl2_b[0] if len(cl2_b) == 1 else torch.cat(cl2_b, dim=0)
        c_d = (cd_b[0] if len(cd_b) == 1 else torch.cat(cd_b, dim=0)) if keep_exact_cert else None
        c_s = cs_b[0] if len(cs_b) == 1 else torch.cat(cs_b, dim=0)
        info = {
            "mean_cert_l2": float(c_sum / denom),
            "max_cert_l2": float(c_max),
            "mean_e_tail": float(et_sum / denom),
            "mean_e_tail_rel": float(etr_sum / denom),
            "open_fraction": float(of_sum / denom),
            "cert_l2_tensor": c_l2,
            "cert_l2_exact_real_tensor": c_d,
            "cert_l2_fp32_safe_tensor": c_s,
        }
        if not keep_exact_cert:
            info["cert_l2_exact_real_omitted"] = True
        return y_out, info, q_bad_bkq

    def forward(
        self,
        h_full: torch.Tensor,
        meta: MultimodalBatchMeta,
        positions=None,
        mode: str = "dense",
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        rail_nonfin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        """Compute nonlinearly fused terminal representation `H_sel + fusion(H_sel, reads)`."""
        if mode not in ("dense", "paged"):
            raise ValueError(f"semantic mode must be 'dense' or 'paged', got {mode!r}")
        if meta.fine_mem is not None:
            _verify_fine_mem_seal(meta.fine_mem)
        b, n, d = h_full.shape
        h_sel = _select_v66(h_full, positions)
        squeezed = h_sel.ndim == 2  # Scalar or per-example 1D position selection (`[B, D]`)
        if squeezed:
            h_sel_q = h_sel.unsqueeze(1)  # [B, 1, D]
        else:
            h_sel_q = h_sel
        if b == 0 or n == 0 or h_sel_q.size(1) == 0:
            return h_sel, ({} if return_aux else None)

        q_doc = _select_v66(meta.doc_id.to(torch.int64), positions)
        q_ev = _select_v66(meta.event_id.to(torch.int64), positions)
        if q_doc.ndim == 1:
            q_doc = q_doc.unsqueeze(1)
            q_ev = q_ev.unsqueeze(1)

        with _autocast_disabled(h_full.device):
            k_mem, v_mem, m_doc, m_ev, m_valid, n_fine, mem_nonfin = self._build_memory(
                h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=True
            )
            h_sel_cast = h_sel_q.to(self.wq.weight.dtype)
            h_sel_fin = torch.isfinite(h_sel_q).all(dim=-1) & torch.isfinite(h_sel_cast).all(dim=-1)  # [B, Q]
            if rail_nonfin is not None:
                rn_sel = _select_v66(rail_nonfin.bool(), positions)
                if rn_sel.ndim == 1:
                    rn_sel = rn_sel.unsqueeze(1)
                h_sel_fin = h_sel_fin & (~rn_sel)
            h_sel_clean = torch.where(h_sel_fin.unsqueeze(-1), h_sel_q, torch.zeros_like(h_sel_q))
            h_sel_cast_clean = torch.where(h_sel_fin.unsqueeze(-1), h_sel_cast, torch.zeros_like(h_sel_cast))
            q_proj_raw = self.wq(h_sel_cast_clean)
            q_proj_f32 = q_proj_raw.float()
            q_proj_fin = torch.isfinite(q_proj_raw).all(dim=-1) & torch.isfinite(q_proj_f32).all(dim=-1)  # [B, Q]
            h_sel_fin = h_sel_fin & q_proj_fin
            q_proj_safe = torch.where(q_proj_fin.unsqueeze(-1), q_proj_f32, torch.zeros_like(q_proj_f32))
            q_norm = _safe_l2_normalize(q_proj_safe.view(b, h_sel_q.size(1), self.k_reads, self.d_mem), eps=1e-6)

            # Exact Lean `Permits`: m_valid & (m_doc == q_doc) & (m_ev <= q_ev)
            vis_mask = (
                m_valid.unsqueeze(1)
                & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2))
                & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))
            )  # [B, Q, M]

            aux: dict | None = None
            if mode == "dense":
                reads_clean, w_mem, q_bad_bkq = self.retrieve_dense(
                    q_norm, k_mem, v_mem, vis_mask,
                    need_weights=bool(return_aux),
                    mem_nonfin_bm=mem_nonfin,
                    return_bad_mask=True,
                )
                q_bad_bkq = q_bad_bkq | (~h_sel_fin).unsqueeze(1)
                if return_aux:
                    if bool(q_bad_bkq.any().item()) and w_mem.numel() > 0:
                        w_mem = torch.where(q_bad_bkq.unsqueeze(-1), torch.full_like(w_mem, float("nan")), w_mem)
                    aux = {"weights": w_mem, "n_fine": n_fine, "vis_mask": vis_mask.detach().clone()}
            else:
                reads_clean, cert_info, q_bad_bkq = self.retrieve_paged(
                    q_norm, k_mem, v_mem, vis_mask,
                    page_size=page_size, open_pages=open_pages,
                    mem_nonfin_bm=mem_nonfin,
                    return_bad_mask=True,
                    need_cert=bool(return_aux),
                )
                q_bad_bkq = q_bad_bkq | (~h_sel_fin).unsqueeze(1)
                if return_aux:
                    aux = {"cert": cert_info, "n_fine": n_fine, "vis_mask": vis_mask.detach().clone()}

            # Keep fusion_in & fusion_out 100% finite before restoring detached NaNs on q_bad rows (closes R7-P5 & R8-P2!)
            q_bad_bq = q_bad_bkq.any(dim=1) | (~h_sel_fin)  # [B, Q]
            fus_raw = torch.cat((h_sel_clean.float(), reads_clean.reshape(b, h_sel_q.size(1), -1)), dim=-1)
            fus_in = fus_raw.to(self.fusion_in.weight.dtype)
            fus_in_fin = torch.isfinite(fus_raw).all(dim=-1) & torch.isfinite(fus_in).all(dim=-1)
            fus_in_safe = torch.where(fus_in_fin.unsqueeze(-1), fus_in, torch.zeros_like(fus_in))
            # Sanitize linear preactivation BEFORE F.silu so inf never enters SiLU backward (closes R9-P1!)
            pre = self.fusion_in(fus_in_safe)
            pre_fin = torch.isfinite(pre).all(dim=-1) & torch.isfinite(pre.float()).all(dim=-1)
            pre_safe = torch.where(pre_fin.unsqueeze(-1), pre, torch.zeros_like(pre))
            dh_mid = F.silu(pre_safe)
            dh_mid_fin = pre_fin & torch.isfinite(dh_mid).all(dim=-1)
            dh_mid_safe = torch.where(dh_mid_fin.unsqueeze(-1), dh_mid, torch.zeros_like(dh_mid))
            delta_h_raw = self.fusion_out(dh_mid_safe)
            delta_h = delta_h_raw.float()
            dh_fin = torch.isfinite(delta_h_raw).all(dim=-1) & torch.isfinite(delta_h).all(dim=-1)
            q_bad_bq = q_bad_bq | (~(fus_in_fin & dh_mid_fin & dh_fin))
            delta_h_safe = torch.where(dh_fin.unsqueeze(-1), delta_h, torch.zeros_like(delta_h))
            out_f32 = h_sel_clean.float() + delta_h_safe
            out = out_f32.to(h_full.dtype)
            out_fin = torch.isfinite(out_f32).all(dim=-1) & torch.isfinite(out).all(dim=-1)
            q_bad_bq = q_bad_bq | (~out_fin)
            if bool(q_bad_bq.any().item()):
                out = torch.where(q_bad_bq.unsqueeze(-1), torch.full_like(out, float("nan")), out)
        if squeezed:
            out = out.squeeze(1)
        return out, aux


# ---------------- 7. Bit-Exact Multimodal Reversible SeqSingleShear Autograd ----------------

class _ObjIdentity:
    """Strong-reference identity wrapper preventing Python `id()` reuse across GC (closes H1-R6!)."""
    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __eq__(self, other) -> bool:
        return isinstance(other, _ObjIdentity) and (self.obj is other.obj)

    def __hash__(self) -> int:
        return id(self.obj)


def _callable_id(fn):
    if fn is None:
        return None
    func = getattr(fn, "__func__", None)
    if func is not None:
        return ("method", _ObjIdentity(func), _ObjIdentity(getattr(fn, "__self__", None)))
    return ("callable", _ObjIdentity(fn))


def _blocks_have_forward_hooks(blocks) -> bool:
    """Return True if any block submodule or global module registry carries forward hooks (closes R9-P2!)."""
    nn_mod = torch.nn.modules.module
    if getattr(nn_mod, "_global_forward_pre_hooks", None) or getattr(nn_mod, "_global_forward_hooks", None):
        return True
    for blk in blocks:
        for mod in blk.modules():
            if mod._forward_pre_hooks or mod._forward_hooks:
                return True
    return False


def _blocks_have_nonleaf_diff(blocks) -> bool:
    """Return True if any differentiable parameter or buffer in `blocks` is non-leaf (closes R9-P3 & H4-R7!)."""
    for blk in blocks:
        for t in (*blk.parameters(), *blk.buffers()):
            if t.requires_grad and not t.is_leaf:
                return True
    return False


def _blocks_have_tensor_grad_hooks(blocks) -> bool:
    """Return True if any differentiable parameter or buffer in `blocks` carries tensor gradient hooks (closes R11-P2!)."""
    for blk in blocks:
        for t in (*blk.parameters(), *blk.buffers()):
            if t.requires_grad and (
                getattr(t, "_backward_hooks", None)
                or getattr(t, "_post_accumulate_grad_hooks", None)
            ):
                return True
    return False


@contextlib.contextmanager
def _suspend_tensor_grad_hooks(tensors):
    """Temporarily stash per-tensor `_backward_hooks` during internal `autograd.grad` so hooks fire ONCE on outer accumulation (closes R8-P5!)."""
    stashed = []
    for t in tensors:
        h = getattr(t, "_backward_hooks", None)
        if h:
            stashed.append((t, h))
            t._backward_hooks = None
    try:
        yield
    finally:
        for t, h in stashed:
            t._backward_hooks = h


def _capture_blocks_replay_snapshot(blocks) -> tuple:
    """Recursive replay snapshot over ALL submodules, hooks, global hooks, strong callable refs, scalars & non-dedup params/buffers (closes R7-P4, H1-R4, H4-R5, H1-R6, R8-P5!)."""
    nn_mod = torch.nn.modules.module
    global_hooks = tuple(
        (
            hname,
            tuple(
                (k, _callable_id(v) if callable(v) else v)
                for k, v in getattr(nn_mod, hname, {}).items()
            ),
        )
        for hname in (
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
            "_global_forward_hooks_with_kwargs",
            "_global_forward_pre_hooks_with_kwargs",
            "_global_forward_hooks_always_called",
        )
    )
    out = [global_hooks]
    scalar_attrs = (
        "eps", "heads", "d", "dim", "window", "chunk_size", "delta_solver",
        "delta_lag_keys", "n_protected_heads", "conjunctive_keys", "proj_mode",
        "in_features", "out_features", "a", "b", "m", "factors",
        "kernel_size", "stride", "padding", "dilation", "groups",
        "target_sigma", "rank",
    )
    method_attrs = ("forward", "_call_impl", "__call__", "f", "g", "split", "window_read", "weights", "weights_with_probs")
    for blk in blocks:
        # remove_duplicate=False catches shared-parameter & shared-buffer rebinding; CPU content digest catches NumPy alias writes;
        # per-tensor gradient hook signatures detect late post-forward hook registrations safely (closes H4-R5, R8-P5 & R11-P2!)
        p_sig = tuple(
            (
                name,
                _ObjIdentity(p),
                bool(p.requires_grad),
                int(p._version) if not p.is_inference() else "inf",
                p.dtype,
                tuple(p.shape),
                _tensor_fingerprint(p) if p.device.type == "cpu" else None,
                tuple((k, _callable_id(fn)) for k, fn in (getattr(p, "_backward_hooks", None) or {}).items()),
                tuple((k, _callable_id(fn)) for k, fn in (getattr(p, "_post_accumulate_grad_hooks", None) or {}).items()),
            )
            for name, p in blk.named_parameters(remove_duplicate=False)
        )
        b_sig = tuple(
            (
                name,
                _ObjIdentity(buf),
                bool(buf.requires_grad),
                int(buf._version) if not buf.is_inference() else "inf",
                buf.dtype,
                tuple(buf.shape),
                _tensor_fingerprint(buf) if buf.device.type == "cpu" else None,
                tuple((k, _callable_id(fn)) for k, fn in (getattr(buf, "_backward_hooks", None) or {}).items()),
                tuple((k, _callable_id(fn)) for k, fn in (getattr(buf, "_post_accumulate_grad_hooks", None) or {}).items()),
            )
            for name, buf in blk.named_buffers(remove_duplicate=False)
        )
        sub_sigs = []
        _MISSING = object()
        for mod in blk.modules():
            d_inst = mod.__dict__
            cls = type(mod)
            m_methods = []
            for a in method_attrs:
                inst_v = d_inst.get(a, _MISSING)
                cls_v = getattr(cls, a, _MISSING)
                if inst_v is not _MISSING or cls_v is not _MISSING:
                    eff_v = inst_v if inst_v is not _MISSING else cls_v
                    m_methods.append((
                        a,
                        _callable_id(eff_v),
                        None if inst_v is _MISSING else _callable_id(inst_v),
                    ))
            m_inst_callables = tuple(
                (k, _callable_id(v))
                for k, v in sorted(d_inst.items())
                if callable(v)
            )
            m_scalars = []
            for a in scalar_attrs:
                if a in d_inst:
                    m_scalars.append((a, d_inst[a]))
                elif hasattr(cls, a):
                    m_scalars.append((a, getattr(mod, a)))
            m_hooks = (
                tuple((k, _callable_id(fn)) for k, fn in mod._forward_pre_hooks.items()),
                tuple((k, _callable_id(fn)) for k, fn in mod._forward_hooks.items()),
                tuple((k, _callable_id(fn)) for k, fn in mod._backward_pre_hooks.items()),
                tuple((k, _callable_id(fn)) for k, fn in mod._backward_hooks.items()),
                tuple(sorted(mod._forward_hooks_with_kwargs.keys())),
                tuple(sorted(mod._forward_pre_hooks_with_kwargs.keys())),
                tuple(sorted(mod._forward_hooks_always_called.keys())),
                tuple(sorted(mod._state_dict_hooks.keys())),
            )
            m_mods = mod._modules
            m_pars = mod._parameters
            m_flags = (
                (d_inst.get("pointer", m_mods.get("pointer")) is not None),
                (d_inst.get("v0_logit", m_pars.get("v0_logit")) is not None),
                (d_inst.get("bias", m_pars.get("bias")) is not None),
                (d_inst.get("b3", m_pars.get("b3")) is not None),
            )
            sub_sigs.append((
                _ObjIdentity(mod),
                cls,
                bool(mod.training),
                tuple(m_methods),
                m_inst_callables,
                tuple(m_scalars),
                m_flags,
                m_hooks,
                tuple((k, _ObjIdentity(child)) for k, child in m_mods.items()),
            ))
        out.append((_ObjIdentity(blk), p_sig, b_sig, tuple(sub_sigs)))
    return tuple(out)


def _distinct_rail_bytes(*pairs: v65.PackedRailPair) -> int:
    """Exact retained storage bytes across boundary `PackedRailPair`s, deduplicating shared storages."""
    seen: set[int] = set()
    total = 0
    for pr in pairs:
        for t in (pr.u, pr.v, pr.r):
            if t is None:
                continue
            nbytes = int(t.numel() * t.element_size())
            if nbytes == 0:
                continue
            sid = int(t.untyped_storage().data_ptr())
            if sid == 0 or sid not in seen:
                if sid != 0:
                    seen.add(sid)
                total += nbytes
    return total


class _LatticeReversibleSeqShearV66(torch.autograd.Function):
    """Bit-exact reversible SeqSingleShear decoupled from `self.emb(ids)` via `MultimodalBatchMeta`."""

    @staticmethod
    def forward(
        ctx, u, v, uq, vq, meta, v0, blocks, start_idx, alpha, use_packed, stats_out, fallback_accum, *params
    ):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        dev_type = uq.device.type
        ctx.device_type = dev_type
        ctx.amp_enabled = torch.is_autocast_enabled(dev_type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev_type)
        ctx.has_v0 = v0 is not None
        ctx.use_packed = bool(use_packed)
        ctx.stats_out = stats_out
        ctx.fallback_accum = fallback_accum
        ctx.num_grad_params = len(params)
        ctx.meta_has_route = meta.route is not None
        ctx.fine_mem = meta.fine_mem
        # Stable parameter IDs & complete live identity/version/dispatch snapshot (closes H2-R2, R6-P4, H3-R3!)
        ctx.param_ids = tuple(id(p) for p in params)
        ctx.live_meta_ref = meta
        ctx.meta_snap = _capture_meta_snapshot(meta)
        ctx.blocks_snap = _capture_blocks_replay_snapshot(blocks)

        if use_packed:
            pair_init = v65.checked_pack_initial_rails(uq, vq)
        else:
            pair_init = v65.PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=0)
        pair = pair_init
        ctx.packed_init = pair_init.packed

        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                sq = v65.unpack_rail(pair, src_k)
                src_f = v62.dequantize(sq)
                df = block.f(src_f, meta, ctx.alpha, v0=v0)
                qf = _quantize_q30_checked(df)
                mid_q = _checked_i64_add(sq, qf)
                t_f = v62.dequantize(mid_q)
                dg = block.g(t_f, ctx.alpha)
                qg = _quantize_q30_checked(dg)
                dq = _checked_i64_add(qf, qg)
                pair = _checked_update_packed_rail(pair, dst_k, dq, sign=1)

        uq_end = v65.unpack_rail(pair, "u")
        vq_end = v65.unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        u_end = v62.dequantize(uq_end)
        v_end = v62.dequantize(vq_end)

        if stats_out is not None:
            end_bytes = int(v65.rail_storage_bytes(pair))
            init_bytes = int(v65.rail_storage_bytes(pair_init))
            stats_out["packed_end"] = bool(pair.packed)
            stats_out["forward_fallbacks"] = int(pair.fallbacks)
            stats_out["saved_end_rail_bytes"] = end_bytes
            stats_out["saved_init_rail_bytes"] = init_bytes
            stats_out["saved_rail_bytes"] = _distinct_rail_bytes(pair, pair_init)
            stats_out["wide_rail_bytes"] = int(2 * uq_end.numel() * uq_end.element_size())
            stats_out["amp_enabled"] = bool(ctx.amp_enabled)
            stats_out["effective_dtype"] = str(ctx.amp_dtype) if ctx.amp_enabled else "torch.float32"
            stats_out["backward_fallbacks"] = None
        if fallback_accum is not None:
            fallback_accum[0] += int(pair.fallbacks)

        # Save freshly cloned schedule tensors + exact O(1)-depth initial boundary rails (closes R5-P2, R9-P2, H2-R7!)
        saved = [
            pair.u,
            pair.v,
            pair_init.u,
            pair_init.v,
            meta.lexical_id.detach().clone(),
            meta.is_lex.detach().clone(),
            meta.modality.detach().clone(),
            meta.doc_id.detach().clone(),
            meta.event_id.detach().clone(),
            meta.span_id.detach().clone(),
        ]
        if pair.packed:
            saved.append(pair.r)
        if pair_init.packed:
            saved.append(pair_init.r)
        if meta.route is not None:
            saved.append(meta.route.detach().clone())
        if v0 is not None:
            saved.append(v0)
        replay_tensors = [p for blk in blocks for p in blk.parameters()] + [
            buf for blk in blocks for buf in blk.buffers()
        ]
        ctx.num_prefix_saved = len(saved)
        ctx.save_for_backward(*saved, *params, *replay_tensors)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return u_end, v_end, uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        # Detect live metadata tampering, parameter/buffer mutation OR replacement (`assign=True`),
        # and dispatch/scalar/split mutations between forward and backward (closes R5-P2, R6-P4, H2-R2, H3-R3!)
        if not _snapshot_matches_meta(ctx.meta_snap, ctx.live_meta_ref):
            raise RuntimeError("Reversible replay aborted: schedule metadata mutated between forward and backward")
        if _capture_blocks_replay_snapshot(ctx.blocks) != ctx.blocks_snap:
            raise RuntimeError(
                "Reversible replay aborted: block parameter, buffer, scalar config, or method dispatch changed between forward and backward"
            )

        all_saved = ctx.saved_tensors
        prefix = list(all_saved[:ctx.num_prefix_saved])

        u_raw = prefix.pop(0)
        v_raw = prefix.pop(0)
        u_init_raw = prefix.pop(0)
        v_init_raw = prefix.pop(0)
        lex_id = prefix.pop(0)
        is_lex = prefix.pop(0)
        modality = prefix.pop(0)
        doc_id = prefix.pop(0)
        event_id = prefix.pop(0)
        span_id = prefix.pop(0)
        r_raw = prefix.pop(0) if ctx.packed_end else None
        r_init_raw = prefix.pop(0) if ctx.packed_init else None
        route = prefix.pop(0) if ctx.meta_has_route else None
        v0_saved = prefix.pop(0) if ctx.has_v0 else None

        pair = v65.PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        pair_init_ref = v65.PackedRailPair(ctx.packed_init, u_init_raw, v_init_raw, r_init_raw, 0)
        meta = MultimodalBatchMeta(
            lexical_id=lex_id,
            is_lex=is_lex,
            modality=modality,
            doc_id=doc_id,
            event_id=event_id,
            span_id=span_id,
            route=route,
            fine_mem=ctx.fine_mem,
        )
        du_active = du is not None
        dv_active = dv is not None
        du = torch.zeros(u_raw.shape, device=u_raw.device, dtype=torch.float32) if not du_active else du.float()
        dv = torch.zeros(v_raw.shape, device=v_raw.device, dtype=torch.float32) if not dv_active else dv.float()
        dv0 = None
        grads: dict[int, torch.Tensor] = {}

        with torch.no_grad():
            for offset in range(len(ctx.blocks) - 1, -1, -1):
                block = ctx.blocks[offset]
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                sq = v65.unpack_rail(pair, src_k)
                dst_active = du_active if dst_k == "u" else dv_active
                d_dst = du if dst_k == "u" else dv
                b_params = list(
                    dict.fromkeys(
                        t for t in (*block.parameters(), *block.buffers()) if t.requires_grad
                    )
                )

                if dst_active:
                    with torch.enable_grad(), torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = v62.dequantize(sq).detach().requires_grad_()
                        if ctx.has_v0:
                            v0_in = v0_saved.detach().requires_grad_()
                            df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                        else:
                            v0_in = None
                            df = block.f(src_in, meta, ctx.alpha, v0=None)
                        qf = _quantize_q30_checked(df.detach())
                        mid_q = _checked_i64_add(sq, qf)
                        t_in = v62._STE.apply(mid_q, src_in, df)
                        dg = block.g(t_in, ctx.alpha)
                        qg = _quantize_q30_checked(dg.detach())
                        dq = _checked_i64_add(qf, qg)
                        total_inc = df.float() + dg.float()
                else:
                    with torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = v62.dequantize(sq)
                        v0_in = v0_saved if ctx.has_v0 else None
                        df = block.f(src_in, meta, ctx.alpha, v0=v0_in)
                        qf = _quantize_q30_checked(df)
                        t_in = v62.dequantize(_checked_i64_add(sq, qf))
                        dg = block.g(t_in, ctx.alpha)
                        qg = _quantize_q30_checked(dg)
                        dq = _checked_i64_add(qf, qg)
                        total_inc = None

                pair = _checked_update_packed_rail(pair, dst_k, dq, sign=-1)
                inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
                if dst_active and total_inc is not None and total_inc.requires_grad:
                    with _suspend_tensor_grad_hooks(b_params):
                        got = torch.autograd.grad(total_inc, inputs, d_dst, allow_unused=True)
                else:
                    got = (None,) * len(inputs)
                if got[0] is not None:
                    if src_k == "u":
                        du = du + got[0].float()
                        du_active = True
                    else:
                        dv = dv + got[0].float()
                        dv_active = True
                if ctx.has_v0:
                    if got[1] is not None:
                        dv0 = got[1].float() if dv0 is None else (dv0 + got[1].float())
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(b_params, p_grads):
                    if g is not None:
                        pid = id(p)
                        grads[pid] = g if pid not in grads else grads[pid] + g

            # Exact zero-collision initial Q30 rail verification (closes R9-P2 & H2-R7!)
            uq_rec = v65.unpack_rail(pair, "u")
            vq_rec = v65.unpack_rail(pair, "v")
            uq_init = v65.unpack_rail(pair_init_ref, "u")
            vq_init = v65.unpack_rail(pair_init_ref, "v")
            if not (bool(torch.equal(uq_rec, uq_init)) and bool(torch.equal(vq_rec, vq_init))):
                raise RuntimeError(
                    "Reversible replay aborted: reconstructed initial Q30 rails disagree with forward input"
                )

        bwd_fb = int(pair.fallbacks - ctx.fallbacks)
        if ctx.stats_out is not None:
            ctx.stats_out["backward_fallbacks"] = bwd_fb
            ctx.stats_out["total_fallbacks"] = int(pair.fallbacks)
        if ctx.fallback_accum is not None:
            ctx.fallback_accum[0] += bwd_fb

        dv0_out = None if (not ctx.has_v0 or dv0 is None) else dv0.to(v0_saved.dtype)
        return (
            (du if du_active else None), (dv if dv_active else None),
            None, None, None, dv0_out, None, None, None, None, None, None,
            *(grads.get(pid) for pid in ctx.param_ids),
        )


# ---------------- 8. Complete Multimodal + Semantic ChordV66 Model ----------------

class ChordV66(nn.Module):
    """Unified Lean-verified Multimodal + Semantic Evidence Chord v6.6 Architecture."""

    proj_mode = "clos3"
    pointer = True
    default_suffix_orders = 3
    default_packed_rails = True
    default_value_residual = False
    default_delta_lag_keys = False

    def __init__(
        self,
        vocab: int,
        dim: int,
        depth: int,
        n_heads: int,
        max_len: int,
        tie_embeddings: bool = True,
        scaled_init: bool = False,
        window: int = 24,
        chunk_size: int = 32,
        hidden_dim: int | None = None,
        use_lattice_reversible: bool = True,
        alpha: float = 1.0,
        conjunctive_keys: bool = True,
        packed_rails: bool | None = None,
        value_residual: bool | None = None,
        delta_lag_keys: bool | None = None,
        suffix_orders: int | None = None,
        delta_solver: str = "triangular",
        n_protected_heads: int = 1,
        # Multimodal & Semantic Evidence options
        enable_vision: bool = True,
        img_channels: int = 3,
        patch_size: int = 4,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        n_summary_tokens: int = 16,
        enable_semantic_head: bool = True,
        semantic_k_reads: int = 4,
        semantic_d_mem: int = 64,
        semantic_page_size: int = 16,
        semantic_open_pages: int = 4,
        semantic_mode: str = "dense",
    ):
        super().__init__()
        if vocab <= 0 or vocab > MAX_VOCAB:
            raise ValueError(f"vocab {vocab} must lie in [1, {MAX_VOCAB}]")
        if max_len >= MAX_SEQ_LEN:
            raise ValueError(f"max_len {max_len} exceeds 20-bit limit {MAX_SEQ_LEN}")
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}")

        self.vocab = int(vocab)
        self.dim = int(dim)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.max_len = int(max_len)
        self.window = int(window)
        self.alpha = float(alpha)
        self.tie_embeddings = bool(tie_embeddings)
        self.use_lattice_reversible = bool(use_lattice_reversible)
        self.packed_rails = self.default_packed_rails if packed_rails is None else bool(packed_rails)
        self.value_residual = self.default_value_residual if value_residual is None else bool(value_residual)
        self.delta_lag_keys = self.default_delta_lag_keys if delta_lag_keys is None else bool(delta_lag_keys)
        self.suffix_orders = self.default_suffix_orders if suffix_orders is None else int(suffix_orders)
        self.n_protected_heads = int(n_protected_heads)
        self.semantic_mode = str(semantic_mode)
        self.last_reversible_stats: dict = {}
        self._reversible_fallback_accum: list[int] = [0]
        target_sigma = 0.25 if scaled_init else 0.065

        self.emb = nn.Embedding(vocab, dim)
        self.vision_stem = (
            BidirectionalVisionStemV66(
                in_channels=img_channels,
                patch_size=patch_size,
                vis_dim=vis_dim,
                vis_depth=vis_depth,
                vis_heads=vis_heads,
                rail_dim=dim,
                fine_dim=vis_dim,
                n_summary=n_summary_tokens,
                rail_rms_scale=dim ** -0.5 if scaled_init else 0.02,
            )
            if enable_vision
            else None
        )

        self.blocks = nn.ModuleList(
            BlockV66(
                dim,
                n_heads,
                max_len,
                self.window,
                self.proj_mode,
                self.pointer,
                chunk_size,
                hidden_dim or 3 * dim,
                delta_solver=delta_solver,
                target_sigma=target_sigma,
                value_residual=self.value_residual,
                conjunctive_keys=conjunctive_keys,
                delta_lag_keys=self.delta_lag_keys,
                n_protected_heads=self.n_protected_heads,
            )
            for _ in range(depth)
        )
        self.norm_f = md.RMSNorm(dim)
        self.semantic_head = (
            SemanticEvidenceHeadV66(
                rail_dim=dim,
                fine_dim=vis_dim,
                k_reads=semantic_k_reads,
                d_mem=semantic_d_mem,
                page_size=semantic_page_size,
                open_pages=semantic_open_pages,
            )
            if enable_semantic_head
            else None
        )
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight
        self.terminal_readout = (
            DeepTerminalCopyReadoutV66(dim, bias_offset=3.0, gamma_init=0.1)
            if self.pointer
            else None
        )

        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=dim ** -0.5 if scaled_init else 0.02)
            if not tie_embeddings:
                nn.init.normal_(self.head.weight, std=dim ** -0.5 if scaled_init else 0.02)
            for block in self.blocks:
                mix, ffn = block.mixer, block.ffn
                for p in (mix.wqkv, mix.wo, ffn.gate_up, ffn.down):
                    gain = 1.0 if scaled_init else 0.02 * math.sqrt(p.in_features)
                    if scaled_init and p in (mix.wo, ffn.down):
                        gain /= math.sqrt(2 * depth)
                    if isinstance(p, v62.ClosMonarchLinear):
                        p.reset_balanced(gain=gain)
                    else:
                        nn.init.normal_(p.weight, std=gain / math.sqrt(p.in_features))

    def optimizer_param_groups(
        self, base_lr: float, base_wd: float, use_mup: bool = True, use_polar: bool = True
    ) -> list[dict]:
        """Return muP + exact k-factor WD parameter groups tagging Clos-3 legs for Polar."""
        return opt66.build_v66_param_groups(
            self,
            base_lr=base_lr,
            base_wd=base_wd,
            use_mup=use_mup,
            use_polar=use_polar,
            no_decay_modules=(md.RMSNorm, v63.PerHeadRMSNorm),
        )

    def reset_reversible_counters(self) -> None:
        self._reversible_fallback_accum = [0]
        self.last_reversible_stats = {}

    def get_reversible_fallbacks(self) -> int:
        return int(self._reversible_fallback_accum[0])

    def _compute_v0(self, x0: torch.Tensor) -> torch.Tensor | None:
        """Compute value-residual anchor directly from continuous `x0` (DECOUPLED from `emb(ids)`!)."""
        if not self.value_residual:
            return None
        x_in = self.blocks[0].norm1(v62._STE.apply(_quantize_q30_checked(x0), x0, None))
        _, _, v0 = self.blocks[0].mixer.wqkv(x_in).chunk(3, dim=-1)
        return v0

    def prepare_text_and_image(
        self,
        prefix_ids: torch.Tensor | None,
        images: torch.Tensor,
        suffix_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, MultimodalBatchMeta]:
        """Prepare a `[prefix_text | image_summaries | suffix_text]` batch cleanly.

        Every image in the batch forms ONE completed bidirectional event (`event = n_pre`)
        whose compressed summary tokens enter the 1D causal rails AND whose fine 2D patches
        enter external `FineEvidenceMemory` at the EXACT same `(doc=0, event=n_pre)`.
        """
        if self.vision_stem is None:
            raise RuntimeError("enable_vision=False; cannot encode images")
        b = images.size(0)
        device = images.device
        summaries, fine_feats, pos_yx = self.vision_stem(images)  # [B, S, D], [B, P, D_f], [B, P, 2]
        s_len = summaries.size(1)
        p_len = fine_feats.size(1)

        parts_x, parts_id, parts_lex, parts_mod, parts_ev, parts_sp = [], [], [], [], [], []
        cur_ev = 0
        if prefix_ids is not None and prefix_ids.size(1) > 0:
            n_pre = prefix_ids.size(1)
            parts_x.append(self.emb(prefix_ids))
            parts_id.append(prefix_ids.to(torch.int64))
            parts_lex.append(torch.ones((b, n_pre), dtype=torch.bool, device=device))
            parts_mod.append(torch.full((b, n_pre), MODALITY_TEXT, dtype=torch.int64, device=device))
            ev_pre = torch.arange(n_pre, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n_pre)
            parts_ev.append(ev_pre)
            parts_sp.append(ev_pre)
            cur_ev = n_pre

        # Completed image event at timestamp `cur_ev`
        img_ev = cur_ev
        parts_x.append(summaries)
        parts_id.append(torch.zeros((b, s_len), dtype=torch.int64, device=device))
        parts_lex.append(torch.zeros((b, s_len), dtype=torch.bool, device=device))
        parts_mod.append(torch.full((b, s_len), MODALITY_IMAGE, dtype=torch.int64, device=device))
        parts_ev.append(torch.full((b, s_len), img_ev, dtype=torch.int64, device=device))
        parts_sp.append(torch.full((b, s_len), img_ev, dtype=torch.int64, device=device))
        cur_ev += 1

        if suffix_ids.size(1) > 0:
            n_suf = suffix_ids.size(1)
            parts_x.append(self.emb(suffix_ids))
            parts_id.append(suffix_ids.to(torch.int64))
            parts_lex.append(torch.ones((b, n_suf), dtype=torch.bool, device=device))
            parts_mod.append(torch.full((b, n_suf), MODALITY_TEXT, dtype=torch.int64, device=device))
            ev_suf = (
                torch.arange(cur_ev, cur_ev + n_suf, dtype=torch.int64, device=device)
                .unsqueeze(0)
                .expand(b, n_suf)
            )
            parts_ev.append(ev_suf)
            parts_sp.append(ev_suf)

        x0 = torch.cat(parts_x, dim=1)
        lex_id = torch.cat(parts_id, dim=1)
        is_lex = torch.cat(parts_lex, dim=1)
        modality = torch.cat(parts_mod, dim=1)
        doc_id = torch.zeros_like(lex_id)
        event_id = torch.cat(parts_ev, dim=1)
        span_id = torch.cat(parts_sp, dim=1)

        route = (
            typed_suffix_backoff_plan(lex_id, is_lex, doc_id, max_order=self.suffix_orders, validate_ids=False)
            if self.pointer
            else None
        )
        fm_doc = torch.zeros((b, p_len), dtype=torch.int64, device=device)
        fm_ev = torch.full((b, p_len), img_ev, dtype=torch.int64, device=device)
        fm_mod = torch.full((b, p_len), MODALITY_IMAGE, dtype=torch.int64, device=device)
        fm_val = torch.ones((b, p_len), dtype=torch.bool, device=device)
        fm_digest = _tensor_fingerprint(fine_feats)
        fine_mem = FineEvidenceMemory(
            feats=fine_feats,
            doc_id=fm_doc,
            event_id=fm_ev,
            modality=fm_mod,
            valid=fm_val,
            pos_yx=pos_yx,
            _origin_feats_id=id(fine_feats),
            _origin_digest=fm_digest,
            _origin_provenance=(fm_doc.detach().clone(), fm_ev.detach().clone(), fm_mod.detach().clone()),
            _origin_seal=_compute_fine_mem_seal(fine_feats, pos_yx, fm_doc, fm_ev, fm_mod, fm_val),
            _origin_sealed=True,
        )
        meta_raw = MultimodalBatchMeta(
            lexical_id=lex_id,
            is_lex=is_lex,
            modality=modality,
            doc_id=doc_id,
            event_id=event_id,
            span_id=span_id,
            route=route,
            fine_mem=fine_mem,
        )
        validate_schedule_meta(meta_raw, max_order=self.suffix_orders, vocab=self.vocab, check_route=False)
        meta = _seal_meta(meta_raw, max_order=self.suffix_orders, vocab=self.vocab, route=route, route_verified=(route is not None))
        return x0, meta

    def _ensure_valid_meta(
        self,
        meta: MultimodalBatchMeta,
        expected_bn: tuple[int, int] | None = None,
        expected_device: torch.device | None = None,
        require_route: bool | None = None,
        exec_snapshot: tuple | None = None,
    ) -> MultimodalBatchMeta:
        """Validate/seal `meta` at EVERY public boundary (`states_from_prepared`, `advance`, `read`, `invert`).

        Immune to `dataclasses.replace`, NumPy alias mutations, split-execution schedule swaps,
        unchecked route sealing, fine-memory provenance retagging, rail/meta shape mismatch, and `inference_mode()`!
        """
        req_r = bool(self.pointer) if require_route is None else bool(require_route)
        if exec_snapshot is not None and not _snapshot_matches_meta(exec_snapshot, meta):
            raise ValueError(
                "State schedule metadata differs from the execution-time metadata bound to these rails"
            )
        if expected_bn is not None and meta.lexical_id.shape != expected_bn:
            raise ValueError(
                f"Activation shape {expected_bn} does not match meta shape {tuple(meta.lexical_id.shape)}"
            )
        if expected_device is not None and meta.lexical_id.device != expected_device:
            raise ValueError(
                f"Activation device {expected_device} does not match meta device {meta.lexical_id.device}"
            )
        if _is_meta_fast_verified(meta, self.suffix_orders, self.vocab, require_route=req_r):
            return meta
        # ALWAYS validate any supplied non-None route BEFORE sealing (closes R5-P1 & M2!)
        do_check_route = bool(req_r or (meta.route is not None))
        validate_schedule_meta(
            meta,
            max_order=self.suffix_orders,
            vocab=self.vocab,
            check_route=do_check_route,
        )
        route = meta.route
        route_ok = bool(route is not None and do_check_route)
        if req_r and route is None:
            route = typed_suffix_backoff_plan(
                meta.lexical_id, meta.is_lex, meta.doc_id, max_order=self.suffix_orders, validate_ids=False
            )
            route_ok = True
        return _seal_meta(meta, max_order=self.suffix_orders, vocab=self.vocab, route=route, route_verified=route_ok)

    def states_from_prepared(
        self,
        x0: torch.Tensor,
        meta: MultimodalBatchMeta,
        stop: int | None = None,
    ) -> ChordV66State:
        """Advance reversible Q30 rails from checked prepared `(x0, meta)`."""
        if x0.ndim != 3 or x0.size(2) != self.dim:
            raise ValueError(f"Expected x0 shape [B, N, {self.dim}], got {tuple(x0.shape)}")
        meta = self._ensure_valid_meta(
            meta, expected_bn=(x0.size(0), x0.size(1)), expected_device=x0.device, require_route=bool(self.pointer)
        )
        q = _quantize_q30_checked(x0)
        rail = v62._STE.apply(q, x0, None)
        snap = _capture_meta_snapshot(meta)
        anchor_fp = _tensor_fingerprint(x0)
        u0, v0_r, uq0, vq0 = rail, rail.clone(), q, q.clone()
        for t_b, role in ((u0, "u"), (v0_r, "v"), (uq0, "uq"), (vq0, "vq")):
            _bind_rail_exec_snapshot(t_b, snap, role=role, layer_pos=0, model_id=id(self), anchor_fp=anchor_fp)
        return self.advance(ChordV66State(u0, v0_r, uq0, vq0, x0, meta, _exec_snapshot=snap), stop=stop)

    def states(
        self,
        ids: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        stop: int | None = None,
    ) -> ChordV66State:
        """Drop-in pure-text wrapper matching `ChordV65.states(ids)`."""
        meta = make_pure_text_meta(
            ids, doc_id=doc_id, max_order=self.suffix_orders, compute_route=self.pointer, vocab=self.vocab
        )
        x0 = self.emb(ids)
        return self.states_from_prepared(x0, meta, stop=stop)

    def _validate_state_rails(
        self,
        u: torch.Tensor | None,
        v: torch.Tensor | None,
        uq: torch.Tensor,
        vq: torch.Tensor,
        x0: torch.Tensor | None = None,
        *,
        require_x0: bool = False,
    ) -> None:
        """Enforce exact shape, device & dtype contracts on ALL state rails + `x0` (closes R6-P7 & M2-R3!)."""
        if uq.ndim != 3 or uq.size(2) != self.dim:
            raise ValueError(f"Expected quantized rail uq shape [B, N, {self.dim}], got {tuple(uq.shape)}")
        if uq.dtype != torch.int64 or vq.dtype != torch.int64:
            raise ValueError(f"Quantized rails uq/vq must have dtype int64, got {uq.dtype} and {vq.dtype}")
        if vq.shape != uq.shape or vq.device != uq.device:
            raise ValueError(f"vq shape/device {(tuple(vq.shape), vq.device)} must match uq {(tuple(uq.shape), uq.device)}")
        if u is not None:
            if not u.is_floating_point():
                raise ValueError(f"Floating rail u must be floating-point, got {u.dtype}")
            if u.shape != uq.shape or u.device != uq.device:
                raise ValueError(f"u shape/device {(tuple(u.shape), u.device)} must match uq {(tuple(uq.shape), uq.device)}")
        if v is not None:
            if not v.is_floating_point():
                raise ValueError(f"Floating rail v must be floating-point, got {v.dtype}")
            if v.shape != uq.shape or v.device != uq.device:
                raise ValueError(f"v shape/device {(tuple(v.shape), v.device)} must match uq {(tuple(uq.shape), uq.device)}")
        if require_x0 and x0 is None:
            raise ValueError("Value-residual execution requires non-None prepared anchor x0")
        if x0 is not None:
            if not x0.is_floating_point():
                raise ValueError(f"Anchor x0 must be floating-point, got {x0.dtype}")
            if x0.shape != uq.shape or x0.device != uq.device:
                raise ValueError(
                    f"Anchor x0 shape/device {(tuple(x0.shape), x0.device)} must match rail {(tuple(uq.shape), uq.device)} (no broadcasting)"
                )

    def advance(
        self,
        state: ChordV66State,
        start: int = 0,
        stop: int | None = None,
        *,
        allow_unbound_rails: bool = False,
    ) -> ChordV66State:
        eff_start = int(start)
        eff_stop = len(self.blocks) if stop is None else int(stop)
        if not (0 <= eff_start <= eff_stop <= len(self.blocks)):
            raise ValueError(
                f"Invalid block range [start={eff_start}, stop={eff_stop}] for depth={len(self.blocks)}"
            )
        blocks = self.blocks if eff_start == 0 and stop is None else self.blocks[eff_start:eff_stop]
        u, v, uq, vq, x0, meta = state
        self._validate_state_rails(u, v, uq, vq, x0, require_x0=bool(self.value_residual and blocks))
        exec_snap, cur_layer_pos, anchor_fp = _resolve_rail_exec_snapshot(
            (u, v, uq, vq),
            ("u", "v", "uq", "vq"),
            getattr(state, "_exec_snapshot", None),
            meta,
            model_id=id(self),
            expected_layer_pos=(eff_start if blocks else None),
            x0=x0,
            allow_unbound=allow_unbound_rails,
        )
        # Always require/verify route whenever self.pointer is enabled, even for empty slices (closes R5-P1!)
        meta = self._ensure_valid_meta(
            meta,
            expected_bn=(u.size(0), u.size(1)),
            expected_device=u.device,
            require_route=bool(self.pointer),
            exec_snapshot=exec_snap,
        )
        if self.pointer and meta.route is None:
            raise ValueError("Pointer-enabled advance() requires non-None meta.route")
        out_snap = exec_snap if exec_snap is not None else _capture_meta_snapshot(meta)
        out_anchor_fp = anchor_fp if anchor_fp is not None else _tensor_fingerprint(x0)
        if not blocks:
            # Never rebind existing tensors on empty advance (closes R7-P2!)
            return ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=out_snap)
        v0 = self._compute_v0(x0) if self.value_residual else None
        u_in, v_in, uq_in, vq_in = u, v, uq, vq

        use_rev = (
            self.use_lattice_reversible
            and torch.is_grad_enabled()
            and (not _blocks_have_forward_hooks(blocks))
            and (not _blocks_have_nonleaf_diff(blocks))
            and (not _blocks_have_tensor_grad_hooks(blocks))
        )
        if use_rev:
            stats = {}
            self.last_reversible_stats = stats
            # Deduplicate shared block parameters & differentiable buffers (closes V4 H6 & R8-P5!)
            bparams = list(
                dict.fromkeys(
                    t for blk in blocks for t in (*blk.parameters(), *blk.buffers()) if t.requires_grad
                )
            )
            u, v, uq, vq = _LatticeReversibleSeqShearV66.apply(
                u, v, uq, vq, meta, v0, blocks, eff_start, self.alpha, self.packed_rails,
                stats, self._reversible_fallback_accum, *bparams,
            )
        else:
            for offset, block in enumerate(blocks):
                idx = eff_start + offset
                if idx % 2 == 0:
                    df = block.f(v, meta, self.alpha, v0=v0)
                    qf = _quantize_q30_checked(df)
                    mid_q = _checked_i64_add(vq, qf)
                    t = v62._STE.apply(mid_q, v, df)
                    dg = block.g(t, self.alpha)
                    qg = _quantize_q30_checked(dg)
                    dq = _checked_i64_add(qf, qg)
                    uq = _checked_i64_add(uq, dq)
                    u = v62._STE.apply(uq, u, df.float() + dg.float())
                else:
                    df = block.f(u, meta, self.alpha, v0=v0)
                    qf = _quantize_q30_checked(df)
                    mid_q = _checked_i64_add(uq, qf)
                    t = v62._STE.apply(mid_q, u, df)
                    dg = block.g(t, self.alpha)
                    qg = _quantize_q30_checked(dg)
                    dq = _checked_i64_add(qf, qg)
                    vq = _checked_i64_add(vq, dq)
                    v = v62._STE.apply(vq, v, df.float() + dg.float())
        # Allocate independent storage for any unchanged rail (e.g. single-layer split) so earlier states stay valid (closes M1-R5!)
        if u is u_in:
            u = u.clone()
        if v is v_in:
            v = v.clone()
        if uq is uq_in:
            uq = uq.clone()
        if vq is vq_in:
            vq = vq.clone()
        out_layer_pos = eff_start + len(blocks)
        for t_b, role in ((u, "u"), (v, "v"), (uq, "uq"), (vq, "vq")):
            _bind_rail_exec_snapshot(
                t_b, out_snap, role=role, layer_pos=out_layer_pos, model_id=id(self), anchor_fp=out_anchor_fp
            )
        return ChordV66State(u, v, uq, vq, x0, meta, _exec_snapshot=out_snap)

    @torch.no_grad()
    def invert(
        self,
        uq: torch.Tensor,
        vq: torch.Tensor,
        meta: MultimodalBatchMeta,
        x0: torch.Tensor | None = None,
        start: int = 0,
        stop: int | None = None,
        *,
        allow_unbound_rails: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact modular inverse decoupled from `self.emb(ids)` (Lean `v66_end_to_end_causal_and_reversible`).

        Note: exact bit-for-bit inversion requires the SAME arithmetic / autocast context
        (e.g. FP32 vs FP16 autocast and same eval/train flags) used during the forward `advance()`.
        """
        eff_start = int(start)
        eff_stop = len(self.blocks) if stop is None else int(stop)
        if not (0 <= eff_start <= eff_stop <= len(self.blocks)):
            raise ValueError(
                f"Invalid block range [start={eff_start}, stop={eff_stop}] for depth={len(self.blocks)}"
            )
        blocks = self.blocks[eff_start:eff_stop]
        self._validate_state_rails(None, None, uq, vq, x0, require_x0=bool(self.value_residual and blocks))
        exec_snap, cur_layer_pos, anchor_fp = _resolve_rail_exec_snapshot(
            (uq, vq),
            ("uq", "vq"),
            None,
            meta,
            model_id=id(self),
            expected_layer_pos=(eff_start + len(blocks) if blocks else None),
            x0=x0,
            allow_unbound=allow_unbound_rails,
        )
        meta = self._ensure_valid_meta(
            meta,
            expected_bn=(uq.size(0), uq.size(1)),
            expected_device=uq.device,
            require_route=bool(self.pointer),
            exec_snapshot=exec_snap,
        )
        if self.pointer and meta.route is None:
            raise ValueError("Pointer-enabled invert() requires meta.route")
        v0 = self._compute_v0(x0) if (self.value_residual and blocks) else None
        uq_in, vq_in = uq, vq

        for offset in range(len(blocks) - 1, -1, -1):
            block = blocks[offset]
            idx = eff_start + offset
            if idx % 2 == 0:
                df = block.f(v62.dequantize(vq), meta, self.alpha, v0=v0)
                qf = _quantize_q30_checked(df)
                dg = block.g(v62.dequantize(_checked_i64_add(vq, qf)), self.alpha)
                dq = _checked_i64_add(qf, _quantize_q30_checked(dg))
                uq = _checked_i64_sub(uq, dq)
            else:
                df = block.f(v62.dequantize(uq), meta, self.alpha, v0=v0)
                qf = _quantize_q30_checked(df)
                dg = block.g(v62.dequantize(_checked_i64_add(uq, qf)), self.alpha)
                dq = _checked_i64_add(qf, _quantize_q30_checked(dg))
                vq = _checked_i64_sub(vq, dq)
        # Preserve execution provenance & independent storage on unchanged rails (closes R6-P2, M1-R4, M1-R5!)
        out_snap = exec_snap if exec_snap is not None else _capture_meta_snapshot(meta)
        out_layer_pos = eff_start if blocks else (cur_layer_pos if cur_layer_pos is not None else eff_start)
        out_anchor_fp = anchor_fp if anchor_fp is not None else (
            _tensor_fingerprint(x0) if x0 is not None else (tuple(uq.shape), torch.float32, b"")
        )
        uq_out = uq.clone() if (not blocks or uq is uq_in) else uq
        vq_out = vq.clone() if (not blocks or vq is vq_in) else vq
        _bind_rail_exec_snapshot(uq_out, out_snap, role="uq", layer_pos=out_layer_pos, model_id=id(self), anchor_fp=out_anchor_fp)
        _bind_rail_exec_snapshot(vq_out, out_snap, role="vq", layer_pos=out_layer_pos, model_id=id(self), anchor_fp=out_anchor_fp)
        return uq_out, vq_out

    def read(
        self,
        state: ChordV66State,
        positions=None,
        semantic_mode: str | None = None,
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        allow_unbound_rails: bool = False,
    ):
        """External terminal readout: SemanticEvidenceHeadV66 + vocab head + DeepTerminalCopyReadoutV66."""
        self._validate_state_rails(state.u, state.v, state.uq, state.vq, state.x0, require_x0=False)
        if self.terminal_readout is not None and state.meta.route is None:
            raise ValueError("Terminal copy readout enabled: state.meta.route cannot be stripped before read()")
        exec_snap, _, _ = _resolve_rail_exec_snapshot(
            (state.u, state.v, state.uq, state.vq),
            ("u", "v", "uq", "vq"),
            getattr(state, "_exec_snapshot", None),
            state.meta,
            model_id=id(self),
            expected_layer_pos=None,
            x0=state.x0,
            allow_unbound=allow_unbound_rails,
        )
        meta = self._ensure_valid_meta(
            state.meta,
            expected_bn=(state.u.size(0), state.u.size(1)),
            expected_device=state.u.device,
            require_route=bool(self.terminal_readout is not None),
            exec_snapshot=exec_snap,
        )
        # Isolate nonfinite rail rows BEFORE norm_f & terminal_readout so 0*NaN never poisons
        # norm_f, blocks, semantic_head, head, or terminal_readout grads (closes R7-P5!)
        rail_avg = (state.u + state.v) * 0.5
        rail_bad = ~torch.isfinite(rail_avg).all(dim=-1)  # [B, N]
        has_rail_bad = bool(rail_bad.any().item())
        rail_avg_clean = (
            torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
            if has_rail_bad
            else rail_avg
        )
        h_full = self.norm_f(rail_avg_clean)
        aux = None
        if self.semantic_head is not None:
            smode = self.semantic_mode if semantic_mode is None else str(semantic_mode)
            h_fused, aux = self.semantic_head(
                h_full,
                meta,
                positions=positions,
                mode=smode,
                return_aux=return_aux,
                page_size=page_size,
                open_pages=open_pages,
                rail_nonfin=(rail_bad if has_rail_bad else None),
            )
        else:
            h_fused = _select_v66(h_full, positions)

        # Isolate nonfinite rows BEFORE self.head & terminal_readout so 0*NaN never poisons head/emb grads (closes R7-P5!)
        h_bad = ~torch.isfinite(h_fused).all(dim=-1)
        if has_rail_bad:
            h_bad = h_bad | _select_v66(rail_bad, positions)
        has_h_bad = bool(h_bad.any().item())
        h_head_in = torch.where(h_bad.unsqueeze(-1), torch.zeros_like(h_fused), h_fused) if has_h_bad else h_fused
        logits = self.head(h_head_in)

        if self.terminal_readout is not None and meta.route is not None:
            logits = self.terminal_readout(logits, h_full, meta, positions=positions)
        if has_h_bad:
            logits = torch.where(h_bad.unsqueeze(-1), torch.full_like(logits, float("nan")), logits)
        return (logits, aux) if return_aux else logits

    def forward(
        self,
        ids: torch.Tensor,
        positions=None,
        doc_id: torch.Tensor | None = None,
        semantic_mode: str | None = None,
        return_aux: bool = False,
    ):
        """Pure-text drop-in forward pass."""
        return self.read(
            self.states(ids, doc_id=doc_id),
            positions=positions,
            semantic_mode=semantic_mode,
            return_aux=return_aux,
        )

    def forward_multimodal(
        self,
        prefix_ids: torch.Tensor | None,
        images: torch.Tensor,
        suffix_ids: torch.Tensor,
        positions=None,
        semantic_mode: str | None = None,
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
    ):
        """End-to-end multimodal forward pass: `[prefix_ids | image | suffix_ids]`."""
        x0, meta = self.prepare_text_and_image(prefix_ids, images, suffix_ids)
        st = self.states_from_prepared(x0, meta)
        return self.read(
            st,
            positions=positions,
            semantic_mode=semantic_mode,
            return_aux=return_aux,
            page_size=page_size,
            open_pages=open_pages,
        )


# ---------------- 9. Comprehensive Astra-Mandatory Regression Self-Tests ----------------

def _self_test() -> dict:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {"device": str(device)}

    # 1. Pre-truncation typed planner vs Lean 11-position 4-ineligible-predecessor witness + multi-doc
    w_ids = torch.tensor([[5, 7, 5, 0, 5, 0, 5, 0, 5, 0, 5]], dtype=torch.int64, device=device)
    w_lex = torch.tensor([[True, True, True, False, True, False, True, False, True, False, True]], device=device)
    w_doc = torch.zeros_like(w_ids)
    r_gpu = typed_suffix_backoff_plan(w_ids, w_lex, w_doc, validate_ids=True)
    r_ref = typed_suffix_backoff_spec_ref(w_ids, w_lex, w_doc)
    assert torch.equal(r_gpu, r_ref), "Witness mismatch"
    s_gpu, m_gpu = v65.unpack_route(r_gpu)
    assert s_gpu[0, 10].tolist() == [1, -1] and m_gpu[0, 10].tolist() == [1, 0], (s_gpu[0, 10], m_gpu[0, 10])

    # Stress-test random mixed text+media+multi-doc sequences across N in {0,1,2,3,7,31,32,33,64,129}
    gen = torch.Generator().manual_seed(777)
    for n in (0, 1, 2, 3, 7, 31, 32, 33, 64, 129):
        ids_r = torch.randint(0, 8, (3, n), generator=gen).to(device)
        lex_r = (torch.rand((3, n), generator=gen) > 0.35).to(device)
        # Contiguous multi-document IDs
        doc_r = (torch.rand((3, n), generator=gen) < 0.08).to(torch.int64).cumsum(dim=1).to(device)
        for mo in (1, 2, 3):
            g_plan = typed_suffix_backoff_plan(ids_r, lex_r, doc_r, max_order=mo)
            ref_plan = typed_suffix_backoff_spec_ref(ids_r, lex_r, doc_r, max_order=mo)
            assert torch.equal(g_plan, ref_plan), f"Typed planner mismatch at N={n}, mo={mo}"
    report["typed_planner_vs_spec"] = "PASS (witness + N in {0..129}, multi-doc, mo in {1,2,3})"

    # 2. Cross-document contextual pointer non-leakage (Astra P0-4 counterexample!)
    ptr = SuffixCopyPointerV66(16).to(device)
    cd_ids = torch.tensor([[9, 5, 7, 5]], dtype=torch.int64, device=device)
    cd_lex = torch.ones((1, 4), dtype=torch.bool, device=device)
    cd_doc = torch.tensor([[0, 1, 1, 1]], dtype=torch.int64, device=device)
    cd_route = typed_suffix_backoff_plan(cd_ids, cd_lex, cd_doc)
    cd_pos = torch.arange(4, device=device).unsqueeze(0)
    cd_meta = MultimodalBatchMeta(cd_ids, cd_lex, torch.zeros_like(cd_ids), cd_doc, cd_pos, cd_pos, cd_route)
    x_a = torch.randn(1, 4, 16, device=device)
    x_b = x_a.clone()
    x_b[0, 0] = x_b[0, 0] + 10.0  # Perturb ONLY document 0!
    assert torch.equal(ptr.weights(x_a, cd_meta)[:, 1:], ptr.weights(x_b, cd_meta)[:, 1:])
    report["cross_doc_pointer_isolation"] = "PASS (0.0 diff on doc 1 when doc 0 perturbed)"

    # 3. Frozen lexical clock invariance over 1,024 media positions
    k_1024 = torch.full((1, 1030), torch.sigmoid(torch.tensor(4.5)).item(), device=device)
    lex_1024 = torch.zeros((1, 1030), dtype=torch.bool, device=device)
    lex_1024[0, :3] = True
    lex_1024[0, 1028:] = True
    doc_1024 = torch.zeros((1, 1030), dtype=torch.int64, device=device)
    slots_1024 = torch.full((1, 1030, 2), -1, dtype=torch.int64, device=device)
    slots_1024[0, 1028, 0] = 2
    ew_frozen = frozen_segmented_erase_weights(k_1024, slots_1024, lex_1024, doc_1024)
    expected_single = torch.sigmoid(torch.tensor(4.5)).item()
    assert abs(float(ew_frozen[0, 1028, 0].item()) - expected_single) < 1e-5
    report["frozen_media_clock_1024"] = round(float(ew_frozen[0, 1028, 0].item()), 6)

    # 4. Protected Delta exact identity hold over 1,024 media tokens AND pre-read doc reset
    mix = MixerV66(64, 4, 1100, window=16, proj_mode="clos3", pointer=False, chunk_size=32, n_protected_heads=1).to(device)
    # Verify pre-read doc reset at internal chunk boundary (t = 17 inside chunk 0..31!)
    doc_2 = torch.zeros((1, 40), dtype=torch.int64, device=device)
    doc_2[0, 17:] = 1
    ids_2 = torch.randint(0, 32, (1, 40), device=device)
    meta_2 = make_pure_text_meta(ids_2, doc_id=doc_2, compute_route=False)
    x1 = torch.randn(1, 40, 64, device=device)
    x2 = x1.clone()
    x2[0, :17] = torch.randn(17, 64, device=device) * 5.0  # Completely replace doc 0!
    y1 = mix(x1, meta_2)
    y2 = mix(x2, meta_2)
    doc_leak_max = float((y1[0, 17:] - y2[0, 17:]).abs().max().item())
    assert doc_leak_max < 1e-6, f"Cross-doc leak inside chunk! max_diff={doc_leak_max}"
    report["delta_window_conv_cross_doc_leak_max"] = doc_leak_max

    # 5. End-to-end multimodal model: bit-exact [0, 0] Q30 invert + split-stack + future noninterference
    model = ChordV66(
        vocab=128, dim=64, depth=4, n_heads=4, max_len=256,
        window=16, chunk_size=16, n_protected_heads=1,
        enable_vision=True, img_channels=3, patch_size=4, vis_dim=64, vis_depth=1, vis_heads=4,
        n_summary_tokens=8, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=32,
        semantic_page_size=8, semantic_open_pages=2,
    ).to(device)
    pre_ids = torch.randint(0, 128, (2, 10), device=device)
    imgs = torch.randn(2, 3, 16, 16, device=device)  # 4x4=16 fine patches + 8 summary tokens
    suf_ids = torch.randint(0, 128, (2, 14), device=device)
    x0, meta = model.prepare_text_and_image(pre_ids, imgs, suf_ids)
    validate_schedule_meta(meta)
    # Check Q30 rail headroom of image summary tokens
    img_max_abs = float(x0[:, 10:18].abs().max().item())
    assert img_max_abs < 2.0, f"Image summary max abs {img_max_abs} too large for Q30!"

    # Reversible forward + backward + exact 0-bit-flip invert (FP32 lossless widening + FP16 0-fallback packed!)
    model.reset_reversible_counters()
    st = model.states_from_prepared(x0, meta)
    logits_dense = model.read(st, semantic_mode="dense")
    logits_dense.pow(2).mean().backward()
    fp32_fallbacks = model.get_reversible_fallbacks()
    with torch.no_grad():
        uq0 = v65.quantize_checked(x0)
        uq_rec, vq_rec = model.invert(st.uq, st.vq, meta, x0=x0)
        inv_err = [int((uq_rec - uq0).abs().max().item()), int((vq_rec - uq0).abs().max().item())]
        assert inv_err == [0, 0], inv_err
        # Split-stack test (0..2 then 2..4)
        st_half = model.states_from_prepared(x0.detach(), meta, stop=2)
        st_full = model.advance(st_half, start=2, stop=4)
        assert torch.equal(st_full.uq, st.uq) and torch.equal(st_full.vq, st.vq)
        uq_h, vq_h = model.invert(st_full.uq, st_full.vq, meta, x0=x0.detach(), start=2, stop=4)
        assert torch.equal(uq_h, st_half.uq) and torch.equal(vq_h, st_half.vq)

    # FP16 autocast check: MUST stay 100% packed (`0` fallbacks, `9 B/elem`) with `[0, 0]` invert!
    model.zero_grad(set_to_none=True)
    model.reset_reversible_counters()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
        x0_amp, meta_amp = model.prepare_text_and_image(pre_ids, imgs, suf_ids)
        st_amp = model.states_from_prepared(x0_amp, meta_amp)
        logits_amp = model.read(st_amp, semantic_mode="dense")
        logits_amp.pow(2).mean().backward()
    amp_fallbacks = model.get_reversible_fallbacks()
    assert amp_fallbacks == 0, model.last_reversible_stats
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
        uq0_amp = v65.quantize_checked(x0_amp)
        uq_ra, vq_ra = model.invert(st_amp.uq, st_amp.vq, meta_amp, x0=x0_amp)
        inv_err_amp = [
            int((uq_ra - uq0_amp).abs().max().item()),
            int((vq_ra - uq0_amp).abs().max().item()),
        ]
        assert inv_err_amp == [0, 0], inv_err_amp

    # Strict bitwise prefix causality under future suffix perturbation!
    with torch.no_grad():
        suf_pert = suf_ids.clone()
        suf_pert[:, 6:] = (suf_pert[:, 6:] + 13) % 128
        logits_a = model.forward_multimodal(pre_ids, imgs, suf_ids, semantic_mode="dense")
        logits_b = model.forward_multimodal(pre_ids, imgs, suf_pert, semantic_mode="dense")
        # Prefix positions 0..(10 + 8 + 6 - 1) = 0..23 must be BITWISE identical!
        pref_diff = float((logits_a[:, :24] - logits_b[:, :24]).abs().max().item())
        assert pref_diff == 0.0, f"Future leak! prefix_diff={pref_diff}"

    # 6. Certified Geometric Paging Error Certificate check (Lean `paged_euclidean_error_cert`!)
    with torch.no_grad():
        h_full = model.norm_f((st.u + st.v) * 0.5)
        k_mem, v_mem, m_doc, m_ev, m_val, _ = model.semantic_head._build_memory(h_full, meta)
        q_norm = F.normalize(
            model.semantic_head.wq(h_full).float().view(2, h_full.size(1), 4, 32), dim=-1, eps=1e-6
        )
        vis_mask = (
            m_val.unsqueeze(1)
            & (m_doc.unsqueeze(1) == meta.doc_id.unsqueeze(2))
            & (m_ev.unsqueeze(1) <= meta.event_id.unsqueeze(2))
        )
        y_dense, _ = model.semantic_head.retrieve_dense(q_norm, k_mem, v_mem, vis_mask)
        y_paged, cert = model.semantic_head.retrieve_paged(
            q_norm, k_mem, v_mem, vis_mask, page_size=8, open_pages=2
        )
        actual_l2 = (y_paged - y_dense).pow(2).sum(dim=-1).sqrt().permute(0, 2, 1)  # [B, K, Q]
        cert_l2 = cert["cert_l2_tensor"]
        # Every single (b, k, q) entry MUST satisfy actual_l2 <= cert_l2 + 1e-5!
        violation = float((actual_l2 - cert_l2).clamp_min(0.0).max().item())
        assert violation < 1e-5, f"Certificate violated by {violation}!"
        # Opening ALL pages must match dense to FP32 machine precision!
        y_paged_all, _ = model.semantic_head.retrieve_paged(
            q_norm, k_mem, v_mem, vis_mask, page_size=8, open_pages=64
        )
        all_open_diff = float((y_paged_all - y_dense).abs().max().item())
        assert all_open_diff < 1e-5, f"All-open paged != dense: {all_open_diff}"

    # 7. Astra R2 §4.5 bitwise FP32 cross-document retention isolation check (`A:9 | B:5 B:7 B:5`)
    doc_ab = torch.tensor([[0, 1, 1, 1]], dtype=torch.int64, device=device)
    lex_ab = torch.ones((1, 4), dtype=torch.bool, device=device)
    slots_ab = torch.tensor([[[-1, -1], [-1, -1], [-1, -1], [2, -1]]], dtype=torch.int64, device=device)
    keep_a_hi = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32, device=device)
    keep_a_lo = torch.tensor([[1e-6, 0.5, 0.5, 0.5]], dtype=torch.float32, device=device)
    ew_hi = frozen_segmented_erase_weights(keep_a_hi, slots_ab, lex_ab, doc_ab)
    ew_lo = frozen_segmented_erase_weights(keep_a_lo, slots_ab, lex_ab, doc_ab)
    cross_doc_fp32_diff = float((ew_hi[0, 3, 0] - ew_lo[0, 3, 0]).abs().item())
    assert cross_doc_fp32_diff == 0.0, f"Cross-doc FP32 retention leak: {cross_doc_fp32_diff}"

    # 8. Refreshed-summary gradient check on EXPLICITLY unopened pages (`open_pages=0`, Lean `refreshed_summary_deriv_value`)
    v_grad_test = v_mem.detach().clone().requires_grad_(True)
    y_paged_grad, _ = model.semantic_head.retrieve_paged(
        q_norm.detach(), k_mem.detach(), v_grad_test, vis_mask, page_size=8, open_pages=0
    )
    y_paged_grad.sum().backward()
    assert v_grad_test.grad is not None and float(v_grad_test.grad.abs().max().item()) > 0.0
    unopened_grad_norm = float(v_grad_test.grad[:, :8].abs().sum().item())
    assert unopened_grad_norm > 0.0, "Zero gradient into unopened pages!"

    # 9. Astra R3 §6.3 high-temperature (`log_tau=4`) loose-envelope paging certificate & all-open NaN regressions
    sh_ht = SemanticEvidenceHeadV66(
        rail_dim=64, fine_dim=64, k_reads=1, d_mem=64, init_tau=math.exp(4.0),
        init_null_logit=0.0, page_size=16, open_pages=4,
    ).to(device)
    inv_s2 = 1.0 / math.sqrt(2.0)
    q_ht = torch.zeros((1, 1, 1, 64), device=device)
    q_ht[0, 0, 0, 0] = inv_s2
    q_ht[0, 0, 0, 1] = inv_s2
    k_ht = torch.zeros((1, 80, 1, 64), device=device)
    v_ht = torch.zeros((1, 80, 1, 64), device=device)
    # 4 loose-envelope distractor pages (pages 0..3): true score = 0, box & ball upper bound h_c = tau ≈ 54.6!
    for pg in range(4):
        base = pg * 16
        k_ht[0, base:base + 8, 0, 0] = inv_s2
        k_ht[0, base:base + 8, 0, 1] = -inv_s2
        k_ht[0, base + 8:base + 16, 0, 0] = -inv_s2
        k_ht[0, base + 8:base + 16, 0, 1] = inv_s2
    # 5th page (page 4, UNOPENED since h_c = 1.0 << 54.6): 8 scores of +1, 8 scores of -1 with opposite payloads
    tau_ht = math.exp(4.0)
    c_ht = 1.0 / tau_ht
    s_ht = math.sqrt(1.0 - c_ht * c_ht)
    k_ht[0, 64:72, 0, 0] = c_ht * inv_s2
    k_ht[0, 64:72, 0, 1] = c_ht * inv_s2
    k_ht[0, 64:72, 0, 2] = s_ht
    v_ht[0, 64:72, 0, 0] = 1.0
    k_ht[0, 72:80, 0, 0] = -c_ht * inv_s2
    k_ht[0, 72:80, 0, 1] = -c_ht * inv_s2
    k_ht[0, 72:80, 0, 2] = s_ht
    v_ht[0, 72:80, 0, 0] = -1.0
    vis_ht = torch.ones((1, 1, 80), dtype=torch.bool, device=device)
    k_ht_req = k_ht.clone().requires_grad_(True)
    y_ht_dense, _ = sh_ht.retrieve_dense(q_ht, k_ht, v_ht, vis_ht)
    y_ht_paged, cert_ht = sh_ht.retrieve_paged(q_ht, k_ht_req, v_ht, vis_ht, page_size=16, open_pages=4)
    y_ht_paged.sum().backward()
    assert torch.isfinite(y_ht_paged).all() and torch.isfinite(k_ht_req.grad).all()
    actual_ht = float((y_ht_paged - y_ht_dense).pow(2).sum().sqrt().item())
    cert_ht_val = float(cert_ht["cert_l2_tensor"].item())
    assert actual_ht > 0.15, f"Expected unopened page 4 error > 0.15, got {actual_ht}"
    assert actual_ht <= cert_ht_val + 1e-5, f"High-temp cert violated: actual={actual_ht} > cert={cert_ht_val}"
    assert cert_ht_val > 1.0, f"High-temp cert suspiciously small: {cert_ht_val}"
    # All-open loose-geometry 64-member page MUST match dense without NaN
    k_ao = torch.zeros((1, 64, 1, 64), device=device)
    v_ao = torch.ones((1, 64, 1, 64), device=device)
    k_ao[0, :32, 0, 0] = inv_s2
    k_ao[0, :32, 0, 1] = -inv_s2
    k_ao[0, 32:, 0, 0] = -inv_s2
    k_ao[0, 32:, 0, 1] = inv_s2
    vis_ao = torch.ones((1, 1, 64), dtype=torch.bool, device=device)
    y_ao_d, _ = sh_ht.retrieve_dense(q_ht, k_ao, v_ao, vis_ao)
    y_ao_p, cert_ao = sh_ht.retrieve_paged(q_ht, k_ao, v_ao, vis_ao, page_size=64, open_pages=1)
    assert torch.isfinite(y_ao_p).all() and float((y_ao_p - y_ao_d).abs().max().item()) < 1e-5
    assert float(cert_ao["cert_l2_tensor"].item()) == 0.0

    # 10. Astra R3 §6.2 deterministic ascending-ID page tie-breaking & invisible-page invariance
    sh_tie = SemanticEvidenceHeadV66(
        rail_dim=4, fine_dim=4, k_reads=1, d_mem=2, init_tau=1.0, init_null_logit=0.0, page_size=2, open_pages=1
    ).to(device)
    q_tie = torch.tensor([[[[1.0, 0.0]]]], device=device)
    k_tie = torch.tensor([[[1.0, 0.0]], [[-1.0, 0.0]]] * 4, device=device).unsqueeze(0)  # [1, 8, 1, 2]
    v_tie = torch.zeros((1, 8, 1, 2), device=device)
    v_tie[0, 0, 0, 0] = 1.0  # Nonzero payload ONLY on page 0 member 0
    vis_tie4 = torch.ones((1, 1, 8), dtype=torch.bool, device=device)
    y_tie4, _ = sh_tie.retrieve_paged(q_tie, k_tie, v_tie, vis_tie4, page_size=2, open_pages=1)
    # Page 0 MUST be chosen (smallest ID among 4 identical h_c ties!)
    assert abs(float(y_tie4[0, 0, 0, 0].item()) - 0.20369832) < 1e-5, y_tie4
    # Appending 2 invisible pages MUST NOT change output!
    vis_tie2 = torch.ones((1, 1, 4), dtype=torch.bool, device=device)
    y_tie2, _ = sh_tie.retrieve_paged(q_tie, k_tie[:, :4], v_tie[:, :4], vis_tie2, page_size=2, open_pages=1)
    vis_tie2_pad = torch.tensor([[[True, True, True, True, False, False, False, False]]], device=device)
    y_tie2_pad, _ = sh_tie.retrieve_paged(q_tie, k_tie, v_tie, vis_tie2_pad, page_size=2, open_pages=1)
    assert float((y_tie2 - y_tie2_pad).abs().max().item()) == 0.0

    # 11. Astra R3 §5.3 stale-route attack rejection, §5.4 future-doc ShortConv invariance,
    #     §6.5 single-position & FP16 paged reads, and §7.2 stale replay after Polar step!
    stale_ids = torch.tensor([[5, 7, 5]], dtype=torch.int64, device=device)
    stale_meta_ok = make_pure_text_meta(stale_ids, doc_id=torch.zeros_like(stale_ids), vocab=128)
    stale_meta_bad = MultimodalBatchMeta(
        lexical_id=stale_meta_ok.lexical_id,
        is_lex=stale_meta_ok.is_lex,
        modality=stale_meta_ok.modality,
        doc_id=torch.tensor([[0, 0, 1]], dtype=torch.int64, device=device),
        event_id=stale_meta_ok.event_id,
        span_id=stale_meta_ok.span_id,
        route=stale_meta_ok.route,  # Stale single-doc route!
    )
    stale_rejected = False
    try:
        model.states_from_prepared(model.emb(stale_ids), stale_meta_bad)
    except ValueError:
        stale_rejected = True
    assert stale_rejected, "Stale cross-doc route was NOT rejected!"

    # §5.4 ShortConv future-doc-boundary exact invariance (`[1, 2^-25, -1, 2^-25, 0]`)
    sc_w = torch.ones((1, 1, 4), device=device)
    sc_x = torch.tensor([[[1.0], [2.0 ** -25], [-1.0], [2.0 ** -25], [0.0]]], device=device)
    sc_d0 = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int64, device=device)
    sc_d1 = torch.tensor([[0, 0, 0, 0, 1]], dtype=torch.int64, device=device)
    sc_y0 = _doc_masked_depthwise_conv4(sc_x, sc_w, None, sc_d0)
    sc_y1 = _doc_masked_depthwise_conv4(sc_x, sc_w, None, sc_d1)
    assert float((sc_y0[:, :4] - sc_y1[:, :4]).abs().max().item()) == 0.0

    # §6.5 Single-position & per-example semantic reads + FP16 autocast paged execution
    for sm in ("dense", "paged"):
        out_neg1 = model.read(st, positions=-1, semantic_mode=sm)
        assert out_neg1.shape == (2, 128), out_neg1.shape
        out_per = model.read(st, positions=torch.tensor([5, 9], device=device), semantic_mode=sm)
        assert out_per.shape == (2, 128), out_per.shape
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
        out_amp_paged = model.forward_multimodal(pre_ids, imgs, suf_ids, positions=-1, semantic_mode="paged")
        assert out_amp_paged.shape == (2, 128) and torch.isfinite(out_amp_paged).all()

    # §7.2 Stale reversible backward MUST raise RuntimeError after ChordClosPolarOptim.step()!
    opt_check = opt66.ChordClosPolarOptim(
        model.optimizer_param_groups(base_lr=1e-3, base_wd=0.01, use_mup=True, use_polar=True),
        lr=1e-3,
    )
    model.zero_grad(set_to_none=True)
    loss_a = model(pre_ids).pow(2).mean()
    loss_b = model(pre_ids).pow(2).mean()
    loss_a.backward()
    opt_check.step()
    stale_replay_rejected = False
    try:
        loss_b.backward()
    except RuntimeError:
        stale_replay_rejected = True
    assert stale_replay_rejected, "Stale reversible backward after Polar step was NOT rejected!"

    # 12. Q30 boundary packing test: -128 packed, max packed, +128 wide, cloned nonzero low-6 residue packed!
    q_m128 = torch.tensor([-(1 << 37)], dtype=torch.int64, device=device)
    q_maxp = torch.tensor([(1 << 37) - 1], dtype=torch.int64, device=device)
    q_p128 = torch.tensor([1 << 37], dtype=torch.int64, device=device)
    q_01 = v65.quantize_checked(torch.tensor([0.1], dtype=torch.float32, device=device))
    assert v65.checked_pack_initial_rails(q_m128, q_m128).packed is True
    assert v65.checked_pack_initial_rails(q_maxp, q_maxp).packed is True
    assert v65.checked_pack_initial_rails(q_p128, q_p128).packed is False
    assert v65.checked_pack_initial_rails(q_01, q_01).packed is True and int((q_01 & 63).item()) != 0

    # 13. Astra R4 Adversarial Regressions (ALL §4.1, §4.3, §4.4, §4.5, H6 checks!)
    from dataclasses import replace as _dc_replace

    # (a) dataclasses.replace(meta, doc_id=...) + NumPy alias mutation + split advance/read mutation
    r4_ids = torch.tensor([[5, 7, 5]], dtype=torch.int64, device=device)
    r4_meta = make_pure_text_meta(r4_ids, vocab=128)
    r4_rep = _dc_replace(r4_meta, doc_id=torch.tensor([[0, 0, 1]], dtype=torch.int64, device=device))
    rep_rejected = False
    try:
        model.states_from_prepared(model.emb(r4_ids), r4_rep)
    except ValueError:
        rep_rejected = True
    assert rep_rejected, "dataclasses.replace stale doc_id was NOT rejected!"

    if device.type == "cpu":
        r4_alias = make_pure_text_meta(r4_ids, vocab=128)
        r4_alias.doc_id.numpy()[0, 2] = 1
        alias_rejected = False
        try:
            model.states_from_prepared(model.emb(r4_ids), r4_alias)
        except ValueError:
            alias_rejected = True
        assert alias_rejected, "NumPy alias mutation was NOT rejected!"
    else:
        alias_rejected = True

    # (b) Split execution mutation before advance() & read() + fine_mem event retagging + sentinel 999
    r4_st = model.states(r4_ids, stop=1)
    r4_st.meta.doc_id[0, 2] = 1
    split_adv_rejected = False
    try:
        model.advance(r4_st, start=1)
    except ValueError:
        split_adv_rejected = True
    assert split_adv_rejected, "Mutated state entering advance() was NOT rejected!"
    split_read_rejected = False
    try:
        model.read(r4_st)
    except ValueError:
        split_read_rejected = True
    assert split_read_rejected, "Mutated state entering read() was NOT rejected!"

    # Fine-memory event retagging to text event 0 MUST be rejected!
    x0_rt, meta_rt = model.prepare_text_and_image(pre_ids, imgs, suf_ids)
    meta_rt_bad = _dc_replace(
        meta_rt,
        fine_mem=_dc_replace(meta_rt.fine_mem, event_id=torch.zeros_like(meta_rt.fine_mem.event_id)),
    )
    fine_retag_rejected = False
    try:
        model.states_from_prepared(x0_rt, meta_rt_bad)
    except ValueError:
        fine_retag_rejected = True
    assert fine_retag_rejected, "Fine-memory event retagging was NOT rejected!"

    # Non-lex sentinel 999 with vocab=128 MUST be rejected!
    bad_sent_lex = meta_rt.lexical_id.clone()
    bad_sent_lex[~meta_rt.is_lex] = 999
    meta_sent_bad = _dc_replace(meta_rt, lexical_id=bad_sent_lex)
    sentinel_rejected = False
    try:
        model.states_from_prepared(x0_rt, meta_sent_bad)
    except ValueError:
        sentinel_rejected = True
    assert sentinel_rejected, "Out-of-vocab non-lex sentinel 999 was NOT rejected!"

    # (c) torch.inference_mode() full multimodal forward MUST pass (zero _version access!)
    with torch.inference_mode():
        inf_logits = model.forward_multimodal(pre_ids, imgs, suf_ids, positions=-1, semantic_mode="paged")
        assert inf_logits.shape == (2, 128) and torch.isfinite(inf_logits).all()

    # (d) Astra R4 §4.3 exact d=64 x/y.flip(0) invisible-padding tie test -> 0.0 bitwise diff!
    a_val = 0.14990442991256714
    b_val = 0.09369450807571411
    kx = torch.tensor([a_val] * 32 + [b_val] * 32, dtype=torch.float32, device=device)
    ky = kx.flip(0)
    q_uni = torch.full((1, 1, 1, 64), 0.125, dtype=torch.float32, device=device)
    sh_r4 = SemanticEvidenceHeadV66(
        rail_dim=64, fine_dim=64, k_reads=1, d_mem=64, page_size=2, open_pages=1, init_tau=math.exp(4.0)
    ).to(device).eval()
    k_2p = torch.stack([kx, -kx, ky, -ky], dim=0).view(1, 4, 1, 64)
    v_2p = torch.zeros_like(k_2p)
    v_2p[0, 0, 0, :] = 0.99
    vis_2p = torch.ones((1, 1, 4), dtype=torch.bool, device=device)
    y_2p, _ = sh_r4.retrieve_paged(q_uni, k_2p, v_2p, vis_2p, page_size=2, open_pages=1)
    k_8p = torch.cat([k_2p, torch.zeros((1, 12, 1, 64), device=device)], dim=1)
    v_8p = torch.cat([v_2p, torch.zeros((1, 12, 1, 64), device=device)], dim=1)
    vis_8p = torch.cat([vis_2p, torch.zeros((1, 1, 12), dtype=torch.bool, device=device)], dim=2)
    y_8p, _ = sh_r4.retrieve_paged(q_uni, k_8p, v_8p, vis_8p, page_size=2, open_pages=1)
    r4_pad_diff = float((y_2p - y_8p).abs().max().item())
    assert r4_pad_diff == 0.0, f"Invisible padding changed paged output: {r4_pad_diff}"

    # (e) Astra R4 §4.4 exact log_tau=4 opposite +0.99/-0.99 FP32-safe certificate bound!
    k_opp = torch.stack([kx, ky], dim=0).view(1, 2, 1, 64)
    v_opp = torch.stack([torch.full((64,), 0.99, device=device), torch.full((64,), -0.99, device=device)], dim=0).view(1, 2, 1, 64)
    vis_opp = torch.ones((1, 1, 2), dtype=torch.bool, device=device)
    yp_opp, c_opp = sh_r4.retrieve_paged(q_uni, k_opp, v_opp, vis_opp, page_size=2, open_pages=1)
    yd_opp, _ = sh_r4.retrieve_dense(q_uni, k_opp, v_opp, vis_opp)
    err_vs_real = float(yp_opp.norm(dim=-1).item())
    err_vs_dense = float((yp_opp - yd_opp).norm(dim=-1).item())
    cert_safe_opp = float(c_opp["cert_l2_fp32_safe_tensor"].item())
    assert err_vs_real <= cert_safe_opp and err_vs_dense <= cert_safe_opp, (
        err_vs_real, err_vs_dense, cert_safe_opp
    )

    # (f) Anomaly-mode zero-radius / zero-query NaN-free backward + invisible NaN payload isolation!
    sh_grad = SemanticEvidenceHeadV66(rail_dim=16, fine_dim=16, k_reads=1, d_mem=8, page_size=2, open_pages=1).to(device)
    with torch.autograd.set_detect_anomaly(True):
        q_zero = torch.zeros((1, 1, 1, 8), device=device, requires_grad=True)
        k_dup = torch.ones((1, 3, 1, 8), device=device, requires_grad=True)  # 1 identical full page + 1 singleton partial!
        v_dup = torch.ones((1, 3, 1, 8), device=device, requires_grad=True)
        vis_dup = torch.ones((1, 1, 3), dtype=torch.bool, device=device)
        y_dup, _ = sh_grad.retrieve_paged(q_zero, k_dup, v_dup, vis_dup, page_size=2, open_pages=0)
        y_dup.sum().backward()
        assert torch.isfinite(q_zero.grad).all() and torch.isfinite(k_dup.grad).all() and torch.isfinite(v_dup.grad).all()

    # Invisible NaN payloads MUST NOT contaminate dense OR paged retrieval!
    v_nan = torch.ones((1, 4, 1, 8), device=device)
    v_nan[0, 2:, :, :] = float("nan")
    k_nan = torch.ones((1, 4, 1, 8), device=device)
    k_nan[0, 2:, :, :] = float("nan")
    vis_nan = torch.tensor([[[True, True, False, False]]], device=device)
    qd_ok = torch.ones((1, 1, 1, 8), device=device) / math.sqrt(8.0)
    yd_nan, _ = sh_grad.retrieve_dense(qd_ok, k_nan, v_nan, vis_nan)
    yp_nan, _ = sh_grad.retrieve_paged(qd_ok, k_nan, v_nan, vis_nan, page_size=2, open_pages=1)
    assert torch.isfinite(yd_nan).all() and torch.isfinite(yp_nan).all()

    # Direct FP16 h_full into float-weight SemanticEvidenceHeadV66
    h_fp16_in = torch.randn((2, 6, 64), dtype=torch.float16, device=device)
    meta_fp16 = make_pure_text_meta(torch.randint(0, 128, (2, 6), device=device), compute_route=False, vocab=128)
    out_h16, _ = model.semantic_head(h_fp16_in, meta_fp16, mode="paged")
    assert out_h16.shape == h_fp16_in.shape and torch.isfinite(out_h16).all()

    # 14. Astra R5 regression battery (R5-P1..P6, H2-R2, R5-L2):
    # (a) R5-P1: empty advance MUST reject tampered route instead of sealing it!
    s_p1 = model.states(torch.tensor([[5, 7, 8]], device=device), stop=0)
    s_p1.meta.route[0, 2, 0] = (1 << PACK_BITS) | 1
    p1_rejected = False
    try:
        model.advance(s_p1, start=0, stop=0)
    except ValueError:
        p1_rejected = True
    assert p1_rejected, "R5-P1: empty advance accepted tampered route!"

    # (b) R5-P2: split-execution schedule swap MUST be rejected AND NumPy alias mid-replay rejected!
    s_p2 = model.states(torch.tensor([[5, 7, 8]], device=device), stop=1)
    m_other = make_pure_text_meta(
        torch.tensor([[5, 7, 8]], device=device),
        doc_id=torch.tensor([[0, 0, 1]], device=device),
        max_order=model.suffix_orders, compute_route=True, vocab=model.vocab,
    )
    p2_swap_rejected = False
    try:
        model.advance(ChordV66State(s_p2.u, s_p2.v, s_p2.uq, s_p2.vq, s_p2.x0, m_other, _exec_snapshot=s_p2._exec_snapshot), start=1)
    except ValueError:
        p2_swap_rejected = True
    assert p2_swap_rejected, "R5-P2: split-execution schedule swap was NOT rejected!"

    # (c) H2-R2: clone-returning saved_tensors_hooks preserves ALL block gradients AND catches weight mutation!
    m_hk = ChordV66(vocab=64, dim=64, depth=2, n_heads=2, max_len=32, enable_vision=False, enable_semantic_head=False, packed_rails=False).to(device)
    ids_hk = torch.randint(0, 64, (1, 8), device=device)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
        y_hk = m_hk(ids_hk)
        y_hk.square().mean().backward()
    n_blk_g = sum(1 for blk in m_hk.blocks for p in blk.parameters() if p.grad is not None)
    assert n_blk_g > 0, "H2-R2: clone-returning hooks dropped block gradients!"
    m_hk.zero_grad(set_to_none=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
        y_hk2 = m_hk(ids_hk)
    with torch.no_grad():
        m_hk.blocks[0].mixer.wo.b1.add_(0.1)
    hk_mut_caught = False
    try:
        y_hk2.square().mean().backward()
    except RuntimeError:
        hk_mut_caught = True
    assert hk_mut_caught, "H2-R2: weight mutation under clone-returning hooks was NOT caught!"

    # (d) R5-P4: Multi-query invisible NaN isolation (Query 0 does NOT see NaN page that Query 1 sees!) + invalid feature grad!
    sh_p4 = SemanticEvidenceHeadV66(rail_dim=16, fine_dim=16, k_reads=1, d_mem=8, page_size=2, open_pages=1).to(device)
    q_mq = torch.ones((1, 2, 1, 8), device=device) / math.sqrt(8.0)
    k_mq = torch.ones((1, 4, 1, 8), device=device) / math.sqrt(8.0)
    v_mq = torch.ones((1, 4, 1, 8), device=device) * 0.5
    v_mq[0, 2:, :, :] = float("nan")
    vis_mq = torch.tensor([[[True, True, False, False], [True, True, True, True]]], device=device)
    yd_q0_alone, _ = sh_p4.retrieve_dense(q_mq[:, :1], k_mq, v_mq, vis_mq[:, :1])
    yd_mq, _ = sh_p4.retrieve_dense(q_mq, k_mq, v_mq, vis_mq)
    for op_k in (0, 1, 2):
        yp_mq, _ = sh_p4.retrieve_paged(q_mq, k_mq, v_mq, vis_mq, page_size=2, open_pages=op_k)
        assert torch.isfinite(yp_mq[:, 0]).all(), f"R5-P4: Query 0 contaminated by Query 1 NaN page at open_pages={op_k}!"
        assert float((yp_mq[:, 0] - yd_q0_alone[:, 0]).abs().max().item()) < 1e-6
    assert float((yd_mq[:, 0] - yd_q0_alone[:, 0]).abs().max().item()) == 0.0
    # Invalid fine_mem NaN feature MUST NOT produce NaN gradients in wk_fine / wv_fine!
    sh_p4.zero_grad(set_to_none=True)
    h_inv = torch.randn((1, 2, 16), device=device, requires_grad=True)
    fm_inv = FineEvidenceMemory.from_trusted_external(
        feats=torch.full((1, 2, 16), float("nan"), device=device),
        doc_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        event_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        modality=torch.ones((1, 2), dtype=torch.int64, device=device),
        valid=torch.zeros((1, 2), dtype=torch.bool, device=device),
    )
    meta_inv = MultimodalBatchMeta(
        lexical_id=torch.tensor([[1, 2]], device=device),
        is_lex=torch.tensor([[True, True]], device=device),
        modality=torch.zeros((1, 2), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        event_id=torch.tensor([[0, 1]], device=device),
        span_id=torch.tensor([[0, 1]], device=device),
        fine_mem=fm_inv,
    )
    out_inv, _ = sh_p4(h_inv, meta_inv, mode="paged")
    out_inv.sum().backward()
    assert torch.isfinite(sh_p4.wk_fine.weight.grad).all() and torch.isfinite(sh_p4.wv_fine.weight.grad).all()

    # (e) R5-P5: exact d_mem=8 6-vs-8 invisible padding witness -> 0.0 bitwise diff!
    sh_p5 = SemanticEvidenceHeadV66(rail_dim=8, fine_dim=8, k_reads=1, d_mem=8, page_size=2, open_pages=4).to(device).eval()
    q_p5 = torch.zeros((1, 1, 1, 8), device=device); q_p5[0, 0, 0, 0] = 1.0
    k_p5_6 = torch.zeros((1, 6, 1, 8), device=device); k_p5_6[0, :, 0, 1] = 1.0
    v_p5_6 = torch.zeros((1, 6, 1, 8), device=device)
    v_p5_6[0, :, 0, 0] = torch.tensor([0.75, 2.0 ** -54, 0.4375, 7.0 * (2.0 ** -28), 0.0, -0.75], device=device)
    vis_p5_6 = torch.ones((1, 1, 6), dtype=torch.bool, device=device)
    y_p5_6, _ = sh_p5.retrieve_paged(q_p5, k_p5_6, v_p5_6, vis_p5_6, page_size=2, open_pages=4)
    k_p5_8 = torch.cat([k_p5_6, torch.zeros((1, 2, 1, 8), device=device)], dim=1)
    v_p5_8 = torch.cat([v_p5_6, torch.zeros((1, 2, 1, 8), device=device)], dim=1)
    vis_p5_8 = torch.cat([vis_p5_6, torch.zeros((1, 1, 2), dtype=torch.bool, device=device)], dim=2)
    y_p5_8, _ = sh_p5.retrieve_paged(q_p5, k_p5_8, v_p5_8, vis_p5_8, page_size=2, open_pages=4)
    r5_p5_diff = float((y_p5_6 - y_p5_8).abs().max().item())
    assert r5_p5_diff == 0.0, f"R5-P5 witness failed: {r5_p5_diff}"

    # (f) R5-P6: exact 65,536-record d_mem=64 tau=8 witness (ZERO violation!)
    sh_p6 = SemanticEvidenceHeadV66(rail_dim=64, fine_dim=64, k_reads=1, d_mem=64, page_size=16, open_pages=4, init_tau=8.0).to(device).eval()
    q_65k = torch.zeros((1, 1, 1, 64), device=device); q_65k[0, 0, 0, 0] = 1.0
    k_65k = torch.zeros((1, 65536, 1, 64), device=device); k_65k[0, :, 0, 1] = 1.0
    v_65k = torch.full((1, 65536, 1, 64), 0.99, device=device)
    vis_65k = torch.ones((1, 1, 65536), dtype=torch.bool, device=device)
    yp_65k, c_65k = sh_p6.retrieve_paged(q_65k, k_65k, v_65k, vis_65k, page_size=16, open_pages=4)
    yd_65k, _ = sh_p6.retrieve_dense(q_65k, k_65k, v_65k, vis_65k)
    err_65k = float((yp_65k - yd_65k).norm(dim=-1).item())
    cert_65k = float(c_65k["cert_l2_fp32_safe_tensor"].item())
    assert err_65k <= cert_65k, f"R5-P6 65k witness violated: {err_65k} > {cert_65k}"

    # (g) R5-L2: signed int64 addition overflow guard catches 3 * 3*2^60 wraparound!
    i64_ovf_caught = False
    try:
        big = torch.tensor([3 * (1 << 60)], dtype=torch.int64, device=device)
        _checked_i64_add(_checked_i64_add(big, big), big)
    except OverflowError:
        i64_ovf_caught = True
    assert i64_ovf_caught, "R5-L2: signed int64 rail overflow was NOT caught!"

    # (h) R11-P1: exact real-valued tie-breaking witness (page 0 exact 8 == page 1 exact 8 -> select page 0!)
    sh_tie = SemanticEvidenceHeadV66(
        rail_dim=2, fine_dim=2, k_reads=1, d_mem=1, init_tau=8.0, page_size=6, open_pages=1
    ).to(device).eval()
    q_tie = torch.ones((1, 1, 1, 1), device=device)
    k_tie = torch.tensor([1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0], device=device).view(1, 7, 1, 1)
    v_tie = torch.tensor([0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0], device=device).view_as(k_tie)
    vis_tie = torch.ones((1, 1, 7), dtype=torch.bool, device=device)
    y_tie_p, _ = sh_tie.retrieve_paged(q_tie, k_tie, v_tie, vis_tie)
    y_tie_d, _ = sh_tie.retrieve_dense(q_tie, k_tie, v_tie, vis_tie)
    assert abs(float(y_tie_p.item()) - float(y_tie_d.item())) < 1e-6, (
        f"R11-P1 exact tie witness failed: paged={y_tie_p.item()} vs dense={y_tie_d.item()}"
    )

    report.update(
        {
            "r11_p1_exact_tie_witness_ok": True,
            "img_summary_max_abs": round(img_max_abs, 6),
            "fp32_lossless_fallbacks": fp32_fallbacks,
            "amp_fp16_fallbacks": amp_fallbacks,
            "invert_err_fp32": inv_err,
            "invert_err_amp_fp16": inv_err_amp,
            "split_stack_invert": "PASS",
            "bitwise_future_prefix_diff": pref_diff,
            "cross_doc_fp32_retention_diff": cross_doc_fp32_diff,
            "refreshed_unopened_grad_sum_open0": round(unopened_grad_norm, 6),
            "paging_cert_max_violation": violation,
            "paging_mean_actual_l2": round(float(actual_l2.mean().item()), 6),
            "paging_mean_cert_l2": round(cert["mean_cert_l2"], 6),
            "paging_all_open_max_diff": all_open_diff,
            "high_temp_paging_actual_l2": round(actual_ht, 6),
            "high_temp_paging_cert_l2": round(cert_ht_val, 6),
            "deterministic_tie_break_and_invis_pad": "PASS",
            "r4_x_yflip_invis_pad_diff": r4_pad_diff,
            "r4_high_temp_fp32_cert_ok": True,
            "r4_anomaly_zero_radius_grad_ok": True,
            "r4_invisible_nan_isolated": True,
            "r4_inference_mode_ok": True,
            "r4_replace_alias_split_retag_sentinel_rejected": True,
            "r5_p1_p2_p3_p4_p5_p6_h2_l2_all_passed": True,
            "r5_p5_6vs8_diff": r5_p5_diff,
            "r5_p6_65k_err_vs_cert": [err_65k, cert_65k],
            "stale_route_rejected": stale_rejected,
            "future_doc_conv_diff": 0.0,
            "single_pos_and_amp_paged": "PASS",
            "stale_replay_after_polar_step_rejected": stale_replay_rejected,
            "q30_boundary_pack_checks": "PASS (-128/max/128/0.1f)",
            "total_params_tiny_test": md.count_params(model),
        }
    )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(_self_test(), indent=2))
