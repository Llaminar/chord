# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.5: Unified Lean-verified architecture (strict 1-to-1 sync with Lean 4).

Implements the Astra-audited, Lean-verified Chord v6.5 architecture
(`Chord/SuffixPointerV65.lean` and `Chord/PipelineDynamicsV65.lean`) under ONE
unified regime across synthetic recall, HazyResearch Zoology MQAR / MAD-Lab, and
TinyStories prose (zero prose-vs-synthetic toggles, zero `ptr_drop`, zero Layer-0
`copy_boost`):

  1. 3-order variable-length suffix-backoff GPU planner (`suffix_backoff_plan`):
     prefix-masked 14-bit-lane codes (`0` reserved for incomplete prefixes `t < m - 1`,
     supporting zero-indexed `V <= 16,383`) packed into nonnegative 62-bit signed
     `int64` keys `(code << 20) | t` (`N < 2^20`), batched `[3B, N]` argsort +
     offset-3 successor extraction + exact deduplicated top-2 merge ranked by
     `(matchLen, slot)` descending. Route metadata packs cleanly into a single
     `[B, N, 2]` `int64` tensor (`-1` invalid, `(match_len << 20) | slot` valid),
     preserving drop-in `ChordState` compatibility and zero extra routing tape.
  2. Candidate-conditioned masked-null contextual pointer (`SuffixCopyPointerV65`):
     exact `2d + 7` parameters per module (`keep`, `read`, learned `3 x 2` table
     `B[m - 1, c - 1]`), outside-suffix contextual agreement
     `rho_{ts} = <X_{t - m}, X_{s - 1 - m}> / d` (zero-guarded for `t < m` or
     `s < m + 1`), exact `0/1/2`-slot `maskedNullSoftmax(0, a_1, a_2)`, and
     unrenormalized clipped log-prefix erasure (`max(k_i, 1e-6)`, `clamp [-30, 0]`).
     Replaces the candidate-blind outer `read` gate in every mixer (`P_t = sum w_s X_s`).
  3. Deep terminal contextual copy readout (`DeepTerminalCopyReadoutV65`):
     operates on full terminal normalized state `H_L = norm_f((u_L + v_L) * 0.5)`
     strictly outside `advance()` / `invert()`, replacing `v6.4`'s Layer-0 `copy_boost`
     with a deep contextual scorer (`bias_offset = +3.0`) and scalar `gamma` (`init 0.1`),
     adding `gamma * sum w_{ts} e_{z_s}` to `W_head H_L`.
     Exact pointer delta over `v6.4`: `2d + 5L + 6` (`+272` at `d=128, L=2`; `+548`
     at `d=256, L=6`).
  4. Checked lossless FP16 shared-residue lattice packing (`checked_pack_initial_rails`,
     `update_packed_rail`) + checked Q30 quantization (`quantize_checked`, rejecting
     nonfinite / out-of-range activations before integer conversion) + exact
     bit-reversible `SeqSingleShear` autograd (capturing exact autocast dtype and
     saving all replay parameters & buffers via `ctx.save_for_backward` to enforce
     PyTorch version-counter checks against in-place mutation) + `O(sqrt(d))`-capped
     `CalibratedDeltaGate` + signed conjunctive degree-3 short-conv
     (`ConjunctiveShortConv`) + optional isolated lag-1 Delta write alignment
     (`delta_lag_keys=True` for Stage 4 A/B).
  5. Zero-RNG-drift pointer construction: all pointer modules fork RNG before
     deterministic constant initialization, guaranteeing 100% bit-identical shared
     backbone weights across `ChordV65`, `ChordV65_NoPtr`, `ChordV65_LagDelta`,
     `ChordV65_NoPtr_LagDelta`, and `ChordV65_UnigramNull` under the same seed.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
for _d in (V61_DIR, V64_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v61 as v61  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v64 as v64  # noqa: E402
import models_dense as md  # noqa: E402


CAP = v63.CAP
BETA_MAX = v63.BETA_MAX
LATTICE_SCALE = v63.LATTICE_SCALE
QUANT_MAX_ABS_SCALED = float(1 << 62)  # Exact FP32 power of 2 safely inside signed int64
PACK_BITS = v63.PACK_BITS
SLOT_MASK = (1 << PACK_BITS) - 1
MAX_SEQ_LEN = 1 << PACK_BITS
SUFFIX_LANE_BITS = 14
MAX_VOCAB = (1 << SUFFIX_LANE_BITS) - 1  # 16,383 (zero-indexed IDs satisfy ids + 1 < 2^14)
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
ChordState = v61.ChordState


# ---------------- 1. Checked Q30 Quantization & Lossless FP16 Lattice Packing ----------------

def quantize_checked(x: torch.Tensor) -> torch.Tensor:
    """Checked Q30 integer quantization rejecting nonfinite or out-of-range activations.

    Prevents NaN/Inf or extreme float values from silently converting to INT64_MIN
    and dequantizing to a finite rail value (PipelineDynamicsV65.lean:1351-1365).
    """
    scaled = x.float() * LATTICE_SCALE
    if scaled.numel() > 0:
        bad = (~torch.isfinite(scaled)) | (scaled.abs() >= QUANT_MAX_ABS_SCALED)
        if bool(bad.any().item()):
            raise FloatingPointError(
                "Nonfinite or out-of-range activation encountered before Q30 lattice quantization"
            )
    return scaled.round().to(torch.int64)


class PackedRailPair(NamedTuple):
    """Exact representation of two BitVec 64 rails (uq, vq) matching Lean `PackedRailState`.

    In packed mode (`packed=True`):
      uq = (u.int64() << 6) | r.int64()
      vq = (v.int64() << 6) | r.int64()
      Total primal storage = 9 bytes/elem (2x int32 + 1x uint8) vs 16 bytes/elem.
    In lossless fallback mode (`packed=False`):
      u, v hold exact int64 rails and r is None.
    """
    packed: bool
    u: torch.Tensor
    v: torch.Tensor
    r: torch.Tensor | None
    fallbacks: int = 0


def checked_pack_initial_rails(uq: torch.Tensor, vq: torch.Tensor) -> PackedRailPair:
    """Exact checked 2-rail initial packing matching Lean `checkedPackInitial`."""
    if uq.numel() == 0:
        return PackedRailPair(
            True, uq.to(torch.int32), vq.to(torch.int32), uq.to(torch.uint8), fallbacks=0
        )
    ru = uq & 63
    rv = vq & 63
    qu = (uq - ru) >> 6
    qv = (vq - rv) >> 6
    can_pack = (
        bool((ru == rv).all().item())
        and int(qu.min().item()) >= INT32_MIN
        and int(qu.max().item()) <= INT32_MAX
        and int(qv.min().item()) >= INT32_MIN
        and int(qv.max().item()) <= INT32_MAX
    )
    if can_pack:
        return PackedRailPair(
            True, qu.to(torch.int32), qv.to(torch.int32), ru.to(torch.uint8), fallbacks=0
        )
    return PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=1)


def unpack_rail(pair: PackedRailPair, which: str) -> torch.Tensor:
    raw = pair.u if which == "u" else pair.v
    if not pair.packed:
        return raw
    return (raw.to(torch.int64) << 6) | pair.r.to(torch.int64)


def update_packed_rail(
    pair: PackedRailPair, which: str, dq: torch.Tensor, sign: int = 1
) -> PackedRailPair:
    """Bit-exact checked rail update matching Lean `checkedUpdateRail`."""
    signed_dq = dq if sign > 0 else -dq
    if not pair.packed:
        if which == "u":
            return PackedRailPair(False, pair.u + signed_dq, pair.v, None, pair.fallbacks)
        return PackedRailPair(False, pair.u, pair.v + signed_dq, None, pair.fallbacks)

    if signed_dq.numel() == 0:
        return pair

    mod_ok = bool(((signed_dq & 63) == 0).all().item())
    if mod_ok:
        cur = pair.u if which == "u" else pair.v
        nxt = cur.to(torch.int64) + (signed_dq >> 6)
        if int(nxt.min().item()) >= INT32_MIN and int(nxt.max().item()) <= INT32_MAX:
            nxt32 = nxt.to(torch.int32)
            if which == "u":
                return PackedRailPair(True, nxt32, pair.v, pair.r, pair.fallbacks)
            return PackedRailPair(True, pair.u, nxt32, pair.r, pair.fallbacks)

    # Automatic lossless widening to int64 (0 bit flips ever).
    uq = unpack_rail(pair, "u")
    vq = unpack_rail(pair, "v")
    if which == "u":
        uq = uq + signed_dq
    else:
        vq = vq + signed_dq
    return PackedRailPair(False, uq, vq, None, pair.fallbacks + 1)


def rail_storage_bytes(pair: PackedRailPair) -> int:
    b = pair.u.numel() * pair.u.element_size() + pair.v.numel() * pair.v.element_size()
    if pair.r is not None:
        b += pair.r.numel() * pair.r.element_size()
    return int(b)


# ---------------- 2. 3-Order Variable-Length Suffix-Backoff GPU Planner ----------------

def _check_ids_tensor(ids: torch.Tensor) -> None:
    if ids.ndim != 2:
        raise ValueError(f"ids must be a 2D [B, N] tensor, got shape {tuple(ids.shape)}")
    if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
        raise TypeError(f"ids must have an integral dtype, got {ids.dtype}")


def pack_route(slots: torch.Tensor, match_lens: torch.Tensor) -> torch.Tensor:
    """Pack `(slot, match_len)` into a single `[B, N, 2]` int64 route tensor.

    Invalid slots encode as `-1`; valid slots encode as `(match_len << 20) | slot`,
    which is simultaneously the exact lexicographic rank key `(matchLen, slot)`.
    """
    valid = (slots >= 0) & (match_lens > 0)
    return torch.where(valid, (match_lens.long() << PACK_BITS) | slots.long(), -1)


def unpack_route(route: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode packed `[B, N, 2]` int64 route tensor into `(slots, match_lens)`."""
    valid = route >= 0
    slots = torch.where(valid, route & SLOT_MASK, -1)
    match_lens = torch.where(valid, route >> PACK_BITS, 0)
    return slots, match_lens


def validate_route(
    route: torch.Tensor, batch_size: int, seq_len: int, max_order: int = 3
) -> None:
    """Validate packed `[B, N, 2]` route tensor shape, dtype, causality, and top-2 invariants.

    Enforces every structural invariant of Lean `suffixBackoffSpec` / `IsTop2` (fixes R2-3):
      - Integral dtype and exact shape `(B, N, 2)`.
      - Every entry is either sentinel `-1` or valid packed `(m << 20) | s`.
      - Slot 1 cannot be valid when slot 0 is invalid (`~(valid_1 & ~valid_0)`).
      - Valid entries satisfy `1 <= m <= max_order` and strict causal prefix bounds
        `m <= s < t` (rejecting `s == 0`, future/current slots `s >= t`, and infeasible
        prefixes at `t < m + 1`).
      - When both slots are valid, they refer to distinct positions (`s_0 != s_1`) and
        are strictly ordered descending by `(m, s)` (`r_0 > r_1`).
    """
    if route.is_floating_point() or route.is_complex() or route.dtype == torch.bool:
        raise TypeError(f"route must have an integral dtype, got {route.dtype}")
    if route.shape != (batch_size, seq_len, 2):
        raise ValueError(
            f"route must have shape {(batch_size, seq_len, 2)}, got {tuple(route.shape)}"
        )
    if route.numel() == 0:
        return
    r = route.to(torch.int64)
    if bool((r < -1).any().item()):
        raise ValueError("route contains negative entries other than sentinel -1")
    valid = r >= 0
    if bool((valid[..., 1] & ~valid[..., 0]).any().item()):
        raise ValueError("route has valid slot 1 while slot 0 is invalid (-1)")
    if bool(valid.any().item()):
        slots = r & SLOT_MASK
        lens = r >> PACK_BITS
        if bool((valid & ((lens < 1) | (lens > max_order))).any().item()):
            raise ValueError(
                f"route contains invalid packed match_len outside [1, {max_order}] "
                "(pass packed route from suffix_backoff_plan, not raw decoded slots)"
            )
        t_pos = torch.arange(seq_len, dtype=torch.int64, device=r.device).view(1, seq_len, 1)
        # Since s = j + 1 with m - 1 <= j <= t - 2, valid candidates satisfy m <= s < t.
        if bool((valid & ((slots < lens) | (slots >= t_pos))).any().item()):
            raise ValueError(
                "route violates strict causal successor bounds (requires match_len <= slot < t)"
            )
        both = valid[..., 0] & valid[..., 1]
        if bool(both.any().item()):
            if bool((both & (slots[..., 0] == slots[..., 1])).any().item()):
                raise ValueError("route contains duplicate successor slots at the same position")
            if bool((both & (r[..., 0] <= r[..., 1])).any().item()):
                raise ValueError("route slots are not strictly ordered descending by (matchLen, slot)")


def suffix_backoff_spec_ref(ids: torch.Tensor, max_order: int = 3) -> torch.Tensor:
    """Exact Python brute-force reference matching Lean `suffixBackoffSpec` literally."""
    _check_ids_tensor(ids)
    if max_order not in (1, 2, 3):
        raise ValueError(f"max_order must be in {{1, 2, 3}}, got {max_order}")
    b, n = ids.shape
    rows = []
    for seq in ids.tolist():
        row = []
        for t in range(n):
            cands = []
            for j in range(max(0, t - 1)):
                if seq[j] == seq[t]:
                    m = 1
                    if max_order >= 2 and j >= 1 and t >= 1 and seq[j - 1] == seq[t - 1]:
                        m = 2
                        if max_order >= 3 and j >= 2 and t >= 2 and seq[j - 2] == seq[t - 2]:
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
    return torch.tensor(rows, dtype=torch.long, device=ids.device).view(b, n, 2)


def _suffix_backoff_plan_unchecked(ids: torch.Tensor, max_order: int = 3) -> torch.Tensor:
    """Trusted zero-sync pure-GPU 3-order suffix-backoff planner (caller validates bounds)."""
    b, n = ids.shape
    device = ids.device
    if n <= 2 or b == 0:
        return torch.full((b, n, 2), -1, dtype=torch.long, device=device)

    z = ids.long() + 1  # values in [1, 2^14 - 1]; 0 strictly reserved for invalid prefixes
    code_list = [z]
    if max_order >= 2:
        code2 = torch.zeros_like(z)
        code2[:, 1:] = z[:, 1:] | (z[:, :-1] << SUFFIX_LANE_BITS)
        code_list.append(code2)
    if max_order >= 3:
        code3 = torch.zeros_like(z)
        code3[:, 2:] = (
            z[:, 2:]
            | (z[:, 1:-1] << SUFFIX_LANE_BITS)
            | (z[:, :-2] << (2 * SUFFIX_LANE_BITS))
        )
        code_list.append(code3)

    codes = torch.cat(code_list, dim=0)  # [max_order * B, N]
    t = torch.arange(n, dtype=torch.long, device=device).unsqueeze(0)
    keys = (codes << PACK_BITS) | t  # nonnegative 62-bit signed int64 keys
    order = torch.argsort(keys, dim=-1)
    sorted_codes = codes.gather(1, order)

    # Exact offset-3 extraction with strict `cur_code > 0` prefix guard and `prev_pos <= cur_pos - 2`.
    cands = []
    for d_off in (1, 2, 3):
        cand = torch.full((max_order * b, n), -1, dtype=torch.long, device=device)
        if n > d_off:
            cur_code = sorted_codes[:, d_off:]
            same = (cur_code == sorted_codes[:, :-d_off]) & (cur_code > 0)
            prev_pos = order[:, :-d_off]
            cur_pos = order[:, d_off:]
            valid = same & (prev_pos <= cur_pos - 2)
            cand[:, d_off:] = torch.where(valid, prev_pos + 1, -1)
        cands.append(cand)
    c0, c1, c2 = cands
    first = torch.where(c0 >= 0, c0, c1)
    second = torch.where(c0 >= 0, c1, c2)
    packed_ord = torch.stack((first, second), dim=-1)  # [max_order * B, N, 2]
    slots_ord = torch.empty_like(packed_ord)
    slots_ord.scatter_(1, order.unsqueeze(-1).expand(-1, -1, 2), packed_ord)

    if max_order == 1:
        return torch.where(slots_ord >= 0, (1 << PACK_BITS) | slots_ord, -1)

    slots_m = slots_ord.view(max_order, b, n, 2)
    m_vals = torch.arange(1, max_order + 1, dtype=torch.long, device=device).view(max_order, 1, 1, 1)
    cand_pack = torch.where(slots_m >= 0, (m_vals << PACK_BITS) | slots_m, -1)
    cand_pack = cand_pack.permute(1, 2, 0, 3).reshape(b, n, 2 * max_order)

    # Provably exact deduplicated top-2 merge matching Lean `IsTop2` / `insertTop2`.
    best1 = cand_pack.amax(dim=-1)
    best1_slot = torch.where(best1 >= 0, best1 & SLOT_MASK, -1)
    cand_slots = torch.where(cand_pack >= 0, cand_pack & SLOT_MASK, -1)
    rem = torch.where(
        (cand_pack >= 0) & (cand_slots != best1_slot.unsqueeze(-1)), cand_pack, -1
    )
    best2 = rem.amax(dim=-1)
    return torch.stack((best1, best2), dim=-1)


def suffix_backoff_plan(
    ids: torch.Tensor, max_order: int = 3, validate_ids: bool = True
) -> torch.Tensor:
    """Checked public 3-order suffix-backoff planner matching Lean `gpuSuffixPlan`.

    Validates integral 2D tensor dtype/shape, `N < 2^20`, `max_order in {1, 2, 3}`,
    and (when `validate_ids=True`, the safe default) `0 <= ids < 2^14 - 1 = 16,383`.
    Internal model calls use `validate_ids=False` after `nn.Embedding(vocab <= 16,383)`
    has already enforced token bounds with zero GPU host-sync overhead.
    """
    _check_ids_tensor(ids)
    if max_order not in (1, 2, 3):
        raise ValueError(f"max_order must be in {{1, 2, 3}}, got {max_order}")
    n = ids.size(1)
    if n >= MAX_SEQ_LEN:
        raise ValueError(f"Sequence length {n} exceeds 20-bit key packing limit {MAX_SEQ_LEN}")
    if validate_ids and ids.numel() > 0:
        # Convert to signed int64 before min/max so uint16/uint32/uint64 work cleanly (fixes m1).
        # Note: uint64 values >= 2^63 wrap negative in int64 and are rejected by lo < 0.
        ids_i64 = ids.to(torch.int64)
        lo = int(ids_i64.min().item())
        hi = int(ids_i64.max().item())
        if lo < 0 or hi >= MAX_VOCAB:
            raise ValueError(
                f"Token IDs must lie in [0, {MAX_VOCAB - 1}] for 14-bit suffix lanes, got [{lo}, {hi}]"
            )
        return _suffix_backoff_plan_unchecked(ids_i64, max_order=max_order)
    return _suffix_backoff_plan_unchecked(ids, max_order=max_order)


# ---------------- 3. Exact Scheduled k-Factor Weight Decay Helper ----------------

def exact_k_factor_wd(base_lr: float, base_wd: float, k: int, lr_mult: float = 1.0) -> float:
    """Exact Lean `ClosMonarch.exact_k_factor_weight_decay` using `log1p`/`expm1`.

    Solves `(1 - (base_lr * lr_mult) * wd_leg)^k = 1 - base_lr * base_wd` without
    catastrophic cancellation at small scheduled learning rates.
    """
    if base_wd == 0.0 or base_lr == 0.0:
        return 0.0
    if k <= 1:
        return float(base_wd) / float(lr_mult) if lr_mult != 0.0 else 0.0
    prod = float(base_lr) * float(base_wd)
    if prod >= 1.0:
        raise ValueError(f"base_lr * base_wd must be < 1.0, got {prod}")
    return -math.expm1(math.log1p(-prod) / float(k)) / (float(base_lr) * float(lr_mult))


# ---------------- 4. Unified v6.5 Masked-Null Pointer & Deep Terminal Readout ----------------

def _gather_2slot(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather `[B, N, 2, D]` vectors from `x: [B, N, D]` using `idx: [B, N, 2]` in `[0, N)`."""
    b, n, d = x.shape
    return x.gather(1, idx.flatten(1).unsqueeze(-1).expand(-1, -1, d)).view(b, n, 2, d)


def _fork_rng_devices() -> list[int]:
    return [torch.cuda.current_device()] if torch.cuda.is_initialized() else []


class SuffixCopyPointerV65(nn.Module):
    """Unified Chord v6.5 candidate-conditioned masked-null contextual pointer.

    Exact 1-to-1 match with `Chord/SuffixPointerV65.lean` (`v65ContextualScore`,
    `maskedNullSoftmax`, `v65SlotWeights`, `v65MixerPointer`) and Astra §3.1B/C:
      - Parameters (`2d + 7` per module):
          * `keep`: nn.Linear(dim, 1)             -> d + 1 params (w_k = 0, b_k = 4.5)
          * `read`: nn.Linear(dim, 1, bias=False) -> d params     (w_r = 0)
          * `bias_table`: Parameter(3, 2)         -> 6 params     (B[m - 1, c - 1])
      - Outside-suffix contextual agreement:
          rho_{ts} = <X_{t - m}, X_{s - 1 - m}> / d, zero-guarded for t < m or s < m + 1.
      - Candidate score:
          a_{ts} = w_r^T X_t + B[m - 1, c - 1] + rho_{ts}.
      - Exact 0/1/2-slot masked null softmax:
          (pi_0, pi_1, pi_2) = softmax(0, a_1, a_2)   (invalid slots masked to -inf).
      - Unrenormalized clipped erasure:
          w_{ts} = pi_s * exp(clamp_{[-30, 0]}(sum_{i=s+1}^t log(max(k_i, 1e-6)))).
      - Mixer output:
          P_t = w_{t,1} X_{s_1} + w_{t,2} X_{s_2}     (NO outer candidate-blind read gate).
    """
    def __init__(self, dim: int, bias_offset: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        with torch.random.fork_rng(devices=_fork_rng_devices()):
            self.keep = nn.Linear(dim, 1)
            self.read = nn.Linear(dim, 1, bias=False)
        log2 = math.log(2.0)
        b_init = torch.tensor(
            [
                [-3.0, -5.0 - log2],  # m = 1: singleton 4.74%, 2-slot combined 0.67%
                [-3.0, -3.0 - log2],  # m = 2: singleton 4.74%, 2-slot combined 4.74%
                [-3.0, -1.0 - log2],  # m = 3: singleton 4.74%, 2-slot combined 26.89%
            ],
            dtype=torch.float32,
        ) + float(bias_offset)
        self.bias_table = nn.Parameter(b_init)
        with torch.no_grad():
            self.keep.weight.zero_()
            self.keep.bias.fill_(4.5)
            self.read.weight.zero_()

    def weights_with_probs(
        self, x: torch.Tensor, route: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(weights, pi_null, pi_slots)` in FP32 (`weights = pi_slots * erase`)."""
        with md.autocast_fp16(False):
            xf = x.float()
            b, n, d = xf.shape
            if n == 0 or b == 0:
                return (
                    xf.new_zeros(b, n, 2),
                    xf.new_ones(b, n),
                    xf.new_zeros(b, n, 2),
                )
            valid = route >= 0
            slots = torch.where(valid, route & SLOT_MASK, -1)
            match_lens = torch.where(valid, route >> PACK_BITS, 0)

            read_term = self.read(xf)  # [B, N, 1]
            c_idx = (valid[..., 0] & valid[..., 1]).long().unsqueeze(-1).expand(-1, -1, 2)
            m_idx = (match_lens - 1).clamp(0, 2)  # 0, 1, 2 for m = 1, 2, 3
            bias_term = self.bias_table.float()[m_idx, c_idx]  # [B, N, 2]

            t_pos = torch.arange(n, dtype=torch.long, device=xf.device).view(1, n, 1)
            q_ctx_idx = t_pos - match_lens
            s_ctx_idx = slots - 1 - match_lens
            ctx_valid = valid & (q_ctx_idx >= 0) & (s_ctx_idx >= 0)

            q_ctx = _gather_2slot(xf, q_ctx_idx.clamp_min(0))
            s_ctx = _gather_2slot(xf, s_ctx_idx.clamp_min(0))
            rho = (q_ctx * s_ctx).sum(dim=-1) / float(d)
            rho = rho.masked_fill(~ctx_valid, 0.0)

            scores = read_term + bias_term + rho
            masked_scores = scores.masked_fill(~valid, -math.inf)
            null_col = xf.new_zeros(b, n, 1)
            probs = F.softmax(torch.cat((null_col, masked_scores), dim=-1), dim=-1)
            pi_null = probs[..., 0]
            pi_slots = probs[..., 1:]

            keep = self.keep(xf).squeeze(-1).sigmoid()
            erase = v62.erase_weights(keep, slots)
            return pi_slots * erase, pi_null, pi_slots

    def weights(self, x: torch.Tensor, route: torch.Tensor) -> torch.Tensor:
        """Compute exact unrenormalized copy weights `w [B, N, 2]` in FP32."""
        w, _, _ = self.weights_with_probs(x, route)
        return w

    def forward(self, x: torch.Tensor, route: torch.Tensor) -> torch.Tensor:
        """Compute exact mixer pointer output `P_t = w_{t,1} X_{s_1} + w_{t,2} X_{s_2}` in FP32."""
        weights = self.weights(x, route)
        with md.autocast_fp16(False):
            xf = x.float()
            if xf.size(1) == 0 or xf.size(0) == 0:
                return xf.clone()
            slots = torch.where(route >= 0, route & SLOT_MASK, -1)
            vals = _gather_2slot(xf, slots.clamp_min(0))
            return (weights.unsqueeze(-1) * vals).sum(dim=2)


class DeepTerminalCopyReadoutV65(nn.Module):
    """Deep terminal contextual copy readout matching Lean `v65TerminalReadout` / `v65DeepBonus`.

    Operates on full terminal normalized hidden states `H_L = norm_f((u_L + v_L) * 0.5)`
    strictly outside reversible `advance()` / `invert()`, adding
      `gamma * (w_1 * e_{ids[s_1]} + w_2 * e_{ids[s_2]})`
    to `W_head H_L`. Contains exact `2d + 8` parameters (`2d + 7` scorer + 1 scalar `gamma`).
    """
    def __init__(self, dim: int, bias_offset: float = 3.0, gamma_init: float = 0.1):
        super().__init__()
        self.scorer = SuffixCopyPointerV65(dim, bias_offset=bias_offset)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        h_full: torch.Tensor,
        ids: torch.Tensor,
        route: torch.Tensor,
        positions=None,
    ) -> torch.Tensor:
        if ids.size(0) == 0 or ids.size(1) == 0:
            return logits
        weights = self.scorer.weights(h_full, route)
        slots = torch.where(route >= 0, route & SLOT_MASK, -1)
        target_ids = ids.gather(1, slots.clamp_min(0).flatten(1)).view_as(slots)
        target_ids = v62._select(target_ids, positions)
        weights_sel = v62._select(weights, positions)
        bonus = (self.gamma.float() * weights_sel).to(logits.dtype)
        return logits.scatter_add(-1, target_ids, bonus)


# ---------------- 5. Chord v6.5 Mixer & Block ----------------

class MixerV65(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        length: int,
        window: int,
        contextual: bool,
        proj_mode: str,
        pointer: bool,
        chunk_size: int,
        delta_solver: str = "triangular",
        target_sigma: float = 0.065,
        value_residual: bool = False,
        conjunctive_keys: bool = True,
        delta_lag_keys: bool = False,
    ):
        super().__init__()
        if dim % (2 * heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        self.heads, self.d, self.window = heads, dim // heads, window
        self.chunk_size, self.delta_solver = chunk_size, delta_solver
        self.proj_mode = proj_mode
        self.conjunctive_keys = bool(conjunctive_keys)
        self.delta_lag_keys = bool(delta_lag_keys)

        def make_proj(in_f, out_f):
            if proj_mode == "clos3":
                return v62.ClosMonarchLinear(in_f, out_f, factors=3)
            if proj_mode == "hmon_lr":
                return v62.HMonLowRankLinear(in_f, out_f)
            if proj_mode == "hmon2":
                return v62.ClosMonarchLinear(in_f, out_f, factors=2, use_hadamard=True)
            return nn.Linear(in_f, out_f, bias=False)

        self.wqkv = make_proj(dim, 3 * dim)
        self.wo = make_proj(dim, dim)
        self.key_conv = md.CausalKeyConv(dim, heads) if contextual else None
        if contextual:
            self.delta_q_conv = self.delta_k_conv = self.delta_v_conv = None
        elif conjunctive_keys:
            self.delta_q_conv = v64.ConjunctiveShortConv(dim, 4)
            self.delta_k_conv = v64.ConjunctiveShortConv(dim, 4)
            self.delta_v_conv = v64.SignedLinearShortConv(dim, 4)
        else:
            self.delta_q_conv = v62.CausalShortConv(dim, 4)
            self.delta_k_conv = v62.CausalShortConv(dim, 4)
            self.delta_v_conv = v62.CausalShortConv(dim, 4)
        self.null_key = nn.Parameter(torch.zeros(heads, self.d))
        freq = 10000.0 ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)
        if contextual:
            freq[max(1, self.d // 8):] = 0.0
        angles = torch.outer(torch.arange(length, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.delta_gates = v63.FactoredDeltaGates(dim, heads)
        self.delta_norm = v63.PerHeadRMSNorm(heads, self.d)
        self.delta_gate = v63.CalibratedDeltaGate(
            dim, rank=v64.capped_delta_gate_rank(dim, heads), target_sigma=target_sigma
        )
        self.pointer = SuffixCopyPointerV65(dim, bias_offset=0.0) if pointer else None
        self.v0_logit = nn.Parameter(torch.full((heads,), -4.0)) if value_residual else None

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.d)).transpose(1, 2)

    def _boundary(self, raw, q, w):
        taps = self.key_conv.weight[:, 0].float()
        keys, partial = [], 0.0
        n = raw.size(1)
        for j in range(min(w, self.heads)):
            shifted = F.pad(raw[:, :max(0, n - j)], (0, 0, j, 0))[:, :n] if j else raw
            partial = partial + shifted * taps[:, -1 - j]
            rotated = md.apply_rope(self.split(partial), self.cos, self.sin)
            lag = w - 1 - j
            aligned = F.pad(rotated, (0, 0, lag, 0))[:, :, :n]
            keys.append((q * aligned).sum(-1))
        return torch.stack(keys, -1)

    def window_read(self, q, k, v, raw=None):
        with md.autocast_fp16(False):
            w, n = self.window, q.size(2)
            if n == 0 or q.size(0) == 0:
                return q.float().clone()
            pad = -n % w
            q = md.apply_rope(q.float(), self.cos, self.sin)
            k = md.apply_rope(k.float(), self.cos, self.sin)

            def keys(x):
                return F.pad(x, (0, 0, w - 1, pad)).unfold(2, 2 * w - 1, w).transpose(-1, -2)

            queries = F.pad(q, (0, 0, 0, pad)).unflatten(2, (-1, w))
            scores = queries @ keys(k).mT
            row = torch.arange(w, device=q.device)[:, None]
            col = torch.arange(2 * w - 1, device=q.device)
            if self.key_conv is not None:
                edge = self._boundary(raw.float(), q, w)
                edge = F.pad(edge, (0, 0, 0, pad)).unflatten(2, (-1, w))
                idx = row + col[:edge.size(-1)]
                scores = scores.scatter(-1, idx.expand_as(edge), edge)
            start = torch.arange(0, n, w, device=q.device)[:, None, None]
            valid = (col >= row) & (col < row + w) & (col + start >= w - 1)
            null = (queries * self.null_key[None, :, None, None]).sum(-1, keepdim=True)
            logits = torch.cat((null, scores.masked_fill(~valid, -math.inf)), -1)
            weights = (logits * (self.d ** -0.5)).softmax(-1)
            return (weights[..., 1:] @ keys(v.float())).flatten(2, 3)[:, :, :n]

    def forward(self, x, route, v0=None):
        # Empty-sequence / empty-batch short-circuit before width-4 Conv1d (fixes m2).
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
        k = self.split(self.key_conv(k_raw) if self.key_conv is not None else k_raw)
        v = self.split(v_raw_eff)
        window = self.window_read(q, k, v, k_raw)

        if self.delta_q_conv is not None:
            qd = self.split(self.delta_q_conv(q_raw))
            kd = self.split(self.delta_k_conv(k_raw))
            vd = self.split(self.delta_v_conv(v_raw_eff))
        else:
            qd, kd, vd = q, k, v

        with md.autocast_fp16(False):
            a_raw, beta_raw = self.delta_gates(x.float()).transpose(1, 2).chunk(2, dim=1)
            a = CAP * a_raw.sigmoid()
            beta = BETA_MAX * beta_raw.sigmoid()
            q_norm = F.normalize(qd.float(), dim=-1, eps=1e-6)
            k_norm = F.normalize(kd.float(), dim=-1, eps=1e-6)
            v_ball = v62._soft_ball(vd.float())
            if self.delta_lag_keys:
                # Exact Lean `laggedKey` & `laggedBeta` (PipelineDynamicsV65.lean#L1041-L1048):
                # k_write[0] = 0, k_write[t+1] = k_norm[t]; beta_write[0] = 0, beta_write[t+1] = beta[t+1].
                k_write = F.pad(k_norm[:, :, :-1], (0, 0, 1, 0))
                beta_write = F.pad(beta[:, :, 1:], (1, 0))
            else:
                k_write = k_norm
                beta_write = beta
        delta = v63.chunkwise_gated_delta_v63(
            q_norm, k_write, v_ball, a, beta_write, self.chunk_size, solver=self.delta_solver
        )
        with md.autocast_fp16(False):
            delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
            delta = self.delta_gate(x.float()) * delta
            mixed = window.transpose(1, 2).reshape_as(x) + delta
        if self.pointer is not None and route is not None:
            mixed = mixed + self.pointer(x, route)
        return self.wo(mixed.to(x.dtype))


class BlockV65(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        length: int,
        window: int,
        contextual: bool,
        proj_mode: str,
        pointer: bool,
        chunk_size: int,
        hidden: int,
        delta_solver: str = "triangular",
        target_sigma: float = 0.065,
        value_residual: bool = False,
        conjunctive_keys: bool = True,
        delta_lag_keys: bool = False,
    ):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = MixerV65(
            dim,
            heads,
            length,
            window,
            contextual,
            proj_mode,
            pointer,
            chunk_size,
            delta_solver=delta_solver,
            target_sigma=target_sigma,
            value_residual=value_residual,
            conjunctive_keys=conjunctive_keys,
            delta_lag_keys=delta_lag_keys,
        )
        self.norm2 = md.RMSNorm(dim)
        if proj_mode in ("clos3", "hmon_lr", "hmon2"):
            self.ffn = v62.StructuredSwiGLUV62(dim, hidden, proj_mode=proj_mode)
        else:
            self.ffn = md.SwiGLUFFN(dim, hidden)

    def f(self, x, route, alpha, v0=None):
        out = self.mixer(self.norm1(x), route, v0=v0)
        return out if alpha == 1.0 else out * alpha

    def g(self, x, alpha):
        out = self.ffn(self.norm2(x))
        return out if alpha == 1.0 else out * alpha


# ---------------- 6. Bit-Exact Reversible SeqSingleShear Autograd ----------------

class _LatticeReversibleSeqShearV65(torch.autograd.Function):
    """Bit-exact reversible Sequential Single Shear matching Lean `packedAdvance`/`packedInvert`.

    Replay safety contract (fixes M3, M4, M8):
      - Quantizes all block increments through `quantize_checked` (rejects NaN/Inf/overflow).
      - Captures exact device type, autocast enablement, and autocast dtype during forward
        so backward replays under identical numerical precision.
      - Saves all replay-dependent parameters AND buffers (`cos`, `sin`) via
        `ctx.save_for_backward` (zero memory copy; native PyTorch C++ version-counter guard
        immediately raises `RuntimeError` if any parameter/buffer is mutated in-place
        between `forward()` and `backward()`).
      - Writes real observed packing/fallback diagnostics to `stats_out` dict (fixes B2).
    """
    @staticmethod
    def forward(
        ctx, u, v, uq, vq, route, v0, blocks, start_idx, alpha, use_packed, stats_out, fallback_accum, *params
    ):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        dev_type = uq.device.type
        ctx.device_type = dev_type
        ctx.amp_enabled = torch.is_autocast_enabled(dev_type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev_type)
        ctx.has_route = route is not None
        ctx.has_v0 = v0 is not None
        ctx.use_packed = bool(use_packed)
        ctx.stats_out = stats_out
        ctx.fallback_accum = fallback_accum
        ctx.num_grad_params = len(params)

        if use_packed:
            pair = checked_pack_initial_rails(uq, vq)
        else:
            pair = PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=0)

        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                sq = unpack_rail(pair, src_k)
                src_f = v62.dequantize(sq)
                df = block.f(src_f, route, ctx.alpha, v0=v0)
                qf = quantize_checked(df)
                t_f = v62.dequantize(sq + qf)
                dg = block.g(t_f, ctx.alpha)
                qg = quantize_checked(dg)
                pair = update_packed_rail(pair, dst_k, qf + qg, sign=1)

        uq_end = unpack_rail(pair, "u")
        vq_end = unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        u_end = v62.dequantize(uq_end)
        v_end = v62.dequantize(vq_end)

        if stats_out is not None:
            stats_out["packed_end"] = bool(pair.packed)
            stats_out["forward_fallbacks"] = int(pair.fallbacks)
            stats_out["saved_rail_bytes"] = int(rail_storage_bytes(pair))
            stats_out["wide_rail_bytes"] = int(2 * uq_end.numel() * uq_end.element_size())
            stats_out["amp_enabled"] = bool(ctx.amp_enabled)
            stats_out["configured_autocast_dtype"] = str(ctx.amp_dtype)
            stats_out["effective_dtype"] = str(ctx.amp_dtype) if ctx.amp_enabled else "torch.float32"
            stats_out["backward_fallbacks"] = None
        if fallback_accum is not None:
            fallback_accum[0] += int(pair.fallbacks)

        saved = [pair.u, pair.v]
        if pair.packed:
            saved.append(pair.r)
        if route is not None:
            saved.append(route)
        if v0 is not None:
            saved.append(v0)
        # Save replay-dependent parameters & buffers for PyTorch C++ version-counter checks (M8).
        replay_tensors = [p for b in blocks for p in b.parameters()] + [
            buf for b in blocks for buf in b.buffers()
        ]
        ctx.num_prefix_saved = len(saved)
        ctx.save_for_backward(*saved, *params, *replay_tensors)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return u_end, v_end, uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        # Accessing ctx.saved_tensors enforces PyTorch version checks on all replay params & buffers!
        all_saved = ctx.saved_tensors
        prefix = list(all_saved[:ctx.num_prefix_saved])
        params = all_saved[ctx.num_prefix_saved:ctx.num_prefix_saved + ctx.num_grad_params]

        u_raw = prefix.pop(0)
        v_raw = prefix.pop(0)
        r_raw = prefix.pop(0) if ctx.packed_end else None
        pair = PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        route = prefix.pop(0) if ctx.has_route else None
        v0_saved = prefix.pop(0) if ctx.has_v0 else None
        du = torch.zeros(u_raw.shape, device=u_raw.device, dtype=torch.float32) if du is None else du.float()
        dv = torch.zeros(v_raw.shape, device=v_raw.device, dtype=torch.float32) if dv is None else dv.float()
        dv0 = torch.zeros_like(v0_saved, dtype=torch.float32) if ctx.has_v0 else None
        grads = {}

        with torch.no_grad():
            for offset in range(len(ctx.blocks) - 1, -1, -1):
                block = ctx.blocks[offset]
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                sq = unpack_rail(pair, src_k)
                d_dst = du if dst_k == "u" else dv
                b_params = [p for p in block.parameters() if p.requires_grad]

                with torch.enable_grad(), torch.autocast(
                    device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                ):
                    src_in = v62.dequantize(sq).detach().requires_grad_()
                    if ctx.has_v0:
                        v0_in = v0_saved.detach().requires_grad_()
                        df = block.f(src_in, route, ctx.alpha, v0=v0_in)
                    else:
                        v0_in = None
                        df = block.f(src_in, route, ctx.alpha, v0=None)
                    qf = quantize_checked(df.detach())
                    t_in = v62._STE.apply(sq + qf, src_in, df)
                    dg = block.g(t_in, ctx.alpha)
                    qg = quantize_checked(dg.detach())
                    total_inc = df.float() + dg.float()

                pair = update_packed_rail(pair, dst_k, qf + qg, sign=-1)
                inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
                got = torch.autograd.grad(total_inc, inputs, d_dst, allow_unused=True)
                if got[0] is not None:
                    if src_k == "u":
                        du = du + got[0].float()
                    else:
                        dv = dv + got[0].float()
                if ctx.has_v0:
                    if got[1] is not None:
                        dv0 = dv0 + got[1].float()
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(b_params, p_grads):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

        bwd_fb = int(pair.fallbacks - ctx.fallbacks)
        if ctx.stats_out is not None:
            ctx.stats_out["backward_fallbacks"] = bwd_fb
            ctx.stats_out["total_fallbacks"] = int(pair.fallbacks)
        if ctx.fallback_accum is not None:
            ctx.fallback_accum[0] += bwd_fb

        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (
            du, dv, None, None, None, dv0_out, None, None, None, None, None, None,
            *(grads.get(p) for p in params),
        )


# ---------------- 7. Unified Chord v6.5 Model & Clean Ablation Subclasses ----------------

class ChordV65(nn.Module):
    """Unified Lean-verified Chord v6.5 architecture (zero task toggles, zero ptr_drop)."""
    proj_mode = "clos3"
    pointer = True
    default_suffix_orders = 3
    default_conjunctive_keys = True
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
        contextual_keys: bool = False,
        scaled_init: bool = False,
        window: int | None = None,
        chunk_size: int = 32,
        hidden_dim: int | None = None,
        use_lattice_reversible: bool = True,
        alpha: float = 1.0,
        conjunctive_keys: bool | None = None,
        packed_rails: bool | None = None,
        value_residual: bool | None = None,
        delta_lag_keys: bool | None = None,
        suffix_orders: int | None = None,
        delta_solver: str = "triangular",
    ):
        super().__init__()
        if vocab <= 0 or vocab > MAX_VOCAB:
            raise ValueError(
                f"vocab {vocab} must lie in [1, {MAX_VOCAB}] for 14-bit suffix-backoff lanes"
            )
        if max_len >= MAX_SEQ_LEN:
            raise ValueError(f"max_len {max_len} exceeds 20-bit key packing limit {MAX_SEQ_LEN}")
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}")
        so = self.default_suffix_orders if suffix_orders is None else int(suffix_orders)
        if so not in (1, 2, 3):
            raise ValueError(f"suffix_orders must be in {{1, 2, 3}}, got {so}")

        self.vocab = int(vocab)
        self.dim = int(dim)
        self.depth = int(depth)
        self.alpha = float(alpha)
        self.tie_embeddings = bool(tie_embeddings)
        self.use_lattice_reversible = bool(use_lattice_reversible)
        self.conjunctive_keys = (
            self.default_conjunctive_keys if conjunctive_keys is None else bool(conjunctive_keys)
        )
        self.packed_rails = (
            self.default_packed_rails if packed_rails is None else bool(packed_rails)
        )
        self.value_residual = (
            self.default_value_residual if value_residual is None else bool(value_residual)
        )
        self.delta_lag_keys = (
            self.default_delta_lag_keys if delta_lag_keys is None else bool(delta_lag_keys)
        )
        self.suffix_orders = so
        self.window = (16 if contextual_keys else 24) if window is None else int(window)
        self.last_reversible_stats: dict = {}
        self._reversible_fallback_accum: list[int] = [0]
        target_sigma = 0.25 if scaled_init else 0.065

        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            BlockV65(
                dim,
                n_heads,
                max_len,
                self.window,
                contextual_keys,
                self.proj_mode,
                self.pointer,
                chunk_size,
                hidden_dim or 3 * dim,
                delta_solver=delta_solver,
                target_sigma=target_sigma,
                value_residual=self.value_residual,
                conjunctive_keys=self.conjunctive_keys,
                delta_lag_keys=self.delta_lag_keys,
            )
            for _ in range(depth)
        )
        self.norm_f = md.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight
        self.terminal_readout = (
            DeepTerminalCopyReadoutV65(dim, bias_offset=3.0, gamma_init=0.1)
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
                    if isinstance(p, (v62.ClosMonarchLinear, v62.HMonLowRankLinear)):
                        p.reset_balanced(gain=gain)
                    else:
                        nn.init.normal_(p.weight, std=gain / math.sqrt(p.in_features))
                if (scaled_init or contextual_keys) and isinstance(mix.wqkv, v62.ClosMonarchLinear):
                    mix.wqkv.b1.data[1].copy_(mix.wqkv.b1.data[0])
                    mix.wqkv.b2.data[1].copy_(mix.wqkv.b2.data[0])
                    if mix.wqkv.b3 is not None:
                        mix.wqkv.b3.data[1].copy_(mix.wqkv.b3.data[0])

    def optimizer_param_groups(self, base_lr: float, base_wd: float, use_mup: bool = True):
        """Exact k-factor decoupled weight-decay matching (Chord.exact_k_factor_weight_decay).

        Places ALL normalization weights (including 2D `PerHeadRMSNorm.weight`), pointer
        `bias_table` (shape (3, 2)), scalar `gamma`, and all 1D/bias parameters into
        `weight_decay = 0.0` in BOTH `use_mup=True` and `use_mup=False` modes.
        Stores `monarch_factors` and `base_wd` on factored groups so schedulers can
        recompute exact per-step k-factor WD as LR varies (`exact_k_factor_wd`).
        """
        no_decay_ids = set()
        for mod in self.modules():
            if isinstance(mod, SuffixCopyPointerV65):
                no_decay_ids.add(id(mod.bias_table))
            elif isinstance(mod, DeepTerminalCopyReadoutV65):
                no_decay_ids.add(id(mod.gamma))
            elif isinstance(mod, (md.RMSNorm, v63.PerHeadRMSNorm, nn.LayerNorm)):
                for p in mod.parameters():
                    no_decay_ids.add(id(p))

        if not use_mup:
            decay, no_decay = [], []
            for p in self.parameters():
                if not p.requires_grad:
                    continue
                if p.ndim < 2 or id(p) in no_decay_ids:
                    no_decay.append(p)
                else:
                    decay.append(p)
            return [
                {
                    "params": decay, "lr": base_lr, "weight_decay": base_wd,
                    "lr_mult": 1.0, "monarch_factors": 1, "base_wd": base_wd,
                },
                {
                    "params": no_decay, "lr": base_lr, "weight_decay": 0.0,
                    "lr_mult": 1.0, "monarch_factors": 1, "base_wd": 0.0,
                },
            ]

        special_ids = set()
        buckets = {}
        for mod in self.modules():
            if isinstance(mod, v62.ClosMonarchLinear):
                lr_mult = float(mod.mu_p_lr_mult())
                k = int(mod.factors)
                wd_leg = exact_k_factor_wd(base_lr, base_wd, k, lr_mult)
                key = (k, round(lr_mult, 12))
                for p in mod.parameters():
                    if p.requires_grad:
                        special_ids.add(id(p))
                        buckets.setdefault(key, [lr_mult, wd_leg, []])[2].append(p)
            elif isinstance(mod, v62.HMonLowRankLinear):
                k = 2
                wd_leg = exact_k_factor_wd(base_lr, base_wd, k, 1.0)
                key = (k, 1.0)
                for p in (mod.u.weight, mod.v.weight):
                    if p.requires_grad:
                        special_ids.add(id(p))
                        buckets.setdefault(key, [1.0, wd_leg, []])[2].append(p)

        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in special_ids:
                continue
            if p.ndim < 2 or id(p) in no_decay_ids:
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [
            {
                "params": decay, "lr": base_lr, "weight_decay": base_wd,
                "lr_mult": 1.0, "monarch_factors": 1, "base_wd": base_wd,
            },
            {
                "params": no_decay, "lr": base_lr, "weight_decay": 0.0,
                "lr_mult": 1.0, "monarch_factors": 1, "base_wd": 0.0,
            },
        ]
        for (k, _), (lr_mult, wd_leg, params) in sorted(buckets.items()):
            groups.append({
                "params": params,
                "lr": base_lr * lr_mult,
                "weight_decay": wd_leg,
                "lr_mult": lr_mult,
                "monarch_factors": k,
                "base_wd": base_wd,
            })
        return groups

    def qkvo_parameters(self) -> int:
        return sum(md.count_params(b.mixer.wqkv) + md.count_params(b.mixer.wo) for b in self.blocks)

    def pointer_parameters(self) -> int:
        total = 0
        for b in self.blocks:
            if b.mixer.pointer is not None:
                total += md.count_params(b.mixer.pointer)
        if self.terminal_readout is not None:
            total += md.count_params(self.terminal_readout)
        return total

    def _compute_v0(self, ids: torch.Tensor):
        if not self.value_residual:
            return None
        emb = self.emb(ids)
        x0 = self.blocks[0].norm1(v62._STE.apply(quantize_checked(emb), emb, None))
        _, _, v0 = self.blocks[0].mixer.wqkv(x0).chunk(3, dim=-1)
        return v0

    def states(self, ids: torch.Tensor, stop: int | None = None) -> ChordState:
        _check_ids_tensor(ids)
        x = self.emb(ids)
        q = quantize_checked(x)
        rail = v62._STE.apply(q, x, None)
        route = (
            suffix_backoff_plan(ids, max_order=self.suffix_orders, validate_ids=False)
            if self.pointer
            else None
        )
        return self.advance(ChordState(rail, rail.clone(), q, q.clone(), ids, route), stop=stop)

    def reset_reversible_counters(self) -> None:
        self._reversible_fallback_accum = [0]
        self.last_reversible_stats = {}

    def get_reversible_fallbacks(self) -> int:
        return int(self._reversible_fallback_accum[0])

    def advance(self, state: ChordState, start: int = 0, stop: int | None = None) -> ChordState:
        blocks = self.blocks if start == 0 and stop is None else self.blocks[start:stop]
        u, v, uq, vq, ids, route = state
        if self.pointer and blocks and route is None:
            raise ValueError("Pointer-enabled advance() requires a non-None packed route in state.slots")
        v0 = self._compute_v0(ids) if (self.value_residual and blocks) else None
        if self.use_lattice_reversible and torch.is_grad_enabled() and blocks:
            stats = {}
            self.last_reversible_stats = stats
            bparams = [p for b in blocks for p in b.parameters() if p.requires_grad]
            u, v, uq, vq = _LatticeReversibleSeqShearV65.apply(
                u, v, uq, vq, route, v0, blocks, start, self.alpha, self.packed_rails,
                stats, self._reversible_fallback_accum, *bparams
            )
        else:
            for offset, block in enumerate(blocks):
                idx = start + offset
                if idx % 2 == 0:
                    df = block.f(v, route, self.alpha, v0=v0)
                    qf = quantize_checked(df)
                    t = v62._STE.apply(vq + qf, v, df)
                    dg = block.g(t, self.alpha)
                    qg = quantize_checked(dg)
                    uq = uq + qf + qg
                    u = v62._STE.apply(uq, u, df.float() + dg.float())
                else:
                    df = block.f(u, route, self.alpha, v0=v0)
                    qf = quantize_checked(df)
                    t = v62._STE.apply(uq + qf, u, df)
                    dg = block.g(t, self.alpha)
                    qg = quantize_checked(dg)
                    vq = vq + qf + qg
                    v = v62._STE.apply(vq, v, df.float() + dg.float())
        return ChordState(u, v, uq, vq, ids, route)

    @torch.no_grad()
    def invert(
        self,
        uq: torch.Tensor,
        vq: torch.Tensor,
        ids: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        start: int = 0,
        stop: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact modular inverse matching Lean `packedInvert` under identical route & precision.

        Raises `ValueError` if required routing metadata (`ids` or packed `slots`) or
        value-residual `ids` are omitted or malformed (fixes M2). Callers must invoke
        `invert()` under the exact same autocast precision context as `advance()`.
        """
        blocks = self.blocks[start:stop]
        if self.pointer and blocks:
            if slots is None and ids is None:
                raise ValueError(
                    "Pointer-enabled invert() requires either `ids` or packed `slots` route"
                )
            if slots is None:
                route = suffix_backoff_plan(ids, max_order=self.suffix_orders, validate_ids=True)
            else:
                validate_route(slots, uq.size(0), uq.size(1), max_order=self.suffix_orders)
                if ids is not None:
                    expected = suffix_backoff_plan(ids, max_order=self.suffix_orders, validate_ids=True)
                    if not torch.equal(slots.to(torch.int64), expected):
                        raise ValueError(
                            "Supplied `slots` route does not match `suffix_backoff_plan(ids)`"
                        )
                route = slots
        else:
            route = slots

        if self.value_residual and blocks and ids is None:
            raise ValueError("Value-residual invert() requires `ids`")
        v0 = self._compute_v0(ids) if (self.value_residual and blocks) else None

        for offset in range(len(blocks) - 1, -1, -1):
            block = blocks[offset]
            idx = start + offset
            if idx % 2 == 0:
                df = block.f(v62.dequantize(vq), route, self.alpha, v0=v0)
                qf = quantize_checked(df)
                dg = block.g(v62.dequantize(vq + qf), self.alpha)
                uq = uq - qf - quantize_checked(dg)
            else:
                df = block.f(v62.dequantize(uq), route, self.alpha, v0=v0)
                qf = quantize_checked(df)
                dg = block.g(v62.dequantize(uq + qf), self.alpha)
                vq = vq - qf - quantize_checked(dg)
        return uq, vq

    def read(self, state: ChordState, positions=None) -> torch.Tensor:
        if self.terminal_readout is None or state.slots is None:
            x = v62._select((state.u + state.v) * 0.5, positions)
            return self.head(self.norm_f(x))
        h_full = self.norm_f((state.u + state.v) * 0.5)
        logits = self.head(v62._select(h_full, positions))
        return self.terminal_readout(logits, h_full, state.ids, state.slots, positions=positions)

    def forward(self, ids: torch.Tensor, positions=None) -> torch.Tensor:
        return self.read(self.states(ids), positions)


class ChordV65_NoPtr(ChordV65):
    """Ablation Arm B: Identical ChordV65 with pointer disabled (bit-identical shared init)."""
    pointer = False


class ChordV65_LagDelta(ChordV65):
    """Ablation Arm E (Stage 4): ChordV65 + explicit lag-1 Delta write alignment."""
    default_delta_lag_keys = True


class ChordV65_NoPtr_LagDelta(ChordV65):
    """Isolated backbone ablation: ChordV65_NoPtr + explicit lag-1 Delta write alignment."""
    pointer = False
    default_delta_lag_keys = True


class ChordV65_UnigramNull(ChordV65):
    """Ablation Arm C: Masked-null deep readout with unigram-only (m=1) routing."""
    default_suffix_orders = 1


VARIANTS = (
    ChordV65,
    ChordV65_NoPtr,
    ChordV65_LagDelta,
    ChordV65_NoPtr_LagDelta,
    ChordV65_UnigramNull,
)


# ---------------- 8. Comprehensive Lean-to-PyTorch Conformance Self-Tests ----------------

def _test_suffix_planner(device):
    # 1. Lean concrete witnesses: fuzzyCollisionEpisode & controlledScoringEpisode
    fuzzy = torch.tensor(
        [[1, 2, 3, 10, 4, 2, 3, 11, 5, 2, 3, 12, 1, 2, 3]], dtype=torch.long, device=device
    )
    rf = suffix_backoff_plan(fuzzy, validate_ids=True)
    rf_ref = suffix_backoff_spec_ref(fuzzy)
    assert torch.equal(rf, rf_ref), "fuzzyCollisionEpisode mismatch vs spec"
    sf, mf = unpack_route(rf)
    assert sf[0, 14].tolist() == [3, 11] and mf[0, 14].tolist() == [3, 2]

    ctrl = torch.tensor(
        [[1, 2, 3, 10, 4, 2, 3, 11, 1, 2, 3]], dtype=torch.long, device=device
    )
    rc = suffix_backoff_plan(ctrl, validate_ids=True)
    rc_ref = suffix_backoff_spec_ref(ctrl)
    assert torch.equal(rc, rc_ref), "controlledScoringEpisode mismatch vs spec"
    sc, mc = unpack_route(rc)
    assert sc[0, 10].tolist() == [3, 7] and mc[0, 10].tolist() == [3, 2]

    # 2. Exhaustive binary sequences of lengths 1..7
    for n in range(1, 8):
        seqs = [[(mask >> i) & 1 for i in range(n)] for mask in range(1 << n)]
        t_ids = torch.tensor(seqs, dtype=torch.long, device=device)
        for mo in (1, 2, 3):
            assert torch.equal(suffix_backoff_plan(t_ids, max_order=mo), suffix_backoff_spec_ref(t_ids, max_order=mo))

    # 3. Random edge cases across N in {0,1,2,3,4,7,15,64}, B=0, non-contiguous, V up to MAX_VOCAB
    gen = torch.Generator().manual_seed(2026)
    empty_b = torch.empty((0, 8), dtype=torch.long, device=device)
    assert suffix_backoff_plan(empty_b).shape == (0, 8, 2)
    noncontig = torch.randint(0, 16, (10, 6), generator=gen, dtype=torch.long).to(device).t()
    assert not noncontig.is_contiguous()
    assert torch.equal(suffix_backoff_plan(noncontig), suffix_backoff_spec_ref(noncontig))

    for n in (0, 1, 2, 3, 4, 7, 15, 64):
        for vocab in (2, 16, 4096, 8192, MAX_VOCAB):
            x = torch.randint(0, vocab, (4, n), generator=gen, dtype=torch.long).to(device)
            if n >= 3:
                x[0, 0] = vocab - 1
                x[0, n - 1] = vocab - 1
            for mo in (1, 2, 3):
                assert torch.equal(suffix_backoff_plan(x, max_order=mo), suffix_backoff_spec_ref(x, max_order=mo))

    # 4. Unsigned integer dtype support (`uint8/uint16/uint32/uint64`, m1) + guard rejections
    for u_dtype in (torch.uint8, torch.uint16, torch.uint32, torch.uint64):
        u_ids = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 2, 3]], dtype=u_dtype, device=device)
        assert torch.equal(suffix_backoff_plan(u_ids), suffix_backoff_spec_ref(u_ids))
    # Out-of-range uint16 (MAX_VOCAB) & huge uint64 (>= 2^63) MUST be rejected with ValueError
    for bad_u in (
        torch.tensor([[0, MAX_VOCAB, 0]], dtype=torch.uint16, device=device),
        torch.tensor([[0, (1 << 63) + 5, 0]], dtype=torch.uint64, device=device),
    ):
        raised = False
        try:
            suffix_backoff_plan(bad_u, validate_ids=True)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for out-of-range {bad_u.dtype}"

    for bad, exc in (
        (torch.tensor([[0, MAX_VOCAB, 0]], dtype=torch.long, device=device), ValueError),
        (torch.tensor([[-1, 0, 1]], dtype=torch.long, device=device), ValueError),
        (torch.tensor([[-0.2, 1.0, 0.0]], dtype=torch.float32, device=device), TypeError),
        (torch.tensor([[True, False, True]], dtype=torch.bool, device=device), TypeError),
    ):
        raised = False
        try:
            suffix_backoff_plan(bad, validate_ids=True)
        except exc:
            raised = True
        assert raised, f"Expected {exc.__name__} for {bad.dtype}/{bad.tolist()}"

    return {"fuzzy_t14": [sf[0, 14].tolist(), mf[0, 14].tolist()], "exhaustive_bin_1_7": "PASS", "guards": "PASS"}


def _test_param_delta():
    m64_mad = v64.ChordV64_Full(16, 128, 2, 4, 144, tie_embeddings=False)
    m65_mad = ChordV65(16, 128, 2, 4, 144, tie_embeddings=False)
    d_mad = md.count_params(m65_mad) - md.count_params(m64_mad)
    assert d_mad == 272 and m65_mad.pointer_parameters() == 790

    m64_prose = v64.ChordV64_Full(4096, 256, 6, 4, 1024, tie_embeddings=True)
    m65_prose = ChordV65(4096, 256, 6, 4, 1024, tie_embeddings=True)
    d_prose = md.count_params(m65_prose) - md.count_params(m64_prose)
    assert d_prose == 548 and md.count_params(m65_prose) == 2_129_250 and m65_prose.pointer_parameters() == 3_634
    return {"mad_delta": d_mad, "prose_delta": d_prose, "prose_total_params": md.count_params(m65_prose)}


def _test_pointer_math_and_autograd(device):
    # 1. Initialization priors (Astra §3.1B): 4.74%, 0.67%, 4.74%, 26.89%
    with torch.no_grad():
        x_zero = torch.zeros(1, 5, 8, device=device)
        ptr_ne = SuffixCopyPointerV65(dim=8, bias_offset=0.0).to(device)
        ptr_ne.keep.bias.fill_(50.0)
        r0 = torch.full((1, 5, 2), -1, dtype=torch.long, device=device)
        assert float(ptr_ne.weights(x_zero, r0).abs().max()) == 0.0
        for m in (1, 2, 3):
            r1 = torch.full((1, 5, 2), -1, dtype=torch.long, device=device)
            r1[0, 4, 0] = (m << PACK_BITS) | 2
            w1 = ptr_ne.weights(x_zero, r1)[0, 4]
            assert abs(float(w1[0]) - (1.0 / (1.0 + math.exp(3.0)))) < 1e-6 and float(w1[1]) == 0.0
        for m, target_logit in ((1, -5.0), (2, -3.0), (3, -1.0)):
            r2 = torch.full((1, 5, 2), -1, dtype=torch.long, device=device)
            r2[0, 4, 0] = (m << PACK_BITS) | 3
            r2[0, 4, 1] = (m << PACK_BITS) | 1
            w2 = ptr_ne.weights(x_zero, r2)[0, 4]
            assert abs(float(w2.sum()) - (1.0 / (1.0 + math.exp(-target_logit)))) < 1e-6

    # 2. Both extreme POSITIVE (+50) AND extreme NEGATIVE (-50) logit stability
    for offset in (50.0, -50.0):
        ptr_ext = SuffixCopyPointerV65(dim=4, bias_offset=offset).to(device)
        x_ext = torch.randn(2, 10, 4, device=device, requires_grad=True)
        ids_ext = torch.randint(0, 3, (2, 10), device=device)
        rt_ext = suffix_backoff_plan(ids_ext)
        out_ext = ptr_ext(x_ext, rt_ext)
        out_ext.pow(2).sum().backward()
        assert torch.isfinite(out_ext).all() and torch.isfinite(x_ext.grad).all()
        for p in ptr_ext.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # 3. Exact scalar-loop forward & backward parity for SuffixCopyPointerV65
    torch.manual_seed(7)
    d = 6
    ptr_cmp = SuffixCopyPointerV65(dim=d).to(device)
    with torch.no_grad():
        ptr_cmp.keep.weight.normal_(std=0.4)
        ptr_cmp.keep.bias.fill_(1.2)
        ptr_cmp.read.weight.normal_(std=0.4)
        ptr_cmp.bias_table.normal_(std=0.5)
    ids_cmp = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 2, 3, 1]], dtype=torch.long, device=device)
    rt_cmp = suffix_backoff_plan(ids_cmp)
    x_a = torch.randn(1, 10, d, device=device, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    y_vec = ptr_cmp(x_a, rt_cmp)
    slots_l, lens_l = unpack_route(rt_cmp)
    keep_b = ptr_cmp.keep(x_b).squeeze(-1).sigmoid()
    log_k = keep_b.clamp_min(1e-6).log()
    outs_ref = []
    for t in range(10):
        s0, s1 = int(slots_l[0, t, 0]), int(slots_l[0, t, 1])
        m0, m1 = int(lens_l[0, t, 0]), int(lens_l[0, t, 1])
        if s0 < 0:
            outs_ref.append(torch.zeros(d, device=device))
            continue
        c_idx = 1 if s1 >= 0 else 0

        def score_one(s, m):
            base = (ptr_cmp.read.weight[0] * x_b[0, t]).sum() + ptr_cmp.bias_table[m - 1, c_idx]
            if t >= m and s >= m + 1:
                return base + (x_b[0, t - m] * x_b[0, s - 1 - m]).sum() / float(d)
            return base

        def erase_one(s):
            return log_k[0, s + 1:t + 1].sum().clamp(-30.0, 0.0).exp()

        if s1 < 0:
            outs_ref.append((torch.sigmoid(score_one(s0, m0)) * erase_one(s0)) * x_b[0, s0])
        else:
            a0, a1 = score_one(s0, m0), score_one(s1, m1)
            probs = F.softmax(torch.stack((a0.new_zeros(()), a0, a1)), dim=0)
            outs_ref.append(
                (probs[1] * erase_one(s0)) * x_b[0, s0] + (probs[2] * erase_one(s1)) * x_b[0, s1]
            )
    y_ref = torch.stack(outs_ref, dim=0).unsqueeze(0)
    assert float((y_vec - y_ref).detach().abs().max()) < 1e-6
    g_out = torch.randn_like(y_vec)
    (y_vec * g_out).sum().backward()
    grad_a = x_a.grad.clone()
    pgrads_a = {n: p.grad.clone() for n, p in ptr_cmp.named_parameters()}
    ptr_cmp.zero_grad(set_to_none=True)
    (y_ref * g_out).sum().backward()
    assert float((grad_a - x_b.grad).abs().max()) < 1e-6
    for n, p in ptr_cmp.named_parameters():
        assert float((pgrads_a[n] - p.grad).abs().max()) < 1e-6

    # 4. Exact Lean `HasFDerivAt` gradient conformance on `v65DeepBonusAtQuery`:
    #    (a) Interior branch (`v65_deepBonus_actual_fderiv_interior`)
    rd = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd.scorer.read.weight.copy_(torch.tensor([[0.7, -0.3]], device=device))
        rd.scorer.keep.weight.copy_(torch.tensor([[0.4, 0.5]], device=device))
        rd.scorer.keep.bias.fill_(0.2)
        rd.scorer.bias_table.zero_()
    ids_i = torch.tensor([[0, 0, 0]], dtype=torch.long, device=device)  # t=2 -> slot=1, m=1
    rt_i = suffix_backoff_plan(ids_i)
    h_i = torch.tensor([[[0.1, -0.2], [0.3, 0.4], [0.5, -0.1]]], device=device, requires_grad=True)
    out_i = rd(torch.zeros(1, 3, 2, device=device), h_i, ids_i, rt_i)
    out_i[0, 2, 0].backward()
    with torch.no_grad():
        ht, wr, wk = h_i[0, 2], rd.scorer.read.weight[0], rd.scorer.keep.weight[0]
        pi_v = torch.sigmoid((wr * ht).sum())
        kt_v = torch.sigmoid((wk * ht).sum() + rd.scorer.keep.bias[0])
        expected_grad = kt_v * (pi_v * (1.0 - pi_v) * wr + pi_v * (1.0 - kt_v) * wk)
    assert float((h_i.grad[0, 2] - expected_grad).abs().max()) < 1e-6

    #    (b) Saturated keep floor (`v65_deepBonus_saturated_keep_diverges_from_smooth` +
    #        nonzero read-channel grad `v65_deepBonus_actual_fderiv_keep_saturated`)
    rd_sat = DeepTerminalCopyReadoutV65(dim=1, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd_sat.scorer.read.weight.zero_()
        rd_sat.scorer.keep.weight.fill_(1.0)
        rd_sat.scorer.keep.bias.fill_(-math.log(99_999_999.0))
        rd_sat.scorer.bias_table.zero_()
    h_sat = torch.zeros(1, 3, 1, device=device, requires_grad=True)
    rd_sat(torch.zeros(1, 3, 1, device=device), h_sat, ids_i, rt_i)[0, 2, 0].backward()
    assert float(h_sat.grad[0, 2].abs().max()) == 0.0
    # Now with w_r = 1.0 under the same saturated keep floor: read grad = 1e-6 * 0.25 = 2.5e-7
    with torch.no_grad():
        rd_sat.scorer.read.weight.fill_(1.0)
    h_sat2 = torch.zeros(1, 3, 1, device=device, requires_grad=True)
    rd_sat(torch.zeros(1, 3, 1, device=device), h_sat2, ids_i, rt_i)[0, 2, 0].backward()
    assert abs(float(h_sat2.grad[0, 2, 0]) - 2.5e-7) / 2.5e-7 < 1e-4

    #    (c) Saturated log-sum `< -30` (`v65_deepBonus_actual_fderiv_logsum_saturated`)
    rd_ls = DeepTerminalCopyReadoutV65(dim=1, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd_ls.scorer.read.weight.fill_(1.0)
        rd_ls.scorer.keep.weight.fill_(1.0)
        rd_ls.scorer.keep.bias.fill_(-12.0)
        rd_ls.scorer.bias_table.zero_()
    ids_ls = torch.tensor([[0, 1, 2, 3, 0]], dtype=torch.long, device=device)
    rt_ls = suffix_backoff_plan(ids_ls)
    h_ls = torch.zeros(1, 5, 1, device=device, requires_grad=True)
    rd_ls(torch.zeros(1, 5, 4, device=device), h_ls, ids_ls, rt_ls)[0, 4, 1].backward()
    expected_ls = math.exp(-30.0) * 0.25
    assert abs(float(h_ls.grad[0, 4, 0]) - expected_ls) / expected_ls < 1e-4

    #    (d) ALL 4 branches of `v65_deepBonus_actual_zero_cases` (empty plan, non-match, gamma=0, w_r=w_k=0 on 2-slot)
    ids_2s = torch.tensor([[1, 2, 1, 3, 1]], dtype=torch.long, device=device)  # t=4 -> slots [3, 1], tokens [3, 2]
    rt_2s = suffix_backoff_plan(ids_2s)
    # Branch 1: empty plan (t=1 has no candidates)
    rd_z = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd_z.scorer.read.weight.fill_(0.5)
        rd_z.scorer.keep.weight.fill_(0.5)
        rd_z.scorer.keep.bias.fill_(0.0)
    h_z1 = torch.randn(1, 5, 2, device=device, requires_grad=True)
    rd_z(torch.zeros(1, 5, 5, device=device), h_z1, ids_2s, rt_2s)[0, 1, 2].backward()
    assert float(h_z1.grad.abs().max()) == 0.0
    # Branch 2: non-matching target (token 4 matches neither slot 3 nor slot 1)
    h_z2 = torch.randn(1, 5, 2, device=device, requires_grad=True)
    rd_z(torch.zeros(1, 5, 5, device=device), h_z2, ids_2s, rt_2s)[0, 4, 4].backward()
    assert float(h_z2.grad.abs().max()) == 0.0
    # Branch 3: gamma == 0
    with torch.no_grad():
        rd_z.gamma.zero_()
    h_z3 = torch.randn(1, 5, 2, device=device, requires_grad=True)
    rd_z(torch.zeros(1, 5, 5, device=device), h_z3, ids_2s, rt_2s)[0, 4, 3].backward()
    assert float(h_z3.grad.abs().max()) == 0.0
    # Branch 4: w_r = w_k = 0 current-query H_4 grad vanishes on 2-slot plan
    with torch.no_grad():
        rd_z.gamma.fill_(1.0)
        rd_z.scorer.read.weight.zero_()
        rd_z.scorer.keep.weight.zero_()
    h_z4 = torch.randn(1, 5, 2, device=device, requires_grad=True)
    rd_z(torch.zeros(1, 5, 5, device=device), h_z4, ids_2s, rt_2s)[0, 4, 3].backward()
    assert float(h_z4.grad[0, 4].abs().max()) == 0.0

    #    (e) Duplicate vocabulary target accumulation (`ids[s_1] == ids[s_2] == v`)
    ids_dup = torch.tensor([[1, 2, 1, 2, 1]], dtype=torch.long, device=device)  # t=4 -> slots [3, 1], both token 2!
    rt_dup = suffix_backoff_plan(ids_dup)
    rd_dup = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=2.0).to(device)
    with torch.no_grad():
        rd_dup.scorer.keep.bias.fill_(50.0)
        h_dup = torch.zeros(1, 5, 2, device=device)
        w_dup = rd_dup.scorer.weights(h_dup, rt_dup)[0, 4]
        out_dup = rd_dup(torch.zeros(1, 5, 4, device=device), h_dup, ids_dup, rt_dup)[0, 4, 2]
        assert abs(float(out_dup) - 2.0 * float(w_dup.sum())) < 1e-6

    #    (f) Preceding-context derivative = 1/8 = 0.125 even when w_r = w_k = 0
    rd_pc = DeepTerminalCopyReadoutV65(dim=1, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd_pc.scorer.read.weight.zero_()
        rd_pc.scorer.keep.weight.zero_()
        rd_pc.scorer.keep.bias.zero_()
        rd_pc.scorer.bias_table.zero_()
    ids_pc = torch.tensor([[1, 0, 2, 0]], dtype=torch.long, device=device)
    rt_pc = suffix_backoff_plan(ids_pc)
    h_pc = torch.tensor([[[0.0], [0.0], [1.0], [0.0]]], device=device, requires_grad=True)
    rd_pc(torch.zeros(1, 4, 3, device=device), h_pc, ids_pc, rt_pc)[0, 3, 2].backward()
    assert float(h_pc.grad[0, 3, 0]) == 0.0 and abs(float(h_pc.grad[0, 0, 0]) - 0.125) < 1e-6

    #    (g) Realizable V=2 nonzero CE copy-pullback witness with W_head = 0
    rd_ce = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=1.0).to(device)
    with torch.no_grad():
        rd_ce.scorer.read.weight.copy_(torch.tensor([[1.0, 0.0]], device=device))
        rd_ce.scorer.keep.weight.zero_()
        rd_ce.scorer.keep.bias.zero_()
        rd_ce.scorer.bias_table.zero_()
    h_ce = torch.zeros(1, 3, 2, device=device, requires_grad=True)
    logits_ce = rd_ce(torch.zeros(1, 3, 2, device=device), h_ce, ids_i, rt_i)
    F.cross_entropy(logits_ce[0, 2:3], torch.tensor([0], device=device)).backward()
    p0 = float(F.softmax(logits_ce[0, 2].detach(), dim=-1)[0])
    assert abs(float(h_ce.grad[0, 2, 0]) - (p0 - 1.0) * 0.125) < 1e-6

    # 5. Full Lean prediction-separation & defeat witnesses (`SuffixPointerV65.lean:2074,2316,2417`)
    #    Exercising ACTUAL `ChordV64_Full.forward()` / `ChordV65.forward()` / `ChordV65.read()` paths (fixes R3-5).
    with torch.no_grad():
        fuzzy = torch.tensor([[1, 2, 3, 10, 4, 2, 3, 11, 5, 2, 3, 12, 1, 2, 3]], device=device)
        ctrl = torch.tensor([[1, 2, 3, 10, 4, 2, 3, 11, 1, 2, 3]], device=device)
        conf = torch.tensor([[1, 2, 3, 10, 1, 2, 3, 12, 1, 2, 3]], device=device)

        slots64_f = v63.last_2_successors_guarded(fuzzy)
        slots64_c = v63.last_2_successors_guarded(ctrl)
        rt_f = suffix_backoff_plan(fuzzy)
        rt_c = suffix_backoff_plan(ctrl)
        rt_conf = suffix_backoff_plan(conf)
        assert slots64_f[0, 14].tolist() == [11, 7]  # true target slot 3 evicted in v6.4!
        assert unpack_route(rt_f)[0][0, 14].tolist() == [3, 11]
        assert set(slots64_c[0, 10].tolist()) == {3, 7} and unpack_route(rt_c)[0][0, 10].tolist() == [3, 7]
        assert unpack_route(rt_conf)[0][0, 10].tolist() == [7, 3]
        assert unpack_route(rt_conf)[1][0, 10].tolist() == [3, 3]

        # Actual `ChordV64_Full` configured with exact Lean `ImplementationDerived` parameters:
        # E0=0, baseLogit=0, readWeight64=0, keep64=9/10, boost64=1.0 (`v64CopyBoost` applies 4 * boost64 * w).
        m64 = v64.ChordV64_Full(
            vocab=16, dim=8, depth=2, n_heads=2, max_len=32, tie_embeddings=False
        ).to(device).eval()
        m64.emb.weight.zero_()
        m64.head.weight.zero_()
        m64.blocks[0].mixer.pointer.read.weight.zero_()
        m64.blocks[0].mixer.pointer.keep.weight.zero_()
        m64.blocks[0].mixer.pointer.keep.bias.fill_(math.log(9.0))
        m64.boost.fill_(1.0)

        # Actual `ChordV65` configured with exact Lean `ImplementationDerived` parameters:
        # E0=0, baseLogit=0, readWeight65=0, keep65=9/10, gamma=1.0, B65(m=3)=2.0, B65(m<3)=0.0.
        m65 = ChordV65(
            vocab=16, dim=8, depth=2, n_heads=2, max_len=32, tie_embeddings=False
        ).to(device).eval()
        m65.emb.weight.zero_()
        m65.head.weight.zero_()
        m65.terminal_readout.bias_offset = 0.0
        m65.terminal_readout.gamma.fill_(1.0)
        m65.terminal_readout.scorer.read.weight.zero_()
        m65.terminal_readout.scorer.keep.weight.zero_()
        m65.terminal_readout.scorer.keep.bias.fill_(math.log(9.0))
        m65.terminal_readout.scorer.bias_table.copy_(
            torch.tensor([[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]], device=device)
        )

        # (a) Actual v6.4 vs v6.5 eviction separation on `fuzzyCollisionEpisode` (t=14: v6.4 -> 12, v6.5 -> 10)
        logits64_f = m64(fuzzy)
        logits65_f = m65(fuzzy)
        assert int(logits64_f[0, 14].argmax()) == 12 and float(logits64_f[0, 14, 10]) == 0.0
        assert abs(float(logits64_f[0, 14, 12]) - 4.0 * 0.5 * (0.9 ** 3)) < 1e-5
        assert int(logits65_f[0, 14].argmax()) == 10
        assert float(logits65_f[0, 14, 10]) > float(logits65_f[0, 14, 12])

        # (b) Actual v6.4 vs v6.5 controlled same-candidate separation (`controlledScoringEpisode`, t=10: v6.4 -> 11, v6.5 -> 10)
        logits64_c = m64(ctrl)
        logits65_c = m65(ctrl)
        assert int(logits64_c[0, 10].argmax()) == 11
        assert abs(float(logits64_c[0, 10, 11]) - 4.0 * 0.5 * (0.9 ** 3)) < 1e-5
        assert float(logits64_c[0, 10, 10]) < float(logits64_c[0, 10, 11])
        assert int(logits65_c[0, 10].argmax()) == 10
        assert float(logits65_c[0, 10, 11]) < float(logits65_c[0, 10, 10])

        # (c) All three EXACT Lean `v65_defeated_counterexamples` (`SuffixPointerV65.lean:2417-2685`):
        #   1. Conflicting newer trigram `conflictEp` at t=10 with B65=0, keep65=9/10 -> predicts 12 (> 10)
        m65.terminal_readout.scorer.bias_table.zero_()
        logits65_conf = m65(conf)
        assert int(logits65_conf[0, 10].argmax()) == 12
        assert float(logits65_conf[0, 10, 10]) < float(logits65_conf[0, 10, 12])

        #   2. State-derived aggressive erasure (`H 4 = (1, 0)` -> `keep65 4 = 1/1000`, `keep65_other = 9/10`,
        #      `B65(m=3) = 1.0`, `B65(m<3) = 0.0`) on `controlledScoringEpisode` at t=10 defeats positive
        #      score margin (`a_3 = 1 > a_7 = 0`) -> predicts 11 (> 10).
        rd_er = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=1.0).to(device)
        rd_er.scorer.read.weight.zero_()
        rd_er.scorer.keep.weight.copy_(torch.tensor([[-math.log(999.0) - math.log(9.0), 0.0]], device=device))
        rd_er.scorer.keep.bias.fill_(math.log(9.0))
        rd_er.scorer.bias_table.copy_(torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], device=device))
        h_er = torch.zeros(1, 11, 2, device=device)
        h_er[0, 4, 0] = 1.0
        k_er = torch.sigmoid(rd_er.scorer.keep(h_er)).squeeze(-1)
        assert abs(float(k_er[0, 4]) - 1e-3) < 1e-6
        for s_idx in range(11):
            if s_idx != 4:
                assert abs(float(k_er[0, s_idx]) - 0.9) < 1e-6
        # Verify positive score margin in favor of slot 3 (`a_3 = 1.0 > a_7 = 0.0`), yet erasure flips winner to 11!
        l_er = rd_er(torch.zeros(1, 11, 16, device=device), h_er, ctrl, rt_c)
        assert int(l_er[0, 10].argmax()) == 11
        assert float(l_er[0, 10, 10]) < float(l_er[0, 10, 11])
        # Also verify the exact same witness through ACTUAL `ChordV65.read()` with exact RMSNorm eps compensation!
        m65.norm_f.weight.fill_(math.sqrt(1.0 / 8.0 + m65.norm_f.eps))
        m65.terminal_readout.scorer.keep.weight.zero_()
        m65.terminal_readout.scorer.keep.weight[0, 0] = -math.log(999.0) - math.log(9.0)
        m65.terminal_readout.scorer.keep.bias.fill_(math.log(9.0))
        m65.terminal_readout.scorer.bias_table.copy_(
            torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], device=device)
        )
        u_er8 = torch.zeros(1, 11, 8, device=device)
        u_er8[0, 4, 0] = 1.0
        h_er8 = m65.norm_f(u_er8)
        assert abs(float(h_er8[0, 4, 0]) - 1.0) < 1e-6
        k_er8 = torch.sigmoid(m65.terminal_readout.scorer.keep(h_er8)).squeeze(-1)
        assert abs(float(k_er8[0, 4]) - 1e-3) < 1e-6
        q_er8 = quantize_checked(u_er8)
        st_er8 = ChordState(u_er8, u_er8.clone(), q_er8, q_er8.clone(), ctrl, rt_c)
        l65_er = m65.read(st_er8)
        assert int(l65_er[0, 10].argmax()) == 11
        assert float(l65_er[0, 10, 10]) < float(l65_er[0, 10, 11])

        #   3. Strict adverse base margin `baseLogit 10 + gamma < baseLogit 11` on `controlledScoringEpisode`
        #      at t=10 defeats `forward65` -> predicts 11 (> 10).
        rd_adv = DeepTerminalCopyReadoutV65(dim=2, bias_offset=0.0, gamma_init=1.0).to(device)
        rd_adv.scorer.read.weight.zero_()
        rd_adv.scorer.keep.weight.zero_()
        rd_adv.scorer.keep.bias.fill_(math.log(9.0))
        rd_adv.scorer.bias_table.copy_(torch.tensor([[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]], device=device))
        base_adv = torch.zeros(1, 11, 16, device=device)
        base_adv[0, 10, 11] = 1.5  # baseLogit[10] + gamma = 1.0 < 1.5 = baseLogit[11]
        l_def = rd_adv(base_adv, torch.zeros(1, 11, 2, device=device), ctrl, rt_c)
        assert int(l_def[0, 10].argmax()) == 11
        assert float(l_def[0, 10, 10]) < float(l_def[0, 10, 11])

    return {
        "interior_fderiv": "PASS",
        "all_zero_cases": "PASS",
        "v64_vs_v65_separations": "PASS",
        "all_3_defeat_witnesses": "PASS",
    }


def _test_delta_lag_witness(device):
    """Exact reproduction of Lean `delta_integrated_conjConv4_separation` (181/150 vs 0)
    plus integrated lagged mixer chunk-boundary check (`laggedWriteKey_exact`) and
    same-position regression witness (`delta_lagged_can_hurt_same_position`).
    """
    d = 2
    q_conv = v64.ConjunctiveShortConv(d, 4).to(device)
    k_conv = v64.ConjunctiveShortConv(d, 4).to(device)
    v_conv = v64.SignedLinearShortConv(d, 4).to(device)
    with torch.no_grad():
        for conv in (q_conv, k_conv):
            conv.conv_a.weight.zero_()
            conv.conv_a.weight[:, 0, -1] = 1.0
            conv.conv_b.weight.zero_()
            conv.conv_c.weight.zero_()
            conv.m2.zero_()
            conv.m3.zero_()
        v_conv.conv.weight.zero_()
        v_conv.conv.weight[:, 0, -1] = 1.0

        x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]], device=device)
        q = F.normalize(q_conv(x).view(1, 3, 1, 2).transpose(1, 2), dim=-1, eps=1e-6)
        k = F.normalize(k_conv(x).view(1, 3, 1, 2).transpose(1, 2), dim=-1, eps=1e-6)
        v = v62._soft_ball(v_conv(x).view(1, 3, 1, 2).transpose(1, 2))
        a = torch.full((1, 1, 3), 0.9, device=device)
        beta = torch.ones((1, 1, 3), device=device)

        r64 = v63.chunkwise_gated_delta_v63(q, k, v, a, beta, chunk_size=4)[0, 0, 2]
        k_lag = F.pad(k[:, :, :-1], (0, 0, 1, 0))
        beta_lag = F.pad(beta[:, :, 1:], (1, 0))
        r65 = v63.chunkwise_gated_delta_v63(q, k_lag, v, a, beta_lag, chunk_size=4)[0, 0, 2]
        v1 = v[0, 0, 1]
        err64 = float((r64 - v1).pow(2).sum())
        err65 = float((r65 - v1).pow(2).sum())
        assert abs(err65) < 1e-12 and abs(err64 - (181.0 / 150.0)) < 1e-6

        # Exact Lean same-position regression witness (`delta_lagged_can_hurt_same_position`,
        # PipelineDynamicsV65.lean:1311-1317): k[0]=(1,0), k[1]=(0,1), q[2]=(1,0),
        # v[0]=(1,0), v[1]=(0,0), a=0.9, beta=1.0 -> unshifted=[0.9, 0], lagged=[0, 0]!
        v_sp = torch.tensor([[[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]], device=device)
        r64_sp = v63.chunkwise_gated_delta_v63(q, k, v_sp, a, beta, chunk_size=4, solver="triangular")[0, 0, 2]
        r65_sp = v63.chunkwise_gated_delta_v63(q, k_lag, v_sp, a, beta_lag, chunk_size=4, solver="triangular")[0, 0, 2]
        assert float((r64_sp - torch.tensor([0.9, 0.0], device=device)).abs().max()) < 1e-6
        assert float(r65_sp.abs().max()) < 1e-12

        # Actual integrated MixerV65.forward (production delta_solver="triangular") with
        # delta_lag_keys=True and nonconstant beta across chunk boundaries (N=19, chunk=8)
        torch.manual_seed(99)
        mix_lag = MixerV65(
            dim=16, heads=2, length=32, window=8, contextual=False, proj_mode="clos3",
            pointer=False, chunk_size=8, delta_solver="triangular", delta_lag_keys=True,
        ).to(device)
        # Non-zero delta_gates weights so a and beta genuinely vary across every token/chunk
        mix_lag.delta_gates.up.weight.normal_(std=0.5)
        x_m = torch.randn(2, 19, 16, device=device)
        out_mix = mix_lag(x_m, None)
        # Independently replay MixerV65 internals using exact sequential_gated_delta
        q_r, k_r, v_r = mix_lag.wqkv(x_m).chunk(3, dim=-1)
        win_ref = mix_lag.window_read(mix_lag.split(q_r), mix_lag.split(k_r), mix_lag.split(v_r), k_r)
        qd_r = F.normalize(mix_lag.split(mix_lag.delta_q_conv(q_r)).float(), dim=-1, eps=1e-6)
        kd_r = F.normalize(mix_lag.split(mix_lag.delta_k_conv(k_r)).float(), dim=-1, eps=1e-6)
        vd_r = v62._soft_ball(mix_lag.split(mix_lag.delta_v_conv(v_r)).float())
        a_r, b_r = mix_lag.delta_gates(x_m.float()).transpose(1, 2).chunk(2, dim=1)
        a_r = CAP * a_r.sigmoid()
        b_r = BETA_MAX * b_r.sigmoid()
        assert float(b_r.std()) > 0.05  # Verify nonconstant beta
        kd_lag_ref = F.pad(kd_r[:, :, :-1], (0, 0, 1, 0))
        b_lag_ref = F.pad(b_r[:, :, 1:], (1, 0))
        d_seq = v61.sequential_gated_delta(qd_r, kd_lag_ref, vd_r, a_r, b_lag_ref)
        d_seq = mix_lag.delta_gate(x_m.float()) * mix_lag.delta_norm(d_seq).transpose(1, 2).reshape_as(x_m)
        out_ref = mix_lag.wo((win_ref.transpose(1, 2).reshape_as(x_m) + d_seq).to(x_m.dtype))
        assert float((out_mix - out_ref).abs().max()) < 1e-5
    return {
        "err64": round(err64, 6),
        "err65": err65,
        "exact_181_150": round(181.0 / 150.0, 6),
        "same_position_0_9_vs_0": "PASS",
        "integrated_mixer_triangular_lag": "PASS",
    }


def _test_packed_rails_and_quantize_checked(device):
    # 1. Exhaustive check over ALL 63,488 finite IEEE binary16 bit patterns (`fp16_decode_q30_multiple64`)
    bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_fp16 = bits.view(torch.float16)
    finite_fp16 = all_fp16[torch.isfinite(all_fp16)].to(device)
    assert finite_fp16.numel() == 63488, finite_fp16.numel()
    q_all = quantize_checked(finite_fp16)
    assert bool(((q_all & 63) == 0).all().item()), "Finite binary16 value violated Q30 == 0 mod 64"
    # Extreme finite FP16 (|h| >= 128.0, up to 65,504) triggers automatic lossless int64 widening:
    p_all = checked_pack_initial_rails(q_all, q_all.clone())
    assert (not p_all.packed) and p_all.fallbacks == 1
    assert torch.equal(unpack_rail(p_all, "u"), q_all)
    # All finite FP16 in the int32-quotient range [-128.0, 128.0) pack losslessly at exact 9/16 bytes:
    in_range_fp16 = finite_fp16[(finite_fp16 >= -128.0) & (finite_fp16 < 128.0)]
    q_in = quantize_checked(in_range_fp16)
    p_in = checked_pack_initial_rails(q_in, q_in.clone())
    assert p_in.packed and p_in.fallbacks == 0
    assert torch.equal(unpack_rail(p_in, "u"), q_in)
    assert rail_storage_bytes(p_in) * 16 == (2 * q_in.numel() * q_in.element_size()) * 9

    # 2. Nonfinite & out-of-range rejection BEFORE Q30 conversion (M4)
    for bad_val in (float("nan"), float("inf"), float("-inf"), 1e10, -1e10):
        raised = False
        try:
            quantize_checked(torch.tensor([0.0, bad_val], dtype=torch.float32, device=device))
        except FloatingPointError:
            raised = True
        assert raised, f"quantize_checked failed to reject {bad_val}"

    # 3. Signed boundaries, mismatched residues, non-multiple-of-64, overflow, empty
    vals = torch.tensor(
        [0, -1, -64, -65, 63, (INT32_MAX << 6) | 63, (INT32_MIN << 6) | 0, (INT32_MIN << 6) | 63],
        dtype=torch.long,
        device=device,
    )
    pair = checked_pack_initial_rails(vals, vals.clone())
    assert pair.packed and pair.fallbacks == 0 and torch.equal(unpack_rail(pair, "u"), vals)

    pm = checked_pack_initial_rails(
        torch.tensor([128, 129], dtype=torch.long, device=device),
        torch.tensor([128, 130], dtype=torch.long, device=device),
    )
    assert (not pm.packed) and pm.fallbacks == 1

    q0 = torch.tensor([64 * 10 + 5, -64 * 3 + 5], dtype=torch.long, device=device)
    p1 = checked_pack_initial_rails(q0, q0.clone())
    dq_ok = torch.tensor([64 * 7, -64 * 2], dtype=torch.long, device=device)
    p2 = update_packed_rail(p1, "u", dq_ok, sign=1)
    assert p2.packed and torch.equal(unpack_rail(p2, "u"), q0 + dq_ok)
    p3 = update_packed_rail(p2, "u", torch.tensor([1, 0], dtype=torch.long, device=device), sign=1)
    assert (not p3.packed) and p3.fallbacks == 1 and torch.equal(unpack_rail(p3, "u"), q0 + dq_ok + torch.tensor([1, 0], device=device))

    q_big = torch.tensor([(INT32_MAX << 6) | 7], dtype=torch.long, device=device)
    p_ov = update_packed_rail(checked_pack_initial_rails(q_big, q_big.clone()), "u", torch.tensor([64], device=device), sign=1)
    assert (not p_ov.packed) and torch.equal(unpack_rail(p_ov, "u"), q_big + 64)

    empty = torch.empty((2, 0, 8), dtype=torch.long, device=device)
    assert checked_pack_initial_rails(empty, empty).packed
    return {"all_63488_fp16_mod64": "PASS", "nonfinite_rejected": "PASS", "fp16_ratio": "9/16"}


def _test_shared_rng_init_and_param_groups():
    models = {}
    for cls in VARIANTS:
        torch.manual_seed(4099)
        models[cls.__name__] = cls(128, 64, 2, 4, 64, tie_embeddings=True)
    ref_sd = models["ChordV65"].state_dict()
    checked = {}
    for name, m in models.items():
        if name == "ChordV65":
            continue
        sd = m.state_dict()
        shared = sorted(set(ref_sd).intersection(sd))
        for k in shared:
            assert torch.equal(ref_sd[k], sd[k]), f"Init RNG drift on {name}.{k}!"
        checked[name] = len(shared)

    # Audit optimizer_param_groups (m3 & m4): PerHeadRMSNorm & RMSNorm & bias_table & gamma == wd 0.0
    m = models["ChordV65"]
    for use_mup in (True, False):
        groups = m.optimizer_param_groups(1e-3, 0.1, use_mup=use_mup)
        p_wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        all_req = [p for p in m.parameters() if p.requires_grad]
        assert len(p_wd) == len(all_req)
        for mod in m.modules():
            if isinstance(mod, SuffixCopyPointerV65):
                assert p_wd[id(mod.bias_table)] == 0.0
                assert p_wd[id(mod.keep.bias)] == 0.0
                assert p_wd[id(mod.keep.weight)] == 0.1
                assert p_wd[id(mod.read.weight)] == 0.1
            elif isinstance(mod, DeepTerminalCopyReadoutV65):
                assert p_wd[id(mod.gamma)] == 0.0
            elif isinstance(mod, (md.RMSNorm, v63.PerHeadRMSNorm)):
                for p in mod.parameters():
                    assert p_wd[id(p)] == 0.0, f"Norm param {type(mod).__name__} received wd != 0"

    # Verify exact scheduled k-factor WD identity across LRs (`ClosMonarch.lean:244-250`, m3)
    for lr_now in (1e-6, 1e-4, 5e-4, 1e-3, 3e-3):
        for k in (2, 3):
            for mult in (1.0, 0.5, 2.0):
                wd_leg = exact_k_factor_wd(lr_now, 0.1, k, mult)
                lhs = (1.0 - (lr_now * mult) * wd_leg) ** k
                rhs = 1.0 - lr_now * 0.1
                assert abs(lhs - rhs) < 1e-14, (lr_now, k, mult, lhs, rhs)
    return {"shared_tensors_identical": checked, "optimizer_groups": "PASS", "scheduled_k_wd": "PASS"}


def _test_model_rails_causality_and_eval(cls, device, amp=False):
    torch.manual_seed(123)
    model = cls(32, 64, 4, 4, 64, chunk_size=8, window=8).to(device)
    ids = torch.tensor(
        [
            [1, 2, 3, 10, 4, 2, 3, 11, 5, 2, 3, 12, 1, 2, 3, 10, 7, 8, 9, 1, 2, 3, 14, 15],
            [0, 0, 0, 0, 5, 6, 7, 5, 6, 7, 8, 9, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        ],
        dtype=torch.long,
        device=device,
    )

    # 1. Empty sequence N=0 & empty batch B=0 full-model safety (m2)
    with torch.no_grad():
        assert model(torch.empty((2, 0), dtype=torch.long, device=device)).shape == (2, 0, 32)
        assert model(torch.empty((0, 8), dtype=torch.long, device=device)).shape == (0, 8, 32)

    # 2. Both inversion directions (`invert(advance)` AND `advance(invert)`) + odd/even split
    #    boundaries + missing/malformed route rejection (M2)
    inv_results = {}
    for kind in ("random", "basis", "embed"):
        if kind == "random":
            x = torch.randn(2, 24, 64, device=device)
        elif kind == "basis":
            x = torch.zeros(2, 24, 64, device=device)
            x[:, 0, 0] = 1.0
        else:
            x = model.emb(ids)
        q0 = quantize_checked(x)
        route = suffix_backoff_plan(ids, max_order=model.suffix_orders) if model.pointer else None
        st = ChordState(v62.dequantize(q0), v62.dequantize(q0), q0.clone(), q0.clone(), ids, route)
        with torch.no_grad(), md.autocast_fp16(amp):
            end = model.advance(st)
            uq_before, vq_before = end.uq.clone(), end.vq.clone()
            _ = model.read(end)
            assert torch.equal(end.uq, uq_before) and torch.equal(end.vq, vq_before)
            u_rec, v_rec = model.invert(end.uq, end.vq, ids=ids, slots=route)
            # Complementary direction: advance(invert(q0)) == q0
            u_inv0, v_inv0 = model.invert(q0.clone(), q0.clone(), ids=ids, slots=route)
            st_inv = ChordState(v62.dequantize(u_inv0), v62.dequantize(v_inv0), u_inv0, v_inv0, ids, route)
            end_rt = model.advance(st_inv)
            # Odd & even split-boundary check (start=1, stop=3)
            mid = model.advance(st, start=0, stop=1)
            mid2 = model.advance(mid, start=1, stop=3)
            u_m1, v_m1 = model.invert(mid2.uq, mid2.vq, ids=ids, slots=route, start=1, stop=3)
            u_m0, v_m0 = model.invert(u_m1, v_m1, ids=ids, slots=route, start=0, stop=1)
        assert int((u_rec != q0).sum()) == 0 and int((v_rec != q0).sum()) == 0
        assert int((end_rt.uq != q0).sum()) == 0 and int((end_rt.vq != q0).sum()) == 0
        assert int((u_m0 != q0).sum()) == 0 and int((v_m0 != q0).sum()) == 0
        inv_results[kind] = [0, 0]

    if model.pointer:
        # M2 & R2-3: invert() must reject missing, legacy-decoded, structurally impossible, AND mismatched routes
        q_dummy = torch.zeros(2, 24, 64, dtype=torch.long, device=device)
        good_rt = suffix_backoff_plan(ids, max_order=model.suffix_orders)
        # Future slot at t=0
        r_fut = torch.full_like(good_rt, -1)
        r_fut[0, 0, 0] = (1 << PACK_BITS) | 2
        # Duplicate successor at t=14
        r_dup = torch.full_like(good_rt, -1)
        r_dup[0, 14, 0] = (1 << PACK_BITS) | 5
        r_dup[0, 14, 1] = (1 << PACK_BITS) | 5
        # Invalid slot 0 at t=5
        r_s0 = torch.full_like(good_rt, -1)
        r_s0[0, 5, 0] = (1 << PACK_BITS) | 0
        # Valid slot 1 with invalid slot 0
        r_gap = torch.full_like(good_rt, -1)
        r_gap[0, 5, 1] = (1 << PACK_BITS) | 2
        # Unordered slots (r_0 < r_1)
        r_ord = torch.full_like(good_rt, -1)
        r_ord[0, 10, 0] = (1 << PACK_BITS) | 2
        r_ord[0, 10, 1] = (1 << PACK_BITS) | 5
        # Route computed from DIFFERENT ids
        ids_other = (ids + 1) % 32
        ids_other[:, 0] = 31
        r_other = suffix_backoff_plan(ids_other, max_order=model.suffix_orders)
        for bad_kw in (
            {"ids": None, "slots": None},
            {"ids": None, "slots": unpack_route(good_rt)[0]},
            {"ids": None, "slots": r_fut},
            {"ids": None, "slots": r_dup},
            {"ids": None, "slots": r_s0},
            {"ids": None, "slots": r_gap},
            {"ids": None, "slots": r_ord},
            {"ids": ids, "slots": r_other},
        ):
            raised = False
            try:
                model.invert(q_dummy, q_dummy, **bad_kw)
            except ValueError:
                raised = True
            assert raised, f"invert() failed to reject invalid route args"

    # 3. Genuine grad-enabled packed-vs-wide equivalence certificate (fixes B2!)
    #    Runs with gradients enabled (actually invoking `_LatticeReversibleSeqShearV65`) AND
    #    verifies terminal rails, logits, EVERY parameter gradient, and fallback counts.
    def run_packed_mode(packed_flag, force_fp16_inc=False):
        model.use_lattice_reversible = True
        model.packed_rails = packed_flag
        model.zero_grad(set_to_none=True)
        orig_f = orig_g = None
        if force_fp16_inc:
            # Emulate FP16 block outputs on CPU so packed_end==True & fallbacks==0 is genuinely exercised!
            orig_f = [b.f for b in model.blocks]
            orig_g = [b.g for b in model.blocks]
            for b, fi, gi in zip(model.blocks, orig_f, orig_g):
                b.f = (lambda fn: lambda *a, **kw: fn(*a, **kw).half().float())(fi)
                b.g = (lambda fn: lambda *a, **kw: fn(*a, **kw).half().float())(gi)
        try:
            with md.autocast_fp16(amp):
                st = model.states(ids)
                logits = model.read(st)
                loss = logits.float().pow(2).mean()
            (loss * (4096.0 if amp else 1.0)).backward()
            stats = dict(model.last_reversible_stats)
            pgrads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            return st.uq.detach().clone(), st.vq.detach().clone(), logits.detach().clone(), pgrads, stats
        finally:
            if force_fp16_inc:
                for b, fi, gi in zip(model.blocks, orig_f, orig_g):
                    b.f = fi
                    b.g = gi

    # 3a. Native mode (on CUDA AMP must pack natively with fallbacks==0; on CPU FP32 tests lossless fallback)
    # Note: CUDA scatter_add backward atomics can have ~1e-6 float reordering noise without
    # full deterministic-algorithms mode; terminal integer rails & logits MUST still match 0.0.
    grad_tol = 1e-4 if device.type == "cuda" else 0.0
    uw, vw, lw, gw, sw = run_packed_mode(False, force_fp16_inc=False)
    up, vp, lp, gp, sp = run_packed_mode(True, force_fp16_inc=False)
    assert torch.equal(uw, up) and torch.equal(vw, vp)
    assert float((lw - lp).abs().max()) == 0.0
    for n in gw:
        assert float((gw[n] - gp[n]).abs().max()) <= grad_tol, f"Packed vs wide grad mismatch on {n}"
    if amp:
        assert sp["packed_end"] and sp["forward_fallbacks"] == 0 and sp["backward_fallbacks"] == 0, sp
        assert sp["saved_rail_bytes"] * 16 == sp["wide_rail_bytes"] * 9, sp

    # 3b. Explicit FP16-increment packed execution test (guarantees genuine packed_end==True even on CPU!)
    if not amp:
        uw_h, vw_h, lw_h, gw_h, _ = run_packed_mode(False, force_fp16_inc=True)
        up_h, vp_h, lp_h, gp_h, sp_h = run_packed_mode(True, force_fp16_inc=True)
        assert sp_h["packed_end"] and sp_h["forward_fallbacks"] == 0 and sp_h["backward_fallbacks"] == 0, sp_h
        assert sp_h["saved_rail_bytes"] * 16 == sp_h["wide_rail_bytes"] * 9, sp_h
        assert torch.equal(uw_h, up_h) and torch.equal(vw_h, vp_h)
        assert float((lw_h - lp_h).abs().max()) == 0.0
        for n in gw_h:
            assert float((gw_h[n] - gp_h[n]).abs().max()) <= grad_tol
        packed_cert = sp_h
    else:
        packed_cert = sp

    # 4. In-place parameter mutation between forward and backward MUST raise RuntimeError (M8)
    model.use_lattice_reversible = True
    model.zero_grad(set_to_none=True)
    with md.autocast_fp16(amp):
        loss_mut = model(ids).float().pow(2).mean()
    saved_val = model.blocks[0].norm1.weight.detach().clone()
    with torch.no_grad():
        model.blocks[0].norm1.weight.add_(0.01)
    mut_raised = False
    try:
        loss_mut.backward()
    except RuntimeError:
        mut_raised = True
    finally:
        with torch.no_grad():
            model.blocks[0].norm1.weight.copy_(saved_val)
    assert mut_raised, "Reversible backward failed to catch in-place parameter mutation (M8)"

    # 5. Train vs eval exact equivalence inside the active AMP context
    with torch.no_grad(), md.autocast_fp16(amp):
        model.train()
        logits_tr = model(ids)
        model.eval()
        logits_ev = model(ids)
    assert float((logits_tr - logits_ev).abs().max()) == 0.0

    # 6. `positions` slicing equivalence (None, -1, list, 1D tensor)
    pos_tol = 1e-3 if amp else 1e-6
    with torch.no_grad(), md.autocast_fp16(amp):
        st_ev = model.states(ids)
        full_l = model.read(st_ev, positions=None)
        last_l = model.read(st_ev, positions=-1)
        list_l = model.read(st_ev, positions=[3, 14, 23])
        idx_t = torch.tensor([14, 21], dtype=torch.long, device=device)
        tens_l = model.read(st_ev, positions=idx_t)
        assert float((last_l - full_l[:, -1]).abs().max()) < pos_tol
        assert float((list_l - full_l[:, [3, 14, 23]]).abs().max()) < pos_tol
        assert float((tens_l - full_l[torch.arange(2, device=device), idx_t]).abs().max()) < pos_tol

    # 7. Strict causal noninterference under future-suffix perturbation
    with torch.no_grad(), md.autocast_fp16(amp):
        ids_pert = ids.clone()
        cut = 15
        ids_pert[:, cut:] = (ids_pert[:, cut:] + 7) % 32
        if model.pointer:
            r_a = suffix_backoff_plan(ids, max_order=model.suffix_orders)
            r_b = suffix_backoff_plan(ids_pert, max_order=model.suffix_orders)
            assert torch.equal(r_a[:, :cut], r_b[:, :cut])
        diff_causal = float((model(ids)[:, :cut] - model(ids_pert)[:, :cut]).abs().max())
        assert diff_causal <= (1e-3 if amp else 1e-6), f"Causality violation on {cls.__name__}: {diff_causal}"

    # 8. Reversible vs non-reversible STE gradient parity (full, even & odd splits, frozen param)
    frozen = model.blocks[0].norm1.weight
    frozen.requires_grad_(False)
    try:
        def grads(reversible, split_idx):
            model.use_lattice_reversible = reversible
            model.zero_grad(set_to_none=True)
            with md.autocast_fp16(amp):
                if split_idx is not None:
                    mid = model.states(ids, stop=split_idx)
                    logits = model.read(model.advance(mid, start=split_idx))
                    loss = logits.float().pow(2).mean() + 0.1 * mid.u.float().pow(2).mean()
                else:
                    loss = model(ids).float().pow(2).mean()
            (loss * (4096.0 if amp else 1.0)).backward()
            out = {}
            for n, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"Missing grad for {n}"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad for {n}"
                    out[n] = p.grad.detach().float().clone()
            return out

        worst_rel, worst_global, worst_name = 0.0, 0.0, ""
        for split_idx in (None, 1, 2):
            g_ref, g_rev = grads(False, split_idx), grads(True, split_idx)
            assert set(g_ref) == set(g_rev)
            num, den = 0.0, 0.0
            for name, a_ in g_ref.items():
                b_ = g_rev[name]
                d_ = float((a_ - b_).norm())
                n_ = float(a_.norm())
                num += d_ * d_
                den += n_ * n_
                rel = d_ / max(n_, 1e-6)
                if rel > worst_rel:
                    worst_rel, worst_name = rel, f"{name}(split={split_idx})"
            worst_global = max(worst_global, math.sqrt(num / max(den, 1e-12)))
        limit = 3e-2 if amp else 2e-4
        assert worst_rel < limit, f"{cls.__name__} {worst_name}: {worst_rel} >= {limit}"
        assert worst_global < (5e-3 if amp else 1e-5), worst_global
    finally:
        frozen.requires_grad_(True)
        model.use_lattice_reversible = True

    return {
        "invert_changed_ints": inv_results,
        "packed_cert": {
            "packed_end": packed_cert["packed_end"],
            "forward_fallbacks": packed_cert["forward_fallbacks"],
            "backward_fallbacks": packed_cert["backward_fallbacks"],
            "byte_ratio": f"{packed_cert['saved_rail_bytes']}/{packed_cert['wide_rail_bytes']}",
        },
        "mutation_guard": "PASS",
        "train_eval_diff": 0.0,
        "causal_diff": diff_causal,
        "grad_max_rel": worst_rel,
        "grad_global_rel": worst_global,
        "worst_param": worst_name,
    }


def self_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    report = {
        "device": str(device),
        "suffix_planner": _test_suffix_planner(device),
        "param_delta": _test_param_delta(),
        "pointer_and_autograd": _test_pointer_math_and_autograd(device),
        "delta_lag_witness": _test_delta_lag_witness(device),
        "packed_rails_and_quantize": _test_packed_rails_and_quantize_checked(device),
        "shared_rng_and_groups": _test_shared_rng_init_and_param_groups(),
        "models": {},
    }
    for cls in VARIANTS:
        entry = {"fp32": _test_model_rails_causality_and_eval(cls, device, amp=False)}
        if device.type == "cuda":
            entry["amp"] = _test_model_rails_causality_and_eval(cls, device, amp=True)
        report["models"][cls.__name__] = entry
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
