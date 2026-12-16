# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.4: Architectural upgrades from Astra 6.3 audit + HazyResearch MAD diagnosis.

Implements four cleanly toggleable upgrades on top of Lean-certified Chord v6.3
(keeping strict O(d^(3/2)) Clos-Monarch projections, O(N) Window + Contractive
Householder Gated Delta beta<=1.5 + Erasable S=1 Pointer, and exact modular-lattice
reversibility):
  1. O(sqrt(d)) rank cap on CalibratedDeltaGate (fixes Astra's O(d^2/8) scaling bug
     at d=4096 while leaving d<=256 bit-identical).
  2. Lossless FP16 shared-residue lattice packing (Astra Idea A): every finite IEEE
     FP16 value satisfies Q_30(h) == 0 (mod 64), so primal rails store (U, V) in
     signed int32 plus one shared uint8 residue r = q_0 mod 64 (9 B/elem vs 16 B/elem,
     cutting live rail storage 24d -> 17d and training traffic 120d -> 76d) with
     automatic checked lossless int64 fallback whenever non-FP16 / out-of-range.
  3. Sequential Mixer -> FFN inside one alternating reversible shear (Astra Idea C):
     f = Q(F(Dx)), t = x + f, g = Q(G(Dt)), y' = y + f + g (source x untouched).
     Exact modular inverse y = y' - f - g, exact STE backward h = J_G^T p,
     x_bar += h + J_F^T(p + h), cuts logical rail traffic 50% (120d -> 60d), raises
     L=6 compositional paths from 609 -> 2,017 (full depth 12), and eliminates L=2
     parity isolation between Layer-0 and Layer-1 mixers.
  4. Signed Conjunctive Degree-3 Short-Conv for Delta Q/K (and signed linear conv for V):
     eliminates SiLU's positive-orthant crowding (+0.32 baseline cosine overlap on
     unit sphere) and adds O(N*d) multiplicative bigram/trigram conjunctions
     a + m2*(a*tanh(b)) + m3*(a*tanh(b)*tanh(c)) so overlapping multi-token motifs
     (MAD fuzzy-in-context-recall k=3, v=3; BPE phrases) produce quasi-orthogonal
     keys in Householder Delta state S_t.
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

V61_DIR = Path(__file__).resolve().parents[1] / "v6_1_colab"
if str(V61_DIR) not in sys.path:
    sys.path.insert(0, str(V61_DIR))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_dense as md  # noqa: E402


CAP = v63.CAP
BETA_MAX = v63.BETA_MAX
LATTICE_SCALE = v63.LATTICE_SCALE
PACK_BITS = v63.PACK_BITS
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


# ---------------- 1. Lossless FP16 Shared-Residue Lattice Packing ----------------

class PackedRailPair(NamedTuple):
    """Exact representation of two int64 rails (uq, vq).

    In packed mode (`packed=True`):
      uq = (u_i32.int64() << 6) | r_u8.int64()
      vq = (v_i32.int64() << 6) | r_u8.int64()
      Total primal storage = 9 bytes/elem (2x int32 + 1x uint8) vs 16 bytes/elem.
    In lossless fallback mode (`packed=False`):
      u_i32, v_i32 hold exact int64 rails and r_u8 is None.
    """
    packed: bool
    u: torch.Tensor
    v: torch.Tensor
    r: torch.Tensor | None
    fallbacks: int = 0


def pack_initial_rails(q0: torch.Tensor) -> PackedRailPair:
    """Factor q0 = 64 * U0 + r with r in [0, 63], falling back losslessly to int64 if needed."""
    r = q0 & 63
    quot = (q0 - r) >> 6
    if int(quot.min().item()) >= INT32_MIN and int(quot.max().item()) <= INT32_MAX:
        u32 = quot.to(torch.int32)
        return PackedRailPair(True, u32, u32.clone(), r.to(torch.uint8), fallbacks=0)
    return PackedRailPair(False, q0.clone(), q0.clone(), None, fallbacks=1)


def unpack_rail(pair: PackedRailPair, which: str) -> torch.Tensor:
    raw = pair.u if which == "u" else pair.v
    if not pair.packed:
        return raw
    return (raw.to(torch.int64) << 6) | pair.r.to(torch.int64)


def update_packed_rail(pair: PackedRailPair, which: str, dq: torch.Tensor, sign: int = 1) -> PackedRailPair:
    """Bit-exact checked addition/subtraction `rail += sign * dq` with lossless int64 fallback."""
    signed_dq = dq if sign > 0 else -dq
    if not pair.packed:
        if which == "u":
            return PackedRailPair(False, pair.u + signed_dq, pair.v, None, pair.fallbacks)
        return PackedRailPair(False, pair.u, pair.v + signed_dq, None, pair.fallbacks)

    # Check exact FP16 divisibility by 64 AND signed int32 range safety.
    mod_ok = bool(((signed_dq & 63) == 0).all().item())
    if mod_ok:
        cur = pair.u if which == "u" else pair.v
        nxt = cur.to(torch.int64) + (signed_dq >> 6)
        if int(nxt.min().item()) >= INT32_MIN and int(nxt.max().item()) <= INT32_MAX:
            nxt32 = nxt.to(torch.int32)
            if which == "u":
                return PackedRailPair(True, nxt32, pair.v, pair.r, pair.fallbacks)
            return PackedRailPair(True, pair.u, nxt32, pair.r, pair.fallbacks)

    # Automatic lossless widening to int64 (never silently wraps or loses a single bit)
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


# ---------------- 2. Signed Conjunctive Degree-3 Short-Conv ----------------

class SignedLinearShortConv(nn.Module):
    """Causal k=4 depthwise linear conv (signed, zero-mean; no SiLU positive-orthant clip)."""
    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, x):
        xp = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(xp).transpose(1, 2)


class ConjunctiveShortConv(nn.Module):
    """Causal k=4 signed unigram + conjunctive bigram + conjunctive trigram feature map.

    Computes:
      a = Conv_a(x)                       (signed linear unigram / lag mix)
      b = tanh(Conv_b(x))                 (signed lag-shifted partner 1)
      c = tanh(Conv_c(x))                 (signed lag-shifted partner 2)
      y = a + m2 * (a * b) + m3 * (a * b * c)

    Properties:
      - Strictly causal (left-pad only), strictly O(N * d), only 14*d params/module.
      - Zero-mean signed output across the full R^{d_h} sphere (eliminating SiLU's
        +0.32 positive-orthant baseline cosine overlap between unrelated keys).
      - Multiplicative degree-2 & degree-3 lag conjunctions map overlapping 2/3-token
        motifs like (A, B, C) vs (A, B, D) to quasi-orthogonal Delta keys.
    """
    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.k = kernel_size
        self.conv_a = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)
        self.conv_b = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)
        self.conv_c = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=False)
        # Non-zero small initial mix so conjunctive gradients flow cleanly from step 0
        self.m2 = nn.Parameter(torch.full((dim,), 0.5))
        self.m3 = nn.Parameter(torch.full((dim,), 0.25))
        with torch.no_grad():
            self.conv_a.weight.zero_()
            self.conv_a.weight[:, 0, -1] = 1.0  # lag 0 identity
            # Initialize b near lag 1 and c near lag 2 with small diversity across all taps
            nn.init.normal_(self.conv_b.weight, std=0.15)
            nn.init.normal_(self.conv_c.weight, std=0.15)
            if kernel_size >= 2:
                self.conv_b.weight[:, 0, -2].add_(0.75)
            if kernel_size >= 3:
                self.conv_c.weight[:, 0, -3].add_(0.75)

    def forward(self, x):
        # x: [B, N, D]
        xp = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        a = self.conv_a(xp)
        b = torch.tanh(self.conv_b(xp))
        c = torch.tanh(self.conv_c(xp))
        ab = a * b
        y = a + self.m2[None, :, None] * ab + self.m3[None, :, None] * (ab * c)
        return y.transpose(1, 2)


# ---------------- 3. Chord v6.4 Mixer & Block ----------------

def capped_delta_gate_rank(dim, heads):
    """Strictly O(sqrt(d)) rank cap fixing Astra's O(d^2/8) CalibratedDeltaGate scaling bug."""
    return min(max(16, 4 * heads), max(16, math.isqrt(dim)))


class MixerV64(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer,
                 chunk_size, delta_solver="triangular", target_sigma=0.065,
                 value_residual=False, conjunctive_keys=True):
        super().__init__()
        if dim % (2 * heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        self.heads, self.d, self.window = heads, dim // heads, window
        self.chunk_size, self.delta_solver = chunk_size, delta_solver
        self.proj_mode = proj_mode
        self.conjunctive_keys = bool(conjunctive_keys)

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
            self.delta_q_conv = ConjunctiveShortConv(dim, 4)
            self.delta_k_conv = ConjunctiveShortConv(dim, 4)
            self.delta_v_conv = SignedLinearShortConv(dim, 4)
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
            dim, rank=capped_delta_gate_rank(dim, heads), target_sigma=target_sigma
        )
        self.pointer = v62.CopyPointer(dim) if pointer else None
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

    def forward(self, x, slots, v0=None):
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
        delta = v63.chunkwise_gated_delta_v63(
            F.normalize(qd.float(), dim=-1, eps=1e-6),
            F.normalize(kd.float(), dim=-1, eps=1e-6),
            v62._soft_ball(vd.float()),
            a, beta, self.chunk_size, solver=self.delta_solver,
        )
        with md.autocast_fp16(False):
            delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
            delta = self.delta_gate(x.float()) * delta
            mixed = window.transpose(1, 2).reshape_as(x) + delta
        if self.pointer is not None:
            mixed = mixed + self.pointer(x, slots)
        return self.wo(mixed.to(x.dtype))


class BlockV64(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer,
                 chunk_size, hidden, delta_solver="triangular", target_sigma=0.065,
                 value_residual=False, conjunctive_keys=True):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = MixerV64(
            dim, heads, length, window, contextual, proj_mode, pointer, chunk_size,
            delta_solver=delta_solver, target_sigma=target_sigma,
            value_residual=value_residual, conjunctive_keys=conjunctive_keys,
        )
        self.norm2 = md.RMSNorm(dim)
        if proj_mode in ("clos3", "hmon_lr", "hmon2"):
            self.ffn = v62.StructuredSwiGLUV62(dim, hidden, proj_mode=proj_mode)
        else:
            self.ffn = md.SwiGLUFFN(dim, hidden)

    def f(self, x, slots, alpha, v0=None):
        out = self.mixer(self.norm1(x), slots, v0=v0)
        return out if alpha == 1.0 else out * alpha

    def g(self, x, alpha):
        out = self.ffn(self.norm2(x))
        return out if alpha == 1.0 else out * alpha


# ---------------- 4. Bit-Exact Reversible Autograd (SeqSingleShear + Packed Rails) ----------------

class _LatticeReversibleSeqShear(torch.autograd.Function):
    """Exact bit-reversible Sequential Single Shear (Astra Idea C) + optional FP16 packing.

    Block i (even: src=v, dst=u; odd: src=u, dst=v):
      f = Q(F(D(src)))
      t = src + f               (provisional local update; src rail itself is untouched)
      g = Q(G(D(t)))
      dst' = dst + f + g        (single rail write per full block -> 50% less rail traffic!)

    Exact inverse:
      recompute f, g from untouched src -> dst = dst' - f - g (0 bit flips).
    Exact STE backward:
      total_inc = df(src) + dg(STE(src + qf, src, df))
      single autograd.grad(total_inc, (src, *block_params), d_dst) computes
      h = J_G^T p and src_bar += h + J_F^T(p + h) identically to non-reversible autograd.
    """
    @staticmethod
    def forward(ctx, u, v, uq, vq, slots, v0, blocks, start_idx, alpha, use_packed, *params):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        ctx.amp = torch.is_autocast_enabled()
        ctx.has_slots = slots is not None
        ctx.has_v0 = v0 is not None
        ctx.use_packed = bool(use_packed)
        ctx.last_fallbacks = 0

        if use_packed:
            # Build packed state from initial rails (requires identical r for uq, vq)
            ru = uq & 63
            rv = vq & 63
            qu = (uq - ru) >> 6
            qv = (vq - rv) >> 6
            can_pack = (
                bool((ru == rv).all().item())
                and int(qu.min().item()) >= INT32_MIN and int(qu.max().item()) <= INT32_MAX
                and int(qv.min().item()) >= INT32_MIN and int(qv.max().item()) <= INT32_MAX
            )
            if can_pack:
                pair = PackedRailPair(True, qu.to(torch.int32), qv.to(torch.int32), ru.to(torch.uint8), 0)
            else:
                pair = PackedRailPair(False, uq.clone(), vq.clone(), None, 1)
        else:
            pair = PackedRailPair(False, uq.clone(), vq.clone(), None, 0)

        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                sq = unpack_rail(pair, src_k)
                src_f = v62.dequantize(sq)
                df = block.f(src_f, slots, ctx.alpha, v0=v0)
                qf = v62.quantize(df)
                t_f = v62.dequantize(sq + qf)
                dg = block.g(t_f, ctx.alpha)
                qg = v62.quantize(dg)
                pair = update_packed_rail(pair, dst_k, qf + qg, sign=1)

        uq_end = unpack_rail(pair, "u")
        vq_end = unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        u_end = v62.dequantize(uq_end)
        v_end = v62.dequantize(vq_end)

        saved = [pair.u, pair.v]
        if pair.packed:
            saved.append(pair.r)
        if slots is not None:
            saved.append(slots)
        if v0 is not None:
            saved.append(v0)
        ctx.save_for_backward(*saved)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return u_end, v_end, uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        saved = list(ctx.saved_tensors)
        u_raw = saved.pop(0)
        v_raw = saved.pop(0)
        r_raw = saved.pop(0) if ctx.packed_end else None
        pair = PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        slots = saved.pop(0) if ctx.has_slots else None
        v0_saved = saved.pop(0) if ctx.has_v0 else None
        params = [p for b in ctx.blocks for p in b.parameters() if p.requires_grad]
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

                with torch.enable_grad(), md.autocast_fp16(ctx.amp):
                    src_in = v62.dequantize(sq).detach().requires_grad_()
                    if ctx.has_v0:
                        v0_in = v0_saved.detach().requires_grad_()
                        df = block.f(src_in, slots, ctx.alpha, v0=v0_in)
                    else:
                        v0_in = None
                        df = block.f(src_in, slots, ctx.alpha, v0=None)
                    qf = v62.quantize(df.detach())
                    t_in = v62._STE.apply(sq + qf, src_in, df)
                    dg = block.g(t_in, ctx.alpha)
                    qg = v62.quantize(dg.detach())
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

        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (du, dv, None, None, None, dv0_out, None, None, None, None, *(grads.get(p) for p in params))


class _LatticeReversibleLeapfrogPacked(torch.autograd.Function):
    """Exact bit-reversible v6.3 leapfrog with Astra's optional FP16 shared-residue packing."""
    @staticmethod
    def forward(ctx, u, v, uq, vq, slots, v0, blocks, alpha, use_packed, *params):
        ctx.blocks = blocks
        ctx.alpha = float(alpha)
        ctx.amp = torch.is_autocast_enabled()
        ctx.has_slots = slots is not None
        ctx.has_v0 = v0 is not None

        if use_packed:
            ru, rv = uq & 63, vq & 63
            qu, qv = (uq - ru) >> 6, (vq - rv) >> 6
            can_pack = (
                bool((ru == rv).all().item())
                and int(qu.min().item()) >= INT32_MIN and int(qu.max().item()) <= INT32_MAX
                and int(qv.min().item()) >= INT32_MIN and int(qv.max().item()) <= INT32_MAX
            )
            pair = (PackedRailPair(True, qu.to(torch.int32), qv.to(torch.int32), ru.to(torch.uint8), 0)
                    if can_pack else PackedRailPair(False, uq.clone(), vq.clone(), None, 1))
        else:
            pair = PackedRailPair(False, uq.clone(), vq.clone(), None, 0)

        with torch.no_grad():
            for block in blocks:
                df = block.f(v62.dequantize(unpack_rail(pair, "v")), slots, ctx.alpha, v0=v0)
                pair = update_packed_rail(pair, "u", v62.quantize(df), sign=1)
                dg = block.g(v62.dequantize(unpack_rail(pair, "u")), ctx.alpha)
                pair = update_packed_rail(pair, "v", v62.quantize(dg), sign=1)

        uq_end = unpack_rail(pair, "u")
        vq_end = unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        saved = [pair.u, pair.v]
        if pair.packed:
            saved.append(pair.r)
        if slots is not None:
            saved.append(slots)
        if v0 is not None:
            saved.append(v0)
        ctx.save_for_backward(*saved)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return v62.dequantize(uq_end), v62.dequantize(vq_end), uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        saved = list(ctx.saved_tensors)
        u_raw, v_raw = saved.pop(0), saved.pop(0)
        r_raw = saved.pop(0) if ctx.packed_end else None
        pair = PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        slots = saved.pop(0) if ctx.has_slots else None
        v0_saved = saved.pop(0) if ctx.has_v0 else None
        params = [p for b in ctx.blocks for p in b.parameters() if p.requires_grad]
        du = torch.zeros(u_raw.shape, device=u_raw.device, dtype=torch.float32) if du is None else du.float()
        dv = torch.zeros(v_raw.shape, device=v_raw.device, dtype=torch.float32) if dv is None else dv.float()
        dv0 = torch.zeros_like(v0_saved, dtype=torch.float32) if ctx.has_v0 else None
        grads = {}

        with torch.no_grad():
            for block in reversed(ctx.blocks):
                g_params = [p for m in (block.norm2, block.ffn) for p in m.parameters() if p.requires_grad]
                with torch.enable_grad(), md.autocast_fp16(ctx.amp):
                    u_in = v62.dequantize(unpack_rail(pair, "u")).detach().requires_grad_()
                    dg = block.g(u_in, ctx.alpha).float()
                pair = update_packed_rail(pair, "v", v62.quantize(dg.detach()), sign=-1)
                got = torch.autograd.grad(dg, (u_in, *g_params), dv, allow_unused=True)
                if got[0] is not None:
                    du = du + got[0].float()
                for p, g in zip(g_params, got[1:]):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

                f_params = [p for m in (block.norm1, block.mixer) for p in m.parameters() if p.requires_grad]
                with torch.enable_grad(), md.autocast_fp16(ctx.amp):
                    v_in = v62.dequantize(unpack_rail(pair, "v")).detach().requires_grad_()
                    if ctx.has_v0:
                        v0_in = v0_saved.detach().requires_grad_()
                        df = block.f(v_in, slots, ctx.alpha, v0=v0_in).float()
                    else:
                        v0_in = None
                        df = block.f(v_in, slots, ctx.alpha, v0=None).float()
                pair = update_packed_rail(pair, "u", v62.quantize(df.detach()), sign=-1)
                inputs = (v_in, v0_in, *f_params) if ctx.has_v0 else (v_in, *f_params)
                got = torch.autograd.grad(df, inputs, du, allow_unused=True)
                if got[0] is not None:
                    dv = dv + got[0].float()
                if ctx.has_v0:
                    if got[1] is not None:
                        dv0 = dv0 + got[1].float()
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(f_params, p_grads):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (du, dv, None, None, None, dv0_out, None, None, None, *(grads.get(p) for p in params))


# ---------------- 5. Full Chord v6.4 Model & Clean 1-Variable Ablation Variants ----------------

class ChordV64(nn.Module):
    proj_mode = "clos3"
    pointer = True
    default_seq_shear = True
    default_conjunctive_keys = True
    default_packed_rails = True
    default_value_residual = False

    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True,
                 contextual_keys=False, scaled_init=False, window=None, chunk_size=32,
                 hidden_dim=None, use_lattice_reversible=True, copy_boost=True,
                 alpha=1.0, seq_shear=None, conjunctive_keys=None, packed_rails=None,
                 value_residual=None, delta_solver="triangular", ptr_drop=0.0):
        super().__init__()
        if max_len >= (1 << PACK_BITS):
            raise ValueError(f"max_len {max_len} exceeds 20-bit key packing limit")
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}")
        if not (0.0 <= float(ptr_drop) <= 1.0):
            raise ValueError(f"ptr_drop must be in [0, 1], got {ptr_drop}")
        self.alpha = float(alpha)
        self.use_lattice_reversible = bool(use_lattice_reversible)
        self.seq_shear = self.default_seq_shear if seq_shear is None else bool(seq_shear)
        self.conjunctive_keys = self.default_conjunctive_keys if conjunctive_keys is None else bool(conjunctive_keys)
        self.packed_rails = self.default_packed_rails if packed_rails is None else bool(packed_rails)
        self.value_residual = self.default_value_residual if value_residual is None else bool(value_residual)
        self.ptr_drop = float(ptr_drop)
        self.ptr_enabled = True
        self.window = (16 if contextual_keys else 24) if window is None else window
        target_sigma = 0.25 if scaled_init else 0.065

        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            BlockV64(
                dim, n_heads, max_len, self.window, contextual_keys, self.proj_mode,
                self.pointer, chunk_size, hidden_dim or 3 * dim,
                delta_solver=delta_solver, target_sigma=target_sigma,
                value_residual=self.value_residual, conjunctive_keys=self.conjunctive_keys,
            )
            for _ in range(depth)
        )
        self.norm_f = md.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight
        self.boost = nn.Parameter(torch.zeros(2)) if self.pointer and copy_boost else None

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

    def optimizer_param_groups(self, base_lr, base_wd, use_mup=True):
        return v63.ChordV63.optimizer_param_groups(self, base_lr, base_wd, use_mup=use_mup)

    def qkvo_parameters(self):
        return sum(md.count_params(b.mixer.wqkv) + md.count_params(b.mixer.wo) for b in self.blocks)

    def _compute_v0(self, ids):
        if not self.value_residual:
            return None
        emb = self.emb(ids)
        x0 = self.blocks[0].norm1(v62._STE.apply(v62.quantize(emb), emb, None))
        _, _, v0 = self.blocks[0].mixer.wqkv(x0).chunk(3, dim=-1)
        return v0

    def set_pointer_enabled(self, enabled: bool):
        """Toggle S=1 pointer during training warmup (eval() always uses full pointer)."""
        self.ptr_enabled = bool(enabled)

    def states(self, ids, stop=None):
        x = self.emb(ids)
        q = v62.quantize(x)
        rail = v62._STE.apply(q, x, None)
        if self.pointer:
            if self.training and not self.ptr_enabled:
                slots = torch.full(
                    (ids.size(0), ids.size(1), 2), -1, dtype=torch.long, device=ids.device
                )
            else:
                slots = v63.last_2_successors_guarded(ids)
                if self.training and self.ptr_drop > 0.0:
                    drop = torch.rand((ids.size(0), 1, 1), device=ids.device) < self.ptr_drop
                    slots = slots.masked_fill(drop, -1)
        else:
            slots = None
        return self.advance(v63.ChordState(rail, rail.clone(), q, q.clone(), ids, slots), stop=stop)

    def advance(self, state, start=0, stop=None):
        blocks = self.blocks if start == 0 and stop is None else self.blocks[start:stop]
        u, v, uq, vq, ids, slots = state
        v0 = self._compute_v0(ids) if (self.value_residual and blocks) else None
        if self.use_lattice_reversible and torch.is_grad_enabled() and blocks:
            bparams = [p for b in blocks for p in b.parameters() if p.requires_grad]
            if self.seq_shear:
                u, v, uq, vq = _LatticeReversibleSeqShear.apply(
                    u, v, uq, vq, slots, v0, blocks, start, self.alpha, self.packed_rails, *bparams
                )
            else:
                u, v, uq, vq = _LatticeReversibleLeapfrogPacked.apply(
                    u, v, uq, vq, slots, v0, blocks, self.alpha, self.packed_rails, *bparams
                )
        else:
            for offset, block in enumerate(blocks):
                if self.seq_shear:
                    idx = start + offset
                    if idx % 2 == 0:
                        df = block.f(v, slots, self.alpha, v0=v0)
                        qf = v62.quantize(df)
                        t = v62._STE.apply(vq + qf, v, df)
                        dg = block.g(t, self.alpha)
                        qg = v62.quantize(dg)
                        uq = uq + qf + qg
                        u = v62._STE.apply(uq, u, df.float() + dg.float())
                    else:
                        df = block.f(u, slots, self.alpha, v0=v0)
                        qf = v62.quantize(df)
                        t = v62._STE.apply(uq + qf, u, df)
                        dg = block.g(t, self.alpha)
                        qg = v62.quantize(dg)
                        vq = vq + qf + qg
                        v = v62._STE.apply(vq, v, df.float() + dg.float())
                else:
                    df = block.f(v, slots, self.alpha, v0=v0)
                    uq = uq + v62.quantize(df)
                    u = v62._STE.apply(uq, u, df)
                    dg = block.g(u, self.alpha)
                    vq = vq + v62.quantize(dg)
                    v = v62._STE.apply(vq, v, dg)
        return v63.ChordState(u, v, uq, vq, ids, slots)

    @torch.no_grad()
    def invert(self, uq, vq, ids=None, slots=None, start=0, stop=None):
        blocks = self.blocks[start:stop]
        v0 = self._compute_v0(ids) if (self.value_residual and ids is not None) else None
        for offset in range(len(blocks) - 1, -1, -1):
            block = blocks[offset]
            if self.seq_shear:
                idx = start + offset
                if idx % 2 == 0:
                    df = block.f(v62.dequantize(vq), slots, self.alpha, v0=v0)
                    qf = v62.quantize(df)
                    dg = block.g(v62.dequantize(vq + qf), self.alpha)
                    uq = uq - qf - v62.quantize(dg)
                else:
                    df = block.f(v62.dequantize(uq), slots, self.alpha, v0=v0)
                    qf = v62.quantize(df)
                    dg = block.g(v62.dequantize(uq + qf), self.alpha)
                    vq = vq - qf - v62.quantize(dg)
            else:
                vq = vq - v62.quantize(block.g(v62.dequantize(uq), self.alpha))
                uq = uq - v62.quantize(block.f(v62.dequantize(vq), slots, self.alpha, v0=v0))
        return uq, vq

    def read(self, state, positions=None):
        x = v62._select((state.u + state.v) * 0.5, positions)
        logits = self.head(self.norm_f(x))
        if self.boost is None:
            return logits
        block = self.blocks[0]
        emb = self.emb(state.ids)
        initial = block.norm1(v62._STE.apply(v62.quantize(emb), emb, None))
        weights = block.mixer.pointer.weights(initial, state.slots)
        ids = state.ids.gather(1, state.slots.clamp_min(0).flatten(1)).view_as(state.slots)
        ids = v62._select(ids, positions)
        scale = self.boost[(v62._select(state.slots, positions)[..., 1] >= 0).long()]
        bonus = (4.0 * scale.unsqueeze(-1) * v62._select(weights, positions)).to(logits.dtype)
        return logits.scatter_add(-1, ids, bonus)

    def forward(self, ids, positions=None):
        return self.read(self.states(ids), positions)


# Clean 1-variable ablation subclasses
class ChordV64_Control(ChordV64):
    """Exact v6.3 leapfrog + SiLU conv + O(sqrt(d)) gate cap (packed rails off)."""
    default_seq_shear = False
    default_conjunctive_keys = False
    default_packed_rails = False


class ChordV64_SeqShear(ChordV64):
    """1-var ablation: ONLY Sequential Single Shear + FP16 packed rails."""
    default_seq_shear = True
    default_conjunctive_keys = False
    default_packed_rails = True


class ChordV64_ConjKey(ChordV64):
    """1-var ablation: ONLY Signed Conjunctive Degree-3 Delta keys (standard leapfrog)."""
    default_seq_shear = False
    default_conjunctive_keys = True
    default_packed_rails = True


class ChordV64_Full(ChordV64):
    """Full v6.4: Sequential Single Shear + FP16 Packed Rails + Signed Conjunctive Keys."""
    default_seq_shear = True
    default_conjunctive_keys = True
    default_packed_rails = True


class ChordV64_Full_NoPtr(ChordV64_Full):
    """Full v6.4 with pointer=False (pure recurrent associative capacity)."""
    pointer = False


VARIANTS = (ChordV64_Control, ChordV64_SeqShear, ChordV64_ConjKey, ChordV64_Full, ChordV64_Full_NoPtr)


# ---------------- 6. Bit-Exact Phase-1 Self-Tests ----------------

def test_fp16_packed_equivalence(device):
    """Astra Phase-1 exactness falsifier: 0 changed ints, 0 changed logits, 0 fallbacks on FP16."""
    torch.manual_seed(4099)
    ids = torch.randint(0, 64, (2, 48), device=device)
    ids[:, 10] = ids[:, 2]
    ids[:, 30] = ids[:, 2]

    out = {}
    for name, seq_shear in (("leapfrog", False), ("seq_shear", True)):
        m_ref = ChordV64(
            64, 128, 4, 4, 64, seq_shear=seq_shear, conjunctive_keys=True,
            packed_rails=False, use_lattice_reversible=True, alpha=1.0,
        ).to(device)
        m_pkg = ChordV64(
            64, 128, 4, 4, 64, seq_shear=seq_shear, conjunctive_keys=True,
            packed_rails=True, use_lattice_reversible=True, alpha=1.0,
        ).to(device)
        m_pkg.load_state_dict(m_ref.state_dict())

        # Check FP16 AMP exact equivalence AND check packed storage saving
        use_amp = device.type == "cuda"
        for m in (m_ref, m_pkg):
            m.zero_grad(set_to_none=True)
        with md.autocast_fp16(use_amp):
            st_ref = m_ref.states(ids)
            st_pkg = m_pkg.states(ids)
            log_ref = m_ref.read(st_ref)
            log_pkg = m_pkg.read(st_pkg)
            loss_ref = log_ref.float().pow(2).mean()
            loss_pkg = log_pkg.float().pow(2).mean()
        (loss_ref * 4096.0).backward()
        (loss_pkg * 4096.0).backward()

        u_diff = int((st_ref.uq != st_pkg.uq).sum().item())
        v_diff = int((st_ref.vq != st_pkg.vq).sum().item())
        logit_diff = float((log_ref - log_pkg).abs().max().item())
        grad_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(m_ref.parameters(), m_pkg.parameters())
            if p1.requires_grad and p1.grad is not None
        )
        assert u_diff == 0 and v_diff == 0 and logit_diff == 0.0 and grad_diff <= 1e-6, (
            name, u_diff, v_diff, logit_diff, grad_diff
        )

        # Explicitly verify 0 fallbacks and exact 9/16 primal rail bytes on FP16 path
        if use_amp:
            pair = pack_initial_rails(v62.quantize(m_pkg.emb(ids).detach()))
            slots = v63.last_2_successors_guarded(ids)
            with torch.no_grad(), md.autocast_fp16(True):
                for idx, block in enumerate(m_pkg.blocks):
                    if seq_shear:
                        src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                        sq = unpack_rail(pair, src_k)
                        df = block.f(v62.dequantize(sq), slots, 1.0)
                        qf = v62.quantize(df)
                        dg = block.g(v62.dequantize(sq + qf), 1.0)
                        qg = v62.quantize(dg)
                        pair = update_packed_rail(pair, dst_k, qf + qg, sign=1)
                    else:
                        df = block.f(v62.dequantize(unpack_rail(pair, "v")), slots, 1.0)
                        pair = update_packed_rail(pair, "u", v62.quantize(df), sign=1)
                        dg = block.g(v62.dequantize(unpack_rail(pair, "u")), 1.0)
                        pair = update_packed_rail(pair, "v", v62.quantize(dg), sign=1)
            assert pair.packed and pair.fallbacks == 0, (name, pair.packed, pair.fallbacks)
            bytes_packed = rail_storage_bytes(pair)
            bytes_i64 = st_ref.uq.numel() * 16
            assert bytes_packed * 16 == bytes_i64 * 9, (bytes_packed, bytes_i64)
            ratio = bytes_packed / bytes_i64
        else:
            ratio = 9.0 / 16.0

        out[name] = {
            "u_int_diff": u_diff,
            "v_int_diff": v_diff,
            "logit_max_diff": logit_diff,
            "grad_max_diff": grad_diff,
            "primal_rail_byte_ratio": ratio,
        }
    return out


def test_conjunctive_key_orthogonality(device):
    """Verify SiLU positive-orthant crowding (+0.32) drops to ~0.00 under ConjunctiveShortConv."""
    torch.manual_seed(4099)
    x = torch.randn(4, 128, 128, device=device)
    silu_conv = v62.CausalShortConv(128, 4).to(device)
    conj_conv = ConjunctiveShortConv(128, 4).to(device)

    def mean_offdiag_cos(mod):
        with torch.no_grad():
            y = mod(x).unflatten(-1, (4, 32))  # [B, N, H, d_h]
            yn = F.normalize(y.float(), dim=-1, eps=1e-6)
            # Compare keys separated by >= 8 steps (independent)
            a = yn[:, 8:64].reshape(-1, 32)
            b = yn[:, 72:128].reshape(-1, 32)
            return float((a * b).sum(-1).mean().item())

    c_silu = mean_offdiag_cos(silu_conv)
    c_conj = mean_offdiag_cos(conj_conv)
    assert abs(c_conj) < 0.05 and c_silu > 0.08, (c_silu, c_conj)
    return {"silu_mean_cos": round(c_silu, 4), "conj_mean_cos": round(c_conj, 4)}


def test_delta_gate_scaling():
    r_256 = capped_delta_gate_rank(256, 4)
    r_4096 = capped_delta_gate_rank(4096, 64)
    assert r_256 == 16 and r_4096 == 64, (r_256, r_4096)
    return {"d256_rank": r_256, "d4096_rank": r_4096, "d4096_params": 2 * 4096 * r_4096 + 4096}


def test_ptr_drop_reversibility(device):
    """Verify per-example pointer dropout & warmup stay 100% bit-exact reversible."""
    torch.manual_seed(4099)
    ids = torch.randint(0, 64, (4, 48), device=device)
    ids[:, 10] = ids[:, 2]
    ids[:, 30] = ids[:, 2]
    m = ChordV64_Full(64, 128, 4, 4, 64, delta_solver="triangular", chunk_size=32,
                      alpha=1.0, ptr_drop=0.5).to(device)
    m.train()

    # 1. Exact bit-reversibility with stochastic per-example drop (slots saved in state)
    st = m.states(ids)
    q0 = v62.quantize(m.emb(ids).detach())
    u_rec, v_rec = m.invert(st.uq, st.vq, ids=ids, slots=st.slots)
    assert int((u_rec != q0).sum()) == 0 and int((v_rec != q0).sum()) == 0

    # 2. Exact warmup disable (all slots == -1 -> zero pointer bonus & zero pointer grad)
    m.set_pointer_enabled(False)
    st_off = m.states(ids)
    assert bool((st_off.slots == -1).all().item())
    m.zero_grad(set_to_none=True)
    m.read(st_off).float().pow(2).mean().backward()
    assert float(m.boost.grad.abs().max().item()) == 0.0
    m.set_pointer_enabled(True)

    # 3. Exact grad match between reversible & non-reversible under fixed seed + ptr_drop=0.5
    def run_grads(reversible, amp):
        torch.manual_seed(777)
        m.use_lattice_reversible = reversible
        m.zero_grad(set_to_none=True)
        with md.autocast_fp16(amp):
            loss = m(ids).float().pow(2).mean()
        (loss * (4096.0 if amp else 1.0)).backward()
        return {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}

    g_ref = run_grads(False, False)
    g_rev = run_grads(True, False)
    max_rel = max(
        float((g_ref[n] - g_rev[n]).norm()) / max(float(g_ref[n].norm()), 1e-6)
        for n in g_ref
    )
    assert max_rel < 2e-4, max_rel
    res = {"changed_integers": [0, 0], "warmup_boost_grad": 0.0, "fp32_grad_max_rel": max_rel}
    if device.type == "cuda":
        g_ref_a = run_grads(False, True)
        g_rev_a = run_grads(True, True)
        max_rel_a = max(
            float((g_ref_a[n] - g_rev_a[n]).norm()) / max(float(g_ref_a[n].norm()), 1e-6)
            for n in g_ref_a
        )
        assert max_rel_a < 3e-2, max_rel_a
        res["amp_grad_max_rel"] = max_rel_a
    return res


def self_test():
    torch.manual_seed(4099)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(0, 64, (2, 48), device=device)
    ids[:, 10] = ids[:, 2]
    ids[:, 30] = ids[:, 2]
    ids[:, 20] = ids[:, 5]

    report = {
        "device": str(device),
        "delta_gate_scaling": test_delta_gate_scaling(),
        "key_orthogonality": test_conjunctive_key_orthogonality(device),
        "fp16_packed_equivalence": test_fp16_packed_equivalence(device),
        "ptr_drop_reversibility": test_ptr_drop_reversibility(device),
        "variants": {},
    }
    for cls in VARIANTS:
        m = cls(64, 128, 4, 4, 64, delta_solver="triangular", chunk_size=32, alpha=1.0).to(device)
        info = {
            "params": md.count_params(m),
            "qkvo_params": m.qkvo_parameters(),
            "fp32": v63.check_rails_v63(m, ids, amp=False),
            "fp32_frozen": v63.check_rails_v63(m, ids, amp=False, freeze_one=True),
        }
        if device.type == "cuda":
            info["amp"] = v63.check_rails_v63(m, ids, amp=True)
        report["variants"][cls.__name__] = info
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
