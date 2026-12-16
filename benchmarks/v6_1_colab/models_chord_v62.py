# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.2: First-principles fixes to v6.1. Run with --self-test on CPU or CUDA.

Key mathematical upgrades over v6.1 (keeping strict O(d^(3/2)) projections,
O(N) sequence complexity, erasable S=1 pointer, and bitwise int64 lattice rails):
  1. Symmetric balanced g^(1/k) initialization across factorized Monarch legs
     + exact scale-matched muP AdamW parameter groups (lr & effective wd/k).
  2. Optional 2-leg Hadamard-Clos + low-rank highway (HMonLR: H_a P^T B2 P B1 + U V^T)
     preserving T7 full strided slice rank with k=2 (no cubic coupling).
  3. Fused QKV and fused Gate+Up projections to cut kernel launches & input copies.
  4. Always-on causal k=4 depthwise short-conv + SiLU on Delta (Q, K, V) in prose
     (keeping strict W=24 outside-window zero influence on the local window branch).
  5. Contractive Householder Gated Delta (beta in (0, 2) via 2*sigmoid, exact
     spectral contraction ||a(I - beta k k^T)||_2 = a <= 0.9995), direction-
     preserving soft-ball value bounding v / sqrt(1 + ||v||^2 / d_h), log-spaced
     multi-timescale head decay ladder, and per-head RMSNorm + low-rank output gate.
  6. Exact block-doubling Schur inverse replacing solve_triangular (cs=32 default)
     and zero-sync O(N) GPU radix-sort last_2_successors.
"""
import argparse
import json
import math
import time
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import models_chord_v61 as v61, models_dense as md
else:
    import models_chord_v61 as v61
    import models_dense as md

ChordState = v61.ChordState


CAP = 0.9995
LATTICE_SCALE = float(1 << 30)


def _walsh_hadamard(n, device=None, dtype=torch.float32):
    """Normalized orthogonal Walsh-Hadamard matrix (power of 2) or DCT-II fallback."""
    if n > 0 and (n & (n - 1)) == 0:
        h = torch.ones((1, 1), device=device, dtype=torch.float64)
        while h.size(0) < n:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        return (h / math.sqrt(n)).to(dtype=dtype)
    # Exact orthonormal DCT-II matrix for any non-power-of-two factor a
    k = torch.arange(n, device=device, dtype=torch.float64)[:, None]
    i = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    c = torch.cos(math.pi * (i + 0.5) * k / n) * math.sqrt(2.0 / n)
    c[0] *= math.sqrt(0.5)
    return c.to(dtype=dtype)


def _factor_pair(d):
    a = math.isqrt(d)
    while d % a:
        a -= 1
    return a, d // a


def _init_haar(tensor, scale=1.0):
    with torch.no_grad():
        q, r = torch.linalg.qr(torch.randn_like(tensor, dtype=torch.float32))
        q = q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)
        tensor.copy_((q * scale).to(tensor.dtype))


class ClosMonarchLinear(nn.Module):
    """Balanced O(d^(3/2)) 3-factor Clos-Monarch (or 2-factor Hadamard-Clos).

    Supports parallel stacked maps (in_features -> m*in_features, or m*out -> out)
    so QKV (m=3) and Gate+Up (m=6) fuse input reshapes and kernel launches.
    """
    def __init__(self, in_features, out_features=None, factors=3, use_hadamard=False):
        super().__init__()
        out_features = in_features if out_features is None else out_features
        d, big = sorted((in_features, out_features))
        if factors not in (2, 3) or d <= 0 or big % d:
            raise ValueError("Require 2 or 3 factors and an integral aspect ratio")
        a, b = _factor_pair(d)
        m = big // d
        self.in_features, self.out_features = in_features, out_features
        self.a, self.b, self.m, self.factors = a, b, m, factors
        self.use_hadamard = bool(use_hadamard and factors == 2)
        self.b1 = nn.Parameter(torch.empty(m, b, a, a))
        self.b2 = nn.Parameter(torch.empty(m, a, b, b))
        self.b3 = nn.Parameter(torch.empty(m, b, a, a)) if factors == 3 else None
        if self.use_hadamard:
            self.register_buffer("h_out", _walsh_hadamard(a), persistent=False)
        else:
            self.h_out = None
        self.reset_balanced(gain=1.0)

    def reset_balanced(self, gain=1.0):
        """Distribute total gain^(1/k) symmetrically across all learnable legs."""
        eff_gain = float(gain)
        if self.in_features > self.out_features:
            eff_gain /= math.sqrt(self.m)
        leg_scale = eff_gain ** (1.0 / self.factors)
        _init_haar(self.b1, leg_scale)
        _init_haar(self.b2, leg_scale)
        if self.b3 is not None:
            _init_haar(self.b3, leg_scale)
        self._init_eff_gain = eff_gain

    def mu_p_lr_mult(self):
        """Relative LR multiplier so ||dW||_F / ||W||_F matches a dense layer."""
        g = max(getattr(self, "_init_eff_gain", 1.0), 1e-4)
        k = self.factors
        # Balanced leg RMS = g^(1/k) / sqrt(a); Dense RMS = g / sqrt(d)
        # Conservative k denominator (upper-bounding aligned leg perturbations).
        return math.sqrt(self.b) / (k * (g ** (1.0 - 1.0 / k)))

    def forward(self, x):
        if x.size(-1) != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        a, b = self.a, self.b
        # [T, in_copies, b, a] -> [in_copies, b, T, a]
        y = x.reshape(-1, self.in_features // (a * b), b, a).permute(1, 2, 0, 3)
        y = y @ self.b1.mT
        y = (y.transpose(1, 3) @ self.b2.mT).transpose(1, 3)
        if self.b3 is not None:
            y = y @ self.b3.mT
        elif self.h_out is not None:
            y = y @ self.h_out.to(y.dtype).mT
        if self.in_features > self.out_features:
            y = y.sum(0, keepdim=True)
        return y.permute(2, 0, 1, 3).reshape(*x.shape[:-1], self.out_features)


class HMonLowRankLinear(nn.Module):
    """2-leg Hadamard-Clos (T7 rank a/a, k=2) + parallel dense low-rank highway U V^T.

    Chooses bottleneck rank r_bot = round(m * d * a / (in + out)) so total parameters
    match 3-factor ClosMonarch (3 * m * d^(3/2)) across square and rectangular shapes!
    """
    def __init__(self, in_features, out_features=None, rank=None):
        super().__init__()
        out_features = in_features if out_features is None else out_features
        d, big = sorted((in_features, out_features))
        a, b = _factor_pair(d)
        m = big // d
        r_bot = rank if rank is not None else max(4, round(m * d * a / (in_features + out_features)))
        self.in_features, self.out_features, self.rank, self.m = in_features, out_features, r_bot, m
        self.mon = ClosMonarchLinear(in_features, out_features, factors=2, use_hadamard=True)
        # Shared dense low-rank highway [in -> r_bot -> out] (runs on cuBLAS Tensor Cores!)
        self.v = nn.Linear(in_features, r_bot, bias=False)
        self.u = nn.Linear(r_bot, out_features, bias=False)
        self.reset_balanced(gain=1.0)

    def reset_balanced(self, gain=1.0):
        # Split initial variance cleanly: Monarch carries full orthogonal frame,
        # low-rank highway starts small (near-zero U, unit-scale V) for clean residual startup.
        self.mon.reset_balanced(gain=gain)
        eff = float(gain) / math.sqrt(self.in_features)
        with torch.no_grad():
            nn.init.normal_(self.v.weight, std=1.0 / math.sqrt(self.in_features))
            nn.init.normal_(self.u.weight, std=0.1 * eff * math.sqrt(self.in_features / self.u.in_features))

    def forward(self, x):
        return self.mon(x) + self.u(self.v(x))


def _soft_ball(v):
    """Direction-preserving smooth norm bound ||v_out||_2 < sqrt(d_h)."""
    d_h = v.size(-1)
    norm_sq = (v * v).sum(-1, keepdim=True)
    return v * torch.rsqrt(1.0 + norm_sq / float(d_h))


def invert_unit_lower_doubling(lower_strict):
    """Exact inverse of (I + L) for strictly lower-triangular L via log2(c) batched GEMMs.

    Avoids cuBLAS strsmBatched (solve_triangular) and runs purely on matmul kernels
    with zero Python loops over blocks. Supports any power-of-2 chunk size c (16, 32, 64).
    """
    c = lower_strict.size(-1)
    assert c > 0 and (c & (c - 1)) == 0, "Block-doubling requires power-of-2 chunk size"
    lead = lower_strict.shape[:-2]
    inv = torch.eye(c, device=lower_strict.device, dtype=lower_strict.dtype)
    inv = inv.expand_as(lower_strict).clone()
    s = 1
    while s < c:
        nblk = c // (2 * s)
        inv_view = inv.view(*lead, nblk, 2 * s, nblk, 2 * s)
        l_view = lower_strict.view(*lead, nblk, 2 * s, nblk, 2 * s)
        inv_d = torch.diagonal(inv_view, dim1=-4, dim2=-2).movedim(-1, -3)  # [..., nblk, 2s, 2s]
        l_d = torch.diagonal(l_view, dim1=-4, dim2=-2).movedim(-1, -3)
        a_inv = inv_d[..., :s, :s]
        b_inv = inv_d[..., s:, s:]
        c_blk = l_d[..., s:, :s]
        off = -(b_inv @ c_blk @ a_inv)  # [..., nblk, s, s]
        out = inv.clone()
        idx = torch.arange(nblk, device=lower_strict.device)
        flat = out.view(-1, nblk, 2, s, nblk, 2, s)
        # Advanced indexing with two `idx` puts nblk at dim 0: [nblk, B_flat, s, s]
        flat[:, idx, 1, :, idx, 0, :] = off.reshape(-1, nblk, s, s).transpose(0, 1)
        inv = out
        s *= 2
    return inv


def sequential_gated_delta(q, k, v, a, beta, *, return_state=False):
    """Reference for Contractive Householder Gated Delta (beta in (0, 2))."""
    with md.autocast_fp16(False):
        q, k, v, a, beta = (x.float() for x in (q, k, v, a, beta))
        state = q.new_zeros(*q.shape[:2], v.size(-1), q.size(-1))
        reads = []
        for qt, kt, vt, at, bt in zip(*(x.unbind(2) for x in (q, k, v, a, beta))):
            reads.append((state @ qt.unsqueeze(-1)).squeeze(-1))
            decayed = at[..., None, None] * state
            error = vt.unsqueeze(-1) - decayed @ kt.unsqueeze(-1)
            state = decayed + (bt[..., None, None] * error) @ kt.unsqueeze(-2)
        y = torch.stack(reads, 2)
        return (y, state) if return_state else y


def chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32, *, return_state=False):
    """Batched WY solve using exact block-doubling inverse (no solve_triangular).

    Supports Contractive Householder beta in (0, 2) with exact spectral norm a_t <= CAP.
    """
    with md.autocast_fp16(False):
        c, n, d = chunk_size, q.size(2), q.size(-1)
        pad = -n % c

        def tiles(x):
            return F.pad(x.float(), (0, 0, 0, pad)).unflatten(2, (-1, c))

        q, k, v = map(tiles, (q, k, v))
        a = F.pad(a.float(), (0, pad), value=1.0).unflatten(2, (-1, c))
        beta = F.pad(beta.float(), (0, pad)).unflatten(2, (-1, c)).unsqueeze(-1)
        lower = torch.ones(c, c, device=a.device, dtype=torch.bool).tril(-1)
        decay = torch.where(lower, a.unsqueeze(-1), 1.0).cumprod(-2)
        prefix = a.cumprod(-1)
        lhs_strict = ((beta * k) @ k.mT) * decay * lower
        inv_lhs = invert_unit_lower_doubling(lhs_strict)
        rhs = torch.cat((beta * v, (beta * prefix.unsqueeze(-1)) * k), -1)
        wy = inv_lhs @ rhs
        u, w = wy.split((v.size(-1), d), -1)
        state = k.new_zeros(*k.shape[:2], d, v.size(-1))
        states, errors = [], []
        end_keys = (decay[..., -1, :, None] * k).mT
        chunks = (u, w, prefix[..., -1, None, None], end_keys)
        for ui, wi, decay_i, ki in zip(*(x.unbind(2) for x in chunks)):
            states.append(state)
            error = ui - wi @ state
            errors.append(error)
            state = decay_i * state + ki @ error
        before = F.pad(prefix[..., :-1], (1, 0), value=1.0)
        through = F.pad(decay[..., :-1, :], (0, 0, 1, 0)) * lower
        y = ((q * before.unsqueeze(-1)) @ torch.stack(states, 2)
             + ((q @ k.mT) * through) @ torch.stack(errors, 2))
        y = y.flatten(2, 3)[:, :, :n]
        return (y, state.mT) if return_state else y


def last_2_successors_ref(ids):
    """Exact Python reference for O(1) online last-2-successor tracking."""
    rows = []
    for seq in ids.tolist():
        cell, row = {}, []
        empty = (-1, -1)
        for t, token in enumerate(seq):
            if t >= 2:
                source = seq[t - 2]
                cell[source] = (t - 1, cell.get(source, empty)[0])
            row.append(cell.get(token, empty))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long, device=ids.device)


def last_2_successors(ids):
    """Zero-sync pure-GPU O(N) radix-sort last-2-successor plan (0-diff vs reference)."""
    b, n = ids.shape
    device = ids.device
    if n <= 2:
        return torch.full((b, n, 2), -1, dtype=torch.long, device=device)
    t = torch.arange(n, dtype=torch.long, device=device).unsqueeze(0)
    # Pack (token_id, position) into unique strictly-ordered int64 keys (supports N < 2^20 = 1M)
    keys = (ids.long() << 20) | t
    order = torch.argsort(keys, dim=-1)
    sorted_ids = ids.gather(1, order)
    # At sorted position j (time cur = order[j]), at most 1 prior occurrence can be at cur - 1.
    # Inspect offsets 1, 2, 3 to get the 2 most recent occurrences at time <= cur - 2.
    cands = []
    for d_off in (1, 2, 3):
        cand = torch.full((b, n), -1, dtype=torch.long, device=device)
        if n > d_off:
            same = sorted_ids[:, d_off:] == sorted_ids[:, :-d_off]
            prev_pos = order[:, :-d_off]
            cur_pos = order[:, d_off:]
            valid = same & (prev_pos <= cur_pos - 2)
            cand[:, d_off:] = torch.where(valid, prev_pos + 1, -1)
        cands.append(cand)
    c0, c1, c2 = cands
    first = torch.where(c0 >= 0, c0, c1)
    second = torch.where(c0 >= 0, c1, c2)
    packed = torch.stack((first, second), -1)
    out = torch.empty_like(packed)
    out.scatter_(1, order.unsqueeze(-1).expand(-1, -1, 2), packed)
    return out


def _gather(x, index):
    return x.gather(1, index.clamp_min(0).unsqueeze(-1).expand(-1, -1, x.size(-1)))


def erase_weights(keep, slots):
    log_prefix = keep.float().clamp_min(1e-6).log().cumsum(1)
    past = log_prefix.gather(1, slots.clamp_min(0).flatten(1)).view_as(slots)
    weights = (log_prefix.unsqueeze(-1) - past).clamp(-30.0, 0.0).exp()
    return weights.masked_fill(slots < 0, 0.0)


class CopyPointer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.keep = nn.Linear(dim, 1)
        self.read = nn.Linear(dim, 1)
        nn.init.zeros_(self.keep.weight)
        nn.init.zeros_(self.read.weight)
        nn.init.constant_(self.keep.bias, 4.5)
        nn.init.constant_(self.read.bias, -3.0)

    def weights(self, x, slots):
        with md.autocast_fp16(False):
            x = x.float()
            context = F.pad(x[:, :-1], (0, 0, 1, 0))
            first, second = slots.unbind(-1)

            def score(s):
                dot = (context * _gather(x, s - 2)).sum(-1)
                return dot.masked_fill(s < 2, 0.0) * (x.size(-1) ** -0.5)

            p = (score(first) - score(second)).sigmoid().masked_fill(second < 0, 1.0)
            keep = self.keep(x).squeeze(-1).sigmoid()
            return torch.stack((p, 1.0 - p), -1) * erase_weights(keep, slots)

    def forward(self, x, slots):
        weights = self.weights(x, slots)
        with md.autocast_fp16(False):
            xf = x.float()
            mix = sum(weights[..., i:i + 1] * _gather(xf, slots[..., i]) for i in range(2))
            return self.read(xf).sigmoid() * mix


class CausalShortConv(nn.Module):
    """Lightweight causal depthwise k=4 short-conv + SiLU (GDN / Mamba-2 style)."""
    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0
            self.conv.bias.zero_()

    def forward(self, x):
        # x: [B, N, D]
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return F.silu(self.conv(y)).transpose(1, 2)


class DeltaOutputGate(nn.Module):
    """O(d * r) low-rank channel-wise output gate (prevents O(d^2) dense gate)."""
    def __init__(self, dim, rank=16):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.down.weight, std=dim ** -0.5)
            nn.init.zeros_(self.up.weight)
            nn.init.constant_(self.up.bias, -1.0)  # sigmoid(-1) = 0.27 matches initial window RMS

    def forward(self, x):
        return self.up(F.silu(self.down(x))).sigmoid()


class MixerV62(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer, chunk_size):
        super().__init__()
        if dim % (2 * heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        self.heads, self.d, self.window, self.chunk_size = heads, dim // heads, window, chunk_size
        self.proj_mode = proj_mode

        def make_proj(in_f, out_f):
            if proj_mode == "clos3":
                return ClosMonarchLinear(in_f, out_f, factors=3)
            if proj_mode == "hmon_lr":
                return HMonLowRankLinear(in_f, out_f)
            if proj_mode == "hmon2":
                return ClosMonarchLinear(in_f, out_f, factors=2, use_hadamard=True)
            return nn.Linear(in_f, out_f, bias=False)

        # Fused QKV projection (cuts kernel launches & input permutes 3x -> 1x!)
        self.wqkv = make_proj(dim, 3 * dim)
        self.wo = make_proj(dim, dim)
        self.key_conv = md.CausalKeyConv(dim, heads) if contextual else None
        # Always-on Delta short-conv in prose (keeps window strictly local W=24 with 0 leak!)
        self.delta_q_conv = None if contextual else CausalShortConv(dim, 4)
        self.delta_k_conv = None if contextual else CausalShortConv(dim, 4)
        self.delta_v_conv = None if contextual else CausalShortConv(dim, 4)
        self.null_key = nn.Parameter(torch.zeros(heads, self.d))
        freq = 10000.0 ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)
        if contextual:
            freq[max(1, self.d // 8):] = 0.0
        angles = torch.outer(torch.arange(length, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.delta_gates = nn.Linear(dim, 2 * heads)
        nn.init.zeros_(self.delta_gates.weight)
        with torch.no_grad():
            # Log-spaced multi-timescale head decay ladder (L1-BIBO horizon: fast -> 400+ tok)
            if heads > 1:
                a_biases = torch.linspace(2.2, 6.9, heads)
            else:
                a_biases = torch.tensor([4.5])
            self.delta_gates.bias[:heads].copy_(a_biases)
            # Householder beta = 2 * sigmoid(raw): init raw = -1.0 -> beta = 0.538
            self.delta_gates.bias[heads:].fill_(-1.0)
        self.delta_norm = md.RMSNorm(self.d)
        self.delta_gate = DeltaOutputGate(dim, rank=max(16, 4 * heads))
        self.pointer = CopyPointer(dim) if pointer else None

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

    def forward(self, x, slots):
        q_raw, k_raw, v_raw = self.wqkv(x).chunk(3, dim=-1)
        q = self.split(q_raw)
        k = self.split(self.key_conv(k_raw) if self.key_conv is not None else k_raw)
        v = self.split(v_raw)
        window = self.window_read(q, k, v, k_raw)

        # Delta branch: phrase-contextual short-conv in prose, soft-ball value bound,
        # Contractive Householder beta in (0, 2), per-head RMSNorm + channel output gate.
        if self.delta_q_conv is not None:
            qd = self.split(self.delta_q_conv(q_raw))
            kd = self.split(self.delta_k_conv(k_raw))
            vd = self.split(self.delta_v_conv(v_raw))
        else:
            qd, kd, vd = q, k, v

        with md.autocast_fp16(False):
            a_raw, beta_raw = self.delta_gates(x.float()).transpose(1, 2).chunk(2, dim=1)
            a = CAP * a_raw.sigmoid()
            beta = 2.0 * beta_raw.sigmoid()
        delta = chunkwise_gated_delta(
            F.normalize(qd.float(), dim=-1, eps=1e-6),
            F.normalize(kd.float(), dim=-1, eps=1e-6),
            _soft_ball(vd.float()),
            a, beta, self.chunk_size,
        )
        with md.autocast_fp16(False):
            delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
            delta = self.delta_gate(x.float()) * delta
            mixed = window.transpose(1, 2).reshape_as(x) + delta
        if self.pointer is not None:
            mixed = mixed + self.pointer(x, slots)
        return self.wo(mixed.to(x.dtype))


class StructuredSwiGLUV62(nn.Module):
    """Fused Gate+Up O(d^(3/2)) SwiGLU (cuts input permutes & kernel launches in half)."""
    def __init__(self, dim, hidden, proj_mode):
        super().__init__()
        if proj_mode == "clos3":
            self.gate_up = ClosMonarchLinear(dim, 2 * hidden, factors=3)
            self.down = ClosMonarchLinear(hidden, dim, factors=3)
        elif proj_mode == "hmon_lr":
            self.gate_up = HMonLowRankLinear(dim, 2 * hidden)
            self.down = HMonLowRankLinear(hidden, dim)
        elif proj_mode == "hmon2":
            self.gate_up = ClosMonarchLinear(dim, 2 * hidden, factors=2, use_hadamard=True)
            self.down = ClosMonarchLinear(hidden, dim, factors=2, use_hadamard=True)
        else:
            self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
            self.down = nn.Linear(hidden, dim, bias=False)
        self.hidden = hidden

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class BlockV62(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer, chunk_size, hidden):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = MixerV62(dim, heads, length, window, contextual, proj_mode, pointer, chunk_size)
        self.norm2 = md.RMSNorm(dim)
        self.ffn = StructuredSwiGLUV62(dim, hidden, proj_mode)

    def f(self, v, slots):
        return self.mixer(self.norm1(v), slots)

    def g(self, u):
        return self.ffn(self.norm2(u))


def quantize(x):
    return (x.float() * LATTICE_SCALE).round().to(torch.int64)


def dequantize(q):
    return q.float() / LATTICE_SCALE


class _STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, rail, increment):
        ctx.has_increment = increment is not None
        return dequantize(q)

    @staticmethod
    def backward(ctx, grad):
        return None, grad, grad if ctx.has_increment else None


class _LatticeReversible(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, v, uq, vq, slots, blocks, alpha, *params):
        ctx.blocks, ctx.alpha = blocks, alpha
        ctx.amp = torch.is_autocast_enabled()
        for block in blocks:
            uq = uq + quantize(alpha * block.f(dequantize(vq), slots).float())
            vq = vq + quantize(alpha * block.g(dequantize(uq)).float())
        ctx.save_for_backward(uq, vq, slots, *params)
        ctx.mark_non_differentiable(uq, vq)
        ctx.set_materialize_grads(False)
        return dequantize(uq), dequantize(vq), uq, vq

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        uq, vq, slots, *params = ctx.saved_tensors
        grads = {}
        if du is None:
            du = torch.zeros_like(uq, dtype=torch.float32)
        if dv is None:
            dv = torch.zeros_like(vq, dtype=torch.float32)
        with torch.enable_grad(), md.autocast_fp16(ctx.amp):
            for block in reversed(ctx.blocks):
                u_in = dequantize(uq).detach().requires_grad_(True)
                dg = ctx.alpha * block.g(u_in).float()
                vq = vq - quantize(dg.detach())
                g_params = list(block.norm2.parameters()) + list(block.ffn.parameters())
                got = torch.autograd.grad(dg, (u_in, *g_params), dv, allow_unused=True)
                du = du + got[0]
                for p, g in zip(g_params, got[1:]):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g
                v_in = dequantize(vq).detach().requires_grad_(True)
                df = ctx.alpha * block.f(v_in, slots).float()
                uq = uq - quantize(df.detach())
                f_params = list(block.norm1.parameters()) + list(block.mixer.parameters())
                got = torch.autograd.grad(df, (v_in, *f_params), du, allow_unused=True)
                dv = dv + got[0]
                for p, g in zip(f_params, got[1:]):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g
        return (du, dv, None, None, None, None, None, *(grads.get(p) for p in params))


def _select(x, positions):
    if positions is None:
        return x
    if isinstance(positions, (int, tuple, list)):
        return x[:, positions]
    return x[torch.arange(x.size(0), device=x.device), positions]


class ChordV62(nn.Module):
    proj_mode = "clos3"
    pointer = True

    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True,
                 contextual_keys=False, scaled_init=False, window=None, chunk_size=32,
                 hidden_dim=None, use_lattice_reversible=True, copy_boost=True):
        super().__init__()
        self.alpha = 1.0 / math.sqrt(depth)
        self.use_lattice_reversible = use_lattice_reversible
        self.window = (16 if contextual_keys else 24) if window is None else window
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            BlockV62(dim, n_heads, max_len, self.window, contextual_keys, self.proj_mode,
                     self.pointer, chunk_size, hidden_dim or 3 * dim) for _ in range(depth))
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
                    if isinstance(p, (ClosMonarchLinear, HMonLowRankLinear)):
                        p.reset_balanced(gain=gain)
                    else:
                        nn.init.normal_(p.weight, std=gain / math.sqrt(p.in_features))
                # For synthetic contextual tasks, align initial Q and K (copies 0 and 1 of wqkv)
                if (scaled_init or contextual_keys) and isinstance(mix.wqkv, ClosMonarchLinear):
                    mix.wqkv.b1.data[1].copy_(mix.wqkv.b1.data[0])
                    mix.wqkv.b2.data[1].copy_(mix.wqkv.b2.data[0])
                    if mix.wqkv.b3 is not None:
                        mix.wqkv.b3.data[1].copy_(mix.wqkv.b3.data[0])
                elif (scaled_init or contextual_keys) and isinstance(mix.wqkv, HMonLowRankLinear):
                    mix.wqkv.mon.b1.data[1].copy_(mix.wqkv.mon.b1.data[0])
                    mix.wqkv.mon.b2.data[1].copy_(mix.wqkv.mon.b2.data[0])
                    mix.wqkv.u.weight.data[dim:2 * dim].copy_(mix.wqkv.u.weight.data[:dim])

    def optimizer_param_groups(self, base_lr, base_wd):
        """Exact scale-matched muP AdamW groups for factorized Monarch & low-rank legs.

        Keeps effective ||dW||_F / ||W||_F and effective product weight decay
        (1 - lr_leg * wd_leg)^k == (1 - base_lr * base_wd) matched to Dense!
        """
        special_ids = set()
        buckets = {}  # (lr_mult, wd_mult) -> [params]
        for mod in self.modules():
            if isinstance(mod, ClosMonarchLinear):
                lr_mult = round(mod.mu_p_lr_mult(), 4)
                # Preserve exact effective product decay: k * (lr_mult * wd_mult) == 1
                wd_mult = round(1.0 / (mod.factors * lr_mult), 6)
                for p in mod.parameters():
                    special_ids.add(id(p))
                    buckets.setdefault((lr_mult, wd_mult), []).append(p)
            elif isinstance(mod, HMonLowRankLinear):
                # 2-factor low-rank highway U V^T: halve weight decay so product decay matches 1x
                for p in (mod.u.weight, mod.v.weight):
                    special_ids.add(id(p))
                    buckets.setdefault((1.0, 0.5), []).append(p)
        decay, no_decay = [], []
        for p in self.parameters():
            if id(p) in special_ids:
                continue
            (decay if p.ndim >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "lr": base_lr, "weight_decay": base_wd, "lr_mult": 1.0},
            {"params": no_decay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        for (lr_mult, wd_mult), params in sorted(buckets.items()):
            groups.append({
                "params": params,
                "lr": base_lr * lr_mult,
                "weight_decay": base_wd * wd_mult,
                "lr_mult": lr_mult,
            })
        return groups

    def qkvo_parameters(self):
        return sum(md.count_params(b.mixer.wqkv) + md.count_params(b.mixer.wo) for b in self.blocks)

    def states(self, ids, stop=None):
        x = self.emb(ids)
        q = quantize(x)
        rail = _STE.apply(q, x, None)
        slots = last_2_successors(ids) if self.pointer else None
        return self.advance(ChordState(rail, rail.clone(), q, q.clone(), ids, slots), stop=stop)

    def advance(self, state, start=0, stop=None):
        blocks = self.blocks if start == 0 and stop is None else self.blocks[start:stop]
        u, v, uq, vq, ids, slots = state
        if self.use_lattice_reversible and torch.is_grad_enabled() and blocks:
            u, v, uq, vq = _LatticeReversible.apply(
                u, v, uq, vq, slots, blocks, self.alpha, *blocks.parameters())
        else:
            for block in blocks:
                df = self.alpha * block.f(v, slots).float()
                uq = uq + quantize(df)
                u = _STE.apply(uq, u, df)
                dg = self.alpha * block.g(u).float()
                vq = vq + quantize(dg)
                v = _STE.apply(vq, v, dg)
        return ChordState(u, v, uq, vq, ids, slots)

    @torch.no_grad()
    def invert(self, uq, vq, slots=None, start=0, stop=None):
        for block in reversed(self.blocks[start:stop]):
            vq = vq - quantize(self.alpha * block.g(dequantize(uq)).float())
            uq = uq - quantize(self.alpha * block.f(dequantize(vq), slots).float())
        return uq, vq

    def read(self, state, positions=None):
        x = _select((state.u + state.v) * 0.5, positions)
        logits = self.head(self.norm_f(x))
        if self.boost is None:
            return logits
        block = self.blocks[0]
        emb = self.emb(state.ids)
        initial = block.norm1(_STE.apply(quantize(emb), emb, None))
        weights = block.mixer.pointer.weights(initial, state.slots)
        ids = state.ids.gather(1, state.slots.clamp_min(0).flatten(1)).view_as(state.slots)
        ids = _select(ids, positions)
        scale = self.boost[(_select(state.slots, positions)[..., 1] >= 0).long()]
        bonus = (4.0 * scale.unsqueeze(-1) * _select(weights, positions)).to(logits.dtype)
        return logits.scatter_add(-1, ids, bonus)

    def forward(self, ids, positions=None):
        return self.read(self.states(ids), positions)


class ChordV62_HMonLR(ChordV62):
    proj_mode = "hmon_lr"


class ChordV62_HMon2(ChordV62):
    proj_mode = "hmon2"


class ChordV62_NoPtr(ChordV62):
    pointer = False


VARIANTS = (ChordV62, ChordV62_HMonLR, ChordV62_HMon2, ChordV62_NoPtr)


# ---------------- Self-tests & numerical audits ----------------

@torch.no_grad()
def check_clos_and_hmon(device):
    checks = {}
    eye = torch.eye(4, device=device)
    # Verify T7 for Clos3 AND HMon2 (fixed Hadamard H_a replacing learned B3!)
    for label, kwargs in (("T7_clos3", dict(factors=3)),
                          ("T7_hmon2", dict(factors=2, use_hadamard=True))):
        layer = ClosMonarchLinear(16, **kwargs).to(device)
        layer.b1.zero_()
        layer.b2.zero_()
        if layer.b3 is not None:
            layer.b3.zero_()
            layer.b1[0] = eye
            layer.b2[0] = eye
            layer.b3[0] = eye
            for j in range(4):
                for leg in (layer.b2, layer.b3):
                    leg[0, j, [0, j]] = eye[[j, 0]]
        else:
            layer.b1[0, 0] = eye
            for s in range(4):
                layer.b2[0, s, s, 0] = 2.0  # sqrt(a) = 2
        matrix = layer(torch.eye(16, device=device)).T
        sub = matrix[::4, :4]
        rank = int(torch.linalg.matrix_rank(sub))
        err = float((sub[:2, :2] - eye[:2, :2]).norm())
        assert rank == 4 and err < 1e-6, (label, rank, err)
        checks[label] = {"rank": rank, "residual": err}
    # Balanced init norm preservation for Clos3 and HMonLR
    for d in (128, 256):
        for gain in (1.0, 0.32):
            m3 = ClosMonarchLinear(d, factors=3).to(device)
            m3.reset_balanced(gain=gain)
            x = torch.randn(512, d, device=device)
            ratio = float(m3(x).std() / x.std())
            assert abs(ratio - gain) < 0.02 * gain, (d, gain, ratio)
            checks[f"bal_{d}_{gain}"] = {"std_ratio": ratio, "lr_mult": round(m3.mu_p_lr_mult(), 3)}
    return checks


def check_delta_householder(device):
    """Verify block-doubling WY inverse + Householder beta in (0, 2) + soft-ball norm bound."""
    shape = (2, 4, 67, 32)
    q, k = (F.normalize(torch.randn(shape, device=device), dim=-1, eps=1e-6) for _ in range(2))
    v = _soft_ball(torch.randn(shape, device=device) * 3.0)
    assert float(v.norm(dim=-1).max()) < math.sqrt(shape[-1])
    a = CAP * (torch.randn(shape[:-1], device=device) + 4.0).sigmoid()
    beta = 2.0 * torch.rand_like(a)  # full (0, 2) Householder range!
    a[:, :, 23] = 0.0  # exact reset mid-chunk
    beta[:, :, 41] = 1.999  # near-exact Householder reflection

    def run(fn, *extra):
        xs = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta)]
        y, s = fn(*xs, *extra, return_state=True)
        (y.pow(2).mean() + 0.1 * s.pow(2).mean()).backward()
        return y.detach(), s.detach(), [t.grad.detach() for t in xs]

    y0, s0, g0 = run(sequential_gated_delta)
    out = {}
    for c in (16, 32):
        yc, sc, gc = run(chunkwise_gated_delta, c)
        err = {
            "y": float((yc - y0).abs().max()),
            "state": float((sc - s0).abs().max()),
            **{name: float((a_ - b_).abs().max())
               for name, a_, b_ in zip(("dq", "dk", "dv", "da", "dbeta"), gc, g0)},
        }
        assert err["y"] < 2e-6 and err["state"] < 2e-6 and max(err.values()) < 5e-5, (c, err)
        out[str(c)] = err
    return out


@torch.no_grad()
def check_radix_successors(device):
    for vocab in (3, 16, 4096):
        ids = torch.randint(0, vocab, (8, 256), device=device)
        ref = last_2_successors_ref(ids)
        fast = last_2_successors(ids)
        assert torch.equal(ref, fast), f"Radix mismatch for vocab={vocab}"
    return "EXACT_0_DIFF"


def check_rails(model, ids, amp=False):
    device = ids.device
    results = {}
    for kind, x in (("random", model.emb(ids)), ("basis", torch.zeros_like(model.emb(ids)))):
        if kind == "basis":
            x[:, 0, 0] = 1.0
        q0 = quantize(x)
        slots = last_2_successors(ids) if model.pointer else None
        st = ChordState(dequantize(q0), dequantize(q0), q0.clone(), q0.clone(), ids, slots)
        with torch.no_grad(), md.autocast_fp16(amp):
            end = model.advance(st)
            u_rec, v_rec = model.invert(end.uq, end.vq, slots)
        changed = [int((u_rec != q0).sum()), int((v_rec != q0).sum())]
        assert changed == [0, 0], (kind, amp, changed)
        results[kind] = changed

    def grads(reversible, split):
        model.use_lattice_reversible = reversible
        model.zero_grad(set_to_none=True)
        with md.autocast_fp16(amp):
            if split:
                mid = model.states(ids, stop=2)
                logits = model.read(model.advance(mid, start=2))
                loss = logits.float().pow(2).mean() + 0.1 * mid.u.float().pow(2).mean()
            else:
                loss = model(ids).float().pow(2).mean()
        (loss * (4096.0 if amp else 1.0)).backward()
        return {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}

    worst_rel, worst_global, worst_name = 0.0, 0.0, ""
    for split in (False, True):
        g_ref, g_rev = grads(False, split), grads(True, split)
        num, den = 0.0, 0.0
        for name, a_ in g_ref.items():
            b_ = g_rev[name]
            d_ = float((a_ - b_).norm())
            n_ = float(a_.norm())
            num += d_ * d_
            den += n_ * n_
            rel = d_ / max(n_, 1e-6)
            if rel > worst_rel:
                worst_rel, worst_name = rel, f"{name}(split={split})"
        worst_global = max(worst_global, math.sqrt(num / max(den, 1e-12)))
    limit = 1.5e-2 if amp else 2e-4
    assert worst_rel < limit, f"{worst_name}: {worst_rel} >= {limit}"
    assert worst_global < (2.5e-3 if amp else 1e-5), worst_global
    return {"changed_integers": results, "grad_max_rel": worst_rel,
            "global_rel": worst_global, "worst_param": worst_name}


def check_window_locality(device):
    out = {}
    for w, contextual in ((16, True), (24, False)):
        mix = MixerV62(64, 4, 96, w, contextual, "clos3", False, 32).to(device).eval()
        x = torch.randn(2, 48, 64, device=device)
        x2 = x.clone()
        x2[:, :10] = torch.randn_like(x2[:, :10])
        with torch.no_grad():
            def win(inp):
                qr, kr, vr = mix.wqkv(inp).chunk(3, dim=-1)
                k = mix.split(mix.key_conv(kr) if mix.key_conv is not None else kr)
                return mix.window_read(mix.split(qr), k, mix.split(vr), kr)
            diff = (win(x)[:, :, 10 + w:] - win(x2)[:, :, 10 + w:]).abs().max()
        assert float(diff) == 0.0, (w, float(diff))
        out[str(w)] = float(diff)
    return out


def self_test():
    torch.manual_seed(4099)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    report = {
        "device": str(device),
        "clos_hmon": check_clos_and_hmon(device),
        "delta_householder": check_delta_householder(device),
        "radix_successors": check_radix_successors(device),
        "window_locality": check_window_locality(device),
        "models": {},
    }
    ids = torch.randint(0, 160, (2, 48), device=device)
    for cls in VARIANTS:
        torch.manual_seed(4099)
        m = cls(160, 128, 4, 4, 96, **md.SYNTHETIC).to(device)
        info = {"synth_params": md.count_params(m),
                "fp32": check_rails(m, ids, amp=False)}
        if device.type == "cuda":
            info["amp"] = check_rails(m, ids, amp=True)
        # Check prose shape params too
        mp = cls(4096, 256, 6, 4, 1024).to(device)
        info["prose_256_params"] = md.count_params(mp)
        info["prose_256_qkvo_comp"] = round(4 * 256 * 256 * 6 / mp.qkvo_parameters(), 2)
        report["models"][cls.__name__] = info
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    if p.parse_args().self_test:
        self_test()
