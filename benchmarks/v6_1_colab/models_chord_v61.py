# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.1. Run with --self-test on CPU or CUDA."""
import argparse
import json
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import models_dense as md
else:
    import models_dense as md


CAP = 0.999
LATTICE_SCALE = float(1 << 30)


class ClosMonarchLinear(nn.Module):
    """Independent square maps stacked vertically or horizontally for the FFN.

    Layout inside a leg is [parallel map, block, output, input]. No expanded
    dense matrix is constructed in either direction of differentiation.
    """
    def __init__(self, in_features, out_features=None, factors=3):
        super().__init__()
        out_features = in_features if out_features is None else out_features
        d, big = sorted((in_features, out_features))
        if factors not in (2, 3) or d <= 0 or big % d:
            raise ValueError("Require two or three factors and an integral aspect ratio")
        a = math.isqrt(d)
        while d % a:
            a -= 1
        b, m = d // a, big // d
        self.in_features, self.out_features = in_features, out_features
        self.a, self.b, self.m, self.factors = a, b, m, factors
        self.b1 = nn.Parameter(torch.empty(m, b, a, a))
        self.b2 = nn.Parameter(torch.empty(m, a, b, b))
        self.b3 = nn.Parameter(torch.empty(m, b, a, a)) if factors == 3 else None
        # Independent Haar orthogonal legs have E[w_ij²] = 1 / fan_in.
        # In particular the entire square product preserves the input norm.
        with torch.no_grad():
            for p in self.parameters():
                q, r = torch.linalg.qr(torch.randn_like(p))
                p.copy_(q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2))
            if in_features > out_features:
                (self.b3 if factors == 3 else self.b2).div_(math.sqrt(m))

    def forward(self, x):
        if x.size(-1) != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features")
        a, b = self.a, self.b
        # Convert [tokens, copies, b, a] to [copies, b, tokens, a].
        y = x.reshape(-1, self.in_features // (a*b), b, a).permute(1, 2, 0, 3)
        y = y @ self.b1.mT
        y = (y.transpose(1, 3) @ self.b2.mT).transpose(1, 3)
        if self.b3 is not None:
            y = y @ self.b3.mT
        if self.in_features > self.out_features:
            y = y.sum(0, keepdim=True)
        return y.permute(2, 0, 1, 3).reshape(*x.shape[:-1], self.out_features)


def sequential_gated_delta(q, k, v, a, beta, *, return_state=False):
    """Reference with [B,H,T,D] unit queries/keys, bounded values, [B,H,T] gates."""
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


def chunkwise_gated_delta(q, k, v, a, beta, chunk_size=16, *, return_state=False):
    """Batched WY solve for pre-write reads. Shapes as in sequential_gated_delta.

    Write e_i k_i^T after contracting the old memory. With D_ij = prod(a[j+1:i+1])
    and P_i = prod(a[:i+1]), the innovations within a chunk satisfy
      (I + tril(beta_i D_ij <k_i,k_j>, -1)) E = beta (V - P K S_in^T).
    Solve for both terms at once. Only S_in must propagate chunk by chunk.
    Exclusive prefixes are needed for the reads but inclusive ones for writes.
    """
    with md.autocast_fp16(False):
        c, n, d = chunk_size, q.size(2), q.size(-1)
        pad = -n % c

        def tiles(x):
            return F.pad(x.float(), (0, 0, 0, pad)).unflatten(2, (-1, c))

        q, k, v = map(tiles, (q, k, v))
        a = F.pad(a.float(), (0, pad), value=1.).unflatten(2, (-1, c))
        beta = F.pad(beta.float(), (0, pad)).unflatten(2, (-1, c)).unsqueeze(-1)
        lower = torch.ones(c, c, device=a.device, dtype=torch.bool).tril(-1)
        # Products avoid dividing by a prefix, even when a reset is exactly zero.
        decay = torch.where(lower, a.unsqueeze(-1), 1.).cumprod(-2)
        prefix = a.cumprod(-1)
        lhs = ((beta * k) @ k.mT) * decay * lower
        rhs = torch.cat((beta * v, (beta * prefix.unsqueeze(-1)) * k), -1)
        wy = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        u, w = wy.split((v.size(-1), d), -1)
        # Work with transposed memory [key, value] for row-vector products.
        state = k.new_zeros(*k.shape[:2], d, v.size(-1))
        states, errors = [], []
        end_keys = (decay[..., -1, :, None] * k).mT
        # Unbind once so backward does not scatter into an entire sequence
        # for each chunk. All other products and the solve are fully batched.
        chunks = (u, w, prefix[..., -1, None, None], end_keys)
        for ui, wi, decay_i, ki in zip(*(x.unbind(2) for x in chunks)):
            states.append(state)
            error = ui - wi @ state
            errors.append(error)
            state = decay_i * state + ki @ error
        before = F.pad(prefix[..., :-1], (1, 0), value=1.)
        through = F.pad(decay[..., :-1, :], (0, 0, 1, 0)) * lower
        y = ((q * before.unsqueeze(-1)) @ torch.stack(states, 2)
             + ((q @ k.mT) * through) @ torch.stack(errors, 2))
        y = y.flatten(2, 3)[:, :, :n]
        return (y, state.mT) if return_state else y


def last_2_successors(ids):
    """Track D's O(1) online update per ID. Plan once and share across layers."""
    rows = []
    for seq in ids.tolist():
        cell, row = {}, []
        empty = (-1, -1)
        for t, token in enumerate(seq):
            if t >= 2:
                source = seq[t-2]
                cell[source] = (t-1, cell.get(source, empty)[0])
            row.append(cell.get(token, empty))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long, device=ids.device)


def _gather(x, index):
    return x.gather(1, index.clamp_min(0).unsqueeze(-1).expand(-1, -1, x.size(-1)))


def erase_weights(keep, slots):
    log_prefix = keep.float().clamp_min(1e-6).log().cumsum(1)
    past = log_prefix.gather(1, slots.clamp_min(0).flatten(1)).view_as(slots)
    weights = (log_prefix.unsqueeze(-1) - past).clamp(-30., 0.).exp()
    return weights.masked_fill(slots < 0, 0.)


class CopyPointer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.keep = nn.Linear(dim, 1)
        self.read = nn.Linear(dim, 1)
        nn.init.zeros_(self.keep.weight)
        nn.init.zeros_(self.read.weight)
        nn.init.constant_(self.keep.bias, 4.5)
        nn.init.constant_(self.read.bias, -3.)

    def weights(self, x, slots):
        with md.autocast_fp16(False):
            # Compare the live context preceding each matching ID to the
            # current preceding context. A key at offset zero has no context.
            x = x.float()
            context = F.pad(x[:, :-1], (0, 0, 1, 0))
            first, second = slots.unbind(-1)

            def score(s):
                dot = (context * _gather(x, s-2)).sum(-1)
                return dot.masked_fill(s < 2, 0.) * (x.size(-1) ** -.5)

            p = (score(first) - score(second)).sigmoid().masked_fill(second < 0, 1.)
            keep = self.keep(x).squeeze(-1).sigmoid()
            return torch.stack((p, 1.-p), -1) * erase_weights(keep, slots)

    def forward(self, x, slots):
        weights = self.weights(x, slots)
        with md.autocast_fp16(False):
            xf = x.float()
            mix = sum(weights[..., i:i+1] * _gather(xf, slots[..., i]) for i in range(2))
            return self.read(xf).sigmoid() * mix


class Mixer(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, factors, pointer, chunk_size):
        super().__init__()
        if dim % (2*heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        self.heads, self.d, self.window, self.chunk_size = heads, dim//heads, window, chunk_size

        def project():
            if factors:
                return ClosMonarchLinear(dim, factors=factors)
            return nn.Linear(dim, dim, bias=False)

        self.wq, self.wk, self.wv, self.wo = (project() for _ in range(4))
        self.key_conv = md.CausalKeyConv(dim, heads) if contextual else None
        self.null_key = nn.Parameter(torch.zeros(heads, self.d))
        freq = 10000. ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)
        if contextual:
            freq[max(1, self.d // 8):] = 0.
        angles = torch.outer(torch.arange(length, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.delta_gates = nn.Linear(dim, 2*heads)
        nn.init.zeros_(self.delta_gates.weight)
        with torch.no_grad():
            self.delta_gates.bias[:heads].fill_(4.)
            self.delta_gates.bias[heads:].zero_()
        self.pointer = CopyPointer(dim) if pointer else None

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.d)).transpose(1, 2)

    def _boundary(self, raw, q, w):
        # At the j-th key in a full window only taps 0..j are legal.
        # Replace these logits outright. Subtracting forbidden contributions
        # from a rounded convolution would leave a floating-point side channel.
        taps = self.key_conv.weight[:, 0].float()
        keys, partial = [], 0.
        n = raw.size(1)
        for j in range(min(w, self.heads)):
            shifted = F.pad(raw[:, :max(0, n-j)], (0, 0, j, 0))[:, :n] if j else raw
            partial = partial + shifted * taps[:, -1-j]
            rotated = md.apply_rope(self.split(partial), self.cos, self.sin)
            lag = w-1-j
            aligned = F.pad(rotated, (0, 0, lag, 0))[:, :, :n]
            keys.append((q * aligned).sum(-1))
        return torch.stack(keys, -1)

    def window_read(self, q, k, v, raw=None):
        """O(TW) attention with a zero-valued null at column zero.

        Each tile of W queries shares 2W-1 keys. Its mask selects the W
        allowed keys per query. The raw projection supplies truncated taps.
        """
        with md.autocast_fp16(False):
            w, n = self.window, q.size(2)
            pad = -n % w
            q = md.apply_rope(q.float(), self.cos, self.sin)
            k = md.apply_rope(k.float(), self.cos, self.sin)

            def keys(x):
                return F.pad(x, (0, 0, w-1, pad)).unfold(2, 2*w-1, w).transpose(-1, -2)

            queries = F.pad(q, (0, 0, 0, pad)).unflatten(2, (-1, w))
            scores = queries @ keys(k).mT
            row = torch.arange(w, device=q.device)[:, None]
            col = torch.arange(2*w-1, device=q.device)
            if self.key_conv is not None:
                edge = self._boundary(raw.float(), q, w)
                edge = F.pad(edge, (0, 0, 0, pad)).unflatten(2, (-1, w))
                idx = row + col[:edge.size(-1)]
                scores = scores.scatter(-1, idx.expand_as(edge), edge)
            start = torch.arange(0, n, w, device=q.device)[:, None, None]
            valid = (col >= row) & (col < row + w) & (col + start >= w - 1)
            null = (queries * self.null_key[None, :, None, None]).sum(-1, keepdim=True)
            logits = torch.cat((null, scores.masked_fill(~valid, -math.inf)), -1)
            weights = (logits * (self.d ** -.5)).softmax(-1)
            return (weights[..., 1:] @ keys(v.float())).flatten(2, 3)[:, :, :n]

    def forward(self, x, slots):
        q, raw, v = self.split(self.wq(x)), self.wk(x), self.split(self.wv(x))
        k = self.split(self.key_conv(raw) if self.key_conv is not None else raw)
        window = self.window_read(q, k, v, raw)
        with md.autocast_fp16(False):
            a, beta = self.delta_gates(x.float()).transpose(1, 2).sigmoid().chunk(2, dim=1)
        delta = chunkwise_gated_delta(F.normalize(q.float(), dim=-1, eps=1e-6),
                                      F.normalize(k.float(), dim=-1, eps=1e-6),
                                      v.float().tanh(), CAP*a, beta, self.chunk_size)
        mixed = (window + delta).transpose(1, 2).reshape_as(x)
        if self.pointer is not None:
            mixed = mixed + self.pointer(x, slots)
        return self.wo(mixed)


class StructuredSwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = ClosMonarchLinear(dim, hidden)
        self.up = ClosMonarchLinear(dim, hidden)
        self.down = ClosMonarchLinear(hidden, dim)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, factors, pointer,
                 chunk_size, hidden):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = Mixer(dim, heads, length, window, contextual, factors, pointer, chunk_size)
        self.norm2 = md.RMSNorm(dim)
        self.ffn = (StructuredSwiGLU if factors else md.SwiGLUFFN)(dim, hidden)

    def f(self, v, slots):
        return self.mixer(self.norm1(v), slots)

    def g(self, u):
        return self.ffn(self.norm2(u))


def quantize(x):
    return (x.float() * LATTICE_SCALE).round().to(torch.int64)


def dequantize(q):
    return q.float() / LATTICE_SCALE


class _STE(torch.autograd.Function):
    """Exact forward value. Identity derivative for the rail and increment."""
    @staticmethod
    def forward(ctx, q, rail, increment):
        ctx.has_increment = increment is not None
        return dequantize(q)

    @staticmethod
    def backward(ctx, grad):
        return None, grad, grad if ctx.has_increment else None


class _LatticeReversible(torch.autograd.Function):
    """Keep only final integers, route indices and parameter references."""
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

        def replay(fn, norm, op, integer, cotangent, *args):
            active = [p for mod in (norm, op) for p in mod.parameters() if p.requires_grad]
            with torch.enable_grad(), md.autocast_fp16(ctx.amp):
                x = dequantize(integer).requires_grad_()
                inc = ctx.alpha * fn(x, *args).float()
            dx, *dp = torch.autograd.grad(inc, (x, *active), cotangent)
            grads.update(zip(active, dp))
            return quantize(inc.detach()), dx

        for block in reversed(ctx.blocks):
            dg, from_g = replay(block.g, block.norm2, block.ffn, uq, dv)
            vq = vq - dg
            du = du + from_g
            df, from_f = replay(block.f, block.norm1, block.mixer, vq, du, slots)
            uq = uq - df
            dv = dv + from_f
        return (du, dv, None, None, None, None, None, *(grads.get(p) for p in params))


class ChordState(NamedTuple):
    # Float proxies carry STE gradients. Never round-trip integers through
    # these proxies on a split, even when FP32 cannot represent the low bits.
    u: torch.Tensor
    v: torch.Tensor
    uq: torch.Tensor
    vq: torch.Tensor
    ids: torch.Tensor
    slots: torch.Tensor | None

    def batch(self, index):
        return ChordState(*(x[index] if x is not None else None for x in self))

    def patch(self, donor, index, mean=False):
        """Intervene only on rails. Retain recipient IDs, slots and boost."""
        def replace(q, src):
            out = q.clone()
            out[index] = (quantize((dequantize(q[index]) + dequantize(src[index])) * .5)
                          if mean else src[index])
            return out

        u, v = replace(self.uq, donor.uq), replace(self.vq, donor.vq)
        return ChordState(dequantize(u), dequantize(v), u, v, self.ids, self.slots)


def _select(x, positions):
    if positions is None:
        return x
    if isinstance(positions, (int, tuple, list)):
        return x[:, positions]
    return x[torch.arange(x.size(0), device=x.device), positions]


class ChordV61(nn.Module):
    factors = 3
    pointer = True

    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True,
                 contextual_keys=False, scaled_init=False, window=None, chunk_size=16,
                 hidden_dim=None, use_lattice_reversible=True, copy_boost=True):
        super().__init__()
        self.alpha = 1 / math.sqrt(depth)
        self.use_lattice_reversible = use_lattice_reversible
        self.window = (16 if contextual_keys else 24) if window is None else window
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            Block(dim, n_heads, max_len, self.window, contextual_keys, self.factors,
                  self.pointer, chunk_size, hidden_dim or 3*dim) for _ in range(depth))
        self.norm_f = md.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight
        self.boost = nn.Parameter(torch.zeros(2)) if self.pointer and copy_boost else None
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, std=dim**-.5 if scaled_init else .02)
            if not tie_embeddings:
                nn.init.normal_(self.head.weight, std=dim**-.5 if scaled_init else .02)
            for block in self.blocks:
                mix, ffn = block.mixer, block.ffn
                for p in (mix.wq, mix.wk, mix.wv, mix.wo, ffn.gate, ffn.up, ffn.down):
                    # Match the dense effective output scale on the last leg.
                    gain = 1. if scaled_init else .02 * math.sqrt(p.in_features)
                    if scaled_init and p in (mix.wo, ffn.down):
                        gain /= math.sqrt(2*depth)
                    if isinstance(p, nn.Linear):
                        nn.init.normal_(p.weight, std=gain / math.sqrt(p.in_features))
                    else:
                        (p.b3 if p.factors == 3 else p.b2).mul_(gain)
                if scaled_init or contextual_keys:
                    mix.wk.load_state_dict(mix.wq.state_dict())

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
        x = _select((state.u + state.v) * .5, positions)
        logits = self.head(self.norm_f(x))
        if self.boost is None:
            return logits
        # Recompute Layer 0's exact erase/disambiguation weights from the
        # recipient input. This avoids saving activations across inverse replay.
        block = self.blocks[0]
        emb = self.emb(state.ids)
        initial = block.norm1(_STE.apply(quantize(emb), emb, None))
        weights = block.mixer.pointer.weights(initial, state.slots)
        ids = state.ids.gather(1, state.slots.clamp_min(0).flatten(1)).view_as(state.slots)
        ids = _select(ids, positions)
        scale = self.boost[(_select(state.slots, positions)[..., 1] >= 0).long()]
        bonus = (4 * scale.unsqueeze(-1) * _select(weights, positions)).to(logits.dtype)
        return logits.scatter_add(-1, ids, bonus)

    def forward(self, ids, positions=None):
        return self.read(self.states(ids), positions)


class ChordV61_Mon2(ChordV61):
    factors = 2


class ChordV61_DenseProj(ChordV61):
    factors = None


class ChordV61_NoPtr(ChordV61):
    pointer = False


VARIANTS = (ChordV61, ChordV61_Mon2, ChordV61_DenseProj, ChordV61_NoPtr)


@torch.no_grad()
def check_clos(device):
    checks = {}
    for d, n2, n3 in ((128, 3072, 4096), (256, 8192, 12288)):
        for f, expected in ((2, n2), (3, n3)):
            layer = ClosMonarchLinear(d, factors=f).to(device)
            assert md.count_params(layer) == expected
            x = torch.randn(512, d, device=device)
            ratio = float(layer(x).std() / x.std())
            assert .99 < ratio < 1.01
            checks[f"{d}x{f}"] = {"params": expected, "std_ratio": ratio}
    for m in (2, 3):
        for i, o in ((128, m*128), (m*128, 128)):
            layer = ClosMonarchLinear(i, o).to(device)
            assert md.count_params(layer) == m*4096
            x = torch.randn(512, i, device=device)
            assert .97 < float(layer(x).std() / x.std()) < 1.03

    # T7 fixes input block 0 and within-block output 0. In the two-leg
    # map every such output row is proportional to row 0 of B1[0].
    # In the three-leg map send input j through middle switch j to
    # output block j, then swap coordinate j into output coordinate 0.
    eye = torch.eye(4, device=device)
    for f in (2, 3):
        layer = ClosMonarchLinear(16, factors=f).to(device)
        layer.b1.copy_(eye)
        layer.b2.copy_(eye)
        if f == 3:
            layer.b3.copy_(eye)
            for j in range(4):
                for leg in (layer.b2, layer.b3):
                    leg[0, j, [0, j]] = eye[[j, 0]]
        matrix = layer(torch.eye(16, device=device)).T
        sub = matrix[::4, :4]
        rank = int(torch.linalg.matrix_rank(sub))
        err = float((sub[:2, :2] - eye[:2, :2]).norm())
        assert (rank, err) == ((1, 1.) if f == 2 else (4, 0.))
        checks[f"T7_{f}"] = {"rank": rank, "residual": err}
    return checks


def check_delta(device):
    shape = (2, 4, 67, 32)
    q, k = (F.normalize(torch.randn(shape, device=device), dim=-1, eps=1e-6)
            for _ in range(2))
    v = torch.randn(shape, device=device).tanh()
    a = CAP * (torch.randn(shape[:-1], device=device) + 4).sigmoid()
    beta = torch.rand_like(a)
    # Include both an abrupt reset and a complete overwrite.
    a[0, :, 20] = 0.
    beta[1, :, 32] = 1.
    xs = [x.requires_grad_() for x in (q, k, v, a, beta)]
    ref = sequential_gated_delta(*xs, return_state=True)
    probe = tuple(torch.randn_like(t) for t in ref)
    grads = torch.autograd.grad(ref, xs, probe)
    checks = {}
    for size in (16, 32):
        out = chunkwise_gated_delta(*xs, size, return_state=True)
        actual = torch.autograd.grad(out, xs, probe)
        errors = {name: float((x.detach()-y.detach()).abs().max())
                  for name, x, y in zip(("y", "state", "dq", "dk", "dv", "da", "dbeta"),
                                        (*ref, *grads), (*out, *actual))}
        assert all(e < 1e-4 for e in errors.values()), errors
        with torch.no_grad():
            other = [x.clone() for x in xs]
            for z in other:
                z[:, :, 35:] = torch.rand_like(z[:, :, 35:])
            alt = chunkwise_gated_delta(*other, size)
            assert torch.equal(out[0][:, :, :35], alt[:, :, :35])
            # At t itself only q can affect y.
            other[0][:, :, 35] = q[:, :, 35]
            assert torch.equal(out[0][:, :, 35], chunkwise_gated_delta(*other, size)[:, :, 35])
        checks[size] = errors
    with torch.no_grad():
        state = q.new_zeros(2, 4, 32, 32)
        norms = []
        for i in range(shape[2]):
            decayed = a[:, :, i, None, None] * state
            key = k[:, :, i, :, None]
            err = v[:, :, i, :, None] - decayed @ key
            state = decayed + beta[:, :, i, None, None] * err @ key.mT
            norms.append(state.square().sum((-1, -2)))
        peak = float(torch.stack(norms).max())
        bound = shape[-1]/(1-CAP**2)
        assert peak < bound and out[1].square().sum((-1, -2)).max() < bound
        checks.update(max_frobenius_squared=peak, bound=bound)
    return checks


@torch.no_grad()
def check_window(device):
    checks = {}
    for contextual, w in ((True, 16), (False, 24)):
        mix = Mixer(32, 4, 64, w, contextual, 3, False, 16).to(device)
        mix.null_key.normal_()
        n = 43
        x = torch.randn(2, n, 32, device=device)

        def local(inp):
            raw = mix.wk(inp)
            k = mix.key_conv(raw) if contextual else raw
            return mix.window_read(mix.split(mix.wq(inp)), mix.split(k),
                                   mix.split(mix.wv(inp)), raw)

        actual = local(x)
        # Independent oracle, running a fresh depthwise convolution inside
        # every window and rotating with absolute (not rebased) positions.
        q = md.apply_rope(mix.split(mix.wq(x)), mix.cos, mix.sin)
        raw, v = mix.wk(x), mix.split(mix.wv(x))
        truth = []
        for i in range(n):
            begin = max(0, i-w+1)
            ki = raw[:, begin:i+1]
            if contextual:
                ki = mix.key_conv(ki)
            ki = md.apply_rope(mix.split(ki), mix.cos[begin:], mix.sin[begin:])
            keys = torch.cat((mix.null_key[None, :, None].expand(2, -1, -1, -1), ki), 2)
            p = ((q[:, :, i:i+1] @ keys.mT) / math.sqrt(mix.d)).softmax(-1)
            truth.append(p[..., 1:] @ v[:, :, begin:i+1])
        expected = torch.cat(truth, 2)
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-5)
        altered = x.clone()
        altered[:, :12] = 100*torch.randn_like(altered[:, :12])
        delta = float((actual - local(altered))[:, :, 12+w-1:].abs().max())
        assert delta == 0.
        altered = x.clone()
        altered[:, 23:] *= -10
        assert torch.equal(actual[:, :, :23], local(altered)[:, :, :23])
        # With equal logits, null must still take one share of the mass.
        zero = torch.zeros_like(q)
        y = mix.window_read(zero, zero, v, torch.zeros_like(raw))
        torch.testing.assert_close(y[:, :, -1], v[:, :, -w:].sum(2)/(w+1))
        checks[w] = {"outside_window_max": delta, "oracle_max": float((actual-expected).abs().max())}
    return checks


def check_pointer(device):
    ids = torch.tensor([[3, 4, 3, 5, 7, 3, 6, 3, 3]], device=device)
    slots = last_2_successors(ids)
    assert slots.tolist() == [[[-1, -1], [-1, -1], [1, -1], [-1, -1], [-1, -1],
                               [3, 1], [-1, -1], [6, 3], [6, 3]]]
    keep = torch.full(ids.shape, .99, device=device, requires_grad=True)
    weights = erase_weights(keep, slots)
    dk, = torch.autograd.grad(weights[0, 5, 0], keep)
    assert (dk[0, 4:6] > 0).all() and not dk[0, :4].any() and not dk[0, 6:].any()
    with torch.no_grad():
        keep[0, 4] = 1e-12
        w = erase_weights(keep, slots)
        assert w[0, 5].max() < 1.1e-6 and w[0, 7, 0] > .98 and w[0, 7, 1] < 1.1e-6
        model = ChordV61(8, 16, 1, 2, 12, **md.SYNTHETIC).to(device)
        ptr = model.blocks[0].mixer.pointer
        assert float(ptr.read.bias.item()) == -3. and ptr.keep.bias.item() == 4.5
        assert (model.boost == 0).all()
        model.emb.weight.copy_(torch.eye(16, device=device)[:8])
        model.head.weight.zero_()
        model.boost.fill_(1.)
        state = model.states(ids, stop=0)
        x = model.blocks[0].norm1(state.v)
        before = float(model.read(state, 5).abs().max())
        assert before > 1. and ptr(x, slots)[0, 5].norm() > .01
        ptr.keep.weight[0, 7] = -10.
        after = float(model.read(state, 5).abs().max())
        assert after < 5e-6 and ptr(x, slots)[0, 5].norm() < 1e-6
        return {"boost_before": before, "boost_after": after}


def check_rails(model, ids, amp=False):
    """Check random IDs, all coordinate directions, wraparound and split VJPs."""
    with torch.no_grad(), md.autocast_fp16(amp):
        start = model.states(ids, stop=0)
        d = start.u.size(-1)
        basis = torch.eye(d, device=ids.device).view(4, d//4, d)
        extra = model.states(ids[:1, :d//4].expand(4, -1), stop=0)
        uq, vq = quantize(basis), quantize(basis.roll(1, -1))
        vectors = extra._replace(uq=uq, vq=vq, u=dequantize(uq), v=dequantize(vq))
        counts = {}
        for label, initial in (("random", start), ("basis", vectors)):
            final = model.advance(initial)
            rec = model.invert(final.uq, final.vq, initial.slots)
            err = [int((r != s).sum()) for r, s in zip(rec, (initial.uq, initial.vq))]
            assert err == [0, 0], err
            counts[label] = err
        top = torch.tensor(torch.iinfo(torch.int64).max, device=ids.device)
        assert int(top+1) == torch.iinfo(torch.int64).min and (top+1)-1 == top

    named = tuple(model.named_parameters())
    params = tuple(p for _, p in named)
    pnames = ("u", "v", *(name for name, _ in named))

    def vjp(replay, split):
        model.use_lattice_reversible = replay
        with md.autocast_fp16(amp):
            base = model.states(ids, stop=0)
            u = torch.zeros_like(base.u, requires_grad=True)
            v = torch.zeros_like(base.v, requires_grad=True)
            inp = base._replace(u=base.u+u, v=base.v+v)
            mid = model.advance(inp, stop=2) if split else inp
            out = model.advance(mid, start=2 if split else 0)
            logits = model.read(out)
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].reshape(-1))
            if split:
                loss = loss + mid.u.square().mean() + mid.v.square().mean()
            if amp:
                # Match GradScaler's 4096x loss scale so FP16 backward avoids subnormal underflow.
                loss = loss * 4096.
        return logits.detach(), torch.autograd.grad(loss, (u, v, *params))

    peak, worst_name, global_rel = 0., "", 0.
    for split in (False, True):
        logits, ref = vjp(False, split)
        replay, grads = vjp(True, split)
        assert torch.equal(logits, replay)
        diff_sq = sum((a.float() - b.float()).square().sum() for a, b in zip(ref, grads))
        ref_sq = sum(a.float().square().sum() for a in ref).clamp_min(1e-20)
        global_rel = max(global_rel, float((diff_sq / ref_sq).sqrt()))
        # Under FP16 AMP, a single-element zero-mean bias can cancel near zero; floor only relative to overall grad scale.
        floor = 1e-2 * float((ref_sq / sum(a.numel() for a in ref)).sqrt()) if amp else 1e-10
        for name, a, b in zip(pnames, ref, grads):
            rel = float((a-b).abs().max() / max(float(a.abs().max()), floor))
            if rel > peak:
                peak, worst_name = rel, f"{name}(split={split})"
    limit = 1.5e-2 if amp else 1e-4
    assert peak < limit and (not amp or global_rel < 1e-3), f"{worst_name}: peak={peak}, global_rel={global_rel}"
    return {"changed_integers": counts, "grad_max_rel": peak, "global_rel": global_rel, "worst_param": worst_name}


def check_models(device):
    if __package__:
        from . import run_v61_benchmark as run
    else:
        import run_v61_benchmark as run

    ids = torch.randint(16, (3, 37), device=device)
    alt = ids.clone()
    alt[:, 19:] = (alt[:, 19:] + 1) % 16
    checks = {}
    # When executing this file as a script, use the runner's imported class
    # identities for the state type check in compose and bridge.
    for cls in run.chord.VARIANTS:
        model = cls(160, 128, 4, 4, 384, **md.SYNTHETIC).to(device)
        for b in model.blocks:
            mix = b.mixer
            assert mix.window == 16 and mix.key_conv.groups == 128
            assert (mix.sin[:, 4:] == 0).all()
            for q, k in zip(mix.wq.parameters(), mix.wk.parameters()):
                assert torch.equal(q, k) and q is not k
        info = {"parameters": md.count_params(model)}
        with torch.no_grad():
            logits = model(ids)
            assert torch.equal(logits[:, :19], model(alt)[:, :19])
            mid = model.states(ids, stop=2)
            resumed = model.advance(mid, start=2)
            assert torch.equal(logits, model.read(resumed))
            torch.testing.assert_close(logits[:, (5, 7, 18)], model(ids, (5, 7, 18)),
                                       rtol=1e-5, atol=1e-5)
            rows = torch.tensor([0, 3, 8], device=device)
            torch.testing.assert_close(logits[torch.arange(3, device=device), rows],
                                       model(ids, rows), rtol=1e-5, atol=1e-5)
            examples = [run.t.t2(s, gap=96) for s in (101, 103)]
            forks = list(map(run.t.t2_fork, examples))
            pair, _, _ = run.tensor_batch(examples + forks, device)
            split = model.states(pair, stop=2)
            base, donor = split.batch(slice(2)), split.batch(slice(2, None))
            index = (slice(None), slice(-2, None))
            patched = base.patch(donor, index)
            assert patched.ids is base.ids and patched.slots is base.slots
            for x, y, z in zip(patched[:4], base[:4], donor[:4]):
                assert torch.equal(x[index], z[index]) and torch.equal(x[:, :-2], y[:, :-2])
            if model.pointer:
                assert not torch.equal(base.slots, donor.slots)
                assert torch.equal(base.slots[:, -1], donor.slots[:, -1])
                assert torch.equal(base.slots, last_2_successors(base.ids))
            metrics = run.bridge(model, examples, device)
            assert len(metrics["bridge_layer2"]) == 6
            labels = torch.tensor(list(map(run.t.t2_intermediate, examples)), device=device)
            scores, aux = run.compose(model, base.ids, labels, "contrastive")
            assert aux.isfinite()
            torch.testing.assert_close(scores, model(base.ids, -1), rtol=0., atol=0.)
        info["fp32"] = check_rails(model, ids)
        if device.type == "cuda":
            info["amp"] = check_rails(model, ids, amp=True)
        checks[cls.__name__] = info
    # Exercise the prose path, including full RoPE, tied weights, and
    # repeated rows for multi-token continuation scoring.
    prose = run.chord.ChordV61(4096, 256, 6, 4, 1024).to(device)
    assert prose.head.weight is prose.emb.weight and 6*(prose.window-1) == 138
    with torch.no_grad():
        seq = ids[0].tolist()
        score = run.continuation_scores(prose, [(seq, len(seq)-3)], device)
        expected = -F.cross_entropy(prose(ids[:1, :-1])[0, -3:].float(), ids[0, -3:], reduction="sum")
        torch.testing.assert_close(score[0].float(), expected.cpu(), rtol=1e-5, atol=1e-5)
    checks["prose_parameters"] = md.count_params(prose)
    return checks


def benchmark_delta(device):
    """Measure both paths at the same shape. No timing assumptions in the tests."""
    import statistics
    import time

    shape = (2, 4, 512, 32)
    q, k = (F.normalize(torch.randn(shape, device=device), dim=-1) for _ in range(2))
    v = torch.randn(shape, device=device).tanh()
    a = torch.full(shape[:-1], .98, device=device)
    beta = torch.rand_like(a)
    xs = [x.requires_grad_() for x in (q, k, v, a, beta)]
    dy = torch.randn_like(v)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def trial(fn, backward):
        start = clock()
        with torch.set_grad_enabled(backward):
            y = fn(*xs)
            if backward:
                torch.autograd.grad(y, xs, dy)
        return (clock()-start)*1000

    stats = {"BHTD": shape, "chunk_size": 16, "trials": 5}
    for mode, backward in (("forward", False), ("forward_backward", True)):
        timings = {}
        for name, fn in (("sequential", sequential_gated_delta), ("wy", chunkwise_gated_delta)):
            trial(fn, backward)
            timings[name+"_ms"] = statistics.median(trial(fn, backward) for _ in range(5))
        timings["speedup"] = timings["sequential_ms"] / timings["wy_ms"]
        stats[mode] = timings
    return stats


def self_test(timing=False):
    torch.manual_seed(4099)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    results = {"device": str(device), "clos": check_clos(device), "delta": check_delta(device),
               "window": check_window(device), "pointer": check_pointer(device),
               "models": check_models(device)}
    if timing:
        results["delta_timing"] = benchmark_delta(device)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--benchmark-delta", action="store_true")
    self_test(parser.parse_args().benchmark_delta)
