# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.3: Lean 4 certified architecture (11 modules, 249 theorems, trustLevel=0).

Implements every Lean-verified invariant and Astra 6.3 audit fix over v6.2:
  1. Certified Householder cap BETA_MAX = 1.5 (Chord.safe_beta_cap_multiplier,
     Chord.resonance_witnesses_and_safe_cap: energy mult <= 3, Z* < 3, no beta->2 pole).
  2. Exact 1:1 Delta-to-Window output gate bias calibration (Chord.delta_gate_calibration)
     + distinct per-head RMSNorm gains [H, d_h].
  3. Sub-quadratic factored Delta gate projection d -> r -> 2*H when r*(d_h+2) < 2*d
     (Chord.factored_delta_gate_beats_dense).
  4. Configurable residual scale alpha (default 1.0 per Astra Section 6,
     Chord.attenuation_L6_exact) + optional zero-init direct cross-rail shear
     u' = u + Q(alpha*F(v) + lambda_f*v), v' = v + Q(alpha*G(u') + lambda_g*u')
     (Chord.crossRail_bitvec64_exact_bijection) + optional ResFormer V0 value residual
     (Chord.bitvec64_anchored_exact_bijection).
  5. Exact k-factor decoupled weight-decay formula (Chord.exact_k_factor_weight_decay)
     with pure --no-mup ablation (preserving identical 1D no-decay groups).
  6. Guarded 20-bit radix-sort last_2_successors (n < 2^20, Chord.packKey_injective).
  7. NaN-proof check_rails() self-test, requires_grad filtering in _LatticeReversible
     backward (frozen-param safe), and adversarial beta=1.5 resonance test.
"""
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import models_chord_v61 as v61, models_chord_v62 as v62, models_dense as md
else:
    import models_chord_v61 as v61
    import models_chord_v62 as v62
    import models_dense as md


CAP = 0.9995
BETA_MAX = 1.5
LATTICE_SCALE = float(1 << 30)
PACK_BITS = 20
ChordState = v61.ChordState


class PerHeadRMSNorm(nn.Module):
    """Distinct learned gain per head [H, d_h] (avoids sharing one gain across heads)."""
    def __init__(self, heads, head_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(heads, head_dim))

    def forward(self, x):
        # x: [B, H, N, d_h]
        xf = x.float()
        rms = xf.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms * self.weight[None, :, None, :].float()).to(x.dtype)


class FactoredDeltaGates(nn.Module):
    """Sub-quadratic Delta (a, beta) gate projection (Chord.factored_delta_gate_beats_dense).

    Uses low-rank d -> r -> 2*H whenever r*(d_h + 2) < 2*d so fixed-head-width scaling
    stays strictly sub-quadratic O(d*r) instead of Theta(d^2).
    """
    def __init__(self, dim, heads):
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
            # BETA_MAX * sigmoid(-0.6) = 1.5 * 0.3543 = 0.5315 (clean neutral startup)
            self.bias_param[heads:].fill_(-0.6)

    def forward(self, x):
        h = F.silu(self.down(x)) if self.down is not None else x
        return self.up(h)


class CalibratedDeltaGate(nn.Module):
    """O(d*r) low-rank channel-wise output gate calibrated 1:1 to Window RMS.

    By Chord.delta_gate_calibration: bias = log(sigma / (1 - sigma)) gives
    sigmoid(bias) = sigma exactly.
    """
    def __init__(self, dim, rank=16, target_sigma=0.065):
        super().__init__()
        assert 0.0 < target_sigma < 1.0
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        bias_init = math.log(target_sigma / (1.0 - target_sigma))
        with torch.no_grad():
            nn.init.normal_(self.down.weight, std=dim ** -0.5)
            nn.init.zeros_(self.up.weight)
            nn.init.constant_(self.up.bias, bias_init)

    def forward(self, x):
        return self.up(F.silu(self.down(x))).sigmoid()


def last_2_successors_guarded(ids):
    """Guarded zero-sync GPU radix-sort last-2-successor plan (Chord.packKey_injective)."""
    if ids.size(1) >= (1 << PACK_BITS):
        raise ValueError(f"Sequence length {ids.size(1)} exceeds 20-bit key packing limit {1 << PACK_BITS}")
    return v62.last_2_successors(ids)


def chunkwise_gated_delta_v63(q, k, v, a, beta, chunk_size=32, solver="doubling", *, return_state=False):
    """Batched WY solve supporting selectable exact block-doubling or solve_triangular."""
    if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
        raise ValueError(f"chunk_size must be a positive power of two, got {chunk_size}")
    if solver == "doubling":
        return v62.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=chunk_size, return_state=return_state)
    if solver == "triangular":
        return v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=chunk_size, return_state=return_state)
    raise ValueError(f"Unknown delta solver: {solver}")


class MixerV63(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer,
                 chunk_size, delta_solver="doubling", target_sigma=0.065, value_residual=False):
        super().__init__()
        if dim % (2 * heads) or window <= 0:
            raise ValueError("Need positive window and even head width")
        self.heads, self.d, self.window = heads, dim // heads, window
        self.chunk_size, self.delta_solver = chunk_size, delta_solver
        self.proj_mode = proj_mode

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
        self.delta_q_conv = None if contextual else v62.CausalShortConv(dim, 4)
        self.delta_k_conv = None if contextual else v62.CausalShortConv(dim, 4)
        self.delta_v_conv = None if contextual else v62.CausalShortConv(dim, 4)
        self.null_key = nn.Parameter(torch.zeros(heads, self.d))
        freq = 10000.0 ** (-torch.arange(0, self.d, 2, dtype=torch.float64) / self.d)
        if contextual:
            freq[max(1, self.d // 8):] = 0.0
        angles = torch.outer(torch.arange(length, dtype=torch.float64), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.delta_gates = FactoredDeltaGates(dim, heads)
        self.delta_norm = PerHeadRMSNorm(heads, self.d)
        self.delta_gate = CalibratedDeltaGate(dim, rank=max(16, 4 * heads), target_sigma=target_sigma)
        self.pointer = v62.CopyPointer(dim) if pointer else None
        # Optional ResFormer V0 value residual mixing logit (init -> sigmoid(-4) = 0.018)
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
            # Certified resonance-free Householder cap BETA_MAX = 1.5 (Chord.safe_beta_cap_multiplier)
            beta = BETA_MAX * beta_raw.sigmoid()
        delta = chunkwise_gated_delta_v63(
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


class BlockV63(nn.Module):
    def __init__(self, dim, heads, length, window, contextual, proj_mode, pointer,
                 chunk_size, hidden, delta_solver="doubling", target_sigma=0.065,
                 cross_rail=False, value_residual=False):
        super().__init__()
        self.norm1 = md.RMSNorm(dim)
        self.mixer = MixerV63(dim, heads, length, window, contextual, proj_mode, pointer,
                              chunk_size, delta_solver=delta_solver,
                              target_sigma=target_sigma, value_residual=value_residual)
        self.norm2 = md.RMSNorm(dim)
        self.ffn = v62.StructuredSwiGLUV62(dim, hidden, proj_mode)
        # Optional zero-init direct cross-rail shear (Chord.crossRail_bitvec64_exact_bijection)
        self.lambda_f = nn.Parameter(torch.zeros(dim)) if cross_rail else None
        self.lambda_g = nn.Parameter(torch.zeros(dim)) if cross_rail else None

    def f_branch_params(self):
        ps = list(self.norm1.parameters()) + list(self.mixer.parameters())
        if self.lambda_f is not None:
            ps.append(self.lambda_f)
        return [p for p in ps if p.requires_grad]

    def g_branch_params(self):
        ps = list(self.norm2.parameters()) + list(self.ffn.parameters())
        if self.lambda_g is not None:
            ps.append(self.lambda_g)
        return [p for p in ps if p.requires_grad]

    def f(self, v, slots, alpha, v0=None):
        out = alpha * self.mixer(self.norm1(v), slots, v0=v0).float()
        if self.lambda_f is not None:
            out = out + self.lambda_f.float() * v.float()
        return out

    def g(self, u, alpha):
        out = alpha * self.ffn(self.norm2(u)).float()
        if self.lambda_g is not None:
            out = out + self.lambda_g.float() * u.float()
        return out


class _LatticeReversibleV63(torch.autograd.Function):
    """Exact int64 modular-lattice replay supporting frozen params, cross-rail shear, & V0 anchor."""
    @staticmethod
    def forward(ctx, u, v, uq, vq, slots, v0, blocks, alpha, *params):
        ctx.blocks, ctx.alpha = blocks, alpha
        ctx.amp = torch.is_autocast_enabled()
        ctx.has_v0 = v0 is not None
        v0_det = None if v0 is None else v0.detach()
        for block in blocks:
            uq = uq + v62.quantize(block.f(v62.dequantize(vq), slots, alpha, v0=v0_det))
            vq = vq + v62.quantize(block.g(v62.dequantize(uq), alpha))
        if v0 is not None:
            ctx.save_for_backward(uq, vq, slots, v0_det, *params)
            ctx.mark_non_differentiable(uq, vq)
        else:
            ctx.save_for_backward(uq, vq, slots, *params)
            ctx.mark_non_differentiable(uq, vq)
        ctx.set_materialize_grads(False)
        return v62.dequantize(uq), v62.dequantize(vq), uq, vq

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        if ctx.has_v0:
            uq, vq, slots, v0_saved, *params = ctx.saved_tensors
            dv0 = torch.zeros_like(v0_saved, dtype=torch.float32)
        else:
            uq, vq, slots, *params = ctx.saved_tensors
            v0_saved, dv0 = None, None
        grads = {}
        if du is None:
            du = torch.zeros_like(uq, dtype=torch.float32)
        if dv is None:
            dv = torch.zeros_like(vq, dtype=torch.float32)
        with torch.enable_grad(), md.autocast_fp16(ctx.amp):
            for block in reversed(ctx.blocks):
                u_in = v62.dequantize(uq).detach().requires_grad_(True)
                dg = block.g(u_in, ctx.alpha)
                vq = vq - v62.quantize(dg.detach())
                g_params = block.g_branch_params()
                got = torch.autograd.grad(dg, (u_in, *g_params), dv, allow_unused=True)
                if got[0] is not None:
                    du = du + got[0]
                for p, g in zip(g_params, got[1:]):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

                v_in = v62.dequantize(vq).detach().requires_grad_(True)
                f_params = block.f_branch_params()
                if ctx.has_v0:
                    v0_in = v0_saved.detach().requires_grad_(True)
                    df = block.f(v_in, slots, ctx.alpha, v0=v0_in)
                    uq = uq - v62.quantize(df.detach())
                    got = torch.autograd.grad(df, (v_in, v0_in, *f_params), du, allow_unused=True)
                    if got[0] is not None:
                        dv = dv + got[0]
                    if got[1] is not None:
                        dv0 = dv0 + got[1]
                    p_grads = got[2:]
                else:
                    df = block.f(v_in, slots, ctx.alpha, v0=None)
                    uq = uq - v62.quantize(df.detach())
                    got = torch.autograd.grad(df, (v_in, *f_params), du, allow_unused=True)
                    if got[0] is not None:
                        dv = dv + got[0]
                    p_grads = got[1:]
                for p, g in zip(f_params, p_grads):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g
        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (du, dv, None, None, None, dv0_out, None, None, *(grads.get(p) for p in params))


class ChordV63(nn.Module):
    proj_mode = "clos3"
    pointer = True
    default_cross_rail = False
    default_value_residual = False

    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True,
                 contextual_keys=False, scaled_init=False, window=None, chunk_size=32,
                 hidden_dim=None, use_lattice_reversible=True, copy_boost=True,
                 alpha=1.0, cross_rail=None, value_residual=None, delta_solver="doubling"):
        super().__init__()
        if max_len >= (1 << PACK_BITS):
            raise ValueError(f"max_len {max_len} exceeds 20-bit key packing limit")
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}")
        self.alpha = float(alpha)
        self.use_lattice_reversible = use_lattice_reversible
        self.cross_rail = self.default_cross_rail if cross_rail is None else bool(cross_rail)
        self.value_residual = self.default_value_residual if value_residual is None else bool(value_residual)
        self.window = (16 if contextual_keys else 24) if window is None else window
        # Exact 1:1 Delta-to-Window amplitude calibration (Chord.delta_gate_calibration)
        target_sigma = 0.25 if scaled_init else 0.065
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            BlockV63(dim, n_heads, max_len, self.window, contextual_keys, self.proj_mode,
                     self.pointer, chunk_size, hidden_dim or 3 * dim,
                     delta_solver=delta_solver, target_sigma=target_sigma,
                     cross_rail=self.cross_rail, value_residual=self.value_residual)
            for _ in range(depth))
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
                elif (scaled_init or contextual_keys) and isinstance(mix.wqkv, v62.HMonLowRankLinear):
                    mix.wqkv.mon.b1.data[1].copy_(mix.wqkv.mon.b1.data[0])
                    mix.wqkv.mon.b2.data[1].copy_(mix.wqkv.mon.b2.data[0])
                    mix.wqkv.u.weight.data[dim:2 * dim].copy_(mix.wqkv.u.weight.data[:dim])

    def optimizer_param_groups(self, base_lr, base_wd, use_mup=True):
        """Exact k-factor decoupled weight-decay matching (Chord.exact_k_factor_weight_decay).

        Keeps 1D/bias/norm parameters strictly weight_decay=0.0 in BOTH use_mup=True and
        use_mup=False modes so --no-mup is a pure LR/WD-scaling ablation.
        """
        if not use_mup:
            decay = [p for p in self.parameters() if p.requires_grad and p.ndim >= 2]
            no_decay = [p for p in self.parameters() if p.requires_grad and p.ndim < 2]
            return [
                {"params": decay, "lr": base_lr, "weight_decay": base_wd, "lr_mult": 1.0},
                {"params": no_decay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
            ]

        def exact_wd(k, lr_mult):
            if base_wd == 0.0 or base_lr == 0.0:
                return 0.0
            # Exact Lean theorem: (1 - (base_lr * lr_mult) * wd_leg)^k == 1 - base_lr * base_wd
            return (1.0 - (1.0 - base_lr * base_wd) ** (1.0 / k)) / (base_lr * lr_mult)

        special_ids = set()
        buckets = {}
        for mod in self.modules():
            if isinstance(mod, v62.ClosMonarchLinear):
                lr_mult = round(mod.mu_p_lr_mult(), 4)
                wd_leg = round(exact_wd(mod.factors, lr_mult), 8)
                for p in mod.parameters():
                    if p.requires_grad:
                        special_ids.add(id(p))
                        buckets.setdefault((lr_mult, wd_leg), []).append(p)
            elif isinstance(mod, v62.HMonLowRankLinear):
                wd_leg = round(exact_wd(2, 1.0), 8)
                for p in (mod.u.weight, mod.v.weight):
                    if p.requires_grad:
                        special_ids.add(id(p))
                        buckets.setdefault((1.0, wd_leg), []).append(p)
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in special_ids:
                continue
            (decay if p.ndim >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "lr": base_lr, "weight_decay": base_wd, "lr_mult": 1.0},
            {"params": no_decay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        for (lr_mult, wd_leg), params in sorted(buckets.items()):
            groups.append({
                "params": params,
                "lr": base_lr * lr_mult,
                "weight_decay": wd_leg,
                "lr_mult": lr_mult,
            })
        return groups

    def qkvo_parameters(self):
        return sum(md.count_params(b.mixer.wqkv) + md.count_params(b.mixer.wo) for b in self.blocks)

    def _compute_v0(self, ids):
        if not self.value_residual:
            return None
        emb = self.emb(ids)
        x0 = self.blocks[0].norm1(v62._STE.apply(v62.quantize(emb), emb, None))
        _, _, v0 = self.blocks[0].mixer.wqkv(x0).chunk(3, dim=-1)
        return v0

    def states(self, ids, stop=None):
        x = self.emb(ids)
        q = v62.quantize(x)
        rail = v62._STE.apply(q, x, None)
        slots = last_2_successors_guarded(ids) if self.pointer else None
        return self.advance(ChordState(rail, rail.clone(), q, q.clone(), ids, slots), stop=stop)

    def advance(self, state, start=0, stop=None):
        blocks = self.blocks if start == 0 and stop is None else self.blocks[start:stop]
        u, v, uq, vq, ids, slots = state
        v0 = self._compute_v0(ids) if (self.value_residual and blocks) else None
        if self.use_lattice_reversible and torch.is_grad_enabled() and blocks:
            bparams = [p for b in blocks for p in b.parameters() if p.requires_grad]
            u, v, uq, vq = _LatticeReversibleV63.apply(
                u, v, uq, vq, slots, v0, blocks, self.alpha, *bparams)
        else:
            for block in blocks:
                df = block.f(v, slots, self.alpha, v0=v0)
                uq = uq + v62.quantize(df)
                u = v62._STE.apply(uq, u, df)
                dg = block.g(u, self.alpha)
                vq = vq + v62.quantize(dg)
                v = v62._STE.apply(vq, v, dg)
        return ChordState(u, v, uq, vq, ids, slots)

    @torch.no_grad()
    def invert(self, uq, vq, ids=None, slots=None, start=0, stop=None):
        v0 = self._compute_v0(ids) if (self.value_residual and ids is not None) else None
        for block in reversed(self.blocks[start:stop]):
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


class ChordV63_CrossRail(ChordV63):
    default_cross_rail = True


class ChordV63_ResV0(ChordV63):
    default_cross_rail = True
    default_value_residual = True


class ChordV63_HMonLR(ChordV63):
    proj_mode = "hmon_lr"


VARIANTS = (ChordV63, ChordV63_CrossRail, ChordV63_ResV0, ChordV63_HMonLR)


# ---------------- NaN-proof, frozen-param, and resonance self-tests ----------------

def check_rails_v63(model, ids, amp=False, freeze_one=False):
    results = {}
    for kind, x in (("random", model.emb(ids)), ("basis", torch.zeros_like(model.emb(ids)))):
        if kind == "basis":
            x[:, 0, 0] = 1.0
        q0 = v62.quantize(x)
        slots = last_2_successors_guarded(ids) if model.pointer else None
        st = ChordState(v62.dequantize(q0), v62.dequantize(q0), q0.clone(), q0.clone(), ids, slots)
        with torch.no_grad(), md.autocast_fp16(amp):
            end = model.advance(st)
            u_rec, v_rec = model.invert(end.uq, end.vq, ids=ids, slots=slots)
        changed = [int((u_rec != q0).sum()), int((v_rec != q0).sum())]
        assert changed == [0, 0], (kind, amp, changed)
        results[kind] = changed

    frozen = None
    if freeze_one:
        frozen = model.blocks[0].norm1.weight
        frozen.requires_grad_(False)
    try:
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
            out = {}
            for n, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"Missing grad for {n}"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad for {n}"
                    out[n] = p.grad.detach().float().clone()
            return out

        worst_rel, worst_global, worst_name = 0.0, 0.0, ""
        for split in (False, True):
            g_ref, g_rev = grads(False, split), grads(True, split)
            assert set(g_ref) == set(g_rev)
            num, den = 0.0, 0.0
            for name, a_ in g_ref.items():
                b_ = g_rev[name]
                d_ = float((a_ - b_).norm())
                n_ = float(a_.norm())
                assert math.isfinite(d_) and math.isfinite(n_), f"NaN norm on {name}"
                num += d_ * d_
                den += n_ * n_
                rel = d_ / max(n_, 1e-6)
                assert math.isfinite(rel), f"NaN rel on {name}"
                if rel > worst_rel:
                    worst_rel, worst_name = rel, f"{name}(split={split})"
            gl = math.sqrt(num / max(den, 1e-12))
            assert math.isfinite(gl), "NaN global_rel"
            worst_global = max(worst_global, gl)
        limit = 3e-2 if amp else 2e-4
        assert worst_rel < limit, f"{worst_name}: {worst_rel} >= {limit}"
        assert worst_global < (5e-3 if amp else 1e-5), worst_global
        return {"changed_integers": results, "grad_max_rel": worst_rel,
                "global_rel": worst_global, "worst_param": worst_name}
    finally:
        if frozen is not None:
            frozen.requires_grad_(True)


def check_adversarial_resonance_cap(device):
    """Verify Astra Finding A: repeated key + alternating values at BETA_MAX=1.5 stays bounded."""
    b, h, n, d = 1, 1, 512, 64
    k = torch.zeros((b, h, n, d), device=device)
    k[..., 0] = 1.0  # repeated unit key
    q = k.clone()
    signs = torch.where((torch.arange(n, device=device) % 2) == 0, 1.0, -1.0)
    v = v62._soft_ball(signs[None, None, :, None].expand(b, h, n, d).clone())
    a = torch.full((b, h, n), CAP, device=device)
    beta = torch.full((b, h, n), BETA_MAX, device=device)
    y, s = chunkwise_gated_delta_v63(q, k, v, a, beta, chunk_size=32, solver="doubling", return_state=True)
    y_ref, s_ref = v62.sequential_gated_delta(q, k, v, a, beta, return_state=True)
    frob_sq = float((s * s).sum())
    lean_bound = 3.0 * d / (1.0 - CAP * CAP)
    peak_read = float(y.abs().max())
    err_y = float((y - y_ref).abs().max())
    assert frob_sq <= lean_bound and peak_read < 3.0 and err_y < 1e-4, (frob_sq, lean_bound, peak_read, err_y)
    return {"frob_sq": frob_sq, "lean_bound": lean_bound, "peak_read": peak_read, "doubling_err": err_y}


def self_test():
    torch.manual_seed(4099)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    report = {
        "device": str(device),
        "adversarial_resonance_beta1_5": check_adversarial_resonance_cap(device),
        "radix_successors": v62.check_radix_successors(device),
        "models": {},
    }
    ids = torch.randint(0, 160, (2, 48), device=device)
    for cls in VARIANTS:
        torch.manual_seed(4099)
        m = cls(160, 128, 4, 4, 96, **md.SYNTHETIC).to(device)
        info = {
            "synth_params": md.count_params(m),
            "fp32": check_rails_v63(m, ids, amp=False, freeze_one=False),
            "fp32_frozen_param": check_rails_v63(m, ids, amp=False, freeze_one=True),
        }
        if device.type == "cuda":
            info["amp"] = check_rails_v63(m, ids, amp=True, freeze_one=False)
        mp = cls(4096, 256, 6, 4, 1024).to(device)
        info["prose_256_params"] = md.count_params(mp)
        info["prose_256_qkvo_comp"] = round(4 * 256 * 256 * 6 / mp.qkvo_parameters(), 2)
        report["models"][cls.__name__] = info
    # Verify prose Window vs Delta initial RMS calibration (1:1 target!)
    mp = ChordV63(4096, 256, 6, 4, 1024).to(device).eval()
    with torch.no_grad():
        ids_p = torch.randint(0, 4096, (2, 512), device=device)
        x = mp.blocks[0].norm1(mp.emb(ids_p))
        mix = mp.blocks[0].mixer
        qr, kr, vr = mix.wqkv(x).chunk(3, dim=-1)
        win = mix.window_read(mix.split(qr), mix.split(kr), mix.split(vr), kr)
        qd, kd, vd = mix.split(mix.delta_q_conv(qr)), mix.split(mix.delta_k_conv(kr)), mix.split(mix.delta_v_conv(vr))
        ar, br = mix.delta_gates(x.float()).transpose(1, 2).chunk(2, dim=1)
        dlt = chunkwise_gated_delta_v63(F.normalize(qd.float(), dim=-1), F.normalize(kd.float(), dim=-1),
                                        v62._soft_ball(vd.float()), CAP * ar.sigmoid(), BETA_MAX * br.sigmoid(), 32)
        dlt_g = mix.delta_gate(x.float()) * mix.delta_norm(dlt).transpose(1, 2).reshape_as(x)
        report["prose_layer0_rms"] = {
            "window_rms": float(win.float().pow(2).mean().sqrt()),
            "delta_gated_rms": float(dlt_g.float().pow(2).mean().sqrt()),
        }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    if p.parse_args().self_test:
        self_test()
