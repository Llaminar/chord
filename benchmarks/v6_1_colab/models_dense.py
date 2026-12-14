"""Matched dense controls. Run directly with --self-test on the target device."""
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


def autocast_fp16(enabled):
    # torch.autocast is also available before torch.amp.GradScaler.
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)


def make_scaler(enabled):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled, init_scale=4096.)
    return torch.cuda.amp.GradScaler(enabled=enabled, init_scale=4096.)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
                * self.weight).to(x.dtype)


def apply_rope(x, cos, sin):
    """Rotate adjacent coordinate pairs of [batch, heads, time, width]."""
    n = x.size(-2)
    c, s = cos[:n].to(x.dtype), sin[:n].to(x.dtype)  # [time, width/2]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c - b*s, a*s + b*c), dim=-1).flatten(-2)


class CausalMultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads, max_len):
        super().__init__()
        if dim % (2*n_heads):
            raise ValueError("Each head must have even width for RoPE")
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.null_key = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        freq = 10000. ** (-torch.arange(0, self.head_dim, 2, dtype=torch.float64)
                          / self.head_dim)
        theta = torch.outer(torch.arange(max_len, dtype=torch.float64), freq)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)
        # Column 0 is null. At time t, real keys occupy columns 1 through t+1.
        future = torch.ones(max_len, max_len+1, dtype=torch.bool).triu(2)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        b, n, d = x.shape
        if n > self.cos.size(0):
            raise ValueError(f"Sequence length {n} exceeds RoPE table")

        def project(layer):
            return layer(x).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(project(self.wq), self.cos, self.sin)
        k = apply_rope(project(self.wk), self.cos, self.sin)
        v = project(self.wv)
        # Casting operands alone is insufficient under autocast for matmul.
        with autocast_fp16(False):
            qf = q.float()
            scores = qf @ k.float().transpose(-2, -1)
            null = qf @ self.null_key.float()[None, :, :, None]
            logits = torch.cat((null, scores), dim=-1).mul_(self.scale)
            logits.masked_fill_(self.future[:n, :n+1], -math.inf)
            weights = logits.softmax(dim=-1).to(v.dtype)
        values = torch.cat((torch.zeros_like(v[:, :, :1]), v), dim=-2)
        out = (weights @ values).transpose(1, 2).contiguous().view(b, n, d)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(dim, hidden_dim, bias=False)
        self.up = nn.Linear(dim, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, dim, n_heads, max_len):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalMultiHeadAttention(dim, n_heads, max_len)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, 32 * math.ceil(8 * dim / 96))

    def f(self, x):
        return self.attn(self.norm1(x))

    def g(self, x):
        return self.ffn(self.norm2(x))

    def shear(self, u, v, alpha):
        u = u + alpha * self.f(v).float()
        v = v + alpha * self.g(u).float()
        return u, v


class _Reversible(torch.autograd.Function):
    """Save only final rails and parameter references. Replay one shear per VJP."""
    @staticmethod
    def forward(ctx, u, v, blocks, alpha, *params):
        ctx.blocks, ctx.alpha = blocks, alpha
        ctx.amp = torch.is_autocast_enabled()
        for block in blocks:
            u, v = block.shear(u, v, alpha)
        ctx.save_for_backward(u, v, *params)
        return u, v

    @staticmethod
    def backward(ctx, du, dv):
        u, v, *params = ctx.saved_tensors
        grads = {}

        def replay(fn, norm, op, rail, cotangent):
            active = [p for mod in (norm, op) for p in mod.parameters() if p.requires_grad]
            with torch.enable_grad(), autocast_fp16(ctx.amp):
                x = rail.detach().requires_grad_()
                increment = ctx.alpha * fn(x).float()
            dx, *dp = torch.autograd.grad(increment, (x, *active), cotangent)
            grads.update(zip(active, dp))
            return increment.detach(), dx

        # v' = v + αG(u'), u' = u + αF(v). Use the UPDATED du for F.
        with torch.no_grad():
            for block in reversed(ctx.blocks):
                g, from_g = replay(block.g, block.norm2, block.ffn, u, dv)
                v = v - g
                du = du + from_g
                f, from_f = replay(block.f, block.norm1, block.attn, v, du)
                u = u - f
                dv = dv + from_f
        return (du, dv, None, None, *(grads.get(p) for p in params))


class _Dense(nn.Module):
    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, n_heads, max_len) for _ in range(depth))
        self.norm_f = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_embeddings:
            self.head.weight = self.emb.weight
        for name, p in self.named_parameters():
            if p.ndim == 2 and not name.endswith("null_key"):
                nn.init.normal_(p, std=0.02)

    def read(self, state, positions=None):
        x = state[0] if len(state) == 1 else (state[0] + state[1]) * 0.5
        # Project only selected queries for classification and continuation scoring.
        if isinstance(positions, (int, tuple, list)):
            x = x[:, positions]
        elif positions is not None:
            x = x[torch.arange(x.size(0), device=x.device), positions]
        return self.head(self.norm_f(x))

    def forward(self, ids, positions=None):
        return self.read(self.states(ids), positions)


class StdDense(_Dense):
    def advance(self, state, start=0, stop=None):
        x, = state
        for i in range(start, len(self.blocks) if stop is None else stop):
            block = self.blocks[i]
            x = x + block.f(x)
            x = x + block.g(x)
        return (x,)

    def states(self, ids, stop=None):
        return self.advance((self.emb(ids),), stop=stop)


class RevDense(_Dense):
    def __init__(self, vocab, dim, depth, n_heads, max_len, tie_embeddings=True,
                 alpha=None, use_reversible_backward=False):
        super().__init__(vocab, dim, depth, n_heads, max_len, tie_embeddings)
        self.alpha = 1 / math.sqrt(depth) if alpha is None else alpha
        self.use_reversible_backward = use_reversible_backward

    def advance(self, state, start=0, stop=None):
        u, v = state
        for i in range(start, len(self.blocks) if stop is None else stop):
            u, v = self.blocks[i].shear(u, v, self.alpha)
        return u, v

    def states(self, ids, stop=None):
        u = self.emb(ids)
        v = u.clone()
        if self.use_reversible_backward and torch.is_grad_enabled() and stop is None:
            return _Reversible.apply(u, v, self.blocks, self.alpha, *self.blocks.parameters())
        return self.advance((u, v), stop=stop)

    @torch.no_grad()
    def invert(self, u, v):
        for block in reversed(self.blocks):
            v = v - self.alpha * block.g(u).float()
            u = u - self.alpha * block.f(v).float()
        return u, v


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def verify_reversibility(model, ids):
    """Compare the two input rails and all parameter VJPs in FP32."""
    previous = model.use_reversible_backward
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def gradients(reversible):
        model.use_reversible_backward = reversible
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].reshape(-1))
        return torch.autograd.grad(loss, params)

    try:
        with torch.enable_grad(), autocast_fp16(False):
            with torch.no_grad():
                x0 = model.emb(ids)
                u, v = model.invert(*model.states(ids))
                errors = torch.stack([(r - x0).abs().max() for r in (u, v)])
            ref, replay = gradients(False), gradients(True)
            # Relative infinity norm per tensor avoids division by tiny coordinates.
            rel = torch.stack([(a-b).abs().max() / a.abs().max().clamp_min(1e-10)
                               for a, b in zip(ref, replay)])
            vals = torch.cat((errors, rel.max().view(1))).tolist()
        result = dict(zip(("u_max_abs", "v_max_abs", "grad_max_rel"), vals))
        if not (max(vals[:2]) < 1e-5 and vals[2] < 1e-3 and all(map(math.isfinite, vals))):
            raise AssertionError(result)
        return result
    finally:
        model.use_reversible_backward = previous


@torch.no_grad()
def check_attention(device):
    # Equal logits give mass 1/(t+2) to every key, including the zero null.
    layer = CausalMultiHeadAttention(8, 2, 5).to(device)
    layer.wq.weight.zero_()
    layer.wk.weight.zero_()
    layer.wv.weight.copy_(torch.eye(8, device=device))
    layer.wo.weight.copy_(torch.eye(8, device=device))
    x = torch.arange(80, dtype=torch.float32, device=device).view(2, 5, 8)
    truth = x.cumsum(1) / torch.arange(2, 7, device=device)[None, :, None]
    torch.testing.assert_close(layer(x), truth)
    rotary = apply_rope(x.view(2, 5, 2, 4).transpose(1, 2), layer.cos, layer.sin)
    torch.testing.assert_close(rotary[:, :, 0].reshape(2, 8), x[:, 0])
    torch.testing.assert_close(rotary.square().sum((1, 3)), x.square().sum(-1))


def self_test():
    torch.manual_seed(4099)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
    ids = torch.randint(160, (3, 31), device=device)
    args = (160, 128, 4, 4, 384)
    std = StdDense(*args).to(device)
    rev = RevDense(*args, use_reversible_backward=True).to(device)
    assert count_params(std) == count_params(rev)
    prose_params = count_params(StdDense(4096, 256, 6, 4, 1024))
    assert prose_params == count_params(RevDense(4096, 256, 6, 4, 1024))
    check_attention(device)
    checks = {"device": str(device), "parameters": count_params(std),
              "prose_parameters": prose_params,
              "reversibility": verify_reversibility(rev, ids)}
    for model in (std, rev):
        with torch.no_grad():
            altered = ids.clone()
            altered[:, 13:] = (altered[:, 13:] + 1) % 160
            logits = model(ids)
            torch.testing.assert_close(logits[:, :13], model(altered)[:, :13], atol=0, rtol=0)
            assert logits.shape == (3, 31, 160)
            multi = model(ids, positions=(5, 10, 20, 30))
            assert multi.shape == (3, 4, 160)
            # Slicing before the head changes GEMM M (93 vs 12), altering FP32 cuBLAS reduction order by ~1e-7.
            torch.testing.assert_close(multi, logits[:, (5, 10, 20, 30)], atol=1e-5, rtol=1e-5)
        for amp in ((False, True) if device.type == "cuda" else (False,)):
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad(set_to_none=True)
            scaler = make_scaler(amp)
            with autocast_fp16(amp):
                logits = model(ids)
                assert logits.dtype == (torch.float16 if amp else torch.float32)
                loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            assert all(p.grad is not None for p in model.parameters())
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scaler.step(opt)
            scaler.update()
            checks[f"{type(model).__name__}_{logits.dtype}"] = float(norm)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
