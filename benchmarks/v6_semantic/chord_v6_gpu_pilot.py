#!/usr/bin/env python3
# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Paired byte LM pilot. Requires only PyTorch and user-supplied documents.

Example for each homogeneous CUDA or ROCm pool
  torchrun --standalone --nproc-per-node=2 chord_v6_gpu_pilot.py \
      --train train/*.txt --test test/*.txt --seed 4099 --batch 8
Use --nproc-per-node=12 and a separate seed range for the MI50 pool.
Each process runs paired seeds independently. No cross-vendor collectives.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


H, DEPTH, WINDOW, P, CAP = 16, 4, 16, 8, 0.995
VARIANTS = ("Dense", "v6", "DenseQK", "MonoRaw", "noWin", "noDelta",
            "noPtr", "noBoost", "Opt4", "LSH")


def weight(*shape, radius):
    return nn.Parameter(torch.empty(*shape).uniform_(-radius, radius))


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)


def unit(x):
    norm = x.square().sum(dim=-1, keepdim=True)
    zero = norm == 0
    fallback = torch.zeros_like(x)
    fallback[..., 0] = 1
    return torch.where(zero, fallback, x * torch.rsqrt(norm.masked_fill(zero, 1)))


class Monarch(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = weight(4, 4, 4, radius=0.8)
        self.right = weight(4, 4, 4, radius=0.8)

    def forward(self, x):
        t = torch.einsum("...ij,ikj->...ik", x.unflatten(-1, (4, 4)), self.left)
        return torch.einsum("...ik,kli->...lk", t, self.right).flatten(-2)


def projection(dense):
    if not dense:
        return Monarch()
    layer = nn.Linear(H, H, bias=False)
    nn.init.uniform_(layer.weight, -0.35, 0.35)
    return layer


def position_table(n, device, dtype):
    t = torch.arange(n, dtype=torch.float64, device=device)
    angle = t[:, None] * 10000.0 ** (-torch.arange(0, H, 2, device=device, dtype=t.dtype) / H)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate(x, table):
    cos, sin = table
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((cos * a - sin * b, sin * a + cos * b), -1).flatten(-2)


def plan_routes(cpu_ids, device):
    """One ID cell, at most two past successors. Construct once per batch."""
    rows = []
    for sequence in cpu_ids.tolist():
        cell = {}
        row = []
        for i, token in enumerate(sequence):
            if i >= 2:
                source = sequence[i - 2]
                cell[source] = (i - 1, cell.get(source, (-1, -1))[0])
            row.append(cell.get(token, (-1, -1)))
        rows.append(row)
    return torch.tensor(rows, device=device, dtype=torch.long)


def gather(x, index):
    return x.gather(1, index.clamp_min(0).unsqueeze(-1).expand(*index.shape, x.size(-1)))


def pointer(x, slots):
    context = F.pad(x[:, :-1, :4], (0, 0, 1, 0))
    first, second = slots.unbind(-1)

    def score(index):
        key = gather(x[..., :4], index - 2)
        return (context * key).sum(-1).masked_fill(index < 2, 0) * 0.5

    p = torch.sigmoid(score(first) - score(second)).masked_fill(second < 0, 1.0)
    p = p.masked_fill(first < 0, 0)
    other = (1.0 - p).masked_fill(second < 0, 0)
    mix = p[..., None] * gather(x, first) + other[..., None] * gather(x, second)
    return mix, torch.stack((p, other), -1)


def delta_chunk(state, q, k, value, decay, beta):
    reads = []
    for qt, kt, vt, at, bt in zip(*(x.unbind(1) for x in (q, k, value, decay, beta))):
        reads.append((state * qt[:, None, :]).sum(-1))
        error = vt - at * (state * kt[:, None, :]).sum(-1)
        state = at[:, :, None] * state + (bt * error)[:, :, None] * kt[:, None, :]
    return state, torch.stack(reads, 1)


def delta_read(x, q, k, gate, checkpoint_chunks):
    a, beta = torch.sigmoid(gate(x)).split(1, dim=-1)
    state = x.new_zeros((x.size(0), P, H))
    parts = []
    inputs = [unit(q), unit(k), x[..., :P].tanh(), CAP * a, beta]
    for chunk in zip(*(y.split(16, dim=1) for y in inputs)):
        if checkpoint_chunks and torch.is_grad_enabled():
            state, y = checkpoint(delta_chunk, state, *chunk, use_reentrant=False,
                                  preserve_rng_state=False)
        else:
            state, y = delta_chunk(state, *chunk)
        parts.append(y)
    return F.pad(torch.cat(parts, dim=1), (0, H - P))


def fifo_mask(q, k):
    """Diagnostic LSH arm. Materializes a quadratic mask on GPU for simplicity."""
    def code(t):
        signs = (t[..., :3] > 0).long()
        return signs[..., 0] + 2 * signs[..., 1] + 4 * signs[..., 2]

    cq, ck = code(q), code(k)
    diff = cq[:, :, None] ^ ck[:, None, :]
    hit = (diff == 0) | (diff == 1) | (diff == 2) | (diff == 4)
    counts = F.one_hot(ck, 8).cumsum(1)
    population = counts.gather(2, ck[:, None, :].expand(-1, q.size(1), -1))
    age = population - counts.gather(2, ck[..., None]).transpose(1, 2)
    pos = torch.arange(k.size(1), device=k.device)
    lag = pos[:, None] - pos[None, :]
    return (lag >= 0) & ((lag < WINDOW) | (hit & (age < 16)))


def windows(x):
    return F.pad(x, (0, 0, WINDOW - 1, 0)).unfold(1, WINDOW, 1).transpose(-1, -2)


def old_sums(x):
    if x.size(1) <= WINDOW:
        return torch.zeros_like(x)
    return torch.cat((torch.zeros_like(x[:, :WINDOW]), x[:, :-WINDOW].cumsum(1)), 1)


class Block(nn.Module):
    def __init__(self, arm, depth, replay):
        super().__init__()
        self.arm, self.replay = arm, replay
        self.has_copy = arm not in ("Dense", "noPtr")
        self.window = arm != "noWin"
        self.delta = arm not in ("Dense", "Opt4", "LSH", "noDelta")
        self.f, self.g = Monarch(), Monarch()
        self.q, self.k = (projection(arm in ("Dense", "DenseQK")) for _ in range(2))
        if self.window:
            self.null = weight(H, radius=0.2)
        if self.delta:
            self.gate = nn.Linear(H, 2)
            nn.init.uniform_(self.gate.weight, -0.12, 0.12)
            with torch.no_grad():
                self.gate.bias.copy_(torch.tensor([3.8, -1.0]))
        if arm == "Opt4":
            self.proto = weight(4, H, radius=0.3)
        budget = 592 if arm == "MonoRaw" else 848
        if depth == 0 and arm in ("Dense", "noPtr", "noBoost"):
            budget += 2
        count = budget - sum(p.numel() for p in self.parameters())
        self.extra = weight(count, radius=0.05)
        # One-to-one mapping from coefficients to sparse output/input pairs.
        idx = torch.arange(count)
        self.register_buffer("index", (idx // H + idx) % H + H * (idx // 256),
                             persistent=False)

    def attend(self, x, q, k, table):
        rq, rk = rotate(q, table), rotate(k, table)
        null_score = (rq * self.null).sum(-1, keepdim=True) * 0.25
        n = x.size(1)
        if self.arm in ("Dense", "LSH"):
            keep = (torch.ones((n, n), dtype=torch.bool, device=x.device).tril()
                    if self.arm == "Dense" else fifo_mask(q, k))
            scores = (rq @ rk.transpose(-2, -1)) * 0.25
            scores = scores.masked_fill(~keep, -torch.inf)
            prob = torch.cat((null_score, scores), -1).softmax(-1)
            return prob[..., 1:] @ x
        pos = torch.arange(n, device=x.device)
        keep = pos[:, None] + torch.arange(WINDOW, device=x.device) >= WINDOW - 1
        scores = (windows(rk) * rq.unsqueeze(-2)).sum(-1) * 0.25
        scores = scores.masked_fill(~keep, -torch.inf)
        values = windows(x)
        if self.arm == "Opt4":
            assign = (F.linear(k, self.proto) * 0.25).softmax(-1)
            mass = old_sums(assign)
            safe = mass.masked_fill(mass == 0, 1.0)

            def means(v):
                return old_sums(assign[..., None] * v.unsqueeze(-2)) / safe[..., None]

            logits = safe.log() + (rq.unsqueeze(-2) * means(rk)).sum(-1) * 0.25
            scores = torch.cat((scores, logits.masked_fill(mass == 0, -torch.inf)), -1)
            values = torch.cat((values, means(x)), -2)
        prob = torch.cat((null_score, scores), -1).softmax(-1)[..., 1:]
        return (prob.unsqueeze(-1) * values).sum(-2)

    def pointwise(self, u):
        features = torch.cat((u, u.square()), dim=-1) if self.extra.numel() > 256 else u
        terms = features.index_select(-1, self.index) * self.extra
        terms = F.pad(terms, (0, (-self.extra.numel()) % H))
        return (self.g(u) + terms.unflatten(-1, (-1, H)).sum(-2)).tanh()

    def forward(self, u, v, slots, table):
        x = rms(v)
        q, k = self.q(x), self.k(x)
        mixed = self.attend(x, q, k, table) if self.window else torch.zeros_like(x)
        if self.delta:
            mixed = mixed + delta_read(x, q, k, self.gate, self.replay)
        weights = None
        if self.has_copy:
            copy, weights = pointer(x, slots)
            mixed = mixed + copy
        left = u + self.f(mixed) / DEPTH
        right = v + self.pointwise(left) / DEPTH
        return left, right, weights


class LanguageModel(nn.Module):
    """Two width-16 rails. Recompute forward chunks in autograd for stable VJPs."""

    def __init__(self, arm, replay=True):
        super().__init__()
        self.embedding = nn.Embedding(256, 2 * H)
        self.head = nn.Linear(2 * H, 256, bias=False)
        nn.init.uniform_(self.embedding.weight, -0.32, 0.32)
        nn.init.uniform_(self.head.weight, -0.16, 0.16)
        self.copy = arm not in ("Dense", "noPtr")
        self.boost = nn.Parameter(torch.zeros(2)) if self.copy and arm != "noBoost" else None
        self.blocks = nn.ModuleList(Block(arm, i, replay) for i in range(DEPTH))
        self.nparams = sum(p.numel() for p in self.parameters())
        assert self.nparams == (18754 if arm == "MonoRaw" else 19778)

    def forward(self, ids, slots, table):
        u, v = self.embedding(ids).chunk(2, -1)
        first = None
        for depth, block in enumerate(self.blocks):
            u, v, weights = block(u, v, slots, table)
            if depth == 0:
                first = weights
        logits = self.head(rms(torch.cat((u, v), dim=-1)))
        if self.boost is not None:
            token = ids.gather(1, slots.clamp_min(0).flatten(1)).reshape_as(slots)
            scale = 4 * self.boost[(slots[..., 1] >= 0).long()]
            # Two independent updates also work for repeated successor IDs.
            for j in range(2):
                logits = logits.scatter_add(2, token[..., j:j+1], (scale * first[..., j])[..., None])
        return logits


def read_split(paths, known, forbidden):
    docs = []
    for path in paths:
        data = path.read_bytes()
        digest = hashlib.sha256(data).digest()
        if digest in known:
            raise ValueError(f"Duplicate document {path}")
        known.add(digest)
        if forbidden and any(data[i:i+64] in forbidden for i in range(len(data) - 63)):
            raise ValueError(f"Train/test passage collision in {path}")
        docs.append(data)
    return docs


def data_split(args):
    known = set()
    train = read_split(args.train, known, None)
    if min(map(len, train)) <= 128:
        raise ValueError("Each training file must contain at least 129 bytes.")
    test = read_split(args.test, known, set(train_doc[i:i+64] for train_doc in train
                                            for i in range(len(train_doc) - 63)))
    if min(map(len, test)) <= args.eval_bytes:
        raise ValueError("Each test document needs eval-bytes plus one byte.")
    return train, test


def batches(train, nsteps, batch, seed):
    rng = random.Random(seed)
    for _ in range(nsteps):
        samples = []
        for _ in range(batch):
            doc = rng.choice(train)
            pos = rng.randrange(len(doc) - 128)
            samples.append(list(doc[pos:pos+129]))
        yield torch.tensor(samples, dtype=torch.long)


def forward_loss(net, cpu_batch, table, device):
    slots = plan_routes(cpu_batch[:, :-1], device) if net.copy else None
    batch = cpu_batch.to(device)
    logits = net(batch[:, :-1], slots, table)
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())


@torch.no_grad()
def evaluate(net, documents, n, length, device, dtype):
    net.eval()
    table = position_table(n, device, dtype)
    per_doc = []
    for data in documents:
        examples = [list(data[t:t+n+1]) for t in range(0, length, n)]
        loss = forward_loss(net, torch.tensor(examples), table, device)
        per_doc.append(loss.item())
    avg = sum(per_doc) / len(per_doc)
    return {"ce": avg, "bpb": avg / math.log(2), "by_doc": per_doc}


def fit(args, arm, seed, train, test, device, dtype):
    torch.manual_seed(seed)
    net = LanguageModel(arm, replay=not args.no_checkpoint).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, foreach=False)
    table = position_table(128, device, dtype)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    for step, batch in enumerate(batches(train, args.steps, args.batch, seed), 1):
        optimizer.param_groups[0]["lr"] = args.lr * (0.5 if step * 4 > args.steps * 3 else 1)
        optimizer.zero_grad(set_to_none=True)
        loss = forward_loss(net, batch, table, device)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    if not math.isfinite(loss.item()):
        raise FloatingPointError(f"Non-finite training loss in {arm}")
    result = {
        "arm": arm, "seed": seed, "device": torch.cuda.get_device_name(),
        "dtype": str(dtype), "parameters": net.nparams, "seconds": elapsed,
        "peak_train_bytes": torch.cuda.max_memory_allocated(), "lr": args.lr,
        "tokens": 128 * args.steps * args.batch, "steps": args.steps,
        "tokens_per_s": 128 * args.steps * args.batch / elapsed,
    }
    for n in (128, 512):
        result[f"eval_{n}"] = evaluate(net, test, n, args.eval_bytes, device, dtype)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--arms", nargs="+", choices=VARIANTS, default=["Dense", "v6", "DenseQK", "noPtr"])
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=4099, help="Base seed, incremented by rank")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--eval-bytes", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.014)
    parser.add_argument("--fp64", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_bytes, args.lr) <= 0 or args.eval_bytes % 512:
        parser.error("Use positive sizes/rate and eval-bytes divisible by 512.")
    if not torch.cuda.is_available():
        parser.error("A CUDA or ROCm PyTorch build and compatible GPU are required.")
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    seed = args.seed + int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    dtype = torch.float64 if args.fp64 else torch.float32
    torch.set_default_dtype(dtype)
    train, test = data_split(args)
    for arm in args.arms:
        fit(args, arm, seed, train, test, device, dtype)


if __name__ == "__main__":
    main()
