# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Phase 2 head-to-head benchmark. The protocol follows the frozen Phase 1 runner."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import models_dense as md, models_chord_v61 as chord, tasks as t
    from .tasks import synthetic_batch
else:
    import models_chord_v61 as chord
    import models_dense as md
    import tasks as t
    from tasks import synthetic_batch


SCHEDULE = {"T1": 200, "T2_rev": 800, "T2_fwd": 800, "T3": 500,
            "T4": 1400, "T5": 900}
MODELS = {cls.__name__: cls for cls in (md.StdDense, md.RevDense, *chord.VARIANTS)}
PROSE_VOCAB = 4096
CACHE_SPEC = {"version": 1, "source": "roneneldan/TinyStories", "train_cap": 200_000,
              "val_cap": 2000, "sample": 512, "bpe_train": 10_000, "vocab": PROSE_VOCAB}
VAL_TOKENS = 102_400


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def stories(split, cap):
    from datasets import load_dataset
    stream = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    return [row["text"] for row in stream.take(cap)]


def windows64(story):
    raw = story.encode("utf-8")
    return (raw[i:i+64] for i in range(len(raw)-63))


def clean_validation(train, val):
    # Exact full-story matches against the entire cap, then ALL 64-byte
    # windows of each candidate against an evenly spaced sample of training.
    existing = set(train)
    sample = train[::max(1, len(train) // CACHE_SPEC["sample"])][:CACHE_SPEC["sample"]]
    windows = {s for story in sample for s in windows64(story)}
    clean = []
    for story in val:
        if story not in existing and windows.isdisjoint(windows64(story)):
            clean.append(story)
            existing.add(story)
    assert all(windows.isdisjoint(windows64(story)) for story in clean)
    return clean


def fit_bpe(train):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=PROSE_VOCAB, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>"])
    tok.train_from_iterator(train[:CACHE_SPEC["bpe_train"]], trainer=trainer)
    assert tok.get_vocab_size() == PROSE_VOCAB
    return tok


def encode_file(path, tok, texts):
    encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
    eos = tok.token_to_id("<|endoftext|>")
    with path.open("wb") as f:
        for start in range(0, len(texts), 1024):
            items = encode(texts[start:start+1024], add_special_tokens=False)
            batch = []
            for item in items:
                batch.extend(item.ids)
                batch.append(eos)
            np.asarray(batch, dtype="<u2").tofile(f)
    return path.stat().st_size // 2


def prose_cache(root):
    import datasets
    import tokenizers
    from tokenizers import Tokenizer
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    files = ("tokenizer.json", "train.bin", "val.bin")
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    valid = (info.get("spec") == CACHE_SPEC and
             all((root/f).is_file() and sha256(root/f) == info["sha256"][f] for f in files))
    if not valid:
        print("Preparing TinyStories from the train and validation streams…", flush=True)
        start = time.perf_counter()
        train = stories("train", CACHE_SPEC["train_cap"])
        val = stories("validation", CACHE_SPEC["val_cap"])
        clean = clean_validation(train, val)
        if len(train) != CACHE_SPEC["train_cap"] or len(val) != CACHE_SPEC["val_cap"]:
            raise RuntimeError("Incomplete TinyStories download")
        prep = time.perf_counter()
        tok = fit_bpe(train)
        tok.save(str(root / "tokenizer.json"))
        counts = {name: encode_file(root / (name+".bin"), tok, texts)
                  for name, texts in (("train", train), ("val", clean))}
        if counts["val"] < VAL_TOKENS + 1:
            raise ValueError("Too few disjoint validation targets after deduplication")
        info = {"spec": CACHE_SPEC, "retained_val": len(clean), "dropped_val": len(val)-len(clean),
                "sampled_overlap_64_bytes": 0, "tokens": counts,
                "datasets": datasets.__version__, "tokenizers": tokenizers.__version__,
                "download_and_filter_s": prep-start, "tokenize_s": time.perf_counter()-prep,
                "sha256": {f: sha256(root/f) for f in files}}
        write_json(manifest, info)
    print("TinyStories cache", json.dumps(info), flush=True)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    train, val = (np.memmap(root/f, dtype="<u2", mode="r") for f in files[1:])
    return tok, train, val, info


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i+size]


def tensor_batch(episodes, device):
    ids = torch.tensor([e.ids for e in episodes], dtype=torch.long, device=device)
    if episodes[0].query_pos:
        positions = episodes[0].query_pos
        targets = torch.tensor([e.targets for e in episodes], dtype=torch.long, device=device)
        return ids, targets, positions
    targets = torch.tensor([e.target for e in episodes], dtype=torch.long, device=device)
    return ids, targets, -1


@torch.no_grad()
def predict(model, episodes, device):
    return torch.cat([model(tensor_batch(part, device)[0], positions=-1).cpu()
                      for part in batches(episodes, 64)])


def correct(logits, episodes):
    return logits.argmax(-1) == torch.tensor([e.target for e in episodes])


def rate(ok):
    return int(ok.sum()) / ok.numel()


@torch.no_grad()
def bridge(model, examples, device):
    """Patch layer-2 residuals from the B-swapped world and resume the same model."""
    outputs = {name: [] for name in ("base", "fork", "swap_query", "mean_query",
                                     "swap_table1_B", "swap_table2_C")}
    for part in batches(examples, 32):
        forks = [t.t2_fork(e) for e in part]
        ids, _, _ = tensor_batch(part + forks, device)
        states = model.states(ids, stop=2)
        if isinstance(states, chord.ChordState):
            original, donor = states.batch(slice(len(part))), states.batch(slice(len(part), None))
        else:
            original, donor = zip(*(x.chunk(2, dim=0) for x in states))

        def finish(key, state):
            logits = model.read(model.advance(state, start=2), positions=-1)
            outputs[key].append(logits.cpu())

        finish("base", original)
        finish("fork", donor)
        for name, positions in (("swap_query", [(-2, -1)]*len(part)),
                                ("mean_query", [(-2, -1)]*len(part)),
                                ("swap_table1_B", [e.t1_pos for e in part]),
                                ("swap_table2_C", [e.t2_pos for e in part])):
            patched = []
            index = (torch.arange(len(part), device=device)[:, None],
                     torch.tensor(positions, device=device))
            if isinstance(original, chord.ChordState):
                finish(name, original.patch(donor, index, mean=name == "mean_query"))
                continue
            for u, v in zip(original, donor):
                x = u.clone()
                x[index] = (u[index] + v[index])*0.5 if name == "mean_query" else v[index]
                patched.append(x)
            finish(name, tuple(patched))
    gold = torch.tensor([e.target for e in examples])
    alt = torch.tensor([e.alt_target for e in examples])
    logits = {k: torch.cat(v) for k, v in outputs.items()}
    ok = logits["base"].argmax(-1) == gold
    row = torch.arange(len(gold))

    def margin(x):
        return x[row, gold] - x[row, alt]

    measures = {}
    for name, x in logits.items():
        pred = x.argmax(-1)
        measures[name] = {"original_acc": rate(pred == gold), "alt_acc": rate(pred == alt),
                          "gold_to_alt": rate(ok & (pred == alt)),
                          "margin_drop": float((margin(logits["base"]) - margin(x)).mean())}
    return {"accuracy": rate(ok), "pair": measures["fork"]["gold_to_alt"],
            "bridge_layer2": measures}


@torch.no_grad()
def evaluate_synthetic(model, task, device, n=256, final=True):
    """Fixed odd evaluation seeds, shared across models, curves and training seeds."""
    model.eval()
    seeds = [2*(1_000_000+i) + 1 for i in range(n)]

    def hits(examples):
        return correct(predict(model, examples, device), examples)

    if task == "T1":
        scores = {f"{m}_{key}": rate(hits([t.t1(s, m, 96, key == "oldest") for s in seeds]))
                  for m in (16, 24, 32) for key in ("oldest", "random")}
        if final:
            for gap, label in ((None, "384_oldest"), (96, "384_fixed_gap_oldest")):
                scores[label] = rate(hits([t.t1(s, 24, gap, True, 384) for s in seeds]))
        return scores
    if task.startswith("T2"):
        examples = [t.t2(s, task == "T2_rev", gap=96) for s in seeds]
        if final:
            return bridge(model, examples, device)
        return {"accuracy": rate(hits(examples))}
    if task == "T3":
        scores = {}
        n_pairs = len(t.TEST_PAIRS)
        for far, key in ((False, "near"), (True, "far")):
            examples = [e for i, s in enumerate(seeds)
                        for e in t.t3_pair(s, far, True, 96, t.TEST_PAIRS[i % n_pairs], i//n_pairs % 4)]
            ok = hits(examples).view(n, 2)
            scores[key] = {"accuracy": rate(ok), "pair": rate(ok.all(1))}
        return scores
    if task == "T4":
        # Stratify over count. Score EMPTY separately from numeric means.
        per_count = math.ceil(n/7)
        samples = [(2*(2_000_000 + c*per_count+i)+1, c)
                   for c in range(7) for i in range(per_count)]
        count, mean = ([t.t4(s, c, op, gap=96) for s, c in samples]
                       for op in (t.OP_COUNT, t.OP_MEAN))
        logits = predict(model, mean, device)
        ok = correct(logits, mean)
        grid = torch.tensor([float(q) for q in t.MEANS])
        expected = logits[per_count:, list(t.MEAN_IDS)].softmax(-1) @ grid
        truth = torch.tensor([float(t.MEANS[t.MEAN_IDS.index(e.target)])
                              for e in mean[per_count:]])
        scores = {"count": rate(hits(count)), "mean": rate(ok[per_count:]),
                  "mae": float((expected - truth).abs().mean()),
                  "emptyFP": rate(~ok[:per_count]), "examples_per_count": per_count}
        for metric, op in (("dupCount", t.OP_COUNT), ("dupZero", t.OP_MEAN)):
            examples = [e for s in seeds for e in t.t4_duplicates(s, op, 96)]
            scores[metric] = rate(hits(examples).view(n, 2).all(1))
        return scores
    if task == "T5":
        forks, shifts = {}, {}
        for fork in t.FORKS:
            examples = [t.t5(s, fork, gap=96) for s in seeds]
            logits = predict(model, examples, device)
            forks[fork] = rate(correct(logits, examples))
            if final and fork.startswith("reset"):
                changed = [t.t5(s, fork, changed=True, gap=96) for s in seeds]
                diff = logits - predict(model, changed, device)
                shifts[fork] = float(diff.abs().amax(dim=-1).mean())
        scores = {"forks": forks, "accuracy": sum(forks.values())/len(forks)}
        if final:
            scores.update(reset_by_fork=shifts, reset_logit_shift=sum(shifts.values())/2)
        return scores
    raise ValueError(task)


def lm_batch(train, rng, size, length, device):
    starts = rng.integers(0, len(train)-length, size=(size, 1))
    block = train[starts + np.arange(length+1)]
    ids = torch.from_numpy(block.astype(np.int64)).to(device)
    return ids[:, :-1], ids[:, 1:]


@torch.no_grad()
def validation(model, val, length, device, tokens=VAL_TOKENS):
    """Identical target offsets 1..tokens at both N. No repeated targets."""
    assert tokens % length == 0 and len(val) >= tokens+1
    model.eval()
    data = torch.from_numpy(val[:tokens+1].astype(np.int64)).to(device)
    x, y = data[:-1].view(-1, length), data[1:].view(-1, length)
    total = torch.zeros((), device=device, dtype=torch.float64)
    for i in range(0, len(x), 4096//length):
        with md.autocast_fp16(device.type == "cuda"):
            logits = model(x[i:i+4096//length])
            loss = F.cross_entropy(logits.flatten(0, 1), y[i:i+4096//length].reshape(-1),
                                   reduction="sum")
        total += loss.double()
    ce = float(total) / tokens
    return {"ce": ce, "ppl": math.exp(ce), "tokens": tokens, "blocks": tokens//length}


def prepare_facts(tok):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    pairs = t.build_counterfactual_pairs(measure=lambda s: len(encode(s)))
    prepared = {}
    for tier, stories_at_gap in pairs.items():
        items = []
        for pair in stories_at_gap:
            for prompt in (pair.original, pair.edited):
                prefix = encode(prompt)
                opening, ending = prompt.split(pair.filler)
                assert prefix == encode(opening) + encode(pair.filler) + encode(ending)
                assert len(encode(pair.filler)) == t.TIERS[tier] == pair.gap
                for name in (pair.name_a, pair.name_b):
                    continuation = " " + name + "."
                    full = encode(prompt + continuation)
                    assert full == prefix + encode(continuation)
                    assert tok.decode(full) == prompt + continuation
                    assert len(full)-1 <= 1024
                    items.append((full, len(prefix)))
        prepared[tier] = items
    return prepared


@torch.no_grad()
def continuation_scores(model, items, device):
    """Sum all teacher-forced token log probabilities, including the period."""
    scores = []
    for batch in batches(items, 8):
        length = max(len(full)-1 for full, _ in batch)
        # Right padding is strictly in the future of every scored position.
        ids = torch.tensor([full[:-1] + [0]*(length+1-len(full)) for full, _ in batch],
                           dtype=torch.long, device=device)
        rows, times, targets = [], [], []
        for row, (full, start) in enumerate(batch):
            for i in range(start, len(full)):
                rows.append(row)
                times.append(i-1)
                targets.append(full[i])
        rows, times, targets = (torch.tensor(a, device=device) for a in (rows, times, targets))
        states = model.states(ids)
        if isinstance(states, chord.ChordState):
            # Retain full history for erase weights, select just the scored logits.
            logits = model.read(states.batch(rows), positions=times)
        else:
            logits = model.read(tuple(x[rows, times] for x in states))
        logp = -F.cross_entropy(logits.float(), targets, reduction="none")
        # Sum the tiny vector on CPU in a fixed order, avoiding GPU scatter atomics.
        sums = torch.zeros(len(batch), dtype=torch.float64)
        scores.append(sums.index_add_(0, rows.cpu(), logp.cpu().double()))
    return torch.cat(scores)


@torch.no_grad()
def counterfactual(model, prepared, device):
    model.eval()
    metrics = {}
    for tier, items in prepared.items():
        # [fact, original/edit, A/B]. Keep A and B fixed across the swap.
        scores = continuation_scores(model, items, device).view(-1, 2, 2)
        orig, edit = (scores[:, :, 0] - scores[:, :, 1]).unbind(1)
        a, b = orig > 0, edit < 0
        metrics[tier] = {"tokens": t.TIERS[tier], "pairs": len(orig),
                         "both_correct": rate(a & b), "single_correct": rate(torch.cat((a, b))),
                         "delta_D": float((orig-edit).mean()),
                         "D_original": orig.tolist(), "D_edited": edit.tolist()}
    return metrics


def learning_rate(step, steps, warmup, peak):
    if step <= warmup:
        return peak * step / warmup
    progress = (step-warmup) / (steps-warmup)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi*progress)) / 2)


def make_model(name, shape, seed, device, args):
    torch.manual_seed(seed)
    options = md.SYNTHETIC if shape[0] == t.VOCAB_SYNTH else {}
    model = MODELS[name](*shape, **options)
    if isinstance(model, chord.ChordV61):
        model.use_lattice_reversible = args.lattice_backward
    if name == "RevDense":
        model.use_reversible_backward = args.reversible_backward
        if args.alpha is not None:
            model.alpha = args.alpha
    return model.to(device)


def compose(model, ids, intermediate, supervision):
    """Deep supervision on layer 2. Only model states reach layers 3 and 4."""
    mid = model.states(ids, stop=2)
    logits = model.read(model.advance(mid, start=2), positions=-1)
    # Encourage a representation of the first answer in the same space as
    # the table keys. Balance this position against the whole copied prefix.
    with torch.no_grad():
        prefix = model.emb(ids[:, :-1])
        answer = model.emb(intermediate)
    if isinstance(mid, chord.ChordState):
        mid = (mid.u, mid.v)
    penalty = sum(F.mse_loss(x[:, -1], answer) + F.mse_loss(x[:, :-1], prefix)
                  for x in mid) / len(mid)
    aux = 100 * penalty
    if supervision == "contrastive":
        # Cosine classifier over all input types, shared by the two architectures.
        bank = F.normalize(model.emb.weight.detach())
        query = F.normalize(sum(x[:, -1] for x in mid))
        aux = aux + F.cross_entropy(12 * (query @ bank.T), intermediate)
    return logits, aux


def train(model, task, steps, seed, device, args, train_data=None, smoke=False):
    prose = task == "TinyStories"
    amp = (prose or not args.synth_fp32) and device.type == "cuda"
    two_hop = task.startswith("T2")
    supervise = two_hop and args.t2_supervision != "query"
    peak = 1e-3 if prose or two_hop else 2e-3
    wd = 0.1 if prose else 0.01
    betas = (0.9, 0.999 if prose else 0.98)
    warmup = min(150 if prose else 50, max(1, steps//10))
    batch = 32 if prose else (24 if task in ("T4", "T5") else 16)
    if smoke:
        batch = 4
    micro = min(args.micro_batch, batch) if prose else batch
    length = 32 if smoke else 512
    rng = random.Random(seed)
    offsets = np.random.default_rng(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=wd,
                              betas=betas, foreach=True)
    scaler = md.make_scaler(amp)
    # Record every step without synchronizing the GPU for every scalar.
    history = torch.empty((steps, 4), device=device)
    rates, checks = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, steps+1):
        model.train()
        lr = learning_rate(step, steps, warmup, peak)
        rates.append(lr)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        if prose:
            x, y = lm_batch(train_data, offsets, batch, length, device)
            pos = None
        else:
            episodes = synthetic_batch(task, seed*(1 << 32) + (step-1)*batch, batch, rng)
            x, y, pos = tensor_batch(episodes, device)
            if supervise:
                labels = torch.tensor([t.t2_intermediate(e) for e in episodes], device=device)
        loss_sum = torch.zeros((), device=device)
        aux_sum = torch.zeros((), device=device)
        for j in range(0, batch, micro):
            xi, yi = x[j:j+micro], y[j:j+micro]
            with md.autocast_fp16(amp):
                if supervise:
                    logits, aux = compose(model, xi, labels[j:j+micro], args.t2_supervision)
                    aux_sum += aux.detach() * (len(xi)/batch)
                else:
                    logits, aux = model(xi, positions=pos), 0.
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yi.reshape(-1))
                loss = (ce + aux) * (len(xi)/batch)
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
            del logits, loss, ce, aux
        scaler.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
        scaler.step(optim)
        scaler.update()
        history[step-1, 0] = loss_sum
        history[step-1, 1] = norm
        history[step-1, 2] = torch.isfinite(norm)
        history[step-1, 3] = aux_sum
        if not prose and step % 100 == 0 and step % 500 != 0 and step != steps:
            print(f"{type(model).__name__} {task} {step}/{steps} "
                  f"last100 loss {history[step-100:step, 0].mean().item():.5f}", flush=True)
        if step % 500 == 0 or step == steps:
            recent = history[max(0, step-100):step, 0].mean().item()
            if not math.isfinite(recent):
                raise FloatingPointError(f"{task} nonfinite training loss at step {step}")
            auxiliary = history[max(0, step-100):step, 3].mean().item()
            check = {"step": step, "last100_ce": recent-auxiliary}
            if two_hop:
                check["last100_aux"] = auxiliary
            if not prose and not smoke:
                check["eval"] = evaluate_synthetic(model, task, device, n=64, final=False)
            checks.append(check)
            print(f"{type(model).__name__} {task} {step}/{steps} "
                  f"({time.perf_counter()-start:.1f}s) {json.dumps(check)}", flush=True)
    values = history.tolist()
    return {"steps": steps, "batch": batch, "micro_batch": micro, "warmup": warmup,
            "weight_decay": wd, "betas": betas, "peak_lr": peak,
            "precision": "AMP FP16" if amp else "FP32", "elapsed_s": time.perf_counter()-start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "lr": rates, "loss": [x[0] for x in values],
            "aux_loss": [x[3] for x in values] if two_hop else None,
            "grad_norm": [x[1] if x[2] else None for x in values],
            "skipped_updates": sum(not x[2] for x in values), "checkpoints": checks}


def scoreboard(report):
    """Side-by-side endpoints. Count only completed, thresholded synthetic fits."""
    results, smoke = report["results"], report["smoke"]
    names = list(results)
    gates = {k: {} for k in names}
    rows = {}

    def row(label, value, gate=None, passed=None):
        if passed is not None and not smoke:
            gates[name][label] = bool(passed)
            if not passed:
                value = f"**FAIL {value}**"
        rows.setdefault((label, gate), {})[name] = value

    for name, fits in results.items():
        for task, fit in fits.items():
            m = fit["metrics"]
            kind = "LM" if task in ("TinyStories", "smoke_LM") else "Synthetic"
            row(f"{kind} parameters", f"{fit['parameters']:,}")
            row(f"{kind} Q/K/V/O compression", f"{fit['qkvo_compression']:.2f}×")
            if task == "T1":
                for size in (16, 24, 32):
                    old, rand = m[f"{size}_oldest"], m[f"{size}_random"]
                    row(f"T1 M={size}", f"{old:.2%} / {rand:.2%}",
                        "oldest / random ≥98%", min(old, rand) >= .98)
                row("T1 N=384 long / fixed gap",
                    f"{m['384_oldest']:.2%} / {m['384_fixed_gap_oldest']:.2%}")
            elif task.startswith("T2"):
                acc = m["accuracy"]
                bridge_data = m["bridge_layer2"]
                flip = bridge_data["swap_query"]["gold_to_alt"]
                if task == "T2_rev":
                    row(task, f"{acc:.2%}", "accuracy ≥95%", acc >= .95)
                    row(task+" layer 2", f"{flip:.2%}", "swap flip ≥95%", flip >= .95)
                else:
                    row(task+" accuracy / swap", f"{acc:.2%} / {flip:.2%}")
                row(task+" both forks / mean patch",
                    f"{m['pair']:.2%} / {bridge_data['mean_query']['original_acc']:.2%}")
            elif task == "T3":
                for key in ("near", "far"):
                    acc, pair = m[key]["accuracy"], m[key]["pair"]
                    row("T3_"+key, f"{acc:.2%} / {pair:.2%}", "accuracy ≥95% / pair ≥90%",
                        acc >= .95 and pair >= .90)
            elif task == "T4":
                row(task, f"{m['count']:.2%} / {m['mean']:.2%} / {m['emptyFP']:.2%}",
                    "count / mean ≥95%, FP ≤2%",
                    min(m["count"], m["mean"]) >= .95 and m["emptyFP"] <= .02)
                row("T4 duplicates", f"{m['dupCount']:.2%} / {m['dupZero']:.2%}",
                    "count / zero ≥90%", min(m["dupCount"], m["dupZero"]) >= .90)
                row("T4 mean MAE", f"{m['mae']:.6g}")
            elif task == "T5":
                low = min(m["forks"].values())
                row(task, f"{low:.2%}", "worst fork ≥98%", low >= .98)
                row("T5 mean", f"{m['accuracy']:.2%}")
                row("T5 reset_logit_shift", f"{m['reset_logit_shift']:.5g}")
            elif task == "TinyStories":
                for length in ("512", "1024"):
                    row(f"TinyStories PPL N={length}", f"{m[length]['ppl']:.3f}")
                for data in m["counterfactual"].values():
                    row(f"Gap {data['tokens']} both / single / ΔD",
                        f"{data['both_correct']:.2%} / {data['single_correct']:.2%} / "
                        f"{data['delta_D']:+.5f}")
            elif task == "smoke_LM":
                row("Random LM final loss", f"{fit['curve']['loss'][-1]:.4f}")

    report["gates"] = gates
    title = "Smoke only · tiny fits, random LM tokens, no gates" if smoke else "Phase 2 head-to-head"
    lines = ["### " + title, "", "| Metric | Gate | " + " | ".join(names) + " |",
             "|---|---|" + "---:|"*len(names)]
    if any(gates.values()):
        lines.append("| **Passed / tested** | 10 total | " + " | ".join(
            f"**{sum(g.values())}/{len(g)}**" if g else "—" for g in gates.values()) + " |")
    # Put parameter counts and gates first, even for a partial or merged report.
    def group(item):
        (label, threshold), _ = item
        if label.endswith(("parameters", "compression")):
            return 0
        return 1 if threshold else 2

    for (label, threshold), values in sorted(rows.items(), key=group):
        goal = "—" if smoke or not threshold else threshold
        lines.append(f"| {label} | {goal} | " + " | ".join(values.get(k, "—") for k in names) + " |")
    return "\n".join(lines)


def hardware(device):
    data = {"device": str(device), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform()}
    if device.type == "cuda":
        data.update(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                    vram_bytes=torch.cuda.get_device_properties(device).total_memory)
    return data


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("smoke", "synth", "prose", "all"), default="all")
    p.add_argument("--models", nargs="+", choices=list(MODELS),
                   default=["StdDense", "RevDense", "ChordV61"])
    p.add_argument("--tasks", nargs="+", choices=list(SCHEDULE), default=list(SCHEDULE))
    p.add_argument("--seed", type=int, default=4099)
    p.add_argument("--synth-steps", type=int, help="Override the fixed step count for each task")
    p.add_argument("--synth-steps-scale", type=float, default=1.)
    p.add_argument("--synth-fp32", action=argparse.BooleanOptionalAction, default=True,
                   help="Train synthetic tasks in FP32 (default). --no-synth-fp32 enables CUDA AMP.")
    p.add_argument("--t2-supervision", choices=("query", "alignment", "contrastive"),
                   default="contrastive", help="T2 training ablation. Evaluation always uses two hops.")
    p.add_argument("--prose-steps", type=int, default=2500)
    p.add_argument("--out", type=Path, default=Path("results_phase2_v61.json"))
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/chord_v6_1_cache"))
    p.add_argument("--merge-from", type=Path, help="Add prose to a matching synthetic report")
    p.add_argument("--micro-batch", type=int, default=32, help="Prose microbatch, effective batch 32")
    p.add_argument("--lattice-backward", action="store_true",
                   help="Replay Chord integer shears during backward. Both paths use the lattice.")
    p.add_argument("--reversible-backward", action="store_true", help="Replay RevDense during training")
    p.add_argument("--alpha", type=float, help="Override the RevDense 1/sqrt(depth) shear scale")
    args = p.parse_args()
    if (args.seed < 0 or args.prose_steps <= 0 or
            (args.synth_steps is not None and args.synth_steps <= 0) or
            not (0 < args.synth_steps_scale < math.inf) or not 1 <= args.micro_batch <= 32):
        p.error("Choose a nonnegative seed, positive steps and scale, and a microbatch in 1..32")
    if len(set(args.models)) != len(args.models) or len(set(args.tasks)) != len(args.tasks):
        p.error("Choose each model and task once")
    if args.merge_from and args.suite != "prose":
        p.error("--merge-from requires --suite prose")
    return args


def main():
    args = arguments()
    smoke = args.suite == "smoke"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if not smoke:
            print("CUDA unavailable. Full-size training on CPU can be very slow.", flush=True)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    folder = Path(__file__).resolve().parent
    files = ("tasks.py", "models_dense.py", "models_chord_v61.py", "run_v61_benchmark.py")
    config = {"seed": args.seed, "models": args.models, "alpha": args.alpha,
              "reversible_backward": args.reversible_backward, "smoke": smoke,
              "lattice_backward": args.lattice_backward,
              "sha256": {f: sha256(folder/f) for f in files}}
    report = {**config, "runs": [], "results": {name: {} for name in args.models}}
    if args.merge_from:
        report = json.loads(args.merge_from.read_text(encoding="utf-8"))
        if any(report.get(k) != v for k, v in config.items() if k != "models") or any(
                not fits or not (set(fits) <= set(SCHEDULE)) for fits in report["results"].values()):
            raise ValueError("Need a synthetic report with matching code, seed, backward options and valid tasks")
        for name in args.models:
            report["results"].setdefault(name, {})
        report["models"] = list(report["results"])
    report["runs"].append({"args": {k: str(v) if isinstance(v, Path) else v
                                     for k, v in vars(args).items()}, "hardware": hardware(device)})
    print(json.dumps(report["runs"][-1]), flush=True)

    def save():
        report["markdown"] = scoreboard(report)
        write_json(args.out, report)
        print(f"Saved {args.out}", flush=True)

    def fit(name, task, shape, steps, seed, train_data=None):
        print(f"Starting {name} · {task} · {steps} steps · seed {seed}", flush=True)
        model = make_model(name, shape, seed, device, args)
        record = {"shape": dict(zip(("vocab", "dim", "depth", "n_heads", "max_len"), shape)),
                  "parameters": md.count_params(model), "seed": seed,
                  "alpha": getattr(model, "alpha", None)}
        mixers = (b.mixer if isinstance(model, chord.ChordV61) else b.attn for b in model.blocks)
        projections = sum(md.count_params(layer) for mix in mixers
                          for layer in (mix.wq, mix.wk, mix.wv, mix.wo))
        record["qkvo_parameters"] = projections
        record["qkvo_compression"] = 4*shape[1]**2*shape[2] / projections
        if isinstance(model, chord.ChordV61):
            record.update(window=model.window, chunk_size=model.blocks[0].mixer.chunk_size,
                          lattice_backward=model.use_lattice_reversible,
                          hidden_dim=model.blocks[0].ffn.gate.out_features)
        if task in SCHEDULE:
            record["model_options"] = md.SYNTHETIC
        if task.startswith("T2"):
            record["t2_supervision"] = args.t2_supervision
        curve = train(model, task, steps, seed, device, args, train_data, smoke)
        record["curve"] = curve
        return model, record

    if args.suite in ("synth", "all", "smoke"):
        shape = (t.VOCAB_SYNTH, 32, 4, 4, 384) if smoke else (t.VOCAB_SYNTH, 128, 4, 4, 384)
        assert md.count_params(md.StdDense(*shape, **md.SYNTHETIC)) == md.count_params(
            md.RevDense(*shape, **md.SYNTHETIC))
        all_tasks = list(SCHEDULE)
        for name in args.models:
            for task in args.tasks:
                i = all_tasks.index(task)
                default = SCHEDULE[task]
                steps = max(1, round((args.synth_steps or default)*args.synth_steps_scale))
                model, record = fit(name, task, shape, 2 if smoke else steps, args.seed+i)
                record["eval_n"] = 8 if smoke else 256
                record["metrics"] = evaluate_synthetic(model, task, device, record["eval_n"])
                report["results"][name][task] = record
                del model
                save()
    if args.suite in ("prose", "all", "smoke"):
        shape = (4096, 32, 2, 4, 1024) if smoke else (4096, 256, 6, 4, 1024)
        assert md.count_params(md.StdDense(*shape)) == md.count_params(md.RevDense(*shape))
        if smoke:
            train_data = np.random.default_rng(args.seed).integers(4096, size=2048, dtype=np.uint16)
        else:
            tok, train_data, val, info = prose_cache(args.cache_dir)
            report["cache"] = info
            facts = prepare_facts(tok)
        for name in args.models:
            model, record = fit(name, "TinyStories", shape, 2 if smoke else args.prose_steps,
                                args.seed, train_data)
            if smoke:
                record["metrics"] = {}
            else:
                scores = {str(n): validation(model, val, n, device) for n in (512, 1024)}
                scores["counterfactual"] = counterfactual(model, facts, device)
                record["metrics"] = scores
            report["results"][name]["smoke_LM" if smoke else "TinyStories"] = record
            del model
            save()
    print("\n" + report["markdown"], flush=True)


if __name__ == "__main__":
    main()
