# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Phase 2.3 benchmark runner for Lean-certified Chord v6.3."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import models_chord_v63 as v63, models_dense as md, run_v61_benchmark as r61, tasks as t
else:
    import models_chord_v63 as v63
    import models_dense as md
    import run_v61_benchmark as r61
    import tasks as t


MODELS = {cls.__name__: cls for cls in (md.StdDense, md.RevDense, *v63.VARIANTS)}


def make_model(name, shape, seed, device, args):
    torch.manual_seed(seed)
    options = dict(md.SYNTHETIC) if shape[0] == t.VOCAB_SYNTH else {}
    cls = MODELS[name]
    if issubclass(cls, v63.ChordV63):
        options.update(
            chunk_size=args.chunk_size,
            alpha=args.alpha if args.alpha is not None else 1.0,
            delta_solver=args.delta_solver,
        )
        if args.cross_rail is not None:
            options["cross_rail"] = args.cross_rail
        if args.value_residual is not None:
            options["value_residual"] = args.value_residual
        model = cls(*shape, **options)
        model.use_lattice_reversible = args.lattice_backward
    else:
        model = cls(*shape, **options)
        if name == "RevDense":
            model.use_reversible_backward = args.reversible_backward
            if args.alpha is not None:
                model.alpha = args.alpha
    return model.to(device)


def train_v63(model, task, steps, seed, device, args, train_data=None, smoke=False):
    prose = task == "TinyStories"
    amp = (prose or not args.synth_fp32) and device.type == "cuda"
    two_hop = task.startswith("T2")
    supervise = two_hop and args.t2_supervision != "query"
    peak = 1e-3 if prose or two_hop else 2e-3
    wd = 0.1 if prose else 0.01
    betas = (0.9, 0.999 if prose else 0.98)
    warmup = min(150 if prose else 50, max(1, steps // 10))
    batch = 32 if prose else (24 if task in ("T4", "T5") else 16)
    if smoke:
        batch = 4
    micro = min(args.micro_batch, batch) if prose else batch
    length = 32 if smoke else 512
    rng = random.Random(seed)
    offsets = np.random.default_rng(seed)

    if isinstance(model, v63.ChordV63):
        param_groups = model.optimizer_param_groups(peak, wd, use_mup=not args.no_mup)
        optim = torch.optim.AdamW(param_groups, betas=betas, foreach=True)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=wd,
                                  betas=betas, foreach=True)
    group_summary = [
        {"n_tensors": len(g["params"]), "lr_mult": g.get("lr_mult", 1.0),
         "wd": g["weight_decay"]} for g in optim.param_groups
    ]
    print(f"Optimizer groups ({type(model).__name__} {task}): {json.dumps(group_summary)}", flush=True)

    scaler = md.make_scaler(amp)
    history = torch.empty((steps, 4), device=device)
    rates, checks = [], []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        lr = r61.learning_rate(step, steps, warmup, peak)
        rates.append(lr)
        for g in optim.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        optim.zero_grad(set_to_none=True)
        if prose:
            x, y = r61.lm_batch(train_data, offsets, batch, length, device)
            pos = None
        else:
            episodes = t.synthetic_batch(task, seed * (1 << 32) + (step - 1) * batch, batch, rng)
            x, y, pos = r61.tensor_batch(episodes, device)
            if supervise:
                labels = torch.tensor([t.t2_intermediate(e) for e in episodes], device=device)
        loss_sum = torch.zeros((), device=device)
        aux_sum = torch.zeros((), device=device)
        for j in range(0, batch, micro):
            xi, yi = x[j:j + micro], y[j:j + micro]
            with md.autocast_fp16(amp):
                if supervise:
                    logits, aux = r61.compose(model, xi, labels[j:j + micro], args.t2_supervision)
                    aux_sum += aux.detach() * (len(xi) / batch)
                else:
                    logits, aux = model(xi, positions=pos), 0.0
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yi.reshape(-1))
                loss = (ce + aux) * (len(xi) / batch)
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
            del logits, loss, ce, aux
        scaler.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
        scaler.step(optim)
        scaler.update()
        history[step - 1, 0] = loss_sum
        history[step - 1, 1] = norm
        history[step - 1, 2] = torch.isfinite(norm)
        history[step - 1, 3] = aux_sum
        if not prose and step % 100 == 0 and step % 500 != 0 and step != steps:
            print(f"{type(model).__name__} {task} {step}/{steps} "
                  f"last100 loss {history[step - 100:step, 0].mean().item():.5f}", flush=True)
        if step % 500 == 0 or step == steps:
            recent = history[max(0, step - 100):step, 0].mean().item()
            if not math.isfinite(recent):
                raise FloatingPointError(f"{task} nonfinite training loss at step {step}")
            auxiliary = history[max(0, step - 100):step, 3].mean().item()
            check = {"step": step, "last100_ce": recent - auxiliary}
            if two_hop:
                check["last100_aux"] = auxiliary
            if not prose and not smoke:
                check["eval"] = r61.evaluate_synthetic(model, task, device, n=64, final=False)
            checks.append(check)
            print(f"{type(model).__name__} {task} {step}/{steps} "
                  f"({time.perf_counter() - start:.1f}s) {json.dumps(check)}", flush=True)
    values = history.tolist()
    return {
        "steps": steps, "batch": batch, "micro_batch": micro, "warmup": warmup,
        "weight_decay": wd, "betas": betas, "peak_lr": peak,
        "mup_groups": group_summary,
        "precision": "AMP FP16" if amp else "FP32",
        "elapsed_s": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "lr": rates, "loss": [x[0] for x in values],
        "aux_loss": [x[3] for x in values] if two_hop else None,
        "grad_norm": [x[1] if x[2] else None for x in values],
        "skipped_updates": sum(not x[2] for x in values),
        "checkpoints": checks,
    }


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("smoke", "synth", "prose", "all"), default="all")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=["ChordV63"])
    p.add_argument("--tasks", nargs="+", choices=list(r61.SCHEDULE),
                   default=["T1", "T2_rev", "T3", "T4", "T5"])
    p.add_argument("--seed", type=int, default=4099)
    p.add_argument("--synth-steps", type=int)
    p.add_argument("--synth-steps-scale", type=float, default=1.0)
    p.add_argument("--synth-fp32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--t2-supervision", choices=("query", "alignment", "contrastive"),
                   default="contrastive")
    p.add_argument("--prose-steps", type=int, default=1500)
    p.add_argument("--lm-dim", type=int, default=256)
    p.add_argument("--lm-depth", type=int, default=6)
    p.add_argument("--lm-heads", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--delta-solver", choices=("doubling", "triangular"), default="doubling")
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--cross-rail", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--value-residual", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--no-mup", action="store_true")
    p.add_argument("--lattice-backward", action="store_true")
    p.add_argument("--reversible-backward", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/chord_v6_1_cache"))
    p.add_argument("--out", type=Path, default=Path("results_v63.json"))
    args = p.parse_args()
    if args.chunk_size <= 0 or (args.chunk_size & (args.chunk_size - 1)) != 0:
        p.error(f"--chunk-size must be a positive power of two, got {args.chunk_size}")
    return args


def main():
    args = arguments()
    smoke = args.suite == "smoke"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))

    folder = Path(__file__).resolve().parent
    files = ("tasks.py", "models_dense.py", "models_chord_v61.py",
             "models_chord_v62.py", "models_chord_v63.py",
             "run_v61_benchmark.py", "run_v63_benchmark.py")
    report = {
        "version": "v6.3-lean-certified",
        "seed": args.seed,
        "models": args.models,
        "smoke": smoke,
        "lattice_backward": args.lattice_backward,
        "chunk_size": args.chunk_size,
        "delta_solver": args.delta_solver,
        "alpha": args.alpha,
        "mup_enabled": not args.no_mup,
        "sha256": {f: r61.sha256(folder / f) for f in files},
        "runs": [{"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  "hardware": r61.hardware(device)}],
        "results": {name: {} for name in args.models},
    }
    print(json.dumps(report["runs"][-1]), flush=True)

    def save():
        report["markdown"] = r61.scoreboard(report)
        r61.write_json(args.out, report)
        print(f"Saved {args.out}", flush=True)

    def fit(name, task, shape, steps, seed, train_data=None):
        print(f"Starting {name} · {task} · shape={shape} · {steps} steps · seed {seed}", flush=True)
        model = make_model(name, shape, seed, device, args)
        if isinstance(model, v63.ChordV63):
            proj = model.qkvo_parameters()
        else:
            proj = sum(md.count_params(layer) for b in model.blocks
                       for layer in (b.attn.wq, b.attn.wk, b.attn.wv, b.attn.wo))
        record = {
            "shape": dict(zip(("vocab", "dim", "depth", "n_heads", "max_len"), shape)),
            "parameters": md.count_params(model),
            "qkvo_parameters": proj,
            "qkvo_compression": 4 * shape[1] ** 2 * shape[2] / proj,
            "seed": seed,
            "alpha": getattr(model, "alpha", None),
        }
        if isinstance(model, v63.ChordV63):
            record.update(
                window=model.window,
                chunk_size=model.blocks[0].mixer.chunk_size,
                delta_solver=model.blocks[0].mixer.delta_solver,
                lattice_backward=model.use_lattice_reversible,
                cross_rail=model.cross_rail,
                value_residual=model.value_residual,
                hidden_dim=model.blocks[0].ffn.hidden,
                proj_mode=model.proj_mode,
            )
        curve = train_v63(model, task, steps, seed, device, args, train_data, smoke)
        record["curve"] = curve
        return model, record

    if args.suite in ("synth", "all", "smoke"):
        shape = (t.VOCAB_SYNTH, 32, 4, 4, 384) if smoke else (t.VOCAB_SYNTH, 128, 4, 4, 384)
        all_tasks = list(r61.SCHEDULE)
        for name in args.models:
            for task in args.tasks:
                i = all_tasks.index(task)
                default = r61.SCHEDULE[task]
                steps = max(1, round((args.synth_steps or default) * args.synth_steps_scale))
                model, record = fit(name, task, shape, 2 if smoke else steps, args.seed + i)
                record["eval_n"] = 8 if smoke else 256
                record["metrics"] = r61.evaluate_synthetic(model, task, device, record["eval_n"])
                report["results"][name][task] = record
                del model
                save()

    if args.suite in ("prose", "all", "smoke"):
        heads = args.lm_heads or max(4, args.lm_dim // 64)
        shape = (4096, 32, 2, 4, 1024) if smoke else (4096, args.lm_dim, args.lm_depth, heads, 1024)
        if smoke:
            train_data = np.random.default_rng(args.seed).integers(4096, size=2048, dtype=np.uint16)
        else:
            tok, train_data, val, info = r61.prose_cache(args.cache_dir)
            report["cache"] = info
            facts = r61.prepare_facts(tok)
        for name in args.models:
            model, record = fit(name, "TinyStories", shape, 2 if smoke else args.prose_steps,
                                args.seed, train_data)
            if smoke:
                record["metrics"] = {}
            else:
                scores = {str(n): r61.validation(model, val, n, device) for n in (512, 1024)}
                scores["counterfactual"] = r61.counterfactual(model, facts, device)
                record["metrics"] = scores
            report["results"][name]["smoke_LM" if smoke else "TinyStories"] = record
            del model
            save()

    print("\n" + report["markdown"], flush=True)


if __name__ == "__main__":
    main()
