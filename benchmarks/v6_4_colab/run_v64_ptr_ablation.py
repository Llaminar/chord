# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.4 Step 2: Bit-reversible pointer warmup & stochastic dropout A/B.

Tests whether training-only pointer regularization (zero inference overhead, 0-bit-flip
reversible) eliminates Epoch-1 pointer shortcut gradient starvation on `ChordV64_Full`
so ONE unified model achieves:
  1. Strong multi-token fuzzy recall (`MAD fuzzy-in-context-recall`, targeting `Full_NoPtr`'s `72.64%`),
  2. Near-perfect exact associative recall & 4x extrapolation (`Zoology MQAR`, 7 slices `N=64..1024`),
  3. Zero regression (or further gain) on matched `TinyStories` (`d=256, L=6, 1,500` steps, reversible).
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = Path(__file__).resolve().parent
HAZY_DIR = REPO_ROOT / "benchmarks" / "hazy_yardstick"
for d in (V61_DIR, V64_DIR, HAZY_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import models_chord_v64 as v64  # noqa: E402
import models_dense as md  # noqa: E402
import run_hazy_yardstick as hazy  # noqa: E402
import run_v61_benchmark as r61  # noqa: E402
import run_v64_ablation as ab64  # noqa: E402


SCHEDULES = {
    "drop50": {"ptr_warmup_frac": 0.0, "ptr_drop": 0.50},
    "warm40_drop50": {"ptr_warmup_frac": 0.40, "ptr_drop": 0.50},
    "warm40_drop75": {"ptr_warmup_frac": 0.40, "ptr_drop": 0.75},
}


def git_sha(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def run_fuzzy_schedule(name, sched, data, args, device):
    ab64.seed_all(args.fuzzy_seed)
    use_amp = device.type == "cuda"
    model = v64.ChordV64_Full(
        vocab=data["vocab_size"], dim=128, depth=2, n_heads=4, max_len=data["seq_len"] + 16,
        tie_embeddings=False, contextual_keys=False, scaled_init=False,
        window=24, chunk_size=32, use_lattice_reversible=True, copy_boost=True,
        alpha=1.0, delta_solver="triangular", ptr_drop=sched["ptr_drop"],
    ).to(device)

    n_train = len(data["train_x"])
    bs = 128
    steps_per_ep = math.ceil(n_train / bs)
    total_steps = steps_per_ep * args.fuzzy_epochs
    warmup_ep = int(round(sched["ptr_warmup_frac"] * args.fuzzy_epochs))

    opt = torch.optim.AdamW(
        model.optimizer_param_groups(args.fuzzy_lr, 0.0, use_mup=True),
        lr=args.fuzzy_lr, betas=(0.9, 0.95), eps=1e-8,
    )
    scaler = md.make_scaler(use_amp)
    best_acc, best_ep, best_loss = 0.0, 0, 99.0
    step = 0
    history = []
    t0 = time.time()
    gen = torch.Generator().manual_seed(args.fuzzy_seed)

    for ep in range(1, args.fuzzy_epochs + 1):
        model.train()
        model.set_pointer_enabled(ep > warmup_ep)
        perm = torch.randperm(n_train, generator=gen)
        for s in range(0, n_train, bs):
            idx = perm[s:s + bs]
            x = data["train_x"][idx].to(device, non_blocking=True)
            y = data["train_y"][idx].to(device, non_blocking=True)
            frac = min(1.0, step / max(1, total_steps))
            lr_now = 1e-6 + (args.fuzzy_lr - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr_now * g.get("lr_mult", 1.0)
            opt.zero_grad(set_to_none=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

        # Eval ALWAYS runs with full pointer active (model.eval())!
        ev = ab64.eval_fuzzy(model, data["test_x"], data["test_y"], bs, device, use_amp)
        history.append({"epoch": ep, "ptr_on": ep > warmup_ep, "acc": round(ev["acc"], 5), "loss": round(ev["loss"], 4)})
        if ev["acc"] > best_acc:
            best_acc, best_ep, best_loss = ev["acc"], ep, ev["loss"]
        if ep % 5 == 0 or ep == 1 or ep == warmup_ep or ep == warmup_ep + 1 or ep == args.fuzzy_epochs:
            print(f"  [Fuzzy {name:14s}] ep {ep:02d}/{args.fuzzy_epochs} (ptr={'ON ' if ep>warmup_ep else 'OFF'}) "
                  f"acc={ev['acc']*100:6.2f}% (best={best_acc*100:6.2f}% @ep{best_ep}) "
                  f"loss={ev['loss']:.4f} [{time.time()-t0:.1f}s]", flush=True)

    return {
        "schedule": name,
        "ptr_warmup_frac": sched["ptr_warmup_frac"],
        "ptr_warmup_epochs": warmup_ep,
        "ptr_drop": sched["ptr_drop"],
        "best_acc": best_acc,
        "final_acc": history[-1]["acc"],
        "best_loss": best_loss,
        "best_epoch": best_ep,
        "final_boost": [round(float(x), 4) for x in model.boost.detach().cpu().tolist()],
        "wall_sec": round(time.time() - t0, 2),
        "history": history,
    }


def run_zoology_schedule(name, sched, zoo_data, args, device):
    ab64.seed_all(args.fuzzy_seed)
    use_amp = device.type == "cuda"
    model = v64.ChordV64_Full(
        vocab=zoo_data["vocab_size"], dim=128, depth=2, n_heads=4, max_len=zoo_data["max_len"],
        tie_embeddings=True, contextual_keys=False, scaled_init=False,
        window=24, chunk_size=32, use_lattice_reversible=True, copy_boost=True,
        alpha=1.0, delta_solver="triangular", ptr_drop=sched["ptr_drop"],
    ).to(device)

    batch_index = []
    for seg_i, seg in enumerate(zoo_data["train_segments"]):
        for start in range(0, len(seg), 256):
            batch_index.append((seg_i, start, min(start + 256, len(seg))))
    steps_per_ep = len(batch_index)
    total_steps = steps_per_ep * args.zoology_epochs
    warmup_ep = int(round(sched["ptr_warmup_frac"] * args.zoology_epochs))

    opt = torch.optim.AdamW(
        model.optimizer_param_groups(3e-3, 0.1, use_mup=True),
        lr=3e-3, betas=(0.9, 0.95), eps=1e-8,
    )
    scaler = md.make_scaler(use_amp)
    rng = random.Random(args.fuzzy_seed)
    best_eval, best_ep = None, 0
    step = 0
    history = []
    t0 = time.time()

    for ep in range(1, args.zoology_epochs + 1):
        model.train()
        model.set_pointer_enabled(ep > warmup_ep)
        order = list(range(steps_per_ep))
        rng.shuffle(order)
        ep_loss = 0.0
        for idx in order:
            seg_i, s, e = batch_index[idx]
            seg = zoo_data["train_segments"][seg_i]
            x = seg.inputs[s:e].to(device, non_blocking=True)
            y = seg.labels[s:e].to(device, non_blocking=True)
            hazy.update_cosine_lr(opt, step, total_steps, 3e-3, 0.0)
            opt.zero_grad(set_to_none=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            step += 1

        ev = hazy.eval_zoology(model, zoo_data["test_segments"], 256, device, use_amp)
        history.append({
            "epoch": ep, "ptr_on": ep > warmup_ep,
            "overall_acc": ev["overall_acc"], "in_dist_acc": ev["in_dist_acc"], "extrap_acc": ev["extrap_acc"],
        })
        if best_eval is None or ev["overall_acc"] > best_eval["overall_acc"]:
            best_eval, best_ep = ev, ep
        print(f"  [Zoology {name:14s}] ep {ep:02d}/{args.zoology_epochs} (ptr={'ON ' if ep>warmup_ep else 'OFF'}) "
              f"overall={ev['overall_acc']*100:6.2f}% (in={ev['in_dist_acc']*100:6.2f}%, "
              f"extrap={ev['extrap_acc']*100:6.2f}%) [{time.time()-t0:.1f}s]", flush=True)
        if ep > warmup_ep and ev["overall_acc"] >= 0.998:
            break

    return {
        "schedule": name,
        "ptr_warmup_epochs": warmup_ep,
        "ptr_drop": sched["ptr_drop"],
        "best_epoch": best_ep,
        "best": best_eval,
        "final": ev,
        "wall_sec": round(time.time() - t0, 2),
        "history": history,
    }


def run_prose_schedule(name, sched, train_data, val, facts, args, device):
    seed = args.prose_seed
    ab64.seed_all(seed)
    use_amp = device.type == "cuda"
    shape = (4096, args.lm_dim, args.lm_depth, max(4, args.lm_dim // 64), 1024)
    model = v64.ChordV64_Full(
        *shape, chunk_size=32, alpha=1.0, delta_solver="triangular",
        use_lattice_reversible=True, ptr_drop=sched["ptr_drop"],
    ).to(device)

    steps = args.prose_steps
    warmup_ptr_steps = int(round(sched["ptr_warmup_frac"] * steps))
    peak, wd, betas = 1e-3, 0.1, (0.9, 0.999)
    warmup = min(150, max(1, steps // 10))
    batch, micro, length = 32, args.micro_batch, 512
    offsets = np.random.default_rng(seed)

    optim = torch.optim.AdamW(model.optimizer_param_groups(peak, wd, use_mup=True), betas=betas, foreach=True)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    start = time.perf_counter()
    losses, checkpoints = [], []
    skipped = 0
    for step in range(1, steps + 1):
        model.train()
        model.set_pointer_enabled(step > warmup_ptr_steps)
        lr = r61.learning_rate(step, steps, warmup, peak)
        for g in optim.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)
        optim.zero_grad(set_to_none=True)
        x, y = r61.lm_batch(train_data, offsets, batch, length, device)
        loss_sum = torch.zeros((), device=device)
        for j in range(0, batch, micro):
            xi, yi = x[j:j + micro], y[j:j + micro]
            with md.autocast_fp16(use_amp):
                logits = model(xi)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yi.reshape(-1))
                loss = ce * (len(xi) / batch)
            scaler.scale(loss).backward()
            loss_sum += loss.detach()
            del logits, loss, ce
        scaler.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not use_amp)
        if not torch.isfinite(norm):
            skipped += 1
        scaler.step(optim)
        scaler.update()
        losses.append(float(loss_sum.item()))
        if step % 500 == 0 or step == steps:
            last100 = float(np.mean(losses[max(0, step - 100):step]))
            elapsed = time.perf_counter() - start
            checkpoints.append({"step": step, "ptr_on": step > warmup_ptr_steps,
                                "last100_ce": round(last100, 5), "elapsed_s": round(elapsed, 1)})
            print(f"  [Prose {name:14s}] step {step:4d}/{steps} (ptr={'ON ' if step>warmup_ptr_steps else 'OFF'}) "
                  f"last100_ce={last100:.4f} ({elapsed:.1f}s, skip={skipped})", flush=True)

    elapsed = time.perf_counter() - start
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    scores = {str(n): r61.validation(model, val, n, device) for n in (512, 1024)}
    scores["counterfactual"] = r61.counterfactual(model, facts, device)

    cf_summary = {}
    for tier in ("near_far", "mid_far", "deep_far"):
        c = scores["counterfactual"][tier]
        diffs = [a - b for a, b in zip(c["D_original"], c["D_edited"])]
        mean = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1))
        cf_summary[tier] = {
            "tokens": c["tokens"],
            "both_correct": c["both_correct"],
            "single_correct": c["single_correct"],
            "pos_pairs": sum(d > 0 for d in diffs),
            "delta_D": round(mean, 5),
            "t_sigma": round(mean / (sd / math.sqrt(len(diffs))) if sd > 0 else 0.0, 2),
        }
    print(f"  [Prose {name:14s}] DONE N512={scores['512']['ppl']:.3f} N1024={scores['1024']['ppl']:.3f} "
          f"gap96={cf_summary['near_far']['both_correct']*100:.1f}%({cf_summary['near_far']['delta_D']:+.3f}) "
          f"gap160={cf_summary['mid_far']['both_correct']*100:.1f}%({cf_summary['mid_far']['delta_D']:+.3f}) "
          f"gap400={cf_summary['deep_far']['both_correct']*100:.1f}%({cf_summary['deep_far']['delta_D']:+.3f})", flush=True)
    return {
        "schedule": name,
        "ptr_warmup_steps": warmup_ptr_steps,
        "ptr_drop": sched["ptr_drop"],
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / steps, 2),
        "peak_vram_mb": peak_mb,
        "skipped_updates": skipped,
        "final_boost": [round(float(x), 4) for x in model.boost.detach().cpu().tolist()],
        "checkpoints": checkpoints,
        "val_512": scores["512"],
        "val_1024": scores["1024"],
        "counterfactual_summary": cf_summary,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zoology-dir", type=str, default="/content/zoology")
    p.add_argument("--mad-dir", type=str, default="/content/mad-lab")
    p.add_argument("--schedules", nargs="+", default=list(SCHEDULES.keys()), choices=list(SCHEDULES.keys()))
    p.add_argument("--fuzzy-epochs", type=int, default=25)
    p.add_argument("--fuzzy-lr", type=float, default=3e-3)
    p.add_argument("--fuzzy-seed", type=int, default=12345)
    p.add_argument("--zoology-epochs", type=int, default=6)
    p.add_argument("--prose-steps", type=int, default=1500)
    p.add_argument("--prose-seed", type=int, default=4099)
    p.add_argument("--lm-dim", type=int, default=256)
    p.add_argument("--lm-depth", type=int, default=6)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/chord_v6_1_cache"))
    p.add_argument("--out", type=str, default="/content/results_v64_ptr.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    out = {
        "meta": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "chord_sha": git_sha(REPO_ROOT),
            "zoology_sha": git_sha(args.zoology_dir),
            "mad_sha": git_sha(args.mad_dir),
        },
        "fuzzy": {},
        "zoology": {},
        "prose": {},
    }

    print("\n=== STAGE 1: MAD FUZZY-IN-CONTEXT-RECALL (POINTER REGULARIZATION SCHEDULES) ===", flush=True)
    fuzzy_data = ab64.build_mad_fuzzy_dataset(args.mad_dir, seed=args.fuzzy_seed)
    for name in args.schedules:
        out["fuzzy"][name] = run_fuzzy_schedule(name, SCHEDULES[name], fuzzy_data, args, device)
        ab64.save_json(args.out, out)

    # Pick winner by FINAL eval accuracy (with full pointer active!) on MAD fuzzy
    winner = max(args.schedules, key=lambda k: out["fuzzy"][k]["final_acc"])
    out["winner_schedule"] = winner
    print(f"\n>>> Winner on MAD fuzzy (final eval w/ full pointer): {winner} "
          f"(final={out['fuzzy'][winner]['final_acc']*100:.2f}%, best={out['fuzzy'][winner]['best_acc']*100:.2f}%)", flush=True)
    ab64.save_json(args.out, out)

    print(f"\n=== STAGE 2: ZOOLOGY MQAR 7-SLICE CHECK ({winner}) ===", flush=True)
    zoo_data = hazy.build_zoology_segments(args.zoology_dir, seed=123, scale=0.20)
    out["zoology"][winner] = run_zoology_schedule(winner, SCHEDULES[winner], zoo_data, args, device)
    ab64.save_json(args.out, out)

    print(f"\n=== STAGE 3: TINYSTORIES REVERSIBLE CHECK ({winner}, d=256, L=6) ===", flush=True)
    tok, train_data, val, info = r61.prose_cache(args.cache_dir)
    facts = r61.prepare_facts(tok)
    out["prose"][winner] = run_prose_schedule(winner, SCHEDULES[winner], train_data, val, facts, args, device)
    ab64.save_json(args.out, out)


if __name__ == "__main__":
    main()
