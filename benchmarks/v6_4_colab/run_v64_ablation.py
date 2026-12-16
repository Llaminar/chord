# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.4 1-variable T4 ablation runner: MAD fuzzy-recall + TinyStories reversible A/B.

Stages:
  1. `fuzzy`: Exact unmodified upstream `athms/mad-lab` `fuzzy-in-context-recall`
     (vocab=16, seq_len=128, k_motif=3, v_motif=3, 12,800 train / 1,280 test) at
     d=128, L=2, H=4 with full reversible backward active across 5 clean arms:
       - ChordV64_Control    (v6.3 leapfrog + SiLU conv + O(sqrt(d)) gate cap)
       - ChordV64_SeqShear   (+ Astra Sequential Single Shear + FP16 packed rails)
       - ChordV64_ConjKey    (+ Signed Conjunctive Degree-3 Delta keys + FP16 packed rails)
       - ChordV64_Full       (SeqShear + ConjKey + FP16 packed rails)
       - ChordV64_Full_NoPtr (Full v6.4 with pointer=False)
  2. `prose`: Matched TinyStories d=256, L=6, H=4 (1,500 steps = 24.58M tokens,
     identical tokenizer/offsets/counterfactuals to `t4_v63_evidence.json`) with
     full reversible backward active (`use_lattice_reversible=True`, per Astra Phase 0)
     comparing `ChordV64_Control`, `ChordV64_SeqShear`, and `ChordV64_Full`.
"""
import argparse
import importlib.util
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
for d in (V61_DIR, V64_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import models_chord_v64 as v64  # noqa: E402
import models_dense as md  # noqa: E402
import run_v61_benchmark as r61  # noqa: E402


MODELS = {cls.__name__: cls for cls in v64.VARIANTS}


def git_sha(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 1: Exact Upstream MAD fuzzy-in-context-recall (1-variable ablation)
# ---------------------------------------------------------------------------

def build_mad_fuzzy_dataset(mad_dir, seed=12345):
    mad_inst = load_module_from_path("mad_instances", Path(mad_dir) / "mad" / "data" / "instances.py")
    cfg = {
        "vocab_size": 16,
        "seq_len": 128,
        "frac_noise": 0.0,
        "noise_vocab_size": 0,
        "num_tokens_to_copy": 0,
        "k_motif_size": 3,
        "v_motif_size": 3,
        "multi_query": True,
    }

    def make_split(n_ex, is_training, split_seed):
        np.random.seed(split_seed)
        rng = np.random.default_rng(split_seed)
        kw = dict(cfg, is_training=is_training, rng=rng, target_ignore_idx=-100)
        xs, ys = [], []
        for _ in range(n_ex):
            x, y = mad_inst.generate_fuzzy_in_context_recall_instance(**kw)
            xs.append(x)
            ys.append(y)
        return torch.tensor(np.stack(xs), dtype=torch.long), torch.tensor(np.stack(ys), dtype=torch.long)

    t0 = time.time()
    tr_x, tr_y = make_split(12_800, True, seed)
    te_x, te_y = make_split(1_280, False, seed + 1_000_003)
    print(f"[MAD fuzzy] Generated 12800 train / 1280 test (shape={list(tr_x.shape)}) in {time.time()-t0:.1f}s", flush=True)
    return {"train_x": tr_x, "train_y": tr_y, "test_x": te_x, "test_y": te_y, "vocab_size": 16, "seq_len": int(tr_x.size(1))}


def eval_fuzzy(model, test_x, test_y, batch_size, device, use_amp):
    model.eval()
    correct, total = 0, 0
    total_loss = 0.0
    with torch.no_grad():
        for s in range(0, len(test_x), batch_size):
            x = test_x[s:s + batch_size].to(device, non_blocking=True)
            y = test_y[s:s + batch_size].to(device, non_blocking=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
            mask = y != -100
            cnt = int(mask.sum().item())
            if cnt > 0:
                total_loss += float(F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"
                ).item())
                correct += int((logits.argmax(-1)[mask] == y[mask]).sum().item())
                total += cnt
    return {"acc": correct / max(1, total), "loss": total_loss / max(1, total)}


def run_fuzzy_arm(model_name, data, args, device):
    seed_all(args.fuzzy_seed)
    use_amp = device.type == "cuda"
    cls = MODELS[model_name]
    model = cls(
        vocab=data["vocab_size"], dim=128, depth=2, n_heads=4, max_len=data["seq_len"] + 16,
        tie_embeddings=False, contextual_keys=False, scaled_init=False,
        window=24, chunk_size=32, use_lattice_reversible=True, copy_boost=True,
        alpha=1.0, delta_solver="triangular",
    ).to(device)
    params = md.count_params(model)
    qkvo = model.qkvo_parameters()
    body = sum(p.numel() for p in model.blocks.parameters())

    n_train = len(data["train_x"])
    bs = 128
    steps_per_ep = math.ceil(n_train / bs)
    total_steps = steps_per_ep * args.fuzzy_epochs
    groups = model.optimizer_param_groups(args.fuzzy_lr, 0.0, use_mup=True)
    opt = torch.optim.AdamW(groups, lr=args.fuzzy_lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_acc, best_ep, best_loss = 0.0, 0, 99.0
    no_improve = 0
    step = 0
    history = []
    t0 = time.time()
    gen = torch.Generator().manual_seed(args.fuzzy_seed)

    for ep in range(1, args.fuzzy_epochs + 1):
        model.train()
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

        ev = eval_fuzzy(model, data["test_x"], data["test_y"], bs, device, use_amp)
        history.append({"epoch": ep, "acc": round(ev["acc"], 5), "loss": round(ev["loss"], 4)})
        if ev["acc"] > best_acc + 1e-4:
            best_acc, best_ep, best_loss = ev["acc"], ep, ev["loss"]
            no_improve = 0
        else:
            no_improve += 1
        if ep % 5 == 0 or ep == 1 or ep == args.fuzzy_epochs or ev["acc"] >= 0.995:
            print(f"  [Fuzzy {model_name:20s}] ep {ep:02d}/{args.fuzzy_epochs} "
                  f"acc={ev['acc']*100:6.2f}% (best={best_acc*100:6.2f}% @ep{best_ep}) "
                  f"loss={ev['loss']:.4f} [{time.time()-t0:.1f}s]", flush=True)
        if ev["acc"] >= 0.995:
            break
        if args.fuzzy_patience > 0 and ep >= 12 and no_improve >= args.fuzzy_patience:
            print(f"  [Fuzzy {model_name:20s}] Patience stop at ep {ep}", flush=True)
            break

    wall = round(time.time() - t0, 2)
    vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    return {
        "model": model_name,
        "seq_shear": model.seq_shear,
        "conjunctive_keys": model.conjunctive_keys,
        "packed_rails": model.packed_rails,
        "pointer": model.pointer,
        "params": params,
        "body_params": body,
        "qkvo_params": qkvo,
        "best_acc": best_acc,
        "best_loss": best_loss,
        "best_epoch": best_ep,
        "epochs_run": ep,
        "wall_sec": wall,
        "ms_per_step": round(1000.0 * wall / max(1, step), 1),
        "peak_vram_mb": vram_mb,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Stage 2: Matched TinyStories d=256, L=6 Reversible Head-to-Head (1,500 steps)
# ---------------------------------------------------------------------------

def run_prose_arm(model_name, train_data, val, facts, args, device):
    seed = args.prose_seed
    seed_all(seed)
    use_amp = device.type == "cuda"
    shape = (4096, args.lm_dim, args.lm_depth, max(4, args.lm_dim // 64), 1024)
    cls = MODELS[model_name]
    model = cls(
        *shape, chunk_size=32, alpha=1.0, delta_solver="triangular",
        use_lattice_reversible=True,
    ).to(device)
    params = md.count_params(model)
    qkvo = model.qkvo_parameters()
    body = sum(p.numel() for p in model.blocks.parameters())

    steps = args.prose_steps
    peak, wd, betas = 1e-3, 0.1, (0.9, 0.999)
    warmup = min(150, max(1, steps // 10))
    batch, micro, length = 32, args.micro_batch, 512
    offsets = np.random.default_rng(seed)

    param_groups = model.optimizer_param_groups(peak, wd, use_mup=True)
    optim = torch.optim.AdamW(param_groups, betas=betas, foreach=True)
    scaler = md.make_scaler(use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    skipped = 0
    checkpoints = []

    for step in range(1, steps + 1):
        model.train()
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
            if not math.isfinite(last100):
                raise FloatingPointError(f"{model_name} nonfinite loss at step {step}")
            elapsed = time.perf_counter() - start
            checkpoints.append({"step": step, "last100_ce": round(last100, 5), "elapsed_s": round(elapsed, 1)})
            print(f"  [Prose {model_name:18s}] step {step:4d}/{steps} last100_ce={last100:.4f} "
                  f"({elapsed:.1f}s, {1000.0*elapsed/step:.1f}ms/step, skip={skipped})", flush=True)

    elapsed = time.perf_counter() - start
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    scores = {str(n): r61.validation(model, val, n, device) for n in (512, 1024)}
    scores["counterfactual"] = r61.counterfactual(model, facts, device)
    print(f"  [Prose {model_name:18s}] DONE N512_PPL={scores['512']['ppl']:.3f} "
          f"N1024_PPL={scores['1024']['ppl']:.3f} peak_vram={peak_mb:.1f}MB "
          f"ms/step={1000.0*elapsed/steps:.1f}", flush=True)
    return {
        "model": model_name,
        "seq_shear": model.seq_shear,
        "conjunctive_keys": model.conjunctive_keys,
        "packed_rails": model.packed_rails,
        "lattice_backward": True,
        "params": params,
        "body_params": body,
        "qkvo_params": qkvo,
        "qkvo_compression": 4 * args.lm_dim ** 2 * args.lm_depth / qkvo,
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / steps, 2),
        "peak_vram_mb": peak_mb,
        "skipped_updates": skipped,
        "checkpoints": checkpoints,
        "metrics": scores,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mad-dir", type=str, default="/content/mad-lab")
    p.add_argument("--stage", choices=("fuzzy", "prose", "all"), default="all")
    p.add_argument("--fuzzy-models", nargs="+", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    p.add_argument("--prose-models", nargs="+",
                   default=["ChordV64_Control", "ChordV64_SeqShear", "ChordV64_Full"],
                   choices=list(MODELS.keys()))
    p.add_argument("--fuzzy-epochs", type=int, default=25)
    p.add_argument("--fuzzy-patience", type=int, default=8)
    p.add_argument("--fuzzy-lr", type=float, default=3e-3)
    p.add_argument("--fuzzy-seed", type=int, default=12345)
    p.add_argument("--prose-steps", type=int, default=1500)
    p.add_argument("--prose-seed", type=int, default=4099)
    p.add_argument("--lm-dim", type=int, default=256)
    p.add_argument("--lm-depth", type=int, default=6)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/chord_v6_1_cache"))
    p.add_argument("--out", type=str, default="/content/results_v64_ablation.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    meta = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "chord_sha": git_sha(REPO_ROOT),
        "mad_sha": git_sha(args.mad_dir),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    print(f"Chord v6.4 Ablation | {meta['gpu_name']} | chord={meta['chord_sha'][:8]} mad={meta['mad_sha'][:8]}", flush=True)

    out = {"meta": meta, "fuzzy": {}, "prose": {}}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                prev = json.load(f)
            out["fuzzy"] = prev.get("fuzzy", {})
            out["prose"] = prev.get("prose", {})
        except Exception:
            pass

    if args.stage in ("fuzzy", "all"):
        print("\n================ STAGE 1: MAD FUZZY-IN-CONTEXT-RECALL (1-VAR ABLATION) ================", flush=True)
        fuzzy_data = build_mad_fuzzy_dataset(args.mad_dir, seed=args.fuzzy_seed)
        for mname in args.fuzzy_models:
            out["fuzzy"][mname] = run_fuzzy_arm(mname, fuzzy_data, args, device)
            save_json(args.out, out)
        print("\n--- MAD FUZZY SUMMARY ---", flush=True)
        for mname, r in out["fuzzy"].items():
            print(f"  {mname:20s}: best_acc={r['best_acc']*100:6.2f}% (ep={r['best_epoch']:2d}) "
                  f"ms/step={r['ms_per_step']:5.1f} vram={r['peak_vram_mb']:5.1f}MB params={r['params']}", flush=True)

    if args.stage in ("prose", "all"):
        print("\n================ STAGE 2: TINYSTORIES REVERSIBLE HEAD-TO-HEAD (d=256, L=6) ================", flush=True)
        tok, train_data, val, info = r61.prose_cache(args.cache_dir)
        out["prose_cache"] = info
        facts = r61.prepare_facts(tok)
        for mname in args.prose_models:
            out["prose"][mname] = run_prose_arm(mname, train_data, val, facts, args, device)
            save_json(args.out, out)
        print("\n--- TINYSTORIES SUMMARY ---", flush=True)
        for mname, r in out["prose"].items():
            m = r["metrics"]
            cf = m["counterfactual"]
            nf, mf, df = cf["near_far"], cf["mid_far"], cf["deep_far"]
            print(f"  {mname:18s}: N512={m['512']['ppl']:.3f} N1024={m['1024']['ppl']:.3f} "
                  f"gap96={nf['both_correct']*100:.1f}%({nf['delta_D']:+.3f}) "
                  f"gap160={mf['both_correct']*100:.1f}%({mf['delta_D']:+.3f}) "
                  f"gap400={df['both_correct']*100:.1f}%({df['delta_D']:+.3f}) "
                  f"ms/step={r['ms_per_step']:.1f} vram={r['peak_vram_mb']:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
