# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Official HazyResearch yardstick runner: Zoology MQAR + MAD-Lab 6-task suite.

Directly invokes unmodified upstream data generators and evaluation logic from:
  1. HazyResearch/zoology (`zoology.data.multiquery_ar`, exact `original_mqar_configs.py`
     7-slice length & KV generalization ladder at vocab_size=8192).
  2. athms/mad-lab (`mad/data/instances.py`, `configs/tasks/*.yml`, and exact `AutoEncoder`
     bottleneck decoder from `mad/model/auto_encoder.py` + `posemb_sincos_1d`).

Compares three matched arms at identical width/depth/data/optimizer budgets:
  - StdDense:       matched quadratic causal softmax Transformer + dense O(d^2) SwiGLU
  - ChordV63:       Lean-certified Chord v6.3 (O(d^(3/2)) Clos-Monarch, W=24 Window,
                    Contractive Householder Delta beta<=1.5, Erasable S=1 Pointer,
                    BitVec 64 reversible lattice rails, alpha=1.0)
  - ChordV63_NoPtr: identical ChordV63 with pointer=False (isolates pure O(d^(3/2))
                    Clos-Monarch + Window + Householder Delta without exact-match pointer)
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
import yaml
from torch import nn
from torch.nn import functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
if str(V61_DIR) not in sys.path:
    sys.path.insert(0, str(V61_DIR))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_dense as md  # noqa: E402


class ChordV63_NoPtr(v63.ChordV63):
    """Exact Lean-certified Chord v6.3 with S=1 pointer disabled for fair ablation."""
    pointer = False


MODEL_REGISTRY = {
    "StdDense": md.StdDense,
    "ChordV63": v63.ChordV63,
    "ChordV63_NoPtr": ChordV63_NoPtr,
}


def git_sha(repo_dir):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_param_groups(model, lr, wd):
    if hasattr(model, "optimizer_param_groups"):
        return model.optimizer_param_groups(lr, wd, use_mup=True)
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [
        {"params": decay, "lr": lr, "weight_decay": wd, "lr_mult": 1.0},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]


def build_lm(model_name, vocab_size, dim, depth, heads, max_len, tie_embeddings,
             window, chunk_size, delta_solver, alpha):
    cls = MODEL_REGISTRY[model_name]
    if model_name == "StdDense":
        return cls(
            vocab=vocab_size, dim=dim, depth=depth, n_heads=heads, max_len=max_len,
            tie_embeddings=tie_embeddings, contextual_keys=False, scaled_init=False,
        )
    return cls(
        vocab=vocab_size, dim=dim, depth=depth, n_heads=heads, max_len=max_len,
        tie_embeddings=tie_embeddings, contextual_keys=False, scaled_init=False,
        window=window, chunk_size=chunk_size, use_lattice_reversible=True,
        copy_boost=True, alpha=alpha, delta_solver=delta_solver,
    )


class MADAutoEncoderWrapper(nn.Module):
    """Exact upstream MAD AutoEncoder bottleneck (mad/model/auto_encoder.py).

    Runs the causal encoder backbone (`StdDense`, `ChordV63`, or `ChordV63_NoPtr`)
    over input_ids, extracts ONLY the final-token hidden vector h[:, -1] (`global_pool='last'`),
    adds sinusoidal decoder positional embeddings (`posemb_sincos_1d`), and decodes
    all positions through MAD's hard-coded 2-layer non-expanding MLP + unembed head.
    """
    def __init__(self, encoder, vocab_size, dim, max_length, posemb_fn):
        super().__init__()
        self.encoder = encoder
        # Drop unused LM head / norm_f / pointer boost so param counts & optimizer are exact.
        self.encoder.head = nn.Identity()
        self.encoder.norm_f = nn.Identity()
        if hasattr(self.encoder, "boost") and self.encoder.boost is not None:
            self.encoder.boost = None
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_length = max_length
        self.register_buffer("dec_position_embeds", posemb_fn(max_length, dim), persistent=False)
        self.decoder = nn.Sequential(
            md.RMSNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            md.RMSNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.unembed = nn.Sequential(
            md.RMSNorm(dim),
            nn.Linear(dim, vocab_size),
        )
        with torch.no_grad():
            for mod in (self.decoder, self.unembed):
                for m in mod.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, mean=0.0, std=0.02)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

    def forward(self, input_ids):
        b, n = input_ids.shape
        st = self.encoder.states(input_ids)
        if isinstance(st, v63.ChordState):
            h = (st.u + st.v) * 0.5
        else:
            h = st[0]
        encoding = h[:, -1]  # [B, dim] single-vector bottleneck
        pos = self.dec_position_embeds[:n].to(device=encoding.device, dtype=encoding.dtype)
        x = encoding.unsqueeze(1) + pos.unsqueeze(0)  # [B, N, dim]
        x = self.decoder(x)
        return self.unembed(x)

    def optimizer_param_groups(self, base_lr, base_wd, use_mup=True):
        if not hasattr(self.encoder, "optimizer_param_groups"):
            decay = [p for p in self.parameters() if p.requires_grad and p.ndim >= 2]
            no_decay = [p for p in self.parameters() if p.requires_grad and p.ndim < 2]
            return [
                {"params": decay, "lr": base_lr, "weight_decay": base_wd, "lr_mult": 1.0},
                {"params": no_decay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0},
            ]
        groups = self.encoder.optimizer_param_groups(base_lr, base_wd, use_mup=use_mup)
        enc_ids = {id(p) for p in self.encoder.parameters()}
        dec_decay, dec_nodecay = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in enc_ids:
                continue
            (dec_decay if p.ndim >= 2 else dec_nodecay).append(p)
        if dec_decay:
            groups.append({"params": dec_decay, "lr": base_lr, "weight_decay": base_wd, "lr_mult": 1.0})
        if dec_nodecay:
            groups.append({"params": dec_nodecay, "lr": base_lr, "weight_decay": 0.0, "lr_mult": 1.0})
        return groups

    def qkvo_parameters(self):
        if hasattr(self.encoder, "qkvo_parameters"):
            return self.encoder.qkvo_parameters()
        return sum(
            md.count_params(b.attn.wq) + md.count_params(b.attn.wk)
            + md.count_params(b.attn.wv) + md.count_params(b.attn.wo)
            for b in self.encoder.blocks
        )


def model_param_stats(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if isinstance(model, MADAutoEncoderWrapper):
        enc = model.encoder
        emb_p = sum(p.numel() for p in enc.emb.parameters() if p.requires_grad)
        body = sum(p.numel() for p in enc.blocks.parameters() if p.requires_grad)
        qkvo = model.qkvo_parameters()
    else:
        emb_p = sum(p.numel() for p in model.emb.parameters() if p.requires_grad)
        body = sum(p.numel() for p in model.blocks.parameters() if p.requires_grad)
        if hasattr(model, "qkvo_parameters"):
            qkvo = model.qkvo_parameters()
        else:
            qkvo = sum(
                md.count_params(b.attn.wq) + md.count_params(b.attn.wk)
                + md.count_params(b.attn.wv) + md.count_params(b.attn.wo)
                for b in model.blocks
            )
    return {"total": int(total), "body": int(body), "emb": int(emb_p), "qkvo": int(qkvo)}


def update_cosine_lr(optimizer, step, total_steps, base_lr, min_lr):
    frac = min(1.0, step / max(1, total_steps))
    scale = 0.5 * (1.0 + math.cos(math.pi * frac))
    cur = min_lr + (base_lr - min_lr) * scale
    for group in optimizer.param_groups:
        group["lr"] = cur * group.get("lr_mult", 1.0)


def eval_micro_and_macro(preds_all, targets_all, vocab_size, ignore_index=-100):
    """Exact micro token accuracy and macro per-present-class recall."""
    mask = targets_all != ignore_index
    if not mask.any():
        return 0.0, 0.0
    p = preds_all[mask]
    t = targets_all[mask]
    micro = float((p == t).float().mean().item())
    # Macro recall over classes with >0 ground-truth samples in test targets
    totals = torch.bincount(t, minlength=vocab_size)
    correct = torch.bincount(t[p == t], minlength=vocab_size)
    present = totals > 0
    macro = float((correct[present].float() / totals[present].float()).mean().item())
    return micro, macro


# ---------------------------------------------------------------------------
# Benchmark 1: Official HazyResearch Zoology MQAR (original_mqar_configs.py)
# ---------------------------------------------------------------------------

def build_zoology_segments(zoology_dir, seed=123, scale=1.0):
    """Build exact upstream Zoology original_mqar_configs.py train & test segments."""
    if str(zoology_dir) not in sys.path:
        sys.path.insert(0, str(zoology_dir))
    from zoology.data.multiquery_ar import MQARConfig

    vocab_size = 8_192
    # Exact upstream original_mqar_configs.py / arxiv24_based_figure2 splits
    train_specs = [
        (64, 4, max(256, int(round(100_000 * scale)))),
        (128, 8, max(256, int(round(20_000 * scale)))),
        (256, 16, max(256, int(round(20_000 * scale)))),
        (256, 32, max(256, int(round(20_000 * scale)))),
        (256, 64, max(256, int(round(20_000 * scale)))),
    ]
    test_specs = [
        (64, 4, 1_000),
        (64, 8, 1_000),
        (64, 16, 1_000),
        (128, 32, 1_000),
        (256, 64, 1_000),
        (512, 128, 1_000),
        (1024, 256, 1_000),
    ]

    # Exact upstream seed-splitting scheme from zoology/data/utils.py
    max_seed = 2 ** 32
    rng_state = np.random.RandomState(seed)
    train_seeds = rng_state.randint(0, max_seed // 2, size=len(train_specs))
    test_seeds = rng_state.randint(max_seed // 2, max_seed, size=len(test_specs))

    t0 = time.time()
    train_segs = []
    for (seq_len, kv, n_ex), s in zip(train_specs, train_seeds):
        torch.manual_seed(int(s))
        cfg = MQARConfig(
            vocab_size=vocab_size, input_seq_len=seq_len, num_examples=n_ex,
            num_kv_pairs=kv, power_a=0.01, random_non_queries=True,
        )
        train_segs.append(cfg.build(seed=int(s)))
    test_segs = []
    for (seq_len, kv, n_ex), s in zip(test_specs, test_seeds):
        torch.manual_seed(int(s))
        cfg = MQARConfig(
            vocab_size=vocab_size, input_seq_len=seq_len, num_examples=n_ex,
            num_kv_pairs=kv, power_a=0.01, random_non_queries=True,
        )
        test_segs.append(cfg.build(seed=int(s)))
    gen_sec = time.time() - t0
    print(f"[Zoology] Generated {sum(len(s) for s in train_segs)} train / "
          f"{sum(len(s) for s in test_segs)} test MQAR examples in {gen_sec:.1f}s", flush=True)
    return {
        "vocab_size": vocab_size,
        "max_len": 1024,
        "train_segments": train_segs,
        "test_segments": test_segs,
        "gen_sec": gen_sec,
    }


def eval_zoology(model, test_segments, batch_size, device, use_amp):
    model.eval()
    per_slice = {}
    all_acc = []
    total_loss, total_batches = 0.0, 0
    with torch.no_grad():
        for seg in test_segments:
            n_ex = len(seg)
            seq_len = int(seg.slices["input_seq_len"])
            kv = int(seg.slices["num_kv_pairs"])
            key = f"N{seq_len}_KV{kv}"
            # Keep peak eval VRAM comfortable at N=1024
            bs = min(batch_size, 32 if seq_len >= 512 else 64)
            ex_accs = []
            for start in range(0, n_ex, bs):
                x = seg.inputs[start:start + bs].to(device, non_blocking=True)
                y = seg.labels[start:start + bs].to(device, non_blocking=True)
                with md.autocast_fp16(use_amp):
                    logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                total_loss += float(loss.item())
                total_batches += 1
                preds = logits.argmax(dim=-1)
                # Exact upstream zoology/train.py compute_metrics per-example accuracy
                for pr, tg in zip(preds, y):
                    m = tg != -100
                    acc = float((pr[m] == tg[m]).float().mean().item())
                    ex_accs.append(acc)
            slice_acc = float(np.mean(ex_accs))
            per_slice[key] = slice_acc
            all_acc.extend(ex_accs)
    in_dist_keys = [k for k in per_slice if k.startswith(("N64_", "N128_", "N256_"))]
    extrap_keys = [k for k in per_slice if k.startswith(("N512_", "N1024_"))]
    return {
        "overall_acc": float(np.mean(all_acc)),
        "in_dist_acc": float(np.mean([per_slice[k] for k in in_dist_keys])),
        "extrap_acc": float(np.mean([per_slice[k] for k in extrap_keys])),
        "loss": total_loss / max(1, total_batches),
        "slices": per_slice,
    }


def run_zoology_arm(model_name, zoo_data, lr, args, device):
    seed_all(args.seed)
    use_amp = device.type == "cuda"
    model = build_lm(
        model_name=model_name,
        vocab_size=zoo_data["vocab_size"],
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        max_len=zoo_data["max_len"],
        tie_embeddings=True,
        window=args.window,
        chunk_size=args.chunk_size,
        delta_solver=args.delta_solver,
        alpha=args.alpha,
    ).to(device)
    pstats = model_param_stats(model)

    # Pre-index homogeneous-length batches matching Zoology's _SyntheticDataset
    batch_index = []
    for seg_i, seg in enumerate(zoo_data["train_segments"]):
        bs = args.zoology_batch_size
        for start in range(0, len(seg), bs):
            batch_index.append((seg_i, start, min(start + bs, len(seg))))
    steps_per_epoch = len(batch_index)
    total_steps = steps_per_epoch * args.zoology_epochs

    groups = make_param_groups(model, lr, args.zoology_wd)
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_eval = None
    best_epoch = -1
    no_improve = 0
    history = []
    global_step = 0
    t0 = time.time()
    rng = random.Random(args.seed)

    for epoch in range(1, args.zoology_epochs + 1):
        model.train()
        order = list(range(steps_per_epoch))
        rng.shuffle(order)
        ep_loss = 0.0
        for idx in order:
            seg_i, s, e = batch_index[idx]
            seg = zoo_data["train_segments"][seg_i]
            x = seg.inputs[s:e].to(device, non_blocking=True)
            y = seg.labels[s:e].to(device, non_blocking=True)
            update_cosine_lr(opt, global_step, total_steps, lr, 0.0)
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
            global_step += 1

        ev = eval_zoology(model, zoo_data["test_segments"], args.zoology_batch_size, device, use_amp)
        ep_sec = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": ep_loss / steps_per_epoch,
            "overall_acc": ev["overall_acc"],
            "in_dist_acc": ev["in_dist_acc"],
            "extrap_acc": ev["extrap_acc"],
            "elapsed_sec": round(ep_sec, 1),
        })
        if best_eval is None or ev["overall_acc"] > best_eval["overall_acc"] + 1e-3:
            best_eval = ev
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
        print(f"  [Zoology {model_name} lr={lr:.1e}] ep {epoch:02d}/{args.zoology_epochs} "
              f"loss={ep_loss/steps_per_epoch:.4f} overall={ev['overall_acc']*100:.2f}% "
              f"(in={ev['in_dist_acc']*100:.2f}%, extrap={ev['extrap_acc']*100:.2f}%) "
              f"[{ep_sec:.1f}s]", flush=True)
        if ev["overall_acc"] >= 0.998:
            print(f"  [Zoology {model_name} lr={lr:.1e}] Early stop at ep {epoch} (>=99.8%)", flush=True)
            break
        if args.zoology_patience > 0 and epoch >= 6 and no_improve >= args.zoology_patience:
            print(f"  [Zoology {model_name} lr={lr:.1e}] Patience stop at ep {epoch}", flush=True)
            break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return {
        "model": model_name,
        "lr": lr,
        "wd": args.zoology_wd,
        "params": pstats,
        "best_epoch": best_epoch,
        "best": best_eval,
        "final": ev,
        "epochs_run": len(history),
        "wall_sec": round(time.time() - t0, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Official MAD-Lab 6-Task Synthetic Suite (athms/mad-lab)
# ---------------------------------------------------------------------------

MAD_TASK_ORDER = [
    "in-context-recall",
    "noisy-in-context-recall",
    "fuzzy-in-context-recall",
    "selective-copying",
    "compression",
    "memorization",
]

# Official hard-stress single-axis changes taken verbatim from configs/tasks/*.yml
MAD_HARD_OVERRIDES = {
    "in-context-recall": ("vocab_size", 128),
    "noisy-in-context-recall": ("frac_noise", 0.8),
    "fuzzy-in-context-recall": ("seq_len", 512),
    "selective-copying": ("num_tokens_to_copy", 64),
    "compression": ("seq_len", 128),
    "memorization": ("vocab_size", 2048),
}


def load_mad_task_specs(mad_dir, include_hard=True):
    specs = []
    for task in MAD_TASK_ORDER:
        cfg_path = Path(mad_dir) / "configs" / "tasks" / f"{task}.yml"
        with open(cfg_path, "r") as f:
            yml = yaml.safe_load(f)
        base = dict(yml["baseline"])
        base.setdefault("num_test_examples", 1_280)
        specs.append({"id": f"{task}__baseline", "task": task, "tier": "baseline", "cfg": base})
        if include_hard and task in MAD_HARD_OVERRIDES:
            k, v = MAD_HARD_OVERRIDES[task]
            assert v in yml["changes"][k], f"Override {k}={v} not in official {task}.yml changes!"
            hard = dict(base)
            hard[k] = v
            specs.append({"id": f"{task}__hard_{k}_{v}", "task": task, "tier": "hard", "cfg": hard})
    return specs


def generate_mad_dataset(task, cfg, mad_instances, seed=12345):
    fn_map = {
        "in-context-recall": mad_instances.generate_in_context_recall_instance,
        "noisy-in-context-recall": mad_instances.generate_noisy_in_context_recall_instance,
        "fuzzy-in-context-recall": mad_instances.generate_fuzzy_in_context_recall_instance,
        "selective-copying": mad_instances.generate_selective_copying_instance,
        "compression": mad_instances.generate_compression_instance,
        "memorization": mad_instances.generate_memorization_instance,
    }
    fn = fn_map[task]
    kv_map = None
    if task == "memorization":
        # Exact upstream mad/configs.py:89-94
        kv_map = mad_instances.generate_kv_map(
            vocab_size=cfg["vocab_size"] - 1, k_motif_size=1, v_motif_size=1, seed=seed
        )

    def make_split(n_examples, is_training, split_seed):
        # Seed BOTH numpy global RNG (used by upstream generate_copying_instance:556)
        # and explicit default_rng (used by all other instance functions).
        np.random.seed(split_seed)
        rng = np.random.default_rng(split_seed)
        # Mirror exact upstream MADConfig defaults (mad/configs.py:34-42) before task overrides
        kw = {
            "vocab_size": 16,
            "seq_len": 128,
            "frac_noise": 0.0,
            "noise_vocab_size": 0,
            "num_tokens_to_copy": 0,
            "k_motif_size": 1,
            "v_motif_size": 1,
            "multi_query": True,
        }
        kw.update(cfg)
        kw.pop("num_train_examples", None)
        kw.pop("num_test_examples", None)
        kw["is_training"] = is_training
        kw["rng"] = rng
        kw["target_ignore_idx"] = -100
        kw["kv_map"] = kv_map
        xs, ys = [], []
        for _ in range(n_examples):
            x, y = fn(**kw)
            xs.append(x)
            ys.append(y)
        return torch.tensor(np.stack(xs), dtype=torch.long), torch.tensor(np.stack(ys), dtype=torch.long)

    t0 = time.time()
    n_train = int(cfg["num_train_examples"])
    n_test = int(cfg.get("num_test_examples", 1_280))
    tr_x, tr_y = make_split(n_train, True, seed)
    te_x, te_y = make_split(n_test, False, seed + 1_000_003)

    # Leakage check mirroring mad/data/dataset.py:19-28
    tr_set = {" ".join(map(str, r)) for r in tr_x.tolist()}
    te_set = {" ".join(map(str, r)) for r in te_x.tolist()}
    leak_frac = 1.0 - (len(te_set - tr_set) / max(1, len(te_set)))
    return {
        "train_x": tr_x, "train_y": tr_y,
        "test_x": te_x, "test_y": te_y,
        "seq_len": int(tr_x.size(1)),
        "vocab_size": int(cfg["vocab_size"]),
        "leak_frac": round(leak_frac, 4),
        "gen_sec": round(time.time() - t0, 2),
    }


def eval_mad(model, test_x, test_y, vocab_size, batch_size, device, use_amp):
    model.eval()
    preds_list = []
    total_loss, n_tok = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(test_x), batch_size):
            x = test_x[start:start + batch_size].to(device, non_blocking=True)
            y = test_y[start:start + batch_size].to(device, non_blocking=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
            mask = y != -100
            cnt = int(mask.sum().item())
            if cnt > 0:
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                       ignore_index=-100, reduction="sum")
                total_loss += float(loss.item())
                n_tok += cnt
            preds_list.append(logits.argmax(dim=-1).cpu())
    preds_all = torch.cat(preds_list, dim=0)
    micro, macro = eval_micro_and_macro(preds_all, test_y, vocab_size, ignore_index=-100)
    mean_loss = total_loss / max(1, n_tok)
    return {
        "micro_acc": micro,
        "macro_acc": macro,
        "loss": mean_loss,
        "ppl": math.exp(min(mean_loss, 50.0)),
    }


def run_mad_arm(model_name, task, data, lr, wd, args, posemb_fn, device):
    seed_all(args.seed)
    use_amp = device.type == "cuda"
    vocab_size = data["vocab_size"]
    seq_len = data["seq_len"]
    max_len = seq_len if task == "compression" else max(seq_len + 16, 64)

    enc = build_lm(
        model_name=model_name,
        vocab_size=vocab_size,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        max_len=max_len,
        tie_embeddings=False,  # Matches mad/model/language_model.py & auto_encoder.py
        window=args.window,
        chunk_size=args.chunk_size,
        delta_solver=args.delta_solver,
        alpha=args.alpha,
    )
    if task == "compression":
        model = MADAutoEncoderWrapper(enc, vocab_size, args.dim, max_len, posemb_fn).to(device)
    else:
        model = enc.to(device)
    pstats = model_param_stats(model)

    n_train = len(data["train_x"])
    bs = min(args.mad_batch_size, n_train)
    if seq_len >= 512:
        bs = min(bs, 64)
    # Match upstream MAD 200 epochs on tiny memorization (256 examples = 2 batches/ep!)
    max_epochs = args.mad_mem_epochs if task == "memorization" else args.mad_epochs
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = steps_per_epoch * max_epochs

    groups = make_param_groups(model, lr, wd)
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = md.make_scaler(use_amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_ev = None
    best_epoch = 0
    no_improve = 0
    global_step = 0
    t0 = time.time()
    gen = torch.Generator().manual_seed(args.seed)

    # Evaluate every epoch on fast tasks, every 2 epochs if seq_len >= 512
    eval_every = 1 if seq_len < 512 else 2
    ev = None
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            x = data["train_x"][idx].to(device, non_blocking=True)
            y = data["train_y"][idx].to(device, non_blocking=True)
            update_cosine_lr(opt, global_step, total_steps, lr, 1e-6)
            opt.zero_grad(set_to_none=True)
            with md.autocast_fp16(use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            global_step += 1

        if (epoch % eval_every == 0) or (epoch == max_epochs):
            ev = eval_mad(model, data["test_x"], data["test_y"], vocab_size, bs, device, use_amp)
            if best_ev is None or ev["micro_acc"] > best_ev["micro_acc"] + 1e-4:
                best_ev = ev
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += eval_every
            if ev["micro_acc"] >= 0.999:
                break
            if args.mad_patience > 0 and epoch >= 20 and no_improve >= args.mad_patience:
                break

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    wall_sec = round(time.time() - t0, 2)
    print(f"  [MAD {task} {model_name} lr={lr:.1e} wd={wd}] best={best_ev['micro_acc']*100:.2f}% "
          f"(macro={best_ev['macro_acc']*100:.2f}%, ep={best_epoch}/{epoch}, {wall_sec:.1f}s)", flush=True)
    return {
        "model": model_name,
        "lr": lr,
        "wd": wd,
        "params": pstats,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best": best_ev,
        "final": ev,
        "wall_sec": wall_sec,
        "peak_vram_mb": round(peak_mb, 1),
    }


def save_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def run_probe(args, device):
    """30-second sanity & timing probe across both upstream repos and all 3 models."""
    print("=== PROBE: Testing upstream imports, shapes, AutoEncoder bottleneck & T4 speed ===", flush=True)
    zoo = build_zoology_segments(args.zoology_dir, seed=123, scale=0.02)
    mad_inst = load_module_from_path("mad_instances", Path(args.mad_dir) / "mad" / "data" / "instances.py")
    mad_pos = load_module_from_path("mad_posemb", Path(args.mad_dir) / "mad" / "model" / "layers" / "featurization" / "posemb.py")
    specs = load_mad_task_specs(args.mad_dir, include_hard=True)
    print(f"Loaded {len(specs)} MAD specs (6 baseline + 6 hard).", flush=True)

    probe_out = {"zoology_probe": {}, "mad_probe": {}}
    # 1. Verify all 6 MAD task generators & shapes
    for sp in specs[:6]:
        cfg = dict(sp["cfg"])
        cfg["num_train_examples"] = 256
        cfg["num_test_examples"] = 128
        ds = generate_mad_dataset(sp["task"], cfg, mad_inst, seed=args.seed)
        probe_out["mad_probe"][sp["task"]] = {
            "train_shape": list(ds["train_x"].shape),
            "test_valid_targets": int((ds["test_y"] != -100).sum().item()),
            "vocab_size": ds["vocab_size"],
            "leak_frac": ds["leak_frac"],
        }
        print(f"  MAD {sp['task']:26s} shape={list(ds['train_x'].shape)} "
              f"test_targets={probe_out['mad_probe'][sp['task']]['test_valid_targets']} "
              f"V={ds['vocab_size']}", flush=True)

    # 2. Measure 10-step timing on Zoology N=256 B=256 AND MAD N=128 B=128 + Compression AE
    use_amp = device.type == "cuda"
    for mname in args.models:
        # Zoology LM
        m = build_lm(mname, 8192, args.dim, args.depth, args.heads, 1024, True,
                     args.window, args.chunk_size, args.delta_solver, args.alpha).to(device)
        pstats = model_param_stats(m)
        x = zoo["train_segments"][2].inputs[:args.zoology_batch_size].to(device)
        y = zoo["train_segments"][2].labels[:args.zoology_batch_size].to(device)
        opt = torch.optim.AdamW(make_param_groups(m, 3e-3, 0.1))
        scaler = md.make_scaler(use_amp)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with md.autocast_fp16(use_amp):
                loss = F.cross_entropy(m(x).float().reshape(-1, 8192), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            with md.autocast_fp16(use_amp):
                loss = F.cross_entropy(m(x).float().reshape(-1, 8192), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_zoo_256 = (time.time() - t0) * 100.0

        # MAD compression AutoEncoder forward/backward check
        enc = build_lm(mname, 16, args.dim, args.depth, args.heads, 32, False,
                       args.window, args.chunk_size, args.delta_solver, args.alpha)
        ae = MADAutoEncoderWrapper(enc, 16, args.dim, 32, mad_pos.posemb_sincos_1d).to(device)
        xc = torch.randint(0, 16, (128, 32), device=device)
        with md.autocast_fp16(use_amp):
            out = ae(xc)
            loss_c = F.cross_entropy(out.float().reshape(-1, 16), xc.reshape(-1))
        loss_c.backward()
        assert out.shape == (128, 32, 16)

        probe_out["zoology_probe"][mname] = {
            "params": pstats,
            "ms_per_step_B256_N256": round(ms_zoo_256, 1),
            "est_sec_per_full_zoo_epoch": round((ms_zoo_256 / 1000.0) * 500.0, 1),
            "ae_params": model_param_stats(ae),
        }
        print(f"  {mname:15s} params={pstats} B256/N256={ms_zoo_256:.1f}ms/step "
              f"(AE_ok, AE_total={probe_out['zoology_probe'][mname]['ae_params']['total']})", flush=True)
    return probe_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zoology-dir", type=str, default="/content/zoology")
    p.add_argument("--mad-dir", type=str, default="/content/mad-lab")
    p.add_argument("--suite", choices=("probe", "zoology", "mad", "all"), default="all")
    p.add_argument("--models", nargs="+", default=["StdDense", "ChordV63", "ChordV63_NoPtr"],
                   choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--window", type=int, default=24)
    p.add_argument("--chunk-size", type=int, default=32)
    p.add_argument("--delta-solver", choices=("triangular", "doubling"), default="triangular")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=12345)

    # Zoology MQAR hyperparameters
    p.add_argument("--zoology-scale", type=float, default=1.0)
    p.add_argument("--zoology-epochs", type=int, default=16)
    p.add_argument("--zoology-patience", type=int, default=4)
    p.add_argument("--zoology-batch-size", type=int, default=256)
    p.add_argument("--zoology-lrs", nargs="+", type=float, default=[3e-3, 1e-2])
    p.add_argument("--zoology-wd", type=float, default=0.1)

    # MAD-Lab hyperparameters
    p.add_argument("--mad-epochs", type=int, default=80)
    p.add_argument("--mad-mem-epochs", type=int, default=200)
    p.add_argument("--mad-patience", type=int, default=16)
    p.add_argument("--mad-batch-size", type=int, default=128)
    p.add_argument("--mad-lrs", nargs="+", type=float, default=[1e-3, 3e-3])
    p.add_argument("--mad-wd", type=float, default=0.0)
    p.add_argument("--mad-include-hard", action="store_true", default=False)
    p.add_argument("--mad-tasks", nargs="+", default=None, choices=MAD_TASK_ORDER)

    p.add_argument("--out", type=str, default="/content/results_hazy_v63.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "chord_sha": git_sha(REPO_ROOT),
        "zoology_sha": git_sha(args.zoology_dir),
        "mad_sha": git_sha(args.mad_dir),
        "config": vars(args),
    }
    print(f"HazyResearch Yardstick | {meta['gpu_name']} | chord={meta['chord_sha'][:8]} "
          f"zoology={meta['zoology_sha'][:8]} mad={meta['mad_sha'][:8]}", flush=True)

    if args.suite == "probe":
        res = {"meta": meta, "probe": run_probe(args, device)}
        save_json(args.out, res)
        return

    out = {"meta": meta, "zoology": {}, "mad": {}}
    if os.path.exists(args.out):
        try:
            with open(args.out) as f:
                prev = json.load(f)
            if isinstance(prev, dict):
                out["zoology"] = prev.get("zoology", {})
                out["mad"] = prev.get("mad", {})
        except Exception:
            pass

    if args.suite in ("zoology", "all"):
        print("\n================ SUITE 1: HAZYRESEARCH ZOOLOGY MQAR ================", flush=True)
        zoo_data = build_zoology_segments(args.zoology_dir, seed=123, scale=args.zoology_scale)
        out["zoology"]["meta"] = {
            "vocab_size": zoo_data["vocab_size"],
            "train_examples": int(sum(len(s) for s in zoo_data["train_segments"])),
            "test_examples": int(sum(len(s) for s in zoo_data["test_segments"])),
            "gen_sec": round(zoo_data["gen_sec"], 2),
        }
        runs = out["zoology"].setdefault("runs", {})
        best_by_model = out["zoology"].setdefault("best_by_model", {})
        for mname in args.models:
            m_runs = []
            for lr in args.zoology_lrs:
                r = run_zoology_arm(mname, zoo_data, lr, args, device)
                m_runs.append(r)
                runs[f"{mname}__lr{lr:.1e}"] = r
                save_json(args.out, out)
            best_r = max(m_runs, key=lambda r: r["best"]["overall_acc"])
            best_by_model[mname] = {
                "best_lr": best_r["lr"],
                "params": best_r["params"],
                "overall_acc": best_r["best"]["overall_acc"],
                "in_dist_acc": best_r["best"]["in_dist_acc"],
                "extrap_acc": best_r["best"]["extrap_acc"],
                "slices": best_r["best"]["slices"],
                "wall_sec": best_r["wall_sec"],
                "peak_vram_mb": best_r["peak_vram_mb"],
            }
            save_json(args.out, out)

    if args.suite in ("mad", "all"):
        print("\n================ SUITE 2: MAD-LAB 6-TASK SUITE ================", flush=True)
        mad_inst = load_module_from_path("mad_instances", Path(args.mad_dir) / "mad" / "data" / "instances.py")
        mad_pos = load_module_from_path("mad_posemb", Path(args.mad_dir) / "mad" / "model" / "layers" / "featurization" / "posemb.py")
        specs = load_mad_task_specs(args.mad_dir, include_hard=args.mad_include_hard)
        if args.mad_tasks:
            specs = [s for s in specs if s["task"] in args.mad_tasks]

        tasks_out = out["mad"].setdefault("tasks", {})
        for sp in specs:
            sid, task, tier, cfg = sp["id"], sp["task"], sp["tier"], sp["cfg"]
            print(f"\n--- MAD {sid} ({cfg}) ---", flush=True)
            ds = generate_mad_dataset(task, cfg, mad_inst, seed=args.seed)
            t_entry = tasks_out.setdefault(sid, {
                "task": task,
                "tier": tier,
                "cfg": cfg,
                "seq_len": ds["seq_len"],
                "vocab_size": ds["vocab_size"],
                "leak_frac": ds["leak_frac"],
                "gen_sec": ds["gen_sec"],
                "runs": {},
                "best_by_model": {},
            })
            for mname in args.models:
                m_runs = []
                for lr in args.mad_lrs:
                    r = run_mad_arm(mname, task, ds, lr, args.mad_wd, args, mad_pos.posemb_sincos_1d, device)
                    m_runs.append(r)
                    t_entry["runs"][f"{mname}__lr{lr:.1e}"] = r
                    save_json(args.out, out)
                best_r = max(m_runs, key=lambda r: r["best"]["micro_acc"])
                t_entry["best_by_model"][mname] = {
                    "best_lr": best_r["lr"],
                    "params": best_r["params"],
                    "micro_acc": best_r["best"]["micro_acc"],
                    "macro_acc": best_r["best"]["macro_acc"],
                    "loss": best_r["best"]["loss"],
                    "best_epoch": best_r["best_epoch"],
                    "epochs_run": best_r["epochs_run"],
                    "wall_sec": best_r["wall_sec"],
                    "peak_vram_mb": best_r["peak_vram_mb"],
                }
                save_json(args.out, out)

        # Aggregate baseline, hard, and combined 6-task MAD averages
        summary = {}
        for mname in args.models:
            base_scores = [t["best_by_model"][mname]["micro_acc"]
                           for t in tasks_out.values()
                           if t["tier"] == "baseline" and mname in t["best_by_model"]]
            hard_scores = [t["best_by_model"][mname]["micro_acc"]
                           for t in tasks_out.values()
                           if t["tier"] == "hard" and mname in t["best_by_model"]]
            all_scores = base_scores + hard_scores
            summary[mname] = {
                "baseline_avg": float(np.mean(base_scores)) if base_scores else None,
                "hard_avg": float(np.mean(hard_scores)) if hard_scores else None,
                "combined_avg": float(np.mean(all_scores)) if all_scores else None,
                "per_task_baseline": {
                    t["task"]: t["best_by_model"][mname]["micro_acc"]
                    for t in tasks_out.values()
                    if t["tier"] == "baseline" and mname in t["best_by_model"]
                },
                "per_task_hard": {
                    t["task"]: t["best_by_model"][mname]["micro_acc"]
                    for t in tasks_out.values()
                    if t["tier"] == "hard" and mname in t["best_by_model"]
                },
            }
        out["mad"]["summary"] = summary
        save_json(args.out, out)
        print("\n=== MAD SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
