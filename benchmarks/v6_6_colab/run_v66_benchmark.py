# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6 Comprehensive Text + Image Evaluation & Megakernel V4 Benchmark Suite.

Stages:
  A  : Lean-to-PyTorch + Optimizer + DenseMM + Megakernel V4 (CUDA) invariant & regression gate
  B  : Long-span cross-image memory retention (64 / 256 / 1024 fine patches):
       ChordV66_Polar vs ChordV66_Unprotected vs StdDenseMM_Fine vs StdDenseMM_Summary
  C1 : Spatial fine-detail grounding:
       - C1a: Diagnostic swapped-chart 64x64 (256 fine patches) spatial VQA with counterfactual swap
              and SemanticEvidenceHead evidence-address recall / conditional accuracy
       - C1b: Real-image CIFAR-10 2x2 mosaic (64x64, 256 fine patches) compositional spatial VQA
  C2 : Real public multimodal + text benchmarks & Polar vs AdamW head-to-head:
       - C2a: Public HuggingFace `derek-thomas/ScienceQA` (image-bearing subset) VQA
       - C2b: Pure-text MQAR + TinyStories prose parity & Clos-3 Polar vs AdamW optimizer audit
  D  : Identical-weights Dense vs Certified Paged semantic retrieval crossover (N=512..4096)
       + Megakernel V4 vs PyTorch vs StdDenseMM training throughput & peak VRAM (N=512..4096)

Run `--smoke` for a fast offline CPU end-to-end verification, or `--stages A,B,C1,C2,D` on GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V64_DIR = REPO_ROOT / "benchmarks" / "v6_4_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V64_DIR, V65_DIR, V66_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_dense as md  # noqa: E402
import models_dense_mm as dmm  # noqa: E402
import optim_chord_v66 as opt66  # noqa: E402


# ---------------------------------------------------------------------------
# Utilities: determinism, FLOPs / active-param / optimizer-state accounting
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def count_active_params(model: nn.Module, multimodal: bool = True) -> dict[str, int]:
    """Transparently report total AND active parameters (Astra R3 §9 requirement)."""
    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    if isinstance(model, dmm.StdDenseMM) and model.vision_stem is not None:
        if not multimodal:
            inactive += sum(p.numel() for p in model.vision_stem.parameters())
            if model.fine_to_model is not None:
                inactive += sum(p.numel() for p in model.fine_to_model.parameters())
        else:
            if model.use_fine_patches:
                # Summary cross-attention / projection in vision_stem is unused in fine_patches mode
                vs = model.vision_stem
                for attr in ("summary_queries", "summary_q", "summary_kv", "summary_proj"):
                    mod = getattr(vs, attr, None)
                    if isinstance(mod, nn.Parameter):
                        inactive += mod.numel()
                    elif isinstance(mod, nn.Module):
                        inactive += sum(p.numel() for p in mod.parameters())
    elif isinstance(model, v66.ChordV66) and model.vision_stem is not None and not multimodal:
        inactive += sum(p.numel() for p in model.vision_stem.parameters())
    return {
        "total_params": int(total),
        "active_params": int(total - inactive),
        "inactive_params": int(inactive),
    }


def estimate_backbone_flops_per_example(
    model: nn.Module,
    n_text: int,
    n_fine_patches: int = 0,
    n_queries: int | None = None,
) -> dict[str, float]:
    """Analytical forward-pass FLOPs (2 * MACs) for backbone + semantic readout."""
    if isinstance(model, dmm.StdDenseMM):
        n_img = n_fine_patches if model.use_fine_patches else (
            model.vision_stem.n_summary if (model.vision_stem is not None and n_fine_patches > 0) else 0
        )
        n_seq = n_text + n_img
        d = model.dim
        L = model.depth
        hid = model.blocks[0].ffn.gate.out_features
        # QKV (3 d^2) + Wo (d^2) + SwiGLU (3 d * hid) = 2 * n * (4 d^2 + 3 d hid)
        linear_f = 2.0 * L * n_seq * (4.0 * d * d + 3.0 * d * hid)
        # Dense causal/event attention: 2 * L * 2 * n^2 * d (QK^T + AV)
        attn_f = 4.0 * L * (n_seq ** 2) * d
        return {
            "backbone_seq_len": float(n_seq),
            "fwd_mflops": float((linear_f + attn_f) / 1e6),
            "attn_mflops": float(attn_f / 1e6),
        }
    elif isinstance(model, v66.ChordV66):
        n_img = model.vision_stem.n_summary if (model.vision_stem is not None and n_fine_patches > 0) else 0
        n_seq = n_text + n_img
        d = model.dim
        L = model.depth
        w = model.window
        # Clos-3 linear FLOPs: exact active weight count per token * 2
        blk0 = model.blocks[0]
        clos_macs = 0
        for lin in (blk0.mixer.wqkv, blk0.mixer.wo, blk0.ffn.gate_up, blk0.ffn.down):
            if hasattr(lin, "legs"):
                # 3 legs: each leg has active multiplies proportional to its block matrix size
                clos_macs += sum(p.numel() for p in lin.parameters())
            else:
                clos_macs += lin.in_features * lin.out_features
        linear_f = 2.0 * L * n_seq * clos_macs
        # Window O(N*W*d) + Delta O(N*d*d_head)
        d_head = d // model.n_heads
        win_delta_f = 4.0 * L * n_seq * (min(n_seq, w) * d + d * d_head)
        # Terminal semantic head O(Q * (N + P) * K * d_mem)
        sem_f = 0.0
        if model.semantic_head is not None:
            q_cnt = n_seq if n_queries is None else n_queries
            m_tot = n_seq + n_fine_patches
            sem_f = 4.0 * q_cnt * m_tot * model.semantic_head.k_reads * model.semantic_head.d_mem
        return {
            "backbone_seq_len": float(n_seq),
            "fwd_mflops": float((linear_f + win_delta_f + sem_f) / 1e6),
            "attn_mflops": float((win_delta_f + sem_f) / 1e6),
        }
    return {"backbone_seq_len": float(n_text), "fwd_mflops": 0.0, "attn_mflops": 0.0}


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    """Measure exact persistent optimizer state bytes & Clos-3 leg state bytes."""
    total_b = 0
    for st in optimizer.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                total_b += v.numel() * v.element_size()
    return {"state_bytes": int(total_b), "state_kb": round(total_b / 1024.0, 2)}


def make_optimizer(
    model: nn.Module,
    kind: str,
    lr: float,
    wd: float = 0.01,
    use_mup: bool = True,
) -> torch.optim.Optimizer:
    if kind == "polar":
        if isinstance(model, v66.ChordV66):
            groups = model.optimizer_param_groups(base_lr=lr, base_wd=wd, use_mup=use_mup, use_polar=True)
        else:
            groups = opt66.build_v66_param_groups(model, base_lr=lr, base_wd=wd, use_mup=use_mup, use_polar=True)
        return opt66.ChordClosPolarOptim(groups, lr=lr, weight_decay=wd, use_polar=True, ns_steps=7, polar_lr_scale=0.35)
    elif kind == "adamw_v66":
        if isinstance(model, v66.ChordV66):
            groups = model.optimizer_param_groups(base_lr=lr, base_wd=wd, use_mup=use_mup, use_polar=False)
        else:
            groups = opt66.build_v66_param_groups(model, base_lr=lr, base_wd=wd, use_mup=use_mup, use_polar=False)
        return opt66.ChordClosPolarOptim(groups, lr=lr, weight_decay=wd, use_polar=False)
    else:
        decay, nodecay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or "emb" in name.lower():
                nodecay.append(p)
            else:
                decay.append(p)
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )


def maybe_enable_mk_v4(model: nn.Module, optimizer: torch.optim.Optimizer | None, use_mk: bool, device: torch.device) -> bool:
    if not use_mk or device.type != "cuda" or not isinstance(model, v66.ChordV66):
        return False
    import cuda_chord_v66_megakernel_v4 as mk4
    mk4.enable_chord_v66_megakernel(model, optimizer=optimizer if isinstance(optimizer, opt66.ChordClosPolarOptim) else None)
    return True


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    if isinstance(optimizer, opt66.ChordClosPolarOptim):
        opt66.update_scheduled_lr_and_wd(optimizer, lr)
    else:
        for g in optimizer.param_groups:
            g["lr"] = lr


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Stage A: Invariant & Regression Gate
# ---------------------------------------------------------------------------

def run_stage_a(device: torch.device, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE A: Lean-to-PyTorch + Optimizer + DenseMM + Megakernel V4 Gate ===", flush=True)
    res: dict[str, Any] = {}
    t0 = time.perf_counter()
    res["models_chord_v66"] = v66._self_test()
    print(f"  [PASS] models_chord_v66._self_test ({time.perf_counter() - t0:.1f}s)", flush=True)
    t1 = time.perf_counter()
    res["optim_chord_v66"] = opt66._self_test()
    print(f"  [PASS] optim_chord_v66._self_test ({time.perf_counter() - t1:.1f}s)", flush=True)
    t2 = time.perf_counter()
    res["models_dense_mm"] = dmm._self_test()
    print(f"  [PASS] models_dense_mm._self_test ({time.perf_counter() - t2:.1f}s)", flush=True)
    if device.type == "cuda" and use_mk:
        import cuda_chord_v66_megakernel_v4 as mk4
        t3 = time.perf_counter()
        res["megakernel_v4"] = mk4.run_self_test()
        print(f"  [PASS] megakernel_v4.run_self_test ({time.perf_counter() - t3:.1f}s)", flush=True)
    else:
        res["megakernel_v4"] = "skipped_non_cuda"
    return res


# ---------------------------------------------------------------------------
# Stage B: Long-Span Cross-Image Memory Retention (64 / 256 / 1024 patches)
# ---------------------------------------------------------------------------

def sample_cross_image_batch(
    batch_size: int,
    n_facts: int,
    img_size: int,
    n_keys: int,
    n_vals: int,
    device: torch.device,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `[prefix_kv_facts | distractor_image | query_key]` -> target value token.

    Vocab layout:
      0           : BOS
      1           : QUERY marker
      2..2+K-1    : Keys
      2+K..2+K+V-1: Values
    """
    key_off = 2
    val_off = 2 + n_keys
    pre = torch.zeros((batch_size, 1 + 2 * n_facts), dtype=torch.long)
    suf = torch.zeros((batch_size, 2), dtype=torch.long)
    targets = torch.zeros((batch_size,), dtype=torch.long)

    for b in range(batch_size):
        ks = torch.randperm(n_keys, generator=rng)[:n_facts] + key_off
        vs = torch.randint(0, n_vals, (n_facts,), generator=rng) + val_off
        pre[b, 0] = 0
        pre[b, 1::2] = ks
        pre[b, 2::2] = vs
        q_idx = int(torch.randint(0, n_facts, (1,), generator=rng).item())
        suf[b, 0] = 1
        suf[b, 1] = ks[q_idx]
        targets[b] = vs[q_idx]

    # Rich high-variance natural-like distractor image (colored gradients + random blocks)
    imgs = torch.randn((batch_size, 3, img_size, img_size), generator=rng) * 0.7
    return pre.to(device), imgs.to(device), suf.to(device), targets.to(device)


def run_stage_b(device: torch.device, smoke: bool, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE B: Cross-Image Long-Span Memory Retention (64 / 256 / 1024 patches) ===", flush=True)
    n_keys, n_vals, n_facts = 32, 32, 6
    vocab = 2 + n_keys + n_vals  # 66
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 8 if smoke else 16
    train_img = 16 if smoke else 32  # 16 fine patches (smoke) or 64 fine patches (GPU)
    eval_sizes = [16, 32] if smoke else [32, 64, 128]  # 64, 256, 1024 fine patches on GPU!
    steps = 12 if smoke else 350
    batch_size = 8 if smoke else 32
    eval_batches = 2 if smoke else 8
    max_len = 256 if smoke else 1280
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar", "chord", 1, "polar"),
        ("ChordV66_Unprotected", "chord", 0, "polar"),
        ("StdDenseMM_Fine", "dense_fine", 0, "adamw"),
        ("StdDenseMM_Summary", "dense_summary", 0, "adamw"),
    ]
    out: dict[str, Any] = {"config": {"dim": dim, "depth": depth, "n_facts": n_facts, "train_img": train_img, "eval_sizes": eval_sizes, "steps": steps}}

    for arm_name, kind, n_prot, opt_kind in arms:
        seed_all(42)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=n_prot,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=32 if smoke else 64, semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=max_len,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                use_fine_patches=(kind == "dense_fine"),
            ).to(device)

        base_lr = 1.5e-3
        optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
        mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(1001)
        reset_peak_mem(device)
        t_start = time.perf_counter()
        last_loss = 0.0
        for step in range(steps):
            set_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
            pre, imgs, suf, tgt = sample_cross_image_batch(batch_size, n_facts, train_img, n_keys, n_vals, device, rng)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if isinstance(model, v66.ChordV66):
                    logits = model.forward_multimodal(pre, imgs, suf, positions=-1)
                else:
                    logits, _ = model.forward_multimodal(pre, imgs, suf, positions=-1)
                loss = F.cross_entropy(logits.float(), tgt)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            last_loss = float(loss.item())

        sync_device(device)
        train_sec = time.perf_counter() - t_start
        train_vram = peak_mem_mb(device)
        fallbacks = model.get_reversible_fallbacks() if isinstance(model, v66.ChordV66) else 0

        # Evaluate retention across image patch counts (in-dist AND larger image spans!)
        model.eval()
        eval_by_patches: dict[str, Any] = {}
        for img_sz in eval_sizes:
            n_patches = (img_sz // 4) ** 2
            erng = torch.Generator().manual_seed(9000 + img_sz)
            correct, total = 0, 0
            eval_bs = batch_size if n_patches <= 256 else max(4, batch_size // 4)
            t_ev = time.perf_counter()
            with torch.no_grad():
                for _ in range(eval_batches):
                    pre, imgs, suf, tgt = sample_cross_image_batch(eval_bs, n_facts, img_sz, n_keys, n_vals, device, erng)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        if isinstance(model, v66.ChordV66):
                            logits = model.forward_multimodal(pre, imgs, suf, positions=-1)
                        else:
                            logits, _ = model.forward_multimodal(pre, imgs, suf, positions=-1)
                    pred = logits.argmax(dim=-1)
                    correct += int((pred == tgt).sum().item())
                    total += int(tgt.numel())
            sync_device(device)
            ev_ms = (time.perf_counter() - t_ev) * 1000.0 / eval_batches
            flops = estimate_backbone_flops_per_example(model, n_text=1 + 2 * n_facts + 2, n_fine_patches=n_patches, n_queries=1)
            eval_by_patches[f"patches_{n_patches}"] = {
                "img_size": img_sz,
                "acc": round(correct / max(1, total), 4),
                "eval_ms_per_batch": round(ev_ms, 2),
                **flops,
            }

        arm_res = {
            **count_active_params(model, multimodal=True),
            "mk_v4_enabled": mk_active,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / steps, 2),
            "final_train_loss": round(last_loss, 4),
            "peak_vram_mb": round(train_vram, 2),
            "reversible_fallbacks": fallbacks,
            "eval": eval_by_patches,
        }
        out[arm_name] = arm_res
        summary_accs = {k: v["acc"] for k, v in eval_by_patches.items()}
        print(f"  {arm_name:22s} | loss={last_loss:.3f} | ms/step={arm_res['ms_per_step']:6.1f} | VRAM={train_vram:6.1f}MB | accs={summary_accs}", flush=True)
        del model, optim
        reset_peak_mem(device)
    return out


# ---------------------------------------------------------------------------
# Stage C1a: Diagnostic Swapped-Chart Fine Spatial Grounding (64x64 = 256 patches)
# ---------------------------------------------------------------------------

def _make_chart_palette() -> torch.Tensor:
    # 8 distinct RGB colors + high-contrast luminance patterns so each 4x4 patch is crisp
    return torch.tensor([
        [1.0, -1.0, -1.0],   # 0: red
        [-1.0, 1.0, -1.0],   # 1: green
        [-1.0, -1.0, 1.0],   # 2: blue
        [1.0, 1.0, -1.0],    # 3: yellow
        [1.0, -1.0, 1.0],    # 4: magenta
        [-1.0, 1.0, 1.0],    # 5: cyan
        [1.0, 0.2, -0.8],    # 6: orange
        [0.9, 0.9, 0.9],     # 7: white
    ], dtype=torch.float32)


def sample_swapped_chart_batch(
    batch_size: int,
    grid_n: int,
    cell_px: int,
    device: torch.device,
    rng: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Synthesize a `grid_n x grid_n` spatial chart (`grid_n*cell_px` square image).

    Each cell has a random class `c in [0, 8)` painted cleanly onto a dark grid background,
    with ONE small high-contrast marker patch at the cell center. The query asks for
    `(row, col)` -> class `c`. Also builds a counterfactual swapped image where cell
    `(r, c)` swaps colors with a distinct cell `(r2, c2)` to test true visual grounding!
    """
    n_cls = 8
    pal = _make_chart_palette()
    img_sz = grid_n * cell_px
    patch_sz = 4
    p_per_side = img_sz // patch_sz
    p_per_cell = cell_px // patch_sz

    imgs = torch.full((batch_size, 3, img_sz, img_sz), -0.6, dtype=torch.float32)
    imgs_swap = imgs.clone()
    # Vocab: 0=BOS, 1=ROW_TAG, 2..2+grid_n-1=row, 2+grid_n=COL_TAG, ..., classes at cls_off..cls_off+7
    row_off = 2
    col_off = row_off + grid_n + 1
    cls_off = col_off + grid_n + 1
    suf = torch.zeros((batch_size, 5), dtype=torch.long)
    tgt = torch.zeros((batch_size,), dtype=torch.long)
    tgt_swap = torch.zeros((batch_size,), dtype=torch.long)
    cell_patch_mask = torch.zeros((batch_size, p_per_side * p_per_side), dtype=torch.bool)

    for b in range(batch_size):
        grid_cls = torch.randint(0, n_cls, (grid_n, grid_n), generator=rng)
        qr = int(torch.randint(0, grid_n, (1,), generator=rng).item())
        qc = int(torch.randint(0, grid_n, (1,), generator=rng).item())
        # Pick another cell with a strictly different class for counterfactual swap
        sr, sc = (qr + 1) % grid_n, (qc + 1) % grid_n
        if int(grid_cls[sr, sc].item()) == int(grid_cls[qr, qc].item()):
            grid_cls[sr, sc] = (grid_cls[qr, qc] + 1) % n_cls

        grid_swap = grid_cls.clone()
        grid_swap[qr, qc], grid_swap[sr, sc] = grid_cls[sr, sc].item(), grid_cls[qr, qc].item()

        for g_src, dst in ((grid_cls, imgs), (grid_swap, imgs_swap)):
            for r in range(grid_n):
                for c in range(grid_n):
                    col_vec = pal[int(g_src[r, c].item())].view(3, 1, 1)
                    y0, x0 = r * cell_px + 1, c * cell_px + 1
                    y1, x1 = (r + 1) * cell_px - 1, (c + 1) * cell_px - 1
                    dst[b, :, y0:y1, x0:x1] = col_vec

        # Build fine-patch mask covering cell (qr, qc)
        for pr in range(qr * p_per_cell, (qr + 1) * p_per_cell):
            for pc in range(qc * p_per_cell, (qc + 1) * p_per_cell):
                cell_patch_mask[b, pr * p_per_side + pc] = True

        suf[b, 0] = 0
        suf[b, 1] = 1
        suf[b, 2] = row_off + qr
        suf[b, 3] = row_off + grid_n  # COL_TAG
        suf[b, 4] = col_off + qc
        tgt[b] = cls_off + int(grid_cls[qr, qc].item())
        tgt_swap[b] = cls_off + int(grid_swap[qr, qc].item())

    return {
        "imgs": imgs.to(device),
        "imgs_swap": imgs_swap.to(device),
        "suf": suf.to(device),
        "tgt": tgt.to(device),
        "tgt_swap": tgt_swap.to(device),
        "cell_patch_mask": cell_patch_mask.to(device),
        "vocab": cls_off + n_cls,
        "cls_off": cls_off,
        "n_cls": n_cls,
    }


def run_stage_c1a(device: torch.device, smoke: bool, use_mk: bool) -> tuple[dict[str, Any], v66.ChordV66 | None]:
    print("\n=== STAGE C1a: Swapped-Chart Fine Spatial Grounding (256 fine patches) ===", flush=True)
    grid_n = 4
    cell_px = 4 if smoke else 16   # 16x16 (16 patches) smoke, 64x64 (256 fine patches!) on GPU
    n_patches = (grid_n * cell_px // 4) ** 2
    vocab = 2 + grid_n + 1 + grid_n + 1 + 8  # 20
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 8 if smoke else 16
    steps = 15 if smoke else 400
    batch_size = 8 if smoke else 32
    eval_batches = 2 if smoke else 10
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar", "chord", "polar"),
        ("StdDenseMM_Fine", "dense_fine", "adamw"),
        ("StdDenseMM_Summary", "dense_summary", "adamw"),
    ]
    out: dict[str, Any] = {
        "config": {"grid_n": grid_n, "img_size": grid_n * cell_px, "n_fine_patches": n_patches, "n_summary": n_summary, "steps": steps}
    }
    trained_chord: v66.ChordV66 | None = None

    for arm_name, kind, opt_kind in arms:
        seed_all(77)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=32 if smoke else 64, semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=320,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                use_fine_patches=(kind == "dense_fine"),
            ).to(device)

        base_lr = 1.5e-3
        optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
        mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(2001)
        reset_peak_mem(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(steps):
            set_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
            batch = sample_swapped_chart_batch(batch_size, grid_n, cell_px, device, rng)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if isinstance(model, v66.ChordV66):
                    logits = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                else:
                    logits, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                loss = F.cross_entropy(logits.float(), batch["tgt"])
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            last_loss = float(loss.item())

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)

        # Evaluate accuracy, counterfactual swap accuracy, AND evidence-address recall!
        model.eval()
        erng = torch.Generator().manual_seed(7777)
        tot = corr = corr_swap = both_flip = 0
        ev_hits = ev_hit_corr = 0
        ev_mass_sum = 0.0
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = sample_swapped_chart_batch(batch_size, grid_n, cell_px, device, erng)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        la, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
                        lb = model.forward_multimodal(None, batch["imgs_swap"], batch["suf"], positions=-1)
                    else:
                        la, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                        lb, _ = model.forward_multimodal(None, batch["imgs_swap"], batch["suf"], positions=-1)
                        aux = None
                pa = la.argmax(dim=-1)
                pb = lb.argmax(dim=-1)
                ok_a = (pa == batch["tgt"])
                ok_b = (pb == batch["tgt_swap"])
                corr += int(ok_a.sum().item())
                corr_swap += int(ok_b.sum().item())
                both_flip += int((ok_a & ok_b).sum().item())
                tot += int(batch["tgt"].numel())

                if aux is not None and "weights" in aux and aux.get("n_fine", 0) > 0:
                    # w_fine: [B, K, 1, n_fine] -> max over heads gives strongest head addressing
                    n_f = int(aux["n_fine"])
                    w_fine = aux["weights"][:, :, 0, :n_f]  # [B, K, n_fine]
                    # Sum mass on ground-truth cell per head, take max over heads
                    cmask = batch["cell_patch_mask"].float().unsqueeze(1)  # [B, 1, n_fine]
                    cell_mass = (w_fine * cmask).sum(dim=-1).max(dim=-1).values  # [B]
                    ev_mass_sum += float(cell_mass.sum().item())
                    # Top-1 attended fine patch of ANY head lands inside the ground-truth cell
                    top_idx = w_fine.argmax(dim=-1)  # [B, K]
                    hit = batch["cell_patch_mask"].gather(1, top_idx).any(dim=-1)  # [B]
                    ev_hits += int(hit.sum().item())
                    ev_hit_corr += int((hit & ok_a).sum().item())

        flops = estimate_backbone_flops_per_example(model, n_text=5, n_fine_patches=n_patches, n_queries=1)
        arm_res = {
            **count_active_params(model, multimodal=True),
            **flops,
            "mk_v4_enabled": mk_active,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / steps, 2),
            "final_train_loss": round(last_loss, 4),
            "peak_vram_mb": round(vram, 2),
            "val_acc": round(corr / max(1, tot), 4),
            "swap_acc": round(corr_swap / max(1, tot), 4),
            "counterfactual_both_acc": round(both_flip / max(1, tot), 4),
        }
        if kind == "chord":
            arm_res["evidence_address_recall_top1"] = round(ev_hits / max(1, tot), 4)
            arm_res["evidence_cond_acc_given_hit"] = round(ev_hit_corr / max(1, ev_hits), 4) if ev_hits > 0 else 0.0
            arm_res["evidence_mean_gt_cell_mass"] = round(ev_mass_sum / max(1, tot), 4)
            trained_chord = model
        else:
            del model
        out[arm_name] = arm_res
        print(
            f"  {arm_name:22s} | acc={arm_res['val_acc']:.4f} | swap_both={arm_res['counterfactual_both_acc']:.4f} "
            f"| seq={int(arm_res['backbone_seq_len'])} | MFLOPs={arm_res['fwd_mflops']:.1f} | VRAM={vram:.1f}MB",
            flush=True,
        )
        del optim
        reset_peak_mem(device)
    return out, trained_chord


# ---------------------------------------------------------------------------
# Stage C1b: Real-Image CIFAR-10 2x2 Spatial Grid VQA (64x64 -> 256 fine patches)
# ---------------------------------------------------------------------------

def _load_cifar10_tensors(data_dir: Path, smoke: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load real CIFAR-10 `(train_x, train_y, test_x, test_y)` normalized to `[-1, 1]`.

    In `--smoke` mode (offline CPU), synthesizes a compact 10-class structured texture dataset
    so the full pipeline can be smoke-tested without network access.
    """
    if smoke:
        rng = torch.Generator().manual_seed(314)
        n_tr, n_te = 200, 80
        # 10 distinct frequency/color patterns at 16x16
        sz = 16
        pal = torch.randn(10, 3, sz, sz, generator=rng) * 0.8
        tr_y = torch.randint(0, 10, (n_tr,), generator=rng)
        te_y = torch.randint(0, 10, (n_te,), generator=rng)
        tr_x = pal[tr_y] + 0.15 * torch.randn(n_tr, 3, sz, sz, generator=rng)
        te_x = pal[te_y] + 0.15 * torch.randn(n_te, 3, sz, sz, generator=rng)
        return tr_x, tr_y, te_x, te_y, "synthetic_smoke_cifar10"

    try:
        from torchvision.datasets import CIFAR10
        tr = CIFAR10(root=str(data_dir), train=True, download=True)
        te = CIFAR10(root=str(data_dir), train=False, download=True)
        tr_x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 127.5 - 1.0  # [50000, 3, 32, 32]
        tr_y = torch.tensor(tr.targets, dtype=torch.long)
        te_x = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 127.5 - 1.0  # [10000, 3, 32, 32]
        te_y = torch.tensor(te.targets, dtype=torch.long)
        return tr_x, tr_y, te_x, te_y, "torchvision_cifar10"
    except Exception as exc:
        print(f"  [WARN] torchvision CIFAR10 load failed ({exc}); trying HuggingFace uoft-cs/cifar10...", flush=True)
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar10")
        def _conv(split):
            imgs = [np.asarray(ex["img"].convert("RGB"), dtype=np.float32) for ex in split]
            lbls = [int(ex["label"]) for ex in split]
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2) / 127.5 - 1.0
            return x, torch.tensor(lbls, dtype=torch.long)
        tr_x, tr_y = _conv(ds["train"])
        te_x, te_y = _conv(ds["test"])
        return tr_x, tr_y, te_x, te_y, "hf_cifar10"


def _build_class_index(labels: torch.Tensor, n_classes: int = 10) -> list[torch.Tensor]:
    return [(labels == c).nonzero(as_tuple=False).squeeze(1) for c in range(n_classes)]


def sample_cifar_mosaic_batch(
    imgs_pool: torch.Tensor,
    cls_idx: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
    rng: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Compose 2x2 real-image mosaics of 4 DISTINCT CIFAR-10 classes + compositional spatial VQA.

    Two question types (50/50):
      - Q_TYPE 0 (QUAD -> CLASS): `[BOS, Q_QUAD2CLS, quad_tok]` -> predict class token (`cls_off + c`)
      - Q_TYPE 1 (CLASS -> QUAD): `[BOS, Q_CLS2QUAD, cls_tok]`  -> predict quad token  (`quad_off + q`)
    Vocab: 0=BOS, 1=Q_QUAD2CLS, 2=Q_CLS2QUAD, 3..6=quads (TL,TR,BL,BR), 7..16=10 CIFAR classes -> vocab=17
    """
    tile_sz = imgs_pool.size(2)  # 32 on real CIFAR-10 -> 64x64 mosaic (256 4x4 fine patches!)
    img_sz = 2 * tile_sz
    p_side = img_sz // 4
    p_quad = tile_sz // 4
    quad_off, cls_off = 3, 7

    mosaic = torch.empty((batch_size, 3, img_sz, img_sz), dtype=torch.float32)
    suf = torch.zeros((batch_size, 3), dtype=torch.long)
    tgt = torch.zeros((batch_size,), dtype=torch.long)
    qtype = torch.zeros((batch_size,), dtype=torch.long)
    quad_patch_mask = torch.zeros((batch_size, p_side * p_side), dtype=torch.bool)

    for b in range(batch_size):
        four_cls = torch.randperm(10, generator=rng)[:4]
        for q in range(4):
            c = int(four_cls[q].item())
            pool = cls_idx[c]
            pick = int(pool[int(torch.randint(0, pool.numel(), (1,), generator=rng).item())].item())
            qr, qc = q // 2, q % 2
            mosaic[b, :, qr * tile_sz:(qr + 1) * tile_sz, qc * tile_sz:(qc + 1) * tile_sz] = imgs_pool[pick]

        qt = int(torch.randint(0, 2, (1,), generator=rng).item())
        target_q = int(torch.randint(0, 4, (1,), generator=rng).item())
        target_c = int(four_cls[target_q].item())
        qtype[b] = qt
        suf[b, 0] = 0
        if qt == 0:
            suf[b, 1] = 1
            suf[b, 2] = quad_off + target_q
            tgt[b] = cls_off + target_c
        else:
            suf[b, 1] = 2
            suf[b, 2] = cls_off + target_c
            tgt[b] = quad_off + target_q

        qr, qc = target_q // 2, target_q % 2
        for pr in range(qr * p_quad, (qr + 1) * p_quad):
            for pc in range(qc * p_quad, (qc + 1) * p_quad):
                quad_patch_mask[b, pr * p_side + pc] = True

    return {
        "imgs": mosaic.to(device),
        "suf": suf.to(device),
        "tgt": tgt.to(device),
        "qtype": qtype.to(device),
        "quad_patch_mask": quad_patch_mask.to(device),
    }


def run_stage_c1b(device: torch.device, smoke: bool, use_mk: bool, data_dir: Path) -> dict[str, Any]:
    print("\n=== STAGE C1b: Real-Image CIFAR-10 2x2 Spatial Grid VQA (64x64, 256 fine patches) ===", flush=True)
    tr_x, tr_y, te_x, te_y, source = _load_cifar10_tensors(data_dir, smoke=smoke)
    tr_idx = _build_class_index(tr_y, 10)
    te_idx = _build_class_index(te_y, 10)
    img_sz = 2 * tr_x.size(2)
    n_patches = (img_sz // 4) ** 2

    vocab = 17
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 8 if smoke else 16
    steps = 15 if smoke else 700
    batch_size = 8 if smoke else 32
    eval_batches = 2 if smoke else 20
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar", "chord", "polar"),
        ("ChordV66_AdamW", "chord", "adamw_v66"),
        ("StdDenseMM_Fine", "dense_fine", "adamw"),
        ("StdDenseMM_Summary", "dense_summary", "adamw"),
    ]
    out: dict[str, Any] = {
        "config": {"dataset": source, "img_size": img_sz, "n_fine_patches": n_patches, "steps": steps, "batch_size": batch_size}
    }

    for arm_name, kind, opt_kind in arms:
        seed_all(123)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=32 if smoke else 64, semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=320,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                use_fine_patches=(kind == "dense_fine"),
            ).to(device)

        base_lr = 1.2e-3
        optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
        mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(3001)
        reset_peak_mem(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(steps):
            set_lr(optim, cosine_lr(step, steps, base_lr, max(2, steps // 10)))
            batch = sample_cifar_mosaic_batch(tr_x, tr_idx, batch_size, device, rng)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if isinstance(model, v66.ChordV66):
                    logits = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                else:
                    logits, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                loss = F.cross_entropy(logits.float(), batch["tgt"])
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            last_loss = float(loss.item())

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)

        model.eval()
        erng = torch.Generator().manual_seed(8888)
        tot = corr = q0_tot = q0_corr = q1_tot = q1_corr = 0
        ev_hits = ev_hit_corr = 0
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = sample_cifar_mosaic_batch(te_x, te_idx, batch_size, device, erng)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        logits, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
                    else:
                        logits, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                        aux = None
                pred = logits.argmax(dim=-1)
                ok = (pred == batch["tgt"])
                corr += int(ok.sum().item())
                tot += int(ok.numel())
                m0 = (batch["qtype"] == 0)
                m1 = (batch["qtype"] == 1)
                q0_tot += int(m0.sum().item()); q0_corr += int((ok & m0).sum().item())
                q1_tot += int(m1.sum().item()); q1_corr += int((ok & m1).sum().item())
                if aux is not None and "weights" in aux and aux.get("n_fine", 0) > 0:
                    n_f = int(aux["n_fine"])
                    w_fine = aux["weights"][:, :, 0, :n_f]
                    top_idx = w_fine.argmax(dim=-1)
                    hit = batch["quad_patch_mask"].gather(1, top_idx).any(dim=-1)
                    ev_hits += int(hit.sum().item())
                    ev_hit_corr += int((hit & ok).sum().item())

        flops = estimate_backbone_flops_per_example(model, n_text=3, n_fine_patches=n_patches, n_queries=1)
        arm_res = {
            **count_active_params(model, multimodal=True),
            **flops,
            **optimizer_state_bytes(optim),
            "mk_v4_enabled": mk_active,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / steps, 2),
            "final_train_loss": round(last_loss, 4),
            "peak_vram_mb": round(vram, 2),
            "val_acc": round(corr / max(1, tot), 4),
            "quad_to_cls_acc": round(q0_corr / max(1, q0_tot), 4),
            "cls_to_quad_acc": round(q1_corr / max(1, q1_tot), 4),
        }
        if kind == "chord":
            arm_res["evidence_quadrant_recall_top1"] = round(ev_hits / max(1, tot), 4)
            arm_res["evidence_cond_acc_given_hit"] = round(ev_hit_corr / max(1, ev_hits), 4) if ev_hits > 0 else 0.0
        out[arm_name] = arm_res
        print(
            f"  {arm_name:22s} | acc={arm_res['val_acc']:.4f} (Q->C={arm_res['quad_to_cls_acc']:.3f}, C->Q={arm_res['cls_to_quad_acc']:.3f}) "
            f"| ms/step={arm_res['ms_per_step']:6.1f} | VRAM={vram:6.1f}MB | opt_KB={arm_res['state_kb']}",
            flush=True,
        )
        del model, optim
        reset_peak_mem(device)
    return out


# ---------------------------------------------------------------------------
# Stage C2a: Real Public HuggingFace `derek-thomas/ScienceQA` (Image-Bearing VQA)
# ---------------------------------------------------------------------------

def _encode_byte_text(text: str, max_len: int) -> list[int]:
    """Byte-level tokenization into `[4, 259]` (0=PAD, 1=BOS, 2=SEP, 3=ANS_QUERY)."""
    raw = text.encode("utf-8", errors="ignore")[: max_len - 2]
    return [1] + [4 + b for b in raw] + [3]


def _load_scienceqa_image_dataset(smoke: bool, img_size: int = 64, max_text_len: int = 160):
    """Load official `derek-thomas/ScienceQA` image-bearing train & validation splits."""
    if smoke:
        rng = torch.Generator().manual_seed(555)
        n_tr, n_va = 48, 24
        sz = 16
        def _mk(n):
            imgs = torch.randn(n, 3, sz, sz, generator=rng) * 0.5
            lbl = torch.randint(0, 4, (n,), generator=rng)
            # Embed class-correlated color tint so smoke loss decreases cleanly
            for i in range(n):
                c = int(lbl[i].item())
                imgs[i, c % 3, :, :] += 1.0 if c < 3 else -1.0
            suf = torch.randint(4, 200, (n, 24), generator=rng)
            suf[:, 0] = 1
            suf[:, -1] = 3
            return imgs, suf, lbl
        return _mk(n_tr), _mk(n_va), "synthetic_smoke_scienceqa", sz

    from datasets import load_dataset
    ds = load_dataset("derek-thomas/ScienceQA")

    def _build_split(split, max_samples: int):
        imgs_list, toks_list, lbls_list = [], [], []
        for ex in split:
            im = ex.get("image", None)
            if im is None:
                continue
            ans = int(ex["answer"])
            if ans < 0 or ans >= 4:
                continue
            im_rgb = im.convert("RGB").resize((img_size, img_size))
            arr = np.asarray(im_rgb, dtype=np.float32) / 127.5 - 1.0
            q_str = str(ex.get("question", ""))
            choices = ex.get("choices", [])
            ch_str = " | ".join(f"{chr(65 + i)}) {c}" for i, c in enumerate(choices[:4]))
            prompt = f"Q: {q_str} Choices: {ch_str}"
            ids = _encode_byte_text(prompt, max_text_len)
            # Left-pad text suffix so final query token `3` is aligned at position `-1`!
            if len(ids) < max_text_len:
                ids = [0] * (max_text_len - len(ids)) + ids
            imgs_list.append(torch.from_numpy(arr).permute(2, 0, 1))
            toks_list.append(torch.tensor(ids, dtype=torch.long))
            lbls_list.append(ans)
            if len(lbls_list) >= max_samples:
                break
        return (
            torch.stack(imgs_list, dim=0),
            torch.stack(toks_list, dim=0),
            torch.tensor(lbls_list, dtype=torch.long),
        )

    tr = _build_split(ds["train"], max_samples=4000)
    va = _build_split(ds["validation"], max_samples=1000)
    return tr, va, "hf_derek_thomas_ScienceQA_image", img_size


def run_stage_c2a_scienceqa(device: torch.device, smoke: bool, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE C2a: Public HuggingFace ScienceQA (Image-Bearing VQA) ===", flush=True)
    img_sz_req = 16 if smoke else 64
    max_txt = 24 if smoke else 160
    try:
        (tr_img, tr_suf, tr_lbl), (va_img, va_suf, va_lbl), source, img_sz = _load_scienceqa_image_dataset(
            smoke=smoke, img_size=img_sz_req, max_text_len=max_txt
        )
    except Exception as exc:
        print(f"  [WARN] ScienceQA load failed: {exc}", flush=True)
        return {"status": "skipped", "error": str(exc)}

    n_patches = (img_sz // 4) ** 2
    vocab = 264  # 0..3 special + 4..259 bytes + 260..263 answer tokens
    ans_off = 260
    tr_tgt = tr_lbl + ans_off
    va_tgt = va_lbl + ans_off

    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 8 if smoke else 16
    epochs = 2 if smoke else 6
    batch_size = 8 if smoke else 32
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar", "chord", "polar"),
        ("StdDenseMM_Fine", "dense_fine", "adamw"),
        ("StdDenseMM_Summary", "dense_summary", "adamw"),
    ]
    out: dict[str, Any] = {
        "config": {
            "dataset": source,
            "n_train": int(tr_lbl.numel()),
            "n_val": int(va_lbl.numel()),
            "img_size": img_sz,
            "n_fine_patches": n_patches,
            "text_len": int(tr_suf.size(1)),
            "epochs": epochs,
            "batch_size": batch_size,
        }
    }

    for arm_name, kind, opt_kind in arms:
        seed_all(2026)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=256,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                n_protected_heads=1,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=32 if smoke else 64, semantic_page_size=16, semantic_open_pages=4,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=512,
                enable_vision=True, patch_size=4, vis_dim=vis_dim, vis_depth=vis_depth,
                vis_heads=max(2, vis_dim // 32), n_summary_tokens=n_summary,
                use_fine_patches=(kind == "dense_fine"),
            ).to(device)

        base_lr = 1e-3
        optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
        mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        n_tr = tr_lbl.numel()
        steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
        total_steps = epochs * steps_per_ep
        rng = torch.Generator().manual_seed(4001)
        reset_peak_mem(device)
        t0 = time.perf_counter()
        gstep = 0
        last_loss = 0.0
        for _ep in range(epochs):
            perm = torch.randperm(n_tr, generator=rng)
            for s in range(0, n_tr, batch_size):
                idx = perm[s:s + batch_size]
                if idx.numel() < 2:
                    continue
                set_lr(optim, cosine_lr(gstep, total_steps, base_lr, max(2, total_steps // 10)))
                gstep += 1
                imgs_b = tr_img[idx].to(device)
                suf_b = tr_suf[idx].to(device)
                tgt_b = tr_tgt[idx].to(device)
                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        logits = model.forward_multimodal(None, imgs_b, suf_b, positions=-1)
                    else:
                        logits, _ = model.forward_multimodal(None, imgs_b, suf_b, positions=-1)
                    # Restrict CE to the 4 answer logits [ans_off : ans_off + 4]
                    ans_logits = logits.float()[:, ans_off:ans_off + 4]
                    loss = F.cross_entropy(ans_logits, tgt_b - ans_off)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
                last_loss = float(loss.item())

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)

        model.eval()
        corr, tot = 0, 0
        val_loss_sum = 0.0
        with torch.no_grad():
            for s in range(0, va_lbl.numel(), batch_size):
                imgs_b = va_img[s:s + batch_size].to(device)
                suf_b = va_suf[s:s + batch_size].to(device)
                lbl_b = va_lbl[s:s + batch_size].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        logits = model.forward_multimodal(None, imgs_b, suf_b, positions=-1)
                    else:
                        logits, _ = model.forward_multimodal(None, imgs_b, suf_b, positions=-1)
                    ans_logits = logits.float()[:, ans_off:ans_off + 4]
                val_loss_sum += float(F.cross_entropy(ans_logits, lbl_b, reduction="sum").item())
                corr += int((ans_logits.argmax(dim=-1) == lbl_b).sum().item())
                tot += int(lbl_b.numel())

        flops = estimate_backbone_flops_per_example(model, n_text=int(tr_suf.size(1)), n_fine_patches=n_patches, n_queries=1)
        arm_res = {
            **count_active_params(model, multimodal=True),
            **flops,
            "mk_v4_enabled": mk_active,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / max(1, gstep), 2),
            "final_train_loss": round(last_loss, 4),
            "val_loss": round(val_loss_sum / max(1, tot), 4),
            "val_acc": round(corr / max(1, tot), 4),
            "peak_vram_mb": round(vram, 2),
        }
        out[arm_name] = arm_res
        print(
            f"  {arm_name:22s} | val_acc={arm_res['val_acc']:.4f} | val_loss={arm_res['val_loss']:.4f} "
            f"| seq={int(arm_res['backbone_seq_len'])} | MFLOPs={arm_res['fwd_mflops']:.1f} | VRAM={vram:.1f}MB",
            flush=True,
        )
        del model, optim
        reset_peak_mem(device)
    return out


# ---------------------------------------------------------------------------
# Stage C2b: Pure-Text Parity (MQAR + TinyStories) & Polar vs AdamW Head-to-Head
# ---------------------------------------------------------------------------

def sample_mqar_batch(batch_size: int, seq_len: int, n_kv: int, vocab: int, device: torch.device, rng: torch.Generator):
    """Multi-Query Associative Recall: write `n_kv` (k, v) pairs, noise filler, then query `n_kv` keys."""
    half = vocab // 2
    ids = torch.randint(0, vocab, (batch_size, seq_len), generator=rng)
    tgt = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    q_start = seq_len - 2 * n_kv
    for b in range(batch_size):
        keys = torch.randperm(half - 2, generator=rng)[:n_kv] + 1
        vals = torch.randint(half, vocab, (n_kv,), generator=rng)
        ids[b, 0:2 * n_kv:2] = keys
        ids[b, 1:2 * n_kv:2] = vals
        perm = torch.randperm(n_kv, generator=rng)
        for j in range(n_kv):
            pos = q_start + 2 * j
            ids[b, pos] = keys[perm[j]]
            ids[b, pos + 1] = vals[perm[j]]
            tgt[b, pos] = vals[perm[j]]
    return ids.to(device), tgt.to(device)


def _load_tinystories_bytes(smoke: bool, seq_len: int, n_train_seqs: int, n_val_seqs: int):
    """Load real HuggingFace `roneneldan/TinyStories` as byte sequences (vocab=256)."""
    if smoke:
        rng = torch.Generator().manual_seed(606)
        # Markov-structured synthetic prose bytes for offline smoke test
        base = torch.randint(32, 122, (n_train_seqs + n_val_seqs, seq_len + 1), generator=rng)
        return base[:n_train_seqs], base[n_train_seqs:], "synthetic_smoke_prose"

    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    buf = bytearray()
    need = (n_train_seqs + n_val_seqs) * (seq_len + 1)
    for ex in ds:
        txt = ex.get("text", "")
        if txt:
            buf.extend(txt.encode("utf-8", errors="ignore"))
            buf.append(10)
        if len(buf) >= need:
            break
    arr = torch.from_numpy(np.frombuffer(bytes(buf[:need]), dtype=np.uint8).copy()).long()
    arr = arr.view(n_train_seqs + n_val_seqs, seq_len + 1)
    return arr[:n_train_seqs], arr[n_train_seqs:], "hf_roneneldan_TinyStories_bytes"


def run_stage_c2b_text(device: torch.device, smoke: bool, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE C2b: Pure-Text MQAR + TinyStories Parity & Polar vs AdamW ===", flush=True)
    dim = 64 if smoke else 256
    depth = 2 if smoke else 6
    n_heads = 2 if smoke else 4
    use_amp = (device.type == "cuda")
    out: dict[str, Any] = {}

    # --- 1. MQAR ---
    mqar_len = 64 if smoke else 256
    n_kv = 6 if smoke else 24
    mqar_vocab = 64 if smoke else 256
    mqar_steps = 15 if smoke else 450
    bs = 8 if smoke else 32
    mqar_out: dict[str, Any] = {"config": {"seq_len": mqar_len, "n_kv": n_kv, "steps": mqar_steps}}

    for arm_name, kind, opt_kind in (
        ("ChordV66_Polar", "chord", "polar"),
        ("ChordV66_AdamW", "chord", "adamw_v66"),
        ("StdDenseMM_Text", "dense", "adamw"),
    ):
        seed_all(303)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=mqar_vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=mqar_len + 16,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                enable_vision=False, enable_semantic_head=True,
                semantic_k_reads=2 if smoke else 4, semantic_d_mem=32 if smoke else 64,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=mqar_vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=mqar_len + 16,
                enable_vision=False,
            ).to(device)

        base_lr = 1.5e-3
        optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
        mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(5001)
        reset_peak_mem(device)
        t0 = time.perf_counter()
        opt_step_ms_sum = 0.0
        for step in range(mqar_steps):
            set_lr(optim, cosine_lr(step, mqar_steps, base_lr, max(2, mqar_steps // 10)))
            ids, tgt = sample_mqar_batch(bs, mqar_len, n_kv, mqar_vocab, device, rng)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(ids)
                loss = F.cross_entropy(logits.float().reshape(-1, mqar_vocab), tgt.reshape(-1), ignore_index=-100)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ts = time.perf_counter()
                scaler.step(optim)
                sync_device(device)
                opt_step_ms_sum += (time.perf_counter() - ts) * 1000.0
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                ts = time.perf_counter()
                optim.step()
                opt_step_ms_sum += (time.perf_counter() - ts) * 1000.0

        sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = peak_mem_mb(device)

        model.eval()
        erng = torch.Generator().manual_seed(9999)
        corr, tot = 0, 0
        with torch.no_grad():
            for _ in range(2 if smoke else 10):
                ids, tgt = sample_mqar_batch(bs, mqar_len, n_kv, mqar_vocab, device, erng)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(ids)
                mask = (tgt != -100)
                pred = logits.argmax(dim=-1)
                corr += int((pred[mask] == tgt[mask]).sum().item())
                tot += int(mask.sum().item())

        st_mem = optimizer_state_bytes(optim)
        mqar_out[arm_name] = {
            **count_active_params(model, multimodal=False),
            **st_mem,
            "mk_v4_enabled": mk_active,
            "val_acc": round(corr / max(1, tot), 4),
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / mqar_steps, 2),
            "opt_step_ms": round(opt_step_ms_sum / mqar_steps, 3),
            "peak_vram_mb": round(vram, 2),
        }
        print(
            f"  [MQAR] {arm_name:18s} | acc={mqar_out[arm_name]['val_acc']:.4f} "
            f"| ms/step={mqar_out[arm_name]['ms_per_step']:5.1f} | opt_ms={mqar_out[arm_name]['opt_step_ms']:.2f} "
            f"| opt_KB={st_mem['state_kb']} | VRAM={vram:.1f}MB",
            flush=True,
        )
        del model, optim
        reset_peak_mem(device)
    out["mqar"] = mqar_out

    # --- 2. TinyStories Prose Parity + Polar vs AdamW ---
    ts_len = 64 if smoke else 512
    n_tr_s = 32 if smoke else 1200
    n_va_s = 8 if smoke else 128
    ts_steps = 12 if smoke else 500
    ts_bs = 4 if smoke else 16
    try:
        tr_seq, va_seq, ts_src = _load_tinystories_bytes(smoke=smoke, seq_len=ts_len, n_train_seqs=n_tr_s, n_val_seqs=n_va_s)
        ts_out: dict[str, Any] = {"config": {"dataset": ts_src, "seq_len": ts_len, "steps": ts_steps, "batch_size": ts_bs}}
        for arm_name, kind, opt_kind in (
            ("ChordV66_Polar", "chord", "polar"),
            ("ChordV66_AdamW", "chord", "adamw_v66"),
            ("StdDenseMM_Text", "dense", "adamw"),
        ):
            seed_all(404)
            if kind == "chord":
                model = v66.ChordV66(
                    vocab=256, dim=dim, depth=depth, n_heads=n_heads, max_len=ts_len + 16,
                    window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                    enable_vision=False, enable_semantic_head=True,
                    semantic_k_reads=2 if smoke else 4, semantic_d_mem=32 if smoke else 64,
                ).to(device)
            else:
                model = dmm.StdDenseMM(
                    vocab=256, dim=dim, depth=depth, n_heads=n_heads, max_len=ts_len + 16,
                    enable_vision=False,
                ).to(device)

            base_lr = 1.2e-3
            optim = make_optimizer(model, opt_kind, lr=base_lr, wd=0.01)
            mk_active = maybe_enable_mk_v4(model, optim, use_mk, device)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

            rng = torch.Generator().manual_seed(6001)
            reset_peak_mem(device)
            t0 = time.perf_counter()
            for step in range(ts_steps):
                set_lr(optim, cosine_lr(step, ts_steps, base_lr, max(2, ts_steps // 10)))
                idx = torch.randint(0, tr_seq.size(0), (ts_bs,), generator=rng)
                seq = tr_seq[idx].to(device)
                x_in, y_tg = seq[:, :-1], seq[:, 1:]
                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x_in)
                    loss = F.cross_entropy(logits.float().reshape(-1, 256), y_tg.reshape(-1))
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
            sync_device(device)
            train_sec = time.perf_counter() - t0
            vram = peak_mem_mb(device)

            model.eval()
            val_loss_sum, val_toks = 0.0, 0
            with torch.no_grad():
                for s in range(0, va_seq.size(0), ts_bs):
                    seq = va_seq[s:s + ts_bs].to(device)
                    x_in, y_tg = seq[:, :-1], seq[:, 1:]
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(x_in)
                    val_loss_sum += float(F.cross_entropy(logits.float().reshape(-1, 256), y_tg.reshape(-1), reduction="sum").item())
                    val_toks += int(y_tg.numel())
            val_nll = val_loss_sum / max(1, val_toks)
            val_bpb = val_nll / math.log(2.0)
            st_mem = optimizer_state_bytes(optim)
            ts_out[arm_name] = {
                **count_active_params(model, multimodal=False),
                **st_mem,
                "mk_v4_enabled": mk_active,
                "val_nll": round(val_nll, 4),
                "val_bpb": round(val_bpb, 4),
                "val_ppl": round(math.exp(min(20.0, val_nll)), 4),
                "train_sec": round(train_sec, 2),
                "toks_per_sec": round((ts_steps * ts_bs * ts_len) / max(1e-6, train_sec), 1),
                "peak_vram_mb": round(vram, 2),
            }
            print(
                f"  [TinyStories] {arm_name:16s} | val_bpb={val_bpb:.4f} | val_ppl={ts_out[arm_name]['val_ppl']:.2f} "
                f"| tok/s={ts_out[arm_name]['toks_per_sec']:7.0f} | VRAM={vram:.1f}MB",
                flush=True,
            )
            del model, optim
            reset_peak_mem(device)
        out["tinystories"] = ts_out
    except Exception as exc:
        print(f"  [WARN] TinyStories skipped: {exc}", flush=True)
        out["tinystories"] = {"status": "skipped", "error": str(exc)}
    return out


# ---------------------------------------------------------------------------
# Stage D: Dense-vs-Paged Semantic Crossover + Megakernel V4 Throughput (N=512..4096)
# ---------------------------------------------------------------------------

def run_stage_d(
    device: torch.device,
    smoke: bool,
    use_mk: bool,
    trained_spatial_model: v66.ChordV66 | None = None,
) -> dict[str, Any]:
    print("\n=== STAGE D: Dense-vs-Paged Certified Crossover + Megakernel V4 Scaling (N=512..4096) ===", flush=True)
    out: dict[str, Any] = {}

    # --- D1: Identical-weights Dense vs Paged Semantic Retrieval Crossover ---
    d1: dict[str, Any] = {}
    # D1a: On trained spatial grounding model (if available)
    if trained_spatial_model is not None:
        m = trained_spatial_model.eval()
        grid_n = 4
        cell_px = 4 if smoke else 16
        erng = torch.Generator().manual_seed(7777)
        batches = [sample_swapped_chart_batch(8 if smoke else 32, grid_n, cell_px, device, erng) for _ in range(2 if smoke else 6)]
        spatial_sweep: dict[str, Any] = {}
        with torch.no_grad():
            # Dense baseline
            d_corr, d_tot = 0, 0
            dense_logits_list = []
            t0 = time.perf_counter()
            for batch in batches:
                la = m.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, semantic_mode="dense")
                dense_logits_list.append(la.float())
                d_corr += int((la.argmax(dim=-1) == batch["tgt"]).sum().item())
                d_tot += int(batch["tgt"].numel())
            sync_device(device)
            dense_ms = (time.perf_counter() - t0) * 1000.0 / len(batches)
            spatial_sweep["dense"] = {"acc": round(d_corr / max(1, d_tot), 4), "ms_per_batch": round(dense_ms, 2)}

            for op in (1, 2, 4, 8):
                p_corr, p_tot = 0, 0
                max_cert_l2, mean_cert_l2_sum, open_frac_sum = 0.0, 0.0, 0.0
                max_logit_diff = 0.0
                cert_valid_all = True
                t0 = time.perf_counter()
                for bi, batch in enumerate(batches):
                    lp, aux = m.forward_multimodal(
                        None, batch["imgs"], batch["suf"], positions=-1,
                        semantic_mode="paged", return_aux=True, page_size=16, open_pages=op,
                    )
                    p_corr += int((lp.argmax(dim=-1) == batch["tgt"]).sum().item())
                    p_tot += int(batch["tgt"].numel())
                    max_logit_diff = max(max_logit_diff, float((lp.float() - dense_logits_list[bi]).abs().max().item()))
                    ci = aux["cert"]
                    max_cert_l2 = max(max_cert_l2, float(ci["max_cert_l2"]))
                    mean_cert_l2_sum += float(ci["mean_cert_l2"])
                    open_frac_sum += float(ci["open_fraction"])
                sync_device(device)
                p_ms = (time.perf_counter() - t0) * 1000.0 / len(batches)
                spatial_sweep[f"paged_k{op}"] = {
                    "open_pages": op,
                    "acc": round(p_corr / max(1, p_tot), 4),
                    "open_fraction": round(open_frac_sum / len(batches), 4),
                    "mean_cert_l2": round(mean_cert_l2_sum / len(batches), 4),
                    "max_cert_l2": round(max_cert_l2, 4),
                    "max_logit_diff_vs_dense": round(max_logit_diff, 4),
                    "ms_per_batch": round(p_ms, 2),
                }
        d1["trained_spatial_c1a"] = spatial_sweep
        print(f"  [D1a Spatial Dense-vs-Paged] {spatial_sweep}", flush=True)

    # D1b: Exact SemanticEvidenceHeadV66 dense vs paged scaling across N = 512..4096 (cert validity + latency!)
    seq_lens_d1 = [64, 128] if smoke else [512, 1024, 2048, 4096]
    head = v66.SemanticEvidenceHeadV66(
        rail_dim=64 if smoke else 256,
        fine_dim=64 if smoke else 128,
        k_reads=2 if smoke else 4,
        d_mem=32 if smoke else 64,
        page_size=16,
        open_pages=4,
    ).to(device).eval()
    scaling_d1: dict[str, Any] = {}
    with torch.no_grad():
        for n_len in seq_lens_d1:
            b = 2
            d_r = head.rail_dim
            # Cluster keys mildly per page so paged geometry reflects realistic document pages
            h_full = torch.randn(b, n_len, d_r, device=device) * 0.25
            n_pages_here = n_len // 16
            centers = torch.randn(b, n_pages_here, 1, d_r, device=device)
            h_full = (h_full.view(b, n_pages_here, 16, d_r) + centers).view(b, n_len, d_r)
            meta = v66.make_pure_text_meta(torch.randint(0, 64, (b, n_len), device=device), compute_route=False)
            q_len = 16
            k_mem, v_mem, m_doc, m_ev, m_valid, _ = head._build_memory(h_full, meta)
            h_sel = h_full[:, -q_len:]
            q_norm = F.normalize(head.wq(h_sel).float().view(b, q_len, head.k_reads, head.d_mem), dim=-1, eps=1e-6)
            q_doc = meta.doc_id[:, -q_len:]
            q_ev = meta.event_id[:, -q_len:]
            vis = m_valid.unsqueeze(1) & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2)) & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))

            # Warmup + time dense
            y_dense, _ = head.retrieve_dense(q_norm, k_mem, v_mem, vis)
            sync_device(device)
            t0 = time.perf_counter()
            iters = 3 if smoke else 20
            for _ in range(iters):
                y_dense, _ = head.retrieve_dense(q_norm, k_mem, v_mem, vis)
            sync_device(device)
            dense_ms = (time.perf_counter() - t0) * 1000.0 / iters

            row_n: dict[str, Any] = {"dense_ms": round(dense_ms, 3)}
            for op in (2, 4, 8):
                y_paged, cinfo = head.retrieve_paged(q_norm, k_mem, v_mem, vis, page_size=16, open_pages=op)
                sync_device(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    y_paged, cinfo = head.retrieve_paged(q_norm, k_mem, v_mem, vis, page_size=16, open_pages=op)
                sync_device(device)
                paged_ms = (time.perf_counter() - t0) * 1000.0 / iters
                actual_l2 = torch.linalg.vector_norm(y_paged - y_dense, dim=-1).permute(0, 2, 1)  # [B, K, Q]
                cert_safe = cinfo["cert_l2_fp32_safe_tensor"]
                valid_frac = float((actual_l2 <= cert_safe).float().mean().item())
                assert valid_frac == 1.0, f"Paging cert violation at N={n_len}, op={op}: valid_frac={valid_frac}"
                row_n[f"paged_k{op}"] = {
                    "paged_ms": round(paged_ms, 3),
                    "open_fraction": round(float(cinfo["open_fraction"]), 4),
                    "actual_l2_mean": round(float(actual_l2.mean().item()), 5),
                    "actual_l2_max": round(float(actual_l2.max().item()), 5),
                    "cert_l2_mean": round(float(cinfo["mean_cert_l2"]), 5),
                    "cert_l2_max": round(float(cinfo["max_cert_l2"]), 5),
                    "cert_valid_frac": valid_frac,
                }
            scaling_d1[f"N_{n_len}"] = row_n
            print(
                f"  [D1b N={n_len:4d}] dense={dense_ms:.2f}ms | k4={row_n['paged_k4']['paged_ms']:.2f}ms "
                f"| actual_l2={row_n['paged_k4']['actual_l2_max']:.4f} <= cert={row_n['paged_k4']['cert_l2_max']:.4f} (valid=100%)",
                flush=True,
            )
    d1["head_scaling"] = scaling_d1
    out["dense_vs_paged"] = d1
    del head
    reset_peak_mem(device)

    # --- D2: Megakernel V4 vs PyTorch vs StdDenseMM Throughput & Peak VRAM (N=512..4096) ---
    seq_lens_d2 = [64, 128] if smoke else [512, 1024, 2048, 4096]
    dim_d2 = 64 if smoke else 256
    depth_d2 = 2 if smoke else 6
    n_heads_d2 = 2 if smoke else 4
    use_amp = (device.type == "cuda")
    d2: dict[str, Any] = {}

    for n_len in seq_lens_d2:
        bs_n = 2 if smoke else (8 if n_len <= 1024 else (4 if n_len == 2048 else 2))
        row: dict[str, Any] = {"batch_size": bs_n, "seq_len": n_len}
        arms_d2 = [("ChordV66_PyTorch_Polar", "chord_pt"), ("StdDenseMM", "dense")]
        if device.type == "cuda" and use_mk:
            arms_d2.insert(0, ("ChordV66_MKv4_Polar", "chord_mk4"))

        for arm_name, kind in arms_d2:
            seed_all(808)
            reset_peak_mem(device)
            try:
                if kind.startswith("chord"):
                    model = v66.ChordV66(
                        vocab=256, dim=dim_d2, depth=depth_d2, n_heads=n_heads_d2, max_len=n_len + 16,
                        window=16 if smoke else 24, chunk_size=16 if smoke else 32,
                        enable_vision=False, enable_semantic_head=True,
                        semantic_k_reads=2 if smoke else 4, semantic_d_mem=32 if smoke else 64,
                    ).to(device)
                    optim = make_optimizer(model, "polar", lr=1e-3, wd=0.01)
                    if kind == "chord_mk4":
                        maybe_enable_mk_v4(model, optim, True, device)
                else:
                    model = dmm.StdDenseMM(
                        vocab=256, dim=dim_d2, depth=depth_d2, n_heads=n_heads_d2, max_len=n_len + 16,
                        enable_vision=False,
                    ).to(device)
                    optim = make_optimizer(model, "adamw", lr=1e-3, wd=0.01)

                scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
                ids = torch.randint(0, 256, (bs_n, n_len), device=device)
                tgt = torch.randint(0, 256, (bs_n, n_len), device=device)
                doc_id = torch.zeros((bs_n, n_len), dtype=torch.long, device=device)
                if n_len >= 128:
                    doc_id[:, n_len // 2:] = 1  # Exercise multi-doc resets at every N!

                def _step():
                    optim.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(ids, doc_id=doc_id)
                        loss = F.cross_entropy(logits.float().reshape(-1, 256), tgt.reshape(-1))
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(optim)
                        scaler.update()
                    else:
                        loss.backward()
                        optim.step()

                # Warmup
                for _ in range(1 if smoke else 3):
                    _step()
                sync_device(device)
                reset_peak_mem(device)
                if isinstance(model, v66.ChordV66):
                    model.reset_reversible_counters()
                n_rep = 2 if smoke else 8
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _step()
                sync_device(device)
                ms = (time.perf_counter() - t0) * 1000.0 / n_rep
                vram = peak_mem_mb(device)
                tps = (bs_n * n_len) / (ms / 1000.0)
                fb = model.get_reversible_fallbacks() if isinstance(model, v66.ChordV66) else 0
                row[arm_name] = {
                    "ms_per_step": round(ms, 2),
                    "toks_per_sec": round(tps, 1),
                    "peak_vram_mb": round(vram, 2),
                    "reversible_fallbacks": fb,
                    **count_active_params(model, multimodal=False),
                }
                del model, optim
            except RuntimeError as exc:
                row[arm_name] = {"error": str(exc)[:200]}
            reset_peak_mem(device)

        d2[f"N_{n_len}"] = row
        parts = []
        for k in ("ChordV66_MKv4_Polar", "ChordV66_PyTorch_Polar", "StdDenseMM"):
            if k in row and "ms_per_step" in row[k]:
                parts.append(f"{k}={row[k]['ms_per_step']}ms ({row[k]['peak_vram_mb']}MB)")
        print(f"  [D2 N={n_len:4d}, B={bs_n}] " + " | ".join(parts), flush=True)

    out["throughput_scaling"] = d2
    return out


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Chord v6.6 Text + Image Benchmark & Megakernel V4 Suite")
    ap.add_argument("--smoke", action="store_true", help="Fast offline CPU smoke run of all stages")
    ap.add_argument("--stages", type=str, default="A,B,C1,C2,D", help="Comma-separated stages to run")
    ap.add_argument("--no-mk", action="store_true", help="Disable Megakernel V4 even on CUDA")
    ap.add_argument("--out", type=str, default=str(V66_DIR / "results_v66.json"), help="Output JSON path")
    ap.add_argument("--data-dir", type=str, default="/tmp/chord_v66_data", help="Dataset cache directory")
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    use_mk = (not args.no_mk) and (device.type == "cuda")
    stages = {s.strip().upper() for s in args.stages.split(",") if s.strip()}
    out_path = Path(args.out)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "smoke": bool(args.smoke),
            "use_mk_v4": bool(use_mk),
            "stages": sorted(stages),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }
    if out_path.exists() and not args.smoke:
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                prev["meta"] = report["meta"]
                report = prev
        except Exception:
            pass

    trained_spatial: v66.ChordV66 | None = None
    if "A" in stages:
        report["stage_a"] = run_stage_a(device, use_mk=use_mk)
        save_json(out_path, report)
    if "B" in stages:
        report["stage_b"] = run_stage_b(device, smoke=args.smoke, use_mk=use_mk)
        save_json(out_path, report)
    if "C1" in stages:
        c1a, trained_spatial = run_stage_c1a(device, smoke=args.smoke, use_mk=use_mk)
        report["stage_c1a_swapped_chart"] = c1a
        save_json(out_path, report)
        report["stage_c1b_cifar10_mosaic"] = run_stage_c1b(device, smoke=args.smoke, use_mk=use_mk, data_dir=data_dir)
        save_json(out_path, report)
    if "C2" in stages:
        report["stage_c2a_scienceqa"] = run_stage_c2a_scienceqa(device, smoke=args.smoke, use_mk=use_mk)
        save_json(out_path, report)
        report["stage_c2b_text_and_polar"] = run_stage_c2b_text(device, smoke=args.smoke, use_mk=use_mk)
        save_json(out_path, report)
    if "D" in stages:
        report["stage_d"] = run_stage_d(device, smoke=args.smoke, use_mk=use_mk, trained_spatial_model=trained_spatial)
        save_json(out_path, report)

    print(f"\n[DONE] Wrote Chord v6.6 benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
