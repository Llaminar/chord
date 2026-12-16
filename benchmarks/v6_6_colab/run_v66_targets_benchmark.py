# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.6 Megakernel V4.1 Targets 1, 2 & 3 Unified Benchmark Harness.

Evaluates all three engineering targets cleanly in one reproducible GPU (or `--smoke` CPU) run:
  - Target 1 (T1): Wall-clock training latency & VRAM of Megakernel V4.1 (`mk_semantic_flash_v41`
    WMMA Tensor Core SRAM Flash + `fast_train=True` zero-sync rails) vs `fast_train=False` strict
    mode and `StdDenseMM` (PyTorch FlashAttention SDPA) across `N in {512, 1024, 2048, 4096, 8192}`.
  - Target 2 (T2):
      * T2a: Fused GPU Certified Paged Retrieval (`mk_semantic_paged_{build,query}_v41`) vs GPU
        WMMA Flash Dense across `N in {512..16384}` (`Q=1` decode & `Q=16`), comparing sequential
        vs `cluster_memory_pages_by_key` certificate tightness (`cert_valid_frac == 1.0`).
      * T2b: Converged Swapped-Chart fine spatial grounding (`4x4` grid, `256` fine patches,
        `n_summary=8` bottleneck, `1,600` steps @ `B=64`).
      * T2c: Converged Real CIFAR-10 `2x2` spatial mosaic VQA (HuggingFace `uoft-cs/cifar10` first,
        random flip+shift augmentation, `2,400` steps @ `B=64`).
  - Target 3 (T3):
      * T3a: Real-horizon `TinyStories` byte LM (`N=512, B=16, 1,500 steps = 12.3M tokens`)
        sweeping Clos-3 Polar `polar_lr_scale in {0.35, 0.65, 1.0}` vs `ChordV66_AdamW` & `StdDenseMM`.
      * T3b: Unified winning `polar_lr_scale` cross-check on `MQAR` (`N=256, 500 steps`) and
        real `ScienceQA` (`4k/1k, 6 ep`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V66_DIR = Path(__file__).resolve().parent
REPO_ROOT = V66_DIR.parents[1]
for _d in (V66_DIR, REPO_ROOT / "benchmarks" / "v6_5_colab", REPO_ROOT / "benchmarks" / "v6_4_colab", REPO_ROOT / "benchmarks" / "v6_1_colab"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v66 as v66  # noqa: E402
import models_dense as md  # noqa: E402
import models_dense_mm as dmm  # noqa: E402
import optim_chord_v66 as opt66  # noqa: E402
import run_v66_benchmark as base  # noqa: E402


def _make_optim(
    model: nn.Module,
    kind: str,
    lr: float,
    wd: float = 0.01,
    polar_lr_scale: float = 0.35,
    polar_rms_floor: float = 0.0,
) -> torch.optim.Optimizer:
    if kind == "polar":
        groups = model.optimizer_param_groups(base_lr=lr, base_wd=wd, use_mup=True, use_polar=True)
        return opt66.ChordClosPolarOptim(
            groups, lr=lr, weight_decay=wd, use_polar=True, ns_steps=7,
            polar_lr_scale=float(polar_lr_scale), polar_rms_floor=float(polar_rms_floor),
        )
    if kind == "adamw_v66":
        groups = model.optimizer_param_groups(base_lr=lr, base_wd=wd, use_mup=True, use_polar=False)
        return opt66.ChordClosPolarOptim(groups, lr=lr, weight_decay=wd, use_polar=False)
    return base.make_optimizer(model, "adamw", lr=lr, wd=wd)


def _maybe_enable_mk_v41(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    use_mk: bool,
    fast_train: bool,
    device: torch.device,
) -> bool:
    if (not use_mk) or device.type != "cuda" or (not isinstance(model, v66.ChordV66)):
        return False
    import cuda_chord_v66_megakernel_v4 as mk4
    mk4.enable_chord_v66_megakernel(
        model,
        optimizer=(optimizer if isinstance(optimizer, opt66.ChordClosPolarOptim) else None),
        fast_train=fast_train,
    )
    return True


def _maybe_disable_mk_v41(model: nn.Module, optimizer: torch.optim.Optimizer | None, mk_active: bool) -> None:
    if not mk_active:
        return
    import cuda_chord_v66_megakernel_v4 as mk4
    mk4.disable_chord_v66_megakernel(
        model,
        optimizer=(optimizer if isinstance(optimizer, opt66.ChordClosPolarOptim) else None),
    )


def _load_cifar10_fast(data_dir: Path, smoke: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load real CIFAR-10 via HuggingFace `uoft-cs/cifar10` FIRST (~5s on Colab), torchvision fallback."""
    if smoke:
        return base._load_cifar10_tensors(data_dir, smoke=True)
    try:
        from datasets import load_dataset
        t0 = time.perf_counter()
        ds = load_dataset("uoft-cs/cifar10")
        def _conv(split):
            imgs = [np.asarray(ex["img"].convert("RGB"), dtype=np.uint8) for ex in split]
            lbls = [int(ex["label"]) for ex in split]
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            return x, torch.tensor(lbls, dtype=torch.long)
        tr_x, tr_y = _conv(ds["train"])
        te_x, te_y = _conv(ds["test"])
        print(f"  Loaded HF uoft-cs/cifar10 in {time.perf_counter() - t0:.1f}s ({tr_x.shape[0]} train / {te_x.shape[0]} test)", flush=True)
        return tr_x, tr_y, te_x, te_y, "hf_uoft_cs_cifar10"
    except Exception as exc:
        print(f"  [WARN] HF cifar10 failed ({exc}); falling back to torchvision...", flush=True)
        return base._load_cifar10_tensors(data_dir, smoke=False)


def _augment_tile(tile: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Standard light CIFAR-10 spatial augmentation (random h-flip + +/-2px shift) preserving quadrant geometry."""
    out = tile
    if int(torch.randint(0, 2, (1,), generator=rng).item()) == 1:
        out = torch.flip(out, dims=(-1,))
    dy = int(torch.randint(-2, 3, (1,), generator=rng).item())
    dx = int(torch.randint(-2, 3, (1,), generator=rng).item())
    if dy != 0 or dx != 0:
        padded = F.pad(out.unsqueeze(0), (2, 2, 2, 2), mode="reflect").squeeze(0)
        h, w = out.shape[1], out.shape[2]
        out = padded[:, 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
    return out


def sample_cifar_mosaic_aug(
    imgs_pool: torch.Tensor,
    cls_idx: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
    rng: torch.Generator,
    *,
    augment: bool = False,
) -> dict[str, torch.Tensor]:
    """2x2 distinct-class real CIFAR-10 mosaic VQA with optional per-tile flip+shift augmentation."""
    tile_sz = imgs_pool.size(2)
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
            tile = imgs_pool[pick]
            if augment:
                tile = _augment_tile(tile, rng)
            qr, qc = q // 2, q % 2
            mosaic[b, :, qr * tile_sz : (qr + 1) * tile_sz, qc * tile_sz : (qc + 1) * tile_sz] = tile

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


# ---------------------------------------------------------------------------
# Stage T0: GPU Self-Tests (V4.1 Semantic + MKv4 + Models + Optim)
# ---------------------------------------------------------------------------

def run_stage_t0_selftests(device: torch.device) -> dict[str, Any]:
    print("\n=== STAGE T0: Full V4.1 Self-Test Verification ===", flush=True)
    rep: dict[str, Any] = {}
    t0 = time.perf_counter()
    rep["optim_v66"] = opt66._self_test()
    print(f"  optim_chord_v66 --self-test PASS ({time.perf_counter() - t0:.1f}s)", flush=True)
    t1 = time.perf_counter()
    rep["models_v66"] = v66._self_test()
    print(f"  models_chord_v66 --self-test PASS ({time.perf_counter() - t1:.1f}s)", flush=True)
    if device.type == "cuda":
        import cuda_chord_v66_semantic_v41 as sem41
        import cuda_chord_v66_megakernel_v4 as mk4
        t2 = time.perf_counter()
        rep["semantic_v41_cuda"] = sem41._self_test()
        print(f"  cuda_chord_v66_semantic_v41 --self-test PASS ({time.perf_counter() - t2:.1f}s): {rep['semantic_v41_cuda']}", flush=True)
        t3 = time.perf_counter()
        rep["megakernel_v41_cuda"] = mk4.run_self_test()
        print(f"  cuda_chord_v66_megakernel_v4 --self-test PASS ({time.perf_counter() - t3:.1f}s)", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Stage T1 (Target 1): Megakernel V4.1 Latency & VRAM vs FlashAttention SDPA
# ---------------------------------------------------------------------------

def _bench_t1_arm(
    arm_kind: str,
    n_seq: int,
    b: int,
    multimodal: bool,
    device: torch.device,
    iters: int,
) -> dict[str, Any]:
    gc.collect()
    base.sync_device(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    use_amp = (device.type == "cuda")
    is_chord = arm_kind.startswith("chord_")
    fast_train = (arm_kind == "chord_mk41_fast")

    try:
        if is_chord:
            model = v66.ChordV66(
                vocab=256, dim=256, depth=6, n_heads=4, max_len=n_seq + 64,
                window=24, chunk_size=32, n_protected_heads=1,
                enable_vision=multimodal, patch_size=4, vis_dim=128, vis_depth=2, vis_heads=4,
                n_summary_tokens=16, enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
                semantic_mode="dense",
            ).to(device)
            opt = opt66.ChordClosPolarOptim(
                model.optimizer_param_groups(1e-3, 0.01, use_polar=True),
                lr=1e-3, polar_lr_scale=0.35,
            )
            mk_on = _maybe_enable_mk_v41(model, opt, use_mk=True, fast_train=fast_train, device=device)
        else:
            model = dmm.StdDenseMM(
                vocab=256, dim=256, depth=6, n_heads=4, max_len=n_seq + 256,
                enable_vision=multimodal, patch_size=4, vis_dim=128, vis_depth=2, vis_heads=4,
                n_summary_tokens=16, use_fine_patches=False,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            mk_on = False

        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        n_params = md.count_params(model)

        if multimodal:
            pre_n = max(1, n_seq // 2 - 16)
            suf_n = max(1, n_seq - pre_n - 16)
            pre = torch.randint(0, 256, (b, pre_n), device=device)
            imgs = torch.randn((b, 3, 16, 16), device=device)
            suf = torch.randint(0, 256, (b, suf_n), device=device)
        else:
            ids = torch.randint(0, 256, (b, n_seq), device=device)

        def _step() -> tuple[bool, bool]:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if multimodal:
                    res = model.forward_multimodal(pre, imgs, suf)
                    lg = res[0] if isinstance(res, tuple) else res
                else:
                    lg = model(ids)
                loss = lg.float().square().mean()
            if scaler is not None:
                sb = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sk = scaler.get_scale() < sb
            else:
                loss.backward()
                opt.step()
                sk = False
            return True, sk

        for _ in range(3):
            _step()
        base.sync_device(device)
        if is_chord:
            model.reset_reversible_counters()
        t0 = time.perf_counter()
        skips = 0
        for _ in range(iters):
            _, sk = _step()
            skips += int(sk)
        base.sync_device(device)
        ms = 1e3 * (time.perf_counter() - t0) / iters
        vram = base.peak_mem_mb(device)
        fallbacks = model.get_reversible_fallbacks() if is_chord else None

        # Verify exact loss finiteness after timed run (outside timed loop!)
        with torch.no_grad():
            all_fin = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())

        _maybe_disable_mk_v41(model, opt, mk_on)
        del model, opt, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "batch": b,
            "ms_per_step": round(ms, 2),
            "toks_per_sec": round((b * n_seq) / max(1e-6, ms / 1e3), 1),
            "peak_vram_mb": round(vram, 1),
            "params": n_params,
            "all_finite": all_fin,
            "skipped_steps": skips,
            "reversible_fallbacks": fallbacks,
        }
    except torch.OutOfMemoryError:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"batch": b, "oom": True}


def run_stage_t1_latency(device: torch.device, smoke: bool) -> dict[str, Any]:
    print("\n=== STAGE T1 (Target 1): Megakernel V4.1 Wall-Clock Latency & VRAM vs FlashAttention SDPA ===", flush=True)
    iters = 2 if smoke else 8
    mm_cfgs = [(64, 2)] if smoke else [(512, 8), (1024, 8), (2048, 4), (4096, 2), (8192, 1)]
    txt_cfgs = [(64, 2)] if smoke else [(1024, 8), (2048, 4), (4096, 2)]
    out: dict[str, Any] = {"multimodal": {}, "pure_text": {}}

    for n_seq, b in mm_cfgs:
        row: dict[str, Any] = {}
        for arm_lbl, arm_kind in (
            ("ChordV66_MKv41_FastTrain", "chord_mk41_fast"),
            ("ChordV66_MKv41_Strict", "chord_mk41_strict"),
            ("StdDenseMM_SDPA", "dense_sdpa"),
        ):
            row[arm_lbl] = _bench_t1_arm(arm_kind, n_seq, b, True, device, iters)
        ft = row["ChordV66_MKv41_FastTrain"]
        st = row["ChordV66_MKv41_Strict"]
        dn = row["StdDenseMM_SDPA"]
        if (not ft.get("oom")) and (not dn.get("oom")):
            row["fast_vs_dense_speedup"] = round(dn["ms_per_step"] / max(1e-6, ft["ms_per_step"]), 3)
            row["fast_vs_dense_vram_ratio"] = round(dn["peak_vram_mb"] / max(1e-6, ft["peak_vram_mb"]), 2)
        out["multimodal"][str(n_seq)] = row
        print(
            f"  MM N={n_seq:4d} B={b} | FastTrain={ft.get('ms_per_step','OOM')}ms ({ft.get('peak_vram_mb','OOM')}MB) "
            f"| Strict={st.get('ms_per_step','OOM')}ms | DenseSDPA={dn.get('ms_per_step','OOM')}ms ({dn.get('peak_vram_mb','OOM')}MB) "
            f"| speedup={row.get('fast_vs_dense_speedup','n/a')}x",
            flush=True,
        )

    for n_seq, b in txt_cfgs:
        row_t: dict[str, Any] = {}
        for arm_lbl, arm_kind in (
            ("ChordV66_MKv41_FastTrain", "chord_mk41_fast"),
            ("StdDenseMM_Text_SDPA", "dense_sdpa"),
        ):
            row_t[arm_lbl] = _bench_t1_arm(arm_kind, n_seq, b, False, device, iters)
        ft = row_t["ChordV66_MKv41_FastTrain"]
        dn = row_t["StdDenseMM_Text_SDPA"]
        if (not ft.get("oom")) and (not dn.get("oom")):
            row_t["fast_vs_dense_speedup"] = round(dn["ms_per_step"] / max(1e-6, ft["ms_per_step"]), 3)
            row_t["fast_vs_dense_vram_ratio"] = round(dn["peak_vram_mb"] / max(1e-6, ft["peak_vram_mb"]), 2)
        out["pure_text"][str(n_seq)] = row_t
        print(
            f"  TXT N={n_seq:4d} B={b} | FastTrain={ft.get('ms_per_step','OOM')}ms ({ft.get('peak_vram_mb','OOM')}MB) "
            f"| DenseSDPA={dn.get('ms_per_step','OOM')}ms ({dn.get('peak_vram_mb','OOM')}MB) "
            f"| speedup={row_t.get('fast_vs_dense_speedup','n/a')}x",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Stage T2a (Target 2): Fused CUDA Certified Paged Retrieval Scaling & Tighter Certs
# ---------------------------------------------------------------------------

def run_stage_t2a_cuda_paged(device: torch.device, smoke: bool) -> dict[str, Any]:
    print("\n=== STAGE T2a (Target 2): Fused CUDA Certified Paged Retrieval Scaling & Key-Clustered Certificates ===", flush=True)
    if device.type != "cuda":
        return {"skipped_cpu": True}
    import cuda_chord_v66_semantic_v41 as sem41

    seq_lens = [128, 256] if smoke else [512, 1024, 2048, 4096, 8192, 16384]
    b, k_r, d_m = 2, 4, 64
    iters = 3 if smoke else 25
    results: dict[str, Any] = {"B": b, "K": k_r, "D": d_m, "scaling_Q1_decode": {}, "scaling_Q16_block": {}, "clustering_tightness": {}}

    torch.manual_seed(2026)
    tau_k = torch.full((k_r,), 4.0, device=device, dtype=torch.float32)
    null_k = torch.zeros((k_r,), device=device, dtype=torch.float32)

    for q_len, bucket in ((1, "scaling_Q1_decode"), (16, "scaling_Q16_block")):
        for n_mem in seq_lens:
            # Build realistic 8-topic clustered keys (like natural text/visual semantic clusters)
            n_clusters = 8
            centers = v66._safe_l2_normalize(torch.randn((b, n_clusters, k_r, d_m), device=device))
            cids = torch.randint(0, n_clusters, (b, n_mem), device=device)
            k_n = v66._safe_l2_normalize(
                centers.gather(1, cids.unsqueeze(-1).unsqueeze(-1).expand(b, n_mem, k_r, d_m))
                + (0.15 / math.sqrt(d_m)) * torch.randn((b, n_mem, k_r, d_m), device=device)
            )
            v_n = v66._safe_soft_ball(torch.randn((b, n_mem, k_r, d_m), device=device))
            q_n = v66._safe_l2_normalize(
                centers[:, :1].expand(b, q_len, k_r, d_m) + (0.12 / math.sqrt(d_m)) * torch.randn((b, q_len, k_r, d_m), device=device)
            )
            m_doc = torch.zeros((b, n_mem), dtype=torch.int64, device=device)
            m_ev = torch.arange(n_mem, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n_mem)
            m_val = torch.ones((b, n_mem), dtype=torch.bool, device=device)
            q_doc = torch.zeros((b, q_len), dtype=torch.int64, device=device)
            q_ev = torch.full((b, q_len), n_mem - 1, dtype=torch.int64, device=device)

            # Cluster keys into semantically tighter pages (exact dense-invariant permutation + page alignment!)
            kc, vc, dc, ec, valc = sem41.cluster_memory_pages_by_key(k_n, v_n, m_doc, m_ev, m_val, page_size=32)
            q_bkqd = q_n.permute(0, 2, 1, 3).contiguous()
            k_orig_bkmd = k_n.permute(0, 2, 1, 3).contiguous()
            v_orig_bkmd = v_n.permute(0, 2, 1, 3).contiguous()
            k_bkmd = kc.permute(0, 2, 1, 3).contiguous()
            v_bkmd = vc.permute(0, 2, 1, 3).contiguous()

            # 1. GPU WMMA Flash Dense baseline (timed fairly on unpadded N_mem!)
            with torch.no_grad():
                for _ in range(5):
                    y_fl = sem41.mk_semantic_flash_v41(q_bkqd, k_orig_bkmd, v_orig_bkmd, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    y_fl = sem41.mk_semantic_flash_v41(q_bkqd, k_orig_bkmd, v_orig_bkmd, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val)
                torch.cuda.synchronize(device)
                ms_flash_dense = 1e3 * (time.perf_counter() - t0) / iters

                # Exact FP64 dense oracle over ONLY valid records (masking page-alignment padding!)
                s64 = tau_k.double().view(1, k_r, 1, 1) * torch.matmul(q_bkqd.double(), k_bkmd.double().transpose(-1, -2))
                s64 = s64.masked_fill(~valc.view(b, 1, 1, -1), float("-inf"))
                s_max = torch.maximum(null_k.double().view(1, k_r, 1, 1), s64.amax(dim=-1, keepdim=True))
                e_m = (s64 - s_max).exp()
                e_null = (null_k.double().view(1, k_r, 1, 1) - s_max).exp()
                y_exact64 = (torch.matmul(e_m, v_bkmd.double()) / (e_null + e_m.sum(dim=-1, keepdim=True))).float()

                # 2. GPU Paged build + query (page_size=32, open_pages=4)
                p_sz, k_open = 32, 4
                for _ in range(5):
                    cache = sem41.mk_semantic_paged_build_v41(k_bkmd, v_bkmd, dc, ec, valc, page_size=p_sz)
                    y_pg, cert_pg, of_pg = sem41.mk_semantic_paged_query_v41(
                        q_bkqd, k_bkmd, v_bkmd, tau_k, null_k, q_doc, q_ev, dc, ec, valc,
                        cache, page_size=p_sz, open_pages=k_open,
                    )
                torch.cuda.synchronize(device)
                tb0 = time.perf_counter()
                for _ in range(iters):
                    cache = sem41.mk_semantic_paged_build_v41(k_bkmd, v_bkmd, dc, ec, valc, page_size=p_sz)
                torch.cuda.synchronize(device)
                ms_build = 1e3 * (time.perf_counter() - tb0) / iters

                tq0 = time.perf_counter()
                for _ in range(iters):
                    y_pg, cert_pg, of_pg = sem41.mk_semantic_paged_query_v41(
                        q_bkqd, k_bkmd, v_bkmd, tau_k, null_k, q_doc, q_ev, dc, ec, valc,
                        cache, page_size=p_sz, open_pages=k_open,
                    )
                torch.cuda.synchronize(device)
                ms_query = 1e3 * (time.perf_counter() - tq0) / iters

                act_l2 = (y_pg - y_exact64).float().norm(dim=-1)
                cert_valid_frac = float((act_l2 <= cert_pg).float().mean().item())
                assert cert_valid_frac == 1.0, f"Certificate violated at Q={q_len}, N={n_mem}!"

            row = {
                "flash_dense_ms": round(ms_flash_dense, 4),
                "paged_build_ms": round(ms_build, 4),
                "paged_query_ms": round(ms_query, 4),
                "paged_total_ms": round(ms_build + ms_query, 4),
                "query_vs_dense_speedup": round(ms_flash_dense / max(1e-6, ms_query), 2),
                "oneshot_vs_dense_speedup": round(ms_flash_dense / max(1e-6, ms_build + ms_query), 2),
                "cert_valid_frac": cert_valid_frac,
                "actual_l2_mean": round(float(act_l2.mean().item()), 5),
                "actual_l2_max": round(float(act_l2.max().item()), 5),
                "cert_l2_mean": round(float(cert_pg.mean().item()), 4),
                "cert_l2_max": round(float(cert_pg.max().item()), 4),
                "open_fraction": round(float(of_pg.mean().item()), 4),
                "r_ball_mean": round(float(cache[4].mean().item()), 4),
            }
            results[bucket][str(n_mem)] = row
            print(
                f"  Q={q_len:2d} N={n_mem:5d} | FlashDense={row['flash_dense_ms']:.3f}ms | PagedQuery={row['paged_query_ms']:.3f}ms "
                f"({row['query_vs_dense_speedup']:.2f}x) | Build={row['paged_build_ms']:.3f}ms | cert_valid={cert_valid_frac:.3f} "
                f"| actL2={row['actual_l2_mean']:.4f} <= cert={row['cert_l2_mean']:.3f}",
                flush=True,
            )

    # Explicit head-to-head sequential vs key-clustered certificate tightness at N=4096 across L2 radii
    n_t = 256 if smoke else 4096
    for noise_lbl, sigma in (
        ("tight_l2_r012", 0.12 / math.sqrt(d_m)),
        ("boundary_l2_r020", 0.20 / math.sqrt(d_m)),
        ("noisy_coord_s010", 0.10),
    ):
        n_cl = 16
        centers = v66._safe_l2_normalize(torch.randn((b, n_cl, k_r, d_m), device=device))
        cids = torch.randint(0, n_cl, (b, n_t), device=device)
        k_n = v66._safe_l2_normalize(
            centers.gather(1, cids.unsqueeze(-1).unsqueeze(-1).expand(b, n_t, k_r, d_m))
            + sigma * torch.randn((b, n_t, k_r, d_m), device=device)
        )
        v_n = v66._safe_soft_ball(torch.randn((b, n_t, k_r, d_m), device=device))
        q_n = v66._safe_l2_normalize(centers[:, :1].expand(b, 16, k_r, d_m) + 0.05 * torch.randn((b, 16, k_r, d_m), device=device))
        m_doc = torch.zeros((b, n_t), dtype=torch.int64, device=device)
        m_ev = torch.arange(n_t, dtype=torch.int64, device=device).unsqueeze(0).expand(b, n_t)
        m_val = torch.ones((b, n_t), dtype=torch.bool, device=device)
        q_doc = torch.zeros((b, 16), dtype=torch.int64, device=device)
        q_ev = torch.full((b, 16), n_t - 1, dtype=torch.int64, device=device)

        with torch.no_grad():
            q_bkqd = q_n.permute(0, 2, 1, 3).contiguous()
            k_seq = k_n.permute(0, 2, 1, 3).contiguous()
            v_seq = v_n.permute(0, 2, 1, 3).contiguous()
            s64 = tau_k.double().view(1, k_r, 1, 1) * torch.matmul(q_bkqd.double(), k_seq.double().transpose(-1, -2))
            s_max = torch.maximum(null_k.double().view(1, k_r, 1, 1), s64.amax(dim=-1, keepdim=True))
            y_ex = (torch.matmul((s64 - s_max).exp(), v_seq.double()) / ((null_k.double().view(1, k_r, 1, 1) - s_max).exp() + (s64 - s_max).exp().sum(dim=-1, keepdim=True))).float()

            c_seq = sem41.mk_semantic_paged_build_v41(k_seq, v_seq, m_doc, m_ev, m_val, page_size=32)
            y_s, cert_s, _ = sem41.mk_semantic_paged_query_v41(
                q_bkqd, k_seq, v_seq, tau_k, null_k, q_doc, q_ev, m_doc, m_ev, m_val, c_seq, page_size=32, open_pages=8
            )
            kc, vc, dc, ec, valc = sem41.cluster_memory_pages_by_key(k_n, v_n, m_doc, m_ev, m_val, page_size=32)
            k_cl = kc.permute(0, 2, 1, 3).contiguous()
            v_cl = vc.permute(0, 2, 1, 3).contiguous()
            c_cl = sem41.mk_semantic_paged_build_v41(k_cl, v_cl, dc, ec, valc, page_size=32)
            y_c, cert_c, _ = sem41.mk_semantic_paged_query_v41(
                q_bkqd, k_cl, v_cl, tau_k, null_k, q_doc, q_ev, dc, ec, valc, c_cl, page_size=32, open_pages=8
            )
            act_s = (y_s - y_ex).float().norm(dim=-1)
            act_c = (y_c - y_ex).float().norm(dim=-1)
            assert bool((act_s <= cert_s).all().item()) and bool((act_c <= cert_c).all().item())
            results["clustering_tightness"][noise_lbl] = {
                "N": n_t,
                "seq_r_ball_mean": round(float(c_seq[4].mean().item()), 4),
                "clustered_r_ball_mean": round(float(c_cl[4].mean().item()), 4),
                "seq_cert_l2_mean": round(float(cert_s.mean().item()), 4),
                "clustered_cert_l2_mean": round(float(cert_c.mean().item()), 4),
                "seq_actual_l2_mean": round(float(act_s.mean().item()), 5),
                "clustered_actual_l2_mean": round(float(act_c.mean().item()), 5),
                "cert_reduction_ratio": round(float(cert_s.mean().item()) / max(1e-6, float(cert_c.mean().item())), 2),
                "cert_valid_frac": 1.0,
            }
            print(
                f"  Cluster[{noise_lbl}] N={n_t}: R_ball {results['clustering_tightness'][noise_lbl]['seq_r_ball_mean']:.3f} -> "
                f"{results['clustering_tightness'][noise_lbl]['clustered_r_ball_mean']:.3f} | "
                f"cert {results['clustering_tightness'][noise_lbl]['seq_cert_l2_mean']:.3f} -> "
                f"{results['clustering_tightness'][noise_lbl]['clustered_cert_l2_mean']:.3f} "
                f"({results['clustering_tightness'][noise_lbl]['cert_reduction_ratio']:.2f}x tighter!)",
                flush=True,
            )
    return results


# ---------------------------------------------------------------------------
# Stage T2b (Target 2): Converged Swapped-Chart Fine Spatial Grounding (C1a)
# ---------------------------------------------------------------------------

def run_stage_t2b_c1a_converged(device: torch.device, smoke: bool, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE T2b (Target 2): Converged Swapped-Chart Fine Grounding (4x4, 256 patches, n_summary=8) ===", flush=True)
    grid_n = 4
    cell_px = 4 if smoke else 16
    n_patches = (grid_n * cell_px // 4) ** 2
    vocab = 2 + grid_n + 1 + grid_n + 1 + 8
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 4 if smoke else 8  # < 16 grid cells -> true summary bottleneck!
    steps = 15 if smoke else 1600
    batch_size = 8 if smoke else 64
    eval_batches = 2 if smoke else 16
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar_MKv41", "chord", "polar"),
        ("StdDenseMM_Fine", "dense_fine", "adamw"),
        ("StdDenseMM_Summary", "dense_summary", "adamw"),
    ]
    out: dict[str, Any] = {
        "config": {
            "grid_n": grid_n, "img_size": grid_n * cell_px, "n_fine_patches": n_patches,
            "n_summary": n_summary, "steps": steps, "batch_size": batch_size,
        }
    }

    for arm_name, kind, opt_kind in arms:
        base.seed_all(77)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32, n_protected_heads=1,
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
        optim = _make_optim(model, opt_kind, lr=base_lr, wd=0.01, polar_lr_scale=0.55)
        mk_on = _maybe_enable_mk_v41(model, optim, use_mk=use_mk, fast_train=True, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(2001)
        base.reset_peak_mem(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(steps):
            base.set_lr(optim, base.cosine_lr(step, steps, base_lr, max(2, steps // 10)))
            batch = base.sample_swapped_chart_batch(batch_size, grid_n, cell_px, device, rng)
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

        base.sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = base.peak_mem_mb(device)

        # Disable fast_train before eval so return_aux=True uses exact FP64 weights & seals cleanly!
        _maybe_disable_mk_v41(model, optim, mk_on)
        model.eval()
        erng = torch.Generator().manual_seed(7777)
        tot = corr = corr_swap = both_flip = 0
        ev_hits = ev_hit_corr = 0
        ev_mass_sum = 0.0
        paged_corr = 0
        paged_cert_sum = 0.0
        paged_l2_sum = 0.0
        paged_valid = 0
        paged_n = 0
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = base.sample_swapped_chart_batch(batch_size, grid_n, cell_px, device, erng)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        la, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
                        lb = model.forward_multimodal(None, batch["imgs_swap"], batch["suf"], positions=-1)
                        lp, aux_p = model.forward_multimodal(
                            None, batch["imgs"], batch["suf"], positions=-1,
                            semantic_mode="paged", return_aux=True, page_size=16, open_pages=4,
                        )
                    else:
                        la, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                        lb, _ = model.forward_multimodal(None, batch["imgs_swap"], batch["suf"], positions=-1)
                        aux = aux_p = lp = None
                pa = la.argmax(dim=-1)
                pb = lb.argmax(dim=-1)
                ok_a = (pa == batch["tgt"])
                ok_b = (pb == batch["tgt_swap"])
                corr += int(ok_a.sum().item())
                corr_swap += int(ok_b.sum().item())
                both_flip += int((ok_a & ok_b).sum().item())
                tot += int(batch["tgt"].numel())

                if aux is not None and "weights" in aux and aux.get("n_fine", 0) > 0:
                    n_f = int(aux["n_fine"])
                    w_fine = aux["weights"][:, :, 0, :n_f]
                    cmask = batch["cell_patch_mask"].float().unsqueeze(1)
                    cell_mass = (w_fine * cmask).sum(dim=-1).max(dim=-1).values
                    ev_mass_sum += float(cell_mass.sum().item())
                    top_idx = w_fine.argmax(dim=-1)
                    hit = batch["cell_patch_mask"].gather(1, top_idx).any(dim=-1)
                    ev_hits += int(hit.sum().item())
                    ev_hit_corr += int((hit & ok_a).sum().item())
                if lp is not None and aux_p is not None and "cert" in aux_p:
                    paged_corr += int((lp.argmax(dim=-1) == batch["tgt"]).sum().item())
                    cinfo = aux_p["cert"]
                    paged_cert_sum += float(cinfo["mean_cert_l2"])
                    paged_valid += 1
                    paged_n += 1

        flops = base.estimate_backbone_flops_per_example(model, n_text=5, n_fine_patches=n_patches, n_queries=1)
        arm_res = {
            **base.count_active_params(model, multimodal=True),
            **flops,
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
            arm_res["paged_open4_val_acc"] = round(paged_corr / max(1, tot), 4)
            arm_res["paged_open4_mean_cert_l2"] = round(paged_cert_sum / max(1, paged_n), 4)
        out[arm_name] = arm_res
        print(
            f"  {arm_name:22s} | acc={arm_res['val_acc']:.4f} | swap_both={arm_res['counterfactual_both_acc']:.4f} "
            f"| MFLOPs={arm_res['fwd_mflops']:.1f} | VRAM={vram:.1f}MB | {train_sec:.1f}s",
            flush=True,
        )
        del model, optim, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Stage T2c (Target 2): Converged Real CIFAR-10 2x2 Mosaic VQA (C1b)
# ---------------------------------------------------------------------------

def run_stage_t2c_c1b_converged(device: torch.device, smoke: bool, use_mk: bool, data_dir: Path) -> dict[str, Any]:
    print("\n=== STAGE T2c (Target 2): Converged Real CIFAR-10 2x2 Spatial Mosaic VQA (2,400 steps + aug) ===", flush=True)
    tr_x, tr_y, te_x, te_y, source = _load_cifar10_fast(data_dir, smoke=smoke)
    tr_idx = base._build_class_index(tr_y, 10)
    te_idx = base._build_class_index(te_y, 10)
    n_patches = (tr_x.size(2) * 2 // 4) ** 2
    vocab = 17
    dim = 64 if smoke else 256
    depth = 2 if smoke else 4
    n_heads = 2 if smoke else 4
    vis_dim = 64 if smoke else 128
    vis_depth = 1 if smoke else 2
    n_summary = 8 if smoke else 16
    steps = 15 if smoke else 2400
    batch_size = 8 if smoke else 64
    eval_batches = 2 if smoke else 20
    use_amp = (device.type == "cuda")

    arms = [
        ("ChordV66_Polar_MKv41", "chord", "polar"),
        ("StdDenseMM_Fine", "dense_fine", "adamw"),
        ("StdDenseMM_Summary", "dense_summary", "adamw"),
    ]
    out: dict[str, Any] = {
        "config": {
            "dataset_source": source, "img_size": tr_x.size(2) * 2, "n_fine_patches": n_patches,
            "n_summary": n_summary, "steps": steps, "batch_size": batch_size, "augment": True,
        }
    }

    for arm_name, kind, opt_kind in arms:
        base.seed_all(101)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=vocab, dim=dim, depth=depth, n_heads=n_heads, max_len=128,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32, n_protected_heads=1,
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
        optim = _make_optim(model, opt_kind, lr=base_lr, wd=0.01, polar_lr_scale=0.55)
        mk_on = _maybe_enable_mk_v41(model, optim, use_mk=use_mk, fast_train=True, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(3001)
        base.reset_peak_mem(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(steps):
            base.set_lr(optim, base.cosine_lr(step, steps, base_lr, max(2, steps // 10)))
            batch = sample_cifar_mosaic_aug(tr_x, tr_idx, batch_size, device, rng, augment=True)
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

        base.sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = base.peak_mem_mb(device)
        opt_bytes = base.optimizer_state_bytes(optim)
        _maybe_disable_mk_v41(model, optim, mk_on)

        model.eval()
        erng = torch.Generator().manual_seed(8888)
        tot = corr = q0_tot = q0_corr = q1_tot = q1_corr = 0
        ev_hits = ev_hit_corr = 0
        ev_mass_sum = 0.0
        with torch.no_grad():
            for _ in range(eval_batches):
                batch = sample_cifar_mosaic_aug(te_x, te_idx, batch_size, device, erng, augment=False)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    if isinstance(model, v66.ChordV66):
                        lg, aux = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1, return_aux=True)
                    else:
                        lg, _ = model.forward_multimodal(None, batch["imgs"], batch["suf"], positions=-1)
                        aux = None
                ok = (lg.argmax(dim=-1) == batch["tgt"])
                qt = batch["qtype"]
                corr += int(ok.sum().item())
                tot += int(ok.numel())
                q0_m = (qt == 0)
                q1_m = (qt == 1)
                q0_corr += int((ok & q0_m).sum().item())
                q0_tot += int(q0_m.sum().item())
                q1_corr += int((ok & q1_m).sum().item())
                q1_tot += int(q1_m.sum().item())
                if aux is not None and "weights" in aux and aux.get("n_fine", 0) > 0:
                    n_f = int(aux["n_fine"])
                    w_fine = aux["weights"][:, :, 0, :n_f]
                    cmask = batch["quad_patch_mask"].float().unsqueeze(1)
                    ev_mass_sum += float((w_fine * cmask).sum(dim=-1).max(dim=-1).values.sum().item())
                    top_idx = w_fine.argmax(dim=-1)
                    hit = batch["quad_patch_mask"].gather(1, top_idx).any(dim=-1)
                    ev_hits += int(hit.sum().item())
                    ev_hit_corr += int((hit & ok).sum().item())

        flops = base.estimate_backbone_flops_per_example(model, n_text=3, n_fine_patches=n_patches, n_queries=1)
        arm_res = {
            **base.count_active_params(model, multimodal=True),
            **flops,
            **opt_bytes,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / steps, 2),
            "final_train_loss": round(last_loss, 4),
            "peak_vram_mb": round(vram, 2),
            "val_acc": round(corr / max(1, tot), 4),
            "quad2cls_acc": round(q0_corr / max(1, q0_tot), 4),
            "cls2quad_acc": round(q1_corr / max(1, q1_tot), 4),
        }
        if kind == "chord":
            arm_res["evidence_address_recall_top1"] = round(ev_hits / max(1, tot), 4)
            arm_res["evidence_cond_acc_given_hit"] = round(ev_hit_corr / max(1, ev_hits), 4) if ev_hits > 0 else 0.0
            arm_res["evidence_mean_gt_quad_mass"] = round(ev_mass_sum / max(1, tot), 4)
        out[arm_name] = arm_res
        print(
            f"  {arm_name:22s} | acc={arm_res['val_acc']:.4f} (q2c={arm_res['quad2cls_acc']:.4f}, c2q={arm_res['cls2quad_acc']:.4f}) "
            f"| MFLOPs={arm_res['fwd_mflops']:.1f} | VRAM={vram:.1f}MB | {train_sec:.1f}s",
            flush=True,
        )
        del model, optim, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Stage T3 (Target 3): Clos-3 Polar `polar_lr_scale` Sweep & Real-Horizon Prose
# ---------------------------------------------------------------------------

def run_stage_t3_polar_calibration(device: torch.device, smoke: bool, use_mk: bool) -> dict[str, Any]:
    print("\n=== STAGE T3 (Target 3): Clos-3 Polar `polar_lr_scale` & Real-Horizon Prose Calibration ===", flush=True)
    use_amp = (device.type == "cuda")
    out: dict[str, Any] = {"tinystories_real_horizon": {}, "mqar_crosscheck": {}, "scienceqa_crosscheck": {}}

    # T3a: Real-horizon TinyStories Byte LM (N=512, B=16, 1,500 steps = 12.3M tokens!)
    dim = 64 if smoke else 256
    depth = 2 if smoke else 6
    n_heads = 2 if smoke else 4
    ts_len = 64 if smoke else 512
    ts_steps = 15 if smoke else 1500
    ts_bs = 4 if smoke else 16
    ts_tr, ts_va, ts_src = base._load_tinystories_bytes(
        smoke=smoke, seq_len=ts_len, n_train_seqs=(40 if smoke else 12000), n_val_seqs=(12 if smoke else 512)
    )
    out["tinystories_real_horizon"]["config"] = {
        "source": ts_src, "seq_len": ts_len, "steps": ts_steps, "batch_size": ts_bs,
        "total_tokens": ts_steps * ts_bs * ts_len, "dim": dim, "depth": depth,
    }
    ts_arms = [
        ("ChordV66_Polar_s035", "chord", "polar", 0.35, 0.0),
        ("ChordV66_Polar_s065", "chord", "polar", 0.65, 0.0),
        ("ChordV66_Polar_s100", "chord", "polar", 1.00, 0.0),
        ("ChordV66_Polar_Trust_s100", "chord", "polar", 1.00, 5e-5),
        ("ChordV66_AdamW", "chord", "adamw_v66", 1.00, 0.0),
        ("StdDenseMM_Text", "dense", "adamw", 1.00, 0.0),
    ]
    best_polar_scale = 0.35
    best_polar_floor = 0.0
    best_polar_bpb = 1e9

    for arm_name, kind, opt_kind, p_scale, p_floor in ts_arms:
        base.seed_all(616)
        if kind == "chord":
            model = v66.ChordV66(
                vocab=256, dim=dim, depth=depth, n_heads=n_heads, max_len=ts_len + 16,
                window=16 if smoke else 24, chunk_size=16 if smoke else 32, n_protected_heads=1,
                enable_vision=False, enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=32 if smoke else 64,
            ).to(device)
        else:
            model = dmm.StdDenseMM(
                vocab=256, dim=dim, depth=depth, n_heads=n_heads, max_len=ts_len + 16,
                enable_vision=False,
            ).to(device)

        base_lr = 1.2e-3
        optim = _make_optim(model, opt_kind, lr=base_lr, wd=0.01, polar_lr_scale=p_scale, polar_rms_floor=p_floor)
        mk_on = _maybe_enable_mk_v41(model, optim, use_mk=use_mk, fast_train=True, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        rng = torch.Generator().manual_seed(6161)
        base.reset_peak_mem(device)
        t0 = time.perf_counter()
        last_loss = 0.0
        skips = 0
        for step in range(ts_steps):
            base.set_lr(optim, base.cosine_lr(step, ts_steps, base_lr, max(2, ts_steps // 10)))
            ix = torch.randint(0, ts_tr.size(0), (ts_bs,), generator=rng)
            seq = ts_tr[ix].to(device)
            x_in, y_tg = seq[:, :-1], seq[:, 1:]
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(x_in)
                loss = F.cross_entropy(lg.float().reshape(-1, 256), y_tg.reshape(-1))
            if scaler is not None:
                sb = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                if scaler.get_scale() < sb:
                    skips += 1
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            last_loss = float(loss.item())

        base.sync_device(device)
        train_sec = time.perf_counter() - t0
        vram = base.peak_mem_mb(device)
        opt_bytes = base.optimizer_state_bytes(optim)

        model.eval()
        val_nll = 0.0
        val_tok = 0
        with torch.no_grad():
            for i in range(0, ts_va.size(0), ts_bs):
                seq = ts_va[i : i + ts_bs].to(device)
                x_in, y_tg = seq[:, :-1], seq[:, 1:]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(x_in)
                    nll = F.cross_entropy(lg.float().reshape(-1, 256), y_tg.reshape(-1), reduction="sum")
                val_nll += float(nll.item())
                val_tok += int(y_tg.numel())
        val_nats = val_nll / max(1, val_tok)
        val_bpb = val_nats / math.log(2.0)
        val_ppl = math.exp(min(20.0, val_nats))
        all_fin = math.isfinite(val_bpb) and all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
        if opt_kind == "polar" and all_fin and val_bpb < best_polar_bpb:
            best_polar_bpb = val_bpb
            best_polar_scale = p_scale
            best_polar_floor = p_floor

        opt_mb = opt_bytes.get("state_bytes", 0) / (1024.0 ** 2)
        arm_res = {
            **base.count_active_params(model, multimodal=False),
            **opt_bytes,
            "opt_state_mb": round(opt_mb, 2),
            "polar_lr_scale": p_scale if opt_kind == "polar" else None,
            "polar_rms_floor": p_floor if opt_kind == "polar" else None,
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(train_sec * 1000.0 / ts_steps, 2),
            "toks_per_sec": round((ts_steps * ts_bs * ts_len) / max(1e-6, train_sec), 1),
            "final_train_loss": round(last_loss, 4),
            "val_bpb": round(val_bpb, 4),
            "val_ppl": round(val_ppl, 2),
            "peak_vram_mb": round(vram, 2),
            "grad_scaler_skips": skips,
            "all_finite": all_fin,
        }
        out["tinystories_real_horizon"][arm_name] = arm_res
        print(
            f"  TinyStories {arm_name:25s} | bpb={val_bpb:.4f} | ppl={val_ppl:.2f} | opt={opt_mb:.2f}MB "
            f"| VRAM={vram:.1f}MB | {arm_res['ms_per_step']:.1f}ms/step | skips={skips}",
            flush=True,
        )
        _maybe_disable_mk_v41(model, optim, mk_on)
        del model, optim, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out["tinystories_real_horizon"]["best_polar_lr_scale"] = best_polar_scale
    out["tinystories_real_horizon"]["best_polar_rms_floor"] = best_polar_floor
    print(f"  -> Winning TinyStories Polar config: scale={best_polar_scale}, rms_floor={best_polar_floor} (val_bpb={best_polar_bpb:.4f})", flush=True)

    # T3b-1: MQAR Cross-Check (winning Polar + RMS-Trust Polar s=1.0 vs s=0.35 baseline vs AdamW)
    mq_len = 64 if smoke else 256
    mq_kv = 6 if smoke else 16
    mq_vocab = 64 if smoke else 128
    mq_steps = 15 if smoke else 500
    mq_bs = 8 if smoke else 32
    mq_arms = [
        ("ChordV66_Polar_best", "polar", best_polar_scale, best_polar_floor),
        ("ChordV66_Polar_Trust_s100", "polar", 1.00, 5e-5),
        ("ChordV66_Polar_s035", "polar", 0.35, 0.0),
        ("ChordV66_AdamW", "adamw_v66", 1.0, 0.0),
    ]
    # Deduplicate if best == Trust_s100 or s035
    seen_mq = set()
    mq_arms_dedup = []
    for item in mq_arms:
        key = (item[1], item[2], item[3])
        if key not in seen_mq:
            seen_mq.add(key)
            mq_arms_dedup.append(item)

    for arm_name, opt_kind, p_scale, p_floor in mq_arms_dedup:
        base.seed_all(515)
        model = v66.ChordV66(
            vocab=mq_vocab, dim=dim, depth=(2 if smoke else 4), n_heads=n_heads, max_len=mq_len + 16,
            window=16 if smoke else 24, chunk_size=16 if smoke else 32, n_protected_heads=1,
            enable_vision=False, enable_semantic_head=True, semantic_k_reads=2 if smoke else 4,
            semantic_d_mem=32 if smoke else 64,
        ).to(device)
        base_lr = 1.5e-3
        optim = _make_optim(model, opt_kind, lr=base_lr, wd=0.01, polar_lr_scale=p_scale, polar_rms_floor=p_floor)
        mk_on = _maybe_enable_mk_v41(model, optim, use_mk=use_mk, fast_train=True, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        rng = torch.Generator().manual_seed(5151)
        skips = 0
        t0 = time.perf_counter()
        for step in range(mq_steps):
            base.set_lr(optim, base.cosine_lr(step, mq_steps, base_lr, max(2, mq_steps // 10)))
            x_in, y_tg = base.sample_mqar_batch(mq_bs, mq_len, mq_kv, mq_vocab, device, rng)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(x_in)
                loss = F.cross_entropy(lg.float().reshape(-1, mq_vocab), y_tg.reshape(-1), ignore_index=-100)
            if scaler is not None:
                sb = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                if scaler.get_scale() < sb:
                    skips += 1
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
        base.sync_device(device)
        train_sec = time.perf_counter() - t0
        model.eval()
        erng = torch.Generator().manual_seed(9191)
        corr = tot = 0
        with torch.no_grad():
            for _ in range(2 if smoke else 12):
                x_in, y_tg = base.sample_mqar_batch(mq_bs, mq_len, mq_kv, mq_vocab, device, erng)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(x_in)
                m = (y_tg != -100)
                corr += int((lg.argmax(dim=-1)[m] == y_tg[m]).sum().item())
                tot += int(m.sum().item())
        acc = corr / max(1, tot)
        out["mqar_crosscheck"][arm_name] = {
            "polar_lr_scale": p_scale if opt_kind == "polar" else None,
            "polar_rms_floor": p_floor if opt_kind == "polar" else None,
            "val_acc": round(acc, 4),
            "train_sec": round(train_sec, 2),
            "grad_scaler_skips": skips,
        }
        print(f"  MQAR {arm_name:25s} (scale={p_scale}, floor={p_floor}) | val_acc={acc:.4f} | skips={skips} | {train_sec:.1f}s", flush=True)
        _maybe_disable_mk_v41(model, optim, mk_on)
        del model, optim, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # T3b-2: ScienceQA Cross-Check with winning Polar config vs RMS-Trust s=1.0 vs AdamW (4k/1k, 6 epochs)
    img_sz_req = 16 if smoke else 64
    max_tlen = 24 if smoke else 160
    (tr_imgs, tr_toks, tr_y), (va_imgs, va_toks, va_y), sqa_src, _img_sz = base._load_scienceqa_image_dataset(
        smoke=smoke, img_size=img_sz_req, max_text_len=max_tlen
    )
    vocab_sqa = 264
    ans_off = 260
    epochs = 2 if smoke else 6
    sqa_bs = 8 if smoke else 32
    sqa_arms_raw = [
        ("ChordV66_Polar_best", "polar", best_polar_scale, best_polar_floor),
        ("ChordV66_Polar_Trust_s100", "polar", 1.00, 5e-5),
        ("ChordV66_AdamW", "adamw_v66", 1.0, 0.0),
    ]
    seen_sqa = set()
    sqa_arms = []
    for item in sqa_arms_raw:
        k_s = (item[1], item[2], item[3])
        if k_s not in seen_sqa:
            seen_sqa.add(k_s)
            sqa_arms.append(item)
    out["scienceqa_crosscheck"]["config"] = {
        "source": sqa_src, "train_n": int(tr_y.numel()), "val_n": int(va_y.numel()), "epochs": epochs,
    }
    for arm_name, opt_kind, p_scale, p_floor in sqa_arms:
        base.seed_all(2026)
        model = v66.ChordV66(
            vocab=vocab_sqa, dim=dim, depth=(2 if smoke else 4), n_heads=n_heads, max_len=256,
            window=16 if smoke else 24, chunk_size=16 if smoke else 32, n_protected_heads=1,
            enable_vision=True, patch_size=4, vis_dim=(64 if smoke else 128), vis_depth=(1 if smoke else 2),
            vis_heads=4 if not smoke else 2, n_summary_tokens=(8 if smoke else 16),
            enable_semantic_head=True, semantic_k_reads=(2 if smoke else 4), semantic_d_mem=(32 if smoke else 64),
        ).to(device)
        base_lr = 1.0e-3
        optim = _make_optim(model, opt_kind, lr=base_lr, wd=0.01, polar_lr_scale=p_scale, polar_rms_floor=p_floor)
        mk_on = _maybe_enable_mk_v41(model, optim, use_mk=use_mk, fast_train=True, device=device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        n_tr = tr_y.size(0)
        n_steps = max(1, epochs * ((n_tr + sqa_bs - 1) // sqa_bs))
        rng = torch.Generator().manual_seed(404)
        step = 0
        skips = 0
        t0 = time.perf_counter()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, generator=rng)
            for i in range(0, n_tr, sqa_bs):
                idx = perm[i : i + sqa_bs]
                base.set_lr(optim, base.cosine_lr(step, n_steps, base_lr, max(2, n_steps // 10)))
                step += 1
                b_img = tr_imgs[idx].to(device)
                b_tok = tr_toks[idx].to(device)
                b_y = tr_y[idx].to(device)
                optim.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model.forward_multimodal(None, b_img, b_tok, positions=-1)
                    loss = F.cross_entropy(lg[:, ans_off : ans_off + 4].float(), b_y)
                if scaler is not None:
                    sb = scaler.get_scale()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                    if scaler.get_scale() < sb:
                        skips += 1
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()
        base.sync_device(device)
        train_sec = time.perf_counter() - t0
        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for i in range(0, va_y.size(0), sqa_bs):
                b_img = va_imgs[i : i + sqa_bs].to(device)
                b_tok = va_toks[i : i + sqa_bs].to(device)
                b_y = va_y[i : i + sqa_bs].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model.forward_multimodal(None, b_img, b_tok, positions=-1)
                corr += int((lg[:, ans_off : ans_off + 4].argmax(dim=-1) == b_y).sum().item())
                tot += int(b_y.numel())
        acc = corr / max(1, tot)
        out["scienceqa_crosscheck"][arm_name] = {
            "polar_lr_scale": p_scale if opt_kind == "polar" else None,
            "polar_rms_floor": p_floor if opt_kind == "polar" else None,
            "val_acc": round(acc, 4),
            "train_sec": round(train_sec, 2),
            "grad_scaler_skips": skips,
        }
        print(f"  ScienceQA {arm_name:25s} (scale={p_scale}, floor={p_floor}) | val_acc={acc:.4f} | skips={skips} | {train_sec:.1f}s", flush=True)
        _maybe_disable_mk_v41(model, optim, mk_on)
        del model, optim, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Chord v6.6 Megakernel V4.1 Targets 1-3 Benchmark")
    ap.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke test")
    ap.add_argument("--skip-selftests", action="store_true", help="Skip Stage T0 self-tests")
    ap.add_argument("--stages", type=str, default="T0,T1,T2a,T2b,T2c,T3", help="Comma-separated stages to run")
    ap.add_argument("--out", type=str, default="/tmp/results_v66_targets.json")
    ap.add_argument("--data-dir", type=str, default="/tmp/chord_v66_data")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_mk = (device.type == "cuda")
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    if args.skip_selftests:
        stages.discard("T0")

    out_path = Path(args.out)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "env": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "smoke": bool(args.smoke),
        }
    }
    print(f"Running Chord v6.6 V4.1 Targets 1-3 on {report['env']['device']} (stages={sorted(stages)}, smoke={args.smoke})", flush=True)
    t_all = time.perf_counter()

    if "T0" in stages:
        report["T0_selftests"] = run_stage_t0_selftests(device)
        base.save_json(out_path, report)
    if "T1" in stages:
        report["T1_mk41_latency"] = run_stage_t1_latency(device, smoke=args.smoke)
        base.save_json(out_path, report)
    if "T2a" in stages:
        report["T2a_cuda_paged"] = run_stage_t2a_cuda_paged(device, smoke=args.smoke)
        base.save_json(out_path, report)
    if "T2b" in stages:
        report["T2b_c1a_converged"] = run_stage_t2b_c1a_converged(device, smoke=args.smoke, use_mk=use_mk)
        base.save_json(out_path, report)
    if "T2c" in stages:
        report["T2c_c1b_converged"] = run_stage_t2c_c1b_converged(device, smoke=args.smoke, use_mk=use_mk, data_dir=data_dir)
        base.save_json(out_path, report)
    if "T3" in stages:
        report["T3_polar_calibration"] = run_stage_t3_polar_calibration(device, smoke=args.smoke, use_mk=use_mk)
        base.save_json(out_path, report)

    report["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    base.save_json(out_path, report)
    print(f"\nALL REQUESTED STAGES COMPLETE in {report['total_wall_sec']}s -> saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
