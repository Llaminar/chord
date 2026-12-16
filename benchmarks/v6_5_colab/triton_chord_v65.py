# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Fused Triton Kernels for Chord v6.5 (CUDA sm_75+/sm_86+ & ROCm gfx906+).

Standalone, per-instance opt-in acceleration layer for `ChordV65` (zero edits to
`models_chord_v65.py` or `run_v65_benchmark.py`, zero global monkeypatching,
deepcopy-safe, and cleanly reversible via `disable_triton_v65`).

Kernel suite & verified hardware budgets:
  1. Kernel 1 — Fused 3-Factor Clos-Monarch Linear (`triton_clos3_linear`):
     - Forward (`expand` and `reduce`): `BLOCK_T=16, num_warps=8, num_stages=1`
       (~16 KiB shared memory, 0 spills on T4 sm_75 and RTX 3090 sm_86).
     - Exact CUDA AMP FP16 reduction contract: rounds each copy's stage-3 output
       to FP16 before FP32 reduction and returns FP32 under CUDA AMP FP16
       (matching eager `y @ b3.mT` -> FP16 followed by `y.sum(0)` -> FP32).
     - Backward: explicit FP32 partial-gradient accumulation. Uses persistent
       split-K (`BLOCK_T=16, 8 warps, 1 stage`, ~72 KiB, 0 spills) on sm_80+
       FP16, and a chunked non-persistent 1-tile-per-program kernel (`BLOCK_T=16,
       8 warps, 1 stage`, ~48 KiB, 0 spills) on sm_75 FP16, plus a 2-pass low-SRAM
       FP32 backward that stays within 64 KiB on all targets.
     - Hardware note: Triton 3.8/3.9 disables `mma.sync` lowering on sm_75 (T4)
       and falls back to FMA, whereas sm_80+ (RTX 3090/A100/H100) emits Tensor
       Core `mma.sync`. Use `use_clos3=False` on sm_75 if cuBLAS beats FMA.
  2. Kernel 2 — Chunked Triangular Gated Delta (`triton_chunkwise_gated_delta`):
     - Stage A runs exact batched unit-lower `torch.linalg.solve_triangular`
       (zero Python chunk loop; dedicated Triton Stage-A fusion is Phase 2 after
       per-stage GPU profiling).
     - Stage B fuses the inter-chunk recurrence into a value-column-tiled
       (`DV=min(16, D)`, `num_warps=8, num_stages=1`) SRAM kernel (~24 KiB fwd,
       ~48 KiB bwd on T4/3090).
     - History-free forward specialization (`SAVE_HIST=False`) when gradients are
       disabled (automatically used during reversible no-grad forward & eval),
       saving ~48 MiB/layer of `S_hist`/`E_hist` HBM writes with bit-identical
       forward outputs.
  3. Kernel 3 — Fused Causal Banded W-Window Softmax Attention (`triton_window_attn`):
     - FlashAttention-style banded kernel with learned per-head `null_key`
       (value = 0) at `BLOCK_M=16, BLOCK_N=16, num_warps=4, num_stages=1`
       (~12/17/16 KiB shared memory, 0 spills on T4 sm_75, RTX 3090 sm_86, and
       MI50 gfx906).
     - Saves `row_max` and `inv_sum` separately (eliminating large-logit LSE
       cancellation) and masks out-of-window scores before `tl.exp`.
  4. Kernel 4 — Bit-Exact Checked Q30 Packed-Rail Ops (`triton_unpack_dequantize`,
     `triton_quantize_df_shear`, `triton_quantize_dg_update_packed`):
     - Uses backend-dispatched `triton.language.extra.libdevice.rint` for exact
       IEEE-754 round-to-nearest-even (`cvt.rni.f32.f32` / `v_rndne_f32`).
     - Splits `df` shear quantization (`qf, t_f`) from `dg` quantization +
       checked `PackedRailPair` update (`sign in (-1, 1)`), eliminating redundant
       `df` quantization and wiring directly into per-model reversible forward
       and backward replay (`_TritonLatticeReversibleSeqShearV65`).

Usage:
  python3 -B triton_chord_v65.py --self-test
  python3 -B triton_chord_v65.py --benchmark
"""
import argparse
import copy
import json
import math
import sys
import time
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

V65_DIR = Path(__file__).resolve().parent
V61_DIR = V65_DIR.parent / "v6_1_colab"
V64_DIR = V65_DIR.parent / "v6_4_colab"
for _d in (V61_DIR, V64_DIR, V65_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v61 as v61  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v63 as v63  # noqa: E402
import models_chord_v65 as v65  # noqa: E402
import models_dense as md  # noqa: E402

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    libdevice = None
    HAS_TRITON = False


def _device_supports_ampere_smem(device: torch.device) -> bool:
    """Return True if CUDA device has >= 99 KiB shared memory / sm_80+ (not ROCm/sm_75)."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


if HAS_TRITON:
    # =========================================================================
    # KERNEL 1: Fused 3-Factor Clos-Monarch Linear (Forward + Deterministic Bwd)
    # =========================================================================
    # Algebraic spec (matching `v62.ClosMonarchLinear.forward`):
    #   x_ba: [T, in_copies, B, A]
    #   y1[m, b, t, a1] = sum_{a0} x[t, m_in, b, a0] * b1[m, b, a1, a0]
    #   y2[m, a1, t, b1] = sum_{b0} y1[m, b0, t, a1] * b2[m, a1, b1, b0]
    #   y3[m, b1, t, a2] = sum_{a1} y2[m, a1, t, b1] * b3[m, b1, a2, a1]
    #   expand (in_copies=1, out_copies=M): out[t, m, b1, a2] = y3
    #   reduce (in_copies=M, out_copies=1): out[t, 0, b1, a2] = sum_m round_if_fp16(y3)

    @triton.jit
    def _clos3_fwd_expand_kernel(
        X_ptr, B1_ptr, B2_ptr, B3_ptr, OUT_ptr,
        T,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_FP16: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_t = offs_t < T
        mask_b = offs_b < B
        mask_a = offs_a < A
        dot_dtype = tl.float16 if IS_FP16 else tl.float32

        x_ptrs = (
            X_ptr
            + offs_t[None, :, None] * (B * A)
            + offs_b[:, None, None] * A
            + offs_a[None, None, :]
        )
        x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(dot_dtype)

        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b1_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, None, :] * A
            + offs_a[None, :, None]
        )
        b1_t = tl.load(b1_ptrs, mask=b1_mask, other=0.0).to(dot_dtype)
        y1 = tl.dot(x, b1_t, out_dtype=tl.float32, input_precision="ieee").to(dot_dtype)

        y1_t = tl.permute(y1, (2, 1, 0))
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]
        b2_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, None, :] * B
            + offs_b[None, :, None]
        )
        b2_t = tl.load(b2_ptrs, mask=b2_mask, other=0.0).to(dot_dtype)
        y2_t = tl.dot(y1_t, b2_t, out_dtype=tl.float32, input_precision="ieee").to(dot_dtype)

        y2 = tl.permute(y2_t, (2, 1, 0))
        b3_ptrs = (
            B3_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, None, :] * A
            + offs_a[None, :, None]
        )
        b3_t = tl.load(b3_ptrs, mask=b1_mask, other=0.0).to(dot_dtype)
        y3 = tl.dot(y2, b3_t, out_dtype=tl.float32, input_precision="ieee")

        y3_out = tl.permute(y3, (1, 0, 2)).to(dot_dtype)
        out_ptrs = (
            OUT_ptr
            + offs_t[:, None, None] * (M * B * A)
            + pid_m * (B * A)
            + offs_b[None, :, None] * A
            + offs_a[None, None, :]
        )
        out_mask = mask_t[:, None, None] & mask_b[None, :, None] & mask_a[None, None, :]
        tl.store(out_ptrs, y3_out, mask=out_mask)

    @triton.jit
    def _clos3_fwd_reduce_kernel(
        X_ptr, B1_ptr, B2_ptr, B3_ptr, OUT_ptr,
        T,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_FP16: tl.constexpr,
        OUT_FP16: tl.constexpr,
    ):
        pid_t = tl.program_id(0)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_t = offs_t < T
        mask_b = offs_b < B
        mask_a = offs_a < A
        dot_dtype = tl.float16 if IS_FP16 else tl.float32

        x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]
        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]

        acc = tl.zeros((B_PAD, BLOCK_T, A_PAD), dtype=tl.float32)
        for m in tl.static_range(M):
            x_ptrs = (
                X_ptr
                + offs_t[None, :, None] * (M * B * A)
                + m * (B * A)
                + offs_b[:, None, None] * A
                + offs_a[None, None, :]
            )
            x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(dot_dtype)

            b1_ptrs = (
                B1_ptr + m * (B * A * A)
                + offs_b[:, None, None] * (A * A)
                + offs_a[None, None, :] * A
                + offs_a[None, :, None]
            )
            b1_t = tl.load(b1_ptrs, mask=b1_mask, other=0.0).to(dot_dtype)
            y1 = tl.dot(x, b1_t, out_dtype=tl.float32, input_precision="ieee").to(dot_dtype)

            y1_t = tl.permute(y1, (2, 1, 0))
            b2_ptrs = (
                B2_ptr + m * (A * B * B)
                + offs_a[:, None, None] * (B * B)
                + offs_b[None, None, :] * B
                + offs_b[None, :, None]
            )
            b2_t = tl.load(b2_ptrs, mask=b2_mask, other=0.0).to(dot_dtype)
            y2_t = tl.dot(y1_t, b2_t, out_dtype=tl.float32, input_precision="ieee").to(dot_dtype)

            y2 = tl.permute(y2_t, (2, 1, 0))
            b3_ptrs = (
                B3_ptr + m * (B * A * A)
                + offs_b[:, None, None] * (A * A)
                + offs_a[None, None, :] * A
                + offs_a[None, :, None]
            )
            b3_t = tl.load(b3_ptrs, mask=b1_mask, other=0.0).to(dot_dtype)
            part = tl.dot(y2, b3_t, out_dtype=tl.float32, input_precision="ieee")
            # Match eager CUDA FP16 matmul output rounding before FP32 sum across copies
            if IS_FP16:
                part = part.to(tl.float16).to(tl.float32)
            acc += part

        out_val = tl.permute(acc, (1, 0, 2))
        if OUT_FP16:
            out_val = out_val.to(tl.float16)
        out_ptrs = (
            OUT_ptr
            + offs_t[:, None, None] * (B * A)
            + offs_b[None, :, None] * A
            + offs_a[None, None, :]
        )
        out_mask = mask_t[:, None, None] & mask_b[None, :, None] & mask_a[None, None, :]
        tl.store(out_ptrs, out_val, mask=out_mask)

    @triton.jit
    def _clos3_bwd_splitk_fp16_kernel(
        X_ptr, DY_ptr, B1_ptr, B2_ptr, B3_ptr,
        DX_ptr, DB1_part_ptr, DB2_part_ptr, DB3_part_ptr,
        T, NUM_SPLITS,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_REDUCE: tl.constexpr,
    ):
        """Ampere+ (sm_80+, >=99 KiB smem) FP16 persistent split-K backward (72 KiB, 0 spills)."""
        pid_s = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_b = offs_b < B
        mask_a = offs_a < A

        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]

        b1_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        b1 = tl.load(b1_ptrs, mask=b1_mask, other=0.0).to(tl.float16)
        b1_t = tl.permute(b1, (0, 2, 1))

        b2_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B
            + offs_b[None, None, :]
        )
        b2 = tl.load(b2_ptrs, mask=b2_mask, other=0.0).to(tl.float16)
        b2_t = tl.permute(b2, (0, 2, 1))

        b3_ptrs = (
            B3_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        b3 = tl.load(b3_ptrs, mask=b1_mask, other=0.0).to(tl.float16)

        acc_db1 = tl.zeros((B_PAD, A_PAD, A_PAD), dtype=tl.float32)
        acc_db2 = tl.zeros((A_PAD, B_PAD, B_PAD), dtype=tl.float32)
        acc_db3 = tl.zeros((B_PAD, A_PAD, A_PAD), dtype=tl.float32)

        num_tiles = tl.cdiv(T, BLOCK_T)
        for tile_idx in range(pid_s, num_tiles, NUM_SPLITS):
            offs_t = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
            mask_t = offs_t < T
            x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]

            if IS_REDUCE:
                x_ptrs = (
                    X_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                    + offs_b[:, None, None] * A + offs_a[None, None, :]
                )
                dy_ptrs = (
                    DY_ptr + offs_t[None, :, None] * (B * A)
                    + offs_b[:, None, None] * A + offs_a[None, None, :]
                )
            else:
                x_ptrs = (
                    X_ptr + offs_t[None, :, None] * (B * A)
                    + offs_b[:, None, None] * A + offs_a[None, None, :]
                )
                dy_ptrs = (
                    DY_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                    + offs_b[:, None, None] * A + offs_a[None, None, :]
                )

            x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float16)
            dy3 = tl.load(dy_ptrs, mask=x_mask, other=0.0).to(tl.float16)

            y1 = tl.dot(x, b1_t, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
            y1_t = tl.permute(y1, (2, 1, 0))
            y2_t = tl.dot(y1_t, b2_t, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
            y2 = tl.permute(y2_t, (2, 1, 0))

            dy2 = tl.dot(dy3, b3, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
            acc_db3 += tl.dot(tl.permute(dy3, (0, 2, 1)), y2, out_dtype=tl.float32, input_precision="ieee")

            dy2_t = tl.permute(dy2, (2, 1, 0))
            dy1_t = tl.dot(dy2_t, b2, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
            acc_db2 += tl.dot(tl.permute(dy2_t, (0, 2, 1)), y1_t, out_dtype=tl.float32, input_precision="ieee")

            dy1 = tl.permute(dy1_t, (2, 1, 0))
            dx = tl.dot(dy1, b1, out_dtype=tl.float32, input_precision="ieee")
            acc_db1 += tl.dot(tl.permute(dy1, (0, 2, 1)), x, out_dtype=tl.float32, input_precision="ieee")

            # Store FP32 DX partials (no premature FP16 rounding before cross-copy reduction)
            dx_store = tl.permute(dx, (1, 0, 2))
            out_mask = mask_t[:, None, None] & mask_b[None, :, None] & mask_a[None, None, :]
            if IS_REDUCE:
                dx_ptrs = (
                    DX_ptr + offs_t[:, None, None] * (M * B * A) + pid_m * (B * A)
                    + offs_b[None, :, None] * A + offs_a[None, None, :]
                )
            else:
                dx_ptrs = (
                    DX_ptr + pid_m * (T * B * A) + offs_t[:, None, None] * (B * A)
                    + offs_b[None, :, None] * A + offs_a[None, None, :]
                )
            tl.store(dx_ptrs, dx_store, mask=out_mask)

        split_off_13 = (pid_s * M + pid_m) * (B * A * A)
        p13 = (
            offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        tl.store(DB1_part_ptr + split_off_13 + p13, acc_db1, mask=b1_mask)
        tl.store(DB3_part_ptr + split_off_13 + p13, acc_db3, mask=b1_mask)

        split_off_2 = (pid_s * M + pid_m) * (A * B * B)
        p2 = (
            offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B
            + offs_b[None, None, :]
        )
        tl.store(DB2_part_ptr + split_off_2 + p2, acc_db2, mask=b2_mask)

    @triton.jit
    def _clos3_bwd_onetile_fp16_kernel(
        X_ptr, DY_ptr, B1_ptr, B2_ptr, B3_ptr,
        DX_ptr, DB1_part_ptr, DB2_part_ptr, DB3_part_ptr,
        T, TILE_OFFSET,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_REDUCE: tl.constexpr,
    ):
        """64 KiB-safe non-persistent 1-tile-per-program FP16 backward (48 KiB, 0 spills on T4)."""
        pid_tile = tl.program_id(0)
        pid_m = tl.program_id(1)
        tile_idx = TILE_OFFSET + pid_tile

        offs_t = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_t = offs_t < T
        mask_b = offs_b < B
        mask_a = offs_a < A

        x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]
        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]

        if IS_REDUCE:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
            dy_ptrs = (
                DY_ptr + offs_t[None, :, None] * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        else:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
            dy_ptrs = (
                DY_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )

        x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float16)

        # On-demand B1^T load -> Y1
        b1_t_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, None, :] * A
            + offs_a[None, :, None]
        )
        b1_t = tl.load(b1_t_ptrs, mask=b1_mask, other=0.0).to(tl.float16)
        y1 = tl.dot(x, b1_t, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
        y1_t = tl.permute(y1, (2, 1, 0))

        # On-demand B2^T load -> Y2
        b2_t_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, None, :] * B
            + offs_b[None, :, None]
        )
        b2_t = tl.load(b2_t_ptrs, mask=b2_mask, other=0.0).to(tl.float16)
        y2_t = tl.dot(y1_t, b2_t, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
        y2 = tl.permute(y2_t, (2, 1, 0))

        # Stage 3 backward: store DB3 immediately to release live state
        dy3 = tl.load(dy_ptrs, mask=x_mask, other=0.0).to(tl.float16)
        b3_ptrs = (
            B3_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        b3 = tl.load(b3_ptrs, mask=b1_mask, other=0.0).to(tl.float16)
        dy2 = tl.dot(dy3, b3, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
        db3 = tl.dot(tl.permute(dy3, (0, 2, 1)), y2, out_dtype=tl.float32, input_precision="ieee")
        tile_off_13 = (pid_tile * M + pid_m) * (B * A * A)
        p13 = (
            offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        tl.store(DB3_part_ptr + tile_off_13 + p13, db3, mask=b1_mask)

        # Stage 2 backward: store DB2 immediately
        dy2_t = tl.permute(dy2, (2, 1, 0))
        b2_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B
            + offs_b[None, None, :]
        )
        b2 = tl.load(b2_ptrs, mask=b2_mask, other=0.0).to(tl.float16)
        dy1_t = tl.dot(dy2_t, b2, out_dtype=tl.float32, input_precision="ieee").to(tl.float16)
        db2 = tl.dot(tl.permute(dy2_t, (0, 2, 1)), y1_t, out_dtype=tl.float32, input_precision="ieee")
        tile_off_2 = (pid_tile * M + pid_m) * (A * B * B)
        p2 = (
            offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B
            + offs_b[None, None, :]
        )
        tl.store(DB2_part_ptr + tile_off_2 + p2, db2, mask=b2_mask)

        # Stage 1 backward: store DX (FP32) and DB1 immediately
        dy1 = tl.permute(dy1_t, (2, 1, 0))
        b1_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        b1 = tl.load(b1_ptrs, mask=b1_mask, other=0.0).to(tl.float16)
        dx = tl.dot(dy1, b1, out_dtype=tl.float32, input_precision="ieee")
        db1 = tl.dot(tl.permute(dy1, (0, 2, 1)), x, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DB1_part_ptr + tile_off_13 + p13, db1, mask=b1_mask)

        dx_store = tl.permute(dx, (1, 0, 2))
        out_mask = mask_t[:, None, None] & mask_b[None, :, None] & mask_a[None, None, :]
        if IS_REDUCE:
            dx_ptrs = (
                DX_ptr + offs_t[:, None, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[None, :, None] * A + offs_a[None, None, :]
            )
        else:
            dx_ptrs = (
                DX_ptr + pid_m * (T * B * A) + offs_t[:, None, None] * (B * A)
                + offs_b[None, :, None] * A + offs_a[None, None, :]
            )
        tl.store(dx_ptrs, dx_store, mask=out_mask)

    @triton.jit
    def _clos3_bwd_fp32_recompute_kernel(
        X_ptr, B1_ptr, B2_ptr, Y1_ptr, Y2_ptr,
        T, TILE_OFFSET, CHUNK_T,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_REDUCE: tl.constexpr,
    ):
        """Pass 1 of 64 KiB-safe FP32 backward: recompute Y1 and Y2 for one token chunk."""
        pid_tile = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_local = pid_tile * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t = (TILE_OFFSET + pid_tile) * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_t = (offs_t < T) & (offs_local < CHUNK_T)
        mask_b = offs_b < B
        mask_a = offs_a < A

        x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]
        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]

        if IS_REDUCE:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        else:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)

        b1_t_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, None, :] * A
            + offs_a[None, :, None]
        )
        b1_t = tl.load(b1_t_ptrs, mask=b1_mask, other=0.0)
        y1 = tl.dot(x, b1_t, out_dtype=tl.float32, input_precision="ieee")
        y1_t = tl.permute(y1, (2, 1, 0))

        # Store Y1_t as [M, CHUNK_T, A, B]
        y1_out_mask = mask_t[None, :, None] & mask_a[:, None, None] & mask_b[None, None, :]
        y1_ptrs = (
            Y1_ptr + pid_m * (CHUNK_T * A * B)
            + offs_local[None, :, None] * (A * B)
            + offs_a[:, None, None] * B
            + offs_b[None, None, :]
        )
        tl.store(y1_ptrs, y1_t, mask=y1_out_mask)

        b2_t_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, None, :] * B
            + offs_b[None, :, None]
        )
        b2_t = tl.load(b2_t_ptrs, mask=b2_mask, other=0.0)
        y2_t = tl.dot(y1_t, b2_t, out_dtype=tl.float32, input_precision="ieee")
        y2 = tl.permute(y2_t, (2, 1, 0))

        # Store Y2 as [M, CHUNK_T, B, A]
        y2_ptrs = (
            Y2_ptr + pid_m * (CHUNK_T * B * A)
            + offs_local[None, :, None] * (B * A)
            + offs_b[:, None, None] * A
            + offs_a[None, None, :]
        )
        tl.store(y2_ptrs, y2, mask=x_mask)

    @triton.jit
    def _clos3_bwd_fp32_grads_kernel(
        X_ptr, Y1_ptr, Y2_ptr, DY_ptr, B1_ptr, B2_ptr, B3_ptr,
        DX_ptr, DB1_part_ptr, DB2_part_ptr, DB3_part_ptr,
        T, TILE_OFFSET, CHUNK_T,
        M: tl.constexpr, B: tl.constexpr, A: tl.constexpr,
        B_PAD: tl.constexpr, A_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        IS_REDUCE: tl.constexpr,
    ):
        """Pass 2 of 64 KiB-safe FP32 backward: at most 2 live FP32 blocks at any point."""
        pid_tile = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_local = pid_tile * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t = (TILE_OFFSET + pid_tile) * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_b = tl.arange(0, B_PAD)
        offs_a = tl.arange(0, A_PAD)
        mask_t = (offs_t < T) & (offs_local < CHUNK_T)
        mask_b = offs_b < B
        mask_a = offs_a < A

        x_mask = mask_b[:, None, None] & mask_t[None, :, None] & mask_a[None, None, :]
        y1_mask = mask_a[:, None, None] & mask_t[None, :, None] & mask_b[None, None, :]
        b1_mask = mask_b[:, None, None] & mask_a[None, :, None] & mask_a[None, None, :]
        b2_mask = mask_a[:, None, None] & mask_b[None, :, None] & mask_b[None, None, :]
        tile_off_13 = (pid_tile * M + pid_m) * (B * A * A)
        p13 = (
            offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A
            + offs_a[None, None, :]
        )
        tile_off_2 = (pid_tile * M + pid_m) * (A * B * B)
        p2 = (
            offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B
            + offs_b[None, None, :]
        )

        # Stage 3: load DY3, B3, Y2 -> DY2, DB3
        if IS_REDUCE:
            dy_ptrs = (
                DY_ptr + offs_t[None, :, None] * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        else:
            dy_ptrs = (
                DY_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        dy3 = tl.load(dy_ptrs, mask=x_mask, other=0.0)
        y2_ptrs = (
            Y2_ptr + pid_m * (CHUNK_T * B * A)
            + offs_local[None, :, None] * (B * A)
            + offs_b[:, None, None] * A + offs_a[None, None, :]
        )
        y2 = tl.load(y2_ptrs, mask=x_mask, other=0.0)
        db3 = tl.dot(tl.permute(dy3, (0, 2, 1)), y2, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DB3_part_ptr + tile_off_13 + p13, db3, mask=b1_mask)

        b3_ptrs = (
            B3_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A + offs_a[None, None, :]
        )
        b3 = tl.load(b3_ptrs, mask=b1_mask, other=0.0)
        dy2 = tl.dot(dy3, b3, out_dtype=tl.float32, input_precision="ieee")

        # Stage 2: load Y1_t, B2 -> DY1_t, DB2
        dy2_t = tl.permute(dy2, (2, 1, 0))
        y1_ptrs = (
            Y1_ptr + pid_m * (CHUNK_T * A * B)
            + offs_local[None, :, None] * (A * B)
            + offs_a[:, None, None] * B + offs_b[None, None, :]
        )
        y1_t = tl.load(y1_ptrs, mask=y1_mask, other=0.0)
        db2 = tl.dot(tl.permute(dy2_t, (0, 2, 1)), y1_t, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DB2_part_ptr + tile_off_2 + p2, db2, mask=b2_mask)

        b2_ptrs = (
            B2_ptr + pid_m * (A * B * B)
            + offs_a[:, None, None] * (B * B)
            + offs_b[None, :, None] * B + offs_b[None, None, :]
        )
        b2 = tl.load(b2_ptrs, mask=b2_mask, other=0.0)
        dy1_t = tl.dot(dy2_t, b2, out_dtype=tl.float32, input_precision="ieee")

        # Stage 1: load X, B1 -> DX, DB1
        dy1 = tl.permute(dy1_t, (2, 1, 0))
        if IS_REDUCE:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        else:
            x_ptrs = (
                X_ptr + offs_t[None, :, None] * (B * A)
                + offs_b[:, None, None] * A + offs_a[None, None, :]
            )
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        db1 = tl.dot(tl.permute(dy1, (0, 2, 1)), x, out_dtype=tl.float32, input_precision="ieee")
        tl.store(DB1_part_ptr + tile_off_13 + p13, db1, mask=b1_mask)

        b1_ptrs = (
            B1_ptr + pid_m * (B * A * A)
            + offs_b[:, None, None] * (A * A)
            + offs_a[None, :, None] * A + offs_a[None, None, :]
        )
        b1 = tl.load(b1_ptrs, mask=b1_mask, other=0.0)
        dx = tl.dot(dy1, b1, out_dtype=tl.float32, input_precision="ieee")

        dx_store = tl.permute(dx, (1, 0, 2))
        out_mask = mask_t[:, None, None] & mask_b[None, :, None] & mask_a[None, None, :]
        if IS_REDUCE:
            dx_ptrs = (
                DX_ptr + offs_t[:, None, None] * (M * B * A) + pid_m * (B * A)
                + offs_b[None, :, None] * A + offs_a[None, None, :]
            )
        else:
            dx_ptrs = (
                DX_ptr + pid_m * (T * B * A) + offs_t[:, None, None] * (B * A)
                + offs_b[None, :, None] * A + offs_a[None, None, :]
            )
        tl.store(dx_ptrs, dx_store, mask=out_mask)

    # =========================================================================
    # KERNEL 2: Value-Column-Tiled Chunked Triangular Gated Delta (Stage B)
    # =========================================================================
    # Tiles the `[D, D]` state into `N_VT = D // DV` independent `[D, DV]`
    # value-column panels (`DV=min(16, D)`, `num_warps=8, num_stages=1`):
    #   - T4 forward: 24 KiB shared, 0 B spills
    #   - T4 backward: 48 KiB shared
    #   - `SAVE_HIST=False` eliminates 48 MiB/layer of S_hist/E_hist HBM writes
    #     during reversible no-grad forward while remaining bit-identical.

    @triton.jit
    def _delta_state_recurrence_fwd_kernel(
        Q_ptr, K_ptr, U_ptr, W_ptr, EK_ptr, DEC_ptr, BEF_ptr, THR_ptr,
        Y_ptr, S_hist_ptr, E_hist_ptr, S_final_ptr,
        NC,
        C: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, N_VT: tl.constexpr,
        SAVE_HIST: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_vt = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_v = pid_vt * DV + tl.arange(0, DV)
        offs_dv = tl.arange(0, DV)

        base_cd = pid_bh * NC * C * D
        base_cc = pid_bh * NC * C * C
        base_c = pid_bh * NC * C
        base_s = pid_bh * NC
        base_s_hist = (pid_bh * N_VT + pid_vt) * NC * D * DV
        base_e_hist = (pid_bh * N_VT + pid_vt) * NC * C * DV

        S = tl.zeros((D, DV), dtype=tl.float32)

        for c in range(0, NC):
            if SAVE_HIST:
                sh_ptrs = S_hist_ptr + base_s_hist + c * (D * DV) + offs_d[:, None] * DV + offs_dv[None, :]
                tl.store(sh_ptrs, S)

            cd_off = base_cd + c * (C * D) + offs_c[:, None] * D + offs_d[None, :]
            cv_off = base_cd + c * (C * D) + offs_c[:, None] * D + offs_v[None, :]
            q_c = tl.load(Q_ptr + cd_off)
            k_c = tl.load(K_ptr + cd_off)
            u_v = tl.load(U_ptr + cv_off)
            w_c = tl.load(W_ptr + cd_off)

            ek_ptrs = EK_ptr + base_cd + c * (D * C) + offs_d[:, None] * C + offs_c[None, :]
            ek_c = tl.load(ek_ptrs)

            dec_c = tl.load(DEC_ptr + base_s + c)
            bef_c = tl.load(BEF_ptr + base_c + c * C + offs_c)
            thr_ptrs = THR_ptr + base_cc + c * (C * C) + offs_c[:, None] * C + offs_c[None, :]
            thr_c = tl.load(thr_ptrs)

            # E_tile = U_tile - W_c @ S_tile
            e_v = u_v - tl.dot(w_c, S, out_dtype=tl.float32, input_precision="ieee")
            if SAVE_HIST:
                eh_ptrs = E_hist_ptr + base_e_hist + c * (C * DV) + offs_c[:, None] * DV + offs_dv[None, :]
                tl.store(eh_ptrs, e_v)

            # Y_tile = (Q_c * before_c[:, None]) @ S_tile + ((Q_c @ K_c^T) * through_c) @ E_tile
            q_pre = q_c * bef_c[:, None]
            qk = tl.dot(q_c, tl.trans(k_c), out_dtype=tl.float32, input_precision="ieee") * thr_c
            y_v = (
                tl.dot(q_pre, S, out_dtype=tl.float32, input_precision="ieee")
                + tl.dot(qk, e_v, out_dtype=tl.float32, input_precision="ieee")
            )
            tl.store(Y_ptr + cv_off, y_v)

            # S_tile <- dec_c * S_tile + ek_c @ E_tile
            S = dec_c * S + tl.dot(ek_c, e_v, out_dtype=tl.float32, input_precision="ieee")

        sf_ptrs = S_final_ptr + pid_bh * (D * D) + offs_d[:, None] * D + offs_v[None, :]
        tl.store(sf_ptrs, S)

    @triton.jit
    def _delta_state_recurrence_bwd_kernel(
        Q_ptr, K_ptr, W_ptr, EK_ptr, DEC_ptr, BEF_ptr, THR_ptr,
        S_hist_ptr, E_hist_ptr, DY_ptr, DS_final_ptr,
        DQ_part_ptr, DK_part_ptr, DU_ptr, DW_part_ptr,
        DEK_part_ptr, DDEC_part_ptr, DBEF_part_ptr, DTHR_part_ptr,
        NC, BH,
        HAS_DY: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        C: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, N_VT: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_vt = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, D)
        offs_v = pid_vt * DV + tl.arange(0, DV)
        offs_dv = tl.arange(0, DV)

        base_cd = pid_bh * NC * C * D
        base_cc = pid_bh * NC * C * C
        base_c = pid_bh * NC * C
        base_s = pid_bh * NC
        base_s_hist = (pid_bh * N_VT + pid_vt) * NC * D * DV
        base_e_hist = (pid_bh * N_VT + pid_vt) * NC * C * DV

        # Partial gradient tile offsets: layout [N_VT, BH, NC, ...]
        vt_cd_base = (pid_vt * BH + pid_bh) * NC * C * D
        vt_cc_base = (pid_vt * BH + pid_bh) * NC * C * C
        vt_c_base = (pid_vt * BH + pid_bh) * NC * C
        vt_s_base = (pid_vt * BH + pid_bh) * NC

        if HAS_DS_FINAL:
            dS = tl.load(DS_final_ptr + pid_bh * (D * D) + offs_d[:, None] * D + offs_v[None, :])
        else:
            dS = tl.zeros((D, DV), dtype=tl.float32)

        for rev_i in range(0, NC):
            c = NC - 1 - rev_i
            cd_off = base_cd + c * (C * D) + offs_c[:, None] * D + offs_d[None, :]
            cv_off = base_cd + c * (C * D) + offs_c[:, None] * D + offs_v[None, :]
            cc_off = base_cc + c * (C * C) + offs_c[:, None] * C + offs_c[None, :]
            dc_off = base_cd + c * (D * C) + offs_d[:, None] * C + offs_c[None, :]

            S_v = tl.load(S_hist_ptr + base_s_hist + c * (D * DV) + offs_d[:, None] * DV + offs_dv[None, :])
            e_v = tl.load(E_hist_ptr + base_e_hist + c * (C * DV) + offs_c[:, None] * DV + offs_dv[None, :])
            w_c = tl.load(W_ptr + cd_off)
            ek_c = tl.load(EK_ptr + dc_off)
            dec_c = tl.load(DEC_ptr + base_s + c)

            # Adjoint of S'_{tile} = dec_c * S_tile + ek_c @ E_tile
            d_dec = tl.sum(dS * S_v)
            d_ek = tl.dot(dS, tl.trans(e_v), out_dtype=tl.float32, input_precision="ieee")
            dE_v = tl.dot(tl.trans(ek_c), dS, out_dtype=tl.float32, input_precision="ieee")

            if HAS_DY:
                dy_v = tl.load(DY_ptr + cv_off)
                q_c = tl.load(Q_ptr + cd_off)
                k_c = tl.load(K_ptr + cd_off)
                bef_c = tl.load(BEF_ptr + base_c + c * C + offs_c)
                thr_c = tl.load(THR_ptr + cc_off)

                q_pre = q_c * bef_c[:, None]
                dQ_pre = tl.dot(dy_v, tl.trans(S_v), out_dtype=tl.float32, input_precision="ieee")
                d_bef = tl.sum(dQ_pre * q_c, axis=1)
                dS_from_y = tl.dot(tl.trans(q_pre), dy_v, out_dtype=tl.float32, input_precision="ieee")

                qk_raw = tl.dot(q_c, tl.trans(k_c), out_dtype=tl.float32, input_precision="ieee")
                a_intra = qk_raw * thr_c
                dA = tl.dot(dy_v, tl.trans(e_v), out_dtype=tl.float32, input_precision="ieee")
                d_thr = dA * qk_raw
                dQK = dA * thr_c
                dQ_c = dQ_pre * bef_c[:, None] + tl.dot(dQK, k_c, out_dtype=tl.float32, input_precision="ieee")
                dK_c = tl.dot(tl.trans(dQK), q_c, out_dtype=tl.float32, input_precision="ieee")
                dE_v = dE_v + tl.dot(tl.trans(a_intra), dy_v, out_dtype=tl.float32, input_precision="ieee")

                vt_cd_off = vt_cd_base + c * (C * D) + offs_c[:, None] * D + offs_d[None, :]
                vt_cc_off = vt_cc_base + c * (C * C) + offs_c[:, None] * C + offs_c[None, :]
                tl.store(DQ_part_ptr + vt_cd_off, dQ_c)
                tl.store(DK_part_ptr + vt_cd_off, dK_c)
                tl.store(DBEF_part_ptr + vt_c_base + c * C + offs_c, d_bef)
                tl.store(DTHR_part_ptr + vt_cc_off, d_thr)
            else:
                dS_from_y = tl.zeros((D, DV), dtype=tl.float32)

            # Adjoint of E_tile = U_tile - W_c @ S_tile
            dW_c = -tl.dot(dE_v, tl.trans(S_v), out_dtype=tl.float32, input_precision="ieee")
            dS_from_e = -tl.dot(tl.trans(w_c), dE_v, out_dtype=tl.float32, input_precision="ieee")

            # Propagate dS_tile to chunk c - 1
            dS = dec_c * dS + dS_from_y + dS_from_e

            vt_cd_off = vt_cd_base + c * (C * D) + offs_c[:, None] * D + offs_d[None, :]
            vt_dc_off = vt_cd_base + c * (D * C) + offs_d[:, None] * C + offs_c[None, :]
            tl.store(DU_ptr + cv_off, dE_v)
            tl.store(DW_part_ptr + vt_cd_off, dW_c)
            tl.store(DEK_part_ptr + vt_dc_off, d_ek)
            tl.store(DDEC_part_ptr + vt_s_base + c, d_dec)

    # =========================================================================
    # KERNEL 3: Fused Causal Banded W-Window Softmax Attention (+ null_key)
    # =========================================================================
    # Exact match to `MixerV65.window_read(q_rot, k_rot, v, null_key)` in FP32.
    # Default config: BLOCK_M=16, BLOCK_N=16, num_warps=4, num_stages=1
    # (12/17/16 KiB shared memory, 0 spills across T4 sm_75, 3090 sm_86, MI50).

    @triton.jit
    def _window_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, NULLK_ptr, OUT_ptr, ROW_MAX_ptr, INV_SUM_ptr,
        N, H, SCALE,
        W: tl.constexpr, D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        h_idx = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < N

        bh_off = pid_bh * N * D
        q = tl.load(Q_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        null_k = tl.load(NULLK_ptr + h_idx * D + offs_d)

        l_null = tl.sum(q * null_k[None, :], axis=1) * SCALE
        m_i = tl.where(mask_m, l_null, 0.0)
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        m_start = pid_m * BLOCK_M
        k_lo = tl.maximum(0, m_start - W + 1)
        nb_start = k_lo // BLOCK_N
        nb_end = tl.cdiv(tl.minimum(N, m_start + BLOCK_M), BLOCK_N)

        for nb in range(nb_start, nb_end):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            k = tl.load(K_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * SCALE
            valid = (
                mask_m[:, None] & mask_n[None, :]
                & (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] > offs_m[:, None] - W)
            )
            scores = tl.where(valid, scores, -float("inf"))

            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            # Mask shifted logits BEFORE tl.exp to avoid overflow on invalid lanes
            p = tl.exp(tl.where(valid, scores - m_new[:, None], -float("inf")))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v, out_dtype=tl.float32, input_precision="ieee")
            m_i = m_new

        inv_sum = 1.0 / l_i
        out = acc * inv_sum[:, None]
        tl.store(OUT_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], out, mask=mask_m[:, None])
        tl.store(ROW_MAX_ptr + pid_bh * N + offs_m, m_i, mask=mask_m)
        tl.store(INV_SUM_ptr + pid_bh * N + offs_m, inv_sum, mask=mask_m)

    @triton.jit
    def _window_attn_bwd_dkdv_kernel(
        Q_ptr, K_ptr, V_ptr, OUT_ptr, DO_ptr, ROW_MAX_ptr, INV_SUM_ptr,
        DK_ptr, DV_ptr,
        N, SCALE,
        W: tl.constexpr, D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic KV-block backward pass computing exact dK and dV."""
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        mask_n = offs_n < N
        bh_off = pid_bh * N * D

        k = tl.load(K_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)

        n_start = pid_n * BLOCK_N
        mb_start = n_start // BLOCK_M
        mb_end = tl.cdiv(tl.minimum(N, n_start + BLOCK_N + W - 1), BLOCK_M)

        for mb in range(mb_start, mb_end):
            offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < N
            q = tl.load(Q_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            o = tl.load(OUT_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            row_max = tl.load(ROW_MAX_ptr + pid_bh * N + offs_m, mask=mask_m, other=0.0)
            inv_sum = tl.load(INV_SUM_ptr + pid_bh * N + offs_m, mask=mask_m, other=0.0)
            delta = tl.sum(do * o, axis=1)

            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * SCALE
            valid = (
                mask_m[:, None] & mask_n[None, :]
                & (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] > offs_m[:, None] - W)
            )
            p = tl.exp(tl.where(valid, scores - row_max[:, None], -float("inf"))) * inv_sum[:, None]
            dv += tl.dot(tl.trans(p), do, out_dtype=tl.float32, input_precision="ieee")

            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32, input_precision="ieee")
            ds = p * (dp - delta[:, None]) * SCALE
            dk += tl.dot(tl.trans(ds), q, out_dtype=tl.float32, input_precision="ieee")

        tl.store(DK_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], dk, mask=mask_n[:, None])
        tl.store(DV_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], dv, mask=mask_n[:, None])

    @triton.jit
    def _window_attn_bwd_dq_dnull_kernel(
        Q_ptr, K_ptr, V_ptr, NULLK_ptr, OUT_ptr, DO_ptr, ROW_MAX_ptr, INV_SUM_ptr,
        DQ_ptr, DNULL_part_ptr,
        N, H, NUM_M_BLOCKS, SCALE,
        W: tl.constexpr, D: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Zero-atomic Q-block backward pass computing exact dQ and per-block d_null_key."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        h_idx = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < N
        bh_off = pid_bh * N * D

        q = tl.load(Q_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        o = tl.load(OUT_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        row_max = tl.load(ROW_MAX_ptr + pid_bh * N + offs_m, mask=mask_m, other=0.0)
        inv_sum = tl.load(INV_SUM_ptr + pid_bh * N + offs_m, mask=mask_m, other=0.0)
        null_k = tl.load(NULLK_ptr + h_idx * D + offs_d)

        delta = tl.sum(do * o, axis=1)
        l_null = tl.sum(q * null_k[None, :], axis=1) * SCALE
        p_null = tl.exp(tl.where(mask_m, l_null - row_max, -float("inf"))) * inv_sum
        ds_null = -p_null * delta * SCALE

        dq = ds_null[:, None] * null_k[None, :]
        dnull_blk = tl.sum(ds_null[:, None] * q, axis=0)

        m_start = pid_m * BLOCK_M
        k_lo = tl.maximum(0, m_start - W + 1)
        nb_start = k_lo // BLOCK_N
        nb_end = tl.cdiv(tl.minimum(N, m_start + BLOCK_M), BLOCK_N)

        for nb in range(nb_start, nb_end):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            k = tl.load(K_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V_ptr + bh_off + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)

            scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * SCALE
            valid = (
                mask_m[:, None] & mask_n[None, :]
                & (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] > offs_m[:, None] - W)
            )
            p = tl.exp(tl.where(valid, scores - row_max[:, None], -float("inf"))) * inv_sum[:, None]
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32, input_precision="ieee")
            ds = p * (dp - delta[:, None]) * SCALE
            dq += tl.dot(ds, k, out_dtype=tl.float32, input_precision="ieee")

        tl.store(DQ_ptr + bh_off + offs_m[:, None] * D + offs_d[None, :], dq, mask=mask_m[:, None])
        tl.store(DNULL_part_ptr + (pid_bh * NUM_M_BLOCKS + pid_m) * D + offs_d, dnull_blk)

    # =========================================================================
    # KERNEL 4: Bit-Exact Checked Q30 Packed-Rail Ops (Lean checkedUpdateRail)
    # =========================================================================

    @triton.jit
    def _unpack_dequantize_kernel(
        Q_ptr, R_ptr, OUT_ptr,
        NUMEL,
        PACKED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL
        if PACKED:
            qv = tl.load(Q_ptr + offs, mask=mask, other=0).to(tl.int64)
            rv = tl.load(R_ptr + offs, mask=mask, other=0).to(tl.int64)
            full = (qv << 6) | rv
        else:
            full = tl.load(Q_ptr + offs, mask=mask, other=0).to(tl.int64)
        out = full.to(tl.float32) * (1.0 / 1073741824.0)  # 2^-30 exact
        tl.store(OUT_ptr + offs, out, mask=mask)

    @triton.jit
    def _quantize_df_shear_kernel(
        SRC_ptr, R_ptr, DF_ptr,
        QF_ptr, TF_ptr, FLAGS_ptr,
        NUMEL,
        PACKED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused checked Q30 quantization of df + exact `t_f = dequantize(sq + qf)`.

        Eliminates materializing intermediate int64 `sq` and avoids quantizing `df` twice.
        FLAGS[0] != 0 -> nonfinite or |scaled| >= 2^62 (caller raises FloatingPointError).
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL

        df = tl.load(DF_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sf = df * 1073741824.0
        lim = 4611686018427387904.0  # 2^62 exact
        bad = mask & ((sf != sf) | (tl.abs(sf) >= lim))
        if tl.sum(bad.to(tl.int32)) > 0:
            tl.atomic_or(FLAGS_ptr, 1)
            return

        qf = libdevice.rint(sf).to(tl.int64)
        if PACKED:
            sq_hi = tl.load(SRC_ptr + offs, mask=mask, other=0).to(tl.int64)
            rv = tl.load(R_ptr + offs, mask=mask, other=0).to(tl.int64)
            sq = (sq_hi << 6) | rv
        else:
            sq = tl.load(SRC_ptr + offs, mask=mask, other=0).to(tl.int64)
        t_f = (sq + qf).to(tl.float32) * (1.0 / 1073741824.0)
        tl.store(QF_ptr + offs, qf, mask=mask)
        tl.store(TF_ptr + offs, t_f, mask=mask)

    @triton.jit
    def _quantize_dg_update_kernel(
        QF_ptr, DG_ptr, DST_ptr,
        OUT_Q_ptr, FLAGS_ptr,
        NUMEL,
        SIGN: tl.constexpr,
        PACKED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused checked Q30 quantization of `dg` + `(qf + qg) * SIGN` + checked rail update.

        FLAGS[0] != 0 -> nonfinite or |scaled| >= 2^62 (caller raises FloatingPointError).
        FLAGS[1] != 0 -> residue (delta & 63) != 0 or int32 overflow (caller widens losslessly).
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NUMEL

        dg = tl.load(DG_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sg = dg * 1073741824.0
        lim = 4611686018427387904.0  # 2^62 exact
        bad = mask & ((sg != sg) | (tl.abs(sg) >= lim))
        if tl.sum(bad.to(tl.int32)) > 0:
            tl.atomic_or(FLAGS_ptr, 1)
            return

        qf = tl.load(QF_ptr + offs, mask=mask, other=0).to(tl.int64)
        qg = libdevice.rint(sg).to(tl.int64)
        delta = (qf + qg) * SIGN

        if PACKED:
            dst_q = tl.load(DST_ptr + offs, mask=mask, other=0).to(tl.int64)
            rem_bad = mask & ((delta & 63) != 0)
            q_new = dst_q + (delta >> 6)
            ovf_bad = mask & ((q_new < -2147483648) | (q_new > 2147483647))
            if tl.sum((rem_bad | ovf_bad).to(tl.int32)) > 0:
                tl.atomic_or(FLAGS_ptr + 1, 1)
                return
            tl.store(OUT_Q_ptr + offs, q_new.to(tl.int32), mask=mask)
        else:
            dst_full = tl.load(DST_ptr + offs, mask=mask, other=0).to(tl.int64)
            tl.store(OUT_Q_ptr + offs, dst_full + delta, mask=mask)


# =============================================================================
# Python Autograd Wrappers & Checked Dispatchers
# =============================================================================

def _validate_clos3_tensors(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    is_reduce: bool,
) -> tuple[int, int, int, int, int]:
    if x.ndim < 1:
        raise ValueError(f"Expected x with ndim >= 1, got shape {tuple(x.shape)}")
    if b1 is None or b2 is None or b3 is None:
        raise ValueError("Clos-3 requires non-None b1, b2, and b3 factor tensors")
    if b1.ndim != 4 or b2.ndim != 4 or b3.ndim != 4:
        raise ValueError(f"Expected 4D Clos factors, got {b1.ndim}D, {b2.ndim}D, {b3.ndim}D")
    m, b, a, a2 = b1.shape
    if m <= 0 or b <= 0 or a <= 0 or a2 != a or b2.shape != (m, a, b, b) or b3.shape != (m, b, a, a):
        raise ValueError(
            f"Malformed Clos-3 factor shapes: b1={tuple(b1.shape)}, b2={tuple(b2.shape)}, b3={tuple(b3.shape)}"
        )
    if not (b1.device == x.device and b2.device == x.device and b3.device == x.device):
        raise ValueError("Clos-3 input and factor tensors must reside on the same device")
    if not (b1.dtype == b2.dtype == b3.dtype):
        raise ValueError(f"Clos-3 factor dtypes must match, got {b1.dtype}, {b2.dtype}, {b3.dtype}")
    d = a * b
    big = m * d
    in_features = big if is_reduce else d
    out_features = d if is_reduce else big
    if x.size(-1) != in_features:
        raise ValueError(f"Expected {in_features} input features, got {x.size(-1)}")
    return m, b, a, in_features, out_features


def _eager_clos3_linear(
    x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor, is_reduce: bool
) -> torch.Tensor:
    m, b, a, in_features, out_features = _validate_clos3_tensors(x, b1, b2, b3, is_reduce)
    in_copies = m if is_reduce else 1
    y = x.reshape(-1, in_copies, b, a).permute(1, 2, 0, 3)
    y = y @ b1.mT
    y = (y.transpose(1, 3) @ b2.mT).transpose(1, 3)
    y = y @ b3.mT
    if is_reduce:
        y = y.sum(0, keepdim=True)
    return y.permute(2, 0, 1, 3).reshape(*x.shape[:-1], out_features)


def _can_use_clos3_triton(
    x: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    in_features: int,
    out_features: int,
) -> bool:
    if (not HAS_TRITON) or (not x.is_cuda) or (b1 is None) or (b2 is None) or (b3 is None):
        return False
    if x.ndim < 1 or b1.ndim != 4 or b2.ndim != 4 or b3.ndim != 4:
        return False
    if b1.device != x.device or b2.device != x.device or b3.device != x.device:
        return False
    if x.dtype not in (torch.float16, torch.float32):
        return False
    if b1.dtype not in (torch.float16, torch.float32) or b2.dtype != b1.dtype or b3.dtype != b1.dtype:
        return False
    amp_on = torch.is_autocast_enabled("cuda")
    if amp_on:
        if torch.get_autocast_dtype("cuda") != torch.float16:
            return False
    elif x.dtype != b1.dtype:
        return False
    m, b, a, a2 = b1.shape
    if m <= 0 or b <= 0 or a <= 0 or a2 != a or b2.shape != (m, a, b, b) or b3.shape != (m, b, a, a):
        return False
    d = a * b
    big = m * d
    is_reduce = in_features > out_features
    expected_in = big if is_reduce else d
    expected_out = d if is_reduce else big
    if in_features != expected_in or out_features != expected_out or x.size(-1) != in_features:
        return False
    # Whitelist padded block sizes strictly <= 16x16 (covers all d <= 256 incl. non-pow2;
    # safely falls back to eager for prime/large factors such as d=509).
    a_pad = max(16, triton.next_power_of_2(a))
    b_pad = max(16, triton.next_power_of_2(b))
    return a_pad <= 16 and b_pad <= 16 and 1 <= m <= 8


class _TritonClos3Function(torch.autograd.Function):
    """Fused 3-factor Clos-Monarch autograd with exact AMP reduce output contract
    and explicit FP32 partial-gradient accumulation in backward.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor, is_reduce: bool):
        orig_shape = x.shape
        m, b, a, expected_in, out_features = _validate_clos3_tensors(x, b1, b2, b3, is_reduce)
        if not _can_use_clos3_triton(x, b1, b2, b3, expected_in, out_features):
            raise ValueError(
                f"Unsupported Clos-3 Triton launch configuration: "
                f"b1={tuple(b1.shape)}, x={tuple(x.shape)}/{x.dtype}/{x.device}"
            )

        x_2d = x.reshape(-1, expected_in)
        t_len = x_2d.size(0)
        amp_fp16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        compute_dtype = torch.float16 if (amp_fp16 or x.dtype == torch.float16) else torch.float32
        is_fp16 = compute_dtype == torch.float16
        # Match eager CUDA AMP: reduce sums FP16 copy outputs in FP32 and returns FP32;
        # pure FP16 reduce returns FP16; expand returns compute_dtype.
        out_fp16 = is_fp16 and not (is_reduce and amp_fp16)
        out_dtype = torch.float16 if out_fp16 else torch.float32

        x_c = x_2d.to(compute_dtype).contiguous()
        b1_c = b1.to(compute_dtype).contiguous()
        b2_c = b2.to(compute_dtype).contiguous()
        b3_c = b3.to(compute_dtype).contiguous()

        a_pad = max(16, triton.next_power_of_2(a))
        b_pad = max(16, triton.next_power_of_2(b))
        block_t = 16

        out = torch.empty((t_len, out_features), device=x.device, dtype=out_dtype)

        if t_len > 0:
            if is_reduce:
                grid = (triton.cdiv(t_len, block_t),)
                _clos3_fwd_reduce_kernel[grid](
                    x_c, b1_c, b2_c, b3_c, out,
                    t_len, M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                    BLOCK_T=block_t, IS_FP16=is_fp16, OUT_FP16=out_fp16,
                    num_warps=8, num_stages=1,
                )
            else:
                grid = (triton.cdiv(t_len, block_t), m)
                _clos3_fwd_expand_kernel[grid](
                    x_c, b1_c, b2_c, b3_c, out,
                    t_len, M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                    BLOCK_T=block_t, IS_FP16=is_fp16,
                    num_warps=8, num_stages=1,
                )

        ctx.save_for_backward(x_c, b1_c, b2_c, b3_c)
        ctx.is_reduce = bool(is_reduce)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.b_dtype = b1.dtype
        ctx.compute_dtype = compute_dtype
        ctx.meta = (m, b, a, b_pad, a_pad, block_t, is_fp16)
        return out.reshape(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, b1_c, b2_c, b3_c = ctx.saved_tensors
        m, b, a, b_pad, a_pad, block_t, is_fp16 = ctx.meta
        t_len = x_c.size(0)

        # Empty-input guard BEFORE reshape (avoids `view(0, -1)` RuntimeError).
        if t_len == 0:
            return (
                torch.zeros(ctx.orig_shape, device=x_c.device, dtype=ctx.x_dtype),
                torch.zeros_like(b1_c, dtype=ctx.b_dtype),
                torch.zeros_like(b2_c, dtype=ctx.b_dtype),
                torch.zeros_like(b3_c, dtype=ctx.b_dtype),
                None,
            )

        out_features = (b * a) if ctx.is_reduce else (m * b * a)
        dy_c = dy.reshape(t_len, out_features).to(ctx.compute_dtype).contiguous()

        if ctx.is_reduce:
            dx_buf = torch.empty((t_len, m * b * a), device=x_c.device, dtype=torch.float32)
        else:
            dx_buf = torch.empty((m, t_len, b * a), device=x_c.device, dtype=torch.float32)

        num_tiles = triton.cdiv(t_len, block_t)

        if is_fp16 and _device_supports_ampere_smem(x_c.device):
            # sm_80+ (>=99 KiB): persistent split-K FP16 backward (72 KiB, 126 regs, 0 spills)
            num_splits = min(16, num_tiles)
            db1_part = torch.empty((num_splits, m, b, a, a), device=x_c.device, dtype=torch.float32)
            db2_part = torch.empty((num_splits, m, a, b, b), device=x_c.device, dtype=torch.float32)
            db3_part = torch.empty((num_splits, m, b, a, a), device=x_c.device, dtype=torch.float32)
            _clos3_bwd_splitk_fp16_kernel[(num_splits, m)](
                x_c, dy_c, b1_c, b2_c, b3_c,
                dx_buf, db1_part, db2_part, db3_part,
                t_len, num_splits,
                M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                BLOCK_T=block_t, IS_REDUCE=ctx.is_reduce,
                num_warps=8, num_stages=1,
            )
            db1 = db1_part.sum(dim=0)
            db2 = db2_part.sum(dim=0)
            db3 = db3_part.sum(dim=0)
        elif is_fp16:
            # sm_75 / 64 KiB targets: chunked 1-tile-per-program FP16 backward (48 KiB, 0 spills)
            chunk_tiles = 128  # 2048 tokens/chunk -> bounded deterministic partial buffers
            db1 = torch.zeros((m, b, a, a), device=x_c.device, dtype=torch.float32)
            db2 = torch.zeros((m, a, b, b), device=x_c.device, dtype=torch.float32)
            db3 = torch.zeros((m, b, a, a), device=x_c.device, dtype=torch.float32)
            for tile_off in range(0, num_tiles, chunk_tiles):
                nt = min(chunk_tiles, num_tiles - tile_off)
                db1_part = torch.empty((nt, m, b, a, a), device=x_c.device, dtype=torch.float32)
                db2_part = torch.empty((nt, m, a, b, b), device=x_c.device, dtype=torch.float32)
                db3_part = torch.empty((nt, m, b, a, a), device=x_c.device, dtype=torch.float32)
                _clos3_bwd_onetile_fp16_kernel[(nt, m)](
                    x_c, dy_c, b1_c, b2_c, b3_c,
                    dx_buf, db1_part, db2_part, db3_part,
                    t_len, tile_off,
                    M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                    BLOCK_T=block_t, IS_REDUCE=ctx.is_reduce,
                    num_warps=8, num_stages=1,
                )
                db1 = db1 + db1_part.sum(dim=0)
                db2 = db2 + db2_part.sum(dim=0)
                db3 = db3 + db3_part.sum(dim=0)
        else:
            # FP32 2-pass low-SRAM backward: stays within 64 KiB on T4, 3090, and MI50
            chunk_tiles = 128
            db1 = torch.zeros((m, b, a, a), device=x_c.device, dtype=torch.float32)
            db2 = torch.zeros((m, a, b, b), device=x_c.device, dtype=torch.float32)
            db3 = torch.zeros((m, b, a, a), device=x_c.device, dtype=torch.float32)
            for tile_off in range(0, num_tiles, chunk_tiles):
                nt = min(chunk_tiles, num_tiles - tile_off)
                chunk_t = min(nt * block_t, t_len - tile_off * block_t)
                y1_buf = torch.empty((m, chunk_t, a, b), device=x_c.device, dtype=torch.float32)
                y2_buf = torch.empty((m, chunk_t, b, a), device=x_c.device, dtype=torch.float32)
                _clos3_bwd_fp32_recompute_kernel[(nt, m)](
                    x_c, b1_c, b2_c, y1_buf, y2_buf,
                    t_len, tile_off, chunk_t,
                    M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                    BLOCK_T=block_t, IS_REDUCE=ctx.is_reduce,
                    num_warps=8, num_stages=1,
                )
                db1_part = torch.empty((nt, m, b, a, a), device=x_c.device, dtype=torch.float32)
                db2_part = torch.empty((nt, m, a, b, b), device=x_c.device, dtype=torch.float32)
                db3_part = torch.empty((nt, m, b, a, a), device=x_c.device, dtype=torch.float32)
                _clos3_bwd_fp32_grads_kernel[(nt, m)](
                    x_c, y1_buf, y2_buf, dy_c, b1_c, b2_c, b3_c,
                    dx_buf, db1_part, db2_part, db3_part,
                    t_len, tile_off, chunk_t,
                    M=m, B=b, A=a, B_PAD=b_pad, A_PAD=a_pad,
                    BLOCK_T=block_t, IS_REDUCE=ctx.is_reduce,
                    num_warps=8, num_stages=1,
                )
                db1 = db1 + db1_part.sum(dim=0)
                db2 = db2 + db2_part.sum(dim=0)
                db3 = db3 + db3_part.sum(dim=0)

        dx = dx_buf if ctx.is_reduce else dx_buf.sum(dim=0)
        return (
            dx.to(ctx.x_dtype).reshape(ctx.orig_shape),
            db1.to(ctx.b_dtype),
            db2.to(ctx.b_dtype),
            db3.to(ctx.b_dtype),
            None,
        )


def triton_clos3_linear(x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor, is_reduce: bool) -> torch.Tensor:
    is_red = bool(is_reduce)
    _, _, _, in_features, out_features = _validate_clos3_tensors(x, b1, b2, b3, is_red)
    if _can_use_clos3_triton(x, b1, b2, b3, in_features, out_features):
        return _TritonClos3Function.apply(x, b1, b2, b3, is_red)
    return _eager_clos3_linear(x, b1, b2, b3, is_red)


class _TritonDeltaRecurrenceFunction(torch.autograd.Function):
    """Fused value-column-tiled inter-chunk Gated Delta state recurrence (Stage B)."""

    @staticmethod
    def forward(ctx, q, k, u, w, end_keys, decay_end, before, through):
        bh, nc, c, d = q.shape
        dv = min(16, d)
        n_vt = d // dv
        q, k, u, w = (t.contiguous().float() for t in (q, k, u, w))
        end_keys = end_keys.contiguous().float()
        decay_end = decay_end.contiguous().float()
        before = before.contiguous().float()
        through = through.contiguous().float()

        y = torch.empty_like(q)
        s_hist = torch.empty((bh, n_vt, nc, d, dv), device=q.device, dtype=torch.float32)
        e_hist = torch.empty((bh, n_vt, nc, c, dv), device=q.device, dtype=torch.float32)
        s_final = torch.empty((bh, d, d), device=q.device, dtype=torch.float32)

        _delta_state_recurrence_fwd_kernel[(bh, n_vt)](
            q, k, u, w, end_keys, decay_end, before, through,
            y, s_hist, e_hist, s_final,
            nc, C=c, D=d, DV=dv, N_VT=n_vt, SAVE_HIST=True,
            num_warps=8, num_stages=1,
        )
        ctx.save_for_backward(q, k, w, end_keys, decay_end, before, through, s_hist, e_hist)
        ctx.dv = dv
        ctx.n_vt = n_vt
        ctx.set_materialize_grads(False)
        return y, s_final

    @staticmethod
    def backward(ctx, dy, ds_final):
        if dy is None and ds_final is None:
            return (None,) * 8
        q, k, w, end_keys, decay_end, before, through, s_hist, e_hist = ctx.saved_tensors
        bh, nc, c, d = q.shape
        dv, n_vt = ctx.dv, ctx.n_vt
        has_dy = dy is not None
        has_ds_final = ds_final is not None
        dummy = torch.empty((1,), device=q.device, dtype=torch.float32)
        dy_in = dy.contiguous().float() if has_dy else dummy
        ds_in = ds_final.contiguous().float() if has_ds_final else dummy

        dq_part = torch.empty((n_vt, bh, nc, c, d), device=q.device, dtype=torch.float32) if has_dy else dummy
        dk_part = torch.empty((n_vt, bh, nc, c, d), device=q.device, dtype=torch.float32) if has_dy else dummy
        dbef_part = torch.empty((n_vt, bh, nc, c), device=q.device, dtype=torch.float32) if has_dy else dummy
        dthr_part = torch.empty((n_vt, bh, nc, c, c), device=q.device, dtype=torch.float32) if has_dy else dummy

        du = torch.empty_like(q)
        dw_part = torch.empty((n_vt, bh, nc, c, d), device=q.device, dtype=torch.float32)
        dek_part = torch.empty((n_vt, bh, nc, d, c), device=q.device, dtype=torch.float32)
        ddec_part = torch.empty((n_vt, bh, nc), device=q.device, dtype=torch.float32)

        _delta_state_recurrence_bwd_kernel[(bh, n_vt)](
            q, k, w, end_keys, decay_end, before, through,
            s_hist, e_hist, dy_in, ds_in,
            dq_part, dk_part, du, dw_part,
            dek_part, ddec_part, dbef_part, dthr_part,
            nc, bh,
            HAS_DY=has_dy, HAS_DS_FINAL=has_ds_final,
            C=c, D=d, DV=dv, N_VT=n_vt,
            num_warps=8, num_stages=1,
        )

        def _reduce(t):
            return t[0] if n_vt == 1 else t.sum(dim=0)

        dq = _reduce(dq_part) if has_dy else None
        dk = _reduce(dk_part) if has_dy else None
        dbef = _reduce(dbef_part) if has_dy else None
        dthr = _reduce(dthr_part) if has_dy else None
        dw = _reduce(dw_part)
        dek = _reduce(dek_part)
        ddec = _reduce(ddec_part)
        return dq, dk, du, dw, dek, ddec, dbef, dthr


def _can_use_delta_triton(q, k, v, a, beta, chunk_size: int) -> bool:
    if (not HAS_TRITON) or (not q.is_cuda):
        return False
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        return False
    if a.shape != q.shape[:3] or beta.shape != q.shape[:3]:
        return False
    if not (k.device == q.device and v.device == q.device and a.device == q.device and beta.device == q.device):
        return False
    c, n, d = int(chunk_size), q.size(2), q.size(-1)
    # Qualified <= 30 KiB shared-memory budget on T4 sm_75, 3090 sm_86, and MI50 gfx906
    # (C=64 or D=128 safely falls back to eager chunkwise_gated_delta).
    return q.size(0) > 0 and n > 0 and c in (16, 32) and d in (16, 32, 64)


def triton_chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32, *, return_state=False):
    """Chunked Gated Delta matching `v61.chunkwise_gated_delta` in FP32.

    Stage A runs batched `torch.linalg.solve_triangular` (exact backward-stable,
    zero Python chunk loop). Stage B executes the inter-chunk recurrence inside a
    value-column-tiled Triton kernel (`DV=min(16, D)`), using a history-free
    specialization whenever gradients are not required (reversible forward/eval).
    """
    c = int(chunk_size)
    if not _can_use_delta_triton(q, k, v, a, beta, c):
        return v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=c, return_state=return_state)

    with md.autocast_fp16(False):
        bsz, heads, n, d = q.shape
        pad = -n % c

        def tiles(x):
            return F.pad(x.float(), (0, 0, 0, pad)).unflatten(2, (-1, c))

        q_t, k_t, v_t = map(tiles, (q, k, v))
        a_t = F.pad(a.float(), (0, pad), value=1.0).unflatten(2, (-1, c))
        beta_t = F.pad(beta.float(), (0, pad)).unflatten(2, (-1, c)).unsqueeze(-1)
        nc = q_t.size(2)

        lower = torch.ones(c, c, device=a.device, dtype=torch.bool).tril(-1)
        decay = torch.where(lower, a_t.unsqueeze(-1), 1.0).cumprod(-2)
        prefix = a_t.cumprod(-1)
        lhs = ((beta_t * k_t) @ k_t.mT) * decay * lower
        rhs = torch.cat((beta_t * v_t, (beta_t * prefix.unsqueeze(-1)) * k_t), -1)
        wy = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
        u_t, w_t = wy.split((d, d), -1)
        end_keys = (decay[..., -1, :, None] * k_t).mT
        decay_end = prefix[..., -1]
        before = F.pad(prefix[..., :-1], (1, 0), value=1.0)
        through = F.pad(decay[..., :-1, :], (0, 0, 1, 0)) * lower

        bh = bsz * heads
        need_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (q_t, k_t, u_t, w_t, end_keys, decay_end, before, through)
        )
        if need_grad:
            y_flat, s_final = _TritonDeltaRecurrenceFunction.apply(
                q_t.reshape(bh, nc, c, d),
                k_t.reshape(bh, nc, c, d),
                u_t.reshape(bh, nc, c, d),
                w_t.reshape(bh, nc, c, d),
                end_keys.reshape(bh, nc, d, c),
                decay_end.reshape(bh, nc),
                before.reshape(bh, nc, c),
                through.reshape(bh, nc, c, c),
            )
        else:
            # History-free forward specialization: zero S_hist/E_hist allocations or HBM writes!
            dv = min(16, d)
            n_vt = d // dv
            q_f = q_t.reshape(bh, nc, c, d).contiguous()
            k_f = k_t.reshape(bh, nc, c, d).contiguous()
            u_f = u_t.reshape(bh, nc, c, d).contiguous()
            w_f = w_t.reshape(bh, nc, c, d).contiguous()
            ek_f = end_keys.reshape(bh, nc, d, c).contiguous()
            dec_f = decay_end.reshape(bh, nc).contiguous()
            bef_f = before.reshape(bh, nc, c).contiguous()
            thr_f = through.reshape(bh, nc, c, c).contiguous()
            y_flat = torch.empty_like(q_f)
            s_final = torch.empty((bh, d, d), device=q.device, dtype=torch.float32)
            dummy = torch.empty((1,), device=q.device, dtype=torch.float32)
            _delta_state_recurrence_fwd_kernel[(bh, n_vt)](
                q_f, k_f, u_f, w_f, ek_f, dec_f, bef_f, thr_f,
                y_flat, dummy, dummy, s_final,
                nc, C=c, D=d, DV=dv, N_VT=n_vt, SAVE_HIST=False,
                num_warps=8, num_stages=1,
            )

        y = y_flat.view(bsz, heads, nc * c, d)[:, :, :n]
        if return_state:
            return y, s_final.view(bsz, heads, d, d).mT
        return y


class _TritonWindowAttnFunction(torch.autograd.Function):
    """Fused Causal Banded W-Window Softmax Attention with learned `null_key`."""

    @staticmethod
    def forward(
        ctx,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        v: torch.Tensor,
        null_key: torch.Tensor,
        window: int,
        block_size: int = 16,
    ):
        bsz, heads, n, d = q_rot.shape
        q_c = q_rot.contiguous().float()
        k_c = k_rot.contiguous().float()
        v_c = v.contiguous().float()
        nk_c = null_key.contiguous().float()

        bh = bsz * heads
        out = torch.empty_like(q_c)
        row_max = torch.empty((bh, n), device=q_c.device, dtype=torch.float32)
        inv_sum = torch.empty((bh, n), device=q_c.device, dtype=torch.float32)
        scale = d ** -0.5
        block_m = block_n = int(block_size)
        warps = 4 if block_m == 16 else 8
        grid = (triton.cdiv(n, block_m), bh)
        _window_attn_fwd_kernel[grid](
            q_c.view(bh, n, d), k_c.view(bh, n, d), v_c.view(bh, n, d), nk_c,
            out.view(bh, n, d), row_max, inv_sum,
            n, heads, scale, W=int(window), D=d, BLOCK_M=block_m, BLOCK_N=block_n,
            num_warps=warps, num_stages=1,
        )
        ctx.save_for_backward(q_c, k_c, v_c, nk_c, out, row_max, inv_sum)
        ctx.window = int(window)
        ctx.scale = scale
        ctx.blocks = (block_m, block_n, warps)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q_c, k_c, v_c, nk_c, out, row_max, inv_sum = ctx.saved_tensors
        bsz, heads, n, d = q_c.shape
        bh = bsz * heads
        do_c = do.contiguous().float()
        block_m, block_n, warps = ctx.blocks
        num_m = triton.cdiv(n, block_m)
        num_n = triton.cdiv(n, block_n)

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        dnull_part = torch.empty((bh, num_m, d), device=q_c.device, dtype=torch.float32)

        _window_attn_bwd_dkdv_kernel[(num_n, bh)](
            q_c.view(bh, n, d), k_c.view(bh, n, d), v_c.view(bh, n, d),
            out.view(bh, n, d), do_c.view(bh, n, d), row_max, inv_sum,
            dk.view(bh, n, d), dv.view(bh, n, d),
            n, ctx.scale, W=ctx.window, D=d, BLOCK_M=block_m, BLOCK_N=block_n,
            num_warps=warps, num_stages=1,
        )
        _window_attn_bwd_dq_dnull_kernel[(num_m, bh)](
            q_c.view(bh, n, d), k_c.view(bh, n, d), v_c.view(bh, n, d), nk_c,
            out.view(bh, n, d), do_c.view(bh, n, d), row_max, inv_sum,
            dq.view(bh, n, d), dnull_part,
            n, heads, num_m, ctx.scale, W=ctx.window, D=d, BLOCK_M=block_m, BLOCK_N=block_n,
            num_warps=warps, num_stages=1,
        )
        dnull = dnull_part.view(bsz, heads, num_m, d).sum(dim=(0, 2))
        return dq, dk, dv, dnull.to(nk_c.dtype), None, None


def triton_window_attn(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    null_key: torch.Tensor,
    window: int,
    *,
    block_size: int = 16,
) -> torch.Tensor:
    if (not HAS_TRITON) or (not q_rot.is_cuda):
        raise ValueError("triton_window_attn requires CUDA + Triton")
    if q_rot.ndim != 4 or k_rot.shape != q_rot.shape or v.shape != q_rot.shape:
        raise ValueError(f"Mismatched Q/K/V shapes: {q_rot.shape}, {k_rot.shape}, {v.shape}")
    bsz, heads, n, d = q_rot.shape
    if null_key.shape != (heads, d):
        raise ValueError(f"Expected null_key shape {(heads, d)}, got {tuple(null_key.shape)}")
    if not (k_rot.device == q_rot.device and v.device == q_rot.device and null_key.device == q_rot.device):
        raise ValueError("All window attention tensors must reside on the same CUDA device")
    if bsz == 0 or n == 0 or d not in (16, 32, 64, 128) or int(window) < 1:
        raise ValueError("triton_window_attn requires non-empty CUDA tensors, W>=1, D in {16,32,64,128}")
    if block_size not in (16, 32):
        raise ValueError(f"block_size must be 16 or 32, got {block_size}")
    if block_size == 32 and d >= 128 and not _device_supports_ampere_smem(q_rot.device):
        raise ValueError(
            f"block_size=32 with head_dim={d} exceeds 64 KiB shared memory on this target; use block_size=16"
        )
    return _TritonWindowAttnFunction.apply(q_rot, k_rot, v, null_key, int(window), int(block_size))


# =============================================================================
# Checked Q30 Packed-Rail Wrappers & Reversible Autograd
# =============================================================================

def _validate_rail_pair_key(pair: v65.PackedRailPair, key: str) -> torch.Tensor:
    if key not in ("u", "v"):
        raise ValueError(f"rail key must be 'u' or 'v', got {key!r}")
    src = pair.u if key == "u" else pair.v
    other = pair.v if key == "u" else pair.u
    if src.shape != other.shape or src.device != other.device:
        raise ValueError("PackedRailPair u/v shape or device mismatch")
    if pair.packed:
        if pair.r is None or pair.r.shape != src.shape or pair.r.device != src.device:
            raise ValueError("PackedRailPair missing or mismatched residue tensor r")
    return src


def triton_unpack_dequantize(pair: v65.PackedRailPair, key: str) -> torch.Tensor:
    """Fused unpack + Q30 dequantize directly to FP32 (0 bit difference vs Lean)."""
    src = _validate_rail_pair_key(pair, key)
    if (not HAS_TRITON) or (not src.is_cuda) or src.numel() == 0:
        return v62.dequantize(v65.unpack_rail(pair, key))
    src_c = src.contiguous()
    r_c = pair.r.contiguous() if pair.packed else src_c
    out = torch.empty(src.shape, device=src.device, dtype=torch.float32)
    numel = src.numel()
    block = 1024
    _unpack_dequantize_kernel[(triton.cdiv(numel, block),)](
        src_c, r_c, out, numel, PACKED=pair.packed, BLOCK=block,
    )
    return out


def triton_quantize_df_shear(pair: v65.PackedRailPair, src_key: str, df: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused checked Q30 quantization of `df` + exact `t_f = dequantize(sq + qf)`.

    Returns `(qf: int64, t_f: float32)` matching Lean `quantize_checked` + `dequantize(sq + qf)`.
    """
    src = _validate_rail_pair_key(pair, src_key)
    if df.shape != src.shape or df.device != src.device:
        raise ValueError(f"df shape/device {tuple(df.shape)}/{df.device} != rail {tuple(src.shape)}/{src.device}")
    if (not HAS_TRITON) or (not src.is_cuda) or src.numel() == 0:
        qf = v65.quantize_checked(df)
        sq = v65.unpack_rail(pair, src_key)
        return qf, v62.dequantize(sq + qf)

    src_c = src.contiguous()
    r_c = pair.r.contiguous() if pair.packed else src_c
    df_c = df.contiguous()
    qf = torch.empty(src.shape, device=src.device, dtype=torch.int64)
    t_f = torch.empty(src.shape, device=src.device, dtype=torch.float32)
    flags = torch.zeros(1, device=src.device, dtype=torch.int32)
    numel = src.numel()
    block = 1024
    _quantize_df_shear_kernel[(triton.cdiv(numel, block),)](
        src_c, r_c, df_c, qf, t_f, flags, numel,
        PACKED=pair.packed, BLOCK=block,
    )
    if int(flags.item()) != 0:
        raise FloatingPointError(
            "Nonfinite or out-of-range activation encountered before Q30 lattice quantization"
        )
    return qf, t_f


def triton_quantize_dg_update_packed(
    pair: v65.PackedRailPair,
    dst_key: str,
    qf: torch.Tensor,
    dg: torch.Tensor,
    sign: int = 1,
) -> v65.PackedRailPair:
    """Fused checked Q30 quantization of `dg` + `(qf + qg) * sign` + Lean `checkedUpdateRail`."""
    if sign not in (-1, 1):
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    dst = _validate_rail_pair_key(pair, dst_key)
    if qf.shape != dst.shape or qf.device != dst.device or qf.dtype != torch.int64:
        raise ValueError("qf must be an int64 tensor matching destination rail shape and device")
    if dg.shape != dst.shape or dg.device != dst.device:
        raise ValueError(f"dg shape/device {tuple(dg.shape)}/{dg.device} != rail {tuple(dst.shape)}/{dst.device}")
    if (not HAS_TRITON) or (not dst.is_cuda) or dst.numel() == 0:
        qg = v65.quantize_checked(dg)
        return v65.update_packed_rail(pair, dst_key, qf + qg, sign=sign)

    qf_c = qf.contiguous()
    dg_c = dg.contiguous()
    dst_c = dst.contiguous()
    numel = dst_c.numel()
    flags = torch.zeros(2, device=dst.device, dtype=torch.int32)
    out_q = torch.empty_like(dst_c)
    block = 1024
    _quantize_dg_update_kernel[(triton.cdiv(numel, block),)](
        qf_c, dg_c, dst_c, out_q, flags, numel,
        SIGN=int(sign), PACKED=pair.packed, BLOCK=block,
    )
    f0, f1 = flags.tolist()
    if f0 != 0:
        raise FloatingPointError(
            "Nonfinite or out-of-range activation encountered before Q30 lattice quantization"
        )
    if f1 != 0:
        # Rare fallback: exact lossless widening to int64 matching Lean `checkedUpdateRail`
        qg = v65.quantize_checked(dg)
        return v65.update_packed_rail(pair, dst_key, qf + qg, sign=sign)

    if dst_key == "u":
        return v65.PackedRailPair(pair.packed, out_q, pair.v, pair.r, pair.fallbacks)
    return v65.PackedRailPair(pair.packed, pair.u, out_q, pair.r, pair.fallbacks)


class _STEPreDequant(torch.autograd.Function):
    """Straight-through estimator matching `v62._STE` given pre-dequantized `t_f`."""

    @staticmethod
    def forward(ctx, t_f, rail, increment):
        ctx.has_increment = increment is not None
        return t_f

    @staticmethod
    def backward(ctx, grad):
        return None, grad, grad if ctx.has_increment else None


def _callable_identity(val):
    if isinstance(val, types.MethodType):
        return ("method", val.__func__, id(val.__self__))
    return ("value", val)


def _snapshot_block_dispatch(blocks) -> tuple:
    """Capture exact per-module kernel dispatch bindings & generation across reversible blocks."""
    snap = []
    for block in blocks:
        for mod in block.modules():
            if isinstance(mod, v62.ClosMonarchLinear):
                snap.append((
                    id(mod),
                    "clos_fwd",
                    _callable_identity(mod.__dict__.get("forward")),
                    mod.in_features,
                    mod.out_features,
                    mod.m,
                    mod.b,
                    mod.a,
                    mod.__dict__.get("_triton_v65_gen", 0),
                ))
            elif isinstance(mod, v65.MixerV65):
                snap.append((
                    id(mod),
                    "mixer",
                    _callable_identity(mod.__dict__.get("forward")),
                    _callable_identity(mod.__dict__.get("window_read")),
                    mod.__dict__.get("_triton_window_block"),
                    mod.chunk_size,
                    mod.delta_solver,
                    mod.delta_lag_keys,
                    mod.window,
                    mod.__dict__.get("_triton_v65_gen", 0),
                ))
            elif isinstance(mod, v65.BlockV65):
                snap.append((
                    id(mod),
                    "block",
                    _callable_identity(mod.__dict__.get("f")),
                    _callable_identity(mod.__dict__.get("g")),
                    mod.__dict__.get("_triton_v65_gen", 0),
                ))
    return tuple(snap)


def _bump_replay_dispatch_version(model: nn.Module) -> None:
    """Invalidate any in-flight reversible autograd graphs on `model` (both eager and Triton).

    Increments both a Python dispatch generation counter AND PyTorch's native C++ tensor
    `_version` on each block's private non-persistent `cos` buffer via a bit-preserving
    `copy_`, ensuring even eager `v65._LatticeReversibleSeqShearV65` graphs abort with
    `RuntimeError` if `enable_triton_v65` or `disable_triton_v65` is called mid-graph.
    """
    bumped_bufs = set()
    for mod in model.modules():
        if isinstance(mod, (v65.ChordV65, v65.BlockV65, v65.MixerV65, v62.ClosMonarchLinear)):
            mod.__dict__["_triton_v65_gen"] = int(mod.__dict__.get("_triton_v65_gen", 0)) + 1
        if isinstance(mod, v65.MixerV65):
            cos_buf = mod._buffers.get("cos")
            if cos_buf is not None and id(cos_buf) not in bumped_bufs:
                bumped_bufs.add(id(cos_buf))
                with torch.no_grad():
                    cos_buf.copy_(cos_buf)


class _TritonLatticeReversibleSeqShearV65(torch.autograd.Function):
    """Bit-exact reversible Sequential Single Shear with dispatch-stability guards.

    Preserves every replay-safety invariant of `v65._LatticeReversibleSeqShearV65`:
      - Checked Q30 quantization via `libdevice.rint` (`use_triton_rails=True`) or
        eager `v65.quantize_checked` (`use_triton_rails=False`).
      - Exact autocast context capture & restore during backward replay.
      - Saves all replay-dependent parameters AND buffers via `ctx.save_for_backward`
        for PyTorch C++ version-counter mutation guards.
      - Captures an immutable snapshot of every block's kernel dispatch bindings at
        forward time and aborts replay with `RuntimeError` if patch state changes
        before backward().
      - Updates `stats_out` and `fallback_accum` identically to eager v6.5.
    """

    @staticmethod
    def forward(
        ctx,
        u, v, uq, vq, route, v0, blocks, start_idx, alpha, use_packed,
        use_triton_rails, stats_out, fallback_accum, *params
    ):
        ctx.blocks = blocks
        ctx.start_idx = int(start_idx)
        ctx.alpha = float(alpha)
        dev_type = uq.device.type
        ctx.device_type = dev_type
        ctx.amp_enabled = torch.is_autocast_enabled(dev_type)
        ctx.amp_dtype = torch.get_autocast_dtype(dev_type)
        ctx.has_route = route is not None
        ctx.has_v0 = v0 is not None
        ctx.use_packed = bool(use_packed)
        ctx.use_triton_rails = bool(use_triton_rails)
        ctx.stats_out = stats_out
        ctx.fallback_accum = fallback_accum
        ctx.num_grad_params = len(params)
        ctx.dispatch_snapshot = _snapshot_block_dispatch(blocks)

        if use_packed:
            pair = v65.checked_pack_initial_rails(uq, vq)
        else:
            pair = v65.PackedRailPair(False, uq.clone(), vq.clone(), None, fallbacks=0)

        with torch.no_grad():
            for offset, block in enumerate(blocks):
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                if ctx.use_triton_rails:
                    src_f = triton_unpack_dequantize(pair, src_k)
                    df = block.f(src_f, route, ctx.alpha, v0=v0)
                    qf, t_f = triton_quantize_df_shear(pair, src_k, df)
                    dg = block.g(t_f, ctx.alpha)
                    pair = triton_quantize_dg_update_packed(pair, dst_k, qf, dg, sign=1)
                else:
                    sq = v65.unpack_rail(pair, src_k)
                    src_f = v62.dequantize(sq)
                    df = block.f(src_f, route, ctx.alpha, v0=v0)
                    qf = v65.quantize_checked(df)
                    t_f = v62.dequantize(sq + qf)
                    dg = block.g(t_f, ctx.alpha)
                    qg = v65.quantize_checked(dg)
                    pair = v65.update_packed_rail(pair, dst_k, qf + qg, sign=1)

        uq_end = v65.unpack_rail(pair, "u")
        vq_end = v65.unpack_rail(pair, "v")
        ctx.packed_end = pair.packed
        ctx.fallbacks = pair.fallbacks
        u_end = triton_unpack_dequantize(pair, "u") if ctx.use_triton_rails else v62.dequantize(uq_end)
        v_end = triton_unpack_dequantize(pair, "v") if ctx.use_triton_rails else v62.dequantize(vq_end)

        if stats_out is not None:
            stats_out["packed_end"] = bool(pair.packed)
            stats_out["forward_fallbacks"] = int(pair.fallbacks)
            stats_out["saved_rail_bytes"] = int(v65.rail_storage_bytes(pair))
            stats_out["wide_rail_bytes"] = int(2 * uq_end.numel() * uq_end.element_size())
            stats_out["amp_enabled"] = bool(ctx.amp_enabled)
            stats_out["configured_autocast_dtype"] = str(ctx.amp_dtype)
            stats_out["effective_dtype"] = str(ctx.amp_dtype) if ctx.amp_enabled else "torch.float32"
            stats_out["backward_fallbacks"] = None
        if fallback_accum is not None:
            fallback_accum[0] += int(pair.fallbacks)

        saved = [pair.u, pair.v]
        if pair.packed:
            saved.append(pair.r)
        if route is not None:
            saved.append(route)
        if v0 is not None:
            saved.append(v0)
        replay_tensors = [p for b in blocks for p in b.parameters()] + [
            buf for b in blocks for buf in b.buffers()
        ]
        ctx.num_prefix_saved = len(saved)
        ctx.save_for_backward(*saved, *params, *replay_tensors)
        ctx.mark_non_differentiable(uq_end, vq_end)
        ctx.set_materialize_grads(False)
        return u_end, v_end, uq_end, vq_end

    @staticmethod
    def backward(ctx, du, dv, _duq, _dvq):
        if _snapshot_block_dispatch(ctx.blocks) != ctx.dispatch_snapshot:
            raise RuntimeError(
                "Reversible replay aborted: Triton kernel dispatch state mutated between forward() and backward()"
            )
        all_saved = ctx.saved_tensors
        prefix = list(all_saved[:ctx.num_prefix_saved])
        params = all_saved[ctx.num_prefix_saved:ctx.num_prefix_saved + ctx.num_grad_params]

        u_raw = prefix.pop(0)
        v_raw = prefix.pop(0)
        r_raw = prefix.pop(0) if ctx.packed_end else None
        pair = v65.PackedRailPair(ctx.packed_end, u_raw, v_raw, r_raw, ctx.fallbacks)
        route = prefix.pop(0) if ctx.has_route else None
        v0_saved = prefix.pop(0) if ctx.has_v0 else None
        du = torch.zeros(u_raw.shape, device=u_raw.device, dtype=torch.float32) if du is None else du.float()
        dv = torch.zeros(v_raw.shape, device=v_raw.device, dtype=torch.float32) if dv is None else dv.float()
        dv0 = torch.zeros_like(v0_saved, dtype=torch.float32) if ctx.has_v0 else None
        grads = {}

        with torch.no_grad():
            for offset in range(len(ctx.blocks) - 1, -1, -1):
                block = ctx.blocks[offset]
                idx = ctx.start_idx + offset
                src_k, dst_k = ("v", "u") if (idx % 2 == 0) else ("u", "v")
                d_dst = du if dst_k == "u" else dv
                b_params = [p for p in block.parameters() if p.requires_grad]

                if ctx.use_triton_rails:
                    with torch.enable_grad(), torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = triton_unpack_dequantize(pair, src_k).detach().requires_grad_()
                        if ctx.has_v0:
                            v0_in = v0_saved.detach().requires_grad_()
                            df = block.f(src_in, route, ctx.alpha, v0=v0_in)
                        else:
                            v0_in = None
                            df = block.f(src_in, route, ctx.alpha, v0=None)
                        qf, t_f = triton_quantize_df_shear(pair, src_k, df.detach())
                        t_in = _STEPreDequant.apply(t_f, src_in, df)
                        dg = block.g(t_in, ctx.alpha)
                        total_inc = df.float() + dg.float()
                    pair = triton_quantize_dg_update_packed(pair, dst_k, qf, dg.detach(), sign=-1)
                else:
                    sq = v65.unpack_rail(pair, src_k)
                    with torch.enable_grad(), torch.autocast(
                        device_type=ctx.device_type, dtype=ctx.amp_dtype, enabled=ctx.amp_enabled
                    ):
                        src_in = v62.dequantize(sq).detach().requires_grad_()
                        if ctx.has_v0:
                            v0_in = v0_saved.detach().requires_grad_()
                            df = block.f(src_in, route, ctx.alpha, v0=v0_in)
                        else:
                            v0_in = None
                            df = block.f(src_in, route, ctx.alpha, v0=None)
                        qf = v65.quantize_checked(df.detach())
                        t_in = v62._STE.apply(sq + qf, src_in, df)
                        dg = block.g(t_in, ctx.alpha)
                        qg = v65.quantize_checked(dg.detach())
                        total_inc = df.float() + dg.float()
                    pair = v65.update_packed_rail(pair, dst_k, qf + qg, sign=-1)

                inputs = (src_in, v0_in, *b_params) if ctx.has_v0 else (src_in, *b_params)
                got = torch.autograd.grad(total_inc, inputs, d_dst, allow_unused=True)
                if got[0] is not None:
                    if src_k == "u":
                        du = du + got[0].float()
                    else:
                        dv = dv + got[0].float()
                if ctx.has_v0:
                    if got[1] is not None:
                        dv0 = dv0 + got[1].float()
                    p_grads = got[2:]
                else:
                    p_grads = got[1:]
                for p, g in zip(b_params, p_grads):
                    if g is not None:
                        grads[p] = g if p not in grads else grads[p] + g

        bwd_fb = int(pair.fallbacks - ctx.fallbacks)
        if ctx.stats_out is not None:
            ctx.stats_out["backward_fallbacks"] = bwd_fb
            ctx.stats_out["total_fallbacks"] = int(pair.fallbacks)
        if ctx.fallback_accum is not None:
            ctx.fallback_accum[0] += bwd_fb

        dv0_out = None if (not ctx.has_v0) else dv0.to(v0_saved.dtype)
        return (
            du, dv, None, None, None, dv0_out, None, None, None, None, None, None, None,
            *(grads.get(p) for p in params),
        )


# =============================================================================
# Per-Instance, Deepcopy-Safe Drop-In Model Patcher (Zero Global State!)
# =============================================================================

class _MissingAttrSentinel:
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


_MISSING_ATTR = _MissingAttrSentinel()


def _patch_owned_attr(mod: nn.Module, name: str, value) -> None:
    owned = mod.__dict__.get("_triton_v65_owned")
    if owned is None:
        owned = {}
        mod.__dict__["_triton_v65_owned"] = owned
    if name not in owned:
        owned[name] = mod.__dict__.get(name, _MISSING_ATTR)
    mod.__dict__[name] = value


def _restore_owned_attrs(mod: nn.Module) -> None:
    owned = mod.__dict__.pop("_triton_v65_owned", None)
    if not owned:
        return
    for name, prev in owned.items():
        if prev is _MISSING_ATTR:
            mod.__dict__.pop(name, None)
        else:
            mod.__dict__[name] = prev


def _clos3_bound_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.size(-1) != self.in_features:
        raise ValueError(f"Expected {self.in_features} input features")
    if _can_use_clos3_triton(x, self.b1, self.b2, self.b3, self.in_features, self.out_features):
        return _TritonClos3Function.apply(x, self.b1, self.b2, self.b3, self.in_features > self.out_features)
    return v62.ClosMonarchLinear.forward(self, x)


def _window_bound_read(self, q, k, v, raw=None):
    if (
        self.key_conv is None
        and q.is_cuda
        and q.size(0) > 0
        and q.size(2) > 0
        and self.d in (16, 32, 64, 128)
    ):
        with md.autocast_fp16(False):
            qr = md.apply_rope(q.float(), self.cos, self.sin)
            kr = md.apply_rope(k.float(), self.cos, self.sin)
            blk = int(getattr(self, "_triton_window_block", 16))
            if blk == 32 and self.d >= 128 and not _device_supports_ampere_smem(q.device):
                blk = 16
            return triton_window_attn(qr, kr, v.float(), self.null_key, self.window, block_size=blk)
    return v65.MixerV65.window_read(self, q, k, v, raw)


def _mixer_bound_forward(self, x, route, v0=None):
    """Per-instance MixerV65.forward using Triton Delta Stage B without mutating v63 globally."""
    if x.size(0) == 0 or x.size(1) == 0:
        return self.wo(x)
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
        a = v65.CAP * a_raw.sigmoid()
        beta = v65.BETA_MAX * beta_raw.sigmoid()
        q_norm = F.normalize(qd.float(), dim=-1, eps=1e-6)
        k_norm = F.normalize(kd.float(), dim=-1, eps=1e-6)
        v_ball = v62._soft_ball(vd.float())
        if self.delta_lag_keys:
            k_write = F.pad(k_norm[:, :, :-1], (0, 0, 1, 0))
            beta_write = F.pad(beta[:, :, 1:], (1, 0))
        else:
            k_write = k_norm
            beta_write = beta
    if self.delta_solver == "triangular" and _can_use_delta_triton(q_norm, k_write, v_ball, a, beta_write, self.chunk_size):
        delta = triton_chunkwise_gated_delta(
            q_norm, k_write, v_ball, a, beta_write, chunk_size=self.chunk_size, return_state=False
        )
    else:
        delta = v63.chunkwise_gated_delta_v63(
            q_norm, k_write, v_ball, a, beta_write, self.chunk_size, solver=self.delta_solver
        )
    with md.autocast_fp16(False):
        delta = self.delta_norm(delta).transpose(1, 2).reshape_as(x)
        delta = self.delta_gate(x.float()) * delta
        mixed = window.transpose(1, 2).reshape_as(x) + delta
    if self.pointer is not None and route is not None:
        mixed = mixed + self.pointer(x, route)
    return self.wo(mixed.to(x.dtype))


def _chord_bound_advance(self, state: v65.ChordState, start: int = 0, stop: int | None = None) -> v65.ChordState:
    blocks = self.blocks if start == 0 and stop is None else self.blocks[start:stop]
    u, v, uq, vq, ids, route = state
    if self.pointer and blocks and route is None:
        raise ValueError("Pointer-enabled advance() requires a non-None packed route in state.slots")
    v0 = self._compute_v0(ids) if (self.value_residual and blocks) else None
    if self.use_lattice_reversible and torch.is_grad_enabled() and blocks:
        stats = {}
        self.last_reversible_stats = stats
        bparams = [p for b in blocks for p in b.parameters() if p.requires_grad]
        use_tri_rails = bool(getattr(self, "_triton_use_rails", True)) and uq.is_cuda
        u, v, uq, vq = _TritonLatticeReversibleSeqShearV65.apply(
            u, v, uq, vq, route, v0, blocks, start, self.alpha, self.packed_rails,
            use_tri_rails, stats, self._reversible_fallback_accum, *bparams
        )
        return v65.ChordState(u, v, uq, vq, ids, route)
    return v65.ChordV65.advance(self, state, start=start, stop=stop)


def enable_triton_v65(
    model: nn.Module,
    *,
    use_clos3: bool = True,
    use_window: bool = True,
    use_delta: bool = True,
    use_rails: bool = True,
    window_block: int = 16,
) -> dict:
    """Patch a `ChordV65` instance in-place using ownership-tracked per-instance bound methods.

    Zero global state is modified: unpatched models remain 100% isolated,
    `copy.deepcopy(model)` preserves proper instance bindings, `disable_triton_v65(model)`
    restores only attributes installed by this patcher (preserving any pre-existing custom
    instance methods), and BOTH eager and Triton reversible backward abort if patch state
    mutates mid-graph.
    """
    counts = {"clos3": 0, "window": 0, "delta": 0, "rails": 0}
    if not HAS_TRITON:
        return counts
    if window_block not in (16, 32):
        raise ValueError(f"window_block must be 16 or 32, got {window_block}")

    any_kernel_enabled = bool(use_clos3 or use_window or use_delta or use_rails)
    for mod in model.modules():
        if use_clos3 and isinstance(mod, v62.ClosMonarchLinear) and mod.factors == 3 and mod.b3 is not None:
            _patch_owned_attr(mod, "forward", types.MethodType(_clos3_bound_forward, mod))
            counts["clos3"] += 1

        if isinstance(mod, v65.MixerV65):
            if use_window and mod.key_conv is None and mod.d in (16, 32, 64, 128):
                _patch_owned_attr(mod, "_triton_window_block", int(window_block))
                _patch_owned_attr(mod, "window_read", types.MethodType(_window_bound_read, mod))
                counts["window"] += 1
            if use_delta and mod.delta_solver == "triangular" and mod.chunk_size in (16, 32) and mod.d in (16, 32, 64):
                _patch_owned_attr(mod, "forward", types.MethodType(_mixer_bound_forward, mod))
                counts["delta"] += 1

        if any_kernel_enabled and isinstance(mod, v65.ChordV65):
            _patch_owned_attr(mod, "_triton_use_rails", bool(use_rails))
            _patch_owned_attr(mod, "advance", types.MethodType(_chord_bound_advance, mod))
            if use_rails:
                counts["rails"] += 1

    if any_kernel_enabled:
        _bump_replay_dispatch_version(model)
    return counts


def disable_triton_v65(model: nn.Module) -> None:
    """Restore only the instance attributes installed by `enable_triton_v65`."""
    restored_any = False
    for mod in model.modules():
        if mod.__dict__.get("_triton_v65_owned"):
            restored_any = True
        _restore_owned_attrs(mod)
    if restored_any:
        _bump_replay_dispatch_version(model)


# =============================================================================
# Isolated Self-Test & Benchmark Suite
# =============================================================================

def _rel_err(ref: torch.Tensor, got: torch.Tensor) -> float:
    return float((ref.float() - got.float()).abs().max() / (ref.float().abs().max().clamp_min(1e-6)))


def _self_test():
    if not torch.cuda.is_available() or not HAS_TRITON:
        print(json.dumps({"status": "SKIPPED_NO_CUDA_TRITON", "cuda": torch.cuda.is_available(), "triton": HAS_TRITON}))
        return
    device = torch.device("cuda")
    torch.manual_seed(4099)
    report = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(device)),
        "triton_version": triton.__version__,
    }

    # 1. Clos-3 Monarch parity: FP32, pure FP16, CUDA AMP FP16 (incl. reduce dtype!),
    #    non-pow2 d=180, T=0 empty backward, d=509 safe fallback, and bad input width.
    clos_res = {}
    for label, in_f, out_f, dtype, amp_on, fwd_atol, bwd_rtol in (
        ("wo_256_fp32", 256, 256, torch.float32, False, 1e-4, 1e-4),
        ("nonpow2_180_expand_fp32", 180, 540, torch.float32, False, 1e-4, 1e-4),
        ("nonpow2_180_reduce_fp32", 540, 180, torch.float32, False, 1e-4, 1e-4),
        ("wqkv_256_fp16", 256, 768, torch.float16, False, 2e-3, 2e-2),
        ("gateup_256_fp16", 256, 1536, torch.float16, False, 2e-3, 2e-2),
        ("down_256_fp16", 768, 256, torch.float16, False, 3e-3, 2e-2),
        ("down_256_amp_fp16", 768, 256, torch.float32, True, 2e-3, 2e-2),
        ("gateup_256_amp_fp16", 256, 1536, torch.float32, True, 2e-3, 2e-2),
    ):
        lin = v62.ClosMonarchLinear(in_f, out_f, factors=3).to(device=device, dtype=dtype)
        x = torch.randn(4, 37, in_f, device=device, dtype=dtype, requires_grad=True)
        x_t = x.detach().clone().requires_grad_(True)
        b1_t = lin.b1.detach().clone().requires_grad_(True)
        b2_t = lin.b2.detach().clone().requires_grad_(True)
        b3_t = lin.b3.detach().clone().requires_grad_(True)

        with md.autocast_fp16(amp_on):
            y_ref = lin(x)
            y_tri = triton_clos3_linear(x_t, b1_t, b2_t, b3_t, in_f > out_f)
        assert y_tri.dtype == y_ref.dtype, (label, y_tri.dtype, y_ref.dtype)
        go = torch.randn_like(y_ref)
        y_ref.backward(go)
        y_tri.backward(go)

        fwd_err = float((y_ref.float() - y_tri.float()).abs().max())
        max_bwd_rel = max(
            _rel_err(x.grad, x_t.grad),
            _rel_err(lin.b1.grad, b1_t.grad),
            _rel_err(lin.b2.grad, b2_t.grad),
            _rel_err(lin.b3.grad, b3_t.grad),
        )
        assert fwd_err < fwd_atol and max_bwd_rel < bwd_rtol, (label, fwd_err, max_bwd_rel)
        clos_res[label] = {"dtype": str(y_tri.dtype), "fwd_abs": round(fwd_err, 6), "bwd_rel": round(max_bwd_rel, 6)}

    # T=0 empty forward + backward test
    lin0 = v62.ClosMonarchLinear(256, 768, factors=3).to(device=device)
    x0 = torch.empty((0, 0, 256), device=device, requires_grad=True)
    y0 = triton_clos3_linear(x0, lin0.b1, lin0.b2, lin0.b3, False)
    y0.backward(torch.empty_like(y0))
    assert x0.grad.shape == (0, 0, 256) and lin0.b1.grad.shape == lin0.b1.shape

    # Bad input width raises ValueError; public helper safely falls back on d=509 and rejects malformed factors
    lin_chk = v62.ClosMonarchLinear(256, 256, factors=3).to(device=device)
    enable_triton_v65(lin_chk)
    bad_w_raised = False
    try:
        lin_chk(torch.randn(2, 4, 128, device=device))
    except ValueError:
        bad_w_raised = True
    assert bad_w_raised, "Patched ClosMonarchLinear failed to reject wrong input width"
    lin_509 = v62.ClosMonarchLinear(509, 509, factors=3).to(device=device)
    x_509 = torch.randn(1, 2, 509, device=device)
    assert not _can_use_clos3_triton(x_509, lin_509.b1, lin_509.b2, lin_509.b3, 509, 509)
    y_509_pub = triton_clos3_linear(x_509, lin_509.b1, lin_509.b2, lin_509.b3, False)
    assert torch.allclose(y_509_pub, lin_509(x_509), atol=1e-5)
    bad_fac_raised = False
    try:
        triton_clos3_linear(
            torch.randn(1, 2, 256, device=device),
            lin_chk.b1,
            torch.randn(1, 16, 8, 8, device=device),
            lin_chk.b3,
            False,
        )
    except ValueError:
        bad_fac_raised = True
    assert bad_fac_raised, "Public triton_clos3_linear failed to reject malformed b2"
    clos_res["guards"] = "PASS (T=0, bad_width, malformed_factor, public d=509 eager fallback)"
    report["clos3"] = clos_res

    # 2. Value-tiled Chunked Gated Delta: resets (a=0), return_state, state-only grad, no-hist bit-equality
    q = F.normalize(torch.randn(2, 4, 77, 64, device=device), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(2, 4, 77, 64, device=device), dim=-1).requires_grad_(True)
    v = torch.randn(2, 4, 77, 64, device=device, requires_grad=True)
    a_raw = 0.9995 * torch.sigmoid(torch.randn(2, 4, 77, device=device) + 2.0)
    a_raw[:, :, 0] = 0.0
    a_raw[:, :, 31] = 0.0
    a_raw[:, :, 32] = 0.0
    a = a_raw.detach().requires_grad_(True)
    beta = (1.5 * torch.sigmoid(torch.randn(2, 4, 77, device=device))).detach().requires_grad_(True)
    q2, k2, v2, a2, b2 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
    go_d = torch.randn(2, 4, 77, 64, device=device)
    gs_d = torch.randn(2, 4, 64, 64, device=device)

    yd_ref, sf_ref = v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32, return_state=True)
    (yd_ref * go_d).sum().add((sf_ref * gs_d).sum()).backward()
    yd_tri, sf_tri = triton_chunkwise_gated_delta(q2, k2, v2, a2, b2, chunk_size=32, return_state=True)
    (yd_tri * go_d).sum().add((sf_tri * gs_d).sum()).backward()

    d_fwd = max(float((yd_ref - yd_tri).abs().max()), float((sf_ref - sf_tri).abs().max()))
    d_bwd = max(float((t1.grad - t2.grad).abs().max()) for t1, t2 in ((q, q2), (k, k2), (v, v2), (a, a2), (beta, b2)))
    assert d_fwd < 1e-4 and d_bwd < 5e-4, (d_fwd, d_bwd)

    # Bit-exact parity between history-free no-grad forward and grad-enabled forward
    with torch.no_grad():
        yd_nohist, sf_nohist = triton_chunkwise_gated_delta(q2, k2, v2, a2, b2, chunk_size=32, return_state=True)
    assert torch.equal(yd_tri.detach(), yd_nohist) and torch.equal(sf_tri.detach(), sf_nohist), (
        "History-free Delta forward differed from history-saving forward"
    )

    # State-only loss must leave q.grad == None (matching eager autograd)
    qs, ks, vs, as_, bs = (t.detach().clone().requires_grad_(True) for t in (q, k, v, a, beta))
    _, sf_only = triton_chunkwise_gated_delta(qs, ks, vs, as_, bs, chunk_size=32, return_state=True)
    (sf_only * gs_d).sum().backward()
    assert qs.grad is None, f"Expected qs.grad is None for state-only loss, got {qs.grad}"

    # Unqualified chunk size C=64 must safely fall back to eager without launching Triton
    assert not _can_use_delta_triton(q, k, v, a, beta, 64)
    y64_ref = v61.chunkwise_gated_delta(q.detach(), k.detach(), v.detach(), a.detach(), beta.detach(), chunk_size=64)
    y64_pub = triton_chunkwise_gated_delta(q.detach(), k.detach(), v.detach(), a.detach(), beta.detach(), chunk_size=64)
    assert torch.equal(y64_ref, y64_pub)
    report["delta"] = {
        "fwd_max_abs": round(d_fwd, 7),
        "bwd_max_abs": round(d_bwd, 7),
        "nohist_bit_exact": True,
        "state_only_q_grad_none": True,
        "c64_eager_fallback": True,
    }

    # 3. Causal Banded W=24 Window Attention (+ null_key) + Astra large-logit (2^24) counterexample
    mix = v65.MixerV65(256, 4, 256, 24, False, "clos3", False, 32).to(device)
    qw = torch.randn(2, 4, 137, 64, device=device, requires_grad=True)
    kw = torch.randn(2, 4, 137, 64, device=device, requires_grad=True)
    vw = torch.randn(2, 4, 137, 64, device=device, requires_grad=True)
    qw2, kw2, vw2 = (t.detach().clone().requires_grad_(True) for t in (qw, kw, vw))
    nk2 = mix.null_key.detach().clone().requires_grad_(True)
    go_w = torch.randn(2, 4, 137, 64, device=device)

    yw_ref = mix.window_read(qw, kw, vw)
    yw_ref.backward(go_w)
    qr2 = md.apply_rope(qw2, mix.cos, mix.sin)
    kr2 = md.apply_rope(kw2, mix.cos, mix.sin)
    yw_tri = triton_window_attn(qr2, kr2, vw2, nk2, 24, block_size=16)
    yw_tri.backward(go_w)

    w_fwd = float((yw_ref - yw_tri).abs().max())
    w_bwd = max(
        float((qw.grad - qw2.grad).abs().max()),
        float((kw.grad - kw2.grad).abs().max()),
        float((vw.grad - vw2.grad).abs().max()),
        float((mix.null_key.grad - nk2.grad).abs().max()),
    )
    assert w_fwd < 1e-5 and w_bwd < 5e-5, (w_fwd, w_bwd)

    # Large-logit 2^24 backward stability test (exact Astra counterexample)
    ql = torch.zeros(1, 1, 1, 64, device=device, requires_grad=True)
    kl = torch.zeros(1, 1, 1, 64, device=device, requires_grad=True)
    vl = torch.zeros(1, 1, 1, 64, device=device, requires_grad=True)
    nkl = torch.zeros(1, 64, device=device, requires_grad=True)
    with torch.no_grad():
        ql[..., 0] = 32768.0
        kl[..., 0] = 4096.0
        nkl[..., 0] = 4096.0
        vl[..., 0] = 1.0
    out_l = triton_window_attn(ql, kl, vl, nkl, 24, block_size=16)
    out_l[..., 0].sum().backward()
    assert abs(float(out_l[0, 0, 0, 0]) - 0.5) < 1e-6
    assert abs(float(vl.grad[0, 0, 0, 0]) - 0.5) < 1e-5
    assert abs(float(kl.grad[0, 0, 0, 0]) - 1024.0) < 1e-2
    assert abs(float(nkl.grad[0, 0]) - (-1024.0)) < 1e-2
    if not _device_supports_ampere_smem(device):
        d128_rejected = False
        try:
            q128 = torch.randn(1, 1, 16, 128, device=device)
            triton_window_attn(q128, q128, q128, torch.randn(1, 128, device=device), 24, block_size=32)
        except ValueError:
            d128_rejected = True
        assert d128_rejected, "Expected block_size=32, D=128 to be rejected on 64 KiB target"
    report["window_w24"] = {
        "fwd_max_abs": round(w_fwd, 7),
        "bwd_max_abs": round(w_bwd, 7),
        "large_logit_2p24": "PASS",
    }

    # 4. Bit-exact checked Q30 packed-rail kernels (all finite FP16 + widening + sign check + NaN trap)
    raw_bits = torch.arange(0, 65536, dtype=torch.int32, device=device)
    fp16_all = raw_bits.to(torch.uint16).view(torch.float16)
    finite_fp16 = fp16_all[torch.isfinite(fp16_all)]
    in_range = finite_fp16[(finite_fp16 >= -64.0) & (finite_fp16 < 64.0)]
    q0 = v65.quantize_checked(in_range)
    pair_ref = v65.checked_pack_initial_rails(q0, q0)
    pair_tri = v65.checked_pack_initial_rails(q0, q0)
    df_h = (in_range * 0.25).to(torch.float16)
    dg_h = (in_range * -0.125).to(torch.float16)

    qf_ref = v65.quantize_checked(df_h)
    tf_ref = v62.dequantize(v65.unpack_rail(pair_ref, "v") + qf_ref)
    qf_tri, tf_tri = triton_quantize_df_shear(pair_tri, "v", df_h)
    assert torch.equal(qf_ref, qf_tri) and torch.equal(tf_ref, tf_tri)

    pair_ref2 = v65.update_packed_rail(pair_ref, "u", qf_ref + v65.quantize_checked(dg_h), sign=1)
    pair_tri2 = triton_quantize_dg_update_packed(pair_tri, "u", qf_tri, dg_h, sign=1)
    assert pair_tri2.packed and pair_tri2.fallbacks == 0
    assert torch.equal(v65.unpack_rail(pair_ref2, "u"), v65.unpack_rail(pair_tri2, "u"))
    assert torch.equal(v62.dequantize(v65.unpack_rail(pair_ref2, "u")), triton_unpack_dequantize(pair_tri2, "u"))
    pair_tri3 = triton_quantize_dg_update_packed(pair_tri2, "u", qf_tri, dg_h, sign=-1)
    assert torch.equal(v65.unpack_rail(pair_tri3, "u"), q0)

    # Nonfinite trap & invalid sign rejection
    for bad_fn in (
        lambda: triton_quantize_df_shear(pair_tri, "v", torch.full_like(df_h, float("nan"))),
        lambda: triton_quantize_dg_update_packed(pair_tri, "u", qf_tri, torch.full_like(dg_h, float("inf")), sign=1),
    ):
        caught = False
        try:
            bad_fn()
        except FloatingPointError:
            caught = True
        assert caught
    sign_caught = False
    try:
        triton_quantize_dg_update_packed(pair_tri, "u", qf_tri, dg_h, sign=2)
    except ValueError:
        sign_caught = True
    assert sign_caught
    report["packed_rails"] = "BIT_EXACT_PASS"

    # 5. Isolated End-to-End ChordV65 AMP FP16 forward + backward + 0-bit inversion + deepcopy check
    torch.manual_seed(4099)
    m_ref = v65.ChordV65(256, 256, 2, 4, 256).to(device)
    m_tri = copy.deepcopy(m_ref)
    patch_info = enable_triton_v65(m_tri)
    assert patch_info == {"clos3": 8, "window": 2, "delta": 2, "rails": 1}, patch_info
    # Verify m_ref is 100% unpatched & global v63 untouched
    assert "forward" not in m_ref.blocks[0].mixer.__dict__
    m_tri_copy = copy.deepcopy(m_tri)
    assert m_tri_copy.advance.__self__ is m_tri_copy

    ids = torch.randint(0, 256, (2, 96), device=device)
    targets = torch.randint(0, 256, (2, 96), device=device)
    with md.autocast_fp16(True):
        l_ref = m_ref(ids)
        l_tri = m_tri(ids)
        F.cross_entropy(l_ref.float().reshape(-1, 256), targets.reshape(-1)).backward()
        F.cross_entropy(l_tri.float().reshape(-1, 256), targets.reshape(-1)).backward()
    rev_stats = dict(m_tri.last_reversible_stats)
    rev_fallbacks = m_tri.get_reversible_fallbacks()
    assert rev_stats.get("packed_end") is True, rev_stats
    assert rev_stats.get("forward_fallbacks") == 0 and rev_stats.get("backward_fallbacks") == 0, rev_stats
    assert rev_fallbacks == 0, rev_fallbacks

    with md.autocast_fp16(True):
        st0_q = v65.quantize_checked(m_tri.emb(ids))
        rt = v65.suffix_backoff_plan(ids)
        st0 = v65.ChordState(v62.dequantize(st0_q), v62.dequantize(st0_q), st0_q.clone(), st0_q.clone(), ids, rt)
        st_end = m_tri.advance(st0)
        u_rec, v_rec = m_tri.invert(st_end.uq, st_end.vq, ids=ids, slots=rt)
    e2e_diff = float((l_ref.float() - l_tri.float()).abs().max())
    grad_diffs = [
        _rel_err(p1.grad, p2.grad)
        for p1, p2 in zip(m_ref.parameters(), m_tri.parameters())
        if p1.grad is not None and p2.grad is not None
    ]
    inv_changed = [int((u_rec != st0_q).sum()), int((v_rec != st0_q).sum())]
    assert inv_changed == [0, 0] and e2e_diff < 5e-3, (e2e_diff, inv_changed)
    # Replay dispatch-mutation guards:
    # (a) patched -> disable -> backward, (b) eager -> enable -> backward, (c) use_rails toggle -> backward
    for mode in ("disable", "eager_to_enable", "toggle_rails"):
        m_mut = copy.deepcopy(m_ref)
        if mode != "eager_to_enable":
            enable_triton_v65(m_mut)
        with md.autocast_fp16(True):
            l_mut = m_mut(ids)
        if mode == "disable":
            disable_triton_v65(m_mut)
        elif mode == "eager_to_enable":
            enable_triton_v65(m_mut)
        else:
            enable_triton_v65(m_mut, use_rails=False)
        mut_caught = False
        try:
            F.cross_entropy(l_mut.float().reshape(-1, 256), targets.reshape(-1)).backward()
        except RuntimeError:
            mut_caught = True
        assert mut_caught, f"Reversible replay failed to abort for mid-graph mutation mode={mode}"

    # Ownership-tracked disable_triton_v65 preserves pre-existing custom instance methods
    m_cust = copy.deepcopy(m_ref)
    custom_fwd = lambda x, route, v0=None: v65.MixerV65.forward(m_cust.blocks[0].mixer, x, route, v0=v0)
    m_cust.blocks[0].mixer.forward = custom_fwd
    enable_triton_v65(m_cust, use_delta=False)
    disable_triton_v65(m_cust)
    assert m_cust.blocks[0].mixer.__dict__.get("forward") is custom_fwd
    disable_triton_v65(m_tri_copy)
    assert "advance" not in m_tri_copy.__dict__ and "forward" not in m_tri_copy.blocks[0].mixer.__dict__

    disable_triton_v65(m_tri)
    assert "advance" not in m_tri.__dict__ and "forward" not in m_tri.blocks[0].mixer.__dict__
    report["e2e_chord_v65_amp"] = {
        "patched": patch_info,
        "max_logit_diff": round(e2e_diff, 6),
        "max_param_grad_rel": round(max(grad_diffs), 6),
        "invert_changed_ints": inv_changed,
        "packed_end": rev_stats.get("packed_end"),
        "forward_fallbacks": rev_stats.get("forward_fallbacks"),
        "backward_fallbacks": rev_stats.get("backward_fallbacks"),
        "deepcopy_disable_and_replay_guard": "PASS",
    }
    print(json.dumps(report, indent=2))


def _benchmark():
    if not torch.cuda.is_available() or not HAS_TRITON:
        print("CUDA + Triton required for benchmark")
        return
    import run_v65_benchmark as r65

    device = torch.device("cuda")
    torch.manual_seed(4099)
    base_chord = r65.build_model("ChordV65", 4096, 256, 6, 4, 1024, device)
    base_chord_sd = {k: v.detach().cpu().clone() for k, v in base_chord.state_dict().items()}
    del base_chord

    # Identical fixed batch stream across all benchmark arms
    gen = torch.Generator(device=device).manual_seed(2026)
    batches = [
        (
            torch.randint(0, 4096, (32, 512), generator=gen, device=device),
            torch.randint(0, 4096, (32, 512), generator=gen, device=device),
        )
        for _ in range(7)
    ]

    arms = (
        ("ChordV65_eager", "ChordV65", None),
        ("ChordV65_triton_win_delta_rails", "ChordV65", dict(use_clos3=False, use_window=True, use_delta=True, use_rails=True)),
        ("ChordV65_triton_all", "ChordV65", dict(use_clos3=True, use_window=True, use_delta=True, use_rails=True)),
        ("StdDense", "StdDense", None),
    )

    results = {}
    for label, mname, patch_kw in arms:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(4099)
        m = r65.build_model(mname, 4096, 256, 6, 4, 1024, device)
        if mname == "ChordV65":
            m.load_state_dict(base_chord_sd)
        patch_info = enable_triton_v65(m, **patch_kw) if patch_kw is not None else {}
        opt, sc = r65.make_unified_optimizer(m, peak_lr=1e-3, wd=0.1)
        scaler = md.make_scaler(True)

        # 2 warmup steps + 5 timed steps (strict check: abort on ANY skipped/failed optimizer update!)
        timed_losses = []
        total_fallbacks = 0
        for step_idx, (xb, yb) in enumerate(batches):
            if step_idx == 2:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            res = r65._step_batch_micro(m, opt, sc, scaler, xb, yb, micro_batch=32, use_amp=True)
            if (
                res.get("numerical_error")
                or res.get("nonfinite_loss")
                or res.get("norm_overflow")
                or not res.get("step_ran", False)
                or not math.isfinite(float(res["loss"]))
            ):
                raise RuntimeError(f"{label} failed update at step {step_idx}: {res}")
            total_fallbacks += int(res.get("fallbacks", 0))
            if step_idx >= 2:
                timed_losses.append(float(res["loss"]))
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / 5.0
        results[label] = {
            "patched": patch_info,
            "ms_per_step": round(ms, 1),
            "est_1500_steps_min": round(ms * 1500 / 60000.0, 2),
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
            "skipped_steps": 0,
            "final_loss": round(timed_losses[-1], 5),
            "fallbacks": total_fallbacks,
        }
        del m, opt, scaler

    # Micro-profile Delta Stage A vs Stage B (to quantify Stage-A Triton fusion ROI)
    q = F.normalize(torch.randn(32, 4, 512, 64, device=device), dim=-1)
    k = F.normalize(torch.randn(32, 4, 512, 64, device=device), dim=-1)
    v = torch.randn(32, 4, 512, 64, device=device)
    a = 0.9995 * torch.sigmoid(torch.randn(32, 4, 512, device=device) + 2.0)
    beta = 1.5 * torch.sigmoid(torch.randn(32, 4, 512, device=device))
    for _ in range(3):
        v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32)
        triton_chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        v61.chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32)
    torch.cuda.synchronize()
    ms_delta_eager = 1000.0 * (time.perf_counter() - t0) / 10.0
    t0 = time.perf_counter()
    for _ in range(10):
        triton_chunkwise_gated_delta(q, k, v, a, beta, chunk_size=32)
    torch.cuda.synchronize()
    ms_delta_tri_nohist = 1000.0 * (time.perf_counter() - t0) / 10.0
    results["delta_fwd_micro_ms"] = {
        "eager_1layer": round(ms_delta_eager, 2),
        "triton_nohist_1layer": round(ms_delta_tri_nohist, 2),
    }

    print("TRITON_BENCHMARK:", json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    if args.benchmark:
        _benchmark()
    if not (args.self_test or args.benchmark):
        _self_test()
