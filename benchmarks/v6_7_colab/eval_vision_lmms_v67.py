# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Official Third-Party Image & Multimodal Evaluation Harness.

Provides two neutral, reproducible, fail-closed evaluation tracks importing the audited
Chord v6.7 core modules strictly read-only:

  Track A — Pure-Vision Recognition & Strictly O(P) High-Res Scaling:
    - Official unmodified third-party vision datasets (Imagenette, CIFAR-100, ImageNet-1K
      via `torchvision.datasets`; fails closed if package or data is missing — NEVER
      fabricates dataset scores).
    - Head-to-head training & evaluation of `ChordVisionClassifierV67` (`ChordVisionStemV67`
      + 100% AdamW-free `ChordATGOptim` `O6`, exact `4N` persistent state bytes) vs a
      parameter-matched standard Dense ViT (`O(P^2)` self-attention + `AdamW`, `8N` bytes):
        * Top-1 / Top-5 val accuracy, val CE, median wall-clock step time, peak VRAM,
          optimizer state bytes, permanent Q30 `rail_norm` cap check.
        * High-resolution scaling sweep (`128 -> 224 -> 384 -> 512 -> 1024px`) comparing
          strictly linear `O(P)` `ChordVisionV67` MACs/latency/VRAM vs quadratic `O(P^2)` ViT.
        * Real-image 3-Tier Adaptive Visual Memory (`Tier 0 -> Tier 1 V8 -> Tier 2 V7`)
          audit across zero-order and certified low-rank first-order (`r = 4, 8`) with
          zero-slack FP64 dense-oracle verification.

  Track B — Official Upstream `lmms-eval` Multimodal VQA Adapter (`@register_model("chord_v67_mm")`):
    - Subclasses real upstream `lmms_eval.api.model.lmms` and registers `"chord_v67_mm"`
      into `lmms_eval.api.registry.MODEL_REGISTRY` (fails closed if `lmms-eval` is absent —
      NEVER fakes `lmms-eval` scoring).
    - Implements `loglikelihood`, `generate_until`, and `generate_until_multi_round`
      wiring PIL images -> `ChordVisionStemV67` + `Adaptive3TierVisualMemory` -> `ChordV67`
      backbone + HF tokenizer cleanly.
    - Named suite presets verified against upstream `lmms-eval`:
        * `mm_t4_smoke`:    `vstar_bench`, `docvqa_val`, `textvqa_val`
        * `mm_340m_vqa`:    `vstar_bench`, `docvqa_val`, `textvqa_val`, `chartqa`, `mmstar`
        * `mm_1b_flagship`: `vstar_bench`, `docvqa_val`, `textvqa_val`, `chartqa`,
                            `infovqa_val`, `ocrbench`, `mmstar`, `mmbench_en_dev`
    - Emits a companion **Chord 3-Tier Vision Pareto sidecar JSON** measured on actual
      request image features (tier exit distribution, % Tier-2 zooms, certified L2 error,
      rail token compression vs Dense ViT, `img/s`, `lmms_eval` version provenance).
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V65_DIR, V66_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import cuda_chord_v67_megakernel as mk67  # noqa: E402
import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as m67  # noqa: E402
import models_dense as md  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


# =============================================================================
# 0. Constants, Strict Provenance & Atomic Finite JSON Utilities
# =============================================================================

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SUPPORTED_VISION_DATASETS = ("imagenette", "cifar100", "imagenet1k")
DEFAULT_HIGHRES_SWEEP = (128, 224, 384, 512, 1024)

LMMS_SUITE_PRESETS: dict[str, tuple[str, ...]] = {
    "mm_t4_smoke": ("vstar_bench", "docvqa_val", "textvqa_val"),
    "mm_340m_vqa": ("vstar_bench", "docvqa_val", "textvqa_val", "chartqa", "mmstar"),
    "mm_1b_flagship": (
        "vstar_bench",
        "docvqa_val",
        "textvqa_val",
        "chartqa",
        "infovqa_val",
        "ocrbench",
        "mmstar",
        "mmbench_en_dev",
    ),
}

CHORD_V67_MM_PRESETS: dict[str, dict[str, Any]] = {
    "t4_nano": {
        "dim": 256,
        "depth": 4,
        "n_heads": 4,
        "max_len": 512,
        "window": 24,
        "chunk_size": 32,
        "patch_size": 4,
        "max_grid": 32,
        "vis_dim": 128,
        "vis_depth": 2,
        "vis_heads": 4,
        "n_summary_tokens": 8,
        "semantic_k_reads": 4,
        "semantic_d_mem": 64,
        "default_image_size": 64,
    },
    "mm_340m": {
        "dim": 1024,
        "depth": 24,
        "n_heads": 16,
        "max_len": 2048,
        "window": 64,
        "chunk_size": 64,
        "patch_size": 16,
        "max_grid": 64,
        "vis_dim": 512,
        "vis_depth": 6,
        "vis_heads": 8,
        "n_summary_tokens": 32,
        "semantic_k_reads": 8,
        "semantic_d_mem": 64,
        "default_image_size": 384,
    },
    "mm_1b": {
        "dim": 2048,
        "depth": 24,
        "n_heads": 16,
        "max_len": 4096,
        "window": 64,
        "chunk_size": 64,
        "patch_size": 16,
        "max_grid": 64,
        "vis_dim": 768,
        "vis_depth": 8,
        "vis_heads": 12,
        "n_summary_tokens": 64,
        "semantic_k_reads": 16,
        "semantic_d_mem": 64,
        "default_image_size": 512,
    },
}


def _require_strict_int(val: Any, name: str, *, allow_str: bool = False) -> int:
    """Strictly parse an exact integer, rejecting booleans and fractional/nonfinite floats (closes Adv 2)."""
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an exact integer, not bool ({val!r})")
    if isinstance(val, int):
        return int(val)
    if allow_str and isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s[0] in ("+", "-") and s[1:].isdigit())):
            return int(s)
        raise ValueError(f"{name} must be an integer string, got {val!r}")
    # Support numpy integer scalars cleanly while rejecting 1-element ndarrays / bool / floats (Adv 3!)
    if type(val).__module__ == "numpy":
        import numpy as _np

        if isinstance(val, _np.integer) and not isinstance(val, _np.bool_):
            return int(val.item())
    raise ValueError(f"{name} must be an exact integer, got {type(val).__name__}({val!r})")


def _parse_strict_bool(val: Any, name: str) -> bool:
    """Strictly parse a boolean from bool or canonical lowercase string (closes B7)."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    raise ValueError(f"{name} must be a bool or 'true'/'false' string, got {val!r}")


def _require_strict_finite_float(val: Any, name: str) -> float:
    """Strictly parse a finite float, rejecting booleans, complex numbers, NaN, and Inf."""
    if isinstance(val, (bool, complex)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    if isinstance(val, (int, float)):
        f = float(val)
    elif isinstance(val, str):
        f = float(val.strip())
    elif type(val).__module__ == "numpy" and hasattr(val, "item"):
        py_v = val.item()
        if isinstance(py_v, (bool, complex)):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
        f = float(py_v)
    else:
        raise ValueError(f"{name} must be a finite real number, got {type(val).__name__}({val!r})")
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _sanitize_json_obj(obj: Any, path: str = "$") -> Any:
    """Convert 0-D scalar tensors cleanly and fail closed on any NaN/Inf/complex before emitting JSON."""
    if isinstance(obj, complex):
        raise TypeError(f"Complex number not JSON-serializable at {path}: {obj!r}")
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0 and (not obj.is_complex()):
            val = obj.detach().item()
            return _sanitize_json_obj(val, path)
        raise TypeError(
            f"Non-0D or complex torch.Tensor not JSON-serializable at {path}: shape={tuple(obj.shape)}, dtype={obj.dtype}"
        )
    if type(obj).__module__ == "numpy" and hasattr(obj, "item") and getattr(obj, "ndim", 1) == 0:
        return _sanitize_json_obj(obj.item(), path)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Nonfinite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    return obj


def _assert_all_finite_json(obj: Any, path: str = "$") -> None:
    """Fail closed if any output metric contains NaN or Inf before writing JSON."""
    _sanitize_json_obj(obj, path)


def _dump_json_strict(payload: Any) -> str:
    """Serialize JSON strictly rejecting NaN/Inf/non-0D tensors on BOTH file and stdout paths (closes B12)."""
    clean = _sanitize_json_obj(payload)
    return json.dumps(clean, indent=2, allow_nan=False)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = _dump_json_strict(payload) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _require_torchvision():
    try:
        import torchvision
        from torchvision import datasets, transforms
        return torchvision, datasets, transforms
    except ImportError as exc:
        raise RuntimeError(
            "Track A requires `torchvision` (and `pillow`). Run with: "
            "`uv run --with torch --with numpy --with torchvision --with pillow python ...`"
        ) from exc


def _require_pil():
    try:
        from PIL import Image
        return Image
    except ImportError as exc:
        raise RuntimeError(
            "PIL (`pillow`) is required for image preprocessing. Install with `--with pillow`."
        ) from exc


def _try_import_lmms_eval():
    try:
        import lmms_eval
        from lmms_eval.api.instance import Instance
        from lmms_eval.api.model import lmms
        from lmms_eval.api.registry import MODEL_REGISTRY, get_model, register_model
        from lmms_eval import evaluator as lmms_evaluator
        from lmms_eval import models as lmms_models_pkg
        try:
            ver = importlib.metadata.version("lmms-eval")
        except importlib.metadata.PackageNotFoundError:
            ver = str(getattr(lmms_eval, "__version__", "unknown"))
        registry_v2 = getattr(lmms_models_pkg, "MODEL_REGISTRY_V2", None)
        get_model_v2 = getattr(lmms_models_pkg, "get_model", None)
        manifest_cls = None
        if registry_v2 is not None:
            try:
                from lmms_eval.models.registry_v2 import ModelManifest as _MM
                manifest_cls = _MM
            except ImportError:
                manifest_cls = None
        return {
            "lmms_eval": lmms_eval,
            "Instance": Instance,
            "lmms": lmms,
            "MODEL_REGISTRY": MODEL_REGISTRY,
            "MODEL_REGISTRY_V2": registry_v2,
            "ModelManifest": manifest_cls,
            "get_model": get_model,
            "get_model_v2": get_model_v2,
            "register_model": register_model,
            "evaluator": lmms_evaluator,
            "version": ver,
        }
    except ImportError:
        return None


def _require_lmms_eval() -> dict[str, Any]:
    mod = _try_import_lmms_eval()
    if mod is None:
        raise RuntimeError(
            "Track B requires official upstream `lmms-eval` (never fabricated). Run with: "
            "`uv run --with torch --with numpy --with torchvision --with pillow --with lmms-eval python ...`"
        )
    return mod


# =============================================================================
# 1. Track A — Pure-Vision Models, Datasets, High-Res O(P) Sweep & 3-Tier Audit
# =============================================================================

class ChordVisionClassifierV67(nn.Module):
    """Pure-vision classifier built on strictly O(P) `ChordVisionStemV67` (zero AdamW needed!)."""

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 3,
        patch_size: int = 16,
        max_grid: int = 64,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        rail_dim: int = 256,
        fine_dim: int = 128,
        n_summary: int = 8,
        rail_gain_cap: float = 0.04,
        use_tile_mean: bool = False,
        tile_size: int = 4,
        use_cuda_scan: bool = True,
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        self.num_classes = int(num_classes)
        self.patch_size = int(patch_size)
        self.rail_gain_cap = float(rail_gain_cap)
        self.tile_size = int(tile_size)
        self.stem = vis67.ChordVisionStemV67(
            in_channels=in_channels,
            patch_size=patch_size,
            max_grid=max_grid,
            vis_dim=vis_dim,
            vis_depth=vis_depth,
            vis_heads=vis_heads,
            rail_dim=rail_dim,
            fine_dim=fine_dim,
            n_summary=n_summary,
            rail_rms_scale=min(0.02, rail_gain_cap),
            rail_gain_cap=rail_gain_cap,
            use_tile_mean=use_tile_mean,
            tile_size=tile_size,
            use_cuda_scan=use_cuda_scan,
        )
        self.cls_norm = md.RMSNorm(rail_dim)
        self.head = nn.Linear(rail_dim, num_classes)

    def forward_with_visual_memory(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logits, summaries, fine_feats, pos_yx, s8, tile_ids)` for 3-tier audit."""
        summaries, fine_feats, pos_yx, s8, tile_ids = self.stem(images, return_simplex=True)
        pooled = self.cls_norm(summaries.mean(dim=1))
        logits = self.head(pooled)
        return logits, summaries, fine_feats, pos_yx, s8, tile_ids

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        summaries, _, _ = self.stem(images, return_simplex=False)
        pooled = self.cls_norm(summaries.mean(dim=1))
        return self.head(pooled)


class _DenseViTBlock(nn.Module):
    """Standard Pre-LN ViT Encoder Block with quadratic `O(P^2)` Multi-Head Self-Attention."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"ViT dim={dim} must be divisible by n_heads={n_heads}")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.d_head = dim // n_heads
        self.mlp_hidden = int(round(dim * float(mlp_ratio)))

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, self.mlp_hidden, bias=True)
        self.fc2 = nn.Linear(self.mlp_hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class DenseViTClassifier(nn.Module):
    """Standard Dense `O(P^2)` Vision Transformer baseline with interpolable 2D positions."""

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 3,
        patch_size: int = 16,
        max_grid: int = 64,
        dim: int = 128,
        depth: int = 2,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.max_grid = int(max_grid)
        self.dim = int(dim)
        self.depth = int(depth)
        self.n_heads = int(n_heads)
        self.mlp_ratio = float(mlp_ratio)

        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        pos_grid = max(1, max_grid // 2)
        self.pos_y = nn.Parameter(torch.randn(pos_grid, dim) * 0.02)
        self.pos_x = nn.Parameter(torch.randn(pos_grid, dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(
            _DenseViTBlock(dim=dim, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def _interp_1d_pos(self, table: torch.Tensor, length: int) -> torch.Tensor:
        if length == table.size(0):
            return table
        t = table.transpose(0, 1).unsqueeze(0)
        out = F.interpolate(t, size=length, mode="linear", align_corners=(length > 1 and table.size(0) > 1))
        return out.squeeze(0).transpose(0, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected images [B, C, H, W], got {tuple(images.shape)}")
        b, _, h_img, w_img = images.shape
        ps = self.patch_size
        if h_img % ps != 0 or w_img % ps != 0:
            raise ValueError(f"Image size {(h_img, w_img)} must be divisible by patch_size={ps}")
        x_2d = self.patch_embed(images)  # [B, D, Hp, Wp]
        hp, wp = int(x_2d.size(2)), int(x_2d.size(3))
        py = self._interp_1d_pos(self.pos_y.to(x_2d.dtype), hp)
        px = self._interp_1d_pos(self.pos_x.to(x_2d.dtype), wp)
        pos = (py[:, None, :] + px[None, :, :]).reshape(1, hp * wp, self.dim)
        x = x_2d.flatten(2).transpose(1, 2) + pos
        cls = self.cls_token.to(x.dtype).expand(b, -1, -1)
        tokens = torch.cat((cls, x), dim=1)  # [B, 1 + P, D]
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.head(self.norm_out(tokens[:, 0]))


def build_matched_vit_for_chord(
    chord_clf: ChordVisionClassifierV67,
    *,
    mlp_ratio: float = 4.0,
) -> DenseViTClassifier:
    """Construct a standard Dense ViT closely parameter-matched to `chord_clf`."""
    target_params = sum(p.numel() for p in chord_clf.parameters())
    ps = chord_clf.patch_size
    max_grid = chord_clf.stem.max_grid
    num_classes = chord_clf.num_classes
    base_depth = max(1, int(chord_clf.stem.vis_depth))
    base_heads = max(1, int(chord_clf.stem.vis_heads))

    best_cfg: tuple[int, int, int] | None = None
    best_rel = float("inf")
    cand_dims = [64, 80, 96, 112, 128, 144, 160, 192, 224, 256, 320, 384, 512]
    cand_depths = sorted({max(1, base_depth - 1), base_depth, base_depth + 1})

    for d in cand_dims:
        h = base_heads
        while h > 1 and (d % h != 0):
            h //= 2
        if d % h != 0:
            continue
        for depth in cand_depths:
            # Exact analytical parameter count for DenseViTClassifier
            pos_grid = max(1, max_grid // 2)
            p_embed = (3 * ps * ps * d + d) + (2 * pos_grid * d) + d
            h_mlp = int(round(d * mlp_ratio))
            p_blk = (2 * d) + (d * 3 * d + 3 * d) + (d * d + d) + (2 * d) + (d * h_mlp + h_mlp) + (h_mlp * d + d)
            p_head = (2 * d) + (d * num_classes + num_classes)
            est = p_embed + depth * p_blk + p_head
            rel = abs(est - target_params) / float(max(1, target_params))
            if rel < best_rel:
                best_rel = rel
                best_cfg = (d, depth, h)

    assert best_cfg is not None
    vit_dim, vit_depth, vit_heads = best_cfg
    return DenseViTClassifier(
        num_classes=num_classes,
        in_channels=chord_clf.stem.in_channels,
        patch_size=ps,
        max_grid=max_grid,
        dim=vit_dim,
        depth=vit_depth,
        n_heads=vit_heads,
        mlp_ratio=mlp_ratio,
    )


def estimate_vision_classifier_macs(model: nn.Module, img_hw: tuple[int, int]) -> dict[str, int]:
    """Exact single-image analytical forward MACs (`1 MAC = 2 FLOPs`) for ChordVisionV67 or DenseViT."""
    h_img, w_img = int(img_hw[0]), int(img_hw[1])
    if isinstance(model, ChordVisionClassifierV67):
        vs = model.stem
        ps = int(vs.patch_size)
        if h_img % ps != 0 or w_img % ps != 0:
            raise ValueError(f"img_hw={img_hw} not divisible by patch_size={ps}")
        hp, wp = h_img // ps, w_img // ps
        p_cnt = hp * wp
        dv = int(vs.vis_dim)
        s_cnt = int(vs.n_summary)
        patch_macs = p_cnt * int(vs.in_channels) * ps * ps * dv
        block_dom = 0
        scan_macs = 0
        for blk in vs.blocks:
            c_mac = m67._clos_macs_per_token(blk.p2s_q)
            block_dom += (
                34 * p_cnt * dv
                + 4 * (p_cnt + s_cnt) * c_mac
                + 4 * p_cnt * s_cnt * dv
                + 9 * (p_cnt + s_cnt) * c_mac
            )
            scan_macs += 4 * p_cnt * dv
        export_macs = p_cnt * m67._clos_macs_per_token(vs.fine_proj) + s_cnt * m67._clos_macs_per_token(vs.sum_proj)
        head_macs = int(vs.rail_dim) * int(model.num_classes)
        total = patch_macs + block_dom + scan_macs + export_macs + head_macs
        return {
            "n_patches": int(p_cnt),
            "patch_embed_macs": int(patch_macs),
            "backbone_dominant_macs": int(block_dom),
            "scan_macs": int(scan_macs),
            "export_and_head_macs": int(export_macs + head_macs),
            "quadratic_attn_macs": 0,
            "total_macs": int(total),
            "total_flops": int(2 * total),
        }
    if isinstance(model, DenseViTClassifier):
        ps = int(model.patch_size)
        if h_img % ps != 0 or w_img % ps != 0:
            raise ValueError(f"img_hw={img_hw} not divisible by patch_size={ps}")
        p_cnt = (h_img // ps) * (w_img // ps)
        n_tok = p_cnt + 1  # CLS + patches
        d = int(model.dim)
        patch_macs = p_cnt * int(model.in_channels) * ps * ps * d
        proj_mlp = 0
        quad_attn = 0
        for blk in model.blocks:
            proj_mlp += 4 * n_tok * d * d + 2 * n_tok * d * int(blk.mlp_hidden)
            quad_attn += 2 * n_tok * n_tok * d
        head_macs = d * int(model.num_classes)
        total = patch_macs + proj_mlp + quad_attn + head_macs
        return {
            "n_patches": int(p_cnt),
            "patch_embed_macs": int(patch_macs),
            "backbone_dominant_macs": int(proj_mlp + quad_attn),
            "scan_macs": 0,
            "export_and_head_macs": int(head_macs),
            "quadratic_attn_macs": int(quad_attn),
            "total_macs": int(total),
            "total_flops": int(2 * total),
        }
    raise TypeError(f"Unsupported vision model type: {type(model).__name__}")


class _SeededAugmentDataset(Dataset):
    """Wraps a raw dataset with per-(seed, epoch, sample_idx) isolated RNG transforms (closes B9).

    Ensures ChordVisionV67 and Dense ViT arms receive BIT-FOR-BIT identical augmented pixel tensors
    regardless of how much global RNG model construction consumed!
    """

    def __init__(self, base_ds: Dataset, transform: Callable[[Any], Any], seed: int, epoch: int = 0):
        self._base_ds = base_ds
        self._transform = transform
        self._seed = int(seed)
        self._epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._base_ds)

    def __getitem__(self, idx: int):
        img, target = self._base_ds[idx]
        digest = hashlib.blake2b(f"{self._seed}:{self._epoch}:{int(idx)}".encode("utf-8"), digest_size=8).digest()
        sample_seed = int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF
        py_state = random.getstate()
        try:
            with torch.random.fork_rng(devices=[]):
                # Seed CPU default generator directly so CUDA RNG state is never touched (Adv 2!)
                torch.random.default_generator.manual_seed(sample_seed)
                random.seed(sample_seed)
                out_img = self._transform(img)
        finally:
            random.setstate(py_state)
        return out_img, target

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_ds, name)


def _check_split_disjoint_paths(train_paths: list[str | Path], val_paths: list[str | Path], dataset_name: str) -> None:
    """Reject any canonical path, symlink, or hardlink overlap between train and val splits (closes B8)."""
    tr_canon: set[str] = set()
    tr_inodes: set[tuple[int, int]] = set()
    for p in train_paths:
        rp = os.path.realpath(str(p))
        tr_canon.add(rp)
        st = os.stat(rp)
        tr_inodes.add((int(st.st_dev), int(st.st_ino)))
    for p in val_paths:
        rp = os.path.realpath(str(p))
        st = os.stat(rp)
        ino = (int(st.st_dev), int(st.st_ino))
        if rp in tr_canon or ino in tr_inodes:
            raise ValueError(
                f"{dataset_name} train/val split overlap detected on canonical file {rp!r} (refusing leakage!)"
            )


def _state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 fingerprint over all tensors in a model state_dict (closes B10)."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_vision_dataset(
    dataset_name: str,
    data_root: str | Path,
    image_size: int = 224,
    *,
    download: bool = False,
    seed: int | None = None,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Load an official unmodified third-party vision dataset via `torchvision` (strict fail-closed!)."""
    name = str(dataset_name).strip().lower()
    if name not in SUPPORTED_VISION_DATASETS:
        raise ValueError(f"Unsupported dataset={dataset_name!r}; expected one of {SUPPORTED_VISION_DATASETS}")
    tv, tv_datasets, tv_transforms = _require_torchvision()
    root = Path(data_root).expanduser()
    sz = _require_strict_int(image_size, "image_size")
    if sz <= 0:
        raise ValueError(f"image_size must be positive, got {sz}")

    train_tf = tv_transforms.Compose([
        tv_transforms.RandomResizedCrop(sz, scale=(0.6, 1.0)),
        tv_transforms.RandomHorizontalFlip(),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = tv_transforms.Compose([
        tv_transforms.Resize(int(round(sz * 1.14))),
        tv_transforms.CenterCrop(sz),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    raw_train_tf = None if seed is not None else train_tf

    if name == "imagenette":
        if not hasattr(tv_datasets, "Imagenette"):
            raise RuntimeError("Installed torchvision does not expose `torchvision.datasets.Imagenette`.")
        extracted_dir = root / "imagenette2-320"
        do_dl = bool(download and (not extracted_dir.exists()))
        if not do_dl and not extracted_dir.exists():
            raise FileNotFoundError(
                f"Imagenette not found at {extracted_dir}. Re-run with `--download` or place dataset at {root}."
            )
        root.mkdir(parents=True, exist_ok=True)
        train_ds = tv_datasets.Imagenette(root=str(root), split="train", size="320px", download=do_dl, transform=raw_train_tf)
        val_ds = tv_datasets.Imagenette(root=str(root), split="val", size="320px", download=False, transform=val_tf)
        if list(train_ds.classes) != list(val_ds.classes) or list(train_ds.wnids) != list(val_ds.wnids):
            raise ValueError(
                f"Imagenette train/val ordered class mismatch: {len(train_ds.classes)} vs {len(val_ds.classes)} classes"
            )
        if train_ds.class_to_idx != val_ds.class_to_idx:
            raise ValueError("Imagenette train/val class_to_idx mapping mismatch")
        if len(train_ds.classes) != 10:
            raise ValueError(f"Imagenette must have exactly 10 classes, got {len(train_ds.classes)}")
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise ValueError(f"Imagenette split is empty: train={len(train_ds)}, val={len(val_ds)}")
        _check_split_disjoint_paths(
            [p for p, _ in train_ds._samples],
            [p for p, _ in val_ds._samples],
            "imagenette",
        )
        num_classes = 10
        source = "torchvision.datasets.Imagenette(size='320px')"
    elif name == "cifar100":
        cifar_dir = root / "cifar-100-python"
        if (not download) and (not cifar_dir.exists()):
            raise FileNotFoundError(
                f"CIFAR-100 not found at {cifar_dir}. Re-run with `--download` or place dataset at {root}."
            )
        root.mkdir(parents=True, exist_ok=True)
        train_ds = tv_datasets.CIFAR100(root=str(root), train=True, download=bool(download), transform=raw_train_tf)
        val_ds = tv_datasets.CIFAR100(root=str(root), train=False, download=bool(download), transform=val_tf)
        if list(train_ds.classes) != list(val_ds.classes):
            raise ValueError(
                f"CIFAR-100 train/val ordered class mismatch: {len(train_ds.classes)} vs {len(val_ds.classes)} classes"
            )
        if train_ds.class_to_idx != val_ds.class_to_idx:
            raise ValueError("CIFAR-100 train/val class_to_idx mapping mismatch")
        if len(train_ds.classes) != 100:
            raise ValueError(f"CIFAR-100 must have exactly 100 classes, got {len(train_ds.classes)}")
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise ValueError(f"CIFAR-100 split is empty: train={len(train_ds)}, val={len(val_ds)}")
        tr_bin = cifar_dir / "train"
        te_bin = cifar_dir / "test"
        if tr_bin.exists() and te_bin.exists():
            _check_split_disjoint_paths([tr_bin], [te_bin], "cifar100")
        num_classes = 100
        source = "torchvision.datasets.CIFAR100"
    else:
        # imagenet1k via standard ImageFolder layout: <root>/train and <root>/val
        train_dir = root / "train"
        val_dir = root / "val"
        if not train_dir.is_dir() or not val_dir.is_dir():
            raise FileNotFoundError(
                f"ImageNet-1K requires official ImageFolder layout at {train_dir} and {val_dir} (fail-closed)."
            )
        if os.path.realpath(str(train_dir)) == os.path.realpath(str(val_dir)):
            raise ValueError(f"ImageNet-1K train and val directories resolve to the same path: {train_dir}")
        train_ds = tv_datasets.ImageFolder(root=str(train_dir), transform=raw_train_tf)
        val_ds = tv_datasets.ImageFolder(root=str(val_dir), transform=val_tf)
        if list(train_ds.classes) != list(val_ds.classes):
            raise ValueError(
                f"ImageNet-1K train/val class mismatch: {len(train_ds.classes)} vs {len(val_ds.classes)} classes"
            )
        if train_ds.class_to_idx != val_ds.class_to_idx:
            raise ValueError("ImageNet-1K train/val class_to_idx mapping mismatch")
        if len(train_ds.classes) != 1000:
            raise ValueError(
                f"ImageNet-1K requires exactly 1000 classes, got {len(train_ds.classes)} "
                f"(refusing mislabeled subset as imagenet1k!)"
            )
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise ValueError(f"ImageNet-1K split is empty: train={len(train_ds)}, val={len(val_ds)}")
        _check_split_disjoint_paths(
            [p for p, _ in train_ds.samples],
            [p for p, _ in val_ds.samples],
            "imagenet1k",
        )
        num_classes = 1000
        source = "torchvision.datasets.ImageFolder(imagenet1k)"

    if seed is not None:
        train_ds = _SeededAugmentDataset(train_ds, train_tf, seed=int(seed), epoch=0)

    provenance = {
        "dataset": name,
        "source": source,
        "torchvision_version": str(getattr(tv, "__version__", "unknown")),
        "data_root": str(root),
        "image_size": sz,
        "num_classes": int(num_classes),
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "split_disjoint_verified": True,
        "seeded_augmentations": seed is not None,
        "synthetic_placeholder": False,
    }
    return train_ds, val_ds, provenance


@torch.no_grad()
def evaluate_vision_accuracy(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
    use_amp: bool = False,
) -> dict[str, float]:
    """Compute exact Top-1 / Top-5 accuracy and cross-entropy loss on a validation loader."""
    model.eval()
    total = 0
    top1_correct = 0
    top5_correct = 0
    ce_sum = 0.0
    amp_ok = bool(use_amp and device.type == "cuda")

    for b_idx, (imgs, targets) in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        imgs = imgs.to(device, non_blocking=(device.type == "cuda"))
        targets = targets.to(device, dtype=torch.long, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_ok):
            logits = model(imgs)
        logits_f32 = logits.float()
        if not bool(torch.isfinite(logits_f32).all().item()):
            raise RuntimeError("Nonfinite logits encountered during validation")
        bs = int(targets.size(0))
        batch_ce = float(F.cross_entropy(logits_f32, targets, reduction="sum").item())
        if not math.isfinite(batch_ce):
            raise RuntimeError(f"Nonfinite validation cross-entropy encountered: {batch_ce!r}")
        ce_sum += batch_ce
        k5 = min(5, int(logits_f32.size(-1)))
        topk_idx = logits_f32.topk(k5, dim=-1).indices
        top1_correct += int((topk_idx[:, 0] == targets).sum().item())
        top5_correct += int((topk_idx == targets.unsqueeze(1)).any(dim=1).sum().item())
        total += bs

    if total == 0:
        raise ValueError("Validation loader yielded 0 samples")
    val_ce = ce_sum / float(total)
    if not math.isfinite(val_ce):
        raise RuntimeError(f"Nonfinite aggregate validation CE: {val_ce!r}")
    return {
        "val_samples_evaluated": int(total),
        "val_top1_acc": round(top1_correct / float(total), 6),
        "val_top5_acc": round(top5_correct / float(total), 6),
        "val_ce_loss": round(val_ce, 6),
        "val_all_finite": True,
    }


def _train_single_vision_arm(
    arm_name: str,
    model_factory: Callable[[], nn.Module],
    optimizer_kind: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    train_steps: int,
    lr: float,
    weight_decay: float,
    use_amp: bool,
    eval_max_batches: int | None,
    seed: int,
    guard_gamma: float = 0.0,
    return_cpu_state_dict: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Isolated per-arm training + evaluation ensuring zero cross-arm peak VRAM bleed (closes B1/B2/B9/B10)."""
    n_steps = _require_strict_int(train_steps, "train_steps")
    if n_steps <= 0:
        raise ValueError(f"train_steps must be > 0 for Track A training arm {arm_name!r}, got {n_steps}")

    torch.manual_seed(seed)
    _reset_peak_mem(device)
    model = model_factory().to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    amp_ok = bool(use_amp and device.type == "cuda")

    if optimizer_kind == "chord_atg_o6":
        groups = opt67.build_atg_param_groups(
            model,
            base_lr=lr,
            base_wd=weight_decay,
            rail_gain_cap=getattr(model, "rail_gain_cap", 0.04),
        )
        optimizer: torch.optim.Optimizer = opt67.ChordATGOptim(
            groups, lr=lr, weight_decay=weight_decay, mode="O6", guard_gamma=guard_gamma
        )
        if device.type == "cuda":
            mk67.enable_chord_v67_megakernel(model, optimizer, fast_train=True)
    elif optimizer_kind == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer_kind={optimizer_kind!r}")

    scaler = torch.amp.GradScaler(device.type, enabled=amp_ok)
    model.train()
    step_ms: list[float] = []
    last_train_loss = 0.0
    attempted_steps = 0
    amp_skipped_steps = 0
    all_train_forward_finite = True
    all_unscaled_grads_finite = True
    all_params_finite = True
    all_opt_state_finite = True

    epoch_idx = 0
    if hasattr(train_loader.dataset, "set_epoch"):
        train_loader.dataset.set_epoch(epoch_idx)
    it = iter(train_loader)
    for step_idx in range(n_steps):
        try:
            imgs, targets = next(it)
        except StopIteration:
            epoch_idx += 1
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch_idx)
            it = iter(train_loader)
            imgs, targets = next(it)
        imgs = imgs.to(device, non_blocking=(device.type == "cuda"))
        targets = targets.to(device, dtype=torch.long, non_blocking=(device.type == "cuda"))

        _sync_device(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_ok):
            logits = model(imgs)
            loss = F.cross_entropy(logits.float(), targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        attempted_steps += 1
        amp_step_skipped = bool(scale_after < scale_before)
        if amp_step_skipped:
            amp_skipped_steps += 1
        _sync_device(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step_idx >= min(2, max(0, n_steps - 1)):
            step_ms.append(dt_ms)

        # Post-timing finiteness audit: forward values, unscaled grads on EVERY attempted step (even if AMP skipped!),
        # live params, AND optimizer moments (closes B2 & R2-1!)
        loss_val = float(loss.detach().item())
        if not (bool(torch.isfinite(logits.detach().float()).all().item()) and math.isfinite(loss_val)):
            all_train_forward_finite = False
        for p in model.parameters():
            if p.grad is not None and (not bool(torch.isfinite(p.grad.detach()).all().item())):
                all_unscaled_grads_finite = False
                break
        for p in model.parameters():
            if not bool(torch.isfinite(p.detach()).all().item()):
                all_params_finite = False
                break
        for st in optimizer.state.values():
            if not isinstance(st, dict):
                continue
            for v in st.values():
                if isinstance(v, torch.Tensor) and (not bool(torch.isfinite(v.detach()).all().item())):
                    all_opt_state_finite = False
                    break
            if not all_opt_state_finite:
                break
        last_train_loss = loss_val

    # Synchronize deferred counters & reconcile exact committed steps (closes B1!)
    if isinstance(optimizer, opt67.ChordATGOptim):
        st_info = optimizer.persistent_state_bytes()
        opt_bytes = int(st_info["total_persistent_bytes"])
        allocated_params = int(st_info["allocated_params"])
        bytes_per_param = float(st_info["bytes_per_allocated_param"])
        adamw_groups = int(st_info["adamw_groups"])
        guard_restarts = int(st_info["guard_restarts"])
        opt_nonfin_skips = int(st_info["nonfinite_skips"])
    else:
        opt_bytes = sum(
            int(v.numel() * v.element_size())
            for st in optimizer.state.values()
            if isinstance(st, dict)
            for k, v in st.items()
            if k != "step" and isinstance(v, torch.Tensor)
        )
        allocated_params = sum(
            int(p.numel())
            for p, st in optimizer.state.items()
            if isinstance(st, dict) and len(st) > 0
        )
        bytes_per_param = opt_bytes / float(max(1, allocated_params))
        adamw_groups = len(optimizer.param_groups)
        guard_restarts = 0
        opt_nonfin_skips = 0

    # Post-flush verification of live parameters and optimizer state tensors
    for p in model.parameters():
        if not bool(torch.isfinite(p.detach()).all().item()):
            all_params_finite = False
            break
    step_vals: list[int] = []
    for st in optimizer.state.values():
        if not isinstance(st, dict) or len(st) == 0:
            continue
        if "step" not in st:
            raise RuntimeError(f"Arm {arm_name} allocated optimizer state entry missing required 'step' counter")
        sv = st["step"]
        if isinstance(sv, torch.Tensor):
            if sv.numel() != 1 or sv.is_complex() or sv.dtype == torch.bool:
                raise RuntimeError(f"Arm {arm_name} invalid tensor step counter: shape={tuple(sv.shape)}, dtype={sv.dtype}")
            sv_f = float(sv.detach().double().item())
            if (not math.isfinite(sv_f)) or (not sv_f.is_integer()):
                raise RuntimeError(f"Arm {arm_name} non-integral tensor step counter: {sv_f!r}")
            step_vals.append(int(sv_f))
        else:
            step_vals.append(_require_strict_int(sv, f"Arm {arm_name} optimizer state['step']"))
        for v in st.values():
            if isinstance(v, torch.Tensor) and (not bool(torch.isfinite(v.detach()).all().item())):
                all_opt_state_finite = False

    committed_steps = attempted_steps - amp_skipped_steps - opt_nonfin_skips
    if committed_steps < 0:
        raise RuntimeError(
            f"Arm {arm_name} invalid negative committed_steps={committed_steps}: "
            f"attempted={attempted_steps}, amp_skipped={amp_skipped_steps}, opt_nonfin_skips={opt_nonfin_skips}"
        )
    if allocated_params > 0 and not step_vals:
        raise RuntimeError(f"Arm {arm_name} has allocated_params={allocated_params} but zero optimizer step counters")
    if step_vals and (min(step_vals) != committed_steps or max(step_vals) != committed_steps):
        raise RuntimeError(
            f"Arm {arm_name} committed step mismatch: identity={committed_steps}, "
            f"optimizer state steps=[{min(step_vals)}, {max(step_vals)}]"
        )
    if committed_steps <= 0 or allocated_params <= 0:
        raise RuntimeError(
            f"Arm {arm_name} failed to commit training updates: attempted={attempted_steps}, "
            f"amp_skipped={amp_skipped_steps}, opt_nonfin_skips={opt_nonfin_skips}, allocated_params={allocated_params}"
        )

    rail_max = (
        float(model.stem.rail_norm.weight.detach().double().abs().max().item())
        if isinstance(model, ChordVisionClassifierV67)
        else None
    )
    if rail_max is not None and rail_max > float(model.rail_gain_cap):
        raise RuntimeError(f"ChordVisionStemV67 rail_norm exceeded cap {model.rail_gain_cap}: {rail_max}")

    val_metrics = evaluate_vision_accuracy(
        model, val_loader, device, max_batches=eval_max_batches, use_amp=amp_ok
    )
    peak_mb = _peak_vram_mb(device)

    if isinstance(optimizer, opt67.ChordATGOptim) and device.type == "cuda":
        mk67.disable_chord_v67_megakernel(model, optimizer)
    trained_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    weight_sha = _state_dict_sha256(trained_sd_cpu)
    del scaler, optimizer, model
    _reset_peak_mem(device)

    no_opt_nonfin_skips = (opt_nonfin_skips == 0)
    no_amp_skips = (amp_skipped_steps == 0)
    all_finite = bool(
        all_train_forward_finite
        and all_unscaled_grads_finite
        and all_params_finite
        and all_opt_state_finite
        and no_opt_nonfin_skips
        and no_amp_skips
        and val_metrics.get("val_all_finite", False)
    )
    arm_report = {
        "arm": arm_name,
        "optimizer": optimizer_kind,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "lr_schedule": "constant",
        "params": n_params,
        "allocated_params": int(allocated_params),
        "train_steps": int(n_steps),
        "attempted_steps": int(attempted_steps),
        "amp_skipped_steps": int(amp_skipped_steps),
        "optimizer_nonfinite_skips": int(opt_nonfin_skips),
        "committed_steps": int(committed_steps),
        "all_train_forward_finite": bool(all_train_forward_finite),
        "all_unscaled_grads_finite": bool(all_unscaled_grads_finite),
        "all_params_finite": bool(all_params_finite),
        "all_opt_state_finite": bool(all_opt_state_finite),
        "no_optimizer_nonfinite_skips": bool(no_opt_nonfin_skips),
        "val_passes_completed": 1,
        "all_finite": all_finite,
        "trained_weight_sha256": weight_sha,
        "final_train_ce": round(last_train_loss, 6),
        "median_step_ms": round(statistics.median(step_ms) if step_ms else 0.0, 3),
        "peak_vram_mb": round(peak_mb, 2),
        "optimizer_persistent_bytes": opt_bytes,
        "optimizer_bytes_per_param": round(bytes_per_param, 4),
        "adamw_groups": adamw_groups,
        "guard_restarts": guard_restarts,
        "rail_norm_max_abs": round(rail_max, 6) if rail_max is not None else None,
        **val_metrics,
    }
    if return_cpu_state_dict:
        return arm_report, trained_sd_cpu
    return arm_report


def run_highres_scaling_sweep(
    chord_factory: Callable[[], ChordVisionClassifierV67],
    vit_factory: Callable[[], DenseViTClassifier],
    device: torch.device,
    *,
    resolutions: tuple[int, ...] = DEFAULT_HIGHRES_SWEEP,
    measure_max_res: int | None = None,
    batch_size: int = 1,
    iters: int = 5,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Compare strictly linear `O(P)` ChordVisionV67 vs quadratic `O(P^2)` Dense ViT across resolutions."""
    chord_proto = chord_factory().eval()
    vit_proto = vit_factory().eval()
    chord_params = int(sum(p.numel() for p in chord_proto.parameters()))
    vit_params = int(sum(p.numel() for p in vit_proto.parameters()))
    amp_ok = bool(use_amp and device.type == "cuda")
    if measure_max_res is None:
        measure_max_res = 1024 if device.type == "cuda" else 224

    def _measure_fwd(factory: Callable[[], nn.Module], res: int) -> dict[str, Any]:
        _reset_peak_mem(device)
        mod = None
        x = None
        mk_enabled = False
        try:
            mod = factory().to(device).eval()
            if device.type == "cuda" and isinstance(mod, ChordVisionClassifierV67):
                mk67.enable_chord_v67_megakernel(mod, None, fast_train=False)
                mk_enabled = True
            x = torch.randn(batch_size, 3, res, res, device=device)
            with torch.no_grad():
                for _ in range(2):
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_ok):
                        y_w = mod(x)
                    del y_w
                _sync_device(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                times_ms = []
                for _ in range(max(1, int(iters))):
                    t0 = time.perf_counter()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_ok):
                        y = mod(x)
                    _sync_device(device)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                    if not bool(torch.isfinite(y.detach().float()).all().item()):
                        raise RuntimeError(f"Nonfinite forward output during scaling sweep at res={res}")
                    del y
            med_ms = statistics.median(times_ms)
            peak_mb = _peak_vram_mb(device)
            return {
                "status": "measured",
                "median_ms": round(med_ms, 3),
                "img_per_sec": round((batch_size * 1000.0) / max(1e-6, med_ms), 2),
                "peak_vram_mb": round(peak_mb, 2),
            }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                return {"status": "oom", "median_ms": None, "img_per_sec": None, "peak_vram_mb": None}
            raise
        finally:
            if mk_enabled and mod is not None:
                mk67.disable_chord_v67_megakernel(mod, None)
            del mod, x
            _reset_peak_mem(device)

    rows: list[dict[str, Any]] = []
    for res in resolutions:
        c_macs = estimate_vision_classifier_macs(chord_proto, (res, res))
        v_macs = estimate_vision_classifier_macs(vit_proto, (res, res))
        row: dict[str, Any] = {
            "resolution": int(res),
            "n_patches": int(c_macs["n_patches"]),
            "chord_total_macs": int(c_macs["total_macs"]),
            "vit_total_macs": int(v_macs["total_macs"]),
            "vit_quadratic_attn_macs": int(v_macs["quadratic_attn_macs"]),
            "vit_over_chord_mac_ratio": round(v_macs["total_macs"] / float(max(1, c_macs["total_macs"])), 4),
        }
        if res <= measure_max_res:
            row["chord_runtime"] = _measure_fwd(chord_factory, res)
            row["vit_runtime"] = _measure_fwd(vit_factory, res)
            if (
                row["chord_runtime"]["status"] == "measured"
                and row["vit_runtime"]["status"] == "measured"
                and row["chord_runtime"]["median_ms"] > 0.0
            ):
                row["chord_speedup_vs_vit"] = round(
                    row["vit_runtime"]["median_ms"] / row["chord_runtime"]["median_ms"], 3
                )
            else:
                row["chord_speedup_vs_vit"] = None
        else:
            row["chord_runtime"] = {"status": "analytical_only"}
            row["vit_runtime"] = {"status": "analytical_only"}
            row["chord_speedup_vs_vit"] = None
        rows.append(row)

    # Empirical log-log scaling slope of MACs vs P between smallest & largest resolution
    mac_slope_chord = None
    mac_slope_vit = None
    if len(rows) >= 2 and rows[-1]["n_patches"] > rows[0]["n_patches"]:
        dp = math.log(rows[-1]["n_patches"] / float(rows[0]["n_patches"]))
        mac_slope_chord = round(math.log(rows[-1]["chord_total_macs"] / float(rows[0]["chord_total_macs"])) / dp, 4)
        mac_slope_vit = round(math.log(rows[-1]["vit_total_macs"] / float(rows[0]["vit_total_macs"])) / dp, 4)

    return {
        "device": str(device),
        "chord_params": chord_params,
        "vit_params": vit_params,
        "vit_over_chord_param_ratio": round(vit_params / float(max(1, chord_params)), 4),
        "chord_mac_scaling_exponent": mac_slope_chord,
        "vit_mac_scaling_exponent": mac_slope_vit,
        "resolutions": rows,
    }


@torch.no_grad()
def audit_3tier_visual_memory_on_images(
    chord_clf: ChordVisionClassifierV67,
    images: torch.Tensor,
    *,
    eps_tols: tuple[float, ...] = (0.5, 0.25, 0.1, 0.0),
    low_ranks: tuple[int | None, ...] = (4, 8),
    tau: float = 4.0,
    u: float = 1.0,
    tile_size: int = 4,
    max_queries_per_image: int = 4,
    moment_mode: str = "tangent",
) -> dict[str, Any]:
    """Audit genuine lazy 3-Tier Adaptive Visual Memory on real `ChordVisionClassifierV67` image features."""
    chord_clf.eval()
    _, summaries, fine_feats, _pos_yx, _s8, _tids = chord_clf.forward_with_visual_memory(images)
    b, p_cnt, d_f = fine_feats.shape
    hp = images.size(2) // chord_clf.patch_size
    wp = images.size(3) // chord_clf.patch_size
    tile_ids, n_tiles = vis67.partition_visual_tiles_2d(hp, wp, tile_size=tile_size, device=images.device)

    # Normalize fine keys onto unit sphere & soft-ball bound payloads (`||v||_2 <= sqrt(d_f)`).
    k_all = v66._safe_l2_normalize(fine_feats.float(), eps=1e-6)
    v_all = v66._safe_soft_ball(fine_feats.float())
    m_bound = math.sqrt(float(d_f))
    # Derive query vectors from the image's own learned summary tokens projected into `d_f`
    s_raw = summaries.float()
    if s_raw.size(-1) >= d_f:
        q_raw = s_raw[:, :max_queries_per_image, :d_f]
    else:
        q_raw = F.pad(s_raw[:, :max_queries_per_image, :], (0, d_f - s_raw.size(-1)))
    q_all = v66._safe_l2_normalize(q_raw, eps=1e-6)
    n_q = int(q_all.size(1))
    m_per_page = p_cnt / float(max(1, n_tiles))
    raw_page_scalars = m_per_page * float(2 * d_f)

    modes: list[tuple[str, bool, int | None]] = [("zero_order", False, None)]
    for r in low_ranks:
        modes.append(("first_order_full" if r is None else f"first_order_rank{r}", True, r))

    mode_reports: dict[str, Any] = {}
    for label, use_fo, lr_val in modes:
        if not use_fo:
            summary_scalars = 2 * d_f + 2
        elif lr_val is None:
            summary_scalars = 2 * d_f + d_f * d_f + 2
        else:
            summary_scalars = (int(lr_val) + 1) * (2 * d_f) + 3
        byte_savings_pct = round(100.0 * (1.0 - summary_scalars / max(1e-12, raw_page_scalars)), 2)

        tol_reports: dict[str, Any] = {}
        for eps in eps_tols:
            certs, actuals, opened, recs_read, tiers, valid_ok, tol_ok = [], [], [], [], [], [], []
            for bi in range(b):
                index = vis67.Adaptive3TierVisualMemory.build_index(
                    k_v7=k_all[bi],
                    v=v_all[bi],
                    tile_ids=tile_ids,
                    use_first_order=use_fo,
                    low_rank=lr_val,
                    m_bound=m_bound,
                )
                for qi in range(n_q):
                    q_res = vis67.Adaptive3TierVisualMemory.query(
                        index,
                        q=q_all[bi, qi],
                        tau=float(tau),
                        u=float(u),
                        m_bound=m_bound,
                        eps_tol=float(eps),
                        allow_tier0=True,
                        moment_mode=moment_mode,
                    )
                    y_exact = vis67.Adaptive3TierVisualMemory.dense_oracle(
                        index, q=q_all[bi, qi], tau=float(tau), u=float(u)
                    )
                    out_d = q_res["output"].double()
                    ref_d = y_exact.double()
                    out_fin = bool(torch.isfinite(out_d).all().item())
                    ref_fin = bool(torch.isfinite(ref_d).all().item())
                    act_l2 = (
                        float(vis67.Adaptive3TierVisualMemory._safe_vec_norm_f64(out_d - ref_d).item())
                        if (out_fin and ref_fin)
                        else float("nan")
                    )
                    cert_l2 = float(q_res["cert_l2"])
                    certs.append(cert_l2)
                    actuals.append(act_l2)
                    opened.append(int(q_res["n_tiles_opened"]))
                    recs_read.append(int(q_res["n_records_read"]))
                    tiers.append(int(q_res["tier"]))
                    valid_ok.append(
                        bool(out_fin and ref_fin and math.isfinite(act_l2) and math.isfinite(cert_l2) and (act_l2 <= cert_l2))
                    )
                    tol_ok.append(
                        bool(out_fin and ref_fin and math.isfinite(act_l2) and (act_l2 <= float(eps)))
                    )

            nq_tot = max(1, len(certs))
            mean_recs = sum(recs_read) / float(nq_tot)
            max_act = float("nan") if any(math.isnan(x) for x in actuals) else max(actuals, default=0.0)
            # Effective retrieval work: Tier 0 = 1 root, Tier 1 = n_tiles summaries, Tier 2 = n_tiles + opened fine recs
            work_units = [
                1.0 if t == 0 else float(n_tiles + rr)
                for t, rr in zip(tiers, recs_read)
            ]
            flop_savings_pct = round(100.0 * (1.0 - (sum(work_units) / float(nq_tot)) / float(max(1, p_cnt))), 2)
            tol_reports[f"eps_{eps}"] = {
                "n_queries": len(certs),
                "cert_valid_rate": round(sum(valid_ok) / float(nq_tot), 6),
                "tol_satisfied_rate": round(sum(tol_ok) / float(nq_tot), 6),
                "tier_exit_pct": {
                    f"tier{t}": round(100.0 * tiers.count(t) / float(nq_tot), 2) for t in (0, 1, 2)
                },
                "mean_tiles_opened": round(sum(opened) / float(nq_tot), 3),
                "mean_records_read": round(mean_recs, 2),
                "pct_fine_records_skipped": round(100.0 * (1.0 - mean_recs / float(max(1, p_cnt))), 2),
                "approx_retrieval_flop_savings_pct": flop_savings_pct,
                "mean_cert_l2": round(sum(certs) / float(nq_tot), 6),
                "mean_actual_l2": round(sum(actuals) / float(nq_tot), 6),
                "max_actual_l2": round(max_act, 6) if math.isfinite(max_act) else max_act,
            }
        mode_reports[label] = {
            "summary_scalars_per_page": summary_scalars,
            "raw_page_kv_scalars": round(raw_page_scalars, 2),
            "storage_savings_vs_raw_pct": byte_savings_pct,
            "tolerances": tol_reports,
        }

    return {
        "n_images": int(b),
        "n_patches": int(p_cnt),
        "n_tiles": int(n_tiles),
        "d_mem": int(d_f),
        "tau": float(tau),
        "u": float(u),
        "modes": mode_reports,
    }


def run_track_a_vision(
    *,
    dataset: str,
    data_root: str | Path,
    image_size: int,
    patch_size: int,
    batch_size: int,
    train_steps: int,
    eval_max_batches: int | None,
    lr: float,
    weight_decay: float,
    vis_dim: int,
    vis_depth: int,
    vis_heads: int,
    rail_dim: int,
    n_summary: int,
    download: bool,
    resolutions: tuple[int, ...],
    measure_max_res: int | None,
    seed: int,
    use_amp: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Execute complete Track A: official dataset head-to-head + O(P) scaling sweep + trained-model 3-tier audit."""
    n_steps = _require_strict_int(train_steps, "train_steps")
    if n_steps <= 0:
        raise ValueError(f"Track A requires train_steps > 0, got {n_steps}")
    train_ds, val_ds, ds_prov = load_vision_dataset(
        dataset, data_root, image_size=image_size, download=download, seed=seed
    )
    num_classes = int(ds_prov["num_classes"])

    def _make_train_loader() -> DataLoader:
        g_dl = torch.Generator()
        g_dl.manual_seed(seed)
        if isinstance(train_ds, _SeededAugmentDataset):
            arm_ds: Dataset = _SeededAugmentDataset(train_ds._base_ds, train_ds._transform, seed=seed, epoch=0)
        else:
            arm_ds = train_ds
        return DataLoader(arm_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g_dl)

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    max_grid = max(64, max(resolutions) // patch_size)

    def _make_chord() -> ChordVisionClassifierV67:
        return ChordVisionClassifierV67(
            num_classes=num_classes,
            patch_size=patch_size,
            max_grid=max_grid,
            vis_dim=vis_dim,
            vis_depth=vis_depth,
            vis_heads=vis_heads,
            rail_dim=rail_dim,
            fine_dim=vis_dim,
            n_summary=n_summary,
            use_cuda_scan=(device.type == "cuda"),
        )

    proto_chord = _make_chord()
    proto_vit = build_matched_vit_for_chord(proto_chord)
    vit_kwargs = dict(
        num_classes=num_classes,
        patch_size=patch_size,
        max_grid=max_grid,
        dim=proto_vit.dim,
        depth=proto_vit.depth,
        n_heads=proto_vit.n_heads,
        mlp_ratio=proto_vit.mlp_ratio,
    )
    del proto_chord, proto_vit

    def _make_vit() -> DenseViTClassifier:
        return DenseViTClassifier(**vit_kwargs)

    chord_arm, chord_trained_sd = _train_single_vision_arm(
        "ChordVisionV67_ATG_O6",
        _make_chord,
        "chord_atg_o6",
        _make_train_loader(),
        val_loader,
        device,
        train_steps=n_steps,
        lr=lr,
        weight_decay=weight_decay,
        use_amp=use_amp,
        eval_max_batches=eval_max_batches,
        seed=seed,
        return_cpu_state_dict=True,
    )
    vit_arm = _train_single_vision_arm(
        "DenseViT_AdamW",
        _make_vit,
        "adamw",
        _make_train_loader(),
        val_loader,
        device,
        train_steps=n_steps,
        lr=lr,
        weight_decay=weight_decay,
        use_amp=use_amp,
        eval_max_batches=eval_max_batches,
        seed=seed,
    )

    scaling = run_highres_scaling_sweep(
        _make_chord,
        _make_vit,
        device,
        resolutions=resolutions,
        measure_max_res=measure_max_res,
        batch_size=1,
        use_amp=use_amp,
    )

    # Real-image 3-Tier Adaptive Visual Memory audit on the ACTUAL TRAINED Chord classifier (closes B10!)
    val_imgs, _ = next(iter(val_loader))
    val_imgs = val_imgs[: min(4, val_imgs.size(0))].to(device)
    chord_audit_mod = _make_chord()
    chord_audit_mod.load_state_dict(chord_trained_sd, strict=True)
    chord_audit_mod = chord_audit_mod.to(device).eval()
    tier3_audit = audit_3tier_visual_memory_on_images(chord_audit_mod, val_imgs)
    tier3_audit["model_provenance"] = {
        "source": "trained_chord_arm_state_dict",
        "arm": chord_arm["arm"],
        "committed_steps": int(chord_arm["committed_steps"]),
        "weight_sha256": str(chord_arm["trained_weight_sha256"]),
    }
    del chord_audit_mod, chord_trained_sd, val_imgs
    _reset_peak_mem(device)

    return {
        "track": "A_pure_vision",
        "device": str(device),
        "dataset_provenance": ds_prov,
        "head_to_head": {
            "chord_v67_o6": chord_arm,
            "dense_vit_adamw": vit_arm,
            "optimizer_state_savings_pct": round(
                100.0 * (1.0 - chord_arm["optimizer_persistent_bytes"] / float(max(1, vit_arm["optimizer_persistent_bytes"]))),
                2,
            ),
        },
        "highres_scaling_sweep": scaling,
        "adaptive_3tier_real_image_audit": tier3_audit,
    }


# =============================================================================
# 2. Track B — Official Upstream `lmms-eval` Adapter (`@register_model("chord_v67_mm")`)
# =============================================================================

class _ByteFallbackTokenizer:
    """Deterministic byte-level tokenizer (`valid IDs = 0..258`) strictly for smoke/contract verification (closes B6)."""

    def __init__(self, vocab_size: int = 260):
        vs = _require_strict_int(vocab_size, "vocab_size")
        if vs < 260:
            raise ValueError(f"Byte tokenizer requires vocab_size >= 260, got {vs}")
        self.vocab_size = vs
        self.bos_token_id = 256
        self.eos_token_id = 257
        self.pad_token_id = 258
        self.name_or_path = "byte_fallback"
        # Actual mapped tokenizer IDs (0..255 raw UTF-8 bytes + 256 BOS + 257 EOS + 258 PAD),
        # tracked independently of `model.vocab` so unmapped IDs (>= 259) are NEVER silently dropped!
        self._special_token_ids: frozenset[int] = frozenset({self.bos_token_id, self.eos_token_id, self.pad_token_id})
        self._valid_token_ids: frozenset[int] = frozenset(range(259))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        byte_vals: list[int] = []
        for raw_i in ids:
            ii = _require_strict_int(raw_i, "token_id")
            if ii not in self._valid_token_ids:
                raise ValueError(
                    f"Unmapped token ID {ii} cannot be decoded by _ByteFallbackTokenizer (valid mapped IDs: 0..258)"
                )
            if ii in self._special_token_ids:
                if skip_special_tokens:
                    continue
                raise ValueError(f"Special token ID {ii} cannot be byte-decoded with skip_special_tokens=False")
            byte_vals.append(ii)
        return bytes(byte_vals).decode("utf-8", errors="replace")


def _build_tokenizer_valid_id_set(tok: Any) -> frozenset[int]:
    """Compute the exact set of valid mapped token IDs independently of `model.vocab` (closes B6)."""
    if isinstance(tok, _ByteFallbackTokenizer):
        return tok._valid_token_ids
    valid: set[int] = set()
    if hasattr(tok, "get_vocab") and callable(tok.get_vocab):
        vocab_map = tok.get_vocab()
        if isinstance(vocab_map, dict):
            valid.update(int(v) for v in vocab_map.values())
    added = getattr(tok, "added_tokens_decoder", None)
    if isinstance(added, dict):
        valid.update(int(k) for k in added.keys())
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        sv = getattr(tok, attr, None)
        if sv is not None:
            valid.add(int(sv))
    if not valid and hasattr(tok, "__len__"):
        valid.update(range(int(len(tok))))
    if not valid:
        raise ValueError(f"Unable to determine valid token ID set for tokenizer {type(tok).__name__}")
    return frozenset(valid)


def _load_tokenizer(tokenizer_name: str, *, model_vocab: int):
    """Load an official HuggingFace tokenizer (or explicit `byte` fallback for unit tests)."""
    tok_spec = str(tokenizer_name).strip()
    if tok_spec == "byte":
        return _ByteFallbackTokenizer(vocab_size=model_vocab), "byte_fallback"
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            f"Loading tokenizer {tok_spec!r} requires `transformers`. Install with `--with transformers`."
        ) from exc
    tok = AutoTokenizer.from_pretrained(tok_spec)
    if tok.bos_token_id is None:
        tok.bos_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    if tok.eos_token_id is None:
        tok.eos_token_id = tok.bos_token_id
    valid_ids = _build_tokenizer_valid_id_set(tok)
    max_tid = max(valid_ids)
    eff_vocab = max(int(len(tok)), max_tid + 1)
    if eff_vocab > int(model_vocab):
        raise ValueError(
            f"Tokenizer {tok_spec!r} vocab size ({eff_vocab}) exceeds ChordV67 model.vocab ({model_vocab})"
        )
    return tok, tok_spec


def preprocess_pil_images(
    visuals: list[Any],
    image_size: int,
    patch_size: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Convert PIL images (RGB/RGBA/L/etc.) to normalized `[1, 3, H, W]` FP32 tensors."""
    Image = _require_pil()
    sz = int(image_size)
    if sz <= 0 or (sz % int(patch_size) != 0):
        raise ValueError(f"image_size={sz} must be positive and divisible by patch_size={patch_size}")
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    out: list[torch.Tensor] = []
    for item in visuals:
        if item is None:
            continue
        if isinstance(item, torch.Tensor):
            t = item.detach().float()
            if t.ndim == 3:
                t = t.unsqueeze(0)
            if t.ndim != 4 or t.size(0) != 1 or t.size(1) != 3:
                raise ValueError(f"Visual tensor must have shape [1, 3, H, W], got {tuple(t.shape)}")
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError("Visual tensor contains nonfinite values (NaN/Inf)")
            if t.size(2) != sz or t.size(3) != sz:
                t = F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=False)
            out.append(t.to(device))
            continue
        if isinstance(item, (str, Path)):
            img = Image.open(item).convert("RGB")
        elif hasattr(item, "convert"):
            img = item.convert("RGB")
        else:
            raise TypeError(f"Unsupported visual object type for ChordV67LMMS: {type(item).__name__}")
        resample = getattr(Image, "Resampling", Image).BILINEAR
        if img.size != (sz, sz):
            img = img.resize((sz, sz), resample=resample)
        raw = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).view(sz, sz, 3)
        t = raw.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        t = (t - mean) / std
        out.append(t.to(device))
    return out


def _flatten_visuals(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        flat: list[Any] = []
        for elem in raw:
            flat.extend(_flatten_visuals(elem))
        return flat
    return [raw]


def _prepare_chord_multimodal_state(
    model: m67.ChordV67,
    visual_tensors: list[torch.Tensor],
    text_ids: torch.Tensor,  # [1, L_txt] int64
):
    """Build an authenticated `ChordV66State` from 0, 1, or multiple images + text token IDs."""
    if not visual_tensors:
        return model.states(text_ids), 0
    if len(visual_tensors) == 1:
        x0, meta = model.prepare_text_and_image(None, visual_tensors[0], text_ids)
        return model.states_from_prepared(x0, meta), int(model.vision_stem.n_summary)

    # Multi-image path: each image forms its own completed bidirectional event (ev = 0 .. K-1)
    if model.vision_stem is None:
        raise RuntimeError("enable_vision=False; cannot encode images")
    device = text_ids.device
    parts_x, parts_id, parts_lex, parts_mod, parts_ev, parts_sp = [], [], [], [], [], []
    fine_feats_l, fine_pos_l, fine_doc_l, fine_ev_l, fine_mod_l, fine_val_l = [], [], [], [], [], []
    cur_ev = 0
    total_s = 0
    for img_t in visual_tensors:
        sums, fine, pos_yx = model.vision_stem(img_t)
        s_len = int(sums.size(1))
        p_len = int(fine.size(1))
        total_s += s_len
        parts_x.append(sums)
        parts_id.append(torch.zeros((1, s_len), dtype=torch.int64, device=device))
        parts_lex.append(torch.zeros((1, s_len), dtype=torch.bool, device=device))
        parts_mod.append(torch.full((1, s_len), v66.MODALITY_IMAGE, dtype=torch.int64, device=device))
        parts_ev.append(torch.full((1, s_len), cur_ev, dtype=torch.int64, device=device))
        parts_sp.append(torch.full((1, s_len), cur_ev, dtype=torch.int64, device=device))
        fine_feats_l.append(fine)
        fine_pos_l.append(pos_yx)
        fine_doc_l.append(torch.zeros((1, p_len), dtype=torch.int64, device=device))
        fine_ev_l.append(torch.full((1, p_len), cur_ev, dtype=torch.int64, device=device))
        fine_mod_l.append(torch.full((1, p_len), v66.MODALITY_IMAGE, dtype=torch.int64, device=device))
        fine_val_l.append(torch.ones((1, p_len), dtype=torch.bool, device=device))
        cur_ev += 1

    n_txt = int(text_ids.size(1))
    if n_txt > 0:
        parts_x.append(model.emb(text_ids))
        parts_id.append(text_ids.to(torch.int64))
        parts_lex.append(torch.ones((1, n_txt), dtype=torch.bool, device=device))
        parts_mod.append(torch.full((1, n_txt), v66.MODALITY_TEXT, dtype=torch.int64, device=device))
        ev_txt = torch.arange(cur_ev, cur_ev + n_txt, dtype=torch.int64, device=device).unsqueeze(0)
        parts_ev.append(ev_txt)
        parts_sp.append(ev_txt)

    x0 = torch.cat(parts_x, dim=1)
    lex_id = torch.cat(parts_id, dim=1)
    is_lex = torch.cat(parts_lex, dim=1)
    mod_t = torch.cat(parts_mod, dim=1)
    ev_t = torch.cat(parts_ev, dim=1)
    sp_t = torch.cat(parts_sp, dim=1)
    doc_t = torch.zeros_like(lex_id)

    ff = torch.cat(fine_feats_l, dim=1)
    fp = torch.cat(fine_pos_l, dim=1)
    fd = torch.cat(fine_doc_l, dim=1)
    fe = torch.cat(fine_ev_l, dim=1)
    fm_mod = torch.cat(fine_mod_l, dim=1)
    fv = torch.cat(fine_val_l, dim=1)
    fine_mem = v66.FineEvidenceMemory.from_trusted_external(
        feats=ff,
        doc_id=fd,
        event_id=fe,
        modality=fm_mod,
        valid=fv,
        pos_yx=fp,
    )
    route = (
        v66.typed_suffix_backoff_plan(
            lex_id, is_lex, doc_t, max_order=model.suffix_orders, validate_ids=False
        )
        if model.pointer
        else None
    )
    meta = v66.MultimodalBatchMeta(
        lexical_id=lex_id,
        is_lex=is_lex,
        modality=mod_t,
        doc_id=doc_t,
        event_id=ev_t,
        span_id=sp_t,
        route=route,
        fine_mem=fine_mem,
    )
    return model.states_from_prepared(x0, meta), total_s


def _truncate_at_until(text: str, until: list[str] | str | None) -> str:
    if not until:
        return text
    stops = [until] if isinstance(until, str) else [str(s) for s in until if s]
    cut = len(text)
    for stop in stops:
        idx = text.find(stop)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut]


def _detect_model_semantic_proj_mode(model: m67.ChordV67) -> str:
    """Strictly inspect ALL 7 `semantic_head` projections + `fine_pos_proj` + tensors + metadata (closes B11 & R2-3)."""
    sh = getattr(model, "semantic_head", None)
    if sh is None:
        return "none"
    d_rail = _require_strict_int(getattr(sh, "rail_dim", None), "semantic_head.rail_dim")
    d_fine = _require_strict_int(getattr(sh, "fine_dim", None), "semantic_head.fine_dim")
    k_reads = _require_strict_int(getattr(sh, "k_reads", None), "semantic_head.k_reads")
    d_mem = _require_strict_int(getattr(sh, "d_mem", None), "semantic_head.d_mem")
    if d_rail <= 0 or d_fine <= 0 or k_reads <= 0 or d_mem <= 0:
        raise ValueError(
            f"Invalid semantic_head dims: rail_dim={d_rail}, fine_dim={d_fine}, k_reads={k_reads}, d_mem={d_mem}"
        )
    kd = k_reads * d_mem
    d_fus_in = d_rail + kd
    d_fus_hid = max(d_rail, kd)

    # Verify bias-free dense `fine_pos_proj` including actual Parameter tensor shape
    fpp = getattr(sh, "fine_pos_proj", None)
    if (
        not isinstance(fpp, nn.Linear)
        or _require_strict_int(getattr(fpp, "in_features", None), "fine_pos_proj.in_features") != 2
        or _require_strict_int(getattr(fpp, "out_features", None), "fine_pos_proj.out_features") != kd
        or not isinstance(getattr(fpp, "weight", None), nn.Parameter)
        or tuple(fpp.weight.shape) != (kd, 2)
        or fpp.bias is not None
        or fpp._parameters.get("bias") is not None
        or {k for k, p in fpp._parameters.items() if p is not None} != {"weight"}
    ):
        raise ValueError(
            f"Invalid semantic_head.fine_pos_proj: expected bias-free nn.Linear(2, {kd}) with weight shape ({kd}, 2)"
        )

    proj_specs = (
        ("wq", getattr(sh, "wq", None), d_rail, kd, False),
        ("wk_rail", getattr(sh, "wk_rail", None), d_rail, kd, False),
        ("wv_rail", getattr(sh, "wv_rail", None), d_rail, kd, False),
        ("wk_fine", getattr(sh, "wk_fine", None), d_fine, kd, False),
        ("wv_fine", getattr(sh, "wv_fine", None), d_fine, kd, False),
        ("fusion_in", getattr(sh, "fusion_in", None), d_fus_in, d_fus_hid, True),
        ("fusion_out", getattr(sh, "fusion_out", None), d_fus_hid, d_rail, False),
    )
    detected_modes: set[str] = set()
    for name, mod, exp_in, exp_out, expect_bias in proj_specs:
        if isinstance(mod, nn.Linear):
            if (
                _require_strict_int(getattr(mod, "in_features", None), f"{name}.in_features") != exp_in
                or _require_strict_int(getattr(mod, "out_features", None), f"{name}.out_features") != exp_out
            ):
                raise ValueError(
                    f"semantic_head.{name} shape mismatch: expected ({exp_in}->{exp_out}), "
                    f"got ({mod.in_features}->{mod.out_features})"
                )
            if not isinstance(getattr(mod, "weight", None), nn.Parameter) or tuple(mod.weight.shape) != (exp_out, exp_in):
                raise ValueError(
                    f"semantic_head.{name}.weight shape mismatch: expected ({exp_out}, {exp_in})"
                )
            if expect_bias:
                if not isinstance(getattr(mod, "bias", None), nn.Parameter) or tuple(mod.bias.shape) != (exp_out,):
                    raise ValueError(f"semantic_head.{name} is missing valid bias parameter of shape ({exp_out},)")
                exp_pnames = {"weight", "bias"}
            else:
                if mod.bias is not None or mod._parameters.get("bias") is not None:
                    raise ValueError(f"semantic_head.{name} must be bias-free, found unexpected bias parameter")
                exp_pnames = {"weight"}
            actual_pnames = {k for k, p in mod._parameters.items() if p is not None}
            if actual_pnames != exp_pnames:
                raise ValueError(
                    f"semantic_head.{name} parameter inventory mismatch: expected {sorted(exp_pnames)}, got {sorted(actual_pnames)}"
                )
            detected_modes.add("dense")
        else:
            if expect_bias:
                if not isinstance(mod, m67._BiasedClosMonarchLinear):
                    raise ValueError(
                        f"semantic_head.{name} expected _BiasedClosMonarchLinear or nn.Linear, got {type(mod).__name__}"
                    )
                if (
                    _require_strict_int(getattr(mod, "in_features", None), f"{name}.in_features") != exp_in
                    or _require_strict_int(getattr(mod, "out_features", None), f"{name}.out_features") != exp_out
                ):
                    raise ValueError(
                        f"semantic_head.{name} biased Clos wrapper dims mismatch: expected ({exp_in}->{exp_out})"
                    )
                if not isinstance(getattr(mod, "bias", None), nn.Parameter) or tuple(mod.bias.shape) != (exp_out,):
                    raise ValueError(f"semantic_head.{name} missing valid bias parameter of shape ({exp_out},)")
                if {k for k, p in mod._parameters.items() if p is not None} != {"bias"}:
                    raise ValueError(f"semantic_head.{name} wrapper has unexpected extra parameters")
                core = getattr(mod, "proj", None)
            else:
                core = mod
            if not isinstance(core, v62.ClosMonarchLinear):
                raise ValueError(
                    f"semantic_head.{name} unsupported projection type {type(mod).__name__}"
                )
            if (
                _require_strict_int(getattr(core, "in_features", None), f"{name}.in_features") != exp_in
                or _require_strict_int(getattr(core, "out_features", None), f"{name}.out_features") != exp_out
            ):
                raise ValueError(
                    f"semantic_head.{name} Clos-3 dims mismatch: expected ({exp_in}->{exp_out}), "
                    f"got ({core.in_features}->{core.out_features})"
                )
            if _require_strict_int(getattr(core, "factors", None), f"{name}.factors") != 3:
                raise ValueError(
                    f"semantic_head.{name} must have strict integer factors == 3, got {getattr(core, 'factors', None)!r}"
                )
            if getattr(core, "bias", None) is not None or core._parameters.get("bias") is not None:
                raise ValueError(f"semantic_head.{name} Clos-3 core must be bias-free")
            if {k for k, p in core._parameters.items() if p is not None} != {"b1", "b2", "b3"}:
                raise ValueError(f"semantic_head.{name} Clos-3 core parameter inventory mismatch")
            d_small, d_big = sorted((exp_in, exp_out))
            if d_small <= 0 or (d_big % d_small) != 0:
                raise ValueError(f"semantic_head.{name} non-integral Clos-3 aspect ratio ({exp_in}->{exp_out})")
            a, b = v62._factor_pair(d_small)
            m_blk = d_big // d_small
            if (
                _require_strict_int(getattr(core, "a", None), f"{name}.a") != a
                or _require_strict_int(getattr(core, "b", None), f"{name}.b") != b
                or _require_strict_int(getattr(core, "m", None), f"{name}.m") != m_blk
            ):
                raise ValueError(
                    f"semantic_head.{name} Clos-3 (a, b, m) mismatch: expected ({a}, {b}, {m_blk}), "
                    f"got ({getattr(core, 'a', None)!r}, {getattr(core, 'b', None)!r}, {getattr(core, 'm', None)!r})"
                )
            if (
                not isinstance(getattr(core, "b1", None), nn.Parameter)
                or not isinstance(getattr(core, "b2", None), nn.Parameter)
                or not isinstance(getattr(core, "b3", None), nn.Parameter)
                or tuple(core.b1.shape) != (m_blk, b, a, a)
                or tuple(core.b2.shape) != (m_blk, a, b, b)
                or tuple(core.b3.shape) != (m_blk, b, a, a)
            ):
                raise ValueError(
                    f"semantic_head.{name} Clos-3 leg shape mismatch: "
                    f"b1={tuple(core.b1.shape)}, b2={tuple(core.b2.shape)}, b3={tuple(core.b3.shape)}"
                )
            detected_modes.add("clos3")

    if len(detected_modes) != 1:
        raise ValueError(f"Mixed semantic_head projection architectures detected: {sorted(detected_modes)}")
    mode = next(iter(detected_modes))
    attr_mode = getattr(sh, "semantic_proj_mode", None)
    if attr_mode is not None and (not isinstance(attr_mode, str) or attr_mode != mode):
        raise ValueError(
            f"semantic_head.semantic_proj_mode metadata ({attr_mode!r}) disagrees with instantiated modules ({mode!r})"
        )
    model_attr_mode = getattr(model, "semantic_proj_mode", None)
    if model_attr_mode is not None and (not isinstance(model_attr_mode, str) or model_attr_mode != mode):
        raise ValueError(
            f"model.semantic_proj_mode metadata ({model_attr_mode!r}) disagrees with instantiated modules ({mode!r})"
        )
    return mode


def _validate_loaded_lmms_model(
    model: m67.ChordV67,
    cfg: dict[str, Any],
    *,
    requested_semantic_mode: str | None,
    requested_semantic_proj_mode: str | None,
) -> tuple[str, str]:
    """Validate effective `semantic_mode`, enabled vision/semantic heads, runtime dims, and all 7 projections (closes B11 & R2-3)."""
    eff_sem_mode = getattr(model, "semantic_mode", cfg.get("semantic_mode", "dense"))
    if not isinstance(eff_sem_mode, str) or eff_sem_mode not in ("dense", "paged"):
        raise ValueError(f"Invalid effective semantic_mode={eff_sem_mode!r}; expected 'dense' or 'paged'")
    if "semantic_mode" in cfg:
        if not isinstance(cfg["semantic_mode"], str) or cfg["semantic_mode"] != eff_sem_mode:
            raise ValueError(
                f"Config semantic_mode={cfg['semantic_mode']!r} disagrees with instantiated model.semantic_mode={eff_sem_mode!r}"
            )
    if requested_semantic_mode is not None and eff_sem_mode != requested_semantic_mode:
        raise ValueError(
            f"Requested semantic_mode={requested_semantic_mode!r} does not match effective model semantic_mode={eff_sem_mode!r}"
        )

    # Track B multimodal evaluation strictly requires BOTH vision_stem and semantic_head enabled
    vs = getattr(model, "vision_stem", None)
    sh = getattr(model, "semantic_head", None)
    if vs is None:
        raise ValueError("Track B ChordV67LMMS requires `enable_vision=True` (vision_stem is disabled)")
    if sh is None:
        raise ValueError("Track B ChordV67LMMS requires `enable_semantic_head=True` (semantic_head is disabled)")

    actual_proj_mode = _detect_model_semantic_proj_mode(model)
    if "semantic_proj_mode" in cfg:
        cfg_pm = cfg["semantic_proj_mode"]
        if not isinstance(cfg_pm, str) or cfg_pm not in ("dense", "clos3"):
            raise ValueError(f"Invalid saved semantic_proj_mode={cfg_pm!r}; expected 'dense' or 'clos3'")
        if cfg_pm != actual_proj_mode:
            raise ValueError(
                f"Saved model_config semantic_proj_mode={cfg_pm!r} disagrees with instantiated modules ({actual_proj_mode!r})"
            )
    if requested_semantic_proj_mode is not None and actual_proj_mode != requested_semantic_proj_mode:
        raise ValueError(
            f"Requested semantic_proj_mode={requested_semantic_proj_mode!r} does not match model "
            f"projection architecture {actual_proj_mode!r}"
        )

    # Reconcile ALL runtime backbone, vision_stem, and semantic_head dims & paging bounds with strict ints (closes R2-3, R3-1 & R3-2!)
    vs_rail_dim = _require_strict_int(getattr(vs, "rail_dim", None), "vision_stem.rail_dim")
    vs_fine_dim = _require_strict_int(getattr(vs, "fine_dim", None), "vision_stem.fine_dim")
    vs_vis_dim = _require_strict_int(getattr(vs, "vis_dim", None), "vision_stem.vis_dim")
    vs_patch_size = _require_strict_int(getattr(vs, "patch_size", None), "vision_stem.patch_size")
    vs_n_summary = _require_strict_int(getattr(vs, "n_summary", None), "vision_stem.n_summary")
    sh_rail_dim = _require_strict_int(getattr(sh, "rail_dim", None), "semantic_head.rail_dim")
    sh_fine_dim = _require_strict_int(getattr(sh, "fine_dim", None), "semantic_head.fine_dim")
    sh_k_reads = _require_strict_int(getattr(sh, "k_reads", None), "semantic_head.k_reads")
    sh_d_mem = _require_strict_int(getattr(sh, "d_mem", None), "semantic_head.d_mem")
    sh_page_size = _require_strict_int(getattr(sh, "page_size", None), "semantic_head.page_size")
    sh_open_pages = _require_strict_int(getattr(sh, "open_pages", None), "semantic_head.open_pages")
    m_dim = _require_strict_int(getattr(model, "dim", None), "model.dim")
    m_vocab = _require_strict_int(getattr(model, "vocab", None), "model.vocab")
    m_depth = _require_strict_int(getattr(model, "depth", None), "model.depth")
    emb_n = _require_strict_int(getattr(model.emb, "num_embeddings", None), "model.emb.num_embeddings")
    emb_d = _require_strict_int(getattr(model.emb, "embedding_dim", None), "model.emb.embedding_dim")
    head_out = _require_strict_int(getattr(model.head, "out_features", None), "model.head.out_features")
    head_in = _require_strict_int(getattr(model.head, "in_features", None), "model.head.in_features")

    # Paging & structural range validation (R3-1: page_size >= 1, open_pages >= 0, preserving open_pages == 0!)
    if sh_page_size < 1:
        raise ValueError(f"semantic_head.page_size must be >= 1, got {sh_page_size}")
    if sh_open_pages < 0:
        raise ValueError(f"semantic_head.open_pages must be >= 0, got {sh_open_pages}")
    if vs_patch_size < 1 or vs_n_summary < 1 or vs_vis_dim < 1 or m_dim < 1 or m_vocab < 1 or m_depth < 1:
        raise ValueError(
            f"Invalid nonpositive runtime dims: dim={m_dim}, vocab={m_vocab}, depth={m_depth}, "
            f"vis_dim={vs_vis_dim}, patch_size={vs_patch_size}, n_summary={vs_n_summary}"
        )

    # Cross-submodule runtime consistency (R3-2)
    if not (vs_rail_dim == sh_rail_dim == m_dim == emb_d == head_in):
        raise ValueError(
            f"Rail/model dim mismatch: vs.rail_dim={vs_rail_dim}, sh.rail_dim={sh_rail_dim}, "
            f"model.dim={m_dim}, emb.embedding_dim={emb_d}, head.in_features={head_in}"
        )
    if not (vs_vis_dim == vs_fine_dim == sh_fine_dim):
        raise ValueError(
            f"Vision fine dim mismatch: vs.vis_dim={vs_vis_dim}, vs.fine_dim={vs_fine_dim}, sh.fine_dim={sh_fine_dim}"
        )
    if not (
        m_vocab == emb_n == head_out
        and tuple(model.emb.weight.shape) == (m_vocab, m_dim)
        and tuple(model.head.weight.shape) == (m_vocab, m_dim)
    ):
        raise ValueError(
            f"Vocab/head width mismatch: model.vocab={m_vocab}, emb.num_embeddings={emb_n}, "
            f"head.out_features={head_out}, emb.weight={tuple(model.emb.weight.shape)}, head.weight={tuple(model.head.weight.shape)}"
        )
    if m_depth != len(model.blocks):
        raise ValueError(f"model.depth={m_depth} disagrees with len(model.blocks)={len(model.blocks)}")
    # Reconcile vision_stem.n_summary & patch_size against live tensors unconditionally (closes R4-1!)
    sq = getattr(vs, "summary_queries", None)
    if not isinstance(sq, nn.Parameter) or tuple(sq.shape) != (1, vs_n_summary, vs_vis_dim):
        raise ValueError(
            f"vision_stem.summary_queries shape mismatch: expected (1, {vs_n_summary}, {vs_vis_dim}), "
            f"got {tuple(sq.shape) if isinstance(sq, torch.Tensor) else type(sq).__name__}"
        )
    pe = getattr(vs, "patch_embed", None)
    if (
        not isinstance(pe, nn.Conv2d)
        or not isinstance(getattr(pe, "weight", None), nn.Parameter)
        or tuple(pe.kernel_size) != (vs_patch_size, vs_patch_size)
        or tuple(pe.stride) != (vs_patch_size, vs_patch_size)
        or _require_strict_int(getattr(pe, "out_channels", None), "vision_stem.patch_embed.out_channels") != vs_vis_dim
        or int(pe.weight.shape[0]) != vs_vis_dim
        or tuple(pe.weight.shape[-2:]) != (vs_patch_size, vs_patch_size)
    ):
        raise ValueError(
            f"vision_stem.patch_embed mismatch with patch_size={vs_patch_size}, vis_dim={vs_vis_dim}"
        )

    # Config vs runtime reconciliation
    if "dim" in cfg:
        cfg_dim = _require_strict_int(cfg["dim"], "model_config.dim")
        if m_dim != cfg_dim:
            raise ValueError(f"Config dim={cfg_dim} disagrees with runtime model.dim={m_dim}")
    if "vis_dim" in cfg:
        cfg_vdim = _require_strict_int(cfg["vis_dim"], "model_config.vis_dim")
        if vs_vis_dim != cfg_vdim:
            raise ValueError(f"Config vis_dim={cfg_vdim} disagrees with runtime vision_stem.vis_dim={vs_vis_dim}")
    if "semantic_k_reads" in cfg:
        cfg_kr = _require_strict_int(cfg["semantic_k_reads"], "model_config.semantic_k_reads")
        if sh_k_reads != cfg_kr:
            raise ValueError(f"Config semantic_k_reads={cfg_kr} disagrees with runtime semantic_head.k_reads={sh_k_reads}")
    if "semantic_d_mem" in cfg:
        cfg_dm = _require_strict_int(cfg["semantic_d_mem"], "model_config.semantic_d_mem")
        if sh_d_mem != cfg_dm:
            raise ValueError(f"Config semantic_d_mem={cfg_dm} disagrees with runtime semantic_head.d_mem={sh_d_mem}")
    if "semantic_page_size" in cfg:
        cfg_ps = _require_strict_int(cfg["semantic_page_size"], "model_config.semantic_page_size")
        if cfg_ps < 1 or sh_page_size != cfg_ps:
            raise ValueError(f"Config semantic_page_size={cfg_ps} invalid or disagrees with runtime semantic_head.page_size={sh_page_size}")
    if "semantic_open_pages" in cfg:
        cfg_op = _require_strict_int(cfg["semantic_open_pages"], "model_config.semantic_open_pages")
        if cfg_op < 0 or sh_open_pages != cfg_op:
            raise ValueError(f"Config semantic_open_pages={cfg_op} invalid or disagrees with runtime semantic_head.open_pages={sh_open_pages}")
    if "vocab" in cfg:
        cfg_voc = _require_strict_int(cfg["vocab"], "model_config.vocab")
        if m_vocab != cfg_voc:
            raise ValueError(f"Config vocab={cfg_voc} disagrees with runtime model.vocab={m_vocab}")
    if "depth" in cfg:
        cfg_dep = _require_strict_int(cfg["depth"], "model_config.depth")
        if m_depth != cfg_dep:
            raise ValueError(f"Config depth={cfg_dep} disagrees with runtime model.depth={m_depth}")
    if "n_summary_tokens" in cfg:
        cfg_ns = _require_strict_int(cfg["n_summary_tokens"], "model_config.n_summary_tokens")
        if vs_n_summary != cfg_ns:
            raise ValueError(f"Config n_summary_tokens={cfg_ns} disagrees with runtime vision_stem.n_summary={vs_n_summary}")
    if "patch_size" in cfg:
        cfg_psz = _require_strict_int(cfg["patch_size"], "model_config.patch_size")
        if vs_patch_size != cfg_psz:
            raise ValueError(f"Config patch_size={cfg_psz} disagrees with runtime vision_stem.patch_size={vs_patch_size}")
    return eff_sem_mode, actual_proj_mode


def _load_chord_v67_for_lmms(
    *,
    preset: str,
    checkpoint: str | None,
    vocab_size: int | None,
    device: torch.device,
    use_cuda_scan: bool,
    semantic_mode: str | None = None,
    semantic_proj_mode: str | None = None,
    allow_random_init: bool = False,
) -> tuple[m67.ChordV67, dict[str, Any]]:
    """Build or restore a `ChordV67` model for Track B `lmms-eval` evaluation (closes B7 & B11!)."""
    allow_rand = _parse_strict_bool(allow_random_init, "allow_random_init")
    if semantic_mode is not None and semantic_mode not in ("dense", "paged"):
        raise ValueError(f"semantic_mode must be 'dense' or 'paged', got {semantic_mode!r}")
    if semantic_proj_mode is not None and semantic_proj_mode not in ("dense", "clos3"):
        raise ValueError(f"semantic_proj_mode must be 'dense' or 'clos3', got {semantic_proj_mode!r}")

    if checkpoint:
        ckpt_path = Path(checkpoint).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"ChordV67 checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload or "model_config" not in payload:
            raise ValueError(
                f"Checkpoint {ckpt_path} must be a dict with 'model_config' and 'state_dict' keys"
            )
        if not isinstance(payload["model_config"], dict):
            raise ValueError(f"Checkpoint {ckpt_path} 'model_config' must be a dict")
        cfg = dict(payload["model_config"])
        cfg["use_cuda_scan"] = bool(use_cuda_scan and device.type == "cuda")
        if semantic_mode is not None:
            cfg["semantic_mode"] = str(semantic_mode)
        # Validate saved/effective semantic_mode, semantic_proj_mode & strict boolean head flags BEFORE constructing model!
        eff_cfg_sem_mode = cfg.get("semantic_mode", "dense")
        if not isinstance(eff_cfg_sem_mode, str) or eff_cfg_sem_mode not in ("dense", "paged"):
            raise ValueError(
                f"Checkpoint {ckpt_path} has invalid effective semantic_mode={eff_cfg_sem_mode!r}; expected 'dense' or 'paged'"
            )
        eff_cfg_proj_mode = cfg.get("semantic_proj_mode", "dense")
        if not isinstance(eff_cfg_proj_mode, str) or eff_cfg_proj_mode not in ("dense", "clos3"):
            raise ValueError(
                f"Checkpoint {ckpt_path} has invalid semantic_proj_mode={eff_cfg_proj_mode!r}; expected 'dense' or 'clos3'"
            )
        for flag_k in ("enable_vision", "enable_semantic_head"):
            if flag_k in cfg:
                flag_v = cfg[flag_k]
                if flag_v is not True:
                    raise ValueError(
                        f"Checkpoint {ckpt_path} requires strict boolean {flag_k}=True for Track B, got {flag_v!r}"
                    )
            cfg[flag_k] = True
        # Validate paging & strict-int config fields BEFORE constructing ChordV67 (closes R3-1 & R3-2!)
        for pos_k in ("vocab", "dim", "depth", "vis_dim", "patch_size", "n_summary_tokens", "semantic_k_reads", "semantic_d_mem", "semantic_page_size"):
            if pos_k in cfg:
                pv = _require_strict_int(cfg[pos_k], f"checkpoint model_config.{pos_k}")
                if pv < 1:
                    raise ValueError(f"Checkpoint {ckpt_path} {pos_k} must be >= 1, got {pv}")
        if "semantic_open_pages" in cfg:
            op_v = _require_strict_int(cfg["semantic_open_pages"], "checkpoint model_config.semantic_open_pages")
            if op_v < 0:
                raise ValueError(f"Checkpoint {ckpt_path} semantic_open_pages must be >= 0, got {op_v}")
        model = m67.ChordV67(**cfg).to(device).eval()
        model.load_state_dict(payload["state_dict"], strict=True)
        eff_sem_mode, actual_proj_mode = _validate_loaded_lmms_model(
            model,
            cfg,
            requested_semantic_mode=semantic_mode,
            requested_semantic_proj_mode=semantic_proj_mode,
        )
        return model, {
            "source": "checkpoint",
            "checkpoint_path": str(ckpt_path),
            "semantic_mode": eff_sem_mode,
            "semantic_proj_mode": actual_proj_mode,
            "model_config": cfg,
        }

    if not allow_rand:
        raise ValueError(
            "Refusing to run Track B evaluation on a randomly initialized ChordV67 model! "
            "Pass a trained checkpoint (`pretrained`/`--checkpoint`) or explicitly opt in with "
            "`allow_random_init=True` (`--allow-random-init`) for smoke/contract testing only."
        )

    if preset not in CHORD_V67_MM_PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; expected one of {sorted(CHORD_V67_MM_PRESETS)}")
    p_cfg = dict(CHORD_V67_MM_PRESETS[preset])
    p_cfg.pop("default_image_size", None)
    eff_vocab = _require_strict_int(vocab_size, "vocab_size", allow_str=True) if vocab_size is not None else 50257
    cfg = {
        "vocab": eff_vocab,
        **p_cfg,
        "enable_vision": True,
        "enable_semantic_head": True,
        "use_cuda_scan": bool(use_cuda_scan and device.type == "cuda"),
    }
    if semantic_mode is not None:
        cfg["semantic_mode"] = str(semantic_mode)
    if semantic_proj_mode is not None:
        cfg["semantic_proj_mode"] = str(semantic_proj_mode)
    model = m67.ChordV67(**cfg).to(device).eval()
    eff_sem_mode, actual_proj_mode = _validate_loaded_lmms_model(
        model,
        cfg,
        requested_semantic_mode=semantic_mode,
        requested_semantic_proj_mode=semantic_proj_mode,
    )
    return model, {
        "source": "preset_init",
        "allow_random_init": True,
        "preset": preset,
        "checkpoint_path": None,
        "semantic_mode": eff_sem_mode,
        "semantic_proj_mode": actual_proj_mode,
        "model_config": cfg,
    }


class _ParetoTracker:
    """Accumulates exact query-weighted 3-Tier Visual Memory Pareto diagnostics during `lmms-eval` runs."""

    def __init__(self, *, eps_tol: float, low_rank: int | None, rail_tokens_per_img: int, dense_vit_tokens_per_img: int):
        eps_f = _require_strict_finite_float(eps_tol, "pareto_eps_tol")
        if eps_f < 0.0:
            raise ValueError(f"pareto_eps_tol must be >= 0, got {eps_f}")
        self.eps_tol = eps_f
        self.low_rank = low_rank
        self.rail_tokens_per_img = int(rail_tokens_per_img)
        self.dense_vit_tokens_per_img = int(dense_vit_tokens_per_img)
        self.total_requests = 0
        self.total_images = 0
        self.total_wall_s = 0.0
        self.tier_counts = {0: 0, 1: 0, 2: 0}
        self.n_queries = 0
        self.cert_valid_hits = 0
        self.tol_sat_hits = 0
        self.cert_weighted_sum = 0.0
        self.actual_weighted_sum = 0.0
        self.max_actual_l2 = 0.0
        self.any_actual_nan = False
        self.opened_weighted_sum = 0.0
        self.records_read_weighted_sum = 0.0
        self.patches_weighted_sum = 0.0

    @torch.no_grad()
    def record_visual_state(self, model: m67.ChordV67, state, query_pos: int) -> None:
        if model.semantic_head is None or state.meta.fine_mem is None or state.meta.fine_mem.feats.size(1) == 0:
            return
        h_full = model.norm_f((state.u + state.v) * 0.5)
        use_fo = self.low_rank is not None
        ev = model.semantic_head.evaluate_3tier_and_lowrank(
            h_full,
            state.meta,
            query_pos=int(query_pos),
            tile_size=int(model.tile_size),
            eps_tol=self.eps_tol,
            ranks=((self.low_rank,) if use_fo else ()),
            include_zero_order=(not use_fo),
            include_rail=False,
            batch_limit=1,
        )
        m_key = f"first_order_rank{self.low_rank}" if use_fo else "zero_order"
        info = ev["modes"][m_key]
        nq = int(info["n_queries_evaluated"])
        if nq <= 0:
            return
        self.n_queries += nq
        hist = info["tier_histogram"]
        for t in (0, 1, 2):
            self.tier_counts[t] += int(hist.get(f"tier{t}", 0))
        self.cert_valid_hits += int(round(float(info["cert_valid_rate"]) * nq))
        self.tol_sat_hits += int(round(float(info["tol_satisfied_rate"]) * nq))
        self.cert_weighted_sum += float(info["mean_cert_l2"]) * float(nq)
        self.actual_weighted_sum += float(info["mean_actual_l2"]) * float(nq)
        cur_max = float(info["max_actual_l2"])
        if math.isnan(cur_max):
            self.any_actual_nan = True
        elif cur_max > self.max_actual_l2:
            self.max_actual_l2 = cur_max
        self.opened_weighted_sum += float(info["mean_tiles_opened"]) * float(nq)
        self.records_read_weighted_sum += float(info["mean_records_read"]) * float(nq)
        self.patches_weighted_sum += float(ev["n_patches"]) * float(nq)

    def summary(self, *, lmms_eval_version: str, model_provenance: dict[str, Any], tokenizer_name: str) -> dict[str, Any]:
        nq = self.n_queries
        if nq > 0:
            mean_patches = self.patches_weighted_sum / float(nq)
            mean_rr: float | None = round(self.records_read_weighted_sum / float(nq), 2)
            max_act = float("nan") if self.any_actual_nan else self.max_actual_l2
            tier0_pct: float | None = round(100.0 * self.tier_counts[0] / float(nq), 2)
            tier1_pct: float | None = round(100.0 * self.tier_counts[1] / float(nq), 2)
            tier2_pct: float | None = round(100.0 * self.tier_counts[2] / float(nq), 2)
            mean_tiles: float | None = round(self.opened_weighted_sum / float(nq), 3)
            pct_skipped: float | None = round(100.0 * (1.0 - (self.records_read_weighted_sum / float(nq)) / max(1.0, mean_patches)), 2)
            cert_rate: float | None = round(self.cert_valid_hits / float(nq), 6)
            tol_rate: float | None = round(self.tol_sat_hits / float(nq), 6)
            mean_cert: float | None = round(self.cert_weighted_sum / float(nq), 6)
            mean_act: float | None = round(self.actual_weighted_sum / float(nq), 6)
            max_act_out: float | None = round(max_act, 6) if math.isfinite(max_act) else max_act
        else:
            # Undefined audit statistics MUST be `None` (never misleading 0.0, closes B12!)
            tier0_pct = None
            tier1_pct = None
            tier2_pct = None
            mean_tiles = None
            mean_rr = None
            pct_skipped = None
            cert_rate = None
            tol_rate = None
            mean_cert = None
            mean_act = None
            max_act_out = None
        return {
            "model_name": "chord_v67_mm",
            "lmms_eval_version": str(lmms_eval_version),
            "tokenizer": str(tokenizer_name),
            "model_provenance": model_provenance,
            "pareto_audit_scope": "first_selected_visual_query_per_audited_request",
            "throughput_excludes_diagnostic_audit": True,
            "total_requests": int(self.total_requests),
            "total_images_processed": int(self.total_images),
            "wall_time_s": round(self.total_wall_s, 4),
            "images_per_sec": (
                round(self.total_images / max(1e-6, self.total_wall_s), 3) if self.total_images > 0 else None
            ),
            "visual_tokens_on_rail_per_image": int(self.rail_tokens_per_img),
            "dense_vit_visual_tokens_per_image": int(self.dense_vit_tokens_per_img),
            "rail_token_compression_ratio": round(
                self.dense_vit_tokens_per_img / float(max(1, self.rail_tokens_per_img)), 2
            ),
            "pareto_eps_tol": self.eps_tol,
            "pareto_low_rank": self.low_rank,
            "n_visual_queries_audited": int(nq),
            "tier_exit_distribution": {
                "tier0_count": int(self.tier_counts[0]),
                "tier1_count": int(self.tier_counts[1]),
                "tier2_count": int(self.tier_counts[2]),
                "tier0_pct": tier0_pct,
                "tier1_pct": tier1_pct,
                "tier2_pct": tier2_pct,
            },
            "tier2_fine_zoom_pct": tier2_pct,
            "mean_tiles_opened": mean_tiles,
            "mean_records_read": mean_rr,
            "pct_fine_records_skipped": pct_skipped,
            "cert_valid_rate": cert_rate,
            "tol_satisfied_rate": tol_rate,
            "mean_cert_l2": mean_cert,
            "mean_actual_l2": mean_act,
            "max_actual_l2": max_act_out,
        }


_ALLOWED_GREEDY_GEN_KWARGS = frozenset({
    "until",
    "max_new_tokens",
    "max_gen_toks",
    "do_sample",
    "temperature",
    "num_beams",
    "num_return_sequences",
    "top_p",
    "top_k",
    "repetition_penalty",
    "penalty_alpha",
})


def _validate_greedy_gen_kwargs(gen_kwargs: Any, default_max_new: int) -> tuple[list[str], int]:
    """Fail closed on any unsupported/non-neutral sampling/beam/penalty gen_kwargs (closes Adv 1 & Adv 2)."""
    if gen_kwargs is None:
        kw: dict[str, Any] = {}
    elif isinstance(gen_kwargs, dict):
        kw = dict(gen_kwargs)
    else:
        raise TypeError(f"gen_kwargs must be a dict or None, got {type(gen_kwargs).__name__}")

    unknown = sorted(set(kw.keys()) - _ALLOWED_GREEDY_GEN_KWARGS)
    if unknown:
        raise ValueError(f"Unsupported generation kwargs for greedy ChordV67LMMS: {unknown}")
    do_sample = kw.get("do_sample", False)
    if do_sample is not None:
        if not isinstance(do_sample, bool):
            raise ValueError(f"do_sample must be a bool, got {type(do_sample).__name__}({do_sample!r})")
        if do_sample:
            raise ValueError("ChordV67LMMS implements deterministic greedy decoding only (`do_sample=True` unsupported)")
    temp = kw.get("temperature", None)
    if temp is not None:
        temp_f = _require_strict_finite_float(temp, "temperature")
        if temp_f != 0.0:
            raise ValueError(f"ChordV67LMMS greedy decoding rejects non-zero temperature={temp!r}")
    top_p = kw.get("top_p", None)
    if top_p is not None:
        # Neutral `top_p=1.0` (used by official upstream vstar_bench/ocrbench/mmbench YAMLs) is a mathematical no-op
        # under greedy decoding; reject ANY non-neutral `top_p != 1.0`, bool, or nonfinite value!
        top_p_f = _require_strict_finite_float(top_p, "top_p")
        if top_p_f != 1.0:
            raise ValueError(f"ChordV67LMMS greedy decoding rejects non-neutral top_p={top_p!r}")
    if kw.get("top_k", None) is not None:
        raise ValueError(f"ChordV67LMMS greedy decoding rejects top_k={kw['top_k']!r}")
    if kw.get("penalty_alpha", None) is not None:
        raise ValueError(f"ChordV67LMMS greedy decoding rejects penalty_alpha={kw['penalty_alpha']!r}")
    rep_pen = kw.get("repetition_penalty", None)
    if rep_pen is not None:
        rep_f = _require_strict_finite_float(rep_pen, "repetition_penalty")
        if rep_f != 1.0:
            raise ValueError(f"ChordV67LMMS greedy decoding rejects non-neutral repetition_penalty={rep_pen!r}")
    num_beams = kw.get("num_beams", 1)
    if num_beams is not None:
        nb_i = _require_strict_int(num_beams, "num_beams")
        if nb_i != 1:
            raise ValueError(f"ChordV67LMMS greedy decoding rejects num_beams={num_beams!r}")
    num_ret = kw.get("num_return_sequences", 1)
    if num_ret is not None:
        nr_i = _require_strict_int(num_ret, "num_return_sequences")
        if nr_i != 1:
            raise ValueError(f"ChordV67LMMS greedy decoding rejects num_return_sequences={num_ret!r}")

    raw_until = kw.get("until", None)
    if raw_until is None:
        stops: list[str] = []
    elif isinstance(raw_until, str):
        stops = [raw_until] if raw_until else []
    elif isinstance(raw_until, (list, tuple)):
        stops = [str(s) for s in raw_until if s]
    else:
        raise TypeError(f"until must be str, list[str], or None, got {type(raw_until).__name__}")

    raw_max_new = kw["max_new_tokens"] if "max_new_tokens" in kw and kw["max_new_tokens"] is not None else (
        kw["max_gen_toks"] if "max_gen_toks" in kw and kw["max_gen_toks"] is not None else default_max_new
    )
    max_new = _require_strict_int(raw_max_new, "max_new_tokens")
    if max_new < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new}")
    return stops, max_new


def _is_padding_request(req: Any) -> bool:
    """Return True if an upstream `lmms-eval` request is a `__padding_only__` clone (closes B12)."""
    meta = getattr(req, "metadata", None)
    return bool(isinstance(meta, dict) and meta.get("__padding_only__", False))


_LMMS_MOD = _try_import_lmms_eval()
_LMMS_BASE_CLS = _LMMS_MOD["lmms"] if _LMMS_MOD is not None else object


class ChordV67LMMS(_LMMS_BASE_CLS):
    """Official upstream `lmms-eval` adapter for Chord v6.7 (`@register_model("chord_v67_mm")`)."""

    is_simple: bool = True

    def __init__(
        self,
        pretrained: str = "",
        preset: str = "t4_nano",
        tokenizer: str = "gpt2",
        vocab_size: int | None = None,
        image_size: int | None = None,
        device: str | None = None,
        semantic_mode: str | None = None,
        semantic_proj_mode: str | None = None,
        pareto_eps_tol: float = 0.25,
        pareto_low_rank: int | None = 4,
        pareto_audit_every_n: int = 1,
        max_new_tokens: int = 64,
        max_multi_rounds: int = 16,
        use_megakernel: bool = False,
        allow_random_init: bool = False,
        batch_size: int | str = 1,
        max_batch_size: int | None = None,
    ) -> None:
        lmms_info = _require_lmms_eval()
        super().__init__()
        self._lmms_eval_version: str = lmms_info["version"]
        dev_str = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(dev_str)
        if isinstance(batch_size, str) and batch_size.strip().lower() == "auto":
            self._batch_size = 1
        else:
            bs_i = _require_strict_int(batch_size, "batch_size", allow_str=True)
            if bs_i <= 0:
                raise ValueError(f"batch_size must be > 0, got {bs_i}")
            self._batch_size = 1
        if max_batch_size is not None:
            mbs_i = _require_strict_int(max_batch_size, "max_batch_size", allow_str=True)
            if mbs_i <= 0:
                raise ValueError(f"max_batch_size must be > 0, got {mbs_i}")
        self._max_new_tokens = _require_strict_int(max_new_tokens, "max_new_tokens", allow_str=True)
        if self._max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self._max_new_tokens}")
        self._max_multi_rounds = _require_strict_int(max_multi_rounds, "max_multi_rounds", allow_str=True)
        if self._max_multi_rounds < 1:
            raise ValueError(f"max_multi_rounds must be >= 1, got {self._max_multi_rounds}")
        self._pareto_audit_every_n = _require_strict_int(pareto_audit_every_n, "pareto_audit_every_n", allow_str=True)
        if self._pareto_audit_every_n < 0:
            raise ValueError(f"pareto_audit_every_n must be >= 0, got {self._pareto_audit_every_n}")
        use_mk = _parse_strict_bool(use_megakernel, "use_megakernel")
        allow_rand = _parse_strict_bool(allow_random_init, "allow_random_init")

        ckpt = str(pretrained).strip() or None
        tok_spec = str(tokenizer).strip()
        eff_vocab = (
            _require_strict_int(vocab_size, "vocab_size", allow_str=True)
            if vocab_size not in (None, "", "None")
            else (260 if tok_spec == "byte" else None)
        )
        eff_sem_mode = None if semantic_mode in (None, "", "None") else str(semantic_mode).strip()
        eff_sem_proj = None if semantic_proj_mode in (None, "", "None") else str(semantic_proj_mode).strip()
        self.model, self._model_provenance = _load_chord_v67_for_lmms(
            preset=str(preset),
            checkpoint=ckpt,
            vocab_size=eff_vocab,
            device=self._device,
            use_cuda_scan=(self._device.type == "cuda"),
            semantic_mode=eff_sem_mode,
            semantic_proj_mode=eff_sem_proj,
            allow_random_init=allow_rand,
        )
        if use_mk and self._device.type == "cuda":
            mk67.enable_chord_v67_megakernel(self.model, None, fast_train=False)
        self.tokenizer, self._tokenizer_name = _load_tokenizer(tok_spec, model_vocab=int(self.model.vocab))
        self._valid_tok_ids: frozenset[int] = _build_tokenizer_valid_id_set(self.tokenizer)

        ps = int(self.model.vision_stem.patch_size) if self.model.vision_stem is not None else 16
        default_sz = int(CHORD_V67_MM_PRESETS.get(str(preset), {}).get("default_image_size", ps * 16))
        self._image_size = (
            _require_strict_int(image_size, "image_size", allow_str=True)
            if image_size not in (None, "", "None")
            else default_sz
        )
        if self._image_size <= 0 or self._image_size % ps != 0:
            raise ValueError(f"image_size={self._image_size} must be positive and divisible by patch_size={ps}")

        n_sum = int(self.model.vision_stem.n_summary) if self.model.vision_stem is not None else 0
        dense_p = (self._image_size // ps) * (self._image_size // ps)
        lr_val = (
            None
            if pareto_low_rank in (None, "", "None", "none")
            else _require_strict_int(pareto_low_rank, "pareto_low_rank", allow_str=True)
        )
        eps_tol_f = _require_strict_finite_float(pareto_eps_tol, "pareto_eps_tol")
        self._pareto = _ParetoTracker(
            eps_tol=eps_tol_f,
            low_rank=lr_val,
            rail_tokens_per_img=n_sum,
            dense_vit_tokens_per_img=dense_p,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def eot_token_id(self) -> int:
        return int(self.tokenizer.eos_token_id)

    def pareto_sidecar(self) -> dict[str, Any]:
        return self._pareto.summary(
            lmms_eval_version=self._lmms_eval_version,
            model_provenance=self._model_provenance,
            tokenizer_name=self._tokenizer_name,
        )

    def _validate_token_id(self, tid: int, *, context_label: str = "token") -> int:
        ii = _require_strict_int(tid, f"{context_label}_id")
        if ii < 0 or ii >= int(self.model.vocab):
            raise ValueError(
                f"{context_label} ID {ii} outside model vocab [0, {int(self.model.vocab) - 1}]"
            )
        if ii not in self._valid_tok_ids:
            raise ValueError(
                f"{context_label} ID {ii} is unmapped in tokenizer {self._tokenizer_name!r} "
                f"(refusing to silently drop undecodable token!)"
            )
        return ii

    def _tok_encode(self, text: str) -> list[int]:
        raw = self.tokenizer.encode(str(text), add_special_tokens=False)
        return [self._validate_token_id(int(i), context_label="encoded token") for i in raw]

    def _tok_decode(self, ids: list[int]) -> str:
        checked = [self._validate_token_id(int(i), context_label="decoded token") for i in ids]
        return str(self.tokenizer.decode(checked, skip_special_tokens=True))

    def _extract_visuals(self, doc_to_visual, doc_id, task, split) -> list[Any]:
        if doc_to_visual is None:
            return []
        doc = self.task_dict[task][split][doc_id]
        raw = doc_to_visual(doc) if callable(doc_to_visual) else doc_to_visual
        return _flatten_visuals(raw)

    def _should_audit_pareto(self) -> bool:
        return self._pareto_audit_every_n > 0 and ((self._pareto.total_requests - 1) % self._pareto_audit_every_n == 0)

    def _encode_context_continuation_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Encode `(context, continuation)` failing closed on BPE cross-boundary merges or empty tokens (closes B5!)."""
        if continuation == "":
            raise ValueError("Empty continuation cannot be scored in ChordV67LMMS loglikelihood")
        if context == "":
            cont_enc = self._tok_encode(continuation)
            if not cont_enc:
                raise ValueError(f"Non-empty continuation {continuation!r} encoded to zero target tokens")
            return [], cont_enc
        # Preserve trailing whitespace on continuation boundary (matches upstream lm-eval `_encode_pair`)
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            ctx_s = context[:-n_spaces]
            cont_s = context[-n_spaces:] + continuation
        else:
            ctx_s = context
            cont_s = continuation
        ctx_enc = self._tok_encode(ctx_s)
        whole_enc = self._tok_encode(ctx_s + cont_s)
        if whole_enc[: len(ctx_enc)] != ctx_enc:
            raise ValueError(
                "Tokenizer merged tokens across the (context, continuation) boundary: "
                f"encode(context)={ctx_enc!r} is NOT a prefix of encode(context+continuation)={whole_enc!r}. "
                "Refusing to silently alter continuation tokenization!"
            )
        cont_enc = whole_enc[len(ctx_enc) :]
        if not cont_enc:
            raise ValueError(
                f"Non-empty continuation {continuation!r} produced zero target tokens after context={context!r}"
            )
        return ctx_enc, cont_enc

    @torch.no_grad()
    def _score_loglikelihood_one(
        self,
        context: str,
        continuation: str,
        visuals: list[Any],
        *,
        record_pareto: bool = True,
    ) -> tuple[float, bool]:
        self.model.eval()
        t0 = time.perf_counter()
        ps = int(self.model.vision_stem.patch_size) if self.model.vision_stem is not None else 16
        vis_tensors = preprocess_pil_images(visuals, self._image_size, ps, self._device) if visuals else []
        n_vis_tok = len(vis_tensors) * (int(self.model.vision_stem.n_summary) if self.model.vision_stem is not None else 0)

        ctx_ids, cont_ids = self._encode_context_continuation_pair(context, continuation)
        if not ctx_ids:
            ctx_ids = [self._validate_token_id(int(self.tokenizer.bos_token_id), context_label="bos token")]

        max_len = int(self.model.max_len)
        avail_txt = max_len - n_vis_tok
        if avail_txt < 1:
            raise ValueError(
                f"Model max_len={max_len} too small for {n_vis_tok} visual summary tokens + text"
            )
        if len(cont_ids) > avail_txt:
            raise ValueError(
                f"Continuation length ({len(cont_ids)} tokens) exceeds available text scoring capacity "
                f"({avail_txt} = max_len {max_len} - visual_tokens {n_vis_tok}); refusing to silently truncate targets!"
            )

        # Causal shifted input drops final target token (uses full `avail_txt` capacity, closes B4!)
        inp_ids = (ctx_ids + cont_ids)[-(avail_txt + 1) :][:-1]
        full_txt = torch.tensor([inp_ids], dtype=torch.long, device=self._device)
        state, s_tot = _prepare_chord_multimodal_state(self.model, vis_tensors, full_txt)
        start_pos = s_tot + len(inp_ids) - len(cont_ids)
        pred_slice = slice(start_pos, start_pos + len(cont_ids))
        logits = self.model.read(state, positions=pred_slice)  # [1, L_cont, V]
        if not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("Nonfinite logits encountered during ChordV67LMMS loglikelihood")
        log_probs = F.log_softmax(logits[0].double(), dim=-1)  # [L_cont, V] FP64
        cont_t = torch.tensor(cont_ids, dtype=torch.long, device=self._device)
        ll = float(log_probs[torch.arange(len(cont_ids), device=self._device), cont_t].sum().item())
        if not math.isfinite(ll):
            raise RuntimeError(f"Nonfinite loglikelihood computed: {ll!r}")
        greedy_ids = logits[0].argmax(dim=-1)
        is_greedy = bool(torch.equal(greedy_ids, cont_t))

        if record_pareto:
            self._pareto.total_requests += 1
            self._pareto.total_images += len(vis_tensors)
            self._pareto.total_wall_s += time.perf_counter() - t0
            if vis_tensors and self._should_audit_pareto():
                self._pareto.record_visual_state(self.model, state, query_pos=start_pos)
        return ll, is_greedy

    @torch.no_grad()
    def _generate_one(
        self,
        context: str,
        gen_kwargs: dict[str, Any],
        visuals: list[Any],
        *,
        record_pareto: bool = True,
    ) -> str:
        self.model.eval()
        t0 = time.perf_counter()
        stops, max_new = _validate_greedy_gen_kwargs(gen_kwargs, self._max_new_tokens)
        ps = int(self.model.vision_stem.patch_size) if self.model.vision_stem is not None else 16
        vis_tensors = preprocess_pil_images(visuals, self._image_size, ps, self._device) if visuals else []
        n_vis_tok = len(vis_tensors) * (int(self.model.vision_stem.n_summary) if self.model.vision_stem is not None else 0)

        ctx_ids = self._tok_encode(context)
        if not ctx_ids:
            ctx_ids = [self._validate_token_id(int(self.tokenizer.bos_token_id), context_label="bos token")]
        max_len = int(self.model.max_len)
        avail_txt = max_len - n_vis_tok
        if avail_txt < 1:
            raise ValueError(f"Visual summary tokens ({n_vis_tok}) >= model max_len ({max_len})")
        # Retain ALL `avail_txt` context tokens on step 0 (closes B4 off-by-one!)
        if len(ctx_ids) > avail_txt:
            ctx_ids = ctx_ids[-avail_txt:]

        gen_ids: list[int] = []
        first_state = None
        first_qpos = 0
        for step in range(max_new):
            cur_ids = ctx_ids + gen_ids
            if len(cur_ids) > avail_txt:
                cur_ids = cur_ids[-avail_txt:]
            txt_t = torch.tensor([cur_ids], dtype=torch.long, device=self._device)
            state, s_tot = _prepare_chord_multimodal_state(self.model, vis_tensors, txt_t)
            if step == 0:
                first_state = state
                first_qpos = s_tot + len(cur_ids) - 1
            logits_last = self.model.read(state, positions=-1)  # [1, V]
            if not bool(torch.isfinite(logits_last).all().item()):
                raise RuntimeError("Nonfinite logits encountered during ChordV67LMMS generate_until")
            next_id = self._validate_token_id(
                int(logits_last[0].argmax(dim=-1).item()), context_label="generated token"
            )
            if next_id == self.eot_token_id:
                break
            gen_ids.append(next_id)
            if stops:
                decoded_so_far = self._tok_decode(gen_ids)
                if any(s in decoded_so_far for s in stops):
                    break

        out_text = _truncate_at_until(self._tok_decode(gen_ids), stops)
        if record_pareto:
            self._pareto.total_requests += 1
            self._pareto.total_images += len(vis_tensors)
            self._pareto.total_wall_s += time.perf_counter() - t0
            if vis_tensors and first_state is not None and self._should_audit_pareto():
                self._pareto.record_visual_state(self.model, first_state, query_pos=first_qpos)
        return out_text

    def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for req in requests:
            is_pad = _is_padding_request(req)
            args = req.args
            if len(args) == 6:
                context, doc_to_target, doc_to_visual, doc_id, task, split = args
                continuation = (
                    doc_to_target
                    if isinstance(doc_to_target, str)
                    else str(doc_to_target(self.task_dict[task][split][doc_id]))
                )
                visuals = self._extract_visuals(doc_to_visual, doc_id, task, split)
            elif len(args) == 2:
                context, continuation = args
                visuals = []
            else:
                raise ValueError(f"Unsupported lmms-eval loglikelihood args length={len(args)}")
            results.append(
                self._score_loglikelihood_one(str(context), str(continuation), visuals, record_pareto=(not is_pad))
            )
        return results

    def generate_until(self, requests: list[Any]) -> list[str]:
        results: list[str] = []
        for req in requests:
            is_pad = _is_padding_request(req)
            args = req.args
            if len(args) == 6:
                context, gen_kwargs, doc_to_visual, doc_id, task, split = args
                visuals = self._extract_visuals(doc_to_visual, doc_id, task, split)
            elif len(args) == 2:
                context, gen_kwargs = args
                visuals = []
            else:
                raise ValueError(f"Unsupported lmms-eval generate_until args length={len(args)}")
            results.append(self._generate_one(str(context), gen_kwargs, visuals, record_pareto=(not is_pad)))
        return results

    def generate_until_multi_round(self, requests: list[Any]) -> list[Any]:
        results: list[Any] = []
        for req in requests:
            is_pad = _is_padding_request(req)
            args = req.args
            if len(args) != 7:
                raise ValueError(f"Expected 7-tuple args for generate_until_multi_round, got {len(args)}")
            context, gen_kwargs, doc_to_visual, doc_to_text, doc_id, task, split = args
            doc = self.task_dict[task][split][doc_id]
            visuals = _flatten_visuals(doc_to_visual(doc) if callable(doc_to_visual) else doc_to_visual)
            round_outputs: list[str] = []
            prev_round_info = None
            cur_ctx = str(context)
            cur_vis = visuals

            completed = False
            for round_idx in range(self._max_multi_rounds):
                if round_idx > 0:
                    nxt = doc_to_text(
                        doc,
                        previous_output=list(round_outputs),
                        round_idx=round_idx,
                        previous_round_info=prev_round_info,
                    )
                    nxt_vis, nxt_ctx, terminal_signal, round_outputs, prev_round_info = nxt
                    round_outputs = list(round_outputs)
                    if terminal_signal:
                        completed = True
                        break
                    cur_vis = _flatten_visuals(nxt_vis)
                    cur_ctx = str(nxt_ctx)
                ans = self._generate_one(cur_ctx, gen_kwargs, cur_vis, record_pareto=(not is_pad))
                round_outputs.append(ans)
            if not completed:
                # Verify terminal callback after final allowed round (closes B13!)
                nxt = doc_to_text(
                    doc,
                    previous_output=list(round_outputs),
                    round_idx=self._max_multi_rounds,
                    previous_round_info=prev_round_info,
                )
                _, _, terminal_signal, round_outputs, _ = nxt
                round_outputs = list(round_outputs)
                if not terminal_signal:
                    raise RuntimeError(
                        f"Multi-round generation exhausted max_multi_rounds={self._max_multi_rounds} "
                        "without receiving terminal_signal=True from doc_to_text"
                    )
            results.append(round_outputs)
        return results


def _register_chord_v67_lmms_model() -> None:
    """Register `chord_v67_mm` in BOTH legacy `MODEL_REGISTRY` AND `MODEL_REGISTRY_V2` (closes B3!)."""
    if _LMMS_MOD is None:
        return
    _LMMS_MOD["register_model"]("chord_v67_mm")(ChordV67LMMS)
    reg_v2 = _LMMS_MOD.get("MODEL_REGISTRY_V2")
    manifest_cls = _LMMS_MOD.get("ModelManifest")
    if reg_v2 is not None and manifest_cls is not None:
        reg_v2.register_manifest(
            manifest_cls(
                model_id="chord_v67_mm",
                simple_class_path=f"{__name__}.ChordV67LMMS",
            ),
            overwrite=True,
        )


_register_chord_v67_lmms_model()


def run_lmms_eval_cli(cli_args: list[str] | None = None) -> None:
    """Invoke upstream `lmms_eval.__main__.cli_evaluate()` with `chord_v67_mm` registered in V1 & V2."""
    _require_lmms_eval()
    _register_chord_v67_lmms_model()
    import lmms_eval.__main__ as lmms_main

    prev_argv = sys.argv
    try:
        if cli_args is not None:
            sys.argv = ["lmms_eval"] + list(cli_args)
        lmms_main.cli_evaluate()
    finally:
        sys.argv = prev_argv


def run_track_b_lmms_eval(
    *,
    suite: str | None,
    tasks: list[str] | None,
    pretrained: str,
    preset: str,
    tokenizer: str,
    image_size: int | None,
    limit: int | None,
    semantic_mode: str | None = None,
    semantic_proj_mode: str | None = None,
    pareto_eps_tol: float,
    pareto_low_rank: int | None,
    pareto_audit_every_n: int,
    max_new_tokens: int,
    use_megakernel: bool,
    allow_random_init: bool = False,
    device: torch.device,
    out_path: Path | None,
) -> dict[str, Any]:
    """Execute official upstream `lmms_eval.evaluator.simple_evaluate` + Pareto sidecar export."""
    lmms_info = _require_lmms_eval()
    if tasks:
        task_list = list(tasks)
    elif suite:
        if suite not in LMMS_SUITE_PRESETS:
            raise ValueError(f"Unknown suite={suite!r}; expected one of {sorted(LMMS_SUITE_PRESETS)}")
        task_list = list(LMMS_SUITE_PRESETS[suite])
    else:
        task_list = list(LMMS_SUITE_PRESETS["mm_t4_smoke"])

    adapter = ChordV67LMMS(
        pretrained=pretrained,
        preset=preset,
        tokenizer=tokenizer,
        image_size=image_size,
        device=str(device),
        semantic_mode=semantic_mode,
        semantic_proj_mode=semantic_proj_mode,
        pareto_eps_tol=pareto_eps_tol,
        pareto_low_rank=pareto_low_rank,
        pareto_audit_every_n=pareto_audit_every_n,
        max_new_tokens=max_new_tokens,
        use_megakernel=use_megakernel,
        allow_random_init=allow_random_init,
    )
    eval_res = lmms_info["evaluator"].simple_evaluate(
        model=adapter,
        tasks=task_list,
        limit=limit,
        batch_size=1,
        log_samples=False,
    )
    pareto = adapter.pareto_sidecar()
    report = {
        "track": "B_lmms_eval",
        "suite": suite,
        "tasks": task_list,
        "limit": limit,
        "lmms_eval_version": lmms_info["version"],
        "lmms_eval_results": eval_res.get("results", {}) if isinstance(eval_res, dict) else {},
        "chord_3tier_pareto": pareto,
    }
    if out_path is not None:
        sidecar_path = out_path.with_name(out_path.stem + ".pareto.json")
        _write_json_atomic(sidecar_path, pareto)
        report["pareto_sidecar_path"] = str(sidecar_path)
    return report


# =============================================================================
# 3. Comprehensive Self-Test (Track A + Track B Real Upstream `lmms-eval`)
# =============================================================================

class _TinyDeterministicImageDataset(Dataset):
    """Strictly for `--self-test` unit smoke verification (NEVER exposed as a benchmark dataset!)."""

    def __init__(self, n_samples: int, image_size: int, num_classes: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.xs = torch.randn(n_samples, 3, image_size, image_size, generator=g)
        self.ys = torch.randint(0, num_classes, (n_samples,), generator=g)

    def __len__(self) -> int:
        return int(self.ys.numel())

    def __getitem__(self, idx: int):
        return self.xs[idx], int(self.ys[idx].item())


def self_test() -> dict[str, Any]:
    """Verify Track A (ChordVisionV67 vs matched ViT + O(P) sweep + 3-tier audit + fail-closed dataset)
    AND Track B (real upstream `lmms-eval` registration, all 8 task names, exact loglikelihood /
    generate_until / generate_until_multi_round contract & 3-tier Pareto sidecar)!"""
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(device)}

    # ---- Track A Self-Tests ----
    # A1: Fail-closed dataset loader MUST raise FileNotFoundError on missing ImageNet-1K / Imagenette!
    _require_torchvision()
    with tempfile.TemporaryDirectory() as tmpd:
        for ds_miss in ("imagenette", "cifar100", "imagenet1k"):
            try:
                load_vision_dataset(ds_miss, tmpd, image_size=64, download=False)
                raise AssertionError(f"Track A failed to fail closed on missing {ds_miss}!")
            except FileNotFoundError:
                pass

    # A1b (B8): Dataset class-mapping, cardinality & train/val split-overlap rejections!
    Image = _require_pil()
    with tempfile.TemporaryDirectory() as ds_tmp:
        ds_root = Path(ds_tmp)
        sample_img = Image.fromarray(torch.zeros(32, 32, 3, dtype=torch.uint8).numpy(), mode="RGB")
        # B8a: Imagenette 10 train classes vs 9 val classes -> MUST raise ValueError!
        from torchvision.datasets import Imagenette as _TVImagenette
        wnids_10 = list(_TVImagenette._WNID_TO_CLASS.keys())[:10]
        imn_root = ds_root / "imn_bad" / "imagenette2-320"
        for i_w, w_id in enumerate(wnids_10):
            (imn_root / "train" / w_id).mkdir(parents=True, exist_ok=True)
            sample_img.save(imn_root / "train" / w_id / f"tr_{i_w}.jpeg")
            if i_w > 0:  # intentionally drop class 0 in val!
                (imn_root / "val" / w_id).mkdir(parents=True, exist_ok=True)
                sample_img.save(imn_root / "val" / w_id / f"va_{i_w}.jpeg")
        try:
            load_vision_dataset("imagenette", ds_root / "imn_bad", image_size=64, download=False)
            raise AssertionError("B8 failed to reject Imagenette 10-vs-9 class mismatch!")
        except ValueError:
            pass
        # B8b: Imagenette overlapping symlink/hardlink between train and val -> MUST raise ValueError!
        (imn_root / "val" / wnids_10[0]).mkdir(parents=True, exist_ok=True)
        os.link(imn_root / "train" / wnids_10[0] / "tr_0.jpeg", imn_root / "val" / wnids_10[0] / "va_0.jpeg")
        try:
            load_vision_dataset("imagenette", ds_root / "imn_bad", image_size=64, download=False)
            raise AssertionError("B8 failed to reject Imagenette train/val inode overlap!")
        except ValueError:
            pass
        # B8c: Valid 10-class disjoint Imagenette fixture + B9 pixel-identical seeded augmentations!
        os.unlink(imn_root / "val" / wnids_10[0] / "va_0.jpeg")
        sample_img.save(imn_root / "val" / wnids_10[0] / "va_0.jpeg")
        imn_tr1, _, imn_prov = load_vision_dataset("imagenette", ds_root / "imn_bad", image_size=64, download=False, seed=77)
        assert imn_prov["num_classes"] == 10 and imn_prov["split_disjoint_verified"] is True
        # Consume arbitrary global RNG before building second arm's seeded loader -> MUST stay bit-identical!
        _ = torch.randn(1000)
        random.random()
        imn_tr2, _, _ = load_vision_dataset("imagenette", ds_root / "imn_bad", image_size=64, download=False, seed=77)
        x_aug1, y_aug1 = imn_tr1[0]
        x_aug2, y_aug2 = imn_tr2[0]
        assert y_aug1 == y_aug2 and torch.equal(x_aug1, x_aug2), "B9 seeded augmentations drifted across arms!"
        # B8d: 2-class ImageFolder rejected as imagenet1k (wrong cardinality 2 != 1000)!
        in1k_bad = ds_root / "in1k_bad"
        for sp in ("train", "val"):
            for cls_n in ("c0", "c1"):
                (in1k_bad / sp / cls_n).mkdir(parents=True, exist_ok=True)
                sample_img.save(in1k_bad / sp / cls_n / f"{sp}_{cls_n}.jpeg")
        try:
            load_vision_dataset("imagenet1k", in1k_bad, image_size=64, download=False)
            raise AssertionError("B8 failed to reject 2-class subset as imagenet1k!")
        except ValueError:
            pass

    # A2: Parameter-matched ChordVisionV67 (O6 4N) vs Dense ViT (AdamW 8N) head-to-head unit smoke
    train_ds = _TinyDeterministicImageDataset(8, image_size=64, num_classes=10, seed=101)
    val_ds = _TinyDeterministicImageDataset(6, image_size=64, num_classes=10, seed=102)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=3, shuffle=False)

    def _mk_c() -> ChordVisionClassifierV67:
        return ChordVisionClassifierV67(
            num_classes=10, patch_size=16, max_grid=64, vis_dim=128, vis_depth=2,
            vis_heads=4, rail_dim=256, fine_dim=128, n_summary=8, use_cuda_scan=(device.type == "cuda"),
        )

    c_proto = _mk_c()
    v_proto = build_matched_vit_for_chord(c_proto)
    c_params = sum(p.numel() for p in c_proto.parameters())
    v_params = sum(p.numel() for p in v_proto.parameters())
    param_ratio = v_params / float(c_params)
    assert 0.8 <= param_ratio <= 1.25, f"Parameter match out of bounds: ViT={v_params}, Chord={c_params}"
    v_kw = dict(
        num_classes=10, patch_size=16, max_grid=64, dim=v_proto.dim, depth=v_proto.depth,
        n_heads=v_proto.n_heads, mlp_ratio=v_proto.mlp_ratio,
    )
    del c_proto, v_proto

    def _mk_v() -> DenseViTClassifier:
        return DenseViTClassifier(**v_kw)

    arm_c, chord_trained_sd = _train_single_vision_arm(
        "ChordVisionV67_ATG_O6", _mk_c, "chord_atg_o6", train_loader, val_loader, device,
        train_steps=2, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
        return_cpu_state_dict=True,
    )
    arm_v = _train_single_vision_arm(
        "DenseViT_AdamW", _mk_v, "adamw", train_loader, val_loader, device,
        train_steps=2, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
    )
    assert arm_c["adamw_groups"] == 0 and abs(arm_c["optimizer_bytes_per_param"] - 4.0) < 1e-6
    assert abs(arm_v["optimizer_bytes_per_param"] - 8.0) < 1e-6
    assert arm_c["rail_norm_max_abs"] is not None and arm_c["rail_norm_max_abs"] <= 0.04
    assert 0.0 <= arm_c["val_top1_acc"] <= arm_c["val_top5_acc"] <= 1.0
    assert arm_c["all_finite"] is True and arm_v["all_finite"] is True
    assert _state_dict_sha256(chord_trained_sd) == arm_c["trained_weight_sha256"]

    # B1 regression: nonpositive train_steps rejected AND step-2 NaN grad skip reflected in O6 accounting & all_finite=False!
    try:
        _train_single_vision_arm(
            "ZeroSteps", _mk_c, "chord_atg_o6", train_loader, val_loader, device,
            train_steps=0, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
        )
        raise AssertionError("B1 failed to reject train_steps=0!")
    except ValueError:
        pass
    nan_step_counter = {"n": 0}

    def _mk_c_nan_step2() -> ChordVisionClassifierV67:
        m = _mk_c()

        def _hook(g):
            nan_step_counter["n"] += 1
            return torch.full_like(g, float("nan")) if nan_step_counter["n"] == 2 else g

        m.head.weight.register_hook(_hook)
        return m

    arm_b1 = _train_single_vision_arm(
        "Chord_B1_NaNStep2", _mk_c_nan_step2, "chord_atg_o6", train_loader, val_loader, device,
        train_steps=2, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
    )
    assert arm_b1["attempted_steps"] == 2 and arm_b1["optimizer_nonfinite_skips"] == 1, arm_b1
    assert arm_b1["committed_steps"] == 1 and arm_b1["all_finite"] is False, arm_b1

    # B2 regression: AdamW 1e25 grad overflows exp_avg_sq to +Inf -> MUST set all_opt_state_finite=False & all_finite=False!
    def _mk_v_1e25() -> DenseViTClassifier:
        m = _mk_v()
        m.head.weight.register_hook(lambda g: torch.full_like(g, 1.0e25))
        return m

    arm_b2 = _train_single_vision_arm(
        "ViT_B2_InfMoment", _mk_v_1e25, "adamw", train_loader, val_loader, device,
        train_steps=1, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
    )
    assert arm_b2["all_opt_state_finite"] is False and arm_b2["all_finite"] is False, arm_b2

    # R2-1 regression: Simulated AMP-skipped step with NaN unscaled grad MUST set all_unscaled_grads_finite=False & all_finite=False!
    orig_gs_cls = torch.amp.GradScaler

    class _SimAmpSkipScaler:
        def __init__(self, *_a, **_kw):
            self._scale = 1024.0
            self._calls = 0

        def scale(self, t):
            return t

        def unscale_(self, opt):
            return None

        def get_scale(self):
            return self._scale

        def step(self, opt):
            self._calls += 1
            if self._calls == 2:
                # Simulate AMP GradScaler skipping optimizer.step() on step 2 due to NaN unscaled grad
                self._scale = 512.0
                return None
            opt.step()
            return None

        def update(self):
            return None

    r21_cnt = {"n": 0}

    def _mk_v_amp_skip() -> DenseViTClassifier:
        m = _mk_v()

        def _h(g):
            r21_cnt["n"] += 1
            return torch.full_like(g, float("nan")) if r21_cnt["n"] == 2 else g

        m.head.weight.register_hook(_h)
        return m

    torch.amp.GradScaler = _SimAmpSkipScaler  # type: ignore[misc]
    try:
        arm_r21 = _train_single_vision_arm(
            "ViT_R21_AmpSkipNaN", _mk_v_amp_skip, "adamw", train_loader, val_loader, device,
            train_steps=2, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
        )
        arm_r21_fin = _train_single_vision_arm(
            "ViT_R21_AmpSkipFin", _mk_v, "adamw", train_loader, val_loader, device,
            train_steps=2, lr=1e-3, weight_decay=0.01, use_amp=False, eval_max_batches=None, seed=42,
        )
    finally:
        torch.amp.GradScaler = orig_gs_cls  # type: ignore[misc]
    assert arm_r21["amp_skipped_steps"] == 1 and arm_r21["committed_steps"] == 1, arm_r21
    assert arm_r21["all_unscaled_grads_finite"] is False and arm_r21["all_finite"] is False, arm_r21
    assert arm_r21_fin["amp_skipped_steps"] == 1 and arm_r21_fin["all_finite"] is False, arm_r21_fin

    # A3: High-resolution scaling sweep (128 -> 224 -> 384 -> 512 -> 1024px) proving O(P) vs O(P^2)
    sweep = run_highres_scaling_sweep(
        _mk_c, _mk_v, device, resolutions=DEFAULT_HIGHRES_SWEEP, measure_max_res=224, batch_size=1, iters=2
    )
    assert 0.95 <= sweep["chord_mac_scaling_exponent"] <= 1.05, f"Chord MAC not linear O(P): {sweep}"
    assert sweep["vit_mac_scaling_exponent"] > sweep["chord_mac_scaling_exponent"] + 0.15, sweep
    ratios = [r["vit_over_chord_mac_ratio"] for r in sweep["resolutions"]]
    assert ratios[-1] > ratios[0] and ratios[-1] > 2.5, f"Expected ViT blowup at 1024px: {ratios}"

    # A4 + B10: 3-Tier Adaptive Visual Memory audit on TRAINED Chord weights (proving provenance reload!)
    c_aud = _mk_c()
    c_aud.load_state_dict(chord_trained_sd, strict=True)
    c_aud = c_aud.to(device).eval()
    imgs_aud = torch.randn(2, 3, 64, 64, device=device)
    t3_aud = audit_3tier_visual_memory_on_images(
        c_aud, imgs_aud, eps_tols=(0.5, 0.25, 0.0), low_ranks=(4, 8), max_queries_per_image=2
    )
    for m_lbl, m_dat in t3_aud["modes"].items():
        for e_lbl, e_dat in m_dat["tolerances"].items():
            assert e_dat["cert_valid_rate"] == 1.0, f"Track A 3-tier cert violated ({m_lbl}, {e_lbl}): {e_dat}"
            assert e_dat["tol_satisfied_rate"] == 1.0, f"Track A 3-tier tol violated ({m_lbl}, {e_lbl}): {e_dat}"
            tier_sum = sum(e_dat["tier_exit_pct"].values())
            assert abs(tier_sum - 100.0) < 0.05, f"Tier histogram != 100%: {e_dat}"

    report["track_a"] = {
        "fail_closed_missing_datasets": True,
        "dataset_integrity_and_seeded_aug_ok": True,
        "b1_b2_accounting_and_finiteness_ok": True,
        "chord_params": c_params,
        "vit_params": v_params,
        "vit_over_chord_param_ratio": round(param_ratio, 4),
        "chord_o6_bytes_per_param": arm_c["optimizer_bytes_per_param"],
        "vit_adamw_bytes_per_param": arm_v["optimizer_bytes_per_param"],
        "chord_mac_exponent": sweep["chord_mac_scaling_exponent"],
        "vit_mac_exponent": sweep["vit_mac_scaling_exponent"],
        "vit_over_chord_mac_ratio_1024px": ratios[-1],
        "tier3_audit_all_valid": True,
    }

    # ---- Track B Self-Tests (Real Upstream `lmms-eval`!) ----
    lmms_info = _require_lmms_eval()
    assert lmms_info["get_model"]("chord_v67_mm") is ChordV67LMMS
    if lmms_info.get("get_model_v2") is not None:
        assert lmms_info["get_model_v2"]("chord_v67_mm") is ChordV67LMMS, "B3 MODEL_REGISTRY_V2 resolution failed!"
    assert issubclass(ChordV67LMMS, lmms_info["lmms"])

    # Verify all 8 preset task names exist in upstream lmms-eval TaskManager!
    from lmms_eval.tasks import TaskManager
    tm = TaskManager()
    all_preset_tasks = sorted({t for ts in LMMS_SUITE_PRESETS.values() for t in ts})
    missing_tasks = [t for t in all_preset_tasks if t not in tm.all_tasks]
    assert not missing_tasks, f"Preset tasks missing from upstream lmms-eval: {missing_tasks}"

    # B7 regression: random init MUST fail closed by default AND when allow_random_init=False, and unknown kwargs fail!
    for bad_init_kw in (
        {"tokenizer": "byte", "device": str(device)},
        {"tokenizer": "byte", "device": str(device), "allow_random_init": False},
    ):
        try:
            ChordV67LMMS(**bad_init_kw)
            raise AssertionError(f"B7 failed to refuse random init for {bad_init_kw}!")
        except ValueError:
            pass
    try:
        ChordV67LMMS(tokenizer="byte", device=str(device), allow_random_init=True, nonexistent_kwarg=1)  # type: ignore[call-arg]
        raise AssertionError("B7 failed to reject unknown kwarg!")
    except TypeError:
        pass

    # Instantiate via official `create_from_arg_string` with explicit `allow_random_init=true` & real PIL images!
    adapter = ChordV67LMMS.create_from_arg_string(
        f"preset=t4_nano,tokenizer=byte,vocab_size=260,image_size=32,device={device},"
        "pareto_eps_tol=0.5,pareto_low_rank=4,allow_random_init=true"
    )
    # B12a: Empty Pareto tracker MUST report `None` (NOT 0.0!) for undefined audit fields!
    empty_pareto = adapter.pareto_sidecar()
    for undef_k in (
        "tier2_fine_zoom_pct", "mean_tiles_opened", "mean_records_read",
        "pct_fine_records_skipped", "cert_valid_rate", "tol_satisfied_rate",
        "mean_cert_l2", "mean_actual_l2", "max_actual_l2", "images_per_sec",
    ):
        assert empty_pareto[undef_k] is None, f"B12 empty pareto {undef_k} expected None, got {empty_pareto[undef_k]!r}"

    pil_a = Image.fromarray(
        torch.randint(0, 256, (40, 48, 3), dtype=torch.uint8).numpy(), mode="RGB"
    )
    pil_b = Image.fromarray(
        torch.randint(0, 256, (32, 32), dtype=torch.uint8).numpy(), mode="L"
    )  # grayscale -> RGB conversion check!
    adapter.task_dict = {
        "unit_vqa": {
            "val": [
                {"img": pil_a, "target": " yes"},
                {"img": [pil_a, pil_b], "target": " ok"},
            ]
        }
    }
    Instance = lmms_info["Instance"]

    # B1_ll: Exact `loglikelihood` parity against raw PyTorch ChordV67 forward (visual 6-tuple + text-only 2-tuple!)
    req_ll_vis = Instance(
        request_type="loglikelihood",
        arguments=("Is it red?", lambda d: d["target"], lambda d: d["img"], 0, "unit_vqa", "val"),
        idx=0, metadata={"task": "unit_vqa", "doc_id": 0, "repeats": 1},
    )
    req_ll_multi = Instance(
        request_type="loglikelihood",
        arguments=("Two imgs?", " ok", lambda d: d["img"], 1, "unit_vqa", "val"),
        idx=1, metadata={"task": "unit_vqa", "doc_id": 1, "repeats": 1},
    )
    req_ll_txt = Instance(
        request_type="loglikelihood",
        arguments=("", " yes"),
        idx=2, metadata={"task": "unit_vqa", "doc_id": 0, "repeats": 1},
    )
    ll_out = adapter.loglikelihood([req_ll_vis, req_ll_multi, req_ll_txt])
    assert len(ll_out) == 3
    for lp, ig in ll_out:
        assert math.isfinite(lp) and lp <= 0.0 and isinstance(ig, bool)

    # B12b: Upstream `__padding_only__` cloned request MUST NOT increment request/image/audit counters!
    pareto_before_pad = adapter.pareto_sidecar()
    req_pad = Instance(
        request_type="loglikelihood",
        arguments=("Is it red?", lambda d: d["target"], lambda d: d["img"], 0, "unit_vqa", "val"),
        idx=0, metadata={"task": "unit_vqa", "doc_id": 0, "repeats": 1, "__padding_only__": True},
    )
    _ = adapter.loglikelihood([req_pad])
    pareto_after_pad = adapter.pareto_sidecar()
    assert pareto_after_pad["total_requests"] == pareto_before_pad["total_requests"], "B12 padding incremented requests!"
    assert pareto_after_pad["total_images_processed"] == pareto_before_pad["total_images_processed"], "B12 padding incremented images!"
    assert pareto_after_pad["n_visual_queries_audited"] == pareto_before_pad["n_visual_queries_audited"], "B12 padding incremented audits!"

    # Independent PyTorch ground-truth check on req_ll_vis
    with torch.no_grad():
        img_t = preprocess_pil_images([pil_a], 32, 4, device)[0]
        c_ids = adapter._tok_encode("Is it red?")
        t_ids = adapter._tok_encode(" yes")
        x0_ref, meta_ref = adapter.model.prepare_text_and_image(
            None, img_t, torch.tensor([c_ids + t_ids], dtype=torch.long, device=device)
        )
        st_ref = adapter.model.states_from_prepared(x0_ref, meta_ref)
        lg_ref = adapter.model.read(st_ref)  # [1, S + len(c) + len(t), V]
        s_len = adapter.model.vision_stem.n_summary
        p0 = s_len + len(c_ids) - 1
        ref_lp = F.log_softmax(lg_ref[0, p0 : p0 + len(t_ids)].double(), dim=-1)
        ref_ll = float(ref_lp[torch.arange(len(t_ids), device=device), torch.tensor(t_ids, device=device)].sum().item())
        ref_greedy = bool(torch.equal(lg_ref[0, p0 : p0 + len(t_ids)].argmax(dim=-1), torch.tensor(t_ids, device=device)))
    ll_err = abs(ll_out[0][0] - ref_ll)
    assert ll_err < 1e-5 and ll_out[0][1] == ref_greedy, f"loglikelihood parity mismatch: {ll_out[0]} vs {(ref_ll, ref_greedy)}"

    # B4 regression: max_len=5 scoring MUST distinguish abcd/abcdX/abcdY AND reject abcdeZ (> avail_txt)!
    orig_max_len = adapter.model.max_len
    try:
        adapter.model.max_len = 5
        ll_4, _ = adapter._score_loglikelihood_one("Q", "abcd", [], record_pareto=False)
        ll_5x, _ = adapter._score_loglikelihood_one("Q", "abcdX", [], record_pareto=False)
        ll_5y, _ = adapter._score_loglikelihood_one("Q", "abcdY", [], record_pareto=False)
        assert ll_4 != ll_5x and ll_5x != ll_5y, f"B4 target suffix dropped: {ll_4}, {ll_5x}, {ll_5y}"
        try:
            adapter._score_loglikelihood_one("Q", "abcdeZ", [], record_pareto=False)
            raise AssertionError("B4 failed to reject 6-token continuation for avail_txt=5!")
        except ValueError:
            pass
        # B4 gen step 0: 5-token prompt retains ALL 5 tokens (matches direct 5-token model.read)!
        p5 = "ABCDE"
        with torch.no_grad():
            st_p5, _ = _prepare_chord_multimodal_state(
                adapter.model, [], torch.tensor([adapter._tok_encode(p5)], dtype=torch.long, device=device)
            )
            lg_p5 = adapter.model.read(st_p5, positions=-1)[0]
            # Force next token to valid byte 'Z' (90) only if all 5 prompt tokens are seen, check exact match!
            exp_id5 = int(lg_p5.argmax(dim=-1).item())
        if exp_id5 in adapter._valid_tok_ids and exp_id5 != adapter.eot_token_id:
            g5 = adapter._generate_one(p5, {"max_new_tokens": 1}, [], record_pareto=False)
            assert g5 == adapter._tok_decode([exp_id5]), f"B4 gen step 0 dropped context token: {g5!r}"
    finally:
        adapter.model.max_len = orig_max_len

    # B5 regression: BPE cross-boundary merge & empty continuation tokenization MUST fail closed!
    class _MockMergeTok:
        bos_token_id = 0
        eos_token_id = 1

        def get_vocab(self):
            return {"a": 0, "b": 1, "ab": 2}

        def encode(self, text, add_special_tokens=False):
            if text == "a":
                return [0]
            if text == "b":
                return [1]
            if text == "ab":
                return [2]
            return []

        def decode(self, ids, skip_special_tokens=True):
            return "".join({0: "a", 1: "b", 2: "ab"}[i] for i in ids)

    orig_tok, orig_vids = adapter.tokenizer, adapter._valid_tok_ids
    try:
        adapter.tokenizer = _MockMergeTok()
        adapter._valid_tok_ids = _build_tokenizer_valid_id_set(adapter.tokenizer)
        for bad_pair in (("a", "b"), ("a", "empty_tok"), ("a", "")):
            try:
                adapter._encode_context_continuation_pair(*bad_pair)
                raise AssertionError(f"B5 failed to reject boundary/empty pair {bad_pair!r}!")
            except ValueError:
                pass
    finally:
        adapter.tokenizer, adapter._valid_tok_ids = orig_tok, orig_vids

    # B6 regression: Unmapped token ID (259 in vocab=260 byte tokenizer) MUST raise ValueError (never silently dropped)!
    try:
        adapter._tok_decode([65, 259, 66])
        raise AssertionError("B6 failed to reject unmapped byte token ID 259!")
    except ValueError:
        pass
    orig_read = adapter.model.read
    try:
        def _forced_unmapped_read(state, positions=None, **kw):
            lg = torch.full((1, int(adapter.model.vocab)), -10.0, device=device)
            lg[0, 259] = 10.0
            return lg
        adapter.model.read = _forced_unmapped_read  # type: ignore[method-assign]
        try:
            adapter._generate_one("Hi", {"max_new_tokens": 1}, [], record_pareto=False)
            raise AssertionError("B6 failed to reject generated unmapped token ID 259!")
        except ValueError:
            pass
    finally:
        adapter.model.read = orig_read  # type: ignore[method-assign]

    # B2_gen + Adv 1/2: `generate_until` with stop-string truncation, min-offset stop invariance, & strict greedy allowlist
    assert _truncate_at_until("xabc", ["bc", "abc"]) == "x"
    assert _truncate_at_until("xabc", ["abc", "bc"]) == "x"
    # Neutral `top_p=1.0` & `repetition_penalty=1.0` accepted for official upstream vstar/ocrbench/mmbench YAMLs!
    assert _validate_greedy_gen_kwargs({"top_p": 1.0, "repetition_penalty": 1.0, "temperature": 0.0, "num_beams": 1}, 4) == ([], 4)
    req_gen = Instance(
        request_type="generate_until",
        arguments=("Describe:", {"max_new_tokens": 2, "until": ["\n"]}, lambda d: d["img"], 0, "unit_vqa", "val"),
        idx=0, metadata={"task": "unit_vqa", "doc_id": 0, "repeats": 1},
    )
    gen_out = adapter.generate_until([req_gen])
    assert len(gen_out) == 1 and isinstance(gen_out[0], str) and "\n" not in gen_out[0]
    for bad_kw in (
        {"do_sample": True}, {"temperature": 0.7}, {"top_p": 0.9}, {"top_p": True},
        {"num_beams": 2}, {"num_beams": 1.9}, {"num_beams": True},
        {"num_return_sequences": 1.2}, {"max_new_tokens": 1.8}, {"max_new_tokens": True},
        {"repetition_penalty": 1.2}, {"unknown_arg": 1},
    ):
        try:
            _validate_greedy_gen_kwargs(bad_kw, 4)
            raise AssertionError(f"Expected greedy allowlist to reject {bad_kw}")
        except ValueError:
            pass

    # B3_mr + B13: `generate_until_multi_round` 2-round termination AND round-limit non-terminal rejection!
    def _mock_doc_to_text(doc, previous_output=None, round_idx=0, previous_round_info=None):
        if round_idx >= 2:
            return [], "", True, previous_output, None
        return doc["img"], f"Round {round_idx} followup:", False, previous_output, {"r": round_idx}

    req_mr = Instance(
        request_type="generate_until_multi_round",
        arguments=("Round 0:", {"max_new_tokens": 2}, lambda d: d["img"], _mock_doc_to_text, 0, "unit_vqa", "val"),
        idx=0, metadata={"task": "unit_vqa", "doc_id": 0, "repeats": 1},
    )
    mr_out = adapter.generate_until_multi_round([req_mr])
    assert len(mr_out) == 1 and isinstance(mr_out[0], list) and len(mr_out[0]) == 2
    orig_mr_max = adapter._max_multi_rounds
    try:
        adapter._max_multi_rounds = 1
        try:
            adapter.generate_until_multi_round([req_mr])
            raise AssertionError("B13 failed to reject exhausted max_multi_rounds=1 without terminal_signal!")
        except RuntimeError:
            pass
    finally:
        adapter._max_multi_rounds = orig_mr_max

    # B4_ckpt + B11: Checkpoint reload preserving `semantic_proj_mode="clos3"` & comprehensive 7-proj/bogus/disabled guards!
    with tempfile.TemporaryDirectory() as ckpt_dir:
        ckpt_file = Path(ckpt_dir) / "c3_test.pt"
        c3_cfg = {
            "vocab": 260, "dim": 64, "depth": 1, "n_heads": 2, "max_len": 64,
            "patch_size": 4, "max_grid": 16, "vis_dim": 64, "vis_depth": 1, "vis_heads": 2,
            "n_summary_tokens": 4, "semantic_k_reads": 2, "semantic_d_mem": 32,
            "semantic_mode": "paged", "semantic_proj_mode": "clos3",
        }
        m_c3 = m67.ChordV67(**c3_cfg)
        torch.save({"model_config": c3_cfg, "state_dict": m_c3.state_dict()}, ckpt_file)
        m_rel, prov_rel = _load_chord_v67_for_lmms(
            preset="t4_nano", checkpoint=str(ckpt_file), vocab_size=None, device=device, use_cuda_scan=False
        )
        assert prov_rel["semantic_mode"] == "paged" and prov_rel["semantic_proj_mode"] == "clos3"
        assert _detect_model_semantic_proj_mode(m_rel) == "clos3"
        # B11a: Reject explicit proj mismatch
        try:
            _load_chord_v67_for_lmms(
                preset="t4_nano", checkpoint=str(ckpt_file), vocab_size=None, device=device,
                use_cuda_scan=False, semantic_proj_mode="dense",
            )
            raise AssertionError("Expected semantic_proj_mode mismatch to fail closed!")
        except ValueError:
            pass
        # B11b: Reject bogus saved semantic_mode
        bad_mode_ckpt = Path(ckpt_dir) / "bogus_mode.pt"
        torch.save({"model_config": {**c3_cfg, "semantic_mode": "bogus"}, "state_dict": m_c3.state_dict()}, bad_mode_ckpt)
        try:
            _load_chord_v67_for_lmms(
                preset="t4_nano", checkpoint=str(bad_mode_ckpt), vocab_size=None, device=device, use_cuda_scan=False
            )
            raise AssertionError("B11 failed to reject bogus saved semantic_mode!")
        except ValueError:
            pass
        # B11c: Reject disabled semantic head checkpoint
        no_sh_cfg = {**c3_cfg, "enable_semantic_head": False}
        m_nosh = m67.ChordV67(**no_sh_cfg)
        no_sh_ckpt = Path(ckpt_dir) / "no_sh.pt"
        torch.save({"model_config": no_sh_cfg, "state_dict": m_nosh.state_dict()}, no_sh_ckpt)
        try:
            _load_chord_v67_for_lmms(
                preset="t4_nano", checkpoint=str(no_sh_ckpt), vocab_size=None, device=device, use_cuda_scan=False
            )
            raise AssertionError("B11 failed to reject disabled semantic_head checkpoint!")
        except ValueError:
            pass
        # B11d: Reject mixed semantic_head (e.g. wq=clos3 but wk_rail=Linear)
        m_mix = m67.ChordV67(**c3_cfg)
        m_mix.semantic_head.wk_rail = nn.Linear(64, 64, bias=False)
        try:
            _detect_model_semantic_proj_mode(m_mix)
            raise AssertionError("B11 failed to reject mixed Clos-3 / Linear semantic_head!")
        except ValueError:
            pass
        # R2-3a: Reject string "false" for enable_vision / enable_semantic_head
        for bad_flag_k in ("enable_vision", "enable_semantic_head"):
            str_false_ckpt = Path(ckpt_dir) / f"str_false_{bad_flag_k}.pt"
            torch.save({"model_config": {**c3_cfg, bad_flag_k: "false"}, "state_dict": m_c3.state_dict()}, str_false_ckpt)
            try:
                _load_chord_v67_for_lmms(
                    preset="t4_nano", checkpoint=str(str_false_ckpt), vocab_size=None, device=device, use_cuda_scan=False
                )
                raise AssertionError(f"R2-3 failed to reject string 'false' for {bad_flag_k}!")
            except ValueError:
                pass
        # R2-3b: Reject dense unexpected bias on wq, biased fine_pos_proj, wrong dense weight shape, Clos-3 fractional factors=3.5, and mismatched runtime k_reads!
        d_cfg = {**c3_cfg, "semantic_proj_mode": "dense"}
        m_d_bias = m67.ChordV67(**d_cfg)
        m_d_bias.semantic_head.wq = nn.Linear(64, 64, bias=True)
        try:
            _detect_model_semantic_proj_mode(m_d_bias)
            raise AssertionError("R2-3 failed to reject biased dense wq!")
        except ValueError:
            pass
        m_d_fpp = m67.ChordV67(**d_cfg)
        m_d_fpp.semantic_head.fine_pos_proj = nn.Linear(2, 64, bias=True)
        try:
            _detect_model_semantic_proj_mode(m_d_fpp)
            raise AssertionError("R2-3 failed to reject biased fine_pos_proj!")
        except ValueError:
            pass
        m_d_wsh = m67.ChordV67(**d_cfg)
        m_d_wsh.semantic_head.wq.weight = nn.Parameter(torch.zeros(32, 64))
        try:
            _detect_model_semantic_proj_mode(m_d_wsh)
            raise AssertionError("R2-3 failed to reject wrong dense wq.weight shape!")
        except ValueError:
            pass
        m_c3_frac = m67.ChordV67(**c3_cfg)
        m_c3_frac.semantic_head.wq.factors = 3.5  # type: ignore[assignment]
        try:
            _detect_model_semantic_proj_mode(m_c3_frac)
            raise AssertionError("R2-3 failed to reject fractional Clos-3 factors=3.5!")
        except ValueError:
            pass
        m_c3_abm = m67.ChordV67(**c3_cfg)
        m_c3_abm.semantic_head.wq.a = 999
        try:
            _detect_model_semantic_proj_mode(m_c3_abm)
            raise AssertionError("R2-3 failed to reject mutated Clos-3 a/b/m!")
        except ValueError:
            pass
        m_c3_kr = m67.ChordV67(**c3_cfg)
        try:
            _validate_loaded_lmms_model(
                m_c3_kr, {**c3_cfg, "semantic_k_reads": 4}, requested_semantic_mode=None, requested_semantic_proj_mode=None
            )
            raise AssertionError("R2-3 failed to reject semantic_k_reads config/runtime mismatch!")
        except ValueError:
            pass
        # R3-1 & R3-2 regressions: reject invalid paging bounds & all 12 runtime attr drifts/fractionals, allow open_pages=0!
        op0_ckpt = Path(ckpt_dir) / "op0.pt"
        op0_cfg = {**c3_cfg, "semantic_open_pages": 0, "semantic_page_size": 16}
        m_op0 = m67.ChordV67(**op0_cfg)
        torch.save({"model_config": op0_cfg, "state_dict": m_op0.state_dict()}, op0_ckpt)
        m_op0_rel, _ = _load_chord_v67_for_lmms(
            preset="t4_nano", checkpoint=str(op0_ckpt), vocab_size=None, device=device, use_cuda_scan=False
        )
        assert int(m_op0_rel.semantic_head.open_pages) == 0
        for bad_pg_k, bad_pg_v in (("semantic_open_pages", -1), ("semantic_page_size", 0)):
            bad_pg_ckpt = Path(ckpt_dir) / f"bad_{bad_pg_k}.pt"
            torch.save({"model_config": {**c3_cfg, bad_pg_k: bad_pg_v}, "state_dict": m_c3.state_dict()}, bad_pg_ckpt)
            try:
                _load_chord_v67_for_lmms(
                    preset="t4_nano", checkpoint=str(bad_pg_ckpt), vocab_size=None, device=device, use_cuda_scan=False
                )
                raise AssertionError(f"R3-1 failed to reject {bad_pg_k}={bad_pg_v}!")
            except ValueError:
                pass
        r3_probes = (
            ("vision_stem", "vis_dim", 65),
            ("model", "vocab", 128),
            ("model", "depth", 2),
            ("model", "dim", 64.5),
            ("semantic_head", "page_size", 16.5),
            ("semantic_head", "open_pages", 4.5),
            ("semantic_head", "page_size", 0),
            ("semantic_head", "open_pages", -1),
            ("vision_stem", "patch_size", 4.5),
            ("vision_stem", "n_summary", 4.5),
            ("emb", "num_embeddings", 260.5),
        )
        for tgt_obj, attr_nm, bad_val in r3_probes:
            m_p = m67.ChordV67(**c3_cfg)
            obj = m_p if tgt_obj == "model" else (m_p.emb if tgt_obj == "emb" else getattr(m_p, tgt_obj))
            setattr(obj, attr_nm, bad_val)
            try:
                _validate_loaded_lmms_model(
                    m_p, c3_cfg, requested_semantic_mode=None, requested_semantic_proj_mode=None
                )
                raise AssertionError(f"R3-2 failed to reject {tgt_obj}.{attr_nm}={bad_val!r}!")
            except ValueError:
                pass
        # R4-1 + Adv 3 regressions: reconcile n_summary & patch_size against live tensors even when omitted from cfg!
        cfg_omit_vs = {k: v for k, v in c3_cfg.items() if k not in ("n_summary_tokens", "patch_size")}
        for r41_case in ("n_summary", "patch_size", "stride", "kernel_size"):
            m_r41 = m67.ChordV67(**c3_cfg)
            if r41_case == "n_summary":
                m_r41.vision_stem.n_summary = 3
            elif r41_case == "patch_size":
                m_r41.vision_stem.patch_size = 8
            elif r41_case == "stride":
                m_r41.vision_stem.patch_embed.stride = (2, 2)
            elif r41_case == "kernel_size":
                m_r41.vision_stem.patch_embed.kernel_size = (2, 2)
            try:
                _validate_loaded_lmms_model(
                    m_r41, cfg_omit_vs, requested_semantic_mode=None, requested_semantic_proj_mode=None
                )
                raise AssertionError(f"R4-1 failed to reject omitted-cfg vision_stem.{r41_case} drift!")
            except ValueError:
                pass
        import numpy as _np_r4
        assert _require_strict_int(_np_r4.int64(4), "adv3") == 4
        try:
            _require_strict_int(_np_r4.array([4]), "adv3_arr")
            raise AssertionError("Adv 3 failed to reject 1-element numpy ndarray!")
        except ValueError:
            pass

    # B3: Fresh-subprocess upstream `lmms-eval` CLI bootstrap AND MODEL_REGISTRY_V2 resolution + instantiation!
    cli_probe = subprocess.run(
        [sys.executable, "-B", "-Werror", str(Path(__file__).resolve()), "--lmms-eval-cli", "--help"],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert cli_probe.returncode == 0 and "--model" in cli_probe.stdout, (
        f"Upstream lmms-eval CLI bootstrap failed: rc={cli_probe.returncode}, err={cli_probe.stderr[:400]}"
    )
    v2_probe_code = (
        f"import sys; sys.path.insert(0, {str(V67_DIR)!r}); "
        "import eval_vision_lmms_v67 as ev; "
        "from lmms_eval.models import get_model as gm_v2; "
        "cls = gm_v2('chord_v67_mm'); "
        "assert cls is ev.ChordV67LMMS; "
        "inst = cls.create_from_arg_string('preset=t4_nano,tokenizer=byte,vocab_size=260,image_size=32,device=cpu,allow_random_init=true'); "
        "assert isinstance(inst, ev.ChordV67LMMS); "
        "print('V2_RESOLVE_OK')"
    )
    v2_probe = subprocess.run(
        [sys.executable, "-B", "-Werror", "-c", v2_probe_code],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert v2_probe.returncode == 0 and "V2_RESOLVE_OK" in v2_probe.stdout, (
        f"B3 fresh-subprocess V2 registry resolve/instantiate failed: rc={v2_probe.returncode}, "
        f"out={v2_probe.stdout!r}, err={v2_probe.stderr[:400]!r}"
    )

    # B12c: Strict finite stdout JSON serializer rejects Inf/NaN (`1e999`)!
    try:
        _dump_json_strict({"bad": float("inf")})
        raise AssertionError("B12 failed to reject Inf in _dump_json_strict!")
    except ValueError:
        pass

    # B6_pareto: Validate Pareto sidecar JSON serialization & metrics
    pareto = adapter.pareto_sidecar()
    _assert_all_finite_json(pareto)
    assert pareto["lmms_eval_version"] == lmms_info["version"]
    assert pareto["total_images_processed"] >= 5
    assert pareto["visual_tokens_on_rail_per_image"] == 8
    assert pareto["dense_vit_visual_tokens_per_image"] == 64
    assert pareto["cert_valid_rate"] == 1.0 and pareto["tol_satisfied_rate"] == 1.0

    report["track_b"] = {
        "lmms_eval_version": lmms_info["version"],
        "registered_as_chord_v67_mm": True,
        "registry_v2_subprocess_resolve_ok": True,
        "lmms_eval_cli_bootstrap_ok": True,
        "b4_b5_b6_b7_b11_b12_b13_regressions_ok": True,
        "checkpoint_clos3_reload_and_guard_ok": True,
        "greedy_gen_kwargs_allowlist_ok": True,
        "all_8_preset_tasks_verified": all_preset_tasks,
        "loglikelihood_ref_err": ll_err,
        "generate_until_ok": True,
        "generate_until_multi_round_turns": len(mr_out[0]),
        "pareto_sidecar": pareto,
    }
    report["status"] = "PASS"
    return report


# =============================================================================
# 4. CLI Entrypoint (`--self-test`, `--mode vision_t4`, `--mode lmms_eval`)
# =============================================================================

def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--lmms-eval-cli":
        run_lmms_eval_cli(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description="Chord v6.7 Official Third-Party Vision (Track A) & lmms-eval (Track B) Harness"
    )
    parser.add_argument("--self-test", action="store_true", help="Run Track A + Track B CPU/GPU contract self-test")
    parser.add_argument(
        "--lmms-eval-cli",
        action="store_true",
        help="Bootstrap upstream `lmms_eval.__main__.cli_evaluate()` with `chord_v67_mm` pre-registered (pass as first flag)",
    )
    parser.add_argument(
        "--mode",
        choices=("vision_t4", "vision_scale", "lmms_eval"),
        default="vision_t4",
        help="Evaluation track to execute",
    )
    # Track A options
    parser.add_argument("--dataset", choices=SUPPORTED_VISION_DATASETS, default="imagenette")
    parser.add_argument("--data-root", type=str, default=str(Path.home() / ".cache" / "chord_vision_data"))
    parser.add_argument("--download", action="store_true", help="Allow torchvision official dataset download")
    parser.add_argument("--image-size", type=int, default=None, help="Input image resolution (Track A default: 224; Track B default: preset default)")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-steps", type=int, default=200)
    parser.add_argument("--eval-max-batches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--vis-dim", type=int, default=128)
    parser.add_argument("--vis-depth", type=int, default=2)
    parser.add_argument("--vis-heads", type=int, default=4)
    parser.add_argument("--rail-dim", type=int, default=256)
    parser.add_argument("--n-summary", type=int, default=8)
    parser.add_argument("--resolutions", type=int, nargs="+", default=list(DEFAULT_HIGHRES_SWEEP))
    parser.add_argument("--measure-max-res", type=int, default=None)
    parser.add_argument("--amp", action="store_true", help="Enable FP16 autocast on CUDA")
    # Track B options
    parser.add_argument("--suite", choices=sorted(LMMS_SUITE_PRESETS.keys()), default="mm_t4_smoke")
    parser.add_argument("--tasks", type=str, nargs="+", default=None, help="Explicit lmms-eval task names")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to ChordV67 checkpoint (.pt)")
    parser.add_argument("--preset", choices=sorted(CHORD_V67_MM_PRESETS.keys()), default="t4_nano")
    parser.add_argument("--semantic-mode", choices=("dense", "paged"), default=None)
    parser.add_argument("--semantic-proj-mode", choices=("dense", "clos3"), default=None)
    parser.add_argument("--tokenizer", type=str, default="gpt2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pareto-eps-tol", type=float, default=0.25)
    parser.add_argument("--pareto-low-rank", type=int, default=4)
    parser.add_argument("--pareto-audit-every-n", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--megakernel", action="store_true")
    parser.add_argument(
        "--allow-random-init",
        action="store_true",
        help="Explicitly permit randomly initialized Track B ChordV67 evaluation (smoke tests ONLY)",
    )
    # Shared options
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if args.self_test:
        res = self_test()
        if args.out:
            _write_json_atomic(Path(args.out), res)
        print(_dump_json_strict(res))
        return

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_path = Path(args.out) if args.out else None

    if args.mode == "vision_t4":
        eff_img_size = 224 if args.image_size is None else int(args.image_size)
        res = run_track_a_vision(
            dataset=args.dataset,
            data_root=args.data_root,
            image_size=eff_img_size,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            train_steps=args.train_steps,
            eval_max_batches=args.eval_max_batches,
            lr=args.lr,
            weight_decay=args.weight_decay,
            vis_dim=args.vis_dim,
            vis_depth=args.vis_depth,
            vis_heads=args.vis_heads,
            rail_dim=args.rail_dim,
            n_summary=args.n_summary,
            download=args.download,
            resolutions=tuple(args.resolutions),
            measure_max_res=args.measure_max_res,
            seed=args.seed,
            use_amp=args.amp,
            device=device,
        )
    elif args.mode == "vision_scale":
        max_grid = max(64, max(args.resolutions) // args.patch_size)

        def _mk_c() -> ChordVisionClassifierV67:
            return ChordVisionClassifierV67(
                num_classes=1000,
                patch_size=args.patch_size,
                max_grid=max_grid,
                vis_dim=args.vis_dim,
                vis_depth=args.vis_depth,
                vis_heads=args.vis_heads,
                rail_dim=args.rail_dim,
                fine_dim=args.vis_dim,
                n_summary=args.n_summary,
                use_cuda_scan=(device.type == "cuda"),
            )

        v_p = build_matched_vit_for_chord(_mk_c())
        v_kw = dict(
            num_classes=1000, patch_size=args.patch_size, max_grid=max_grid,
            dim=v_p.dim, depth=v_p.depth, n_heads=v_p.n_heads, mlp_ratio=v_p.mlp_ratio,
        )
        del v_p
        res = {
            "track": "A_highres_scaling_only",
            "highres_scaling_sweep": run_highres_scaling_sweep(
                _mk_c,
                lambda: DenseViTClassifier(**v_kw),
                device,
                resolutions=tuple(args.resolutions),
                measure_max_res=args.measure_max_res,
                batch_size=1,
                use_amp=args.amp,
            ),
        }
    else:
        res = run_track_b_lmms_eval(
            suite=args.suite if not args.tasks else None,
            tasks=args.tasks,
            pretrained=args.checkpoint,
            preset=args.preset,
            tokenizer=args.tokenizer,
            image_size=args.image_size,
            limit=args.limit,
            semantic_mode=args.semantic_mode,
            semantic_proj_mode=args.semantic_proj_mode,
            pareto_eps_tol=args.pareto_eps_tol,
            pareto_low_rank=args.pareto_low_rank if args.pareto_low_rank >= 0 else None,
            pareto_audit_every_n=args.pareto_audit_every_n,
            max_new_tokens=args.max_new_tokens,
            use_megakernel=args.megakernel,
            allow_random_init=args.allow_random_init,
            device=device,
            out_path=out_path,
        )

    if out_path is not None:
        _write_json_atomic(out_path, res)
    print(_dump_json_strict(res))


if __name__ == "__main__":
    main()
