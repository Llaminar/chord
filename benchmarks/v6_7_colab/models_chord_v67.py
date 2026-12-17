# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v6.7 Architecture: Strictly O(P) Linear Vision + Certified Low-Rank Page Moments +
Unified 3-Tier Adaptive Visual Memory + 100% AdamW-Free ATG Dual-Norm Training.

Strictly synchronized 1-to-1 with `Chord/ATGVisionAndUnifiedOptV67.lean` (Parts I–IV):
  1. `ChordV67(ChordV66)`:
     - Replaces `O(P^2)` `BidirectionalVisionStemV66` (`536,576` T2b params) with strictly `O(P)`
       `ChordVisionStemV67` (`172,032` exact T2b params -> exact **`1,364,556`** full T2b model
       params matching Lean `v67_chart_architecture_witness`, `-364,544` vs v6.6!).
     - Permanent Q30 rail safety cap `|rail_norm.weight| <= rail_gain_cap` (`0.04` -> 200x headroom).
     - `optimizer_param_groups(...)` builds 100% AdamW-free `ChordATGOptim` groups (`O6` = exact
       `5,458,224` persistent bytes vs `10,916,448` AdamW bytes).
  2. `SemanticEvidenceHeadV67(SemanticEvidenceHeadV66)` (zero extra parameters!):
     - **Workstream A1 (Geometry-Aware Training):** `compute_compactness_loss` directly minimizes
       within-page key variance `||k_i - kbar_p||_2^2` with an explicit inter-page repulsion
       anti-collapse regularizer (preventing Lean `compactnessLoss_trivial_collapse_witness`).
     - **Workstream A3 + A4 (Certified Low-Rank First-Order Page Moments):** Evaluates exact
       dense vs zero-order vs full first-order vs certified rank-`r` SVD factorized moments
       (`B_p in R^{dV x r}`, `A_p in R^{dK x r}`, spectral residual `eta_r = sigma_{r+1}(C_p)`),
       verifying `paged_lowRankFirstOrder_retrieval_cert` (`<= (2 M E_cosh + tau ||q|| E_eta) / Z^{(1)}`)
       and exact scalar storage economics (`64x64, m=16`: `2,048` raw vs `4,096` full cov vs
       `512` rank-4 vs `1,024` rank-8).
     - **Unified 3-Tier Adaptive Visual Memory (`Tier 0 -> Tier 1 V8 -> Tier 2 V7`):**
       Executes `Adaptive3TierVisualMemory` directly on trained `ChordV67` visual keys/values.
  3. `estimate_forward_macs_v67(...)`:
     - Exact Clos-3 (`b1, b2, b3` -> `max(in, out) * (2a + b)` MACs/token) + full vision stem
       (`O(P)` `ChordVisionStemV67` vs `O(P^2)` `BidirectionalVisionStemV66`) + backbone MAC
       estimator (fixing the v6.6 `hasattr(lin, "legs")` fallback bug!).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
V61_DIR = REPO_ROOT / "benchmarks" / "v6_1_colab"
V65_DIR = REPO_ROOT / "benchmarks" / "v6_5_colab"
V66_DIR = REPO_ROOT / "benchmarks" / "v6_6_colab"
V67_DIR = Path(__file__).resolve().parent
for _d in (V61_DIR, V65_DIR, V66_DIR, V67_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402


# ---------------- 1. SemanticEvidenceHeadV67 (Workstream A + Certified Low-Rank Moments + Part V Clos-3) ----------------


def _proj_dtype(mod: nn.Module, fallback: torch.dtype) -> torch.dtype:
    """Return working parameter dtype for dense `nn.Linear`, `ClosMonarchLinear`, or `_BiasedClosMonarchLinear`."""
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.dtype
    for p in mod.parameters():
        return p.dtype
    return fallback


class _BiasedClosMonarchLinear(nn.Module):
    """3-factor Clos-Monarch projection with learnable output bias (Lean Part V §V.1 `fusion_in`)."""

    def __init__(self, in_features: int, out_features: int, factors: int = 3):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.proj: v62.ClosMonarchLinear = (
            vis67.FusedClos3Linear(in_features, out_features, factors=3)
            if int(factors) == 3
            else v62.ClosMonarchLinear(in_features, out_features, factors=factors)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and type(self.proj) in (v62.ClosMonarchLinear, vis67.FusedClos3Linear)
            and int(self.proj.factors) == 3
            and self.proj.b3 is not None
            and "forward" not in self.proj.__dict__
            and not self.proj._forward_hooks
            and not self.proj._forward_pre_hooks
            and not self.proj._backward_hooks
            and not self.proj._backward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_backward_hooks
            and not nn.modules.module._global_backward_pre_hooks
            and bool(getattr(self.proj, "use_cuda_ext", True))
        ):
            y_fused = vis67._try_fused_clos3_linear(self.proj, x, bias=self.bias, use_cuda_ext=True)
            if y_fused is not None:
                return y_fused
        y = self.proj(x)
        return y + self.bias.to(dtype=y.dtype)


def _make_clos3_proj(in_features: int, out_features: int, *, bias: bool = False) -> nn.Module:
    """Construct exact 3-factor Clos-Monarch projection (1-pass SMEM fused on CUDA, fail-closed if non-integral)."""
    if bias:
        return _BiasedClosMonarchLinear(in_features, out_features, factors=3)
    return vis67.FusedClos3Linear(in_features, out_features, factors=3)


def _apply_proj_fp32_checked(mod: nn.Module, x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply projection in explicit FP32, isolating per-leg nonfinite intermediates BEFORE backward (closes #10!).

    Returns `(out_f32 [..., out_features], row_all_fin [...])` where any token row overflowing at
    leg 1, leg 2, or leg 3 is zeroed BEFORE entering subsequent legs so invisible future records
    can NEVER save `Inf`/`NaN` intermediates that poison shared `b2`/`b3` gradients!
    """
    lead_shape = x_f32.shape[:-1]
    if isinstance(mod, nn.Linear):
        w = mod.weight.float()
        b = mod.bias.float() if mod.bias is not None else None
        out = F.linear(x_f32, w, b)
        fin = torch.isfinite(out).all(dim=-1)
        return torch.where(fin.unsqueeze(-1), out, torch.zeros_like(out)), fin
    if isinstance(mod, _BiasedClosMonarchLinear):
        y, fin_p = _apply_proj_fp32_checked(mod.proj, x_f32)
        out = y + mod.bias.float()
        fin = fin_p & torch.isfinite(out).all(dim=-1)
        return torch.where(fin.unsqueeze(-1), out, torch.zeros_like(out)), fin
    if isinstance(mod, v62.ClosMonarchLinear):
        a, b = mod.a, mod.b
        n_tok = 1
        for s in lead_shape:
            n_tok *= int(s)
        if n_tok == 0:
            out = x_f32.new_empty((*lead_shape, mod.out_features), dtype=torch.float32)
            return out, torch.ones(lead_shape, device=x_f32.device, dtype=torch.bool)
        y = x_f32.reshape(n_tok, mod.in_features // (a * b), b, a).permute(1, 2, 0, 3)  # [M_in, b, T, a]
        y1 = y @ mod.b1.float().mT
        fin1 = torch.isfinite(y1).all(dim=(0, 1, 3))  # [T]
        y1_s = torch.where(fin1.view(1, 1, n_tok, 1), y1, torch.zeros_like(y1))
        y2 = (y1_s.transpose(1, 3) @ mod.b2.float().mT).transpose(1, 3)
        fin2 = fin1 & torch.isfinite(y2).all(dim=(0, 1, 3))
        y2_s = torch.where(fin2.view(1, 1, n_tok, 1), y2, torch.zeros_like(y2))
        if mod.b3 is not None:
            y3 = y2_s @ mod.b3.float().mT
        elif mod.h_out is not None:
            y3 = y2_s @ mod.h_out.to(device=y2_s.device, dtype=torch.float32).mT
        else:
            y3 = y2_s
        fin3 = fin2 & torch.isfinite(y3).all(dim=(0, 1, 3))
        y3_s = torch.where(fin3.view(1, 1, n_tok, 1), y3, torch.zeros_like(y3))
        if mod.in_features > mod.out_features:
            y3_s = y3_s.sum(0, keepdim=True)
        out = y3_s.permute(2, 0, 1, 3).reshape(*lead_shape, mod.out_features)
        fin = fin3.reshape(lead_shape) & torch.isfinite(out).all(dim=-1)
        return torch.where(fin.unsqueeze(-1), out, torch.zeros_like(out)), fin
    out = mod(x_f32).float()
    fin = torch.isfinite(out).all(dim=-1)
    return torch.where(fin.unsqueeze(-1), out, torch.zeros_like(out)), fin


def _apply_proj_fp32(mod: nn.Module, x_f32: torch.Tensor) -> torch.Tensor:
    """Apply `nn.Linear`, `ClosMonarchLinear`, or `_BiasedClosMonarchLinear` in explicit FP32 (autocast-safe)."""
    out, _ = _apply_proj_fp32_checked(mod, x_f32)
    return out


def _chord_v67_root_pre_load_hook(
    module: nn.Module,
    state_dict: dict,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
) -> None:
    """Picklable root pre-load hook delegating to shared alias-aware atomic preflight + stem rail_norm checks (closes R6-7, R2-2, R7-4a & Adv F!)."""
    eff_strict = vis67._effective_preflight_strict(strict)
    vis67._reject_assign_metadata(state_dict, prefix, local_metadata, "ChordV67")
    vs = getattr(module, "vision_stem", None)
    if vs is not None and isinstance(vs, vis67.ChordVisionStemV67):
        vis67._vision_stem_pre_load_hook(
            vs, state_dict, f"{prefix}vision_stem.", local_metadata, eff_strict, missing_keys, unexpected_keys, error_msgs
        )
    vis67._preflight_module_state_dict(module, state_dict, prefix, eff_strict, "ChordV67", local_metadata=local_metadata)
    vis67._tx_begin_root_backup(module, "ChordV67")


def build_canonical_visual_page_ids(
    doc_id: torch.Tensor,    # [B, P] int64
    event_id: torch.Tensor,  # [B, P] int64
    tile_size: int = 4,
    *,
    grid_hw: tuple[int, int] | None = None,
    pos_yx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Canonical `(doc_id, event_id, spatial_tile)` page assignment shared across training & evaluation (closes B4 #10).

    Resolves exact rectangular 2D grids via explicit `grid_hw` or stem-generated `pos_yx`
    (supporting both single-image AND multi-image concatenated `FineEvidenceMemory` segments!),
    and splits further by `(doc_id, event_id)` via stable lexicographic sort so records from
    distinct documents or distinct visible events NEVER merge into a shared centroid.

    Returns `(page_ids [B, P], perm [B, P], grp_s [B, P], n_spatial_tiles)`.
    """
    device = doc_id.device
    b, p_cnt = doc_id.shape
    if p_cnt == 0:
        empty = torch.empty((b, 0), dtype=torch.int64, device=device)
        return empty, empty, empty, 0

    doc_bp = doc_id.to(torch.int64)
    ev_bp = event_id.to(torch.int64)

    # 1. Resolve spatial tile IDs: explicit `grid_hw`, single-grid `pos_yx`, multi-segment `pos_yx`, or fallback
    tid_bp: torch.Tensor | None = None
    n_spatial_tiles = 0
    if grid_hw is not None:
        tile_ids, n_spatial_tiles = vis67.partition_visual_tiles(
            p_cnt, tile_size, device=device, grid_hw=grid_hw
        )
        tid_bp = tile_ids.unsqueeze(0).expand(b, p_cnt)
    else:
        all_same_pos = (
            pos_yx is not None
            and (
                pos_yx.ndim != 3
                or b <= 1
                or pos_yx.stride(0) == 0
                or bool(torch.equal(pos_yx, pos_yx[:1].expand_as(pos_yx)))
            )
        )
        inferred_global = (
            vis67.infer_grid_hw_from_pos_yx(pos_yx, p_cnt)
            if (pos_yx is not None and all_same_pos)
            else None
        )
        if inferred_global is not None:
            tile_ids, n_spatial_tiles = vis67.partition_visual_tiles(
                p_cnt, tile_size, device=device, grid_hw=inferred_global
            )
            tid_bp = tile_ids.unsqueeze(0).expand(b, p_cnt)
        elif pos_yx is not None and pos_yx.ndim == 3 and pos_yx.size(0) == b and pos_yx.size(1) == p_cnt:
            # Multi-image concatenated `FineEvidenceMemory`: infer exact 2D grid per contiguous `(doc, ev)` segment!
            tids_rows: list[torch.Tensor] = []
            any_seg_inferred = False
            max_row_tiles = 0
            for bi in range(b):
                d_row = doc_bp[bi]
                e_row = ev_bp[bi]
                chg = torch.ones((p_cnt,), dtype=torch.bool, device=device)
                if p_cnt > 1:
                    chg[1:] = (d_row[1:] != d_row[:-1]) | (e_row[1:] != e_row[:-1])
                starts = torch.nonzero(chg, as_tuple=False).flatten().tolist()
                starts.append(p_cnt)
                row_tids = torch.empty((p_cnt,), dtype=torch.int64, device=device)
                row_tile_total = 0
                for s0, s1 in zip(starts[:-1], starts[1:]):
                    seg_len = int(s1 - s0)
                    seg_hw = vis67.infer_grid_hw_from_pos_yx(pos_yx[bi, s0:s1], seg_len)
                    if seg_hw is not None:
                        any_seg_inferred = True
                        seg_tids, seg_nt = vis67.partition_visual_tiles_2d(
                            seg_hw[0], seg_hw[1], tile_size, device=device
                        )
                    else:
                        seg_tids, seg_nt = vis67.partition_visual_tiles(seg_len, tile_size, device=device)
                    row_tids[s0:s1] = seg_tids
                    row_tile_total += int(seg_nt)
                tids_rows.append(row_tids)
                if row_tile_total > max_row_tiles:
                    max_row_tiles = row_tile_total
            if any_seg_inferred:
                tid_bp = torch.stack(tids_rows, dim=0)
                n_spatial_tiles = int(max_row_tiles)
        if tid_bp is None:
            tile_ids, n_spatial_tiles = vis67.partition_visual_tiles(p_cnt, tile_size, device=device)
            tid_bp = tile_ids.unsqueeze(0).expand(b, p_cnt)

    p1 = torch.argsort(tid_bp, dim=1, stable=True)
    ev1 = torch.gather(ev_bp, 1, p1)
    p2 = torch.gather(p1, 1, torch.argsort(ev1, dim=1, stable=True))
    doc2 = torch.gather(doc_bp, 1, p2)
    perm = torch.gather(p2, 1, torch.argsort(doc2, dim=1, stable=True))

    s_doc = torch.gather(doc_bp, 1, perm)
    s_ev = torch.gather(ev_bp, 1, perm)
    s_tid = torch.gather(tid_bp, 1, perm)
    is_new = torch.ones((b, p_cnt), dtype=torch.bool, device=device)
    if p_cnt > 1:
        is_new[:, 1:] = (
            (s_doc[:, 1:] != s_doc[:, :-1])
            | (s_ev[:, 1:] != s_ev[:, :-1])
            | (s_tid[:, 1:] != s_tid[:, :-1])
        )
    grp_s = is_new.to(torch.int64).cumsum(dim=1) - 1  # [B, P] contiguous sorted group IDs
    page_ids = torch.empty_like(grp_s)
    page_ids.scatter_(1, perm, grp_s)
    return page_ids, perm, grp_s, int(n_spatial_tiles)


class SemanticEvidenceHeadV67(v66.SemanticEvidenceHeadV66):
    """Upgraded Semantic Evidence Head adding Workstream A1 (GAT compactness), Workstream A3/A4
    (certified low-rank first-order page moments), Unified 3-Tier Adaptive Visual Memory, and
    Lean Part V §V.1 `semantic_proj_mode="dense" | "clos3"`:
      - `"dense"` (default): exact `459,528` T2b params (0 extra params vs `SemanticEvidenceHeadV66`).
      - `"clos3"` (Lean `clos3SemanticHeadParams`): replaces `wq, wk_rail, wv_rail, wk_fine, wv_fine,
        fusion_in, fusion_out` with 3-factor `ClosMonarchLinear` -> exact `90,888` T2b params
        (`5.06x` smaller at `d=256`, `14.89x` smaller at `d=2048`!) and exact `4,694,016` T2b proj MACs.
    """

    def __init__(
        self,
        rail_dim: int,
        fine_dim: int = 128,
        k_reads: int = 4,
        d_mem: int = 64,
        init_tau: float = 8.0,
        init_null_logit: float = 0.0,
        page_size: int = 16,
        open_pages: int = 4,
        include_rail_memory: bool = True,
        semantic_proj_mode: str = "dense",
    ):
        if semantic_proj_mode not in ("dense", "clos3"):
            raise ValueError(
                f"semantic_proj_mode must be 'dense' or 'clos3', got {semantic_proj_mode!r}"
            )
        super().__init__(
            rail_dim=rail_dim,
            fine_dim=fine_dim,
            k_reads=k_reads,
            d_mem=d_mem,
            init_tau=init_tau,
            init_null_logit=init_null_logit,
            page_size=page_size,
            open_pages=open_pages,
            include_rail_memory=include_rail_memory,
        )
        self.semantic_proj_mode = str(semantic_proj_mode)
        if self.semantic_proj_mode == "clos3":
            kd = int(k_reads) * int(d_mem)
            fus_in = int(rail_dim) + kd
            fus_hid = max(int(rail_dim), kd)
            self.wq = _make_clos3_proj(int(rail_dim), kd, bias=False)
            self.wk_rail = _make_clos3_proj(int(rail_dim), kd, bias=False)
            self.wv_rail = _make_clos3_proj(int(rail_dim), kd, bias=False)
            self.wk_fine = _make_clos3_proj(int(fine_dim), kd, bias=False)
            self.wv_fine = _make_clos3_proj(int(fine_dim), kd, bias=False)
            self.fusion_in = _make_clos3_proj(fus_in, fus_hid, bias=True)
            self.fusion_out = _make_clos3_proj(fus_hid, int(rail_dim), bias=False)
            # Zero ONLY leg `b3` of `fusion_out` while keeping `b1, b2` orthogonal: preserves exact
            # Step-0 zero fusion (`terminalFusedLogits_zero_fusion`) WITH nonzero Step-0 grad into `b3`!
            with torch.no_grad():
                if isinstance(self.fusion_out, v62.ClosMonarchLinear):
                    assert self.fusion_out.b3 is not None
                    self.fusion_out.b3.zero_()
                elif isinstance(self.fusion_out, nn.Linear):
                    nn.init.zeros_(self.fusion_out.weight)

    def _build_memory(
        self,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        *,
        rail_nonfin: torch.Tensor | None = None,
        return_nonfin: bool = False,
    ) -> tuple:
        if (
            self.semantic_proj_mode == "dense"
            and isinstance(self.wk_fine, nn.Linear)
            and isinstance(self.wk_rail, nn.Linear)
        ):
            return super()._build_memory(
                h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=return_nonfin
            )
        b, n, _ = h_full.shape
        k_parts, v_parts, d_parts, e_parts, val_parts, nf_parts = [], [], [], [], [], []
        n_fine = 0

        if meta.fine_mem is not None and meta.fine_mem.feats.size(1) > 0:
            fm = meta.fine_mem
            m_f = fm.feats.size(1)
            n_fine = m_f
            f_val_b = fm.valid.bool()
            f_cast = fm.feats.to(_proj_dtype(self.wk_fine, h_full.dtype))
            f_fin_b = torch.isfinite(fm.feats).all(dim=-1) & torch.isfinite(f_cast).all(dim=-1)
            if fm.pos_yx is not None:
                p_cast = fm.pos_yx.to(_proj_dtype(self.fine_pos_proj, h_full.dtype))
                p_fin_b = torch.isfinite(fm.pos_yx).all(dim=-1) & torch.isfinite(p_cast).all(dim=-1)
            else:
                p_cast = None
                p_fin_b = torch.ones_like(f_fin_b)
            f_clean_mask = f_val_b & f_fin_b & p_fin_b
            f_clean_u = f_clean_mask.unsqueeze(-1)
            f_in = torch.where(f_clean_u, f_cast, torch.zeros_like(f_cast))
            # Execute Clos-3 projections in checked FP32 so intermediate FP16 leg overflow never leaks NaN grads (closes #10!)
            kf_f32, kf_leg_fin = _apply_proj_fp32_checked(self.wk_fine, f_in.float())
            if p_cast is not None:
                p_in = torch.where(f_clean_u, p_cast, torch.zeros_like(p_cast))
                pos_f32, pos_leg_fin = _apply_proj_fp32_checked(self.fine_pos_proj, p_in.float())
                kf_f32 = kf_f32 + pos_f32
                kf_leg_fin = kf_leg_fin & pos_leg_fin
            vf_f32, vf_leg_fin = _apply_proj_fp32_checked(self.wv_fine, f_in.float())
            kf_fin = kf_leg_fin & torch.isfinite(kf_f32).all(dim=-1)
            vf_fin = vf_leg_fin & torch.isfinite(vf_f32).all(dim=-1)
            f_proj_fin = kf_fin & vf_fin
            kf_safe = torch.where(f_proj_fin.unsqueeze(-1), kf_f32, torch.zeros_like(kf_f32))
            vf_safe = torch.where(f_proj_fin.unsqueeze(-1), vf_f32, torch.zeros_like(vf_f32))
            kf = v66._safe_l2_normalize(kf_safe.view(b, m_f, self.k_reads, self.d_mem), eps=1e-6)
            vf = v66._safe_soft_ball(vf_safe.view(b, m_f, self.k_reads, self.d_mem))
            k_parts.append(kf)
            v_parts.append(vf)
            d_parts.append(fm.doc_id.to(torch.int64))
            e_parts.append(fm.event_id.to(torch.int64))
            val_parts.append(f_val_b)
            nf_parts.append(f_val_b & (~(f_fin_b & p_fin_b & f_proj_fin)))

        if self.include_rail_memory and n > 0:
            h_cast = h_full.to(_proj_dtype(self.wk_rail, h_full.dtype))
            h_fin_b = torch.isfinite(h_full).all(dim=-1) & torch.isfinite(h_cast).all(dim=-1)
            if rail_nonfin is not None:
                h_fin_b = h_fin_b & (~rail_nonfin.bool())
            h_in = torch.where(h_fin_b.unsqueeze(-1), h_cast, torch.zeros_like(h_cast))
            kr_f32, kr_leg_fin = _apply_proj_fp32_checked(self.wk_rail, h_in.float())
            vr_f32, vr_leg_fin = _apply_proj_fp32_checked(self.wv_rail, h_in.float())
            r_proj_fin = (
                kr_leg_fin
                & vr_leg_fin
                & torch.isfinite(kr_f32).all(dim=-1)
                & torch.isfinite(vr_f32).all(dim=-1)
            )
            kr_safe = torch.where(r_proj_fin.unsqueeze(-1), kr_f32, torch.zeros_like(kr_f32))
            vr_safe = torch.where(r_proj_fin.unsqueeze(-1), vr_f32, torch.zeros_like(vr_f32))
            kr = v66._safe_l2_normalize(kr_safe.view(b, n, self.k_reads, self.d_mem), eps=1e-6)
            vr = v66._safe_soft_ball(vr_safe.view(b, n, self.k_reads, self.d_mem))
            k_parts.append(kr)
            v_parts.append(vr)
            d_parts.append(meta.doc_id.to(torch.int64))
            e_parts.append(meta.event_id.to(torch.int64))
            val_parts.append(torch.ones((b, n), dtype=torch.bool, device=h_full.device))
            nf_parts.append(~(h_fin_b & r_proj_fin))

        if not k_parts:
            empty_k = h_full.new_zeros((b, 0, self.k_reads, self.d_mem), dtype=torch.float32)
            empty_i = h_full.new_zeros((b, 0), dtype=torch.int64)
            empty_b = h_full.new_zeros((b, 0), dtype=torch.bool)
            if return_nonfin:
                return empty_k, empty_k, empty_i, empty_i, empty_b, 0, empty_b
            return empty_k, empty_k, empty_i, empty_i, empty_b, 0

        k_cat = torch.cat(k_parts, dim=1)
        v_cat = torch.cat(v_parts, dim=1)
        d_cat = torch.cat(d_parts, dim=1)
        e_cat = torch.cat(e_parts, dim=1)
        val_cat = torch.cat(val_parts, dim=1)
        nf_cat = torch.cat(nf_parts, dim=1)
        if return_nonfin:
            return k_cat, v_cat, d_cat, e_cat, val_cat, n_fine, nf_cat
        if bool(nf_cat.any().item()):
            nf_u = nf_cat.unsqueeze(-1).unsqueeze(-1)
            nan_k = torch.full_like(k_cat, float("nan"))
            k_cat = torch.where(nf_u, nan_k, k_cat)
            v_cat = torch.where(nf_u, nan_k, v_cat)
        return k_cat, v_cat, d_cat, e_cat, val_cat, n_fine

    def forward(
        self,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        positions=None,
        mode: str = "dense",
        return_aux: bool = False,
        page_size: int | None = None,
        open_pages: int | None = None,
        *,
        rail_nonfin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        if (
            self.semantic_proj_mode == "dense"
            and isinstance(self.wq, nn.Linear)
            and isinstance(self.fusion_in, nn.Linear)
        ):
            return super().forward(
                h_full,
                meta,
                positions=positions,
                mode=mode,
                return_aux=return_aux,
                page_size=page_size,
                open_pages=open_pages,
                rail_nonfin=rail_nonfin,
            )
        if mode not in ("dense", "paged"):
            raise ValueError(f"semantic mode must be 'dense' or 'paged', got {mode!r}")
        if meta.fine_mem is not None:
            v66._verify_fine_mem_seal(meta.fine_mem)
        b, n, _ = h_full.shape
        h_sel = v66._select_v66(h_full, positions)
        squeezed = h_sel.ndim == 2
        h_sel_q = h_sel.unsqueeze(1) if squeezed else h_sel
        if b == 0 or n == 0 or h_sel_q.size(1) == 0:
            return h_sel, ({} if return_aux else None)

        q_doc = v66._select_v66(meta.doc_id.to(torch.int64), positions)
        q_ev = v66._select_v66(meta.event_id.to(torch.int64), positions)
        if q_doc.ndim == 1:
            q_doc = q_doc.unsqueeze(1)
            q_ev = q_ev.unsqueeze(1)

        with v66._autocast_disabled(h_full.device):
            k_mem, v_mem, m_doc, m_ev, m_valid, n_fine, mem_nonfin = self._build_memory(
                h_full, meta, rail_nonfin=rail_nonfin, return_nonfin=True
            )
            h_sel_cast = h_sel_q.to(_proj_dtype(self.wq, h_full.dtype))
            h_sel_fin = torch.isfinite(h_sel_q).all(dim=-1) & torch.isfinite(h_sel_cast).all(dim=-1)
            if rail_nonfin is not None:
                rn_sel = v66._select_v66(rail_nonfin.bool(), positions)
                if rn_sel.ndim == 1:
                    rn_sel = rn_sel.unsqueeze(1)
                h_sel_fin = h_sel_fin & (~rn_sel)
            h_sel_clean = torch.where(h_sel_fin.unsqueeze(-1), h_sel_q, torch.zeros_like(h_sel_q))
            h_sel_cast_clean = torch.where(h_sel_fin.unsqueeze(-1), h_sel_cast, torch.zeros_like(h_sel_cast))
            q_proj_f32, q_leg_fin = _apply_proj_fp32_checked(self.wq, h_sel_cast_clean.float())
            q_proj_fin = q_leg_fin & torch.isfinite(q_proj_f32).all(dim=-1)
            h_sel_fin = h_sel_fin & q_proj_fin
            q_proj_safe = torch.where(q_proj_fin.unsqueeze(-1), q_proj_f32, torch.zeros_like(q_proj_f32))
            q_norm = v66._safe_l2_normalize(q_proj_safe.view(b, h_sel_q.size(1), self.k_reads, self.d_mem), eps=1e-6)

            vis_mask = (
                m_valid.unsqueeze(1)
                & (m_doc.unsqueeze(1) == q_doc.unsqueeze(2))
                & (m_ev.unsqueeze(1) <= q_ev.unsqueeze(2))
            )

            aux: dict | None = None
            if mode == "dense":
                reads_clean, w_mem, q_bad_bkq = self.retrieve_dense(
                    q_norm, k_mem, v_mem, vis_mask,
                    need_weights=bool(return_aux),
                    mem_nonfin_bm=mem_nonfin,
                    return_bad_mask=True,
                )
                q_bad_bkq = q_bad_bkq | (~h_sel_fin).unsqueeze(1)
                if return_aux:
                    if bool(q_bad_bkq.any().item()) and w_mem.numel() > 0:
                        w_mem = torch.where(q_bad_bkq.unsqueeze(-1), torch.full_like(w_mem, float("nan")), w_mem)
                    aux = {"weights": w_mem, "n_fine": n_fine, "vis_mask": vis_mask.detach().clone()}
            else:
                reads_clean, cert_info, q_bad_bkq = self.retrieve_paged(
                    q_norm, k_mem, v_mem, vis_mask,
                    page_size=page_size, open_pages=open_pages,
                    mem_nonfin_bm=mem_nonfin,
                    return_bad_mask=True,
                    need_cert=bool(return_aux),
                )
                q_bad_bkq = q_bad_bkq | (~h_sel_fin).unsqueeze(1)
                if return_aux:
                    aux = {"cert": cert_info, "n_fine": n_fine, "vis_mask": vis_mask.detach().clone()}

            q_bad_bq = q_bad_bkq.any(dim=1) | (~h_sel_fin)
            fus_raw = torch.cat((h_sel_clean.float(), reads_clean.reshape(b, h_sel_q.size(1), -1)), dim=-1)
            fus_in = fus_raw.to(_proj_dtype(self.fusion_in, h_full.dtype))
            fus_in_fin = torch.isfinite(fus_raw).all(dim=-1) & torch.isfinite(fus_in).all(dim=-1)
            fus_in_safe = torch.where(fus_in_fin.unsqueeze(-1), fus_in, torch.zeros_like(fus_in))
            pre, pre_leg_fin = _apply_proj_fp32_checked(self.fusion_in, fus_in_safe.float())
            pre_fin = pre_leg_fin & torch.isfinite(pre).all(dim=-1)
            pre_safe = torch.where(pre_fin.unsqueeze(-1), pre, torch.zeros_like(pre))
            dh_mid = F.silu(pre_safe)
            dh_mid_fin = pre_fin & torch.isfinite(dh_mid).all(dim=-1)
            dh_mid_safe = torch.where(dh_mid_fin.unsqueeze(-1), dh_mid, torch.zeros_like(dh_mid))
            delta_h, dh_leg_fin = _apply_proj_fp32_checked(self.fusion_out, dh_mid_safe.float())
            dh_fin = dh_leg_fin & torch.isfinite(delta_h).all(dim=-1)
            q_bad_bq = q_bad_bq | (~(fus_in_fin & dh_mid_fin & dh_fin))
            delta_h_safe = torch.where(dh_fin.unsqueeze(-1), delta_h, torch.zeros_like(delta_h))
            out_f32 = h_sel_clean.float() + delta_h_safe
            out = out_f32.to(h_full.dtype)
            out_fin = torch.isfinite(out_f32).all(dim=-1) & torch.isfinite(out).all(dim=-1)
            q_bad_bq = q_bad_bq | (~out_fin)
            if bool(q_bad_bq.any().item()):
                out = torch.where(q_bad_bq.unsqueeze(-1), torch.full_like(out, float("nan")), out)
        if squeezed:
            out = out.squeeze(1)
        return out, aux

    def compute_compactness_loss(
        self,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        *,
        tile_size: int = 4,
        anti_collapse_weight: float = 0.1,
        return_stats: bool = True,
        grid_hw: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Workstream A1 Geometry-Aware Training loss minimizing exact Lean `L_compact` (closes B4 #10).

        Computes the exact Lean record-mass-weighted dispersion objective (`L:344-355`):
          `L_compact = (sum_{b, p, r} sum_{i in p} valid_{b,i} * ||k_{b,i,r} - kbar_{b,p,r}||_2^2)
                       / (sum_{b, i} valid_{b,i} * K_read)`
        over canonical spatial tiles (`vis67.partition_visual_tiles`, exact rectangular grid via
        `grid_hw` or `fm.pos_yx`) FURTHER split by `(doc_id, event_id)` so keys from distinct
        documents or events never share a page centroid. Invalid and nonfinite features/coordinates
        are sanitized BEFORE projection so masked NaNs never contaminate gradients.

        Optional `anti_collapse_weight` adds a practical inter-page centroid repulsion regularizer
        `E_{p != p', same (doc, ev)}[exp(-2 ||kbar_p - kbar_{p'}||_2^2)]` (reported separately as
        `anti_collapse` in stats; note that exact collapse is a stationary point of `exp(-2 d^2)`,
        so this term acts as a soft repulsor away from collapse rather than an infinite barrier).
        Zero GPU->CPU syncs when `return_stats=False` and `grid_hw` is provided (or `pos_yx is None`).
        """
        device = h_full.device
        if meta.fine_mem is None or meta.fine_mem.feats.size(1) == 0:
            zero = (
                (h_full.sum() * 0.0).float()
                if h_full.requires_grad
                else h_full.new_zeros((), dtype=torch.float32)
            )
            return zero, {"compact_r2": 0.0, "mean_page_radius": 0.0, "anti_collapse": 0.0}

        fm = meta.fine_mem
        b, p_cnt, _ = fm.feats.shape
        doc_bp = fm.doc_id.to(torch.int64)
        ev_bp = fm.event_id.to(torch.int64)
        _page_ids, perm, grp_s, _k_tiles = build_canonical_visual_page_ids(
            doc_bp, ev_bp, tile_size=tile_size, grid_hw=grid_hw, pos_yx=fm.pos_yx
        )

        # Execute compactness projections in explicit FP32 with autocast disabled so finite FP32
        # features (e.g. 1e10 under CPU/CUDA FP16 autocast) never overflow to nonfinite weight grads (closes B4!).
        with v66._autocast_disabled(device):
            f_val = fm.valid.bool()
            f_f32 = fm.feats.float()
            f_fin = torch.isfinite(fm.feats).all(dim=-1) & torch.isfinite(f_f32).all(dim=-1)
            if fm.pos_yx is not None:
                p_f32 = fm.pos_yx.float()
                p_fin = torch.isfinite(fm.pos_yx).all(dim=-1) & torch.isfinite(p_f32).all(dim=-1)
            else:
                p_f32 = None
                p_fin = torch.ones_like(f_fin)
            in_clean = f_val & f_fin & p_fin
            in_clean_u = in_clean.unsqueeze(-1)
            f_in = torch.where(in_clean_u, f_f32, torch.zeros_like(f_f32))
            kf_raw, kf_fin = _apply_proj_fp32_checked(self.wk_fine, f_in)
            if p_f32 is not None:
                p_in = torch.where(in_clean_u, p_f32, torch.zeros_like(p_f32))
                kp_raw, kp_fin = _apply_proj_fp32_checked(self.fine_pos_proj, p_in)
                kf_raw = kf_raw + kp_raw
                proj_fin = kf_fin & kp_fin & torch.isfinite(kf_raw).all(dim=-1)
            else:
                proj_fin = kf_fin & torch.isfinite(kf_raw).all(dim=-1)
            eff_valid = in_clean & proj_fin  # [B, P]
            kf_safe = torch.where(eff_valid.unsqueeze(-1), kf_raw, torch.zeros_like(kf_raw))
            kf = v66._safe_l2_normalize(kf_safe.view(b, p_cnt, self.k_reads, self.d_mem), eps=1e-6)

            s_doc = torch.gather(doc_bp, 1, perm)
            s_ev = torch.gather(ev_bp, 1, perm)
            s_val = torch.gather(eff_valid, 1, perm).float()  # [B, P]
            perm_4d = perm[:, :, None, None].expand(b, p_cnt, self.k_reads, self.d_mem)
            kf_s = torch.gather(kf, 1, perm_4d)  # [B, P, K_read, d_mem]
            grp_4d = grp_s[:, :, None, None].expand(b, p_cnt, self.k_reads, self.d_mem)

            g_cnt = torch.zeros((b, p_cnt), dtype=torch.float32, device=device).scatter_add_(1, grp_s, s_val)
            # Detached per-group valid-key anchor eliminates FP32 summation drift -> exact 0.0 radius on identical keys!
            pos_idx = torch.arange(p_cnt, dtype=torch.int64, device=device).unsqueeze(0).expand(b, p_cnt)
            valid_pos = torch.where(s_val > 0.0, pos_idx, torch.full_like(pos_idx, -1))
            g_ref_idx = torch.full((b, p_cnt), -1, dtype=torch.int64, device=device)
            g_ref_idx.scatter_reduce_(1, grp_s, valid_pos, reduce="amax", include_self=True)
            g_ref_safe = g_ref_idx.clamp_min(0)[:, :, None, None].expand(b, p_cnt, self.k_reads, self.d_mem)
            g_anchor = torch.gather(kf_s.detach(), 1, g_ref_safe) * (g_ref_idx >= 0).float()[:, :, None, None]
            anchor_s = torch.gather(g_anchor, 1, grp_4d)
            kf_centered = kf_s - anchor_s

            g_sum = torch.zeros((b, p_cnt, self.k_reads, self.d_mem), dtype=torch.float32, device=device).scatter_add_(
                1, grp_4d, kf_centered * s_val[:, :, None, None]
            )
            g_bar_centered = g_sum / g_cnt.clamp_min(1.0)[:, :, None, None]  # [B, P, K_read, d_mem]
            g_bar = g_anchor + g_bar_centered  # [B, P, K_read, d_mem]

            kbar_centered_s = torch.gather(g_bar_centered, 1, grp_4d)
            diff = kf_centered - kbar_centered_s
            sq_dist = (diff * diff).sum(dim=-1)  # [B, P, K_read]

            # Exact Lean L_compact: total valid-weighted squared dispersion / total valid mass (keeps singletons!)
            total_valid_mass = (s_val.sum() * float(self.k_reads)).clamp_min(1.0)
            l_compact = (sq_dist * s_val.unsqueeze(-1)).sum() / total_valid_mass

            # Practical anti-collapse repulsion between distinct active pages within the SAME (doc_id, event_id)
            l_sep = l_compact * 0.0
            if anti_collapse_weight > 0.0 and p_cnt >= 2:
                m_sep = min(p_cnt, 64)
                g_doc = torch.full((b, p_cnt), -1, dtype=torch.int64, device=device)
                g_ev = torch.full((b, p_cnt), -1, dtype=torch.int64, device=device)
                g_doc.scatter_(1, grp_s, s_doc)
                g_ev.scatter_(1, grp_s, s_ev)
                cf = g_bar[:, :m_sep].permute(0, 2, 1, 3)  # [B, K_read, M_sep, d_mem]
                diff_cc = cf.unsqueeze(3) - cf.unsqueeze(2)
                d2 = (diff_cc * diff_cc).sum(dim=-1)  # [B, K_read, M_sep, M_sep]
                act_sub = g_cnt[:, :m_sep] >= 1.0  # [B, M_sep]
                same_de = (
                    (g_doc[:, :m_sep].unsqueeze(2) == g_doc[:, :m_sep].unsqueeze(1))
                    & (g_ev[:, :m_sep].unsqueeze(2) == g_ev[:, :m_sep].unsqueeze(1))
                )
                off_diag = ~torch.eye(m_sep, device=device, dtype=torch.bool)
                pair_ok = act_sub.unsqueeze(2) & act_sub.unsqueeze(1) & same_de & off_diag.unsqueeze(0)
                pair_f = pair_ok.float().unsqueeze(1)
                pair_denom = (pair_f.sum() * float(self.k_reads)).clamp_min(1.0)
                l_sep = (torch.exp(-2.0 * d2) * pair_f).sum() / pair_denom

            l_total = l_compact + float(anti_collapse_weight) * l_sep
            if not return_stats:
                return l_total, {}

            with torch.no_grad():
                # Exact zero-floor radius `sqrt(clamp_min(sq_dist, 0.0))` -> exact 0.0 for identical keys!
                rad_s = sq_dist.detach().clamp_min(0.0).sqrt() * s_val.unsqueeze(-1)  # [B, P, K_read]
                g_max_r = torch.zeros((b, p_cnt, self.k_reads), dtype=torch.float32, device=device)
                g_max_r.scatter_reduce_(
                    1, grp_s.unsqueeze(-1).expand(b, p_cnt, self.k_reads), rad_s, reduce="amax", include_self=True
                )
                act_g = (g_cnt >= 1.0).float()  # [B, P]
                g_denom = (act_g.sum() * float(self.k_reads)).clamp_min(1.0)
                mean_rad_t = (g_max_r * act_g.unsqueeze(-1)).sum() / g_denom
                c_val, r_val, s_val_f = torch.stack((l_compact.detach(), mean_rad_t, l_sep.detach())).tolist()
        return l_total, {
            "compact_r2": float(c_val),
            "mean_page_radius": float(r_val),
            "anti_collapse": float(s_val_f),
        }

    @torch.no_grad()
    def evaluate_3tier_and_lowrank(
        self,
        h_full: torch.Tensor,
        meta: v66.MultimodalBatchMeta,
        query_pos: int,
        *,
        tile_size: int = 4,
        eps_tol: float = 0.25,
        ranks: tuple[int | None, ...] = (None, 8, 4),
        include_zero_order: bool = True,
        include_rail: bool = False,
        k_v8: torch.Tensor | None = None,
        batch_limit: int = 8,
        grid_hw: tuple[int, int] | None = None,
        moment_mode: str = "tangent",
        remote_tail_eps: float | None = None,
    ) -> dict[str, Any]:
        """Audit genuine lazy `Adaptive3TierVisualMemory` (`build_index` + `query` + offline `dense_oracle`)
        across zero-order and certified low-rank first-order (`r = full, 8, 4`) on trained `ChordV67` weights!

        Verifies Lean `paged_lowRankFirstOrder_retrieval_cert`, `paged_secantLowRank_retrieval_cert`,
        `paged_remoteTail_omission_cert`, & `visual_hierarchy_adaptive_refinement` with ZERO slack
        (`actual_l2 <= cert_l2` and `actual_l2 <= eps_tol`, using safe norm + strict finiteness checks;
        closes B1 #7 & B4 #10), optional exact visible rail memory (`include_rail=True`), and optional
        independent Tier-1 V8 keys (`k_v8`, zero-order only).
        """
        if meta.fine_mem is None or meta.fine_mem.feats.size(1) == 0:
            return {"error": "No fine visual memory present"}
        if k_v8 is not None and len(ranks) > 0:
            raise ValueError(
                "Independent `k_v8` applies only to zero-order Tier-1 retrieval (`ranks=()` with `include_zero_order=True`)."
            )

        k_mem, v_mem, mem_doc, mem_ev, mem_valid, n_fine = self._build_memory(h_full, meta)
        b_all = h_full.size(0)
        b_use = min(b_all, int(batch_limit))
        p_cnt = int(n_fine)
        pos_use = None if meta.fine_mem.pos_yx is None else meta.fine_mem.pos_yx[:b_use, :p_cnt]
        # Share the EXACT canonical `(doc_id, event_id, spatial_tile)` page partition with training (closes B4 #10!)
        page_ids_all, _, _, n_spatial_tiles = build_canonical_visual_page_ids(
            mem_doc[:b_use, :p_cnt],
            mem_ev[:b_use, :p_cnt],
            tile_size=tile_size,
            grid_hw=grid_hw,
            pos_yx=pos_use,
        )

        # Query vectors at `query_pos`
        q_raw = self.wq(h_full[:b_use, query_pos].to(_proj_dtype(self.wq, h_full.dtype))).float()
        q_all = v66._safe_l2_normalize(q_raw.view(b_use, self.k_reads, self.d_mem), eps=1e-6)
        taus = self.log_tau.float().clamp(-4.0, 4.0).exp()
        us = self.null_logit.float().clamp(-10.0, 10.0).exp()
        m_bound = math.sqrt(float(self.d_mem))  # Exact SoftBall payload norm bound M = sqrt(d_mem)
        dk = dv = int(self.d_mem)

        # Precompute post-visibility-filter `(doc_id, event_id, spatial_tile)` pages & original page IDs
        # so reported page counts/economics AND independent `k_v8` indexing match actual visible pages (closes B4 #9!).
        vis_items: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        total_vis_records = 0
        total_vis_pages = 0
        for bi in range(b_use):
            q_doc = int(meta.doc_id[bi, query_pos].item())
            q_ev = int(meta.event_id[bi, query_pos].item())
            vis_f = mem_valid[bi, :p_cnt] & (mem_doc[bi, :p_cnt] == q_doc) & (mem_ev[bi, :p_cnt] <= q_ev)
            if not bool(vis_f.any().item()):
                continue
            idx_vis = vis_f.nonzero(as_tuple=False).squeeze(-1)
            orig_pids, tids_v = torch.unique(page_ids_all[bi, idx_vis], sorted=True, return_inverse=True)
            if k_v8 is not None:
                if k_v8.ndim != 4 or k_v8.size(0) < b_use or k_v8.size(2) != self.k_reads or k_v8.size(3) != dk:
                    raise ValueError(
                        f"k_v8 expected shape [>= {b_use}, K_pages, {self.k_reads}, {dk}], got {tuple(k_v8.shape)}"
                    )
                if int(orig_pids.max().item()) >= int(k_v8.size(1)):
                    raise ValueError(
                        f"Visible page ID {int(orig_pids.max().item())} out of bounds for k_v8 with {k_v8.size(1)} pages"
                    )
            total_vis_records += int(idx_vis.numel())
            total_vis_pages += int(orig_pids.numel())
            idx_rail = None
            if include_rail and k_mem.size(1) > p_cnt:
                vis_r = mem_valid[bi, p_cnt:] & (mem_doc[bi, p_cnt:] == q_doc) & (mem_ev[bi, p_cnt:] <= q_ev)
                if bool(vis_r.any().item()):
                    idx_rail = vis_r.nonzero(as_tuple=False).squeeze(-1) + p_cnt
            vis_items.append((bi, idx_vis, orig_pids, tids_v, idx_rail))

        def _exact_int_or_round(val: float) -> int | float:
            r_int = int(round(val))
            return r_int if abs(val - float(r_int)) < 1e-9 else round(val, 4)

        if vis_items:
            mean_vis_pages = total_vis_pages / float(len(vis_items))
            m_per_page_exact = total_vis_records / float(max(1, total_vis_pages))
            n_pages_out = _exact_int_or_round(mean_vis_pages)
            m_per_page_out = _exact_int_or_round(m_per_page_exact)
            raw_page_kv_exact = m_per_page_exact * float(dk + dv)
            raw_page_kv_out = _exact_int_or_round(raw_page_kv_exact)
        else:
            n_pages_out = 0
            m_per_page_exact = 0.0
            m_per_page_out = 0
            raw_page_kv_exact = 0.0
            raw_page_kv_out = 0

        modes: list[tuple[str, bool, int | None]] = []
        if include_zero_order:
            modes.append(("zero_order", False, None))
        for r in ranks:
            label = "first_order_full" if r is None else f"first_order_rank{r}"
            modes.append((label, True, r))

        results: dict[str, Any] = {
            "n_patches": p_cnt,
            "n_visible_records_mean": _exact_int_or_round(total_vis_records / float(len(vis_items))) if vis_items else 0,
            "n_spatial_tiles": int(n_spatial_tiles),
            "n_tiles": n_pages_out,
            "n_pages": n_pages_out,
            "records_per_page": m_per_page_out,
            "d_k": dk,
            "d_v": dv,
            "eps_tol": float(eps_tol),
            "include_rail": bool(include_rail),
            "uses_independent_k_v8": bool(k_v8 is not None),
            "raw_page_kv_scalars": raw_page_kv_out,
            "full_cov_scalars": dk * dv,
            "modes": {},
        }

        for label, use_fo, lr_val in modes:
            certs, actuals, opened_list, recs_read_list, tiers, valid_ok, tol_ok = [], [], [], [], [], [], []
            etas = []
            for bi, idx_vis, orig_pids, tids_v, idx_rail in vis_items:
                for hi in range(self.k_reads):
                    # Remap independent `k_v8` by `orig_pids` so visible pages match their exact coarse keys (closes B4 #9!)
                    kv8_h = k_v8[bi, orig_pids, hi] if k_v8 is not None else None
                    # 1. Offline page index construction (build once, query lazily!)
                    index = vis67.Adaptive3TierVisualMemory.build_index(
                        k_v7=k_mem[bi, idx_vis, hi],
                        v=v_mem[bi, idx_vis, hi],
                        tile_ids=tids_v,
                        k_v8=kv8_h,
                        use_first_order=use_fo,
                        low_rank=lr_val,
                        m_bound=m_bound,
                    )
                    rk = k_mem[bi, idx_rail, hi] if idx_rail is not None else None
                    rv = v_mem[bi, idx_rail, hi] if idx_rail is not None else None
                    # 2. Genuine lazy query (NEVER touches dense oracle or unopened tiles!)
                    q_res = vis67.Adaptive3TierVisualMemory.query(
                        index,
                        q=q_all[bi, hi],
                        tau=float(taus[hi].item()),
                        u=float(us[hi].item()),
                        m_bound=m_bound,
                        eps_tol=eps_tol,
                        allow_tier0=True,
                        rail_k=rk,
                        rail_v=rv,
                        moment_mode=moment_mode,
                        remote_tail_eps=remote_tail_eps,
                    )
                    # 3. Offline dense oracle verification (zero-slack exact FP64 comparison; closes B1 #7!)
                    y_exact = vis67.Adaptive3TierVisualMemory.dense_oracle(
                        index,
                        q=q_all[bi, hi],
                        tau=float(taus[hi].item()),
                        u=float(us[hi].item()),
                        rail_k=rk,
                        rail_v=rv,
                    )
                    out_d = q_res["output"].double()
                    ref_d = y_exact.double()
                    out_fin = bool(torch.isfinite(out_d).all().item())
                    ref_fin = bool(torch.isfinite(ref_d).all().item())
                    actual_l2 = (
                        float(vis67.Adaptive3TierVisualMemory._safe_vec_norm_f64(out_d - ref_d).item())
                        if (out_fin and ref_fin)
                        else float("nan")
                    )
                    cert_l2 = float(q_res["cert_l2"])
                    raw_tier = q_res.get("tier")
                    raw_opened = q_res.get("n_tiles_opened")
                    raw_recs = q_res.get("n_records_read")
                    raw_tot = q_res.get("n_tiles_total")
                    q_tiles_tot = len(index["tiles"])
                    q_recs_tot = int(index["p_cnt"])
                    # R9-4B/C: Strict `type(x) is int` check + independent index totals BEFORE aggregation/rounding!
                    if not (
                        (type(raw_tier) is int)
                        and (type(raw_opened) is int)
                        and (type(raw_recs) is int)
                        and (type(raw_tot) is int)
                        and (raw_tot == q_tiles_tot)
                    ):
                        raise ValueError(
                            f"Non-integral or mismatched 3-tier audit telemetry "
                            f"(mode={label}, tier={raw_tier!r}, opened={raw_opened!r}, "
                            f"recs={raw_recs!r}, total={raw_tot!r} vs index={q_tiles_tot})"
                        )
                    q_tier = raw_tier
                    q_opened = raw_opened
                    q_recs = raw_recs
                    # R10-6 telemetry bounds at EVERY eps_tol!
                    tel_bounds_ok = (
                        (q_tier in (0, 1, 2))
                        and (0 <= q_opened <= q_tiles_tot)
                        and (0 <= q_recs <= q_recs_tot)
                        and (
                            (q_opened == 0 and q_recs == 0)
                            if q_tier in (0, 1)
                            else (
                                (q_tiles_tot == 0 and q_opened == 0 and q_recs == 0)
                                or (q_tiles_tot > 0 and q_opened >= 1 and (q_recs_tot == 0 or q_recs >= 1))
                            )
                        )
                        and (q_opened != q_tiles_tot or q_recs == q_recs_tot)
                    )
                    if not tel_bounds_ok:
                        raise ValueError(
                            f"Impossible 3-tier audit telemetry before aggregation "
                            f"(mode={label}, eps_tol={eps_tol}, tier={q_tier}, "
                            f"opened={q_opened}/{q_tiles_tot}, recs={q_recs}/{q_recs_tot})"
                        )
                    # R10-3: Enforce canonical FP64 full-opening exact zero error at EVERY eps_tol BEFORE 6-decimal rounding!
                    if q_tiles_tot > 0 and q_opened == q_tiles_tot:
                        full_open_exact = (
                            out_fin
                            and ref_fin
                            and q_tier == 2
                            and q_recs == q_recs_tot
                            and cert_l2 == 0.0
                            and actual_l2 == 0.0
                        )
                        if not full_open_exact:
                            raise ValueError(
                                f"Raw canonical FP64 full-opening invariant violated before rounding "
                                f"(mode={label}, eps_tol={eps_tol}, cert_l2={cert_l2!r}, actual_l2={actual_l2!r}, "
                                f"tier={q_tier}, opened={q_opened}/{q_tiles_tot}, recs={q_recs}/{q_recs_tot})"
                            )
                    # R8-3 helper sync: Enforce compulsory full opening & exact zero error at eps==0.0 BEFORE rounding!
                    if float(eps_tol) == 0.0:
                        eps0_exact = (
                            out_fin
                            and ref_fin
                            and cert_l2 == 0.0
                            and actual_l2 == 0.0
                            and (
                                q_tiles_tot == 0
                                or (q_tier == 2 and q_opened == q_tiles_tot and q_recs == q_recs_tot)
                            )
                        )
                        if not eps0_exact:
                            raise ValueError(
                                f"Raw eps==0.0 3-tier audit invariant violated before rounding "
                                f"(mode={label}, cert_l2={cert_l2!r}, actual_l2={actual_l2!r}, "
                                f"tier={q_tier}, opened={q_opened}/{q_tiles_tot}, recs={q_recs}/{q_recs_tot})"
                            )
                    certs.append(cert_l2)
                    actuals.append(actual_l2)
                    opened_list.append(q_opened)
                    recs_read_list.append(q_recs)
                    tiers.append(q_tier)
                    valid_ok.append(
                        bool(
                            out_fin
                            and ref_fin
                            and math.isfinite(actual_l2)
                            and math.isfinite(cert_l2)
                            and (actual_l2 <= cert_l2)
                        )
                    )
                    tol_ok.append(
                        bool(
                            out_fin
                            and ref_fin
                            and math.isfinite(actual_l2)
                            and math.isfinite(cert_l2)
                            and (actual_l2 <= float(eps_tol))
                            and (cert_l2 <= float(eps_tol))
                        )
                    )
                    etas.append(float(q_res.get("max_eta_r", 0.0)))

            n_eval = max(1, len(certs))
            if not use_fo:
                moment_scalars = 0
                total_page_scalars = (dk + dv) + 2
            elif lr_val is None:
                moment_scalars = dk * dv
                total_page_scalars = (dk + dv) + dk * dv + 2
            else:
                moment_scalars = int(lr_val) * (dk + dv)
                total_page_scalars = (int(lr_val) + 1) * (dk + dv) + 3

            max_actual = float("nan") if any(math.isnan(x) for x in actuals) else max(actuals, default=0.0)
            results["modes"][label] = {
                "n_queries_evaluated": len(certs),
                "moment_scalars_per_page": moment_scalars,
                "total_summary_scalars_per_page": total_page_scalars,
                "storage_ratio_vs_raw_kv": round(total_page_scalars / max(1e-12, raw_page_kv_exact), 4) if raw_page_kv_exact > 0.0 else 0.0,
                "mean_cert_l2": round(sum(certs) / n_eval, 6),
                "mean_actual_l2": round(sum(actuals) / n_eval, 6),
                "max_actual_l2": round(max_actual, 6) if math.isfinite(max_actual) else max_actual,
                "mean_tiles_opened": round(sum(opened_list) / n_eval, 3),
                "mean_records_read": round(sum(recs_read_list) / n_eval, 2),
                "mean_max_eta_r": round(sum(etas) / n_eval, 6),
                "tier_histogram": {f"tier{t}": tiers.count(t) for t in (0, 1, 2)},
                "cert_valid_rate": round(sum(valid_ok) / n_eval, 6),
                "tol_satisfied_rate": round(sum(tol_ok) / n_eval, 6),
            }
        return results


# ---------------- 2. Complete ChordV67 Model ----------------

class ChordV67(v66.ChordV66):
    """Chord v6.7 Multimodal + Linear Vision + Certified Low-Rank Paging + AdamW-Free ATG Model.

    Inherits the exact Lean-verified reversible Q30 backbone, protected Householder Delta,
    document/event-isolated Window, and FP64 segmented SuffixCopyPointer from `ChordV66`,
    while replacing:
      - `vision_stem`: `ChordVisionStemV67` (`O(P)` strictly linear, `172,032` exact T2b params),
      - `semantic_head`: `SemanticEvidenceHeadV67` (GAT compactness + certified low-rank moments
        + unified 3-tier adaptive visual memory, `459,528` exact T2b params),
      - `optimizer_param_groups`: 100% AdamW-free `build_atg_param_groups` (`O6` exact `4N` bytes).
    """

    def __init__(
        self,
        vocab: int,
        dim: int,
        depth: int,
        n_heads: int,
        max_len: int,
        tie_embeddings: bool = True,
        scaled_init: bool = False,
        window: int = 24,
        chunk_size: int = 32,
        hidden_dim: int | None = None,
        use_lattice_reversible: bool = True,
        alpha: float = 1.0,
        conjunctive_keys: bool = True,
        packed_rails: bool | None = None,
        value_residual: bool | None = None,
        delta_lag_keys: bool | None = None,
        suffix_orders: int | None = None,
        delta_solver: str = "triangular",
        n_protected_heads: int = 1,
        # Multimodal & ChordVisionV67 options
        enable_vision: bool = True,
        img_channels: int = 3,
        patch_size: int = 4,
        max_grid: int = 32,
        vis_dim: int = 128,
        vis_depth: int = 2,
        vis_heads: int = 4,
        n_summary_tokens: int = 8,
        rail_gain_cap: float = 0.04,
        use_tile_mean: bool = False,
        tile_size: int = 4,
        use_cuda_scan: bool = True,
        # Semantic Evidence options
        enable_semantic_head: bool = True,
        semantic_k_reads: int = 4,
        semantic_d_mem: int = 64,
        semantic_page_size: int = 16,
        semantic_open_pages: int = 4,
        semantic_mode: str = "dense",
        semantic_proj_mode: str = "dense",
    ):
        if semantic_proj_mode not in ("dense", "clos3"):
            raise ValueError(
                f"semantic_proj_mode must be 'dense' or 'clos3', got {semantic_proj_mode!r}"
            )
        # Initialize backbone without allocating dense v6.6 vision/semantic heads
        super().__init__(
            vocab=vocab,
            dim=dim,
            depth=depth,
            n_heads=n_heads,
            max_len=max_len,
            tie_embeddings=tie_embeddings,
            scaled_init=scaled_init,
            window=window,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            use_lattice_reversible=use_lattice_reversible,
            alpha=alpha,
            conjunctive_keys=conjunctive_keys,
            packed_rails=packed_rails,
            value_residual=value_residual,
            delta_lag_keys=delta_lag_keys,
            suffix_orders=suffix_orders,
            delta_solver=delta_solver,
            n_protected_heads=n_protected_heads,
            enable_vision=False,
            enable_semantic_head=False,
            semantic_mode=semantic_mode,
        )
        self.rail_gain_cap = float(rail_gain_cap)
        self.tile_size = int(tile_size)
        self.semantic_proj_mode = str(semantic_proj_mode)

        # Wire 1-pass SMEM `fused_clos3_linear` onto backbone mixer 3-factor Clos-3 projections (`wqkv`, `wo`)
        # with 0 RNG calls while keeping `block.ffn.{gate_up, down}` exact `ClosMonarchLinear` for `mk4` BlockV66.g fusion!
        # Decoupled from vision-only `use_cuda_scan` (matches `SemanticEvidenceHeadV67` & canonical backbone check C1!).
        for blk in getattr(self, "blocks", ()):
            mx = getattr(blk, "mixer", None)
            if mx is not None:
                for attr_nm in ("wqkv", "wo"):
                    sub = getattr(mx, attr_nm, None)
                    if type(sub) is v62.ClosMonarchLinear and int(sub.factors) == 3 and sub.b3 is not None:
                        setattr(mx, attr_nm, vis67.FusedClos3Linear.from_clos_monarch(sub, use_cuda_ext=True))

        self.vision_stem = (
            vis67.ChordVisionStemV67(
                in_channels=img_channels,
                patch_size=patch_size,
                max_grid=max_grid,
                vis_dim=vis_dim,
                vis_depth=vis_depth,
                vis_heads=vis_heads,
                rail_dim=dim,
                fine_dim=vis_dim,
                n_summary=n_summary_tokens,
                rail_rms_scale=min(dim ** -0.5 if scaled_init else 0.02, rail_gain_cap),
                rail_gain_cap=rail_gain_cap,
                use_tile_mean=use_tile_mean,
                tile_size=tile_size,
                use_cuda_scan=use_cuda_scan,
            )
            if enable_vision
            else None
        )

        self.semantic_head = (
            SemanticEvidenceHeadV67(
                rail_dim=dim,
                fine_dim=vis_dim,
                k_reads=semantic_k_reads,
                d_mem=semantic_d_mem,
                page_size=semantic_page_size,
                open_pages=semantic_open_pages,
                semantic_proj_mode=self.semantic_proj_mode,
            )
            if enable_semantic_head
            else None
        )
        # Picklable root pre-load hook validates `vision_stem.rail_norm.weight` BEFORE backbone params copy (closes #11a!)
        self._register_load_state_dict_pre_hook(_chord_v67_root_pre_load_hook, with_module=True)
        self.register_load_state_dict_post_hook(vis67._tx_root_post_load_hook)

    def load_state_dict(self, state_dict: Any, strict: bool = True, assign: bool = False):
        if assign:
            raise ValueError(
                "ChordV67.load_state_dict(..., assign=True) is unsupported because it bypasses atomic "
                "in-place preflight and breaks tied parameter aliases (closes R8-2 & Adv F)"
            )
        prev = getattr(vis67._PREFLIGHT_TLS, "strict", None)
        vis67._PREFLIGHT_TLS.strict = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=False)
        except Exception:
            vis67._tx_abort_root_backup(self)
            raise
        finally:
            vis67._PREFLIGHT_TLS.strict = prev

    def optimizer_param_groups(
        self,
        base_lr: float,
        base_wd: float = 0.01,
        use_mup: bool = True,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Build 100% AdamW-free unified ATG dual-norm parameter groups (`ChordATGOptim`)."""
        return opt67.build_atg_param_groups(
            self,
            base_lr=base_lr,
            base_wd=base_wd,
            use_mup=use_mup,
            rail_gain_cap=self.rail_gain_cap,
            **kwargs,
        )


# ---------------- 3. Accurate Clos-3 + Full Vision Stem Forward MAC Estimator ----------------

def _clos_macs_per_token(lin: nn.Module) -> int:
    """Exact per-token MACs for `ClosMonarchLinear` (`b1, b2, b3`), `_BiasedClosMonarchLinear`, or dense `nn.Linear`.

    Fixes the v6.6 `hasattr(lin, "legs")` bug where `ClosMonarchLinear` fell back to dense
    `in * out` MACs! Exact Clos-3 MACs/token = `m * d * (2 * a + b) = max(in, out) * (2*a + b)`
    for `factors == 3` and `m * d * (a + b)` for `factors == 2`.
    """
    if isinstance(lin, _BiasedClosMonarchLinear):
        return _clos_macs_per_token(lin.proj)
    if isinstance(lin, v62.ClosMonarchLinear):
        d = min(lin.in_features, lin.out_features)
        big = max(lin.in_features, lin.out_features)
        a, b = int(lin.a), int(lin.b)
        per_d = (2 * a + b) if lin.b3 is not None else (a + b)
        return int(big * per_d)
    if isinstance(lin, nn.Linear):
        return int(lin.in_features * lin.out_features)
    return 0


def _conv1d_macs_per_token(mod: nn.Module) -> int:
    """Exact per-token MACs across all `nn.Conv1d` children of `mod`."""
    total = 0
    for sub in mod.modules():
        if isinstance(sub, nn.Conv1d):
            total += int(sub.weight.numel())
    return total


def _linear_tree_macs_per_token(mod: nn.Module | None) -> int:
    """Exact per-token MACs across all `ClosMonarchLinear` / `nn.Linear` submodules of `mod`."""
    if mod is None:
        return 0
    total = 0
    for sub in mod.modules():
        if isinstance(sub, (v62.ClosMonarchLinear, nn.Linear)):
            total += _clos_macs_per_token(sub)
    return total


def estimate_forward_macs_v67(
    model: nn.Module,
    seq_len: int,
    img_hw: tuple[int, int] | None = (64, 64),
    *,
    query_len: int | None = None,
    mem_len: int | None = None,
    vis_win_pairs: int | None = None,
    semantic_mode: str = "dense",
) -> dict[str, int]:
    """Accurate single-sequence forward MAC breakdown for `ChordV67` & `ChordV66` (`1 MAC = 2 FLOPs`, closes D8).

    Distinguishes:
      - `query_len`: number of queried terminal positions (e.g. `query_len=1` for `positions=-1` in V3/V4,
        or `query_len=seq_len` for full-sequence autoregressive training!).
      - `mem_len`: number of visible rail memory tokens (defaults to `seq_len`).
      - Exact Clos-3 projections (`wqkv`, `wo`, `gate_up`, `down`) AND actual submodule dimensions for
        ShortConvs (`7 * 4 * dim = 28 * dim`), `AffineDeltaGatesV66`, `CalibratedDeltaGate`,
        `SuffixCopyPointerV66`, and `DeepTerminalCopyReadoutV66`.
      - Window attention accounting (closes D8 #17!):
          * `backbone_window_logical_macs`: exact causal pairs `sum_t min(t + 1, W)` (`91` pairs at `N=13, W=24`).
          * `backbone_window_cuda_actual_macs`: exact CUDA scalar kernel dot-product MACs (skips invisible
            `(doc_id, event_id)` pairs via `vis_win_pairs` when supplied; equals causal pairs on single-doc monotone).
          * `backbone_window_cuda_capacity_macs`: rectangular `N * min(N, W)` thread-loop capacity upper bound.
          * `backbone_window_padded_eager_macs`: eager block-padded `n_blk * W * (2W - 1)` tensor work.
      - Exact Lean `visualBlockMACs` dominant work (`vision_lean_dominant_macs`, excluding `4 * P * d_v` scan)
        reported SEPARATELY from `vision_scan_macs` and full `vision_stem_macs`.
    """
    n = int(seq_len)
    q_len = n if query_len is None else int(query_len)
    m_rail = n if mem_len is None else int(mem_len)
    if n < 0 or q_len < 0 or m_rail < 0:
        raise ValueError(f"seq_len={n}, query_len={q_len}, mem_len={m_rail} must be non-negative")
    dim = int(model.dim)
    n_heads = int(model.n_heads)
    d_head = dim // n_heads
    win = int(model.window)

    # Exact causal window pairs, CUDA scalar kernel actual dot-products, rectangular capacity upper bound, and eager padded work
    w_eff = min(n, win)
    causal_win_pairs = (w_eff * (w_eff + 1)) // 2 + max(0, n - w_eff) * w_eff
    cuda_actual_win_pairs = causal_win_pairs if vis_win_pairs is None else int(vis_win_pairs)
    cuda_capacity_win_pairs = n * w_eff
    n_win_blks = ((n + win - 1) // win) if (n > 0 and win > 0) else 0
    eager_padded_win_pairs = n_win_blks * win * (2 * win - 1) if win > 0 else 0

    backbone_proj_macs = 0
    backbone_mix_macs = 0
    backbone_window_logical_macs = 0
    backbone_window_cuda_actual_macs = 0
    backbone_window_cuda_capacity_macs = 0
    backbone_window_padded_eager_macs = 0
    for blk in model.blocks:
        mix, ffn = blk.mixer, blk.ffn
        per_tok_proj = (
            _clos_macs_per_token(mix.wqkv)
            + _clos_macs_per_token(mix.wo)
            + _clos_macs_per_token(ffn.gate_up)
            + _clos_macs_per_token(ffn.down)
        )
        backbone_proj_macs += n * per_tok_proj

        # Actual depthwise short-conv + delta gate + calibrated gate + pointer scorer dimensions
        shortconv_macs = (
            _conv1d_macs_per_token(mix.delta_q_conv)
            + _conv1d_macs_per_token(mix.delta_k_conv)
            + _conv1d_macs_per_token(mix.delta_v_conv)
        )
        gate_macs = (
            _linear_tree_macs_per_token(getattr(mix, "delta_gates", None))
            + _linear_tree_macs_per_token(getattr(mix, "delta_gate", None))
            + _linear_tree_macs_per_token(getattr(mix, "pointer", None))
        )
        delta_rec_macs = 3 * n_heads * d_head * d_head  # S@k, S@q, outer update
        win_logical_macs = 2 * causal_win_pairs * dim + n * dim  # QK + AV + null_key dot
        backbone_window_logical_macs += win_logical_macs
        backbone_window_cuda_actual_macs += 2 * cuda_actual_win_pairs * dim + n * dim
        backbone_window_cuda_capacity_macs += 2 * cuda_capacity_win_pairs * dim + n * dim
        backbone_window_padded_eager_macs += 2 * eager_padded_win_pairs * dim + (n_win_blks * win * dim)
        backbone_mix_macs += win_logical_macs + n * (delta_rec_macs + shortconv_macs + gate_macs)

    # DeepTerminalCopyReadoutV66 executes scorer.keep and scorer.read across ALL `n` (`seq_len`) rail tokens!
    terminal_readout_macs = n * _linear_tree_macs_per_token(getattr(model, "terminal_readout", None))
    backbone_mix_macs += terminal_readout_macs

    vision_macs = 0
    vision_lean_dominant_macs = 0
    vision_scan_macs = 0
    n_patches = 0
    if getattr(model, "vision_stem", None) is not None and img_hw is not None:
        h_img, w_img = int(img_hw[0]), int(img_hw[1])
        vs = model.vision_stem
        ps = int(vs.patch_size)
        hp, wp = h_img // ps, w_img // ps
        p_cnt = hp * wp
        n_patches = p_cnt
        dv = int(vs.vis_dim)
        s_cnt = int(vs.n_summary)
        # Patch embed Conv2d
        vision_macs += p_cnt * int(vs.in_channels) * ps * ps * dv
        if isinstance(vs, vis67.ChordVisionStemV67):
            # Separate exact Lean `visualBlockMACs` dominant terms from the `4*P*d_v` 4-pass bi-exp scan!
            for blk in vs.blocks:
                c_mac = _clos_macs_per_token(blk.p2s_q)
                blk_dominant = (
                    34 * p_cnt * dv                     # 3x3 + 5x5 depthwise conv
                    + 4 * (p_cnt + s_cnt) * c_mac       # 8 Clos-3 P<->S relay projections
                    + 4 * p_cnt * s_cnt * dv            # P->S & S->P cross-attn QK+AV
                    + 9 * (p_cnt + s_cnt) * c_mac       # Shared Clos-3 SwiGLU FFN on P+S
                )
                blk_scan = 4 * p_cnt * dv               # 4-pass normalized 2D bi-exp scan
                vision_lean_dominant_macs += blk_dominant
                vision_scan_macs += blk_scan
                vision_macs += blk_dominant + blk_scan
            vision_macs += p_cnt * _clos_macs_per_token(vs.fine_proj)
            vision_macs += s_cnt * _clos_macs_per_token(vs.sum_proj)
        else:
            # Dense O(P^2) BidirectionalVisionStemV66 (_VisionBlock uses SwiGLUFFN hidden=3*dv -> 9*dv^2)
            for _ in vs.blocks:
                blk_dense = (
                    4 * p_cnt * dv * dv     # qkv + out proj
                    + 2 * p_cnt * p_cnt * dv  # O(P^2) self-attention QK + AV!
                    + 9 * p_cnt * dv * dv   # SwiGLUFFN (gate + up + down, hidden=3*dv)
                )
                vision_lean_dominant_macs += blk_dense
                vision_macs += blk_dense
            vision_macs += (
                p_cnt * dv * int(vs.fine_dim)     # fine_proj
                + s_cnt * dv * dv                 # sum_q
                + 2 * p_cnt * dv * dv             # sum_kv
                + 2 * p_cnt * s_cnt * dv          # summary cross-attn QK + AV
                + s_cnt * dv * int(vs.rail_dim)   # sum_proj
            )

    sem_macs = 0
    sem_proj_macs = 0
    sem_retrieval_padded_macs = 0
    if getattr(model, "semantic_head", None) is not None:
        sh = model.semantic_head
        kd = int(sh.k_reads) * int(sh.d_mem)
        # Query & fusion projections scale with `q_len` (NOT `seq_len` when `positions=-1`!)
        sem_proj_macs += q_len * (
            _clos_macs_per_token(sh.wq)
            + _clos_macs_per_token(sh.fusion_in)
            + _clos_macs_per_token(sh.fusion_out)
        )
        # Rail K/V projections scale with `m_rail`
        eff_rail = m_rail if sh.include_rail_memory else 0
        if sh.include_rail_memory:
            sem_proj_macs += eff_rail * (
                _clos_macs_per_token(sh.wk_rail) + _clos_macs_per_token(sh.wv_rail)
            )
        # Fine visual K/V + pos projections scale with `n_patches`
        sem_proj_macs += n_patches * (
            _clos_macs_per_token(sh.wk_fine)
            + _clos_macs_per_token(sh.wv_fine)
            + _clos_macs_per_token(sh.fine_pos_proj)
        )
        sem_macs += sem_proj_macs
        # Retrieval QK + AV: distinguish logical causal pairs from full padded `[Q, M]` work
        rail_causal_pairs = (
            (eff_rail * (eff_rail + 1)) // 2 if (q_len == eff_rail and eff_rail > 0) else (q_len * eff_rail)
        )
        fine_pairs = q_len * n_patches
        sem_retrieval_padded_macs = 2 * q_len * (eff_rail + n_patches) * kd
        if semantic_mode == "dense":
            sem_macs += 2 * (rail_causal_pairs + fine_pairs) * kd
        else:
            p_sz = max(1, int(getattr(sh, "page_size", 16)))
            p_open = max(1, int(getattr(sh, "open_pages", 4)))
            n_tot_mem = eff_rail + n_patches
            n_pages = (n_tot_mem + p_sz - 1) // p_sz
            eff_opened = min(n_tot_mem, p_open * p_sz)
            sem_macs += 2 * q_len * (n_pages + eff_opened) * kd

    lm_head_macs = q_len * dim * int(model.vocab)
    total_macs = backbone_proj_macs + backbone_mix_macs + vision_macs + sem_macs + lm_head_macs
    return {
        "seq_len": n,
        "query_len": q_len,
        "mem_len": m_rail,
        "n_patches": n_patches,
        "backbone_clos3_macs": int(backbone_proj_macs),
        "backbone_mixer_macs": int(backbone_mix_macs),
        "backbone_window_logical_macs": int(backbone_window_logical_macs),
        "backbone_window_cuda_actual_macs": int(backbone_window_cuda_actual_macs),
        "backbone_window_cuda_capacity_macs": int(backbone_window_cuda_capacity_macs),
        "backbone_window_padded_eager_macs": int(backbone_window_padded_eager_macs),
        "terminal_readout_macs": int(terminal_readout_macs),
        "vision_lean_dominant_macs": int(vision_lean_dominant_macs),
        "vision_scan_macs": int(vision_scan_macs),
        "vision_stem_macs": int(vision_macs),
        "semantic_proj_macs": int(sem_proj_macs),
        "semantic_head_macs": int(sem_macs),
        "semantic_retrieval_padded_macs": int(sem_retrieval_padded_macs),
        "lm_head_macs": int(lm_head_macs),
        "total_forward_macs": int(total_macs),
        "total_forward_flops": int(2 * total_macs),
    }


# ---------------- 4. Self-Test Verifying Exact Lean T2b Witnesses & Low-Rank Certs ----------------

def self_test() -> dict[str, Any]:
    torch.manual_seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact T2b architecture witness (`v67_chart_architecture_witness`: 1,364,556 exact params!)
    model = ChordV67(
        vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
        tie_embeddings=True, window=24, chunk_size=32,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
        enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    vis_params = sum(p.numel() for p in model.vision_stem.parameters())
    sem_params = sum(p.numel() for p in model.semantic_head.parameters())
    backbone_params = total_params - vis_params - sem_params
    assert vis_params == 172032, f"Expected vis_params=172032, got {vis_params}"
    assert sem_params == 459528, f"Expected sem_params=459528, got {sem_params}"
    assert backbone_params == 732996, f"Expected backbone_params=732996, got {backbone_params}"
    assert total_params == 1364556, f"Expected Lean total_params=1364556, got {total_params}"

    # 2. Exact named geometry inventory audit (closes Astra A4!)
    groups = model.optimizer_param_groups(base_lr=1e-3, base_wd=0.01)
    id_to_name = {id(p): name for name, p in model.named_parameters()}
    kind_by_name: dict[str, str] = {}
    wd_by_name: dict[str, float] = {}
    rect_shapes: list[tuple[int, ...]] = []
    for g in groups:
        for p in g["params"]:
            nm = id_to_name[id(p)]
            kind_by_name[nm] = str(g["kind"])
            wd_by_name[nm] = float(g.get("weight_decay", 0.0))
            if g["kind"] == "rect_matrix":
                rect_shapes.append(tuple(p.shape))
    for i in range(4):
        dn_name = f"blocks.{i}.mixer.delta_norm.weight"
        assert kind_by_name[dn_name] == "scalar_softsign", f"A4: {dn_name} misclassified as {kind_by_name[dn_name]}"
        assert wd_by_name[dn_name] == 0.0, f"A4: {dn_name} must have zero weight_decay"
    expected_rect = sorted(
        [(256, 256)] * 4
        + [(256, 128)] * 2
        + [(256, 2)]
        + [(256, 512)]
        + [(128, 3, 4, 4)]
        + [(8, 256)] * 4
        + [(16, 256)] * 4
        + [(256, 16)] * 4
        + [(1, 256)] * 10
    )
    assert sorted(rect_shapes) == expected_rect, f"A4 rect_matrix inventory mismatch: {sorted(rect_shapes)}"

    # 3. Exact `ChordATGOptim O6` & `O7` state-byte witnesses (`5,458,224 B` & `5,458,304 B`!)
    opt = opt67.ChordATGOptim(groups, lr=1e-3, mode="O6", guard_gamma=0.1)

    # Multimodal forward + GAT compactness loss + reversible backward + AdamW-free O6 step!
    b_sz = 2
    imgs = torch.randn(b_sz, 3, 64, 64, device=device)
    prefix = torch.randint(1, 20, (b_sz, 4), device=device)
    suffix = torch.randint(1, 20, (b_sz, 12), device=device)
    x0, meta = model.prepare_text_and_image(prefix, imgs, suffix)
    state = model.states_from_prepared(x0, meta)
    # Bit-exact Q30 reversible rail recovery check (0 bit flips!)
    u0_rec, v0_rec = model.invert(state.uq, state.vq, state.meta, x0=x0)
    uq_orig = v66._quantize_q30_checked(x0)
    assert torch.equal(u0_rec, uq_orig) and torch.equal(v0_rec, uq_orig), "Bit-exact Q30 rail flip!"
    rec_err = float(((u0_rec.double() / float(v66.LATTICE_SCALE)) - x0.double()).abs().max().item())
    assert rec_err < 1e-6, f"Reversible Q30 quantization error too large: {rec_err}"

    logits = model.read(state)
    targets = torch.randint(0, 20, (b_sz, logits.size(1)), device=device)
    ce_loss = F.cross_entropy(logits.reshape(-1, 20), targets.reshape(-1))
    h_full = model.norm_f((state.u + state.v) * 0.5)
    gat_loss, gat_stats = model.semantic_head.compute_compactness_loss(
        h_full, meta, tile_size=4, anti_collapse_weight=0.1
    )
    (ce_loss + 0.05 * gat_loss).backward()
    opt.step()

    # Check rail_norm permanent box cap & exact 4N bytes (`5,458,224 B`, 0 AdamW groups!)
    max_rn = float(model.vision_stem.rail_norm.weight.double().abs().max().item())
    assert max_rn <= 0.04, f"rail_norm escaped cap: {max_rn}"
    o6_stats = opt.persistent_state_bytes()
    assert o6_stats["adamw_groups"] == 0
    assert o6_stats["total_params"] == 1364556
    assert o6_stats["allocated_params"] == 1364556, f"Some params received no grad: {o6_stats}"
    assert o6_stats["total_persistent_bytes"] == 5458224, o6_stats

    # Verify O7 exact Lean witness (`5,458,304 B` = 5,458,224 + 20 vocab rows * 4 B!)
    opt_o7 = opt67.ChordATGOptim(model.optimizer_param_groups(1e-3, 0.01), lr=1e-3, mode="O7")
    opt_o7.step()  # grads are still populated from above!
    o7_stats = opt_o7.persistent_state_bytes()
    assert o7_stats["total_persistent_bytes"] == 5458304, f"Expected Lean O7=5458304, got {o7_stats}"
    model.zero_grad(set_to_none=True)

    # 4. B4 regressions: masked-NaN isolation, exact 0.0 radius on identical keys, non-square graph connectivity
    sh = model.semantic_head
    fm_nan_feats = torch.randn(1, 64, 128, device=device, requires_grad=True)
    fm_nan_in = fm_nan_feats.clone()
    with torch.no_grad():
        fm_nan_in[0, 63, 0] = float("nan")
    fm_nan_in.requires_grad_(True)
    fm_nan_val = torch.ones((1, 64), dtype=torch.bool, device=device)
    fm_nan_val[0, 63] = False
    meta_b4 = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 4), dtype=torch.int64, device=device),
        is_lex=torch.ones((1, 4), dtype=torch.bool, device=device),
        modality=torch.zeros((1, 4), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 4), dtype=torch.int64, device=device),
        event_id=torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0),
        span_id=torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0),
        route=None,
        fine_mem=v66.FineEvidenceMemory(
            feats=fm_nan_in,
            doc_id=torch.zeros((1, 64), dtype=torch.int64, device=device),
            event_id=torch.zeros((1, 64), dtype=torch.int64, device=device),
            modality=torch.full((1, 64), v66.MODALITY_IMAGE, dtype=torch.int64, device=device),
            valid=fm_nan_val,
            pos_yx=torch.zeros((1, 64, 2), device=device),
        ),
    )
    l_b4, s_b4 = sh.compute_compactness_loss(torch.zeros((1, 4, 256), device=device), meta_b4, tile_size=4)
    assert torch.isfinite(l_b4), f"B4 masked NaN produced nonfinite loss: {l_b4}"
    l_b4.backward()
    assert torch.isfinite(sh.wk_fine.weight.grad).all(), "B4 masked NaN poisoned wk_fine grad!"
    sh.zero_grad(set_to_none=True)
    # Identical keys -> exact 0.0 radius (no 1e-6 floor!)
    fm_id_feats = torch.ones((1, 20, 128), device=device, requires_grad=True)
    meta_id = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 4), dtype=torch.int64, device=device),
        is_lex=torch.ones((1, 4), dtype=torch.bool, device=device),
        modality=torch.zeros((1, 4), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 4), dtype=torch.int64, device=device),
        event_id=torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0),
        span_id=torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0),
        route=None,
        fine_mem=v66.FineEvidenceMemory(
            feats=fm_id_feats,
            doc_id=torch.zeros((1, 20), dtype=torch.int64, device=device),
            event_id=torch.zeros((1, 20), dtype=torch.int64, device=device),
            modality=torch.full((1, 20), v66.MODALITY_IMAGE, dtype=torch.int64, device=device),
            valid=torch.ones((1, 20), dtype=torch.bool, device=device),
            pos_yx=torch.zeros((1, 20, 2), device=device),
        ),
    )
    l_id, s_id = sh.compute_compactness_loss(torch.zeros((1, 4, 256), device=device), meta_id, tile_size=4, anti_collapse_weight=0.0)
    assert l_id.requires_grad, "B4 non-square 20-record loss must remain graph-connected!"
    assert s_id["compact_r2"] == 0.0 and s_id["mean_page_radius"] == 0.0, f"B4 identical keys nonzero stats: {s_id}"

    # B4 R3 #1: Distinct visible events in same spatial tile MUST remain separate pages in BOTH training & evaluation!
    f_ev0 = torch.randn(1, 1, 128, device=device)
    f_ev1 = -f_ev0 + 0.5 * torch.randn(1, 1, 128, device=device)
    fm_2ev_feats = torch.cat([f_ev0, f_ev0, f_ev1, f_ev1], dim=1)
    fm_2ev_doc = torch.zeros((1, 4), dtype=torch.int64, device=device)
    fm_2ev_ev = torch.tensor([[0, 0, 1, 1]], dtype=torch.int64, device=device)
    fm_2ev_mod = torch.full((1, 4), v66.MODALITY_IMAGE, dtype=torch.int64, device=device)
    fm_2ev_val = torch.ones((1, 4), dtype=torch.bool, device=device)
    fm_2ev_pos = torch.zeros((1, 4, 2), device=device)
    fm_2ev = v66.FineEvidenceMemory(
        feats=fm_2ev_feats, doc_id=fm_2ev_doc, event_id=fm_2ev_ev, modality=fm_2ev_mod, valid=fm_2ev_val, pos_yx=fm_2ev_pos,
        _origin_feats_id=id(fm_2ev_feats), _origin_digest=v66._tensor_fingerprint(fm_2ev_feats),
        _origin_provenance=(fm_2ev_doc.clone(), fm_2ev_ev.clone(), fm_2ev_mod.clone()),
        _origin_seal=v66._compute_fine_mem_seal(fm_2ev_feats, fm_2ev_pos, fm_2ev_doc, fm_2ev_ev, fm_2ev_mod, fm_2ev_val),
        _origin_sealed=True,
    )
    meta_2ev = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 2), dtype=torch.int64, device=device),
        is_lex=torch.ones((1, 2), dtype=torch.bool, device=device),
        modality=torch.zeros((1, 2), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        event_id=torch.tensor([[0, 1]], dtype=torch.int64, device=device),
        span_id=torch.tensor([[0, 1]], dtype=torch.int64, device=device),
        route=None,
        fine_mem=fm_2ev,
    )
    h_2ev = torch.randn(1, 2, 256, device=device)
    _, s_2ev = sh.compute_compactness_loss(h_2ev, meta_2ev, tile_size=4, anti_collapse_weight=0.0)
    assert s_2ev["compact_r2"] == 0.0 and s_2ev["mean_page_radius"] == 0.0, s_2ev
    ev_2ev = sh.evaluate_3tier_and_lowrank(h_2ev, meta_2ev, query_pos=1, tile_size=4, eps_tol=1e-6, ranks=(), include_zero_order=True)
    assert ev_2ev["modes"]["zero_order"]["mean_tiles_opened"] == 0.0, f"B4 R3 merged distinct visible events: {ev_2ev}"
    # #9 (B4 R4): Post-filter page counts & economics reflect ACTUAL 2 visible pages (2 records/page, 256 raw scalars, 0.5078 ratio)!
    assert ev_2ev["n_pages"] == 2 and ev_2ev["n_tiles"] == 2, f"B4 R4 page count wrong: {ev_2ev}"
    assert ev_2ev["records_per_page"] == 2 and ev_2ev["raw_page_kv_scalars"] == 256, f"B4 R4 economics wrong: {ev_2ev}"
    assert abs(ev_2ev["modes"]["zero_order"]["storage_ratio_vs_raw_kv"] - round(130 / 256, 4)) < 1e-6, ev_2ev
    # #9 (B4 R4): Independent k_v8 remaps correctly when earlier pages are filtered out by doc/event visibility!
    k_mem_2ev, _, _, _, _, _ = sh._build_memory(h_2ev, meta_2ev)
    # Page 0 is ev=0 (indices 0,1), Page 1 is ev=1 (indices 2,3). Query at pos=0 sees ONLY page 0 (orig_pid=0);
    # construct doc=[1,1,0,0] so query (doc=0) sees ONLY page 1 (orig_pid=1), while k_v8 page 0 is opposite sign!
    fm_vis_doc = torch.tensor([[1, 1, 0, 0]], dtype=torch.int64, device=device)
    fm_vis_ev = torch.tensor([[0, 0, 0, 0]], dtype=torch.int64, device=device)
    fm_vis = v66.FineEvidenceMemory(
        feats=fm_2ev_feats, doc_id=fm_vis_doc, event_id=fm_vis_ev, modality=fm_2ev_mod, valid=fm_2ev_val, pos_yx=fm_2ev_pos,
        _origin_feats_id=id(fm_2ev_feats), _origin_digest=v66._tensor_fingerprint(fm_2ev_feats),
        _origin_provenance=(fm_vis_doc.clone(), fm_vis_ev.clone(), fm_2ev_mod.clone()),
        _origin_seal=v66._compute_fine_mem_seal(fm_2ev_feats, fm_2ev_pos, fm_vis_doc, fm_vis_ev, fm_2ev_mod, fm_2ev_val),
        _origin_sealed=True,
    )
    meta_vis = dataclasses.replace(meta_2ev, fine_mem=fm_vis)
    # Sorted by (doc_id, event_id, spatial_tile): page 0 = doc 0 (indices 2,3), page 1 = doc 1 (indices 0,1).
    # Query doc=1 sees ONLY orig_pid=1; put exact key at k_v8[:, 1] and poisoned key at k_v8[:, 0]!
    k_v8_rem = torch.stack([-k_mem_2ev[:, 0], k_mem_2ev[:, 0]], dim=1)  # [1, 2, K_reads, d_mem]
    meta_vis_q1 = dataclasses.replace(meta_vis, doc_id=torch.ones((1, 2), dtype=torch.int64, device=device))
    ev_kv8 = sh.evaluate_3tier_and_lowrank(
        h_2ev, meta_vis_q1, query_pos=1, tile_size=4, eps_tol=1e-6, ranks=(), include_zero_order=True, k_v8=k_v8_rem
    )
    assert ev_kv8["n_pages"] == 1 and ev_kv8["modes"]["zero_order"]["mean_tiles_opened"] == 0.0, f"B4 R4 k_v8 remap failed: {ev_kv8}"

    # B4 R3 #2: Finite FP32 feature 1e10 under CPU FP16 autocast MUST produce finite loss AND finite weight grads!
    if device.type == "cpu":
        fm_amp_feats = torch.full((1, 16, 128), 1e10, dtype=torch.float32, requires_grad=True)
        meta_amp = dataclasses.replace(
            meta_id,
            fine_mem=v66.FineEvidenceMemory(
                feats=fm_amp_feats,
                doc_id=torch.zeros((1, 16), dtype=torch.int64),
                event_id=torch.zeros((1, 16), dtype=torch.int64),
                modality=torch.full((1, 16), v66.MODALITY_IMAGE, dtype=torch.int64),
                valid=torch.ones((1, 16), dtype=torch.bool),
                pos_yx=torch.zeros((1, 16, 2)),
            ),
        )
        sh.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.float16):
            l_amp, _ = sh.compute_compactness_loss(torch.zeros((1, 4, 256)), meta_amp, tile_size=4)
        assert torch.isfinite(l_amp), f"B4 R3 CPU FP16 autocast nonfinite loss: {l_amp}"
        l_amp.backward()
        assert torch.isfinite(sh.wk_fine.weight.grad).all(), "B4 R3 CPU FP16 autocast poisoned wk_fine.weight.grad!"
        sh.zero_grad(set_to_none=True)

    # 5. Verify Certified Low-Rank Page Moments (`r = full, 8, 4`) + Lazy 3-Tier Adaptive Evaluation (with & without rail!)
    eval_3t = model.semantic_head.evaluate_3tier_and_lowrank(
        h_full, meta, query_pos=logits.size(1) - 1,
        tile_size=4, eps_tol=0.5, ranks=(None, 8, 4), include_rail=True,
    )
    assert eval_3t["raw_page_kv_scalars"] == 2048
    assert eval_3t["full_cov_scalars"] == 4096
    assert eval_3t["include_rail"] is True
    assert eval_3t["modes"]["first_order_rank4"]["moment_scalars_per_page"] == 512
    assert eval_3t["modes"]["first_order_rank8"]["moment_scalars_per_page"] == 1024
    for m_name, m_info in eval_3t["modes"].items():
        assert m_info["cert_valid_rate"] == 1.0, f"{m_name} certificate violated: {m_info}"
        assert m_info["tol_satisfied_rate"] == 1.0, f"{m_name} tolerance violated: {m_info}"

    # 6. Accurate MAC comparison (`ChordV67` at `P = 256`, `P = 4096`, and `query_len=1` V3/V4 mode; closes D8!)
    macs_256 = estimate_forward_macs_v67(model, seq_len=32, img_hw=(64, 64))
    macs_256_q1 = estimate_forward_macs_v67(model, seq_len=32, img_hw=(64, 64), query_len=1)
    macs_v3_n13 = estimate_forward_macs_v67(model, seq_len=13, img_hw=(64, 64), query_len=1)
    macs_4096 = estimate_forward_macs_v67(model, seq_len=32, img_hw=(256, 256))
    assert macs_256["backbone_clos3_macs"] == 4 * 32 * 159744, macs_256
    assert macs_256["vision_lean_dominant_macs"] == 2 * 16_220_160, macs_256
    assert macs_256["vision_scan_macs"] == 2 * 4 * 256 * 128, macs_256
    assert macs_256_q1["lm_head_macs"] == 1 * 256 * 20, macs_256_q1
    assert macs_256_q1["semantic_head_macs"] < macs_256["semantic_head_macs"]
    # #17 (D8 R4): Exact CUDA scalar window dot-products (91 causal pairs -> 199,680 MACs at n=13, W=24)
    # separated cleanly from rectangular N*min(N,W) capacity upper bound (359,424 MACs) and eager block-padded work!
    assert macs_v3_n13["terminal_readout_macs"] == 13 * 2 * 256, macs_v3_n13
    assert macs_v3_n13["backbone_window_logical_macs"] == 4 * (2 * 91 * 256 + 13 * 256) == 199680, macs_v3_n13
    assert macs_v3_n13["backbone_window_cuda_actual_macs"] == 199680, macs_v3_n13
    assert macs_v3_n13["backbone_window_cuda_capacity_macs"] == 4 * (2 * 169 * 256 + 13 * 256) == 359424, macs_v3_n13
    assert macs_v3_n13["backbone_window_padded_eager_macs"] > macs_v3_n13["backbone_window_cuda_capacity_macs"] > macs_v3_n13["backbone_window_cuda_actual_macs"]

    # 7. Round 5 #10 (B4): Rectangular image (8x32 -> hp=2, wp=8 -> 2 spatial pages) exact agreement
    # across stem, build_canonical_visual_page_ids, GAT compactness, and evaluate_3tier_and_lowrank!
    rect_img = torch.randn(1, 3, 8, 32, device=device)
    _, _, rect_pos, _, rect_stem_tids = model.vision_stem(rect_img, return_simplex=True)
    x0_r, meta_r = model.prepare_text_and_image(prefix[:1], rect_img, suffix[:1])
    assert meta_r.fine_mem is not None and meta_r.fine_mem.feats.size(1) == 16
    p_rect, _, _, n_rect_sp = build_canonical_visual_page_ids(
        meta_r.fine_mem.doc_id, meta_r.fine_mem.event_id, tile_size=4, pos_yx=meta_r.fine_mem.pos_yx
    )
    assert n_rect_sp == 2, f"B4 #10: expected 2 spatial tiles for 8x32 (2x8 grid), got {n_rect_sp}"
    assert torch.equal(p_rect[0], rect_stem_tids[0]), f"B4 #10 stem/page mismatch: {p_rect[0]} vs {rect_stem_tids[0]}"
    st_r = model.states_from_prepared(x0_r, meta_r)
    h_r = model.norm_f((st_r.u + st_r.v) * 0.5)
    ev_r = model.semantic_head.evaluate_3tier_and_lowrank(
        h_r, meta_r, query_pos=h_r.size(1) - 1, tile_size=4, eps_tol=0.5, ranks=(4,), include_zero_order=True
    )
    assert ev_r["n_spatial_tiles"] == 2 and ev_r["n_pages"] == 2 and ev_r["records_per_page"] == 8, ev_r
    # Multi-image concatenated rectangular FineEvidenceMemory (`2 x 8x32 -> 4 pages`)
    fm_r0 = meta_r.fine_mem
    fm_r1 = v66.FineEvidenceMemory.from_trusted_external(
        feats=fm_r0.feats.detach().clone(),
        doc_id=fm_r0.doc_id.clone(),
        event_id=fm_r0.event_id + 1,
        modality=fm_r0.modality.clone(),
        valid=fm_r0.valid.clone(),
        pos_yx=fm_r0.pos_yx.detach().clone(),
    )
    fm_2r = v66.FineEvidenceMemory.concat([fm_r0, fm_r1])
    p_2r, _, _, n_2r_sp = build_canonical_visual_page_ids(
        fm_2r.doc_id, fm_2r.event_id, tile_size=4, pos_yx=fm_2r.pos_yx
    )
    assert n_2r_sp == 4 and int(p_2r.max().item()) == 3, f"B4 #10 multi-image rect failed: {n_2r_sp}, {p_2r}"

    # 8. Lean Part V §V.1 `semantic_proj_mode="clos3"` exact witness (`90,888` sem params, `995,916` total, `4,694,016` proj MACs!)
    try:
        ChordV67(vocab=20, dim=64, depth=1, n_heads=2, max_len=32, semantic_proj_mode="bad")
        raise AssertionError("Unknown semantic_proj_mode should fail closed!")
    except ValueError:
        pass
    model_c3 = ChordV67(
        vocab=20, dim=256, depth=4, n_heads=4, max_len=256,
        tie_embeddings=True, window=24, chunk_size=32,
        enable_vision=True, img_channels=3, patch_size=4, max_grid=32,
        vis_dim=128, vis_depth=2, vis_heads=4, n_summary_tokens=8,
        enable_semantic_head=True, semantic_k_reads=4, semantic_d_mem=64,
        semantic_proj_mode="clos3",
    ).to(device)
    sem_c3_params = sum(p.numel() for p in model_c3.semantic_head.parameters())
    tot_c3_params = sum(p.numel() for p in model_c3.parameters())
    assert sem_c3_params == 90888, f"Expected Lean Clos-3 semantic params=90888, got {sem_c3_params}"
    assert tot_c3_params == 995916, f"Expected Lean Clos-3 total T2b params=995916, got {tot_c3_params}"
    macs_c3 = estimate_forward_macs_v67(model_c3, seq_len=13, img_hw=(64, 64), query_len=1)
    assert macs_c3["semantic_proj_macs"] == 4694016, f"Expected Lean Clos-3 proj MACs=4694016, got {macs_c3}"
    # Verify Step-0 exact zero fusion + active Step-0 grad on fusion_out.b3 + full backward & O6 ATG step (0 AdamW!)
    groups_c3 = model_c3.optimizer_param_groups(base_lr=1e-3, base_wd=0.01)
    opt_c3 = opt67.ChordATGOptim(groups_c3, lr=1e-3, mode="O6", guard_gamma=0.1)
    x0_c3, meta_c3 = model_c3.prepare_text_and_image(prefix[:1], imgs[:1], suffix[:1])
    st_c3 = model_c3.states_from_prepared(x0_c3, meta_c3)
    h_c3 = model_c3.norm_f((st_c3.u + st_c3.v) * 0.5)
    out_c3_dense, _ = model_c3.semantic_head(h_c3, meta_c3, mode="dense")
    assert torch.allclose(out_c3_dense, h_c3, atol=1e-6), "Clos-3 Step-0 zero-fusion identity violated!"
    out_c3_paged, aux_c3_p = model_c3.semantic_head(h_c3, meta_c3, mode="paged", return_aux=True)
    assert torch.allclose(out_c3_paged, h_c3, atol=1e-6) and aux_c3_p is not None
    gat_c3, _ = model_c3.semantic_head.compute_compactness_loss(h_c3, meta_c3, tile_size=4)
    (out_c3_dense.pow(2).mean() + 0.05 * gat_c3).backward()
    assert model_c3.semantic_head.fusion_out.b3.grad is not None
    assert float(model_c3.semantic_head.fusion_out.b3.grad.abs().max().item()) > 0.0, "Zero grad on Clos-3 fusion_out.b3!"
    opt_c3.step()
    c3_o6 = opt_c3.persistent_state_bytes()
    assert c3_o6["adamw_groups"] == 0 and c3_o6["total_params"] == 995916, c3_o6
    # Verify secant + low-rank 3-tier eval on Clos-3 semantic head
    ev_c3 = model_c3.semantic_head.evaluate_3tier_and_lowrank(
        h_c3.detach(), meta_c3, query_pos=h_c3.size(1) - 1, tile_size=4, eps_tol=0.5,
        ranks=(8,), include_zero_order=False, moment_mode="secant", remote_tail_eps=1e-3,
    )
    assert ev_c3["modes"]["first_order_rank8"]["cert_valid_rate"] == 1.0, ev_c3
    assert ev_c3["modes"]["first_order_rank8"]["tol_satisfied_rate"] == 1.0, ev_c3
    # Verify width scaling d in (64, 256, 512, 1024, 2048) matches Lean clos3SemanticHeadParams exactly
    expected_clos3_by_d = {64: 11464, 256: 90888, 512: 247304, 1024: 723976, 2048: 1972232}
    for d_w, exp_p in expected_clos3_by_d.items():
        sh_w = SemanticEvidenceHeadV67(
            rail_dim=d_w, fine_dim=d_w // 2, k_reads=4, d_mem=d_w // 4, semantic_proj_mode="clos3"
        )
        got_p = sum(p.numel() for p in sh_w.parameters())
        assert got_p == exp_p, f"Clos-3 width d={d_w} expected {exp_p}, got {got_p}"

    # ---- Round 6 Astra Regressions (#10 & #11a) ----
    # #10: FP16 Clos-3 intermediate overflow from invisible future record (`h[:,1,:]=40000`, `b1=2I, b2=0.25I, b3=I`)
    # MUST keep `wk_rail.{b1,b2,b3}` gradients 100% finite!
    sh_r6 = SemanticEvidenceHeadV67(
        rail_dim=64, fine_dim=32, k_reads=2, d_mem=32, semantic_proj_mode="clos3"
    ).to(device=device, dtype=torch.float16)
    with torch.no_grad():
        for leg, sc in ((sh_r6.wk_rail.b1, 2.0), (sh_r6.wk_rail.b2, 0.25), (sh_r6.wk_rail.b3, 1.0)):
            leg.zero_()
            eye_k = torch.eye(leg.size(-1), device=device, dtype=torch.float16) * sc
            leg.copy_(eye_k.view(1, 1, leg.size(-1), leg.size(-1)).expand_as(leg))
        for leg in (sh_r6.wv_rail.b1, sh_r6.wv_rail.b2, sh_r6.wv_rail.b3, sh_r6.fusion_out.b3):
            leg.zero_()
            eye_k = torch.eye(leg.size(-1), device=device, dtype=torch.float16) * (0.1 if leg is sh_r6.fusion_out.b3 else 1.0)
            leg.copy_(eye_k.view(1, 1, leg.size(-1), leg.size(-1)).expand_as(leg))
    h_r6 = torch.ones(1, 2, 64, device=device, dtype=torch.float16)
    h_r6[:, 1, :] = 40000.0
    meta_r6 = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 2), dtype=torch.int64, device=device),
        is_lex=torch.ones((1, 2), dtype=torch.bool, device=device),
        modality=torch.zeros((1, 2), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        event_id=torch.tensor([[0, 1]], dtype=torch.int64, device=device),
        span_id=torch.tensor([[0, 1]], dtype=torch.int64, device=device),
        route=None,
        fine_mem=None,
    )
    out_r6, _ = sh_r6(h_r6, meta_r6, positions=0, mode="dense")
    assert torch.isfinite(out_r6).all(), f"R6 #10 query 0 output nonfinite: {out_r6}"
    out_r6.float().sum().backward()
    for nm_leg, leg in (("b1", sh_r6.wk_rail.b1), ("b2", sh_r6.wk_rail.b2), ("b3", sh_r6.wk_rail.b3)):
        assert leg.grad is not None and torch.isfinite(leg.grad).all(), f"R6 #10 wk_rail.{nm_leg}.grad poisoned!"

    # #11a: Rejected whole-model `load_state_dict` (NaN/+Inf/FP64-1e100 rail gain) MUST leave `blocks.0` untouched!
    import copy as _copy
    import pickle as _pickle
    orig_b0 = model.blocks[0].norm1.weight.detach().clone()
    orig_rn = model.vision_stem.rail_norm.weight.detach().clone()
    for bad_val in (float("nan"), float("inf"), torch.full_like(orig_rn, 1e100, dtype=torch.float64)):
        sd_bad = _copy.deepcopy(model.state_dict())
        sd_bad["blocks.0.norm1.weight"].add_(1.0)
        if isinstance(bad_val, torch.Tensor):
            sd_bad["vision_stem.rail_norm.weight"] = bad_val
        else:
            sd_bad["vision_stem.rail_norm.weight"][0] = bad_val
        try:
            model.load_state_dict(sd_bad)
            raise AssertionError(f"R6 #11a failed to reject bad rail gain {bad_val!r}!")
        except ValueError:
            pass
        assert torch.equal(model.blocks[0].norm1.weight, orig_b0), "R6 #11a mutated blocks.0 before raising!"
        assert torch.equal(model.vision_stem.rail_norm.weight, orig_rn), "R6 #11a mutated rail_norm before raising!"
    # R6-7: Wrong-shaped AND missing (strict=True) rail weight MUST also reject atomically without mutating blocks.0!
    sd_bad_shape = _copy.deepcopy(model.state_dict())
    sd_bad_shape["blocks.0.norm1.weight"].add_(1.0)
    sd_bad_shape["vision_stem.rail_norm.weight"] = sd_bad_shape["vision_stem.rail_norm.weight"][:-1].clone()
    try:
        model.load_state_dict(sd_bad_shape)
        raise AssertionError("R6-7 failed to reject wrong-shaped rail_norm.weight!")
    except RuntimeError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0), "R6-7 mutated blocks.0 on wrong-shaped rail weight!"
    sd_miss_rn = _copy.deepcopy(model.state_dict())
    sd_miss_rn["blocks.0.norm1.weight"].add_(1.0)
    del sd_miss_rn["vision_stem.rail_norm.weight"]
    try:
        model.load_state_dict(sd_miss_rn, strict=True)
        raise AssertionError("R6-7 failed to reject missing rail_norm.weight under strict=True!")
    except RuntimeError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0), "R6-7 mutated blocks.0 on missing rail weight!"
    # R2-2: Valid round-trip `load_state_dict(src.state_dict(), strict=True)` MUST succeed with tied aliases intact,
    # while mismatched tied aliases (`head.weight != emb.weight`) MUST reject atomically before mutation!
    sd_ok_rt = _copy.deepcopy(model.state_dict())
    model.load_state_dict(sd_ok_rt, strict=True)
    assert model.head.weight is model.emb.weight, "R2-2 broke tied head.weight/emb.weight alias!"
    sd_tie_bad = _copy.deepcopy(model.state_dict())
    sd_tie_bad["blocks.0.norm1.weight"].add_(1.0)
    sd_tie_bad["head.weight"] = sd_tie_bad["emb.weight"] + 1.0
    try:
        model.load_state_dict(sd_tie_bad, strict=True)
        raise AssertionError("R2-2 failed to reject mismatched tied head.weight/emb.weight!")
    except RuntimeError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0), "R2-2 mutated blocks.0 on mismatched tied alias!"
    # R7-4a & Adv F: sparse, meta, and mixed-dtype FP64/FP32 tied alias MUST reject atomically before mutation; strict=False skips missing keys!
    for r74_case in ("sparse_rail", "sparse_body", "meta_body", "mixed_tie"):
        sd_r74m = _copy.deepcopy(model.state_dict())
        sd_r74m["blocks.0.norm1.weight"].add_(1.0)
        if r74_case == "sparse_rail":
            sd_r74m["vision_stem.rail_norm.weight"] = sd_r74m["vision_stem.rail_norm.weight"].to_sparse()
        elif r74_case == "sparse_body":
            sd_r74m["norm_f.weight"] = sd_r74m["norm_f.weight"].to_sparse()
        elif r74_case == "meta_body":
            sd_r74m["norm_f.weight"] = torch.empty_like(sd_r74m["norm_f.weight"], device="meta")
        elif r74_case == "mixed_tie":
            sd_r74m["head.weight"] = sd_r74m["emb.weight"].double() + (2.0 ** -40)
        try:
            model.load_state_dict(sd_r74m, strict=True)
            raise AssertionError(f"R7-4a failed to reject {r74_case} state_dict!")
        except RuntimeError:
            pass
        assert torch.equal(model.blocks[0].norm1.weight, orig_b0), f"R7-4a mutated blocks.0 on {r74_case}!"
    sd_r74_non_strict = {k: v.clone() for k, v in model.state_dict().items() if k != "vision_stem.rail_norm.weight"}
    model.load_state_dict(sd_r74_non_strict, strict=False)
    # R8-2 + Adv F: overlapping transposed storage, assign=True, AND FP32 16777216 vs INT64 16777217 tied alias MUST reject atomically!
    orig_b0_r82 = model.blocks[0].norm1.weight.detach().clone()
    sd_r82_ov = model.state_dict()
    sd_r82_ov["blocks.0.norm1.weight"] = model.blocks[0].norm1.weight.detach() + 1.0
    sd_r82_ov["semantic_head.wq.weight"] = sd_r82_ov["semantic_head.wq.weight"].transpose(-1, -2)
    try:
        model.load_state_dict(sd_r82_ov, strict=True)
        raise AssertionError("R8-2 failed to reject overlapping transposed semantic_head.wq.weight!")
    except RuntimeError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82), "R8-2 mutated blocks.0 on overlapping transpose!"
    sd_r82_as = _copy.deepcopy(model.state_dict())
    sd_r82_as["blocks.0.norm1.weight"].add_(1.0)
    try:
        model.load_state_dict(sd_r82_as, strict=True, assign=True)
        raise AssertionError("R8-2 failed to reject assign=True on ChordV67!")
    except ValueError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82) and (model.head.weight is model.emb.weight), "R8-2 broke atomicity/aliasing on assign=True!"
    sd_r82_i64 = _copy.deepcopy(model.state_dict())
    sd_r82_i64["blocks.0.norm1.weight"].add_(1.0)
    sd_r82_i64["emb.weight"] = torch.full_like(model.emb.weight, 16777216.0, dtype=torch.float32)
    sd_r82_i64["head.weight"] = torch.full(model.head.weight.shape, 16777217, dtype=torch.int64, device=device)
    try:
        model.load_state_dict(sd_r82_i64, strict=True)
        raise AssertionError("R8-2/Adv F failed to reject FP32 16777216 vs INT64 16777217 tied alias!")
    except RuntimeError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82), "R8-2 mutated blocks.0 on mixed int/float tie!"
    # R9-1, R9-2, R9-3: numpy-backed distinct-storage overlap, wrapper/metadata assign_to_params_buffers, & uint64 tie!
    if device.type == "cpu":
        sd_r91m = model.state_dict()
        sd_r91m["blocks.0.norm1.weight"] = model.blocks[0].norm1.weight.detach() + 1.0
        sd_r91m["norm_f.weight"] = torch.from_numpy(sd_r91m["emb.weight"].numpy()[1])
        try:
            model.load_state_dict(sd_r91m, strict=True)
            raise AssertionError("R9-1 failed to reject numpy-backed emb.weight[1] overlap in ChordV67!")
        except RuntimeError:
            pass
        assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82), "R9-1 mutated blocks.0!"
    sd_r92_meta = _copy.deepcopy(model.state_dict())
    sd_r92_meta["blocks.0.norm1.weight"].add_(1.0)
    sd_r92_meta._metadata = {"blocks.0": {"assign_to_params_buffers": True}}  # type: ignore[attr-defined]
    try:
        model.load_state_dict(sd_r92_meta, strict=True)
        raise AssertionError("R9-2 failed to reject state_dict._metadata assign_to_params_buffers=True!")
    except ValueError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82), "R9-2 metadata mutated blocks.0!"
    wrap_m92 = nn.Sequential(model)
    sd_wm92 = _copy.deepcopy(wrap_m92.state_dict())
    sd_wm92["0.blocks.0.norm1.weight"].add_(1.0)
    try:
        wrap_m92.load_state_dict(sd_wm92, strict=True, assign=True)
        raise AssertionError("R9-2 failed to reject nn.Sequential(model).load_state_dict(..., assign=True)!")
    except ValueError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82) and (model.head.weight is model.emb.weight), "R9-2 wrapper assign mutated!"
    if hasattr(torch, "uint64"):
        sd_r93_u64 = _copy.deepcopy(model.state_dict())
        sd_r93_u64["blocks.0.norm1.weight"].add_(1.0)
        sd_r93_u64["emb.weight"] = torch.full(model.emb.weight.shape, 18446744073709551615, dtype=torch.uint64, device=device)
        sd_r93_u64["head.weight"] = torch.full_like(model.head.weight, -1.0, dtype=torch.float32)
        try:
            model.load_state_dict(sd_r93_u64, strict=True)
            raise AssertionError("R9-3 failed to reject uint64(2^64-1) vs FP32(-1)!")
        except RuntimeError:
            pass
        assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82), "R9-3 mutated blocks.0!"
    # R10-1: Nested descendant assign_to_params_buffers (`0.head` & `0.semantic_head.fine_pos_proj`) under nn.Sequential(model)
    # AND UserDict `_metadata` MUST roll back atomically leaving blocks.0 untouched AND `head.weight is emb.weight` intact!
    from collections import UserDict as _UserDict
    for desc_key in ("0.head", "0.semantic_head.fine_pos_proj"):
        sd_w10m = _copy.deepcopy(wrap_m92.state_dict())
        sd_w10m["0.blocks.0.norm1.weight"].add_(1.0)
        sd_w10m._metadata = {desc_key: {"assign_to_params_buffers": True}}  # type: ignore[attr-defined]
        try:
            wrap_m92.load_state_dict(sd_w10m, strict=True)
            raise AssertionError(f"R10-1 failed to reject nested {desc_key} assign_to_params_buffers under wrapper!")
        except ValueError:
            pass
        assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82) and (model.head.weight is model.emb.weight), (
            f"R10-1 broke atomicity/aliasing on nested {desc_key}!"
        )
    sd_ud10m = _copy.deepcopy(model.state_dict())
    sd_ud10m["blocks.0.norm1.weight"].add_(1.0)
    sd_ud10m._metadata = _UserDict({"head": _UserDict({"assign_to_params_buffers": True})})  # type: ignore[attr-defined]
    try:
        model.load_state_dict(sd_ud10m, strict=True)
        raise AssertionError("R10-1 failed to reject UserDict _metadata on ChordV67!")
    except ValueError:
        pass
    assert torch.equal(model.blocks[0].norm1.weight, orig_b0_r82) and (model.head.weight is model.emb.weight), "R10-1 UserDict broke atomicity!"
    # R10-3: Positive-tolerance (`eps_tol=0.5`) full-opening with instrumented `cert_l2=1e-8` MUST raise ValueError before rounding!
    orig_q_r103 = vis67.Adaptive3TierVisualMemory.query
    def _fake_q_r103(*a, **kw):
        r = orig_q_r103(*a, **kw)
        if r["n_tiles_opened"] == r["n_tiles_total"] and r["n_tiles_total"] > 0:
            r["cert_l2"] = 1e-8
        return r
    vis67.Adaptive3TierVisualMemory.query = staticmethod(_fake_q_r103)  # type: ignore[assignment]
    try:
        try:
            model.semantic_head.evaluate_3tier_and_lowrank(
                h_full, meta, query_pos=logits.size(1) - 1, tile_size=4, eps_tol=0.5, ranks=(4,), include_rail=True
            )
            raise AssertionError("R10-3 failed to reject full-opening cert_l2=1e-8 at eps_tol=0.5!")
        except ValueError:
            pass
    finally:
        vis67.Adaptive3TierVisualMemory.query = orig_q_r103  # type: ignore[assignment]
    # R6-6: Compactness training MUST exclude leg-1 Clos-3 overflow (`x[:,1,:]=2e38`) -> exact 0.0 compactness & radius!
    sh_c_r66 = SemanticEvidenceHeadV67(
        rail_dim=64, fine_dim=64, k_reads=2, d_mem=32, semantic_proj_mode="clos3"
    ).to(device)
    with torch.no_grad():
        for leg, sc in ((sh_c_r66.wk_fine.b1, 2.0), (sh_c_r66.wk_fine.b2, 1.0), (sh_c_r66.wk_fine.b3, 1.0)):
            leg.zero_()
            eye_k = torch.eye(leg.size(-1), device=device, dtype=leg.dtype) * sc
            leg.copy_(eye_k.view(1, 1, leg.size(-1), leg.size(-1)).expand_as(leg))
    x_r66 = torch.ones(1, 2, 64, device=device)
    x_r66[:, 1, :] = 2.0e38
    fm_r66 = v66.FineEvidenceMemory(
        feats=x_r66,
        doc_id=torch.zeros(1, 2, dtype=torch.int64, device=device),
        event_id=torch.zeros(1, 2, dtype=torch.int64, device=device),
        modality=torch.ones(1, 2, dtype=torch.int64, device=device),
        valid=torch.ones(1, 2, dtype=torch.bool, device=device),
        pos_yx=None,
    )
    h_r66 = torch.zeros(1, 2, 64, device=device)
    meta_r66 = v66.MultimodalBatchMeta(
        lexical_id=torch.ones((1, 2), dtype=torch.int64, device=device),
        is_lex=torch.ones((1, 2), dtype=torch.bool, device=device),
        modality=torch.zeros((1, 2), dtype=torch.int64, device=device),
        doc_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        event_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        span_id=torch.zeros((1, 2), dtype=torch.int64, device=device),
        route=None,
        fine_mem=fm_r66,
    )
    l_r66, st_r66 = sh_c_r66.compute_compactness_loss(h_r66, meta_r66, tile_size=4, anti_collapse_weight=0.0)
    assert float(l_r66.item()) == 0.0 and float(st_r66["mean_page_radius"]) == 0.0, f"R6-6 compactness polluted: {l_r66}, {st_r66}"
    # Root pre-load hook MUST keep `ChordV67` picklable!
    _ = _pickle.loads(_pickle.dumps(model_c3.cpu()))
    model_c3.to(device)

    return {
        "device": str(device),
        "params": {
            "backbone_and_pointers": backbone_params,
            "semantic_head": sem_params,
            "vision_stem": vis_params,
            "total": total_params,
            "clos3_semantic_head": sem_c3_params,
            "clos3_total": tot_c3_params,
        },
        "o6_optimizer_state": {
            "adamw_groups": o6_stats["adamw_groups"],
            "total_persistent_bytes": o6_stats["total_persistent_bytes"],
            "o7_persistent_bytes": o7_stats["total_persistent_bytes"],
            "adamw_equiv_bytes": o6_stats["adamw_equiv_bytes"],
            "savings_vs_adamw_pct": o6_stats["savings_vs_adamw_pct"],
        },
        "reversible_q30_max_err": rec_err,
        "rail_norm_post_step_max": round(max_rn, 6),
        "gat_stats": gat_stats,
        "lowrank_3tier_audit": eval_3t,
        "macs_64x64_P256": macs_256,
        "macs_64x64_P256_q1": macs_256_q1,
        "macs_256x256_P4096": macs_4096,
        "macs_clos3_v3_n13": macs_c3,
        "status": "PASS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChordV67 self-test")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(self_test(), indent=2))
