# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Turnkey zero-backprop Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B Chord MoE + N-Gram transpiler."""

from __future__ import annotations

import dataclasses
import gc
import traceback
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_bridge_decode.hf_transpiler import transpile_qwen2_to_chord_bridge_v80
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    Step1HeadBudgetManifestV80,
    Step1ParamAndVramLedgerV80,
    Step1TranspileConfigV80,
    compute_step1_param_and_vram_ledger_v80,
)
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import (
    build_calibrated_bridge_config_v80,
    calibrate_step1_head_budgets_v80,
    forward_backbone_hidden_masked_v80,
)
from chord_v80.qwen25_7b_moe_transpile.moe_layer_builder import (
    LayerMoEConversionReportV80,
    build_pruned_residual_moe_layer_v80,
    solve_optional_dp_k_schedule_v80,
)
from chord_v80.qwen25_7b_moe_transpile.ngram_memory import (
    NGramResidualAttachmentV80,
    ResidentNGramConfigV80,
    ResidentNGramMemoryV80,
    extract_output_cache_v80,
    fit_lossless_ngram_residual_v80,
    kv_cache_seq_len_v80,
)
from chord_v80.qwen25_7b_moe_transpile.o6_healing import run_step1_o6_selective_healing_v80
from chord_v80.swiglu_subcircuit.residual_moe import AdditiveResidualMoELayerV80
from chord_v80.swiglu_subcircuit.shared_collector import (
    LayerSwiGLUStatsV80,
    collect_shared_swiglu_stats_v80,
    extract_swiglu_layers_v80,
)
from chord_v80.transpile_recipe.mtp_fisher_trainer import (
    MTPConfigV80,
    MTPFitReportV80,
    SharedBasisMTPHeadV80,
    fit_shared_basis_mtp_zero_backprop_v80,
)
from chord_v80.transpile_recipe.offline_hadamard_and_bridge import (
    OfflineValueHadamardHandleV80,
    Stage1BridgeHandleV80,
    apply_offline_value_hadamard_v80,
    compose_hadamard_and_chord_bridge_v80,
)

__all__ = [
    "LayerMoEConversionReportV80",
    "Qwen25MoETranspileHandleV80",
    "build_pruned_residual_moe_layer_v80",
    "transpile_qwen25_to_chord_moe_v80",
]


def _should_offload_backups_v80(config: Step1TranspileConfigV80, dev: torch.device) -> bool:
    """Return True when rollback backups should be offloaded to CPU RAM (frees >12.2 GiB on 24 GiB L4!)."""
    return (config.restore_backup_device == "cpu") and (dev.type != "cpu") and (not _is_fake_mode_active())


def _empty_cuda_cache_safe_v80(dev: torch.device) -> None:
    if (not _is_fake_mode_active()) and dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _move_hadamard_snapshots_device_v80(hdl: OfflineValueHadamardHandleV80 | None, target_dev: torch.device) -> None:
    """Offload or restore ``OfflineValueHadamardHandleV80._snapshots`` to/from CPU RAM (frees ~822 MB L4 VRAM!)."""
    if hdl is None or _is_fake_mode_active():
        return
    hdl._snapshots = [
        dataclasses.replace(
            snap,
            v_weight=snap.v_weight.to(device=target_dev),
            v_bias=(snap.v_bias.to(device=target_dev) if snap.v_bias is not None else None),
            o_weight=snap.o_weight.to(device=target_dev),
        )
        for snap in hdl._snapshots
    ]


_kv_cache_seq_len_v80 = kv_cache_seq_len_v80
_extract_output_cache_v80 = extract_output_cache_v80
_NGramResidualAttachmentV80 = NGramResidualAttachmentV80


def _extract_unpadded_mtp_hidden_v80(h_post: Tensor, mask_dev: Tensor | None, gamma: int) -> Tensor:
    """Slice strictly unpadded valid token prefix for MTP fitting so trailing EOS pads never contaminate MTP."""
    if mask_dev is None or _is_fake_mode_active():
        return h_post
    b_sz, d_m = int(h_post.size(0)), int(h_post.size(2))
    vm = mask_dev.to(device=h_post.device, dtype=torch.bool)
    row_counts = vm.to(torch.int64).sum(dim=1)
    min_v = int(row_counts.amin().item())
    if min_v >= int(gamma) + 1:
        perm = torch.argsort(vm.to(torch.int64), dim=1, descending=True, stable=True)[:, :min_v]
        return h_post.gather(1, perm.unsqueeze(-1).expand(b_sz, min_v, d_m))
    best_r = int(row_counts.argmax().item())
    best_n = int(row_counts[best_r].item())
    if best_n >= int(gamma) + 1:
        perm0 = torch.argsort(vm[best_r].to(torch.int64), descending=True, stable=True)[:best_n]
        return h_post[best_r].index_select(0, perm0).unsqueeze(0)
    return h_post


def _build_unpadded_swiglu_tiers_v80(
    cal_dev: Tensor, mask_dev: Tensor | None
) -> tuple[dict[str, Tensor], dict[str, Tensor] | None]:
    """R3-P1-3(a): Strip pads per row so zero pad tokens ever enter sealed ``shared_collector.py``."""
    if mask_dev is None or _is_fake_mode_active():
        return {"cal": cal_dev}, ({"cal": mask_dev} if mask_dev is not None else None)
    vm = mask_dev.to(device=cal_dev.device, dtype=torch.bool)
    counts = vm.to(torch.int64).sum(dim=1).to("cpu").tolist()
    tiers: dict[str, Tensor] = {}
    for bi, cnt_raw in enumerate(counts):
        cnt = int(cnt_raw)
        if cnt <= 0:
            continue
        perm = torch.argsort(vm[bi].to(torch.int64), descending=True, stable=True)[:cnt]
        tiers[f"cal_{bi}"] = cal_dev[bi].index_select(0, perm).unsqueeze(0).contiguous()
    if not tiers:
        return {"cal": cal_dev}, {"cal": mask_dev}
    return tiers, None


class Qwen25MoETranspileHandleV80:
    """Reversible transactional handle with zero-overlap incremental L4-safe ``restore()``."""

    def __init__(
        self,
        *,
        model: nn.Module,
        config: Step1TranspileConfigV80,
        ledger: Step1ParamAndVramLedgerV80,
        head_budget_manifest: Step1HeadBudgetManifestV80,
        stage1_bridge: Stage1BridgeHandleV80 | None,
        hadamard_only: OfflineValueHadamardHandleV80 | None,
        orig_mlps: dict[int, tuple[nn.Module, nn.Module, torch.device]],
        moe_layers: dict[int, AdditiveResidualMoELayerV80],
        layer_reports: list[LayerMoEConversionReportV80],
        ngram_memory: ResidentNGramMemoryV80 | None,
        ngram_attachment: _NGramResidualAttachmentV80 | None,
        ngram_fit_report: dict[str, Any],
        mtp_head: SharedBasisMTPHeadV80 | None,
        mtp_fit_report: MTPFitReportV80 | None,
        dp_report: dict[str, Any] | None,
        o6_heal_report: dict[str, Any] | None = None,
        orig_tied_embed: tuple[nn.Module, nn.Parameter] | None = None,
        hadamard_orig_device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.ledger = ledger
        self.head_budget_manifest = head_budget_manifest
        self.stage1_bridge = stage1_bridge
        self.hadamard_only = hadamard_only
        self._orig_mlps = orig_mlps
        self.moe_layers = moe_layers
        self.layer_reports = layer_reports
        self.ngram_memory = ngram_memory
        self._ngram_attachment = ngram_attachment
        self.ngram_fit_report = ngram_fit_report
        self.mtp_head = mtp_head
        self.mtp_fit_report = mtp_fit_report
        self.dp_report = dp_report
        self.o6_heal_report = o6_heal_report
        self._orig_tied_embed = orig_tied_embed
        self._hadamard_orig_device = hadamard_orig_device
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def reset_ngram_history(self) -> None:
        if self._ngram_attachment is not None:
            self._ngram_attachment.reset_history()

    def restore(self) -> None:
        """Incremental zero-overlap dense restore (free N-gram/MTP + swap 1 MLP layer at a time -> L4-safe!)."""
        if not self._active:
            return
        if self._ngram_attachment is not None:
            self._ngram_attachment.remove()
            self._ngram_attachment = None
        # R2-P0-1(a) + live L4 fix: Release 3.5 GB bridge reusable KV cache & N-gram/MTP BEFORE restoring dense MLPs!
        if self.stage1_bridge is not None:
            self.stage1_bridge.bridge_wrapper.restore()
        self.ngram_memory = None
        self.mtp_head = None
        if not _is_fake_mode_active():
            gc.collect()
            if self._orig_mlps:
                _empty_cuda_cache_safe_v80(next(iter(self._orig_mlps.values()))[2])
        last_dev: torch.device | None = None
        for li in list(self._orig_mlps.keys()):
            layer_mod, orig_mlp, orig_dev = self._orig_mlps[li]
            last_dev = orig_dev
            old_moe = self.moe_layers.pop(li, None)
            layer_mod.mlp = nn.Identity()
            del old_moe
            if not _is_fake_mode_active():
                _empty_cuda_cache_safe_v80(orig_dev)
                orig_mlp.to(device=orig_dev)
            layer_mod.mlp = orig_mlp
            self._orig_mlps.pop(li, None)
        if last_dev is not None:
            _empty_cuda_cache_safe_v80(last_dev)
        if self.stage1_bridge is not None:
            if self._hadamard_orig_device is not None:
                _move_hadamard_snapshots_device_v80(self.stage1_bridge.hadamard_handle, self._hadamard_orig_device)
            self.stage1_bridge.restore()
        if self.hadamard_only is not None:
            if self._hadamard_orig_device is not None:
                _move_hadamard_snapshots_device_v80(self.hadamard_only, self._hadamard_orig_device)
            self.hadamard_only.restore()
        if self._orig_tied_embed is not None:
            emb_mod, orig_param = self._orig_tied_embed
            emb_mod.weight = orig_param
        self._active = False

    def __enter__(self) -> Qwen25MoETranspileHandleV80:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()

    def summary_dict(self) -> dict[str, Any]:
        """Serialize complete Step 1 transpilation summary (strict RFC-8259 JSON compatible)."""
        n_rep = float(max(1, len(self.layer_reports)))
        mean_sp = sum(r.cal_rel_l2_sparse for r in self.layer_reports) / n_rep
        mean_ao = sum(r.cal_rel_l2_all_on for r in self.layer_reports) / n_rep
        return {
            "active": self._active,
            "ledger": self.ledger.to_dict(),
            "rule6_head_budget_manifest": self.head_budget_manifest.to_manifest_dict(),
            "hadamard_applied": bool(
                (self.stage1_bridge is not None and self.stage1_bridge.hadamard_handle is not None)
                or (self.hadamard_only is not None)
            ),
            "bridge_installed": self.stage1_bridge is not None,
            "untied_shared_embeddings": self._orig_tied_embed is not None,
            "num_moe_layers": len(self.moe_layers),
            "mean_layer_cal_rel_l2_sparse": float(mean_sp),
            "mean_layer_cal_rel_l2_all_on": float(mean_ao),
            "all_router_solvers_ok": all(r.router_solver_ok for r in self.layer_reports),
            "all_bg_solvers_ok": all(r.bg_solver_ok for r in self.layer_reports),
            "layer_reports": [r.to_dict() for r in self.layer_reports],
            "ngram_fit_report": dict(self.ngram_fit_report),
            "ngram_resident_bytes": self.ngram_memory.resident_bytes() if self.ngram_memory is not None else 0,
            "mtp_fitted": self.mtp_head is not None,
            "mtp_fit_report": (
                self.mtp_fit_report.to_dict()
                if (self.mtp_fit_report is not None and hasattr(self.mtp_fit_report, "to_dict"))
                else None
            ),
            "dp_heterogeneous_k_report": self.dp_report,
            "o6_heal_report": self.o6_heal_report,
        }


@torch.no_grad()
def transpile_qwen25_to_chord_moe_v80(
    model: nn.Module,
    cal_input_ids: Tensor,
    config: Step1TranspileConfigV80,
    *,
    cal_attention_mask: Tensor | None = None,
    max_cached_tokens: int = 64,
    max_batch_tokens: int = 2048,
) -> Qwen25MoETranspileHandleV80:
    """Execute full transactional zero-backprop Step 1 Dense -> ~5.9B Chord MoE + N-Gram + MTP transpilation."""
    config.validate()
    bb, layer_refs = extract_swiglu_layers_v80(model)
    n_layers = len(layer_refs)
    dev = layer_refs[0].gate_proj.weight.device
    dt = layer_refs[0].gate_proj.weight.dtype
    cal_dev = cal_input_ids.to(device=dev)
    mask_dev = cal_attention_mask.to(device=dev, dtype=torch.bool) if cal_attention_mask is not None else None
    offload_cpu = _should_offload_backups_v80(config, dev)

    ledger = compute_step1_param_and_vram_ledger_v80(
        config,
        kv_dtype=dt,
        cal_batch_size=max(1, int(cal_dev.size(0))),
        cal_seq_len=max(1, int(cal_dev.size(1))),
    )
    manifest = calibrate_step1_head_budgets_v80(
        model,
        cal_dev,
        config,
        attention_mask=mask_dev,
        max_batch_tokens=max_batch_tokens,
    )
    bridge_cfg = build_calibrated_bridge_config_v80(
        config,
        manifest,
        num_layers=n_layers,
        num_q_heads=config.num_q_heads,
    )
    swiglu_tiers, swiglu_masks = _build_unpadded_swiglu_tiers_v80(cal_dev, mask_dev)
    swiglu_obs = collect_shared_swiglu_stats_v80(
        model,
        swiglu_tiers,
        scored_masks=swiglu_masks,
        max_cached_tokens_per_tier=max_cached_tokens,
        max_batch_tokens=max_batch_tokens,
        cov_layer_indices=(),
        collect_input_cov=False,
        collect_output_cov=False,
        seed=config.seed,
    )
    layer_stats: dict[int, LayerSwiGLUStatsV80] = swiglu_obs["layer_stats"]
    h_teacher_final = forward_backbone_hidden_masked_v80(
        bb, cal_dev, attention_mask=mask_dev, max_batch_tokens=max_batch_tokens
    )

    dp_report: dict[str, Any] | None = None
    if config.use_dp_heterogeneous_k:
        k_schedule, dp_report = solve_optional_dp_k_schedule_v80(layer_refs, layer_stats, config)
    else:
        k_schedule = [config.k_active] * n_layers

    orig_tied_embed: tuple[nn.Module, nn.Parameter] | None = None
    stage1_bridge: Stage1BridgeHandleV80 | None = None
    hadamard_only: OfflineValueHadamardHandleV80 | None = None
    orig_mlps: dict[int, tuple[nn.Module, nn.Module, torch.device]] = {}
    moe_layers: dict[int, AdditiveResidualMoELayerV80] = {}
    layer_reports: list[LayerMoEConversionReportV80] = []
    ngram_mod: ResidentNGramMemoryV80 | None = None
    ngram_att: _NGramResidualAttachmentV80 | None = None
    ngram_fit_rep: dict[str, Any] = {"fitted": False, "lossless_gate_accepted": False, "alpha_used": 0.0}
    mtp_head: SharedBasisMTPHeadV80 | None = None
    mtp_rep: MTPFitReportV80 | None = None
    o6_rep: dict[str, Any] | None = None
    moe_l: Any = None
    defer_bridge = bool(config.install_bridge and int(config.o6_heal_steps) > 0 and not _is_fake_mode_active())

    try:
        if bb.is_tied_embeddings and isinstance(getattr(bb.embed_tokens, "weight", None), nn.Parameter):
            orig_p = bb.embed_tokens.weight
            orig_tied_embed = (bb.embed_tokens, orig_p)
            bb.embed_tokens.weight = nn.Parameter(orig_p.detach().clone(), requires_grad=False)

        if config.install_bridge and not defer_bridge:
            stage1_bridge = compose_hadamard_and_chord_bridge_v80(
                model,
                bridge_config=bridge_cfg,
                apply_hadamard=config.apply_hadamard,
                hadamard_verify_tol=config.hadamard_verify_tol,
            )
            if offload_cpu:
                _move_hadamard_snapshots_device_v80(stage1_bridge.hadamard_handle, torch.device("cpu"))
        elif config.apply_hadamard:
            hadamard_only = apply_offline_value_hadamard_v80(model, verify_tol=config.hadamard_verify_tol)
            if offload_cpu:
                _move_hadamard_snapshots_device_v80(hadamard_only, torch.device("cpu"))

        for ref in layer_refs:
            li = ref.layer_idx
            moe_l, rep_l = build_pruned_residual_moe_layer_v80(
                ref,
                layer_stats[li],
                config,
                k_active_override=k_schedule[li],
            )
            orig_mlp = ref.mlp_module
            # R2-P1-1: Record orig_mlps BEFORE mutating layer_module.mlp or offloading to CPU!
            orig_mlps[li] = (ref.layer_module, orig_mlp, dev)
            ref.layer_module.mlp = moe_l
            moe_layers[li] = moe_l
            if offload_cpu:
                orig_mlp.to(device="cpu")
            layer_reports.append(rep_l)

        del layer_stats, swiglu_obs
        _empty_cuda_cache_safe_v80(dev)

        if config.enable_ngram_memory:
            h_student_pre = forward_backbone_hidden_masked_v80(
                bb, cal_dev, attention_mask=mask_dev, max_batch_tokens=max_batch_tokens
            )
            res_target = (h_teacher_final - h_student_pre).to(dtype=dt)
            ng_cfg = ResidentNGramConfigV80(
                d_model=config.d_model,
                num_heads=config.ngram_num_heads,
                num_buckets=config.ngram_num_buckets,
                embed_dim=config.ngram_embed_dim,
                max_alpha=config.ngram_max_alpha,
                seed=config.seed,
            )
            ngram_mod = ResidentNGramMemoryV80(ng_cfg, device=dev, dtype=dt)
            ngram_fit_rep = fit_lossless_ngram_residual_v80(
                ngram_mod,
                cal_dev,
                res_target,
                attention_mask=mask_dev,
                ridge_lambda=config.ngram_ridge_lambda,
            )
            ngram_att = _NGramResidualAttachmentV80(bb.text_backbone, bb.final_norm, ngram_mod)
            del h_student_pre, res_target

        if int(config.o6_heal_steps) > 0:
            layer_mod_map = {li: entry[0] for li, entry in orig_mlps.items()}
            o6_rep = run_step1_o6_selective_healing_v80(
                bb,
                layer_mod_map,
                moe_layers,
                ngram_mod,
                cal_dev,
                h_teacher_final,
                cal_mask=mask_dev,
                steps=int(config.o6_heal_steps),
                lr=float(config.o6_heal_lr),
                max_kl_regression=float(config.o6_max_kl_regression),
            )
        del h_teacher_final
        if not _is_fake_mode_active():
            gc.collect()
        _empty_cuda_cache_safe_v80(dev)

        if defer_bridge:
            bw = transpile_qwen2_to_chord_bridge_v80(model, config=bridge_cfg)
            stage1_bridge = Stage1BridgeHandleV80(model, hadamard_only, bw)
            hadamard_only = None

        if config.enable_mtp_head:
            h_student_post = forward_backbone_hidden_masked_v80(
                bb, cal_dev, attention_mask=mask_dev, max_batch_tokens=max_batch_tokens
            )
            h_mtp_in = _extract_unpadded_mtp_hidden_v80(h_student_post, mask_dev, config.mtp_gamma)[:4].contiguous()
            del h_student_post
            mtp_cfg = MTPConfigV80(
                gamma=config.mtp_gamma,
                rank_r=min(config.mtp_rank_r, config.d_model),
                feat_dim_n=min(config.mtp_feat_dim_n, config.d_model),
                active_vocab_m=min(config.mtp_active_vocab_m, config.vocab_size),
                ridge_lambda=config.mtp_ridge_lambda,
            )
            lm_b = getattr(bb.lm_head, "bias", None)
            # Offload decoder_layers (incl. MoE), embed_tokens & ngram_mod to CPU so MTP peak drops to ~11.5 GB!
            if offload_cpu:
                bb.decoder_layers.to(device="cpu")
                bb.embed_tokens.to(device="cpu")
                if ngram_mod is not None:
                    ngram_mod.to(device="cpu")
                gc.collect()
                _empty_cuda_cache_safe_v80(dev)
            try:
                mtp_head, mtp_rep = fit_shared_basis_mtp_zero_backprop_v80(
                    h_mtp_in,
                    bb.lm_head.weight.detach(),
                    lm_b.detach() if isinstance(lm_b, Tensor) else None,
                    config=mtp_cfg,
                    output_dtype=dt,
                )
            finally:
                if offload_cpu:
                    gc.collect()
                    _empty_cuda_cache_safe_v80(dev)
                    bb.decoder_layers.to(device=dev)
                    bb.embed_tokens.to(device=dev)
                    if ngram_mod is not None:
                        ngram_mod.to(device=dev)

        return Qwen25MoETranspileHandleV80(
            model=model,
            config=config,
            ledger=ledger,
            head_budget_manifest=manifest,
            stage1_bridge=stage1_bridge,
            hadamard_only=hadamard_only,
            orig_mlps=orig_mlps,
            moe_layers=moe_layers,
            layer_reports=layer_reports,
            ngram_memory=ngram_mod,
            ngram_attachment=ngram_att,
            ngram_fit_report=ngram_fit_rep,
            mtp_head=mtp_head,
            mtp_fit_report=mtp_rep,
            dp_report=dp_report,
            o6_heal_report=o6_rep,
            orig_tied_embed=orig_tied_embed,
            hadamard_orig_device=dev if offload_cpu else None,
        )
    except Exception as exc:
        # R3-P0-1(b): Drop traceback frame locals (e.g. MTP w64) & local refs BEFORE restoring dense MLPs on L4!
        traceback.clear_frames(exc.__traceback__)
        if ngram_att is not None:
            ngram_att.remove()
            ngram_att = None
        if stage1_bridge is not None:
            stage1_bridge.bridge_wrapper.restore()
        ngram_mod = None
        mtp_head = None
        moe_l = None
        if not _is_fake_mode_active():
            gc.collect()
            _empty_cuda_cache_safe_v80(dev)
        for li in list(orig_mlps.keys()):
            layer_mod, orig_mlp, orig_dev = orig_mlps[li]
            old_moe = moe_layers.pop(li, None)
            layer_mod.mlp = nn.Identity()
            del old_moe
            if not _is_fake_mode_active():
                _empty_cuda_cache_safe_v80(orig_dev)
                orig_mlp.to(device=orig_dev)
            layer_mod.mlp = orig_mlp
            orig_mlps.pop(li, None)
        if stage1_bridge is not None:
            if offload_cpu:
                _move_hadamard_snapshots_device_v80(stage1_bridge.hadamard_handle, dev)
            stage1_bridge.restore()
        if hadamard_only is not None:
            if offload_cpu:
                _move_hadamard_snapshots_device_v80(hadamard_only, dev)
            hadamard_only.restore()
        if orig_tied_embed is not None:
            emb_mod, orig_param = orig_tied_embed
            emb_mod.weight = orig_param
        raise
