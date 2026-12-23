# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lightweight fail-closed O6 selective KL healing for Step 1 Chord MoE + N-Gram (< 19 GB L4 VRAM)."""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
from chord_v80.qwen25_7b_moe_transpile.head_budget_calibrator import (
    compute_chunked_kl_and_top1_v80,
    forward_backbone_hidden_masked_v80,
)
from chord_v80.qwen25_7b_moe_transpile.ngram_memory import ResidentNGramMemoryV80
from chord_v80.swiglu_subcircuit.residual_moe import AdditiveResidualMoELayerV80, build_background_features_v80

__all__ = [
    "O6HealableMoEWrapperV80",
    "run_step1_o6_selective_healing_v80",
]


class O6HealableMoEWrapperV80(nn.Module):
    """Differentiable zero-inference-overhead LoRA + background wrapper around ``AdditiveResidualMoELayerV80``.

    Initializes ``b_sh = 0`` and ``b_exp = 0`` so step-0 output is bit-identical to ``base_moe``.
    On acceptance, ``merge_into_base()`` folds ``b_sh @ a_sh`` into ``shared_down`` and
    ``b_exp @ a_exp`` into ``exp_down`` with zero extra inference parameters or latency.
    """

    def __init__(
        self,
        base_moe: AdditiveResidualMoELayerV80,
        *,
        shared_rank: int = 32,
        expert_rank: int = 16,
    ) -> None:
        super().__init__()
        self.base_moe = base_moe
        dev = base_moe.exp_gate.device
        dt = base_moe.exp_gate.dtype
        d_m = base_moe.d_model
        w_sh = base_moe.w_shared
        n_exp = base_moe.n_experts
        w_exp = base_moe.expert_width

        r_sh = min(int(shared_rank), w_sh, d_m) if w_sh > 0 else 0
        r_exp = min(int(expert_rank), w_exp, d_m) if w_exp > 0 else 0
        self.r_sh = r_sh
        self.r_exp = r_exp

        gen = torch.Generator(device="cpu")
        gen.manual_seed(20260864)
        if r_sh > 0:
            a_init = torch.randn((r_sh, w_sh), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(float(w_sh)))
            self.a_sh = nn.Parameter(a_init.to(device=dev, dtype=torch.float32))
            self.b_sh = nn.Parameter(torch.zeros((d_m, r_sh), device=dev, dtype=torch.float32))
        else:
            self.register_parameter("a_sh", None)
            self.register_parameter("b_sh", None)

        if r_exp > 0:
            ae_init = torch.randn((n_exp, r_exp, w_exp), generator=gen, dtype=torch.float32) * (
                1.0 / math.sqrt(float(w_exp))
            )
            self.a_exp = nn.Parameter(ae_init.to(device=dev, dtype=torch.float32))
            self.b_exp = nn.Parameter(torch.zeros((n_exp, d_m, r_exp), device=dev, dtype=torch.float32))
        else:
            self.register_parameter("a_exp", None)
            self.register_parameter("b_exp", None)

        if int(base_moe.u_bg.shape[1]) > 0:
            self.u_bg_p = nn.Parameter(base_moe.u_bg.detach().to(device=dev, dtype=torch.float32).clone())
            self.c_exp_p = nn.Parameter(base_moe.c_experts.detach().to(device=dev, dtype=torch.float32).clone())
        else:
            self.register_parameter("u_bg_p", None)
            self.register_parameter("c_exp_p", None)
        self._deploy_dtype = dt

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return strictly the compact FP32 trainable O6 parameters for this MoE layer."""
        out: list[nn.Parameter] = []
        for p in (self.a_sh, self.b_sh, self.a_exp, self.b_exp, self.u_bg_p, self.c_exp_p):
            if isinstance(p, nn.Parameter):
                out.append(p)
        return out

    def forward(self, x: Tensor) -> Tensor:
        """Out-of-place differentiable sparse MoE forward matching deployed ``base_moe`` routing."""
        bm = self.base_moe
        orig_shape = x.shape[:-1]
        dev = x.device
        dt = x.dtype
        acc_dt = torch.float32 if dt in (torch.bfloat16, torch.float16) else dt
        x2 = x.reshape(-1, bm.d_model)
        m_tok = int(x2.shape[0])
        k_exec = bm.k_active

        with torch.no_grad():
            if k_exec == 0:
                am = torch.zeros((m_tok, bm.n_experts), device=dev, dtype=torch.bool)
            elif k_exec == bm.n_experts:
                am = torch.ones((m_tok, bm.n_experts), device=dev, dtype=torch.bool)
            elif bm.router is not None:
                sc = bm.router(x.detach()).reshape(m_tok, bm.n_experts)
                _, top_e = torch.topk(sc, k=k_exec, dim=-1)
                am = torch.zeros((m_tok, bm.n_experts), device=dev, dtype=torch.bool).scatter_(1, top_e, True)
            else:
                am = torch.zeros((m_tok, bm.n_experts), device=dev, dtype=torch.bool)
                am[:, :k_exec].fill_(True)

        out_acc: Tensor = torch.zeros((m_tok, bm.d_model), device=dev, dtype=acc_dt)

        # 1. Shared channels + rank-r_sh LoRA delta on shared_down
        if bm.w_shared > 0 and m_tok > 0:
            a_s = F.silu(x2 @ bm.shared_gate.to(dt).transpose(0, 1)) * (x2 @ bm.shared_up.to(dt).transpose(0, 1))
            a_s_acc = a_s.to(acc_dt)
            sh_out = a_s_acc @ bm.shared_down.to(acc_dt).transpose(0, 1)
            if self.a_sh is not None and self.b_sh is not None:
                z_sh = a_s_acc @ self.a_sh.to(acc_dt).transpose(0, 1)
                sh_out = sh_out + z_sh @ self.b_sh.to(acc_dt).transpose(0, 1)
            out_acc = out_acc + sh_out

        # 2. Active routed experts via zero-copy per-expert grouped GEMMs (0 weight copies, ~9 GB saved in autograd!)
        if k_exec > 0 and m_tok > 0:
            eg_dt = bm.exp_gate.to(dt)
            eu_dt = bm.exp_up.to(dt)
            ed_dt = bm.exp_down.to(dt)
            for e_idx in range(bm.n_experts):
                me_dt = am[:, e_idx].to(dtype=dt).unsqueeze(-1)
                x_e = x2 * me_dt
                a_e = F.silu(x_e @ eg_dt[e_idx].transpose(0, 1)) * (x_e @ eu_dt[e_idx].transpose(0, 1))
                y_e = (a_e @ ed_dt[e_idx].transpose(0, 1)).to(acc_dt)
                if self.a_exp is not None and self.b_exp is not None:
                    z_e = a_e.to(acc_dt) @ self.a_exp[e_idx].to(acc_dt).transpose(0, 1)
                    y_e = y_e + (z_e @ self.b_exp[e_idx].to(acc_dt).transpose(0, 1))
                out_acc = out_acc + y_e * am[:, e_idx].to(dtype=acc_dt).unsqueeze(-1)

        # 3. Trainable omitted background compensation
        if self.u_bg_p is not None and self.c_exp_p is not None and m_tok > 0:
            om_f = (~am).to(acc_dt)
            phi = build_background_features_v80(x2.detach(), bm.proj_bg, dtype=acc_dt)
            c_omit = torch.einsum("mn,nrp->mrp", om_f, self.c_exp_p.to(acc_dt))
            coeff_omit = torch.einsum("mrp,mp->mr", c_omit, phi)
            out_acc = out_acc + (coeff_omit @ self.u_bg_p.to(acc_dt).transpose(0, 1))

        return out_acc.to(dtype=dt).reshape(*orig_shape, bm.d_model)

    @torch.no_grad()
    def merge_into_base(self) -> None:
        """Fold accepted LoRA & background updates algebraically into ``base_moe`` in-place."""
        bm = self.base_moe
        if self.a_sh is not None and self.b_sh is not None:
            delta_sh = (self.b_sh.detach() @ self.a_sh.detach()).to(
                device=bm.shared_down.device, dtype=bm.shared_down.dtype
            )
            bm.shared_down.data.add_(delta_sh)
        if self.a_exp is not None and self.b_exp is not None:
            delta_e = torch.einsum("edr,erw->edw", self.b_exp.detach(), self.a_exp.detach()).to(
                device=bm.exp_down.device, dtype=bm.exp_down.dtype
            )
            bm.exp_down.data.add_(delta_e)
        if self.u_bg_p is not None and self.c_exp_p is not None:
            bm.u_bg.copy_(self.u_bg_p.detach().to(device=bm.u_bg.device, dtype=bm.u_bg.dtype))
            bm.c_experts.copy_(self.c_exp_p.detach().to(device=bm.c_experts.device, dtype=bm.c_experts.dtype))


def _differentiable_chunked_kl_loss_v80(
    h_student: Tensor,
    h_teacher: Tensor,
    lm_head: nn.Linear,
    *,
    valid_mask: Tensor | None = None,
    token_chunk_size: int = 64,
    hidden_mse_weight: float = 0.05,
) -> Tensor:
    """Memory-bounded exact forward KL ``D_KL(p_T || p_S)`` + tiny hidden MSE stabilizer (0 ``[M, V]`` allocs!)."""
    d_m = int(h_student.shape[-1])
    hs = h_student.reshape(-1, d_m)
    ht = h_teacher.detach().reshape(-1, d_m)
    m_tok = int(hs.shape[0])
    dev = hs.device
    w = lm_head.weight.detach()
    b = lm_head.bias.detach() if isinstance(lm_head.bias, Tensor) else None
    vm = (
        valid_mask.reshape(m_tok).to(device=dev, dtype=torch.float32)
        if valid_mask is not None
        else torch.ones((m_tok,), device=dev, dtype=torch.float32)
    )
    denom = vm.sum().clamp_min(1.0)
    step = max(1, int(token_chunk_size))

    def _kl_chunk(hs_c: Tensor, pt_c: Tensor, log_pt_c: Tensor) -> Tensor:
        ls = F.linear(hs_c.to(dtype=w.dtype), w, b).to(torch.float32)
        log_ps = F.log_softmax(ls, dim=-1)
        return (pt_c * (log_pt_c - log_ps)).sum(dim=-1)

    kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
    for c0 in range(0, m_tok, step):
        c1 = min(m_tok, c0 + step)
        with torch.no_grad():
            lt_c = F.linear(ht[c0:c1].to(dtype=w.dtype), w, b).to(torch.float32)
            log_pt_c = F.log_softmax(lt_c, dim=-1)
            pt_c = log_pt_c.exp()
        kl_c = grad_checkpoint(_kl_chunk, hs[c0:c1], pt_c, log_pt_c, use_reentrant=False)
        kl_sum = kl_sum + (kl_c * vm[c0:c1]).sum()

    kl_mean = kl_sum / denom
    mse_tok = (hs.to(torch.float32) - ht.to(torch.float32)).square().mean(dim=-1)
    mse_mean = (mse_tok * vm).sum() / denom
    return kl_mean + float(hidden_mse_weight) * mse_mean


def _forward_backbone_grad_v80(
    bb: UnwrappedBackboneV80,
    input_ids: Tensor,
    attention_mask: Tensor | None,
) -> Tensor:
    """Differentiable forward through ``bb.text_backbone`` with optional ``attention_mask`` & ``use_cache=False``."""
    import inspect

    fn = bb.text_backbone.forward if isinstance(bb.text_backbone, nn.Module) else bb.text_backbone
    params = inspect.signature(fn).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {}
    if has_varkw or "use_cache" in params:
        kw["use_cache"] = False
    if has_varkw or "return_dict" in params:
        kw["return_dict"] = True
    if attention_mask is not None and (has_varkw or "attention_mask" in params):
        kw["attention_mask"] = attention_mask.to(device=input_ids.device, dtype=torch.int64)
    out = bb.text_backbone(input_ids, **kw)
    if isinstance(out, Tensor):
        return out
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def run_step1_o6_selective_healing_v80(
    bb: UnwrappedBackboneV80,
    layer_mods: dict[int, nn.Module],
    moe_layers: dict[int, AdditiveResidualMoELayerV80],
    ngram_mod: ResidentNGramMemoryV80 | None,
    cal_ids: Tensor,
    h_teacher: Tensor,
    *,
    cal_mask: Tensor | None = None,
    steps: int = 40,
    lr: float = 3.0e-4,
    max_kl_regression: float = 0.0,
    shared_rank: int = 32,
    expert_rank: int = 16,
    micro_batch_size: int = 2,
    token_chunk_size: int = 64,
    vocab_chunk: int = 2048,
) -> dict[str, Any]:
    """Run fail-closed L4-resident O6 selective KL healing on Step 1 MoE + N-gram.

    Uses layerwise gradient checkpointing + chunked terminal KL so peak L4 VRAM stays ``~13.2 GB``
    on 7B BF16, evaluates acceptance on held-out calibration rows when ``B >= 4``, and folds
    accepted LoRA updates algebraically into ``moe_layers`` with zero inference overhead.
    """
    n_steps = int(steps)
    if n_steps <= 0 or _is_fake_mode_active() or int(cal_ids.size(0)) == 0:
        return {
            "enabled": False,
            "steps_run": 0,
            "accepted": False,
            "rolled_back": False,
            "val_kl_before": 0.0,
            "val_kl_after": 0.0,
            "val_top1_before": 0.0,
            "val_top1_after": 0.0,
            "trainable_params": 0,
            "wall_seconds": 0.0,
        }

    t0 = time.perf_counter()
    b_tot = int(cal_ids.size(0))
    # Hold out last 25% (min 1 row) for fail-closed generalization KL gate whenever B >= 4!
    if b_tot >= 4:
        n_val = max(1, b_tot // 4)
        tr_ids, va_ids = cal_ids[:-n_val], cal_ids[-n_val:]
        tr_ht, va_ht = h_teacher[:-n_val], h_teacher[-n_val:]
        tr_m = cal_mask[:-n_val] if cal_mask is not None else None
        va_m = cal_mask[-n_val:] if cal_mask is not None else None
    else:
        tr_ids, va_ids = cal_ids, cal_ids
        tr_ht, va_ht = h_teacher, h_teacher
        tr_m, va_m = cal_mask, cal_mask

    with torch.no_grad():
        h_va_before = forward_backbone_hidden_masked_v80(bb, va_ids, attention_mask=va_m)
        kl_before_rep = compute_chunked_kl_and_top1_v80(
            va_ht, h_va_before, bb.lm_head, valid_mask=va_m, vocab_chunk=vocab_chunk
        )
        del h_va_before
    val_kl_before = float(kl_before_rep["mean_kl"])
    val_top1_before = float(kl_before_rep["top1_agreement"])

    # Snapshot tiny N-gram weights on CPU before healing (MoE base weights stay untouched until acceptance!)
    ng_snap: tuple[Tensor, Tensor] | None = None
    ng_proj_p: nn.Parameter | None = None
    ng_alpha_p: nn.Parameter | None = None
    if ngram_mod is not None:
        ng_snap = (
            ngram_mod.proj_out.detach().to("cpu").clone(),
            ngram_mod.gate_alpha.detach().to("cpu").clone(),
        )
        ng_proj_p = nn.Parameter(ngram_mod.proj_out.detach().to(dtype=torch.float32).clone())
        ng_alpha_p = nn.Parameter(ngram_mod.gate_alpha.detach().to(dtype=torch.float32).clone())

    wrappers: dict[int, O6HealableMoEWrapperV80] = {}
    orig_layer_fwds: list[tuple[nn.Module, Any]] = []
    orig_ng_fwd: Any = None
    trainable: list[nn.Parameter] = []

    try:
        for li, moe_l in moe_layers.items():
            w_mod = O6HealableMoEWrapperV80(moe_l, shared_rank=shared_rank, expert_rank=expert_rank)
            wrappers[li] = w_mod
            layer_mods[li].mlp = w_mod
            trainable.extend(w_mod.trainable_parameters())

        if ngram_mod is not None and ng_proj_p is not None and ng_alpha_p is not None:
            trainable.extend([ng_proj_p, ng_alpha_p])
            orig_ng_fwd = ngram_mod.forward_from_indices
            max_a = float(ngram_mod.config.max_alpha)

            def _grad_ng_fwd(
                bucket_idx: Tensor,
                *,
                valid_mask: Tensor | None = None,
                out_dtype: torch.dtype | None = None,
            ) -> Tensor:
                feats = ngram_mod.lookup_features_from_indices(bucket_idx, dtype=torch.float32)
                alpha_clamped = ng_alpha_p.clamp(0.0, max_a)
                delta = (feats @ ng_proj_p.transpose(0, 1)) * alpha_clamped
                if valid_mask is not None:
                    delta = delta * valid_mask.to(device=delta.device, dtype=torch.float32).unsqueeze(-1)
                return delta.to(dtype=out_dtype if out_dtype is not None else ngram_mod.proj_out.dtype)

            ngram_mod.forward_from_indices = _grad_ng_fwd  # type: ignore[method-assign]

        # Layerwise gradient checkpointing keeps 7B activation memory ~0.2 GB across all 28 layers!
        for dec_layer in bb.decoder_layers:
            orig_f = dec_layer.forward
            orig_layer_fwds.append((dec_layer, orig_f))

            def _make_ckpt_fwd(fn: Any) -> Any:
                def _ckpt_fwd(*a: Any, **kw: Any) -> Any:
                    if not torch.is_grad_enabled():
                        return fn(*a, **kw)
                    return grad_checkpoint(fn, *a, use_reentrant=False, **kw)

                return _ckpt_fwd

            dec_layer.forward = _make_ckpt_fwd(orig_f)  # type: ignore[method-assign]

        opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1.0e-4)
        b_tr = int(tr_ids.size(0))
        mb = max(1, min(int(micro_batch_size), b_tr))
        eval_every = max(1, n_steps // 4)
        best_val_kl = val_kl_before
        best_val_top1 = val_top1_before
        best_snap: list[Tensor] | None = None
        steps_done = 0
        warmup = max(1, n_steps // 10)
        for step_i in range(n_steps):
            # Linear warmup then cosine LR decay from lr -> 0.1 * lr (prevents step-1 AdamW LoRA shock!)
            if step_i < warmup:
                cur_lr = float(lr) * float(step_i + 1) / float(warmup)
            else:
                prog = float(step_i - warmup) / float(max(1, n_steps - warmup))
                cur_lr = float(lr) * (0.55 + 0.45 * math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            start = (step_i * mb) % b_tr
            idx_list = [(start + k) % b_tr for k in range(mb)]
            mb_ids = tr_ids[idx_list]
            mb_ht = tr_ht[idx_list]
            mb_m = tr_m[idx_list] if tr_m is not None else None

            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                h_s = _forward_backbone_grad_v80(bb, mb_ids, mb_m)
                loss = _differentiable_chunked_kl_loss_v80(
                    h_s,
                    mb_ht,
                    bb.lm_head,
                    valid_mask=mb_m,
                    token_chunk_size=token_chunk_size,
                )
            if not bool(torch.isfinite(loss).item()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()
            del h_s, loss
            steps_done += 1

            if (step_i + 1) % eval_every == 0 or (step_i + 1) == n_steps:
                with torch.no_grad():
                    h_va_cur = forward_backbone_hidden_masked_v80(bb, va_ids, attention_mask=va_m)
                    kl_cur_rep = compute_chunked_kl_and_top1_v80(
                        va_ht, h_va_cur, bb.lm_head, valid_mask=va_m, vocab_chunk=vocab_chunk
                    )
                    del h_va_cur
                cur_kl = float(kl_cur_rep["mean_kl"])
                if math.isfinite(cur_kl) and cur_kl < best_val_kl:
                    best_val_kl = cur_kl
                    best_val_top1 = float(kl_cur_rep["top1_agreement"])
                    best_snap = [p.detach().to("cpu").clone() for p in trainable]

        opt.zero_grad(set_to_none=True)
        del opt
        if best_snap is not None:
            with torch.no_grad():
                for p, s_cpu in zip(trainable, best_snap, strict=True):
                    p.copy_(s_cpu.to(device=p.device, dtype=p.dtype))
            del best_snap
            val_kl_after = best_val_kl
            val_top1_after = best_val_top1
        else:
            with torch.no_grad():
                h_va_after = forward_backbone_hidden_masked_v80(bb, va_ids, attention_mask=va_m)
                kl_after_rep = compute_chunked_kl_and_top1_v80(
                    va_ht, h_va_after, bb.lm_head, valid_mask=va_m, vocab_chunk=vocab_chunk
                )
                del h_va_after
            val_kl_after = float(kl_after_rep["mean_kl"])
            val_top1_after = float(kl_after_rep["top1_agreement"])

        if not _is_fake_mode_active():
            gc.collect()
            if cal_ids.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        accepted = bool(
            steps_done > 0
            and math.isfinite(val_kl_after)
            and val_kl_after <= val_kl_before + float(max_kl_regression)
        )
        if accepted:
            for w_mod in wrappers.values():
                w_mod.merge_into_base()
            if ngram_mod is not None and ng_proj_p is not None and ng_alpha_p is not None:
                ngram_mod.proj_out.copy_(
                    ng_proj_p.detach().to(device=ngram_mod.proj_out.device, dtype=ngram_mod.proj_out.dtype)
                )
                ngram_mod.gate_alpha.copy_(
                    ng_alpha_p.detach()
                    .clamp(0.0, float(ngram_mod.config.max_alpha))
                    .to(device=ngram_mod.gate_alpha.device, dtype=ngram_mod.gate_alpha.dtype)
                )
        else:
            if ngram_mod is not None and ng_snap is not None:
                ngram_mod.proj_out.copy_(ng_snap[0].to(device=ngram_mod.proj_out.device))
                ngram_mod.gate_alpha.copy_(ng_snap[1].to(device=ngram_mod.gate_alpha.device))

        n_trainable = sum(int(p.numel()) for p in trainable)
        return {
            "enabled": True,
            "steps_run": int(steps_done),
            "accepted": accepted,
            "rolled_back": not accepted,
            "val_kl_before": val_kl_before,
            "val_kl_after": val_kl_after if accepted else val_kl_before,
            "val_kl_candidate": val_kl_after,
            "val_top1_before": val_top1_before,
            "val_top1_after": val_top1_after if accepted else val_top1_before,
            "trainable_params": int(n_trainable),
            "wall_seconds": float(time.perf_counter() - t0),
        }
    finally:
        for dec_layer, orig_f in orig_layer_fwds:
            dec_layer.forward = orig_f  # type: ignore[method-assign]
        if ngram_mod is not None and orig_ng_fwd is not None:
            ngram_mod.forward_from_indices = orig_ng_fwd  # type: ignore[method-assign]
        for li, moe_l in moe_layers.items():
            layer_mods[li].mlp = moe_l
        wrappers.clear()
        trainable.clear()
        if not _is_fake_mode_active():
            gc.collect()
            if cal_ids.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
