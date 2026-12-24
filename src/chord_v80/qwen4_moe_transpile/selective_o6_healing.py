# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""AdamW-free Selective O6 (8N / 14N rollback-safe) healing, rank-8 adapters & recurrent rollback."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4OptionCModelV80,
    _kl_and_agree_strict_v80,
    compute_chunked_kl_and_agree_v80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import check_qwen4_admission_v80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import Logical256AliasedMoEV80, dequantize_w8_per_row_v80
from chord_v80.qwen4_moe_transpile.streaming_builder import enforce_qwen4_admission_v80

__all__ = [
    "AdaptedLogicalMoEV80",
    "ChordO6SelectiveOptimizerV80",
    "LowRankDownAdapterV80",
    "collect_selective_main_arm_params_v80",
    "flatten_decode_cache_v80",
    "restore_decode_cache_v80",
    "run_selective_o6_healing_v80",
]

_APPEND_ONLY_KV_KEYS_V80 = frozenset({"k", "v", "c_keys", "k_idx"})


class LowRankDownAdapterV80(nn.Module):
    """Zero-initialized rank-r residual adapter on top physical expert down projections (Lean #60 §23.1)."""

    def __init__(
        self,
        num_adapted_slots: int,
        intermediate_size: int,
        d_model: int,
        *,
        rank: int = 8,
        seed: int = 202660,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if num_adapted_slots <= 0 or intermediate_size <= 0 or d_model <= 0 or rank <= 0:
            raise ValueError("num_adapted_slots, intermediate_size, d_model, and rank must be positive")
        self.num_adapted_slots = int(num_adapted_slots)
        self.f_dim = int(intermediate_size)
        self.d_model = int(d_model)
        self.rank = int(rank)
        dev = torch.device(device) if device is not None else torch.get_default_device()
        if dev.type == "cpu":
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            a_raw = torch.randn((self.num_adapted_slots, self.rank, self.f_dim), generator=gen, dtype=torch.float32)
        else:
            a_raw = torch.empty((self.num_adapted_slots, self.rank, self.f_dim), device=dev, dtype=torch.float32)
            a_raw.normal_(0.0, 1.0)
        a_init = (a_raw * (1.0 / math.sqrt(float(self.f_dim)))).to(dtype)
        self.a_proj = nn.Parameter(a_init)
        self.b_proj = nn.Parameter(
            torch.zeros((self.num_adapted_slots, self.d_model, self.rank), device=dev, dtype=dtype)
        )

    @property
    def param_count(self) -> int:
        return self.num_adapted_slots * self.rank * (self.d_model + self.f_dim)

    def forward(self, hidden_slots: Tensor, slot_weights: Tensor) -> Tensor:
        """Compute weighted low-rank residual ``sum_s w_s * (B_s @ (A_s @ h_s))`` for adapted slots."""
        dt = hidden_slots.dtype
        a = self.a_proj.to(device=hidden_slots.device, dtype=dt)
        b = self.b_proj.to(device=hidden_slots.device, dtype=dt)
        low = torch.einsum("nsf,srf->nsr", hidden_slots, a)
        out_s = torch.einsum("nsr,sdr->nsd", low, b)
        return (slot_weights.to(dt).unsqueeze(-1) * out_s).sum(dim=1)


class _W8GateUpSlotsMatmulFnV80(torch.autograd.Function):
    """Autograd-safe frozen-W8 slot gate/up projection retaining 0 B extra dequantized weights."""

    @staticmethod
    def forward(ctx: Any, x2d: Tensor, gu_w8_s: Tensor, gu_scales_s: Tensor) -> Tensor:
        ctx.save_for_backward(gu_w8_s, gu_scales_s)
        ctx.x_dtype = x2d.dtype
        s_cnt = int(gu_w8_s.shape[0])
        out = torch.empty((int(x2d.shape[0]), s_cnt, int(gu_w8_s.shape[1])), device=x2d.device, dtype=x2d.dtype)
        for s in range(s_cnt):
            w_s = dequantize_w8_per_row_v80(gu_w8_s[s], gu_scales_s[s], dtype=x2d.dtype)
            out[:, s, :] = F.linear(x2d, w_s)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        gu_w8_s, gu_scales_s = ctx.saved_tensors
        x_dt: torch.dtype = ctx.x_dtype
        acc_dt = torch.float64 if x_dt == torch.float64 else torch.float32
        grad_x = torch.zeros((int(grad_out.shape[0]), int(gu_w8_s.shape[2])), device=grad_out.device, dtype=acc_dt)
        for s in range(int(gu_w8_s.shape[0])):
            w_s = dequantize_w8_per_row_v80(gu_w8_s[s], gu_scales_s[s], dtype=x_dt).to(acc_dt)
            grad_x = grad_x + torch.matmul(grad_out[:, s, :].to(acc_dt), w_s)
        return grad_x.to(grad_out.dtype), None, None


class AdaptedLogicalMoEV80(nn.Module):
    """Wraps ``Logical256AliasedMoEV80`` with a zero-init ``LowRankDownAdapterV80`` on physical slots ``0..S-1``."""

    def __init__(
        self,
        base_moe: Logical256AliasedMoEV80,
        *,
        rank: int = 8,
        num_adapted_slots: int = 8,
        seed: int = 202660,
    ) -> None:
        super().__init__()
        self.base_moe = base_moe
        s_cnt = min(int(num_adapted_slots), base_moe.num_physical)
        dev = base_moe.router.weight.device
        dt = base_moe.router.weight.dtype
        self.down_adapter = LowRankDownAdapterV80(
            s_cnt,
            base_moe.f_dim,
            base_moe.d_model,
            rank=rank,
            seed=seed,
            device=dev,
            dtype=dt,
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        base_out, top_ids, beta = self.base_moe(x)
        bsz, seq_len, d_model = x.shape
        n_tok = bsz * seq_len
        s_cnt = self.down_adapter.num_adapted_slots
        x2d = x.reshape(n_tok, d_model)
        slot_w = beta.reshape(n_tok, self.base_moe.num_physical)[:, :s_cnt]

        gu_out = _W8GateUpSlotsMatmulFnV80.apply(
            x2d, self.base_moe.gate_up_w8[:s_cnt], self.base_moe.gate_up_scales[:s_cnt]
        )
        g_s, u_s = gu_out.chunk(2, dim=-1)
        h_s = F.silu(g_s) * u_s
        delta = self.down_adapter(h_s, slot_w).reshape(bsz, seq_len, d_model)
        return base_out + delta, top_ids, beta


def collect_selective_main_arm_params_v80(
    student: Qwen4OptionCModelV80,
    *,
    attach_down_adapters: bool = True,
    adapter_rank: int = 8,
    num_adapted_slots: int = 8,
    seed: int = 202660,
    gradient_checkpointing: bool = True,
) -> dict[str, Any]:
    """Freeze student core and unfreeze ONLY the Lean #60 selective main arm (enables layer checkpointing)."""
    student.gradient_checkpointing = bool(gradient_checkpointing)
    for p in student.parameters():
        p.requires_grad_(False)

    params: list[nn.Parameter] = []
    param_names: list[str] = []

    def _add(name: str, param: nn.Parameter) -> None:
        param.requires_grad_(True)
        params.append(param)
        param_names.append(name)

    for l_idx, layer in enumerate(student.layers):
        if not isinstance(layer, Qwen4DecoderLayerV80):
            raise TypeError(f"Expected Qwen4DecoderLayerV80 at layer {l_idx}")
        _add(f"layers.{l_idx}.attn_hc.inject_proj.weight", layer.attn_hc.inject_proj.weight)
        _add(f"layers.{l_idx}.moe_hc.inject_proj.weight", layer.moe_hc.inject_proj.weight)

        moe_mod = layer.moe_block
        if attach_down_adapters and isinstance(moe_mod, Logical256AliasedMoEV80):
            moe_mod = AdaptedLogicalMoEV80(
                moe_mod,
                rank=adapter_rank,
                num_adapted_slots=num_adapted_slots,
                seed=seed + l_idx,
            )
            layer.moe_block = moe_mod

        if isinstance(moe_mod, AdaptedLogicalMoEV80):
            base = moe_mod.base_moe
            _add(f"layers.{l_idx}.moe_block.down_adapter.a_proj", moe_mod.down_adapter.a_proj)
            _add(f"layers.{l_idx}.moe_block.down_adapter.b_proj", moe_mod.down_adapter.b_proj)
        elif isinstance(moe_mod, Logical256AliasedMoEV80):
            base = moe_mod
        else:
            raise TypeError(f"Selective O6 healing requires student Logical256AliasedMoEV80 at layer {l_idx}")

        _add(f"layers.{l_idx}.moe_block.router.weight", base.router.weight)
        _add(f"layers.{l_idx}.moe_block.shared_gate.weight", base.shared_gate.weight)
        _add(f"layers.{l_idx}.moe_block.shared_gate_up.weight", base.shared_gate_up.weight)
        _add(f"layers.{l_idx}.moe_block.shared_down.weight", base.shared_down.weight)

    n_train = sum(int(p.numel()) for p in params)
    std_bytes = sum((4 + 2 * int(p.element_size())) * int(p.numel()) for p in params)
    rb_bytes = sum((4 + 5 * int(p.element_size())) * int(p.numel()) for p in params)
    return {
        "params": params,
        "param_names": param_names,
        "trainable_param_count": n_train,
        "o6_standard_bytes": std_bytes,
        "o6_rollback_bytes": rb_bytes,
    }


class ChordO6SelectiveOptimizerV80:
    """100% AdamW-free Selective O6 optimizer (`8N` BF16 / `14N` rollback-safe; exact-dtype snapshots)."""

    def __init__(
        self,
        params: list[nn.Parameter],
        *,
        lr: float = 2.0e-3,
        beta: float = 0.85,
        weight_decay: float = 0.0,
        grad_clip_norm: float = 1.0,
        rollback_safe: bool = True,
        snapshot_on_cpu: bool = False,
        fp32_master: bool = False,
    ) -> None:
        if not params:
            raise ValueError("ChordO6SelectiveOptimizerV80 requires at least one trainable parameter")
        if lr <= 0.0 or not (0.0 <= beta < 1.0) or weight_decay < 0.0 or grad_clip_norm <= 0.0:
            raise ValueError("Invalid optimizer hyperparameters")
        self.params = list(params)
        self.lr = float(lr)
        self.beta = float(beta)
        self.weight_decay = float(weight_decay)
        self.grad_clip_norm = float(grad_clip_norm)
        self.rollback_safe = bool(rollback_safe)
        self.snapshot_on_cpu = bool(snapshot_on_cpu)
        self.fp32_master = bool(fp32_master)
        self.momentum: list[Tensor] = [torch.zeros(p.shape, device=p.device, dtype=torch.float32) for p in self.params]
        self._master_fp32: list[Tensor] | None = (
            [p.detach().to(torch.float32).clone() for p in self.params] if self.fp32_master else None
        )
        self._best_snapshot: list[Tensor] | None = None
        self.step_count: int = 0

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.params)

    def persistent_state_bytes(self) -> int:
        """Exact Lean #60 §23.2 selective O6 byte footprint (`8N`/`14N` in BF16, exact elem size otherwise)."""
        mult = 5 if self.rollback_safe else 2
        return sum((4 + mult * int(p.element_size())) * int(p.numel()) for p in self.params)

    @torch.no_grad()
    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def snapshot_best(self) -> None:
        """Record an exact-dtype rollback snapshot of every selective trainable parameter."""
        self._best_snapshot = [
            p.detach().to(device="cpu", copy=True) if self.snapshot_on_cpu else p.detach().clone() for p in self.params
        ]

    @torch.no_grad()
    def restore_best(self) -> bool:
        """Restore the recorded exact-dtype rollback snapshot and zero momentum buffers."""
        if self._best_snapshot is None:
            return False
        for i, (p, snap, m) in enumerate(zip(self.params, self._best_snapshot, self.momentum, strict=True)):
            p.copy_(snap.to(device=p.device, dtype=p.dtype))
            if self._master_fp32 is not None:
                self._master_fp32[i].copy_(p.detach().to(torch.float32))
            m.zero_()
        return True

    @torch.no_grad()
    def step(self, *, lr_scale: float = 1.0) -> float:
        """Execute one single-momentum unit-RMS O6 step with global FP32 gradient clipping."""
        sq_terms = [p.grad.detach().to(torch.float32).square().sum() for p in self.params if p.grad is not None]
        if not sq_terms:
            return 0.0
        eff_lr = self.lr * float(lr_scale)
        total_norm = torch.sqrt(torch.stack(sq_terms).sum().clamp_min(1.0e-24))
        clip_scale = (self.grad_clip_norm / total_norm.clamp_min(self.grad_clip_norm)).to(torch.float32)
        for i, (p, m) in enumerate(zip(self.params, self.momentum, strict=True)):
            if p.grad is None:
                continue
            g = p.grad.detach().to(torch.float32) * clip_scale
            m.mul_(self.beta).add_(g, alpha=1.0 - self.beta)
            rms = torch.sqrt(m.square().mean().clamp_min(1.0e-16))
            upd = m / rms.clamp_min(1.0e-8)
            p32 = self._master_fp32[i] if self._master_fp32 is not None else p.detach().to(torch.float32)
            if self.weight_decay > 0.0:
                p32.mul_(1.0 - eff_lr * self.weight_decay)
            p32.add_(upd, alpha=-eff_lr)
            p.copy_(p32.to(p.dtype))
        self.step_count += 1
        return float(total_norm.item())


def _kl_and_agree_v80(teacher_logits: Tensor, student_logits: Tensor) -> tuple[Tensor, float]:
    return _kl_and_agree_strict_v80(teacher_logits, student_logits)


def flatten_decode_cache_v80(cache: dict[str, Any], *, recurrent_only: bool = True) -> dict[str, Tensor]:
    """Flatten decode cache into ``dict[str, Tensor]`` for ``RollbackHistoryBufferV80``.

    With ``recurrent_only=True`` (Lean #60 default), omits append-only QSA KV/compressed-key banks and
    stores only compact recurrent states (GDN state/conv, PLE conv/token history, QSA tail & kv_len).
    """
    flat: dict[str, Tensor] = {}
    prev_toks = cache.get("ple_prev_tokens")
    if isinstance(prev_toks, Tensor):
        flat["M.ple_prev_tokens"] = prev_toks
    for l_idx, l_st in cache.get("layers", {}).items():
        for k, v in l_st.items():
            if isinstance(v, Tensor):
                flat[f"L{l_idx}.{k}"] = v
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if recurrent_only and sk in _APPEND_ONLY_KV_KEYS_V80:
                        continue
                    if isinstance(sv, Tensor):
                        flat[f"L{l_idx}.{k}.{sk}"] = sv
    return flat


def restore_decode_cache_v80(
    flat: dict[str, Tensor],
    *,
    live_cache: dict[str, Any] | None = None,
    compress_ratio: int = 4,
) -> dict[str, Any]:
    """Reconstruct decode cache from a ``RollbackHistoryBufferV80`` snapshot (O(1) KV truncation on live_cache)."""
    layers: dict[int, dict[str, Any]] = {}
    out: dict[str, Any] = {"layers": layers}
    for key, val in flat.items():
        parts = key.split(".")
        if len(parts) == 2 and parts[0] == "M":
            out[parts[1]] = val
            continue
        if len(parts) < 2 or not parts[0].startswith("L"):
            raise ValueError(f"Malformed flattened cache key {key!r}")
        l_dict = layers.setdefault(int(parts[0][1:]), {})
        if len(parts) == 2:
            l_dict[parts[1]] = val
        elif len(parts) == 3:
            l_dict.setdefault(parts[1], {})[parts[2]] = val
        else:
            raise ValueError(f"Unsupported cache nesting depth in key {key!r}")

    if live_cache is not None:
        live_layers = live_cache.get("layers", {})
        for l_idx, l_dict in layers.items():
            qsa_r = l_dict.get("qsa_cache")
            qsa_live = live_layers.get(l_idx, {}).get("qsa_cache")
            if isinstance(qsa_r, dict) and isinstance(qsa_live, dict) and "kv_len" in qsa_r:
                kv_len = int(qsa_r["kv_len"].item())
                n_grp = kv_len // max(1, int(compress_ratio))
                for k_name in ("k", "v"):
                    if k_name in qsa_live:
                        qsa_r[k_name] = qsa_live[k_name][:, :, :kv_len, :]
                if "c_keys" in qsa_live:
                    qsa_r["c_keys"] = qsa_live["c_keys"][:, :n_grp, :]
    return out


def _device_bridged_head_v80(
    head: Callable[[Tensor], Tensor], src_dev: torch.device, dst_dev: torch.device
) -> Callable[[Tensor], Tensor]:
    def _proj(h: Tensor) -> Tensor:
        return head(h.to(device=src_dev)).to(device=dst_dev)

    return _proj


def _resolve_teacher_ref_v80(
    student: Qwen4OptionCModelV80,
    teacher: Qwen4OptionCModelV80 | None,
    tr_ids: Tensor,
    ev_ids: Tensor,
    *,
    teacher_train_hidden: Tensor | None,
    teacher_eval_hidden: Tensor | None,
    teacher_lm_head: Callable[[Tensor], Tensor] | None,
) -> tuple[Tensor, Tensor, Callable[[Tensor], Tensor]]:
    """Resolve L4-compatible teacher reference hidden states & chunked LM head (precomputed or CPU-staged)."""
    dev = student.embed_device
    if teacher_train_hidden is not None and teacher_eval_hidden is not None:
        t_tr_h = teacher_train_hidden.detach().to(device=dev)
        t_ev_h = teacher_eval_hidden.detach().to(device=dev)
    elif teacher is not None:
        t_dev = teacher.embed_device
        with torch.no_grad():
            t_tr_h = (
                teacher(tr_ids.to(device=t_dev), use_dyadic_box=False, return_logits=False)["hidden"].detach().to(dev)
            )
            t_ev_h = (
                teacher(ev_ids.to(device=t_dev), use_dyadic_box=False, return_logits=False)["hidden"].detach().to(dev)
            )
    else:
        raise ValueError("Provide either teacher or both teacher_train_hidden and teacher_eval_hidden")
    if teacher_lm_head is not None:
        return t_tr_h, t_ev_h, teacher_lm_head
    if teacher is None:
        return t_tr_h, t_ev_h, student.lm_head
    return t_tr_h, t_ev_h, _device_bridged_head_v80(teacher.lm_head, teacher.embed_device, dev)


def run_selective_o6_healing_v80(
    student: Qwen4OptionCModelV80,
    teacher: Qwen4OptionCModelV80 | None,
    train_ids: Tensor,
    eval_ids: Tensor,
    *,
    steps: int = 4,
    lr: float = 2.0e-3,
    rollback_safe: bool = True,
    attach_down_adapters: bool = True,
    adapter_rank: int = 8,
    num_adapted_slots: int = 8,
    max_kl_regression: float = 0.0,
    enforce_admission: bool = True,
    force_rollback_probe: bool = False,
    teacher_train_hidden: Tensor | None = None,
    teacher_eval_hidden: Tensor | None = None,
    teacher_lm_head: Callable[[Tensor], Tensor] | None = None,
    gradient_checkpointing: bool = True,
    token_chunk_size: int = 64,
    snapshot_on_cpu: bool = False,
    fp32_master: bool = False,
    lr_schedule: str = "cosine",
    micro_batch_size: int | None = None,
    eval_interval: int = 1,
    use_margin_weighted_kl: bool = False,
    gamma_floor: float = 0.5,
    margin_hinge_alpha: float = 0.25,
) -> dict[str, Any]:
    """Run AdamW-free Selective O6 forward-KL healing with checkpointed layers, bounded KL & exact rollback."""
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if lr_schedule not in ("cosine", "constant"):
        raise ValueError(f"lr_schedule must be 'cosine' or 'constant', got {lr_schedule!r}")
    if micro_batch_size is not None and int(micro_batch_size) <= 0:
        raise ValueError(f"micro_batch_size must be positive when set, got {micro_batch_size}")
    if int(eval_interval) <= 0:
        raise ValueError(f"eval_interval must be positive, got {eval_interval}")
    mode = "heal_o6_rollback" if rollback_safe else "heal_o6"
    adm = (
        enforce_qwen4_admission_v80(mode, student.cfg, dtype=student.exec_dtype)
        if enforce_admission
        else check_qwen4_admission_v80(mode, student.cfg, dtype=student.exec_dtype)
    )

    dev = student.embed_device
    tr_ids = train_ids.to(device=dev)
    ev_ids = eval_ids.to(device=dev)
    t_train_h, t_eval_h, t_head = _resolve_teacher_ref_v80(
        student,
        teacher,
        tr_ids,
        ev_ids,
        teacher_train_hidden=teacher_train_hidden,
        teacher_eval_hidden=teacher_eval_hidden,
        teacher_lm_head=teacher_lm_head,
    )

    prev_ckpt = student.gradient_checkpointing
    arm = collect_selective_main_arm_params_v80(
        student,
        attach_down_adapters=attach_down_adapters,
        adapter_rank=adapter_rank,
        num_adapted_slots=num_adapted_slots,
        gradient_checkpointing=gradient_checkpointing,
    )
    opt = ChordO6SelectiveOptimizerV80(
        arm["params"], lr=lr, rollback_safe=rollback_safe, snapshot_on_cpu=snapshot_on_cpu, fp32_master=fp32_master
    )

    try:
        with torch.no_grad():
            s_eval_0 = student(ev_ids, use_dyadic_box=True, return_logits=False)["hidden"]
            kl_0_t, agree_before = compute_chunked_kl_and_agree_v80(
                t_eval_h, s_eval_0, t_head, student.lm_head, token_chunk_size=token_chunk_size
            )
            kl_before = float(kl_0_t.item())

        best_eval_kl = kl_before
        kl_after, agree_after = kl_before, agree_before
        opt.snapshot_best()
        loss_trace: list[dict[str, float]] = []

        n_tr = int(tr_ids.shape[0])
        eff_mb = n_tr if micro_batch_size is None else min(int(micro_batch_size), n_tr)
        ev_int = int(eval_interval)
        warmup_n = min(8, max(1, steps // 4))
        for step_idx in range(steps):
            if lr_schedule == "cosine" and steps > 1:
                if step_idx < warmup_n:
                    lr_sc = 0.25 + 0.75 * float(step_idx + 1) / float(warmup_n)
                else:
                    prog = float(step_idx - warmup_n + 1) / float(max(1, steps - warmup_n))
                    lr_sc = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
            else:
                lr_sc = 1.0
            if eff_mb < n_tr:
                mb_idx = [(step_idx * eff_mb + j) % n_tr for j in range(eff_mb)]
                mb_tr, mb_th = tr_ids[mb_idx], t_train_h[mb_idx]
            else:
                mb_tr, mb_th = tr_ids, t_train_h
            opt.zero_grad()
            s_tr_h = student(
                mb_tr, use_dyadic_box=True, return_logits=False, gradient_checkpointing=gradient_checkpointing
            )["hidden"]
            train_kl, _ = compute_chunked_kl_and_agree_v80(
                mb_th, s_tr_h, t_head, student.lm_head, token_chunk_size=token_chunk_size,
                use_margin_weighted_kl=use_margin_weighted_kl, gamma_floor=gamma_floor,
                margin_hinge_alpha=margin_hinge_alpha,
            )
            train_kl.backward()
            grad_norm = opt.step(lr_scale=lr_sc)
            tr_entry: dict[str, float] = {
                "step": float(step_idx + 1),
                "train_kl": float(train_kl.item()),
                "grad_norm": grad_norm,
            }
            if step_idx == 0 or (step_idx + 1) % ev_int == 0 or (step_idx + 1) == steps:
                with torch.no_grad():
                    s_ev_h = student(ev_ids, use_dyadic_box=True, return_logits=False)["hidden"]
                    ev_kl_t, ev_agree = compute_chunked_kl_and_agree_v80(
                        t_eval_h, s_ev_h, t_head, student.lm_head, token_chunk_size=token_chunk_size
                    )
                    ev_kl = float(ev_kl_t.item())
                tr_entry["eval_kl"] = ev_kl
                tr_entry["eval_agree"] = ev_agree
                kl_after, agree_after = ev_kl, ev_agree
                if math.isfinite(ev_kl) and ev_kl < best_eval_kl:
                    best_eval_kl = ev_kl
                    opt.snapshot_best()
            loss_trace.append(tr_entry)

        rolled_back = False
        if (
            force_rollback_probe
            or (not math.isfinite(kl_after))
            or (kl_after > best_eval_kl + float(max_kl_regression))
        ):
            if rollback_safe and opt.restore_best():
                rolled_back = True
                with torch.no_grad():
                    s_ev_rb = student(ev_ids, use_dyadic_box=True, return_logits=False)["hidden"]
                    rb_kl_t, agree_after = compute_chunked_kl_and_agree_v80(
                        t_eval_h, s_ev_rb, t_head, student.lm_head, token_chunk_size=token_chunk_size
                    )
                    kl_after = float(rb_kl_t.item())
    finally:
        student.gradient_checkpointing = prev_ckpt

    return {
        "admission": adm,
        "rollback_safe": rollback_safe,
        "trainable_param_count": arm["trainable_param_count"],
        "o6_state_bytes": opt.persistent_state_bytes(),
        "steps_executed": opt.step_count,
        "kl_before": kl_before,
        "kl_after": kl_after,
        "best_eval_kl": best_eval_kl,
        "kl_delta": kl_after - kl_before,
        "greedy_agree_before": agree_before,
        "greedy_agree_after": agree_after,
        "rolled_back": rolled_back,
        "use_margin_weighted_kl": bool(use_margin_weighted_kl),
        "loss_trace": loss_trace,
        "ok": bool(math.isfinite(kl_after) and kl_after <= best_eval_kl + float(max_kl_regression) + 1.0e-6),
    }
