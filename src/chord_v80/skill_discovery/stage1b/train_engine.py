# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Unified Stage 1B FP32-master trainer: CE, on-policy token/byte GKD, prose KL controller & syntax anchor."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.skill_discovery.dev_manifest import format_dev_task_prompt_v80
from chord_v80.skill_discovery.hf_hooks import extract_hf_backbone_hidden_v80
from chord_v80.skill_discovery.live_helpers import eval_completion_nll_per_byte_v80, task_to_prompt_completion_v80
from chord_v80.skill_discovery.recomputing_losses import (
    chunked_completion_ce_loss_v80,
    chunked_masked_byte_gkd_loss_v80,
)
from chord_v80.skill_discovery.stage1b.batched_rollout import eval_tasks_batched_stage1b_v80
from chord_v80.skill_discovery.stage1b.full_input_adapter import (
    FullInputLoRAAdapterV80,
    assert_only_stage1b_adapters_trainable_v80,
    restore_lora_state_v80,
    snapshot_lora_state_v80,
)
from chord_v80.skill_discovery.stage1b.panels import pack_complete_code_buckets_v80
from chord_v80.skill_discovery.stage1b.prose_trust_region import (
    ProseTrustRegionControllerV80,
    compute_exact_prose_trust_losses_v80,
)
from chord_v80.skill_discovery.stage1b.syntax_anchor import (
    build_syntax_class_lut_v80,
    chunked_syntax_margin_hinge_loss_v80,
    classify_syntax_token_classes_v80,
    precompute_pristine_syntax_margins_v80,
)
from chord_v80.skill_discovery.stage1b.tiled_token_kd import tiled_token_kd_loss_v80

VALID_STAGE1B_OBJECTIVES_V80: tuple[str, ...] = (
    "native_ce",
    "token_rev_kl",
    "token_jsd",
    "token_rev_kl_frozen",
    "byte_rev_kl",
    "byte_jsd",
)


def cosine_warmup_lr_v80(
    step: int,
    *,
    total_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay from ``peak_lr`` to ``min_lr``."""
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    w = max(0, min(int(warmup_steps), tot))
    if w > 0 and s <= w:
        return float(peak_lr) * (float(s) / float(w))
    if tot <= w:
        return float(peak_lr)
    prog = min(1.0, max(0.0, float(s - w) / float(tot - w)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def _all_params_finite_tensor(params: Sequence[nn.Parameter]) -> Tensor:
    dev = params[0].device
    ok = torch.ones((), dtype=torch.bool, device=dev)
    for p in params:
        ok = ok & torch.isfinite(p.detach()).all()
    return ok


def _all_params_finite(params: Sequence[nn.Parameter]) -> bool:
    if not params:
        return True
    return bool(_all_params_finite_tensor(params).item())


@torch.no_grad()
def clip_grad_norm_pure_v80(params: Sequence[nn.Parameter], max_norm: float) -> Tensor:
    """Pure squared-sum GPU gradient-norm clipper (ZERO ``aten.linalg_vector_norm`` & ZERO ``.item()``!)."""
    if not params:
        return torch.zeros((), dtype=torch.float64)
    dev = params[0].device
    sq_sum = torch.zeros((), dtype=torch.float64, device=dev)
    for p in params:
        if p.grad is not None:
            g64 = p.grad.detach().to(torch.float64)
            sq_sum = sq_sum + (g64 * g64).sum()
    total_norm = torch.sqrt(sq_sum.clamp_min(0.0))
    clip_coef = (float(max_norm) / (total_norm + 1e-12)).clamp_max(1.0)
    for p in params:
        if p.grad is not None:
            p.grad.detach().mul_(clip_coef.to(dtype=p.grad.dtype))
    return total_norm


@torch.no_grad()
def adamw_step_pure_v80(
    params: Sequence[nn.Parameter],
    state: dict[int, tuple[Tensor, Tensor]],
    step_idx: int,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> None:
    """Pure on-device decoupled AdamW update (zero CPU step tensors, zero host sync, FakeCUDA-pure, B10)."""
    bc1 = 1.0 - (float(beta1) ** int(step_idx))
    bc2 = 1.0 - (float(beta2) ** int(step_idx))
    step_size = float(lr) / bc1
    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
    for idx, p in enumerate(params):
        g = p.grad
        if g is None:
            continue
        if idx not in state:
            state[idx] = (torch.zeros_like(p), torch.zeros_like(p))
        m, v = state[idx]
        if float(weight_decay) != 0.0:
            p.mul_(1.0 - float(lr) * float(weight_decay))
        m.mul_(float(beta1)).add_(g, alpha=1.0 - float(beta1))
        v.mul_(float(beta2)).addcmul_(g, g, value=1.0 - float(beta2))
        denom = (v.sqrt() * inv_sqrt_bc2).add_(float(eps))
        p.addcdiv_(m, denom, value=-step_size)


def train_stage1b_adapter_v80(
    forward_hidden_fn: Callable[[Tensor, Tensor | None], Tensor],
    adapters: Mapping[tuple[int, str], FullInputLoRAAdapterV80],
    lm_weight: Tensor,
    *,
    prose_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    n_steps: int = 24,
    eval_checkpoints: Sequence[int] = (0, 12, 24),
    peak_lr: float = 5e-5,
    min_lr: float = 5e-6,
    warmup_steps: int = 3,
    grad_clip_norm: float = 1.0,
    objective: str = "native_ce",
    code_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
    rollout_step_fn: Callable[[int], dict[str, Tensor]] | None = None,
    teacher_lm_weight: Tensor | None = None,
    teacher_lm_bias: Tensor | None = None,
    bucket_map: Tensor | None = None,
    gkd_jsd_beta: float = 0.9,
    syntax_anchor_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] | None = None,
    syntax_anchor_weight: float = 0.1,
    prose_controller: ProseTrustRegionControllerV80 | None = None,
    use_mse_ablation: bool = False,
    lm_bias: Tensor | None = None,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
    owner_model: nn.Module | None = None,
    selection_eval_fn: Callable[[int], dict[str, Any]] | None = None,
    poll_stop_fn: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Train Stage 1B FP32-master LoRAs with exact prose KL dual control, syntax anchor & rollback."""
    if not adapters:
        raise ValueError("adapters must be non-empty")
    if not prose_batches:
        raise ValueError("prose_batches must be non-empty")
    if objective not in VALID_STAGE1B_OBJECTIVES_V80:
        raise ValueError(f"Unsupported Stage 1B objective: {objective!r}")
    if objective == "native_ce" and not code_batches:
        raise ValueError("native_ce requires non-empty code_batches")
    if objective != "native_ce" and rollout_step_fn is None:
        raise ValueError(f"objective={objective!r} requires rollout_step_fn")
    if objective in ("token_rev_kl", "token_jsd", "token_rev_kl_frozen") and teacher_lm_weight is None:
        raise ValueError(f"objective={objective!r} requires teacher_lm_weight")
    if objective in ("byte_rev_kl", "byte_jsd") and bucket_map is None:
        raise ValueError(f"objective={objective!r} requires bucket_map")
    if owner_model is not None:
        assert_only_stage1b_adapters_trainable_v80(owner_model, adapters)

    params = [p for ad in adapters.values() for p in (ad.factor_a, ad.factor_b)]
    adamw_state: dict[int, tuple[Tensor, Tensor]] = {}
    ctrl = prose_controller if prose_controller is not None else ProseTrustRegionControllerV80()
    ckpt_set = set(int(c) for c in eval_checkpoints)
    t0 = time.perf_counter()

    # Always keep immutable step-0 fallback snapshot for guaranteed rollback safety
    step0_snap = snapshot_lora_state_v80(adapters)
    best_snap = step0_snap
    best_ckpt_step = 0
    best_sel_score = float("-inf")
    checkpoints: list[dict[str, Any]] = []
    rolled_back = False

    def _eval_and_track_ckpt(step_idx: int, cur_lr: float, last_metrics: Mapping[str, float]) -> None:
        nonlocal best_snap, best_ckpt_step, best_sel_score, rolled_back
        rec: dict[str, Any] = {
            "step": int(step_idx),
            "lr": float(cur_lr),
            "elapsed_sec": float(time.perf_counter() - t0),
            "params_finite": _all_params_finite(params),
            **{k: float(v) for k, v in last_metrics.items()},
            "dual_state": ctrl.state_dict(),
        }
        if selection_eval_fn is not None:
            sel = selection_eval_fn(step_idx)
            rec["selection"] = sel
            feasible = bool(sel.get("feasible", False)) and bool(rec["params_finite"])
            score = float(sel.get("selection_score", -float(sel.get("code_nll_sel", 1e9))))
            if feasible and score >= best_sel_score:
                best_sel_score = score
                best_ckpt_step = int(step_idx)
                best_snap = snapshot_lora_state_v80(adapters)
            elif step_idx > 0 and not feasible:
                rolled_back = True
        else:
            if bool(rec["params_finite"]):
                best_ckpt_step = int(step_idx)
                best_snap = snapshot_lora_state_v80(adapters)
        checkpoints.append(rec)

    if 0 in ckpt_set:
        _eval_and_track_ckpt(0, 0.0, {"code_loss": 0.0, "prose_kl": 0.0, "prose_nll_delta": 0.0, "syntax_loss": 0.0})

    for step in range(1, int(n_steps) + 1):
        if poll_stop_fn is not None:
            poll_stop_fn(step)
        cur_lr = cosine_warmup_lr_v80(
            step, total_steps=int(n_steps), peak_lr=peak_lr, min_lr=min_lr, warmup_steps=warmup_steps
        )
        for p in params:
            p.grad = None

        any_backward = False
        # 1. Primary code supervision objective (sequential .backward() frees graph #1 before prose forward!)
        if objective == "native_ce":
            assert_cb = code_batches[(step - 1) % len(code_batches)]  # type: ignore[index,arg-type]
            c_ids, c_tgt, c_msk, c_att = assert_cb
            h_code = forward_hidden_fn(c_ids, c_att)
            code_loss = chunked_completion_ce_loss_v80(
                h_code.reshape(-1, int(h_code.shape[-1])),
                c_tgt.reshape(-1), c_msk.reshape(-1),
                lm_weight, lm_bias=lm_bias, vocab_chunk_size=vocab_tile_size,
            )
        else:
            rb = rollout_step_fn(step - 1)  # type: ignore[misc]
            h_code = forward_hidden_fn(rb["input_ids"], rb["attention_mask"])
            h_flat = h_code.reshape(-1, int(h_code.shape[-1]))
            m_flat = rb["completion_mask"].reshape(-1)
            if objective in ("token_rev_kl", "token_jsd", "token_rev_kl_frozen"):
                kd_obj = "jsd" if objective == "token_jsd" else "rev_kl"
                code_loss = tiled_token_kd_loss_v80(
                    h_flat, rb["teacher_hidden"].reshape(-1, int(rb["teacher_hidden"].shape[-1])),
                    lm_weight, teacher_lm_weight,  # type: ignore[arg-type]
                    b_student=lm_bias, b_teacher=teacher_lm_bias, row_mask=m_flat,
                    objective=kd_obj, beta=gkd_jsd_beta, normalize_jsd=True,
                    row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
                )
            else:
                code_loss = chunked_masked_byte_gkd_loss_v80(
                    h_flat, rb["donor_byte_probs"].reshape(-1, int(rb["donor_byte_probs"].shape[-1])),
                    m_flat, lm_weight, bucket_map,  # type: ignore[arg-type]
                    lm_bias=lm_bias, beta=gkd_jsd_beta, objective=objective, vocab_chunk_size=vocab_tile_size,
                )
            del h_flat, m_flat, rb
        code_loss_det = code_loss.detach().to(torch.float64)
        if code_loss.requires_grad:
            code_loss.backward()
            any_backward = True
        del h_code, code_loss

        # 2. Exact full-vocabulary prose trust-region penalty (sequential .backward() frees graph #2!)
        p_ids, p_tgt, p_msk, p_att, p_ref_h, p_ref_nll = prose_batches[(step - 1) % len(prose_batches)]
        h_prose = forward_hidden_fn(p_ids, p_att)
        lam_t, mu_t = ctrl.current_duals_tensor(lm_weight.device)
        prose_out = compute_exact_prose_trust_losses_v80(
            h_prose, p_ref_h, p_tgt, p_msk, lm_weight,
            ref_nll_scalar=p_ref_nll, lm_bias=lm_bias,
            lambda_kl=lam_t, mu_nll=mu_t,
            row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
            use_mse_ablation=use_mse_ablation,
        )
        reg_loss = prose_out["reg_loss"]
        reg_loss_det = reg_loss.detach().to(torch.float64)
        prose_kl_det = prose_out["prose_kl"].detach().to(torch.float64)
        prose_nll_delta_det = prose_out["prose_nll_delta"].detach().to(torch.float64)
        prose_mse_det = prose_out["prose_hidden_mse"].detach().to(torch.float64)
        if reg_loss.requires_grad:
            reg_loss.backward()
            any_backward = True
        del h_prose, prose_out, reg_loss

        # 3. Structural syntax-margin self-distillation anchoring (sequential .backward() frees graph #3!)
        syn_w = float(syntax_anchor_weight)
        if syntax_anchor_batches and syn_w > 0.0:
            s_ids, s_att, s_win, s_tau, s_msk = syntax_anchor_batches[(step - 1) % len(syntax_anchor_batches)]
            h_syn = forward_hidden_fn(s_ids, s_att)
            syn_loss = chunked_syntax_margin_hinge_loss_v80(
                h_syn.reshape(-1, int(h_syn.shape[-1])),
                s_win.reshape(-1), s_tau.reshape(-1), s_msk.reshape(-1),
                lm_weight, lm_bias=lm_bias, row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
            )
            syn_loss_det = syn_loss.detach().to(torch.float64)
            if syn_loss.requires_grad:
                (syn_w * syn_loss).backward()
                any_backward = True
            del h_syn, syn_loss
        else:
            syn_loss_det = torch.zeros((), dtype=torch.float64, device=lm_weight.device)

        if not any_backward:
            raise RuntimeError("No Stage 1B loss term requires grad")
        total_loss_det = code_loss_det + reg_loss_det + syn_w * syn_loss_det
        grad_norm_t = clip_grad_norm_pure_v80(params, max_norm=float(grad_clip_norm))
        adamw_step_pure_v80(params, adamw_state, step, lr=cur_lr, beta1=0.9, beta2=0.95, weight_decay=0.0)

        if not use_mse_ablation:
            ctrl.update_tensor(prose_kl_det, prose_nll_delta_det)

        if step in ckpt_set:
            # Single checkpoint-boundary host transfer (ZERO mid-training-loop sync!)
            vals = torch.stack(
                [
                    total_loss_det,
                    code_loss_det,
                    prose_kl_det,
                    prose_nll_delta_det,
                    prose_mse_det,
                    syn_loss_det,
                    grad_norm_t.detach().to(torch.float64),
                ]
            ).cpu().tolist()
            step_metrics = {
                "total_loss": float(vals[0]),
                "code_loss": float(vals[1]),
                "prose_kl": float(vals[2]),
                "prose_nll_delta": float(vals[3]),
                "prose_hidden_mse": float(vals[4]),
                "syntax_loss": float(vals[5]),
                "grad_norm": float(vals[6]),
            }
            _eval_and_track_ckpt(step, cur_lr, step_metrics)

    # Restore best feasible checkpoint (rolling back cleanly if final checkpoint violated safeguards!)
    restore_lora_state_v80(adapters, best_snap)
    return {
        "objective": str(objective),
        "n_steps": int(n_steps),
        "selected_checkpoint_step": int(best_ckpt_step),
        "rolled_back": bool(rolled_back or best_ckpt_step < int(n_steps)),
        "checkpoints": checkpoints,
        "final_dual_state": ctrl.state_dict(),
        "wall_sec": float(time.perf_counter() - t0),
    }


def run_preservation_ablation_v80(
    forward_hidden_fn: Callable[[Tensor, Tensor | None], Tensor],
    adapters: Mapping[tuple[int, str], FullInputLoRAAdapterV80],
    lm_weight: Tensor,
    *,
    code_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]],
    prose_batches_8: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    prose_batches_rot: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]],
    syntax_anchor_batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]],
    selection_eval_fn: Callable[[int], dict[str, Any]],
    n_steps: int = 12,
    peak_lr: float = 5e-5,
    min_lr: float = 5e-6,
    warmup_steps: int = 2,
    syntax_anchor_weight: float = 0.1,
    lm_bias: Tensor | None = None,
    row_tile_size: int = 128,
    vocab_tile_size: int = 4096,
    owner_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Astra §9.3 4-arm preservation ablation: MSE+8 -> KL+8 -> KL+rotating -> KL+rotating+syntax."""
    init_snap = snapshot_lora_state_v80(adapters)
    specs = (
        ("mse_8", prose_batches_8, True, 0.0),
        ("kl_8", prose_batches_8, False, 0.0),
        ("kl_rot", prose_batches_rot, False, 0.0),
        ("kl_rot_syntax", prose_batches_rot, False, float(syntax_anchor_weight)),
    )
    out: dict[str, Any] = {}
    try:
        for tag, p_b, mse_flag, syn_w in specs:
            restore_lora_state_v80(adapters, init_snap)
            res = train_stage1b_adapter_v80(
                forward_hidden_fn, adapters, lm_weight,
                prose_batches=p_b, n_steps=n_steps, eval_checkpoints=(0, n_steps),
                peak_lr=peak_lr, min_lr=min_lr, warmup_steps=warmup_steps,
                objective="native_ce", code_batches=code_batches,
                syntax_anchor_batches=syntax_anchor_batches if syn_w > 0.0 else None,
                syntax_anchor_weight=syn_w, use_mse_ablation=mse_flag,
                lm_bias=lm_bias, row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
                owner_model=owner_model, selection_eval_fn=selection_eval_fn,
            )
            out[tag] = {
                "selected_checkpoint_step": res["selected_checkpoint_step"],
                "rolled_back": res["rolled_back"],
                "final_selection": res["checkpoints"][-1].get("selection", {}),
                "wall_sec": res["wall_sec"],
            }
    finally:
        restore_lora_state_v80(adapters, init_snap)
    return out


def build_prose_train_batches_stage1b_v80(
    model: nn.Module,
    tokenizer: Any,
    docs: Sequence[str],
    *,
    batch_size: int,
    lm_w: Tensor,
    lm_b: Tensor | None,
    vocab_tile_size: int,
    device: torch.device,
    max_len: int = 128,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]]:
    """Precompute pristine reference hidden states & NLL for rotating prose trust-region batches."""
    batches: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float]] = []
    bsz = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(docs), bsz):
            pk = pack_complete_code_buckets_v80(
                [("", s) for s in docs[start : start + bsz]], tokenizer, device=device,
                max_prompt_tokens=8, max_completion_tokens=max_len,
                max_scored_positions=None, append_eos=False, bucket_step=16,
            )
            ids_in, tgt = pk["input_ids"][:, :-1].contiguous(), pk["input_ids"][:, 1:].contiguous()
            msk, att = pk["completion_mask"][:, 1:].contiguous(), pk["attention_mask"][:, :-1].contiguous()
            h_ref = extract_hf_backbone_hidden_v80(model, ids_in, attention_mask=att).detach()
            ref_nll = float(
                eval_completion_nll_per_byte_v80(model, pk, lm_w, lm_b, chunk_size=vocab_tile_size)["nll_per_token"]
            )
            batches.append((ids_in, tgt, msk, att, h_ref, ref_nll))
    return batches


def build_syntax_anchor_batches_stage1b_v80(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    lm_w: Tensor,
    lm_b: Tensor | None,
    raw_bytes_map: Sequence[bytes | None] | Mapping[int, bytes | None],
    margin_cap: float,
    row_tile_size: int,
    vocab_tile_size: int,
    device: torch.device,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Precompute pristine structural syntax-token margins on recipient's syntactically valid rollouts."""
    _p, syn_ok, texts, _vr = eval_tasks_batched_stage1b_v80(
        model, tokenizer, tasks, max_new_tokens=max_new_tokens,
        vocab_tile_size=vocab_tile_size, device=device, batch_size=batch_size, sandbox_eval_fn=sandbox_eval_fn,
    )
    valid_pairs = [
        (format_dev_task_prompt_v80(t)[0], txt)
        for t, s_ok, txt in zip(tasks, syn_ok, texts, strict=True)
        if s_ok and txt.strip()
    ]
    if not valid_pairs:
        valid_pairs = [task_to_prompt_completion_v80(t) for t in tasks[: max(1, min(4, len(tasks)))]]
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None
    syn_lut = build_syntax_class_lut_v80(raw_bytes_map, eos_token_id=eos_id, device=device)
    out: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    bsz = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(valid_pairs), bsz):
            pk = pack_complete_code_buckets_v80(
                valid_pairs[start : start + bsz], tokenizer, device=device,
                max_prompt_tokens=384, max_completion_tokens=max_new_tokens,
                max_scored_positions=None, append_eos=True, bucket_step=32, raw_bytes_map=raw_bytes_map,
            )
            ids_in, tgt = pk["input_ids"][:, :-1].contiguous(), pk["input_ids"][:, 1:].contiguous()
            att, c_msk = pk["attention_mask"][:, :-1].contiguous(), pk["full_completion_mask"][:, 1:].contiguous()
            _, st_msk = classify_syntax_token_classes_v80(tgt, class_lut=syn_lut)
            comb_msk = (st_msk * c_msk).contiguous()
            h_ref = extract_hf_backbone_hidden_v80(model, ids_in, attention_mask=att).detach()
            pre = precompute_pristine_syntax_margins_v80(
                h_ref.reshape(-1, int(h_ref.shape[-1])), lm_w, comb_msk.reshape(-1),
                lm_bias=lm_b, margin_cap=margin_cap, row_tile_size=row_tile_size, vocab_tile_size=vocab_tile_size,
            )
            b_s, t_s = int(ids_in.shape[0]), int(ids_in.shape[1])
            w_v = pre["winner_ids"].view(b_s, t_s)
            h_v = pre["hinge_targets"].view(b_s, t_s)
            out.append((ids_in, att, w_v, h_v, pre["structural_mask"].view(b_s, t_s)))
    return out
