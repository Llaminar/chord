# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Rule 6 Layer 2 (Lean Module #61) zero-backprop per-head sensitivity calibrator & bridge wiring."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.attention_anatomy.operator_decomp import GqaAttnLayerRefV80, discover_gqa_attention_layers_v80
from chord_v80.competency_eval.backend import chunked_token_logprobs_v80
from chord_v80.dense_bridge_decode.config import BridgeDecodeConfigV80
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    compute_optimal_head_budgets_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
from chord_v80.qwen25_7b_moe_transpile.config_and_ledger import (
    Step1HeadBudgetManifestV80,
    Step1TranspileConfigV80,
    validate_step1_head_budget_manifest_v80,
)
from chord_v80.swiglu_subcircuit.shared_collector import _unwrap_backbone_safe_v80, forward_text_backbone_hidden_v80

__all__ = [
    "build_calibrated_bridge_config_v80",
    "calibrate_step1_head_budgets_v80",
    "compute_chunked_kl_and_top1_v80",
    "forward_backbone_hidden_masked_v80",
    "load_lean_m61_rule6_spec_v80",
    "masked_mean_nll_v80",
    "measure_per_head_sensitivities_v80",
    "verify_lean_m61_witness_parity_v80",
]

_SPECS_JSON_REL = Path("benchmarks") / "v7_0_transport" / "_lean_certified_specs.json"


@torch.no_grad()
def forward_backbone_hidden_masked_v80(
    model_or_bb: nn.Module | UnwrappedBackboneV80,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    max_batch_tokens: int = 2048,
) -> Tensor:
    """Run ``text_backbone`` with ``use_cache=False`` AND optional ``attention_mask`` (zero pad contamination!)."""
    if attention_mask is None:
        return forward_text_backbone_hidden_v80(model_or_bb, input_ids, max_batch_tokens=max_batch_tokens)
    bb = model_or_bb if isinstance(model_or_bb, UnwrappedBackboneV80) else _unwrap_backbone_safe_v80(model_or_bb)
    fn = bb.text_backbone.forward if isinstance(bb.text_backbone, nn.Module) else bb.text_backbone
    params = inspect.signature(fn).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not (has_varkw or "attention_mask" in params):
        return forward_text_backbone_hidden_v80(bb, input_ids, max_batch_tokens=max_batch_tokens)

    base_kw: dict[str, Any] = {}
    if has_varkw or "use_cache" in params:
        base_kw["use_cache"] = False
    if has_varkw or "return_dict" in params:
        base_kw["return_dict"] = True

    def _run_blk(ids_blk: Tensor, mask_blk: Tensor) -> Tensor:
        out = bb.text_backbone(
            input_ids=ids_blk,
            attention_mask=mask_blk.to(device=ids_blk.device, dtype=torch.int64),
            **base_kw,
        )
        h = out if isinstance(out, Tensor) else (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0])
        return h.detach()

    b_tot = int(input_ids.size(0))
    s_len = max(1, int(input_ids.size(1)))
    if b_tot > 1 and b_tot * s_len > int(max_batch_tokens):
        b_step = max(1, int(max_batch_tokens) // s_len)
        return torch.cat(
            [_run_blk(input_ids[b0 : b0 + b_step], attention_mask[b0 : b0 + b_step]) for b0 in range(0, b_tot, b_step)],
            dim=0,
        )
    return _run_blk(input_ids, attention_mask)


@torch.no_grad()
def _summarize_2d_f64_v80(mat: Tensor) -> dict[str, float]:
    """Single-transfer summary stats (min, mean, max, std) of a 2D FP64 tensor."""
    if _is_fake_mode_active() or mat.numel() == 0:
        return {"min": 1.0, "mean": 1.0, "max": 1.0, "std": 0.0}
    flat = mat.reshape(-1).to(torch.float64)
    mn = flat.amin()
    me = flat.mean()
    mx = flat.amax()
    st = torch.sqrt((flat - me).square().mean().clamp_min(0.0))
    vals = torch.stack((mn, me, mx, st)).to("cpu").tolist()
    return {"min": float(vals[0]), "mean": float(vals[1]), "max": float(vals[2]), "std": float(vals[3])}


@torch.no_grad()
def measure_per_head_sensitivities_v80(
    model: nn.Module,
    cal_input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    max_batch_tokens: int = 2048,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-backprop forward measurement of Module #61 ``(J_{l,h}, C_{l,h}, s_{l,h} = J * C)``.

    Respects optional ``attention_mask`` so right/left padded positions NEVER pollute head sensitivities!
    """
    layer_refs: list[GqaAttnLayerRefV80] = discover_gqa_attention_layers_v80(model)
    n_layers = len(layer_refs)
    h_q = int(layer_refs[0].num_q_heads)
    d_h = int(layer_refs[0].head_dim)
    dev = layer_refs[0].o_proj.weight.device

    j_mat = torch.zeros((n_layers, h_q), device=dev, dtype=torch.float64)
    c_sum = torch.zeros((n_layers, h_q), device=dev, dtype=torch.float64)
    c_sq = torch.zeros((n_layers, h_q), device=dev, dtype=torch.float64)
    c_cnt = torch.zeros((n_layers,), device=dev, dtype=torch.float64)

    for li, ref in enumerate(layer_refs):
        wo = ref.o_proj.weight.detach().to(device=dev, dtype=torch.float64).view(-1, h_q, d_h)
        j_mat[li] = wo.square().sum(dim=(0, 2)) / float(max(1, d_h))

    ids_dev = cal_input_ids.to(device=dev)
    vm_dev = attention_mask.to(device=dev, dtype=torch.bool) if attention_mask is not None else None
    active_vm: list[Tensor | None] = [None]

    handles: list[Any] = []
    try:
        for li, ref in enumerate(layer_refs):

            def _make_pre_hook(idx: int) -> Any:
                def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                    x_h = args[0].detach().to(device=dev, dtype=torch.float64).reshape(-1, h_q, d_h)
                    e_tok = x_h.square().mean(dim=-1)  # [M, H_q]
                    cur_vm = active_vm[0]
                    if cur_vm is not None:
                        w_f = cur_vm.reshape(-1, 1).to(torch.float64)
                        c_sum[idx].add_((e_tok * w_f).sum(dim=0))
                        c_sq[idx].add_((e_tok.square() * w_f).sum(dim=0))
                        c_cnt[idx].add_(w_f.sum())
                    else:
                        c_sum[idx].add_(e_tok.sum(dim=0))
                        c_sq[idx].add_(e_tok.square().sum(dim=0))
                        c_cnt[idx].add_(float(int(e_tok.size(0))))

                return _hook

            handles.append(ref.o_proj.register_forward_pre_hook(_make_pre_hook(li)))

        b_tot = int(ids_dev.size(0))
        s_len = max(1, int(ids_dev.size(1)))
        b_step = max(1, int(max_batch_tokens) // s_len)
        for b0 in range(0, b_tot, b_step):
            b1 = min(b_tot, b0 + b_step)
            blk_vm = vm_dev[b0:b1] if vm_dev is not None else None
            active_vm[0] = blk_vm
            forward_backbone_hidden_masked_v80(
                model,
                ids_dev[b0:b1],
                attention_mask=blk_vm,
                max_batch_tokens=max_batch_tokens,
            )
    finally:
        for h in handles:
            h.remove()

    cnt_safe = c_cnt.clamp_min(1.0).unsqueeze(1)
    mean_e = c_sum / cnt_safe
    var_e = (c_sq / cnt_safe - mean_e.square()).clamp_min(0.0)
    c_mat = (mean_e + torch.sqrt(var_e + 1.0e-12)).clamp_min(1.0e-12)
    s_mat = (j_mat.clamp_min(1.0e-12) * c_mat).clamp_min(1.0e-12)
    return j_mat, c_mat, s_mat


@torch.no_grad()
def calibrate_step1_head_budgets_v80(
    model: nn.Module,
    cal_input_ids: Tensor,
    config: Step1TranspileConfigV80,
    *,
    attention_mask: Tensor | None = None,
    max_batch_tokens: int = 2048,
) -> Step1HeadBudgetManifestV80:
    """Calibrate exact Lean Module #61 per-head page-opening schedule ``int32[L, H]`` on-device."""
    config.validate()
    j_mat, c_mat, s_mat = measure_per_head_sensitivities_v80(
        model,
        cal_input_ids,
        attention_mask=attention_mask,
        max_batch_tokens=max_batch_tokens,
    )
    n_layers, h_q = int(s_mat.size(0)), int(s_mat.size(1))
    min_open = int(config.head_budget_min_open)
    max_open = int(config.head_budget_max_open)
    mean_open = min(max_open, max(min_open, int(config.head_budget_mean_open)))
    tot_b = int(n_layers * h_q * mean_open)
    p_val = float(config.head_budget_exponent_p)

    sched = compute_optimal_head_budgets_v80(
        s_mat,
        tot_b,
        exponent_p=p_val,
        min_open=min_open,
        max_open=max_open,
        validate_values=not _is_fake_mode_active(),
    )

    opt_cost_t = (s_mat / sched.to(torch.float64).clamp_min(1.0).pow(p_val)).sum()
    uni_cost_t = (s_mat / (float(mean_open) ** p_val)).sum()
    if _is_fake_mode_active():
        opt_cost, uni_cost = 1.0, 1.0
    else:
        c_pair = torch.stack((opt_cost_t, uni_cost_t)).to("cpu").tolist()
        opt_cost, uni_cost = float(c_pair[0]), float(c_pair[1])
        if not (math.isfinite(opt_cost) and math.isfinite(uni_cost)):
            raise ValueError(f"Non-finite Module #61 proxy costs: opt={opt_cost}, uni={uni_cost}")

    manifest = Step1HeadBudgetManifestV80(
        head_budget_schedule=sched,
        budget_policy=BUDGET_POLICY_OPTIMAL_V80,
        decay_exponent_p=p_val,
        total_budget=tot_b,
        min_open=min_open,
        max_open=max_open,
        optimal_proxy_cost=opt_cost,
        uniform_proxy_cost=uni_cost,
        strictly_beats_uniform=bool(opt_cost < uni_cost - 1.0e-12),
        j_summary=_summarize_2d_f64_v80(j_mat),
        c_summary=_summarize_2d_f64_v80(c_mat),
    )
    validate_step1_head_budget_manifest_v80(
        manifest,
        num_layers=n_layers,
        num_q_heads=h_q,
        require_calibrated=config.require_calibrated_budget,
    )
    return manifest


def build_calibrated_bridge_config_v80(
    config: Step1TranspileConfigV80,
    manifest: Step1HeadBudgetManifestV80,
    *,
    num_layers: int | None = None,
    num_q_heads: int | None = None,
) -> BridgeDecodeConfigV80:
    """Build a fail-closed Rule 6 Layer 2 ``BridgeDecodeConfigV80`` wired with ``head_budget_schedule``."""
    config.validate()
    validate_step1_head_budget_manifest_v80(
        manifest,
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        require_calibrated=config.require_calibrated_budget,
    )
    b_cfg = BridgeDecodeConfigV80(
        arm=config.bridge_arm,
        max_seq_len=config.max_seq_len,
        sink_len=config.sink_len,
        local_window=config.local_window,
        page_size=config.page_size,
        min_cross_level=config.min_cross_level,
        middle_b_open=config.middle_b_open,
        anchor_b_open=config.anchor_b_open,
        beam_width=config.beam_width,
        use_cuda_graph=config.use_cuda_graph,
        budget_policy=manifest.budget_policy,
        head_budgets=manifest.head_budget_schedule,
        head_b_open_cap=manifest.max_open,
    )
    b_cfg.validate()
    return b_cfg


def load_lean_m61_rule6_spec_v80(repo_root: Path | None = None) -> dict[str, Any]:
    """Load Lean Module #61 ``rule6_optimal_head_budget_spec`` from ``_lean_certified_specs.json``."""
    base = Path(__file__).resolve().parents[3] if repo_root is None else Path(repo_root)
    spec_path = base / _SPECS_JSON_REL
    if not spec_path.is_file():
        raise FileNotFoundError(f"Lean certified specs JSON not found at {spec_path}")
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    m61 = data.get("attention_accuracy_scaling_law_ledgers", {})
    rule6 = m61.get("rule6_optimal_head_budget_spec")
    if not isinstance(rule6, dict):
        raise ValueError("Missing attention_accuracy_scaling_law_ledgers.rule6_optimal_head_budget_spec in Lean specs")
    return dict(rule6)


@torch.no_grad()
def verify_lean_m61_witness_parity_v80(
    device: torch.device | str = "cpu",
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Verify exact numerical parity against Lean Module #61 canonical witness ``[1,1,8,64] -> [2,2,4,8]``."""
    spec = load_lean_m61_rule6_spec_v80(repo_root=repo_root)
    sens_list = [float(v) for v in spec["canonical_witness_sensitivities"]]
    exp_opt = [int(v) for v in spec["canonical_witness_optimal_budgets"]]
    exp_uni = [int(v) for v in spec["canonical_witness_uniform_budgets"]]
    tot_b = int(spec["canonical_reference_total_budget"])
    p_val = float(spec["canonical_exponent_p_num"]) / float(spec["canonical_exponent_p_den"])
    min_open = int(spec["min_open_floor"])
    max_open = int(spec["max_open_cap"])

    sens_t = torch.tensor(sens_list, device=torch.device(device), dtype=torch.float64)
    got_t = compute_optimal_head_budgets_v80(
        sens_t,
        tot_b,
        exponent_p=p_val,
        min_open=min_open,
        max_open=max_open,
    )
    got_list = [int(v) for v in got_t.detach().to("cpu").tolist()]
    opt_cost = sum(s / (float(b) ** p_val) for s, b in zip(sens_list, got_list, strict=True))
    uni_cost = sum(s / (float(b) ** p_val) for s, b in zip(sens_list, exp_uni, strict=True))
    exp_opt_cost = float(spec["canonical_witness_opt_cost_num"]) / float(spec["canonical_witness_opt_cost_den"])
    exp_uni_cost = float(spec["canonical_witness_uniform_cost_num"]) / float(spec["canonical_witness_uniform_cost_den"])

    policy_match = (
        str(spec["budget_policy_certified"]) == BUDGET_POLICY_OPTIMAL_V80
        and str(spec["budget_policy_fallback"]) == BUDGET_POLICY_UNIFORM_V80
    )
    passed = bool(
        policy_match
        and got_list == exp_opt
        and abs(opt_cost - exp_opt_cost) <= 1.0e-12
        and abs(uni_cost - exp_uni_cost) <= 1.0e-12
        and opt_cost < uni_cost
    )
    if not passed:
        raise RuntimeError(f"Lean Module #61 witness parity failed: got={got_list}, expected={exp_opt}")
    return {
        "passed": passed,
        "budget_policy_certified": BUDGET_POLICY_OPTIMAL_V80,
        "budget_policy_fallback": BUDGET_POLICY_UNIFORM_V80,
        "witness_sensitivities": sens_list,
        "witness_optimal_budgets": got_list,
        "witness_uniform_budgets": exp_uni,
        "witness_optimal_cost": opt_cost,
        "witness_uniform_cost": uni_cost,
        "lean_theorem_ref": str(spec["optimal_head_budget_theorem"]),
    }


@torch.no_grad()
def compute_chunked_kl_and_top1_v80(
    h_teacher: Tensor,
    h_student: Tensor,
    lm_head: nn.Linear,
    *,
    valid_mask: Tensor | None = None,
    vocab_chunk: int = 2048,
) -> dict[str, float]:
    """Static-shape exact masked forward KL ``D_KL(p_T || p_S)`` & top-1 (0 ``[M,V]`` allocs, 0 ``nonzero``!)."""
    ht = h_teacher.reshape(-1, int(h_teacher.shape[-1]))
    hs = h_student.reshape(-1, int(h_student.shape[-1]))
    m_tok = int(ht.shape[0])
    if m_tok == 0:
        return {"mean_kl": 0.0, "max_kl": 0.0, "top1_agreement": 1.0, "hidden_rel_l2": 0.0}
    w = lm_head.weight.detach()
    b = lm_head.bias.detach() if isinstance(lm_head.bias, Tensor) else None
    v_sz = int(w.shape[0])
    dev = ht.device
    v_step = max(1, int(vocab_chunk))

    vm = valid_mask.reshape(m_tok).to(device=dev, dtype=torch.bool) if valid_mask is not None else None
    w_m = vm.to(torch.float64) if vm is not None else torch.ones((m_tok,), device=dev, dtype=torch.float64)
    w_sum = w_m.sum()

    t_max = torch.full((m_tok,), -float("inf"), device=dev, dtype=torch.float64)
    s_max = torch.full((m_tok,), -float("inf"), device=dev, dtype=torch.float64)
    t_arg = torch.zeros((m_tok,), device=dev, dtype=torch.int64)
    s_arg = torch.zeros((m_tok,), device=dev, dtype=torch.int64)
    ht32, hs32 = ht.to(torch.float32), hs.to(torch.float32)

    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wc = w[v0:v1].to(device=dev, dtype=torch.float32)
        bc = b[v0:v1].to(device=dev, dtype=torch.float32) if b is not None else None
        lt = (ht32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        ls = (hs32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        mt, it = lt.max(dim=-1)
        ms, is_ = ls.max(dim=-1)
        upd_t = mt > t_max
        upd_s = ms > s_max
        t_max = torch.where(upd_t, mt, t_max)
        s_max = torch.where(upd_s, ms, s_max)
        t_arg = torch.where(upd_t, it + v0, t_arg)
        s_arg = torch.where(upd_s, is_ + v0, s_arg)

    t_z = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
    s_z = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wc = w[v0:v1].to(device=dev, dtype=torch.float32)
        bc = b[v0:v1].to(device=dev, dtype=torch.float32) if b is not None else None
        lt = (ht32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        ls = (hs32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        t_z.add_(torch.exp(lt - t_max.unsqueeze(-1)).sum(dim=-1))
        s_z.add_(torch.exp(ls - s_max.unsqueeze(-1)).sum(dim=-1))
    lse_t = t_max + torch.log(t_z.clamp_min(1.0e-300))
    lse_s = s_max + torch.log(s_z.clamp_min(1.0e-300))

    kl_tok = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wc = w[v0:v1].to(device=dev, dtype=torch.float32)
        bc = b[v0:v1].to(device=dev, dtype=torch.float32) if b is not None else None
        lt = (ht32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        ls = (hs32 @ wc.transpose(0, 1) + (bc if bc is not None else 0.0)).to(torch.float64)
        log_pt = lt - lse_t.unsqueeze(-1)
        log_ps = ls - lse_s.unsqueeze(-1)
        kl_tok.add_((torch.exp(log_pt) * (log_pt - log_ps)).sum(dim=-1))
    kl_tok = kl_tok.clamp_min(0.0)

    has_any = w_sum > 0.0
    denom = w_sum.clamp_min(1.0)
    mean_kl = torch.where(has_any, (kl_tok * w_m).sum() / denom, torch.zeros_like(denom))
    max_kl = torch.where(vm, kl_tok, torch.zeros_like(kl_tok)).amax() if vm is not None else kl_tok.amax()
    top1 = torch.where(has_any, ((t_arg == s_arg).to(torch.float64) * w_m).sum() / denom, torch.ones_like(denom))
    ht64, hs64 = ht.to(torch.float64), hs.to(torch.float64)
    num_h = ((ht64 - hs64).square().sum(dim=-1) * w_m).sum()
    den_h = (ht64.square().sum(dim=-1) * w_m).sum().clamp_min(1.0e-30)
    h_rel = torch.where(has_any, torch.sqrt(num_h / den_h), torch.zeros_like(denom))
    if _is_fake_mode_active():
        return {"mean_kl": 0.0, "max_kl": 0.0, "top1_agreement": 1.0, "hidden_rel_l2": 0.0}
    vals = torch.stack((mean_kl, max_kl, top1, h_rel)).to("cpu").tolist()
    return {
        "mean_kl": float(vals[0]),
        "max_kl": float(vals[1]),
        "top1_agreement": float(vals[2]),
        "hidden_rel_l2": float(vals[3]),
    }


@torch.no_grad()
def masked_mean_nll_v80(
    hidden: Tensor,
    input_ids: Tensor,
    lm_weight: Tensor,
    *,
    attention_mask: Tensor | None = None,
    vocab_chunk: int = 2048,
) -> float:
    if int(input_ids.size(1)) < 2:
        return 0.0
    lp = chunked_token_logprobs_v80(
        hidden[:, :-1, :],
        lm_weight,
        input_ids[:, 1:],
        vocab_chunk_size=vocab_chunk,
    ).to(torch.float64)
    if attention_mask is not None:
        vm = (attention_mask[:, :-1] > 0) & (attention_mask[:, 1:] > 0)
        wf = vm.to(device=lp.device, dtype=torch.float64)
        nll_t = (-lp * wf).sum() / wf.sum().clamp_min(1.0)
    else:
        nll_t = -lp.mean()
    return 0.0 if _is_fake_mode_active() else float(nll_t.item())
