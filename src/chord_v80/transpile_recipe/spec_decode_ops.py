# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 3 pure-device probability & support operators: slicedExact, boundedRefresh, projectedQ, stateExact."""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.citations import lean_theorem
from chord_v80.hub.json_strict import validate_int
from chord_v80.transpile_recipe.cycle_ledger import (
    CycleLedgerV80,
    _build_executed_and_per_cycle_ledgers_v80,
)
from chord_v80.transpile_recipe.runtime_guard import (
    _collect_step_storages_v80,
    _ForwardOperandGuardV80,
    _validate_and_measure_backbone_static_v80,
)
from chord_v80.transpile_recipe.synthetic_qwen2 import MiniKVCacheV80, MiniQwen2ForCausalLMV80

__all__ = [
    "SelfSpecDecodeResultV80",
    "_build_executed_and_per_cycle_ledgers_v80",
    "_count_dyadic_nodes_span_v80",
    "_crop_cache_to_length_v80",
    "_direct_greedy_single_row_v80",
    "_dyadic_cross_node_bytes_v80",
    "_dyadic_tree_node_bytes_v80",
    "_dyadic_tree_span_bytes_v80",
    "_forward_cache_replay_v80",
    "_forward_step_v80",
    "_infer_backbone_weight_bytes_v80",
    "_infer_kv_per_tok_bytes_v80",
    "_init_decode_cache_v80",
    "bounded_refresh_v80",
    "direct_greedy_generate_v80",
    "projected_q_on_support_v80",
    "prompt_vocab_slice_v80",
    "sliced_exact_metrics_v80",
    "speculative_verify_batch_probs_v80",
    "speculative_verify_probs_v80",
]


@dataclass(frozen=True)
class SelfSpecDecodeResultV80:
    """Output & certified Module #51 runtime telemetry of lossless self-verifying speculative decoding."""

    output_ids: Tensor
    generated_tokens: int
    per_row_generated_tokens: tuple[int, ...]
    verify_cycles: int
    verify_input_lengths: tuple[int, ...]
    used_persistent_cache: bool
    used_sliced_draft_projection: bool
    total_drafted: int
    total_accepted: int
    bonus_emitted: int
    refresh_count: int
    rollback_replay_forwards: int
    support_size_init: int
    support_size_final: int
    vocab_cap: int
    alpha_by_horizon: tuple[float, ...]
    mean_accepted_per_cycle: float
    mean_emitted_per_cycle: float
    valid_cycle_trace: bool
    executed_totals: CycleLedgerV80
    runtime_ledger: CycleLedgerV80
    crossover_gate: dict[str, Any]
    valid_self_draft_cycle_trace: bool = False
    analytical_tariff_ledger: CycleLedgerV80 | None = None
    traffic_accounting_mode: str = "executed_logical_operands"
    traffic_accounting_scope: str = "decode_cycles_and_support_init"

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_tokens": self.generated_tokens,
            "per_row_generated_tokens": list(self.per_row_generated_tokens),
            "verify_cycles": self.verify_cycles,
            "verify_input_lengths": list(self.verify_input_lengths),
            "used_persistent_cache": self.used_persistent_cache,
            "used_sliced_draft_projection": self.used_sliced_draft_projection,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "bonus_emitted": self.bonus_emitted,
            "refresh_count": self.refresh_count,
            "rollback_replay_forwards": self.rollback_replay_forwards,
            "support_size_init": self.support_size_init,
            "support_size_final": self.support_size_final,
            "vocab_cap": self.vocab_cap,
            "alpha_by_horizon": list(self.alpha_by_horizon),
            "mean_accepted_per_cycle": self.mean_accepted_per_cycle,
            "mean_emitted_per_cycle": self.mean_emitted_per_cycle,
            "valid_cycle_trace": self.valid_cycle_trace,
            "valid_self_draft_cycle_trace": self.valid_self_draft_cycle_trace,
            "traffic_accounting_mode": self.traffic_accounting_mode,
            "traffic_accounting_scope": self.traffic_accounting_scope,
            "executed_totals": self.executed_totals.to_dict(),
            "runtime_ledger": self.runtime_ledger.to_dict(),
            "analytical_tariff_ledger": (
                self.analytical_tariff_ledger.to_dict() if self.analytical_tariff_ledger is not None else None
            ),
            "crossover_gate": dict(self.crossover_gate),
        }


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.slicedExact")
@torch.no_grad()
def prompt_vocab_slice_v80(
    prompt_ids: Tensor,
    base_logits: Tensor,
    cap: int,
    *,
    init_cap: int | None = None,
) -> Tensor:
    """Build initial prompt-scoped active vocabulary boolean mask ``S_0`` with ``1 <= |S_0| <= cap``."""
    if base_logits.ndim != 1:
        raise ValueError(f"base_logits must be 1D [V], got {tuple(base_logits.shape)}")
    v_size = int(base_logits.shape[0])
    validate_int(cap, "cap", min_val=1)
    eff_cap = min(int(cap), v_size)
    if init_cap is None:
        eff_init = eff_cap
    else:
        validate_int(init_cap, "init_cap", min_val=1)
        eff_init = min(int(init_cap), eff_cap)

    dev = base_logits.device
    z64 = base_logits.to(torch.float64)
    shifted = z64 - z64.amax() - 1.0
    flat_prompt = prompt_ids.reshape(-1).to(device=dev, dtype=torch.int64).clamp(0, v_size - 1)
    if flat_prompt.numel() > 0:
        ones_p = torch.ones((flat_prompt.numel(),), device=dev, dtype=torch.float64)
        priority = shifted.scatter(0, flat_prompt, ones_p)
    else:
        priority = shifted
    top_idx = torch.topk(priority, k=eff_init, dim=0, largest=True, sorted=False).indices
    mask = torch.zeros((v_size,), device=dev, dtype=torch.bool)
    ones_m = torch.ones((eff_init,), device=dev, dtype=torch.bool)
    return mask.scatter(0, top_idx, ones_m)


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.boundedRefreshCard")
@torch.no_grad()
def bounded_refresh_v80(
    support_mask: Tensor,
    evidence_ids: Tensor,
    cap: int,
    rejected: bool | Tensor,
) -> Tensor:
    """Exact pure-device mirror of Module #51 ``boundedRefresh`` (monotonicity + persistent ``|S| <= cap``)."""
    if support_mask.ndim != 1 or support_mask.dtype != torch.bool:
        raise ValueError(
            f"support_mask must be 1D bool [V], got shape={tuple(support_mask.shape)} dtype={support_mask.dtype}"
        )
    validate_int(cap, "cap", min_val=1)
    dev = support_mask.device
    v_size = int(support_mask.shape[0])
    ev_flat = evidence_ids.reshape(-1).to(device=dev, dtype=torch.int64).clamp(0, v_size - 1)
    if ev_flat.numel() == 0:
        return support_mask.clone()
    ev_mask = torch.zeros((v_size,), device=dev, dtype=torch.bool).scatter(
        0, ev_flat, torch.ones((ev_flat.numel(),), device=dev, dtype=torch.bool)
    )
    cand_mask = support_mask | ev_mask
    fits = cand_mask.to(torch.int64).sum() <= int(cap)
    rej_t = (
        rejected.to(device=dev, dtype=torch.bool)
        if isinstance(rejected, Tensor)
        else torch.full((), bool(rejected), device=dev, dtype=torch.bool)
    )
    take = rej_t & fits
    return torch.where(take, cand_mask, support_mask)


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.refreshStateExact")
@torch.no_grad()
def projected_q_on_support_v80(logits: Tensor, support_mask: Tensor) -> Tensor:
    """Exact Module #51 ``projectedQ`` / ``sliced``: centered FP64 softmax restricted to ``support_mask``.

    On concrete CPU tensors, raises ``ValueError`` for empty support, ``NaN``/``+inf`` logits, or all-``-inf``
    active support; on GPU / ``FakeTensorMode``, stays zero-host-sync (use ``sliced_exact_metrics_v80()["valid"]``).
    """
    if logits.ndim != 1 or support_mask.ndim != 1 or logits.shape != support_mask.shape or logits.numel() == 0:
        raise ValueError(f"Shape mismatch: logits={tuple(logits.shape)}, support_mask={tuple(support_mask.shape)}")
    if support_mask.dtype != torch.bool:
        raise ValueError(f"support_mask must be bool, got {support_mask.dtype}")
    z64 = logits.to(torch.float64)
    neg_inf = torch.full_like(z64, float("-inf"))
    masked_z = torch.where(support_mask, z64, neg_inf)
    has_bad_z = (torch.isnan(z64) | torch.isposinf(z64)).any()
    has_fin_sup = torch.isfinite(masked_z).any()
    if (not _is_fake_mode_active()) and support_mask.device.type == "cpu":
        if not bool(support_mask.any().item()):
            raise ValueError("support_mask must select at least one support token (non-empty support required)")
        if bool(has_bad_z.item()):
            raise ValueError("logits must not contain NaN or +inf values")
        if not bool(has_fin_sup.item()):
            raise ValueError("support_mask must include at least one finite logit (non-degenerate support required)")
    max_z = masked_z.amax()
    safe_max = torch.where(torch.isfinite(max_z), max_z, torch.zeros_like(max_z))
    shifted = torch.where(support_mask, masked_z - safe_max, neg_inf)
    lse = torch.logsumexp(shifted, dim=0)
    raw = torch.where(support_mask, torch.exp(shifted - lse), torch.zeros_like(z64))
    denom = raw.sum().clamp_min(1e-300)
    return raw / denom


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.slicedExact")
@torch.no_grad()
def sliced_exact_metrics_v80(target_logits: Tensor, support_mask: Tensor) -> dict[str, Tensor]:
    """Verify Module #51 ``slicedExact``: ``TV(p, q_S) = eta`` and ``overlap(p, q_S) = 1 - eta`` on device."""
    q_s = projected_q_on_support_v80(target_logits, support_mask)
    z64 = target_logits.to(torch.float64)
    neg_inf = torch.full_like(z64, float("-inf"))
    masked_z = torch.where(support_mask, z64, neg_inf)
    valid = support_mask.any() & (~(torch.isnan(z64) | torch.isposinf(z64))).all() & torch.isfinite(masked_z).any()
    z_max = z64.amax()
    safe_zm = torch.where(torch.isfinite(z_max), z_max, torch.zeros_like(z_max))
    p = torch.softmax(z64 - safe_zm, dim=0)
    eta = torch.where(support_mask, torch.zeros_like(p), p).sum()
    overlap = torch.minimum(p, q_s).sum()
    tv = 0.5 * (p - q_s).abs().sum()
    return {"p": p, "q_s": q_s, "eta": eta, "overlap": overlap, "tv": tv, "valid": valid}


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.stateExact")
@torch.no_grad()
def speculative_verify_batch_probs_v80(
    p_target: Tensor,
    q_draft: Tensor,
    draft_tokens: Tensor,
) -> Tensor:
    """Canonical vectorized Module #51 ``acceptProb`` (`q==0 -> 0 else min(1, p/q)`) for ``[K, V]`` windows."""
    p64 = p_target.to(torch.float64)
    q64 = q_draft.to(torch.float64)
    idx = draft_tokens.reshape(-1, 1).to(device=p64.device, dtype=torch.int64)
    p_tok = p64.gather(1, idx).squeeze(1)
    q_tok = q64.gather(1, idx).squeeze(1)
    safe_q = torch.where(q_tok > 0.0, q_tok, torch.ones_like(q_tok))
    return torch.where(q_tok > 0.0, torch.minimum(torch.ones_like(p_tok), p_tok / safe_q), torch.zeros_like(p_tok))


@lean_theorem("Chord.V80.PromptSubcircuitAndMTP.stateExact")
@torch.no_grad()
def speculative_verify_probs_v80(
    p_target: Tensor,
    q_draft: Tensor,
    draft_token: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Module #51 ``acceptProb``, ``overlap``, and ``residDist`` (zero vector at exact full overlap)."""
    p64 = p_target.to(torch.float64)
    q64 = q_draft.to(torch.float64)
    acc_prob = speculative_verify_batch_probs_v80(p64.unsqueeze(0), q64.unsqueeze(0), draft_token.reshape(1)).squeeze(0)
    ov = torch.minimum(p64, q64).sum()
    rem = (p64 - q64).clamp_min(0.0)
    rem_sum = rem.sum()
    has_rem = rem_sum > 0.0
    safe_sum = torch.where(has_rem, rem_sum, torch.ones_like(rem_sum))
    resid = torch.where(has_rem, rem / safe_sum, torch.zeros_like(p64))
    return acc_prob, ov, resid


def _cache_kwarg_name_v80(fn: Any) -> str | None:
    """Detect Transformers 5.27+ ``cache`` kwarg vs legacy ``past_key_values`` (zero FutureWarning under -Werror!)."""
    params = inspect.signature(fn).parameters
    if "cache" in params:
        return "cache"
    if "past_key_values" in params:
        return "past_key_values"
    return None


def _extract_output_cache_v80(out: Any, fallback: Any) -> Any:
    return out.cache if hasattr(out, "cache") else getattr(out, "past_key_values", fallback)


def _crop_cache_to_length_v80(cache: Any, target_len: int) -> None:
    """Truncate ``MiniKVCacheV80`` or HF ``DynamicCache`` (both 4.x positive & 5.27+ negative ``tokens_to_remove``)."""
    cur_len = int(cache.get_seq_length(0))
    n_remove = cur_len - int(target_len)
    if n_remove <= 0:
        return
    if "tokens_to_remove" in inspect.signature(cache.crop).parameters:
        cache.crop(-n_remove)
    else:
        cache.crop(int(target_len))


@torch.no_grad()
def _forward_cache_replay_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    past_key_values: Any,
    trace_guard: _ForwardOperandGuardV80 | None = None,
) -> bool:
    """Replay accepted tokens into a restored dyadic cache WITHOUT running ``lm_head`` on ``.model`` backbones.

    Returns ``True`` iff a fallback model without callable ``.model`` executed ``lm_head`` during replay.
    """
    if trace_guard is not None:
        trace_guard.set_step_input_ids(input_ids)
    ctx = trace_guard if trace_guard is not None else nullcontext()
    inner = getattr(model, "model", None)
    if inner is not None and callable(inner):
        kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
        c_key = _cache_kwarg_name_v80(getattr(inner, "forward", inner))
        if c_key is not None and past_key_values is not None:
            kw[c_key] = past_key_values
        with ctx:
            inner(**kw)
        return False
    kw_m: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
    c_key_m = _cache_kwarg_name_v80(getattr(model, "forward", model))
    if c_key_m is not None and past_key_values is not None:
        kw_m[c_key_m] = past_key_values
    with ctx:
        model(**kw_m)
    return True


@torch.no_grad()
def _forward_step_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    past_key_values: Any = None,
    use_cache: bool = True,
    last_token_only: bool = False,
    trace_guard: _ForwardOperandGuardV80 | None = None,
) -> tuple[Tensor, Tensor, Any]:
    """Execute one incremental or full forward pass returning ``(logits, last_hidden, cache)``."""
    if trace_guard is not None:
        trace_guard.set_step_input_ids(input_ids)
    ctx = trace_guard if trace_guard is not None else nullcontext()
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", None)
    if inner is not None and callable(inner) and lm_head is not None and hasattr(lm_head, "weight"):
        kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": use_cache}
        c_key = _cache_kwarg_name_v80(getattr(inner, "forward", inner))
        if c_key is not None and past_key_values is not None:
            kw[c_key] = past_key_values
        with ctx:
            out = inner(**kw)
            h = getattr(out, "last_hidden_state", out[0] if isinstance(out, tuple) else out)
            h_proj = h[:, -1:, :] if last_token_only else h
            logits = lm_head(h_proj)
        if trace_guard is not None:
            exp_t = 1 if last_token_only else int(input_ids.shape[1])
            exp_v = int(lm_head.weight.shape[0])
            trace_guard.validate_output_logits(logits, expected_shape=(int(input_ids.shape[0]), exp_t, exp_v))
        return logits, h_proj, _extract_output_cache_v80(out, past_key_values)
    kw_m: dict[str, Any] = {"input_ids": input_ids, "output_hidden_states": True, "use_cache": use_cache}
    c_key_m = _cache_kwarg_name_v80(getattr(model, "forward", model))
    if c_key_m is not None and past_key_values is not None:
        kw_m[c_key_m] = past_key_values
    with ctx:
        out = model(**kw_m)
    logits = getattr(out, "logits", out[0] if isinstance(out, tuple) else out)
    if trace_guard is not None:
        exp_sh = (
            (int(input_ids.shape[0]), int(input_ids.shape[1]), int(lm_head.weight.shape[0]))
            if (lm_head is not None and hasattr(lm_head, "weight"))
            else None
        )
        trace_guard.validate_output_logits(logits, expected_shape=exp_sh)
    hs = getattr(out, "hidden_states", None)
    if hs is None:
        raise ValueError("Model must expose .model + .lm_head or output_hidden_states=True")
    h_last = hs[-1]
    if last_token_only:
        logits = logits[:, -1:, :]
        h_last = h_last[:, -1:, :]
    return logits, h_last, _extract_output_cache_v80(out, past_key_values)


def _infer_kv_per_tok_bytes_v80(model: nn.Module, cache: Any) -> int:
    """Infer exact per-token KV write bytes across all layers from the ACTUAL runtime cache storage dtype."""
    if cache is not None:
        c_layers = getattr(cache, "layers", None)
        if isinstance(c_layers, (list, tuple)) and len(c_layers) > 0:
            l0 = c_layers[0]
            if hasattr(l0, "k_buf") and hasattr(l0, "v_buf"):
                k_b, v_b = l0.k_buf, l0.v_buf
                return len(c_layers) * int(k_b.shape[1]) * int(k_b.shape[3]) * (k_b.element_size() + v_b.element_size())
            keys = getattr(l0, "keys", None)
            if isinstance(keys, Tensor) and keys.ndim == 4:
                return 2 * len(c_layers) * int(keys.shape[1]) * int(keys.shape[3]) * keys.element_size()
        k_list = getattr(cache, "k_cache", None)
        if isinstance(k_list, list) and len(k_list) > 0 and isinstance(k_list[0], Tensor) and k_list[0].ndim == 4:
            k0 = k_list[0]
            return 2 * len(k_list) * int(k0.shape[1]) * int(k0.shape[3]) * k0.element_size()
    inner = getattr(model, "model", model)
    m_layers = getattr(inner, "layers", None)
    if m_layers is not None and len(m_layers) > 0:
        sa0 = getattr(m_layers[0], "self_attn", None)
        kp = getattr(sa0, "k_proj", None) if sa0 is not None else None
        if kp is not None and hasattr(kp, "weight"):
            return 2 * len(m_layers) * int(kp.weight.shape[0]) * kp.weight.element_size()
    return 0


def _dyadic_tree_node_bytes_v80(cache: Any) -> int:
    """Exact per-node dyadic tree summary payload bytes across ALL layers of ``IncrementalDyadicBridgeCacheV80``."""
    c_layers = getattr(cache, "layers", None)
    if not isinstance(c_layers, (list, tuple)) or len(c_layers) == 0:
        return 0
    l0 = c_layers[0]
    if not (hasattr(l0, "k_min") and hasattr(l0, "k_mean") and hasattr(l0, "counts")):
        return 0
    h_kv = int(l0.k_min.shape[1])
    hd = int(l0.k_min.shape[3])
    per_head = (
        l0.counts.element_size()
        + l0.radius.element_size()
        + l0.is_exact_const.element_size()
        + (l0.k_min.element_size() + l0.k_max.element_size() + l0.k_mean.element_size() + l0.v_sum.element_size()) * hd
    )
    return len(c_layers) * h_kv * per_head


def _dyadic_cross_node_bytes_v80(cache: Any) -> int:
    """Exact per-node cross-moment ``c_cent_hi`` payload bytes across ALL layers (when ``lvl >= min_cross_level``)."""
    c_layers = getattr(cache, "layers", None)
    if not isinstance(c_layers, (list, tuple)) or len(c_layers) == 0:
        return 0
    l0 = c_layers[0]
    cc = getattr(l0, "c_cent_hi", None)
    if not isinstance(cc, Tensor) or cc.ndim != 5 or int(cc.shape[2]) <= 0:
        return 0
    return len(c_layers) * int(cc.shape[1]) * int(cc.shape[3]) * int(cc.shape[4]) * cc.element_size()


def _count_dyadic_nodes_span_v80(cache: Any, leaves_lo: int, leaves_hi: int) -> int:
    """Count exact completed dyadic tree nodes written/cleared on ``[leaves_lo, leaves_hi)`` (``cache.py:317,502``)."""
    if leaves_hi <= leaves_lo:
        return 0
    c_layers = getattr(cache, "layers", None)
    if not isinstance(c_layers, (list, tuple)) or len(c_layers) == 0:
        return 0
    l0 = c_layers[0]
    level_sizes = getattr(l0, "level_sizes", ())
    total = 0
    lo, hi = int(leaves_lo), int(leaves_hi)
    for lvl, sz in enumerate(level_sizes):
        p0 = lo >> lvl
        p1 = min(hi >> lvl, int(sz))
        if p1 > p0:
            total += p1 - p0
    return total


def _dyadic_tree_span_bytes_v80(cache: Any, leaves_lo: int, leaves_hi: int) -> int:
    """Exact base + level-dependent ``c_cent_hi`` bytes written/cleared across ``[leaves_lo, leaves_hi)``."""
    base_b = _dyadic_tree_node_bytes_v80(cache)
    if base_b <= 0 or leaves_hi <= leaves_lo:
        return 0
    l0 = cache.layers[0]
    level_sizes = getattr(l0, "level_sizes", ())
    cross_b = _dyadic_cross_node_bytes_v80(cache)
    min_cross = int(getattr(l0, "min_cross_level", len(level_sizes)))
    total_b = 0
    lo, hi = int(leaves_lo), int(leaves_hi)
    for lvl, sz in enumerate(level_sizes):
        p0 = lo >> lvl
        p1 = min(hi >> lvl, int(sz))
        if p1 > p0:
            per_node = base_b + (cross_b if (cross_b > 0 and lvl >= min_cross) else 0)
            total_b += (p1 - p0) * per_node
    return total_b


def _infer_backbone_weight_bytes_v80(model: nn.Module, fallback: int) -> int:
    """Validate backbone graph (no cycles/non-Module layers) & infer static parameter+buffer bytes."""
    return _validate_and_measure_backbone_static_v80(model, fallback)


@torch.no_grad()
def _init_decode_cache_v80(model: nn.Module, batch_size: int, device: torch.device, dtype: torch.dtype) -> Any:
    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    if wrapper is not None and hasattr(wrapper, "allocate_cache"):
        return wrapper.allocate_cache(batch_size=batch_size, device=device, dtype=dtype)
    if isinstance(model, MiniQwen2ForCausalLMV80):
        return MiniKVCacheV80(len(model.model.layers))
    return None


@torch.no_grad()
def _direct_greedy_single_row_v80(
    model: nn.Module,
    prompt_row: Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: int | None = None,
    slice_prefill_logits: bool = True,
    session_lm_taint: dict[Any, Any] | None = None,
) -> Tensor:
    dev = prompt_row.device
    lm_head = getattr(model, "lm_head", None)
    dt = lm_head.weight.dtype if (lm_head is not None and hasattr(lm_head, "weight")) else torch.float32
    cache = _init_decode_cache_v80(model, 1, dev, dt)

    def _mk_g(cur_c: Any) -> _ForwardOperandGuardV80 | None:
        if session_lm_taint is None:
            return None
        return _ForwardOperandGuardV80(*_collect_step_storages_v80(model, cur_c), session_lm_taint=session_lm_taint)

    logits, _, cache = _forward_step_v80(
        model, prompt_row, past_key_values=cache, use_cache=True,
        last_token_only=slice_prefill_logits, trace_guard=_mk_g(cache),
    )
    next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    seq = torch.cat((prompt_row, next_tok), dim=1)
    if eos_token_id is not None and (not _is_fake_mode_active()) and int(next_tok[0, 0].item()) == eos_token_id:
        return seq
    has_cache = cache is not None and (hasattr(cache, "get_seq_length") or hasattr(cache, "crop"))
    for _ in range(max_new_tokens - 1):
        step_in = next_tok if has_cache else seq
        c_in = cache if has_cache else None
        logits, _, cache = _forward_step_v80(
            model, step_in, past_key_values=c_in, use_cache=has_cache, trace_guard=_mk_g(c_in)
        )
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat((seq, next_tok), dim=1)
        if eos_token_id is not None and (not _is_fake_mode_active()) and int(next_tok[0, 0].item()) == eos_token_id:
            break
    return seq


@torch.no_grad()
def direct_greedy_generate_v80(
    model: nn.Module,
    prompt_ids: Tensor,
    max_new_tokens: int,
    *,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    slice_prefill_logits: bool = True,
    _session_lm_taint: dict[Any, Any] | None = None,
) -> Tensor:
    """Reference greedy target generation supporting ``B >= 1``, incremental KV cache, and EOS stopping."""
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) < 1 or int(prompt_ids.shape[1]) < 1:
        raise ValueError(f"prompt_ids must have shape [B >= 1, T >= 1], got {tuple(prompt_ids.shape)}")
    validate_int(max_new_tokens, "max_new_tokens", min_val=1)
    b_sz = int(prompt_ids.shape[0])
    kw: dict[str, Any] = {
        "eos_token_id": eos_token_id,
        "slice_prefill_logits": slice_prefill_logits,
        "session_lm_taint": _session_lm_taint,
    }
    if b_sz == 1:
        return _direct_greedy_single_row_v80(model, prompt_ids, max_new_tokens, **kw)
    rows = [_direct_greedy_single_row_v80(model, prompt_ids[b : b + 1], max_new_tokens, **kw) for b in range(b_sz)]
    max_len = max(int(r.shape[1]) for r in rows)
    pad_val = int(pad_token_id) if pad_token_id is not None else (int(eos_token_id) if eos_token_id is not None else 0)
    padded: list[Tensor] = []
    for r in rows:
        gap = max_len - int(r.shape[1])
        if gap > 0:
            p_blk = torch.full((1, gap), pad_val, device=r.device, dtype=r.dtype)
            padded.append(torch.cat((r, p_blk), dim=1))
        else:
            padded.append(r)
    return torch.cat(padded, dim=0)
