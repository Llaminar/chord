# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Strictly sealed output-only black-box oracle (O1/O2/O3/O3+), wire codec & atomic metering."""

from __future__ import annotations

import hashlib
import math
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.evaluator import HeldOutEvaluatorV80
from chord_v80.blackbox_recreation.ledgers import CommonVocabMappingV80
from chord_v80.blackbox_recreation.tiled_vocab import tiled_logsumexp_lm_head_v80

__all__ = [
    "ORACLE_CHANNELS_V80",
    "BudgetExceededError",
    "HeldOutEvaluatorV80",
    "OracleBudgetV80",
    "OracleMeterV80",
    "OracleResponseV80",
    "SealedTeacherOracleV80",
    "compute_wire_bits_v80",
    "decode_o2_prob_grid_v80",
    "encode_o2_prob_grid_v80",
    "tiled_logsumexp_lm_head_v80",
]

ORACLE_CHANNELS_V80: tuple[str, ...] = ("O1", "O2", "O3", "O3+")


def _make_sealed_vault() -> tuple[
    Callable[[Callable[[Tensor], Tensor], CommonVocabMappingV80], int],
    Callable[[int, Tensor, float, bool, int, int, bool], dict[str, Tensor]],
    Callable[[int], None],
]:
    """Encapsulate teacher callables inside a private closure with zero public attribute exposure."""
    table: dict[int, tuple[Callable[[Tensor], Tensor], CommonVocabMappingV80]] = {}
    counter = [0]

    def register(fn: Callable[[Tensor], Tensor], vm: CommonVocabMappingV80) -> int:
        counter[0] += 1
        hid = counter[0]
        table[hid] = (fn, vm)
        return hid

    def unregister(hid: int) -> None:
        table.pop(hid, None)

    @torch.no_grad()
    def execute_step(
        hid: int,
        ctx_teacher: Tensor,
        temperature: float,
        greedy: bool,
        top_k: int,
        quant_bits: int,
        emit_topk: bool,
    ) -> dict[str, Tensor]:
        fn, vm = table[hid]
        logits_all = fn(ctx_teacher)
        exp_sh = (int(ctx_teacher.shape[0]), int(ctx_teacher.shape[1]), vm.teacher_vocab_size)
        if logits_all.ndim != 3 or tuple(int(d) for d in logits_all.shape) != exp_sh:
            raise ValueError(
                f"Teacher logits must have shape {exp_sh} (V_T={vm.teacher_vocab_size}), got {tuple(logits_all.shape)}"
            )
        if not is_fake(logits_all) and not bool(torch.isfinite(logits_all).all().item()):
            raise ValueError("Teacher returned non-finite logits; refusing to emit corrupted oracle output")
        step = logits_all[:, -1, :].detach().to(torch.float64)

        # Full-vocabulary distribution (validate post-temperature scaling BEFORE softmax/charging!)
        scaled = step / float(temperature)
        if not is_fake(scaled) and not bool(torch.isfinite(scaled).all().item()):
            raise ValueError("Temperature-scaled teacher logits overflowed to non-finite values")
        row_max = scaled.amax(dim=-1, keepdim=True)
        z_c = scaled - row_max
        log_z_c = torch.log(torch.exp(z_c.clamp_max(0.0)).sum(dim=-1, keepdim=True).clamp_min(1.0e-320))
        log_p_full = z_c - log_z_c
        p_full = torch.exp(log_p_full.clamp_max(0.0))

        if greedy:
            next_teacher_tok = scaled.argmax(dim=-1, keepdim=True).to(torch.int64)
        else:
            next_teacher_tok = torch.multinomial(p_full.clamp_min(0.0), num_samples=1).to(torch.int64)
        next_common_tok = vm.map_teacher_ids_to_common(next_teacher_tok)

        out: dict[str, Tensor] = {
            "next_teacher_tok": next_teacher_tok,
            "next_common_tok": next_common_tok,
        }
        if emit_topk:
            v_sh = vm.shared_vocab_size
            k_eff = min(top_k, v_sh)
            # Rank directly on finite scaled logits (not exp probs) so underflowing probabilities keep exact order!
            _, top_ids = torch.topk(scaled[:, :v_sh], k=k_eff, dim=-1, largest=True, sorted=True)
            top_p_exact = p_full[:, :v_sh].gather(-1, top_ids)
            q_ints, tail_int = encode_o2_prob_grid_v80(top_p_exact, quant_bits=quant_bits)
            top_lp_q, tail_q = decode_o2_prob_grid_v80(q_ints, tail_int, quant_bits=quant_bits)
            out["topk_ids"] = top_ids.to(torch.int64)
            out["topk_q_ints"] = q_ints
            out["tail_q_int"] = tail_int
            out["topk_logp_q"] = top_lp_q
            out["tail_mass"] = tail_q
        return out

    return register, execute_step, unregister


_VAULT_REGISTER, _VAULT_EXEC, _VAULT_UNREGISTER = _make_sealed_vault()


class BudgetExceededError(RuntimeError):
    """Raised fail-closed when a query would exceed the matched oracle call/token/bit budget."""


@dataclass(frozen=True)
class OracleBudgetV80:
    """Matched budget caps enforcing fair O1 vs O2 vs O3 vs O3+ comparisons."""

    max_calls: int | None = None
    max_output_tokens: int | None = None
    max_wire_bits: int | None = None

    def __post_init__(self) -> None:
        for name, val in (
            ("max_calls", self.max_calls),
            ("max_output_tokens", self.max_output_tokens),
            ("max_wire_bits", self.max_wire_bits),
        ):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val <= 0):
                raise ValueError(f"{name} must be None or a positive int, got {val!r}")


@dataclass(frozen=True)
class OracleResponseV80:
    """Strictly channel-filtered observable response (never contains weights, activations, or full logits)."""

    channel: str
    generated_ids: Tensor
    topk_common_ids: Tensor | None
    topk_logp_q: Tensor | None
    tail_mass: Tensor | None
    prompt_hash: str
    output_tokens: int
    rationale_tokens: int
    wire_bits: int
    query_kind: str
    from_cache: bool = False


@torch.no_grad()
def encode_o2_prob_grid_v80(top_probs: Tensor, *, quant_bits: int) -> tuple[Tensor, Tensor]:
    """Bijectively quantize ``top_probs [B, K]`` onto integer grid ``{0..2^b - 1}`` with ``sum <= 2^b - 1``."""
    if isinstance(quant_bits, bool) or not isinstance(quant_bits, int) or quant_bits < 2 or quant_bits > 16:
        raise ValueError(f"quant_bits must lie in [2, 16], got {quant_bits!r}")
    if top_probs.ndim != 2 or int(top_probs.shape[1]) == 0:
        raise ValueError(f"top_probs must be 2D [B, K >= 1], got {tuple(top_probs.shape)}")
    levels = (1 << quant_bits) - 1
    p_raw = top_probs.to(torch.float64)
    if not is_fake(p_raw):
        p_ok = (
            torch.isfinite(p_raw).all()
            & (p_raw >= 0.0).all()
            & (p_raw <= 1.0).all()
            & (p_raw.sum(dim=-1) <= 1.0 + 1.0e-6).all()
        )
        if not bool(p_ok.item()):
            raise ValueError("top_probs must be finite probabilities in [0, 1] with row sum <= 1")
    p = p_raw.clamp(0.0, 1.0)
    scaled = p * float(levels)
    # Nearest-integer rounding guarantees 100% exact bijective round-trip across ALL 2..16 bit grids!
    q_ints = torch.round(scaled).to(torch.int64).clamp(0, levels)
    k_cols = int(q_ints.shape[-1])
    # Pure-device Hamilton adjustment: if off-grid rounding caused sum > levels, decrement largest positive remainders.
    for _ in range(k_cols):
        over = q_ints.sum(dim=-1) > levels
        err = torch.where(q_ints > 0, q_ints.to(torch.float64) - scaled, torch.full_like(scaled, -float("inf")))
        pick = err.argmax(dim=-1, keepdim=True)
        delta = torch.where(over.unsqueeze(-1), torch.full_like(pick, -1), torch.zeros_like(pick))
        q_ints = q_ints.scatter_add(1, pick, delta)
    tail_int = (levels - q_ints.sum(dim=-1)).clamp(0, levels)
    return q_ints, tail_int


@torch.no_grad()
def decode_o2_prob_grid_v80(q_ints: Tensor, tail_int: Tensor, *, quant_bits: int) -> tuple[Tensor, Tensor]:
    """Exact inverse of ``encode_o2_prob_grid_v80`` yielding on-grid ``(topk_logp_q, tail_mass)``."""
    if isinstance(quant_bits, bool) or not isinstance(quant_bits, int) or quant_bits < 2 or quant_bits > 16:
        raise ValueError(f"quant_bits must lie in [2, 16], got {quant_bits!r}")
    if (
        q_ints.ndim != 2
        or tail_int.ndim != 1
        or int(q_ints.shape[0]) != int(tail_int.shape[0])
        or int(q_ints.shape[1]) == 0
    ):
        raise ValueError("q_ints must be [B, K >= 1] and tail_int must be [B]")
    levels_i = (1 << quant_bits) - 1
    levels = float(levels_i)
    q64, t64 = q_ints.to(torch.float64), tail_int.to(torch.float64)
    if not is_fake(q64) and not is_fake(t64):
        grid_ok = (
            (q64 >= 0.0).all()
            & (t64 >= 0.0).all()
            & (q64 == torch.floor(q64)).all()
            & (t64 == torch.floor(t64)).all()
            & (q64.sum(dim=-1) + t64 == levels).all()
        )
        if not bool(grid_ok.item()):
            raise ValueError(f"q_ints and tail_int must be integer counts in [0, {levels_i}] summing to {levels_i}")
    p_q = q64 / levels
    tail_q = t64 / levels
    # Preserve exact -inf for zero quantized probability (never fake-floor to finite!).
    logp_q = torch.where(p_q > 0.0, torch.log(p_q.clamp_min(1.0e-320)), torch.full_like(p_q, -float("inf")))
    return logp_q, tail_q


def compute_wire_bits_v80(
    *,
    channel: str,
    vocab_size: int,
    output_tokens: int,
    top_k: int = 0,
    quant_bits: int = 8,
    include_tail_mass: bool = True,
) -> int:
    """Exact protocol wire-bit cost matching ``encode_o2_prob_grid_v80``."""
    if channel not in ORACLE_CHANNELS_V80:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {ORACLE_CHANNELS_V80}")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 2:
        raise ValueError(f"vocab_size must be int >= 2, got {vocab_size!r}")
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or output_tokens < 0:
        raise ValueError(f"output_tokens must be int >= 0, got {output_tokens!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be int >= 0, got {top_k!r}")
    if isinstance(quant_bits, bool) or not isinstance(quant_bits, int) or quant_bits < 1:
        raise ValueError(f"quant_bits must be int >= 1, got {quant_bits!r}")

    # Common-event IDs span [0, shared_vocab_size] (inclusive of OTHER sentinel).
    id_bits = math.ceil(math.log2(vocab_size + 1))
    if channel in ("O1", "O3"):
        return output_tokens * id_bits
    if top_k < 1:
        raise ValueError(f"Channel {channel} requires top_k >= 1, got {top_k}")
    per_tok = id_bits + top_k * (id_bits + quant_bits) + (quant_bits if include_tail_mass else 0)
    return output_tokens * per_tok


class OracleMeterV80:
    """Auditable per-request oracle accounting meter with atomic pre-reservation (`#2071 §6.3`)."""

    def __init__(self, channel: str, budget: OracleBudgetV80 | None = None) -> None:
        if channel not in ORACLE_CHANNELS_V80:
            raise ValueError(f"Unsupported channel {channel!r}")
        self.channel = channel
        self.budget = budget if budget is not None else OracleBudgetV80()
        self.calls: int = 0
        self.prompt_tokens: int = 0
        self.output_tokens: int = 0
        self.rationale_tokens: int = 0
        self.wire_bits: int = 0
        self.fcd_discovery_calls: int = 0
        self.counterfactual_calls: int = 0
        self.cache_hits: int = 0
        self._lock = threading.Lock()
        self._reserved_calls: int = 0
        self._reserved_output_tokens: int = 0
        self._reserved_wire_bits: int = 0

    def _check_budget_unlocked(self, *, calls: int, output_tokens: int, wire_bits: int) -> None:
        for name, val in (("calls", calls), ("output_tokens", output_tokens), ("wire_bits", wire_bits)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be int >= 0, got {val!r}")
        tot_c = self.calls + self._reserved_calls + calls
        if self.budget.max_calls is not None and tot_c > self.budget.max_calls:
            raise BudgetExceededError(f"Oracle call budget exceeded: {tot_c} > {self.budget.max_calls}")
        tot_t = self.output_tokens + self._reserved_output_tokens + output_tokens
        if self.budget.max_output_tokens is not None and tot_t > self.budget.max_output_tokens:
            raise BudgetExceededError(f"Oracle output token budget exceeded: {tot_t} > {self.budget.max_output_tokens}")
        tot_w = self.wire_bits + self._reserved_wire_bits + wire_bits
        if self.budget.max_wire_bits is not None and tot_w > self.budget.max_wire_bits:
            raise BudgetExceededError(f"Oracle wire-bit budget exceeded: {tot_w} > {self.budget.max_wire_bits}")

    def check_budget_available(self, *, calls: int, output_tokens: int, wire_bits: int) -> None:
        """Fail-closed thread-safe check verifying a planned multi-call operation fits the remaining budget."""
        with self._lock:
            self._check_budget_unlocked(calls=calls, output_tokens=output_tokens, wire_bits=wire_bits)

    def _reserve_budget(self, *, calls: int, output_tokens: int, wire_bits: int) -> None:
        with self._lock:
            self._check_budget_unlocked(calls=calls, output_tokens=output_tokens, wire_bits=wire_bits)
            self._reserved_calls += calls
            self._reserved_output_tokens += output_tokens
            self._reserved_wire_bits += wire_bits

    def _release_reservation(self, *, calls: int, output_tokens: int, wire_bits: int) -> None:
        with self._lock:
            self._reserved_calls = max(0, self._reserved_calls - calls)
            self._reserved_output_tokens = max(0, self._reserved_output_tokens - output_tokens)
            self._reserved_wire_bits = max(0, self._reserved_wire_bits - wire_bits)

    def _charge(
        self,
        *,
        prompt_tokens: int,
        output_tokens: int,
        rationale_tokens: int,
        wire_bits: int,
        query_kind: str,
        release_reserved: bool = False,
    ) -> None:
        if rationale_tokens < 0 or rationale_tokens > output_tokens:
            raise ValueError(f"Invalid rationale_tokens={rationale_tokens} for output_tokens={output_tokens}")
        with self._lock:
            if release_reserved:
                self._reserved_calls = max(0, self._reserved_calls - 1)
                self._reserved_output_tokens = max(0, self._reserved_output_tokens - output_tokens)
                self._reserved_wire_bits = max(0, self._reserved_wire_bits - wire_bits)
            self._check_budget_unlocked(calls=1, output_tokens=output_tokens, wire_bits=wire_bits)
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.output_tokens += output_tokens
            self.rationale_tokens += rationale_tokens
            self.wire_bits += wire_bits
            if query_kind == "fcd_discovery":
                self.fcd_discovery_calls += 1
            elif query_kind == "counterfactual":
                self.counterfactual_calls += 1

    def _record_cache_hit(self) -> None:
        self.cache_hits += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "rationale_tokens": self.rationale_tokens,
            "wire_bits": self.wire_bits,
            "fcd_discovery_calls": self.fcd_discovery_calls,
            "counterfactual_calls": self.counterfactual_calls,
            "cache_hits": self.cache_hits,
        }


class SealedTeacherOracleV80:
    """Strictly sealed black-box teacher wrapper storing ONLY an opaque vault handle ID.

    No teacher module, callable, weights, activations, gradients, or raw-logit step method exist
    on this object. All inference passes through the private vault registry and is validated
    before charging the meter.
    """

    def __init__(
        self,
        teacher_logits_fn: Callable[[Tensor], Tensor],
        vocab_map: CommonVocabMappingV80,
        *,
        channel: str,
        top_k: int = 8,
        quant_bits: int = 8,
        temperature: float = 1.0,
        budget: OracleBudgetV80 | None = None,
        rationale_end_token_id: int | None = None,
    ) -> None:
        if not callable(teacher_logits_fn):
            raise ValueError("teacher_logits_fn must be callable")
        if channel not in ORACLE_CHANNELS_V80:
            raise ValueError(f"Unsupported channel {channel!r}; expected {ORACLE_CHANNELS_V80}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > vocab_map.shared_vocab_size:
            raise ValueError(f"top_k must lie in [1, {vocab_map.shared_vocab_size}], got {top_k!r}")
        if isinstance(quant_bits, bool) or not isinstance(quant_bits, int) or quant_bits < 2 or quant_bits > 16:
            raise ValueError(f"quant_bits must lie in [2, 16], got {quant_bits!r}")
        if isinstance(temperature, bool) or not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError(f"temperature must be finite > 0, got {temperature!r}")

        self._vault_handle: int = _VAULT_REGISTER(teacher_logits_fn, vocab_map)
        weakref.finalize(self, _VAULT_UNREGISTER, self._vault_handle)
        self._channel = channel
        self._vocab_map = vocab_map
        self._top_k = top_k
        self._quant_bits = quant_bits
        self._temperature = float(temperature)
        self._meter = OracleMeterV80(channel, budget=budget)
        self._rationale_end_token_id = rationale_end_token_id
        self._cache: dict[str, OracleResponseV80] = {}

    @property
    def channel(self) -> str:
        return self._channel

    @property
    def vocab_map(self) -> CommonVocabMappingV80:
        return self._vocab_map

    @property
    def top_k(self) -> int:
        return self._top_k

    @property
    def quant_bits(self) -> int:
        return self._quant_bits

    @property
    def meter(self) -> OracleMeterV80:
        return self._meter

    @torch.no_grad()
    def query(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int,
        forced_prefix: Tensor | None = None,
        include_rationale: bool = False,
        query_kind: str = "passive",
        greedy: bool = True,
        _use_existing_reservation: bool = False,
    ) -> OracleResponseV80:
        """Execute a strictly channel-enforced black-box teacher query (validated before charging)."""
        if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) == 0 or int(prompt_ids.shape[1]) == 0:
            raise ValueError(f"prompt_ids must be non-empty 2D [B, T], got {tuple(prompt_ids.shape)}")
        if prompt_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"prompt_ids must have int32/int64 dtype, got {prompt_ids.dtype}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be int >= 1, got {max_new_tokens!r}")
        if not isinstance(include_rationale, bool) or not isinstance(greedy, bool):
            raise ValueError("include_rationale and greedy must be strict bools")
        if query_kind not in ("passive", "active", "fcd_discovery", "counterfactual"):
            raise ValueError(f"Unsupported query_kind: {query_kind!r}")

        if forced_prefix is not None and self._channel in ("O1", "O2"):
            raise ValueError(f"Channel {self._channel} forbids adaptive forced_prefix queries (requires O3/O3+)")
        if include_rationale and self._channel in ("O1", "O2"):
            raise ValueError(f"Channel {self._channel} forbids rationale elicitation (requires O3/O3+)")
        if query_kind in ("fcd_discovery", "counterfactual") and self._channel in ("O1", "O2"):
            raise ValueError(f"Channel {self._channel} forbids {query_kind} queries (requires O3/O3+)")

        bsz = int(prompt_ids.shape[0])
        ctx = prompt_ids.to(torch.int64)
        if forced_prefix is not None:
            if forced_prefix.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"forced_prefix must have int32/int64 dtype, got {forced_prefix.dtype}")
            if forced_prefix.ndim != 2 or int(forced_prefix.shape[0]) != bsz:
                raise ValueError(f"forced_prefix must be [B={bsz}, P], got {tuple(forced_prefix.shape)}")
            ctx = torch.cat([ctx, forced_prefix.to(device=ctx.device, dtype=torch.int64)], dim=1)
        if not is_fake(ctx):
            lo, hi = int(ctx.amin().item()), int(ctx.amax().item())
            if lo < 0 or hi >= self._vocab_map.teacher_vocab_size:
                raise ValueError(
                    f"Oracle context token IDs out of [0, {self._vocab_map.teacher_vocab_size}): [{lo}, {hi}]"
                )

        if is_fake(ctx):
            p_hash = f"fake:{self._channel}:{bsz}:{int(ctx.shape[1])}:{max_new_tokens}:{greedy}"
            cache_key = ""
        else:
            raw_str = str(ctx.detach().to("cpu").tolist())
            hash_payload = (
                f"{self._channel}|{query_kind}|{max_new_tokens}|{greedy}|"
                f"{include_rationale}|{self._temperature}|{raw_str}"
            )
            p_hash = hashlib.sha256(hash_payload.encode()).hexdigest()
            cache_key = p_hash if greedy else ""

        if cache_key and cache_key in self._cache:
            cached = self._cache[cache_key]
            self._meter._record_cache_hit()
            return OracleResponseV80(
                channel=cached.channel,
                generated_ids=cached.generated_ids.to(ctx.device).clone(),
                topk_common_ids=None
                if cached.topk_common_ids is None
                else cached.topk_common_ids.to(ctx.device).clone(),
                topk_logp_q=None if cached.topk_logp_q is None else cached.topk_logp_q.to(ctx.device).clone(),
                tail_mass=None if cached.tail_mass is None else cached.tail_mass.to(ctx.device).clone(),
                prompt_hash=cached.prompt_hash,
                output_tokens=cached.output_tokens,
                rationale_tokens=cached.rationale_tokens,
                wire_bits=0,
                query_kind=query_kind,
                from_cache=True,
            )

        out_tokens_total = bsz * max_new_tokens
        emit_topk = self._channel in ("O2", "O3+")
        wire_bits = compute_wire_bits_v80(
            channel=self._channel,
            vocab_size=self._vocab_map.shared_vocab_size,
            output_tokens=out_tokens_total,
            top_k=self._top_k if emit_topk else 0,
            quant_bits=self._quant_bits,
            include_tail_mass=emit_topk,
        )
        # Atomically reserve budget BEFORE entering teacher callable (unless caller holds a multi-call reservation)!
        if not _use_existing_reservation:
            self._meter._reserve_budget(calls=1, output_tokens=out_tokens_total, wire_bits=wire_bits)
        charged = False
        try:
            gen_steps: list[Tensor] = []
            topk_ids_steps: list[Tensor] = []
            topk_lp_steps: list[Tensor] = []
            tail_steps: list[Tensor] = []
            cur = ctx
            for _ in range(max_new_tokens):
                step_out = _VAULT_EXEC(
                    self._vault_handle,
                    cur,
                    self._temperature,
                    greedy,
                    self._top_k,
                    self._quant_bits,
                    emit_topk,
                )
                gen_steps.append(step_out["next_common_tok"])
                if emit_topk:
                    topk_ids_steps.append(step_out["topk_ids"])
                    topk_lp_steps.append(step_out["topk_logp_q"])
                    tail_steps.append(step_out["tail_mass"])
                cur = torch.cat([cur, step_out["next_teacher_tok"]], dim=1)

            gen_ids = torch.cat(gen_steps, dim=1)
            # Count actual rationale tokens: up to explicit rationale_end_token_id if present, else 0 unless requested.
            if not include_rationale:
                rat_tokens = 0
            elif self._rationale_end_token_id is not None and not is_fake(gen_ids):
                rat_tokens = 0
                for row in gen_ids.detach().to("cpu").tolist():
                    if self._rationale_end_token_id in row:
                        rat_tokens += row.index(self._rationale_end_token_id) + 1
                    else:
                        rat_tokens += len(row)
            else:
                rat_tokens = out_tokens_total

            self._meter._charge(
                prompt_tokens=bsz * int(ctx.shape[1]),
                output_tokens=out_tokens_total,
                rationale_tokens=rat_tokens,
                wire_bits=wire_bits,
                query_kind=query_kind,
                release_reserved=True,
            )
            charged = True
        finally:
            if (not charged) and (not _use_existing_reservation):
                self._meter._release_reservation(calls=1, output_tokens=out_tokens_total, wire_bits=wire_bits)

        topk_ids_out = torch.stack(topk_ids_steps, dim=1) if emit_topk else None
        topk_lp_out = torch.stack(topk_lp_steps, dim=1) if emit_topk else None
        tail_out = torch.stack(tail_steps, dim=1) if emit_topk else None
        resp = OracleResponseV80(
            channel=self._channel,
            generated_ids=gen_ids,
            topk_common_ids=topk_ids_out,
            topk_logp_q=topk_lp_out,
            tail_mass=tail_out,
            prompt_hash=p_hash,
            output_tokens=out_tokens_total,
            rationale_tokens=rat_tokens,
            wire_bits=wire_bits,
            query_kind=query_kind,
            from_cache=False,
        )
        if cache_key:
            self._cache[cache_key] = OracleResponseV80(
                channel=self._channel,
                generated_ids=gen_ids.detach().clone(),
                topk_common_ids=None if topk_ids_out is None else topk_ids_out.detach().clone(),
                topk_logp_q=None if topk_lp_out is None else topk_lp_out.detach().clone(),
                tail_mass=None if tail_out is None else tail_out.detach().clone(),
                prompt_hash=p_hash,
                output_tokens=out_tokens_total,
                rationale_tokens=rat_tokens,
                wire_bits=wire_bits,
                query_kind=query_kind,
                from_cache=False,
            )
        return resp
