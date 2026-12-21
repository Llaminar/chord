# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Spec-derived resource ledger, exact integer roofline & constrained Pareto compiler (Module #47).

Pure-stdlib module (zero PyTorch/NumPy imports) bit-exact with Lean Module #47
(``Chord/DerivedLedgerAndExecutableHubV80.lean``, namespace ``Chord.V80.ExecutableHub``, ``DL01``–``DL12``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from chord_v80.hub.json_strict import validate_bool, validate_int, validate_mapping, validate_nonempty_str
from chord_v80.hub.spec import evaluate_pareto_hub_spec_v80

ConstraintProvenanceV80 = Literal[
    "PROVED", "MEASURED_HW", "SAMPLED_EVAL", "ANALYTICAL_ESTIMATE", "UNAVAILABLE"
]
VALID_PROVENANCE_TAGS: frozenset[str] = frozenset(
    {"PROVED", "MEASURED_HW", "SAMPLED_EVAL", "ANALYTICAL_ESTIMATE", "UNAVAILABLE"}
)
_RANK_TAG: dict[int, ConstraintProvenanceV80] = {
    0: "UNAVAILABLE", 1: "ANALYTICAL_ESTIMATE", 2: "SAMPLED_EVAL", 3: "MEASURED_HW", 4: "PROVED",
}
_TAG_RANK: dict[str, int] = {v: k for k, v in _RANK_TAG.items()}


def weakest_provenance_v80(*tags: ConstraintProvenanceV80) -> ConstraintProvenanceV80:
    """Return weakest tag in Module #47's 5-tier provenance lattice (``DL11``)."""
    if not tags:
        raise ValueError("weakest_provenance_v80 requires at least one tag")
    for t in tags:
        if t not in _TAG_RANK:
            raise ValueError(f"Invalid provenance tag {t!r}")
    return _RANK_TAG[min(_TAG_RANK[t] for t in tags)]


def _nat_log2(n: int) -> int:
    return 0 if n <= 1 else n.bit_length() - 1


def dyadic_sinks_v80(m: int) -> int:
    return min(4, max(0, m - 256))


def dyadic_pages_v80(m: int) -> int:
    return max(0, m - 260) // 16


def dyadic_depth_v80(m: int) -> int:
    return _nat_log2(m // 16) + 1


def dyadic_nodes_v80(depth_val: int, n_pages: int) -> int:
    total, n = 0, n_pages
    for _ in range(depth_val):
        older = max(0, n - 2) // 2
        total += n - 2 * older
        n = older
    return total


def dyadic_cost_v80(m: int) -> int:
    s, p, d = dyadic_sinks_v80(m), dyadic_pages_v80(m), dyadic_depth_v80(m)
    return s + 10 * dyadic_nodes_v80(d, p) + (m - (s + 16 * p))


def dyadic_work_v80(seq_len: int) -> int:
    if seq_len <= 0:
        return 0
    head_end = min(seq_len, 259)
    total = head_end * (head_end + 1) // 2
    if seq_len <= 259:
        return total
    full_pages, tail_rem = divmod(seq_len - 259, 16)
    for p in range(full_pages):
        total += 16 * (260 + 10 * dyadic_nodes_v80(dyadic_depth_v80(260 + 16 * p), p)) + 120
    if tail_rem > 0:
        total += (
            tail_rem * (260 + 10 * dyadic_nodes_v80(dyadic_depth_v80(260 + 16 * full_pages), full_pages))
            + tail_rem * (tail_rem - 1) // 2
        )
    return total


def dyadic_slots_v80(depth_val: int, n_pages: int) -> int:
    total, n = 0, n_pages
    for _ in range(depth_val):
        total += n
        n //= 2
    return total


def dyadic_closures_v80(depth_val: int, m: int) -> int:
    return dyadic_slots_v80(depth_val, dyadic_pages_v80(m + 1)) - dyadic_slots_v80(depth_val, dyadic_pages_v80(m))


def dyadic_charged_with_v80(build_charge: int, seq_len: int) -> int:
    return dyadic_work_v80(seq_len) + build_charge * dyadic_slots_v80(dyadic_depth_v80(seq_len), seq_len // 16)


def dense_causal_pairs_v80(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def ceil_ns_v80(work: int, rate_times_eff_pct: int) -> int:
    """Exact Lean Module #47 ``ceilNs x r = (10^11 * x + r - 1) / r`` (``DL03``)."""
    validate_int(work, "work", min_val=0)
    validate_int(rate_times_eff_pct, "rate_times_eff_pct", min_val=1)
    return (10**11 * work + rate_times_eff_pct - 1) // rate_times_eff_pct


@dataclass(frozen=True)
class PortV80:
    """Exact Lean ``V72.Port`` asynchronous external prefetch port parameters."""

    m: int = 1
    j: int = 1
    A: int = 1
    k: int = 1
    Q: int = 1
    tau: int = 1
    g: int = 1

    def __post_init__(self) -> None:
        for fn in ("m", "j", "A", "k", "Q", "tau", "g"):
            validate_int(getattr(self, fn), f"port.{fn}", min_val=1)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class ProvenancedValueV80:
    """Typed provenanced value matching Lean Module #47's 5-tier ``ConstraintProvenance``."""

    value: float | int | None
    provenance: ConstraintProvenanceV80
    source: str

    def __post_init__(self) -> None:
        if self.provenance not in VALID_PROVENANCE_TAGS:
            raise ValueError(f"Invalid provenance tag {self.provenance!r}")
        if self.value is None and self.provenance != "UNAVAILABLE":
            raise ValueError("value=None requires provenance='UNAVAILABLE'")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError(f"ProvenancedValueV80 value must be finite, got {self.value!r}")
        validate_nonempty_str(self.source, "source")

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "provenance": self.provenance, "source": self.source}


@dataclass(frozen=True)
class DeploymentPolicyV80:
    """Workload & deployment accounting policy bit-exact with Lean Module #47 ``DeploymentPolicy``."""

    weight_bytes: int = 2
    state_bytes_per_elem: int = 2
    kv_bytes_per_elem: int = 2
    batch_size: int = 1
    seq_len: int = 4096
    kv_dim_per_bank: int = 1024
    dyadic_node_groups: int = 10
    group_price: int = 24576
    build_charge: int = 24
    offload_external_tables: bool = True
    adam_master: bool = False
    enable_draft: bool = False
    mem_budget_bytes: int | None = None
    latency_ceiling_ns: int | None = None
    kl_ceiling: float | None = None

    def __post_init__(self) -> None:
        for fn in ("weight_bytes", "state_bytes_per_elem", "kv_bytes_per_elem", "batch_size", "seq_len", "group_price"):
            validate_int(getattr(self, fn), fn, min_val=1)
        validate_int(self.kv_dim_per_bank, "kv_dim_per_bank", min_val=2)
        if self.kv_dim_per_bank % 2 != 0:
            raise ValueError(f"kv_dim_per_bank must be even (K+V pairs), got {self.kv_dim_per_bank}")
        validate_int(self.dyadic_node_groups, "dyadic_node_groups", min_val=10, max_val=10)
        validate_int(self.build_charge, "build_charge", min_val=0)
        validate_bool(self.offload_external_tables, "offload_external_tables")
        validate_bool(self.adam_master, "adam_master")
        validate_bool(self.enable_draft, "enable_draft")
        if self.mem_budget_bytes is not None:
            validate_int(self.mem_budget_bytes, "mem_budget_bytes", min_val=1)
        if self.latency_ceiling_ns is not None:
            validate_int(self.latency_ceiling_ns, "latency_ceiling_ns", min_val=1)
        if self.kl_ceiling is not None and (isinstance(self.kl_ceiling, bool) or self.kl_ceiling < 0.0):
            raise ValueError(f"kl_ceiling must be non-negative float, got {self.kl_ceiling!r}")

    def request_key(self) -> tuple[Any, ...]:
        return (
            self.weight_bytes, self.state_bytes_per_elem, self.kv_bytes_per_elem, self.batch_size, self.seq_len,
            self.kv_dim_per_bank, self.dyadic_node_groups, self.group_price, self.build_charge,
            self.offload_external_tables, self.adam_master, self.enable_draft,
        )


@dataclass(frozen=True)
class HardwareProfileV80:
    """Integer hardware roofline profile bit-exact with Lean Module #47 ``HardwareProfile`` (``DL03``)."""

    name: str
    vram_bytes: int
    hbm_bytes_per_sec: int
    peak_flops_per_sec: int
    compute_eff_pct: int = 100
    bw_eff_pct: int = 100
    sm_count: int = 58
    io_port: PortV80 = PortV80()

    def __post_init__(self) -> None:
        validate_nonempty_str(self.name, "name")
        for fn in ("vram_bytes", "hbm_bytes_per_sec", "peak_flops_per_sec", "sm_count"):
            validate_int(getattr(self, fn), fn, min_val=1)
        for fn in ("compute_eff_pct", "bw_eff_pct"):
            validate_int(getattr(self, fn), fn, min_val=1, max_val=100)

    def request_key(self) -> tuple[Any, ...]:
        p = self.io_port
        return (
            self.name, self.vram_bytes, self.hbm_bytes_per_sec, self.peak_flops_per_sec, self.compute_eff_pct,
            self.bw_eff_pct, self.sm_count, (p.m, p.j, p.A, p.k, p.Q, p.tau, p.g),
        )


NVIDIA_L4_PROFILE_V80 = HardwareProfileV80(
    name="NVIDIA L4 (sm_89, dense BF16 TC)", vram_bytes=24 * 1024 * 1024 * 1024,
    hbm_bytes_per_sec=300_000_000_000, peak_flops_per_sec=121_000_000_000_000,
    compute_eff_pct=100, bw_eff_pct=100, sm_count=58, io_port=PortV80(1, 1, 1, 1, 1, 1, 1),
)


@dataclass(frozen=True)
class DerivedResourceLedgerV80:
    """Bit-exact Lean Module #47 derived resource ledger (``DL01``–``DL08``)."""

    spec_name: str
    ready: bool
    tied: bool
    o6: bool
    n_delta: int
    n_full_attn: int
    n_dyadic_attn: int
    n_feature: int
    lexicon_params: int
    projections_params: int
    backbone_params: int
    backbone_active_params: int
    table_params: int
    trainable_params: int
    external_table_bytes: int
    resident_table_bytes: int
    pinned_ram_bytes: int
    resident_weight_bytes: int
    active_weight_bytes: int
    optimizer_state_bytes: int
    recurrent_state_bytes: int
    kv_cache_bytes: int
    decode_kv_read_bytes: int
    decode_traffic_bytes: int
    tile_bytes: int
    prefill_ops: int
    decode_ops: int
    inference_mem_bytes: int
    train_mem_bytes: int
    roofline_ns: int
    roofline_decode_s: float
    decode_bound: str
    meter: dict[str, Any]
    request_key: tuple[Any, ...] | list[Any] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_req_key(val: Any) -> Any:
    return tuple(_normalize_req_key(x) for x in val) if isinstance(val, (list, tuple)) else val


def is_policy_aligned_v80(spec: Mapping[str, Any], policy: DeploymentPolicyV80) -> bool:
    """Exact Lean #47 ``Aligned p H`` (``2*d``, ``4*d+4 <= groupPrice``, ``max(16, 2*g) <= buildCharge``)."""
    s = validate_mapping(spec, "spec", non_empty=True)
    d_model, ops = int(s["d"]), list(s["ops"])
    nt = sum(1 for op in ops if op["kind"] == "readKV")
    tree_reads = nt - sum(1 for op in ops if op["kind"] == "readKV" and str(op["path"]) == "full")
    return (
        policy.kv_dim_per_bank == 2 * d_model
        and (nt == 0 or policy.group_price >= 4 * d_model + 4)
        and (tree_reads == 0 or policy.build_charge >= max(16, 2 * policy.dyadic_node_groups))
    )


def derive_resource_ledger_v80(
    spec: Mapping[str, Any], policy: DeploymentPolicyV80 | None = None,
    hw: HardwareProfileV80 = NVIDIA_L4_PROFILE_V80, *, spec_name: str = "hub_spec",
) -> DerivedResourceLedgerV80:
    """Derive exact Lean Module #47 resource ledger & ``deriveMeter`` from ``HubSpec`` (``DL01``–``DL08``)."""
    pol = DeploymentPolicyV80() if policy is None else policy
    s = validate_mapping(spec, "spec", non_empty=True)
    if "ablation" in s:
        raise ValueError("Materialize the ablation into a concrete HubSpec before ledger derivation")
    eval_spec = evaluate_pareto_hub_spec_v80(s)
    if not bool(eval_spec["ready"]):
        raise ValueError(f"HubSpec {spec_name!r} failed structural readiness (ready=False)")

    d_model, vocab, head = int(s["d"]), int(s["vocab"]), int(s["head"])
    tails, banks, chunk = list(s["tails"]), int(s["banks"]), int(s["chunk"])
    rails, draft = int(s["rails"]), int(s["draft"])
    tied, o6 = bool(s["tied"]), bool(s["o6"])
    ops, tables, nt = list(s["ops"]), list(s["tables"]), int(eval_spec["nt"])
    w_b, m_bsz, t_len = pol.weight_bytes, pol.batch_size, pol.seq_len

    # DL01 shared-basis single-copy lexicon parameters: head*d + d*r_0 + sum(n_k * r_k)
    r0 = int(tails[0][1]) if tails else 0
    lexicon_params = head * d_model + d_model * r0 + sum(int(cnt) * int(rk) for cnt, rk in tails)

    # DL01 core/projection/active params (batched MoE union), Delta scalars & feature aux ops
    proj_base, core_params, ff_active, delta_scalar_params, feature_aux_ops = 0, 0, 0, 0, 0
    n_delta, n_full_attn, n_feature = 0, 0, 0
    for op in ops:
        kind = op["kind"]
        if kind == "delta":
            n_delta += 1
            h_n, p_r = int(op["heads"]), int(op["p"])
            d_proj = h_n * d_model * ((p_r + 1) * (int(op["dk"]) + int(op["dv"])))
            proj_base += d_proj
            core_params += d_proj
            delta_scalar_params += h_n * (p_r + 1)
        elif kind == "readKV":
            if str(op["path"]) == "full":
                n_full_attn += 1
        elif kind == "feature":
            n_feature += 1
            lat, exp, wid = int(op["latent"]), int(op["experts"]), int(op["width"])
            live, sh = int(op["live"]), int(op["shared"])
            lat_proj = 0 if lat == d_model else 2 * d_model * lat
            proj_base += lat_proj
            router = 0 if exp == 1 else d_model * exp
            unit = (2 if bool(op["square"]) else 3) * wid
            core_params += router + lat_proj + unit * (exp * lat + sh * d_model)
            ff_active += router + unit * (min(exp, m_bsz * live) * lat + sh * d_model)
            feature_aux_ops += 5 * (live + sh) * wid + 2 * live * lat + sh * d_model + (0 if exp == 1 else 4 * exp)
        else:
            raise ValueError(f"Unsupported HubSpec op kind: {kind!r}")

    kv_proj = (nt + banks) * d_model * pol.kv_dim_per_bank
    projections = proj_base + kv_proj
    table_proj_params = sum(d_model * int(tb["width"]) for tb in tables)
    bias_params, draft_params = vocab, draft * d_model * d_model
    rail_link_dim = rails * rails + 2 * rails
    rail_params = len(ops) * rail_link_dim if rails > 1 else 0
    rail_ops = 2 * len(ops) * d_model * rail_link_dim if rails > 1 else 0
    draft_active_params = (draft_params + draft * lexicon_params) if pol.enable_draft else 0
    draft_token_ops = (draft * (2 * (d_model * d_model + lexicon_params) + 5 * vocab)) if pol.enable_draft else 0
    res_tbl_reads = (
        0 if pol.offload_external_tables else sum(min(int(tb["rows"]), m_bsz) * int(tb["width"]) for tb in tables)
    )
    untied_embed_reads = 0 if tied else (min(vocab, m_bsz) * d_model if not tails else lexicon_params)
    input_lex_ops, softmax_ops = 2 * d_model * max((int(rk) for _, rk in tails), default=0), 4 * vocab

    n_dyadic_attn = nt - n_full_attn
    tree_banks = min(banks, n_dyadic_attn)
    shared_aux_params = rail_params + table_proj_params + delta_scalar_params + bias_params
    backbone_params = core_params + kv_proj + draft_params + shared_aux_params
    backbone_active_params = projections + ff_active + shared_aux_params + (draft_params if pol.enable_draft else 0)
    active_params = (
        lexicon_params + untied_embed_reads + projections + ff_active + shared_aux_params
        + res_tbl_reads + draft_active_params
    )
    trainable_params = backbone_params + (1 if tied else 2) * lexicon_params

    external_table_bytes = w_b * int(eval_spec["table_params"])
    resident_table_bytes = 0 if pol.offload_external_tables else external_table_bytes
    pinned_ram_bytes = (
        w_b * sum(int(tb["hot"]) * int(tb["width"]) for tb in tables) if pol.offload_external_tables else 0
    )
    resident_weight_bytes = trainable_params * w_b + resident_table_bytes
    active_weight_bytes = active_params * w_b
    optimizer_state_bytes = trainable_params * (4 if o6 else (12 if pol.adam_master else 8))
    recurrent_state_bytes = m_bsz * pol.state_bytes_per_elem * (int(eval_spec["state_bytes"]) // 4)
    row_bytes = m_bsz * pol.kv_dim_per_bank * pol.kv_bytes_per_elem
    node_bytes = row_bytes * pol.dyadic_node_groups
    dep = dyadic_depth_v80(t_len)
    slots = dyadic_slots_v80(dep, t_len // 16)
    closures, cost_t = dyadic_closures_v80(dep, t_len - 1), dyadic_cost_v80(t_len)
    kv_cache_bytes = row_bytes * banks * t_len + tree_banks * node_bytes * slots
    decode_kv_read_bytes = row_bytes * (
        n_full_attn * t_len + n_dyadic_attn * cost_t + tree_banks * max(16, 2 * pol.dyadic_node_groups) * closures
    )
    decode_traffic_bytes = (
        active_weight_bytes + decode_kv_read_bytes + row_bytes * banks
        + tree_banks * node_bytes * closures + 2 * recurrent_state_bytes
    )
    tile_bytes = 4 * m_bsz * chunk
    other_ops = (
        input_lex_ops + feature_aux_ops + 2 * projections + rail_ops + 2 * table_proj_params
        + delta_scalar_params + bias_params + softmax_ops + draft_token_ops
    )
    fixed_per_tok = int(eval_spec["fixed_ops"]) + other_ops
    prefill_attn = (
        n_full_attn * dense_causal_pairs_v80(t_len) + n_dyadic_attn * dyadic_charged_with_v80(pol.build_charge, t_len)
    )
    prefill_ops = m_bsz * (t_len * fixed_per_tok + pol.group_price * prefill_attn)
    decode_ops = m_bsz * (
        fixed_per_tok + pol.group_price * (n_full_attn * t_len + n_dyadic_attn * (cost_t + pol.build_charge * closures))
    )
    inference_mem_bytes = resident_weight_bytes + recurrent_state_bytes + kv_cache_bytes + tile_bytes
    train_mem_bytes = resident_weight_bytes + trainable_params * w_b + optimizer_state_bytes + tile_bytes
    compute_ns = ceil_ns_v80(decode_ops, hw.peak_flops_per_sec * hw.compute_eff_pct)
    bw_ns = ceil_ns_v80(decode_traffic_bytes, hw.hbm_bytes_per_sec * hw.bw_eff_pct)
    roofline_ns = max(compute_ns, bw_ns)
    decode_bound = "compute_bound" if compute_ns >= bw_ns else "memory_bound"
    meter = {
        "other": other_ops, "group": pol.group_price - 1, "build": pol.build_charge,
        "row": row_bytes, "node": node_bytes if tree_banks == banks else 0,
        "extra": tile_bytes + (0 if tree_banks == banks else tree_banks * slots * node_bytes),
        "weights": resident_weight_bytes, "params": trainable_params, "io": hw.io_port.to_dict(),
    }
    return DerivedResourceLedgerV80(
        spec_name, True, tied, o6, n_delta, n_full_attn, n_dyadic_attn, n_feature,
        lexicon_params, projections, backbone_params, backbone_active_params, int(eval_spec["table_params"]),
        trainable_params, external_table_bytes, resident_table_bytes, pinned_ram_bytes,
        resident_weight_bytes, active_weight_bytes, optimizer_state_bytes, recurrent_state_bytes,
        kv_cache_bytes, decode_kv_read_bytes, decode_traffic_bytes, tile_bytes, prefill_ops,
        decode_ops, inference_mem_bytes, train_mem_bytes, roofline_ns,
        float(roofline_ns) * 1e-9, decode_bound, meter, (pol.request_key(), hw.request_key()),
    )


@dataclass(frozen=True)
class ParetoCandidateV80:
    """One architecture candidate bound to Module #47's ``EvalRequest`` & ``ExecutionIdentity``."""

    name: str
    ledger: DerivedResourceLedgerV80
    kl: ProvenancedValueV80
    observed_latency_ns: int | None = None
    timing_source: str | None = None
    evidence_available: bool = True
    timing_attested: bool = False
    sample_count: int = 1
    execution_identity: str | None = None

    def __post_init__(self) -> None:
        validate_nonempty_str(self.name, "name")
        validate_int(self.sample_count, "sample_count", min_val=0)
        if self.observed_latency_ns is not None:
            validate_int(self.observed_latency_ns, "observed_latency_ns", min_val=0)
            validate_nonempty_str(self.timing_source or "", "timing_source")


def solve_constrained_pareto_v80(
    candidates: Sequence[ParetoCandidateV80], *, policy: DeploymentPolicyV80 | None = None,
    hw: HardwareProfileV80 = NVIDIA_L4_PROFILE_V80,
    prices: tuple[float, float, float, float, float] = (1.0, 1e-12, 1e-9, 1e-10, 1e-11),
    kl_ceiling: float | None = None, mem_budget_bytes: int | None = None, latency_ceiling_ns: int | None = None,
    enforce_hw_vram: bool = True, require_measured_latency: bool = False,
) -> dict[str, Any]:
    """Exact Module #47 Constrained Pareto Compiler (``DL09``–``DL12``, 5-tier provenance, request-bound)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if len(prices) != 5 or any(
        isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p <= 0.0 for p in prices
    ):
        raise ValueError(f"prices must be 5 strictly positive finite floats (PH36), got {prices!r}")

    pol = DeploymentPolicyV80() if policy is None else policy
    expected_req_key = (pol.request_key(), hw.request_key())
    eff_kl_ceil = pol.kl_ceiling if kl_ceiling is None else kl_ceiling
    raw_mem_ceil = pol.mem_budget_bytes if mem_budget_bytes is None else mem_budget_bytes
    eff_mem_ceil: int | None = (
        (hw.vram_bytes if raw_mem_ceil is None else min(raw_mem_ceil, hw.vram_bytes))
        if enforce_hw_vram else raw_mem_ceil
    )
    eff_lat_ceil = pol.latency_ceiling_ns if latency_ceiling_ns is None else latency_ceiling_ns

    def _has_quality(c: ParetoCandidateV80) -> bool:
        return bool(
            c.evidence_available and c.sample_count > 0 and c.kl.value is not None and c.kl.provenance != "UNAVAILABLE"
        )

    def _obj5(c: ParetoCandidateV80) -> tuple[float, float, float, float, float]:
        ld = c.ledger
        if c.kl.value is None:
            raise RuntimeError(f"Unavailable KL value for candidate {c.name!r}")
        return (
            float(c.kl.value), float(ld.prefill_ops), float(ld.decode_ops),
            float(ld.inference_mem_bytes), float(ld.train_mem_bytes),
        )

    def _scalar_cost(c: ParetoCandidateV80) -> float:
        ov = _obj5(c)
        return sum(prices[i] * ov[i] for i in range(5))

    evaluated: list[dict[str, Any]] = []
    feasible: list[ParetoCandidateV80] = []
    comparable: list[ParetoCandidateV80] = []
    lat_tags: dict[str, ConstraintProvenanceV80] = {}
    for c in candidates:
        ld = c.ledger
        req_match = bool(ld.request_key) and (_normalize_req_key(ld.request_key) == expected_req_key)
        id_match = (c.execution_identity == c.name) if c.observed_latency_ns is not None else (
            c.execution_identity is None or c.execution_identity == c.name
        )
        qual_ok = _has_quality(c)
        if c.observed_latency_ns is not None:
            phys_ok, eff_lat_ns = c.observed_latency_ns >= ld.roofline_ns, max(ld.roofline_ns, c.observed_latency_ns)
            measured_cert_ok = bool(phys_ok and c.timing_attested and id_match)
            lat_tag: ConstraintProvenanceV80 = "MEASURED_HW" if measured_cert_ok else "UNAVAILABLE"
            lat_src = (
                f"attested_measured({c.timing_source})" if measured_cert_ok
                else f"unattested_or_inconsistent({c.timing_source})"
            )
            lat_measured_ok = bool(phys_ok and (measured_cert_ok if require_measured_latency else True))
        else:
            phys_ok, eff_lat_ns = True, ld.roofline_ns
            lat_tag, lat_src = "ANALYTICAL_ESTIMATE", f"analytical_roofline_ns({hw.name})"
            lat_measured_ok = not require_measured_latency
        mem_tag: ConstraintProvenanceV80 = "PROVED" if req_match else "UNAVAILABLE"
        kl_ok = qual_ok and (True if eff_kl_ceil is None else (float(c.kl.value) <= eff_kl_ceil))  # type: ignore[arg-type]
        mem_ok = req_match and (True if eff_mem_ceil is None else (ld.inference_mem_bytes <= eff_mem_ceil))
        lat_ok = req_match and lat_measured_ok and (True if eff_lat_ceil is None else (eff_lat_ns <= eff_lat_ceil))
        is_feas = bool(ld.ready and req_match and id_match and kl_ok and mem_ok and lat_ok)
        weak = weakest_provenance_v80(c.kl.provenance if qual_ok else "UNAVAILABLE", mem_tag, lat_tag)
        lat_tags[c.name] = lat_tag
        if qual_ok and ld.ready and req_match and id_match:
            comparable.append(c)
        if is_feas:
            feasible.append(c)
        evaluated.append({
            "name": c.name, "ready": ld.ready, "request_matched": req_match, "identity_matched": id_match,
            "physically_consistent_latency": phys_ok, "evidence_available": qual_ok, "feasible": is_feas,
            "weakest_provenance": weak, "objective_5d": list(_obj5(c)) if qual_ok else None,
            "scalarized_price_cost": _scalar_cost(c) if qual_ok else None,
            "constraints": {
                "kl_le_eps": {"satisfied": kl_ok, "ceiling": eff_kl_ceil, **c.kl.to_dict()},
                "mem_le_budget": {
                    "satisfied": mem_ok, "ceiling": eff_mem_ceil, "value": ld.inference_mem_bytes,
                    "provenance": mem_tag, "source": "derived_ledger.inference_mem_bytes(Chord.V80.ExecutableHub)",
                },
                "latency_le_tau_ns": {
                    "satisfied": lat_ok, "ceiling": eff_lat_ceil, "value": eff_lat_ns,
                    "physically_consistent": phys_ok, "provisional_roofline_only": c.observed_latency_ns is None,
                    "provenance": lat_tag, "source": lat_src,
                },
            },
            "ledger": ld.to_dict(),
        })

    def _pareto_names(pool: Sequence[ParetoCandidateV80]) -> list[str]:
        vecs = [_obj5(x) for x in pool]
        return [
            ci.name for i, ci in enumerate(pool) if not any(
                i != j and all(vj[k] <= vecs[i][k] for k in range(5)) and any(vj[k] < vecs[i][k] for k in range(5))
                for j, vj in enumerate(vecs)
            )
        ]

    front_all, front_feas = _pareto_names(comparable), _pareto_names(feasible)
    selected: ParetoCandidateV80 | None = None
    sel_weak: ConstraintProvenanceV80 | None = None
    if feasible:
        front_set = set(front_feas)
        selected = min(
            (c for c in feasible if c.name in front_set),
            key=lambda c: (_scalar_cost(c), float(c.kl.value or 0.0), c.name),
        )
        sel_weak = weakest_provenance_v80(selected.kl.provenance, "PROVED", lat_tags[selected.name])
    return {
        "constraints": {
            "kl_ceiling": eff_kl_ceil, "mem_budget_bytes": eff_mem_ceil, "hw_vram_bytes": hw.vram_bytes,
            "latency_ceiling_ns": eff_lat_ceil, "enforce_hw_vram": enforce_hw_vram,
            "require_measured_latency": require_measured_latency,
        },
        "prices_5d": list(prices), "feasible_count": len(feasible), "comparable_count": len(comparable),
        "total_candidates": len(candidates), "selected_name": None if selected is None else selected.name,
        "selected_weakest_provenance": sel_weak,
        "selected_scalarized_cost": None if selected is None else _scalar_cost(selected),
        "pareto_frontier_all": front_all, "pareto_frontier_feasible": front_feas, "candidates": evaluated,
    }


__all__ = [
    "ConstraintProvenanceV80", "DeploymentPolicyV80", "DerivedResourceLedgerV80",
    "HardwareProfileV80", "NVIDIA_L4_PROFILE_V80", "ParetoCandidateV80", "PortV80",
    "ProvenancedValueV80", "VALID_PROVENANCE_TAGS", "ceil_ns_v80", "dense_causal_pairs_v80",
    "derive_resource_ledger_v80", "dyadic_charged_with_v80", "dyadic_closures_v80",
    "dyadic_cost_v80", "dyadic_depth_v80", "dyadic_nodes_v80", "dyadic_pages_v80",
    "dyadic_sinks_v80", "dyadic_slots_v80", "dyadic_work_v80", "is_policy_aligned_v80",
    "solve_constrained_pareto_v80", "weakest_provenance_v80",
]
