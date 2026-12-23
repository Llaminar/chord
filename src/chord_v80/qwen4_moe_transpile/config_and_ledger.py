# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Qwen4-35B-A3B -> 12B Option C config, Lean #60 exact ledgers, 33-shard classifier & Rule 6 schema."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

__all__ = (
    "HeadBudgetScheduleV80 LEAN_M60_THEOREM_REFS_V80 PLE_PRIME_OFFSETS_V80 Qwen4OptionCConfigV80 "
    "build_option_c_slot_schedule_v80 check_qwen4_admission_v80 classify_qwen4_tensor_name_v80 "
    "compute_qwen4_option_c_ledger_v80 summarize_qwen4_safetensors_index_v80 "
    "validate_head_budget_manifest_v80 verify_lean_m60_ledger_parity_v80 verify_qwen4_option_c_ledgers_v80"
).split()

PLE_PRIME_OFFSETS_V80: tuple[int, ...] = (19, 79, 103, 121, 139, 141, 169, 189, 223, 229, 247, 253, 261, 271, 303, 339)

_M60_NS = "Chord.V80.Qwen4MoE35BTo12BTransport."
LEAN_M60_THEOREM_REFS_V80: tuple[str, ...] = tuple(
    f"{_M60_NS}{n}"
    for n in (
        "ledger admissionLedgers sieve primes twoToOne gdn gdnContract gdnUnroll ple "
        "merge mergeDeployedSupport coactivationVariance coactivationJensen coactivationBound "
        "routerMarginStable dual qsaBoxSound qsaPruneExact pairReady bridge"
    ).split()
)

_EXPECTED_M60_CORE_V80: dict[str, int] = json.loads(
    '{"ple_total_rows":160003584,"expert_params":3145728,"trunk_params":35016578176,'
    '"text_backbone_params":35037607040,"legacy_text_count":35020829859,"total_bf16_params":56823261808,'
    '"total_scalars":56823261843,"total_payload_bytes":113646523896,"active_text_params":3323430016,'
    '"option_c_slots":2896,"student_core_params":11988699008,"packed_student_bytes":13210120472,'
    '"resident_l4_32k_bytes":21452729720,"host_ple_bf16_bytes":40960917504,"host_ple_int8_bytes":20800465920,'
    '"host_arena_bf16_bytes":44853231616,"l4_construct_bytes":14142755480,"selective_main_params":156057600,'
    '"l4_heal_o6_bytes":19827290392,"l4_heal_o6_rollback_bytes":20763635992,"a100_infer_bytes":57478665592,'
    '"a100_heal_bytes":70154914072,"qsa_box_tree_bytes":11523072,"hot_ple_bf16_bytes":4294967296,'
    '"ple_directory_bytes":640014336}'
)

_HF_INT_FIELDS = (
    "hidden_size vocab_size full_attention_interval hc_count hc_lowrank linear_num_key_heads "
    "linear_num_value_heads linear_key_head_dim linear_value_head_dim linear_conv_kernel_dim "
    "num_attention_heads num_key_value_heads head_dim indexer_n_heads indexer_kv_heads "
    "indexer_head_dim indexer_compress_ratio indexer_budget num_experts_per_tok "
    "moe_intermediate_size shared_expert_intermediate_size ngram_size heads_per_ngram "
    "ngram_vocab_size_base split_ngram_parts ple_embed_dim ple_conv_kernel_size"
).split()
_HF_RENAMED_INT_FIELDS = (
    ("num_logical_experts", "num_experts"),
    ("ple_alignment", "make_ngram_vocab_size_divisible_by"),
)
_SHARD_RE = re.compile(r"-(\d+)-of-(\d+)\.safetensors$")
_PLE_PART_RE = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)(?:\.|$)")
_REQ_PLE_ADDR = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
_LEDGER_KEYS_V80 = (
    "ple_prime_vocabs ple_prime_offsets ple_total_rows ple_shard_rows expert_params gdn_layer_params "
    "qsa_layer_params hc_group_params shared_router_params ple_injection_params trunk_params text_backbone_params "
    "legacy_text_count total_bf16_params total_scalars total_payload_bytes active_text_params option_c_slots "
    "student_core_params packed_student_bytes hist_version_bytes kv_32k_bytes qsa_box_tree_bytes hot_ple_bf16_bytes "
    "ple_directory_bytes resident_l4_32k_bytes host_ple_bf16_bytes host_ple_int8_bytes host_arena_bf16_bytes "
    "l4_construct_bytes selective_main_params l4_heal_o6_bytes l4_heal_o6_rollback_bytes a100_infer_bytes "
    "a100_heal_bytes l4_resident_admitted_22gb l4_construct_admitted_22gb l4_heal_o6_admitted_22gb "
    "l4_heal_rollback_admitted_22gb host_ple_admitted_53gb student_within_12b_cap lean_theorems"
).split()
_MINI_SMOKE_JSON = (
    '{"hidden_size":32,"vocab_size":128,"num_hidden_layers":4,"hc_lowrank":16,"linear_num_key_heads":2,'
    '"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":8,"num_attention_heads":4,'
    '"num_key_value_heads":1,"head_dim":8,"indexer_head_dim":8,"indexer_budget":16,"qsa_box_leaf_size":4,'
    '"max_resident_context":64,"num_logical_experts":16,"num_experts_per_tok":4,"moe_intermediate_size":16,'
    '"shared_expert_intermediate_size":16,"option_c_large_slots":8,"option_c_small_slots":6,'
    '"option_c_num_small_layers":1,"mtp_physical_slots":6,"heads_per_ngram":2,"ngram_vocab_size_base":32,'
    '"ple_alignment":16,"split_ngram_parts":4,"ple_embed_dim":32,"hot_ple_rows":32,"vision_params":0,'
    '"i64_addressing_scalars":11,"workspace_bytes":1048576,"eos_token_id":127,"partial_rotary_factor":0.5,'
    '"rope_theta":10000.0}'
)
_ADMISSION_TABLE: dict[str, list[Any]] = json.loads(
    '{"infer":["resident_l4_32k_bytes",22000000000],"construct":["l4_construct_bytes",22000000000],'
    '"heal_o6":["l4_heal_o6_bytes",22000000000],"heal_o6_rollback":["l4_heal_o6_rollback_bytes",22000000000],'
    '"host_ple":["host_arena_bf16_bytes",53000000000],"a100_infer":["a100_infer_bytes",76000000000],'
    '"a100_heal":["a100_heal_bytes",76000000000]}'
)
_TENSOR_BUCKET_RULES: list[list[Any]] = json.loads(
    '[[["model.visual.",".visual."],"vision_excluded"],'
    '[[".ple.ple_embedding.ngram_embedding.shard_"],"ple_table_shard"],'
    '[["layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"],"ple_i64_addressing"],'
    '[[".ple."],"ple_injection_bf16"],[[".experts.gate_up_proj",".experts.down_proj"],"main_routed_experts_w8"],'
    '[[".linear_attn."],"gdn_untouched_bf16"],[[".self_attn.indexer."],"qsa_indexer_bf16"],'
    '[[".self_attn."],"qsa_proj_w8_or_norm"],[[".mlp.gate.",".mlp.shared_expert"],"moe_router_and_shared_bf16"],'
    '[["embed_tokens","lm_head"],"vocab_untied_w8"]]'
)


@dataclass(frozen=True)
class HeadBudgetScheduleV80:
    """Rule 6 (Lean Module #61) calibrated per-head adaptive attention budget schedule & provenance."""

    head_budget_schedule: Tensor  # int32[n_qsa_layers, n_heads]
    budget_policy: str
    decay_exponent_p: float
    total_budget: int
    min_head_budget: int
    optimal_proxy_error: float
    uniform_proxy_error: float
    strictly_beats_uniform: bool
    j_summary: dict[str, float]
    c_summary: dict[str, float]

    def __post_init__(self) -> None:
        if self.head_budget_schedule.ndim != 2 or self.head_budget_schedule.dtype != torch.int32:
            raise ValueError("head_budget_schedule must be 2D int32 [n_qsa_layers, n_heads]")
        if self.budget_policy not in ("lean_m61_sensitivity_optimal", "uniform_uncalibrated_fallback"):
            raise ValueError(f"Unknown Rule 6 budget_policy {self.budget_policy!r}")

    def layer_budgets(self, layer_idx: int) -> Tensor:
        return self.head_budget_schedule[layer_idx]

    def to_manifest_dict(self) -> dict[str, Any]:
        ks = (
            "budget_policy decay_exponent_p total_budget min_head_budget "
            "optimal_proxy_error uniform_proxy_error strictly_beats_uniform"
        ).split()
        out: dict[str, Any] = {k: getattr(self, k) for k in ks}
        out["head_budget_schedule"] = [
            [int(v) for v in r] for r in self.head_budget_schedule.detach().to("cpu").tolist()
        ]
        out["j_summary"], out["c_summary"] = dict(self.j_summary), dict(self.c_summary)
        return out


@dataclass(frozen=True)
class Qwen4OptionCConfigV80:
    """Exact Qwen4-35B-A3B -> 12B Option C architecture config (supports real 35B and miniature smoke replicas)."""

    hidden_size: int = 2048
    vocab_size: int = 248_320
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    num_mtp_layers: int = 1
    hc_count: int = 4
    hc_lowrank: int = 256
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048
    qsa_box_leaf_size: int = 16
    max_resident_context: int = 32_768
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    num_logical_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    option_c_large_slots: int = 72
    option_c_small_slots: int = 64
    option_c_num_small_layers: int = 6
    mtp_physical_slots: int = 64
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    ple_alignment: int = 512
    split_ngram_parts: int = 128
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 3
    ple_inject_layer: int = 1
    hot_ple_rows: int = 1 << 24
    eos_token_id: int | None = 248_044
    vision_params: int = 446_571_248
    i64_addressing_scalars: int = 35
    history_versions: int = 6
    workspace_bytes: int = 2 * (1 << 30)
    layer_types: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.vocab_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("hidden_size, vocab_size, and num_hidden_layers must be positive")
        if self.full_attention_interval <= 0:
            raise ValueError("full_attention_interval must be positive")
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads != 2 * self.linear_num_key_heads:
            raise ValueError(
                f"GDN requires 2:1 V:K, got V={self.linear_num_value_heads}, K={self.linear_num_key_heads}"
            )
        if self.output_gate_type not in ("sigmoid", "silu"):
            raise ValueError(f"output_gate_type must be 'sigmoid' or 'silu', got {self.output_gate_type!r}")
        if self.rope_theta <= 0.0 or not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError("rope_theta must be > 0 and partial_rotary_factor in (0, 1]")
        if not (0 < self.num_experts_per_tok <= self.num_logical_experts):
            raise ValueError("num_logical_experts must be >= num_experts_per_tok > 0")
        if not (self.num_experts_per_tok <= self.option_c_small_slots <= self.option_c_large_slots):
            raise ValueError("Physical expert slot counts must satisfy top_k <= small <= large")
        if not (0 <= self.option_c_num_small_layers <= self.num_hidden_layers):
            raise ValueError("option_c_num_small_layers must lie in [0, num_hidden_layers]")
        if self.hc_count <= 0 or self.hc_lowrank <= 0 or self.split_ngram_parts <= 0 or self.ple_alignment <= 0:
            raise ValueError("HC and PLE dimensions must be positive")
        if not self.layer_types:
            iv = self.full_attention_interval
            lt = tuple(
                "full_attention" if (i % iv == iv - 1) else "linear_attention" for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", lt)
        elif len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("len(layer_types) must equal num_hidden_layers")
        elif set(self.layer_types) - {"linear_attention", "full_attention", "indexed_attention"}:
            raise ValueError(f"Unsupported layer_types: {sorted(set(self.layer_types))}")

    @property
    def num_gdn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def num_qsa_main_layers(self) -> int:
        return sum(1 for t in self.layer_types if t in ("full_attention", "indexed_attention"))

    @property
    def num_qsa_total_layers(self) -> int:
        return self.num_qsa_main_layers + self.num_mtp_layers

    @property
    def num_ple_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        if self.ple_embed_dim % self.num_ple_heads != 0:
            raise ValueError("ple_embed_dim must be divisible by num_ple_heads")
        return self.ple_embed_dim // self.num_ple_heads

    @property
    def rotary_dim(self) -> int:
        return max(2, (int(self.head_dim * self.partial_rotary_factor) // 2) * 2)

    @classmethod
    def mini_smoke_v80(cls) -> Qwen4OptionCConfigV80:
        return cls(**json.loads(_MINI_SMOKE_JSON))

    @classmethod
    def from_hf_config_dict(cls, raw: dict[str, Any]) -> Qwen4OptionCConfigV80:
        """Construct config from a HF ``Qwen4Moe`` ``config.json`` or ``Qwen4MoeTextConfig.to_dict()``."""
        tc = raw.get("text_config", raw)
        if not isinstance(tc, dict):
            raise ValueError("text_config must be a JSON object")
        lt = tuple("full_attention" if str(x) == "indexed_attention" else str(x) for x in (tc.get("layer_types") or ()))
        n_layers = int(tc.get("num_hidden_layers", len(lt) or 40))
        mtp_cfg = tc.get("mtp") if isinstance(tc.get("mtp"), dict) else {}
        n_mtp_raw = tc.get("mtp_num_hidden_layers", tc.get("num_mtp_layers", mtp_cfg.get("num_hidden_layers", 1)))
        ple_ids = tc.get("ple_layer_ids", [2])
        rope_p = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), dict) else {}
        eos_raw = tc.get("eos_token_id", 248_044)
        eos_id = (
            int(eos_raw[0]) if isinstance(eos_raw, list) and eos_raw else (None if eos_raw is None else int(eos_raw))
        )
        defaults = cls()
        kw: dict[str, Any] = {f: int(getattr(defaults, f) if tc.get(f) is None else tc[f]) for f in _HF_INT_FIELDS}
        for dst, src in _HF_RENAMED_INT_FIELDS:
            kw[dst] = int(getattr(defaults, dst) if tc.get(src) is None else tc[src])
        n_exp, top_k = int(kw["num_logical_experts"]), int(kw["num_experts_per_tok"])
        kw["num_hidden_layers"] = n_layers
        kw["num_mtp_layers"] = 1 if n_mtp_raw is None else int(n_mtp_raw)
        kw["ple_inject_layer"] = max(0, int(ple_ids[0]) - 1 if isinstance(ple_ids, list) and ple_ids else 1)
        kw["layer_types"], kw["eos_token_id"] = lt, eos_id
        kw["output_gate_type"] = str(tc.get("output_gate_type") or "sigmoid")
        kw["rope_theta"] = float(rope_p.get("rope_theta", tc.get("rope_theta", defaults.rope_theta)))
        kw["partial_rotary_factor"] = float(
            rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", defaults.partial_rotary_factor))
        )
        kw["option_c_num_small_layers"] = min(defaults.option_c_num_small_layers, n_layers)
        for sf in ("option_c_large_slots", "option_c_small_slots", "mtp_physical_slots"):
            kw[sf] = max(top_k, min(getattr(defaults, sf), n_exp))
        return cls(**kw)

    @classmethod
    def from_hf_config_json(cls, path: str | Path) -> Qwen4OptionCConfigV80:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("HF config.json must decode to a JSON object")
        return cls.from_hf_config_dict(raw)


def _ple_prime_vocabs_v80(base: int, count: int) -> tuple[int, ...]:
    if base < 2 or count <= 0:
        raise ValueError(f"Expected base >= 2 and count > 0, got base={base}, count={count}")
    out, cand = [], base + (1 if base % 2 == 0 else 0)
    while len(out) < count:
        if cand == 2 or (cand % 2 == 1 and all(cand % d for d in range(3, math.isqrt(cand) + 1, 2))):
            out.append(cand)
        cand += 2 if cand > 2 else 1
    return tuple(out)


def build_option_c_slot_schedule_v80(
    cfg: Qwen4OptionCConfigV80, *, marginal_gains: list[float] | None = None
) -> dict[str, Any]:
    """Build the globally optimal Option C two-choice (`64`/`72`) physical expert schedule across 40 layers + MTP."""
    n_l, n_sm = cfg.num_hidden_layers, cfg.option_c_num_small_layers
    if marginal_gains is None:
        small_set = set(range(n_sm))
    elif len(marginal_gains) != n_l or any(not math.isfinite(float(g)) for g in marginal_gains):
        raise ValueError(f"marginal_gains must be {n_l} finite floats")
    else:
        small_set = set(sorted(range(n_l), key=lambda idx: (float(marginal_gains[idx]), idx))[:n_sm])
    main_slots = [cfg.option_c_small_slots if i in small_set else cfg.option_c_large_slots for i in range(n_l)]
    mtp_slots = [cfg.mtp_physical_slots] * cfg.num_mtp_layers
    return {
        "main_layer_slots": main_slots,
        "mtp_layer_slots": mtp_slots,
        "small_layer_indices": sorted(small_set),
        "total_main_slots": sum(main_slots),
        "total_mtp_slots": sum(mtp_slots),
        "total_slots": sum(main_slots) + sum(mtp_slots),
    }


def compute_qwen4_option_c_ledger_v80(cfg: Qwen4OptionCConfigV80 | None = None) -> dict[str, Any]:
    """Compute exact integer parameter, packed-weight, L4-32K/A100, and streaming/O6 ledgers (Lean Module #60)."""
    c = cfg or Qwen4OptionCConfigV80()
    d, hc_d, c_n = c.hidden_size, c.hc_count * c.hidden_size, c.hc_count
    ple_vocabs = _ple_prime_vocabs_v80(c.ngram_vocab_size_base, c.num_ple_heads)
    ple_total_rows = ((sum(ple_vocabs) + c.ple_alignment - 1) // c.ple_alignment) * c.ple_alignment
    if ple_total_rows % c.split_ngram_parts != 0:
        ple_total_rows = ((ple_total_rows + c.split_ngram_parts - 1) // c.split_ngram_parts) * c.split_ngram_parts
    ple_shard_rows, ple_head_d = ple_total_rows // c.split_ngram_parts, c.ple_head_dim
    ple_prime_vocabs, ple_prime_offsets = list(ple_vocabs), [v - c.ngram_vocab_size_base for v in ple_vocabs]

    hk, hv, dk, dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
    ne, fm, fs, nm = c.num_logical_experts, c.moe_intermediate_size, c.shared_expert_intermediate_size, c.num_mtp_layers
    ha, hkv, hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
    id_d, ic = c.indexer_head_dim, c.indexer_compress_ratio
    expert_params, sh_ex, emb = 3 * d * fm, 3 * d * fs, c.vocab_size * d
    qkv_gdn, val_gdn = 2 * hk * dk + hv * dv, hv * dv
    gdn_layer_params = d * (qkv_gdn + 2 * val_gdn + 2 * hv) + c.linear_conv_kernel_dim * qkv_gdn + 2 * hv + dv
    q_qsa, kv_qsa, idx_qsa = 2 * ha * hd, hkv * hd, (c.indexer_n_heads + c.indexer_kv_heads) * id_d
    qsa_layer_params = d * (q_qsa + 2 * kv_qsa + ha * hd + idx_qsa) + 2 * hd + 2 * id_d
    rd, shared_router_params = hc_d * (2 * c.hc_lowrank + 1), sh_ex + (ne + 1) * d
    hc_group_params = rd + c_n * hc_d
    ple_injection_params = c.ple_embed_dim * (hc_d + d) + (c.ple_conv_kernel_size + 3) * hc_d

    n_gdn, n_qsa, n_l = c.num_gdn_layers, c.num_qsa_main_layers, c.num_hidden_layers
    base = 2 * emb + n_gdn * gdn_layer_params + n_qsa * qsa_layer_params + 2 * n_l * hc_group_params + rd
    base += n_l * shared_router_params
    draft = nm * (qsa_layer_params + 2 * hc_group_params + rd + shared_router_params + 2 * d * d + 5 * d)
    trunk_params = base + n_l * ne * expert_params
    text_backbone_params = trunk_params + ple_injection_params
    legacy_text_count = text_backbone_params - hc_d * c.ple_embed_dim + c.i64_addressing_scalars
    total_bf16_params = text_backbone_params + ple_total_rows * ple_head_d + draft + nm * ne * expert_params
    total_bf16_params += c.vision_params
    total_scalars = total_bf16_params + c.i64_addressing_scalars
    total_payload_bytes = 2 * total_bf16_params + 8 * c.i64_addressing_scalars
    option_c_slots = int(build_option_c_slot_schedule_v80(c)["total_slots"])
    student_fixed = base + ple_injection_params + draft
    student_core_params = student_fixed + option_c_slots * expert_params
    active_text_params = base + ple_injection_params - emb + 2 * d + n_l * c.num_experts_per_tok * expert_params
    n_hc_mix, n_qsa_tot = 2 * n_l + 1 + nm * 3, c.num_qsa_total_layers
    w8_non_exp = 2 * emb + n_hc_mix * hc_d * 2 * c.hc_lowrank + nm * 2 * d * d
    w8_non_exp += n_qsa_tot * (q_qsa + 2 * kv_qsa + ha * hd) * d
    w8_scales = 2 * c.vocab_size + n_hc_mix * (hc_d + c.hc_lowrank) + n_qsa_tot * (q_qsa + 2 * kv_qsa + d) + nm * 2 * d
    packed_student_bytes = 2 * student_fixed - w8_non_exp + 2 * w8_scales + 8 * c.i64_addressing_scalars
    packed_student_bytes += option_c_slots * (expert_params + 2 * (2 * fm + d)) + (n_l + nm) * ne

    ple_conv_hist = (c.ple_conv_kernel_size - 1) * c.ple_conv_dilation * hc_d * 2
    gdn_hist = hv * dk * dv * 4 + (c.linear_conv_kernel_dim - 1) * qkv_gdn * 2
    hist_version_bytes = n_gdn * gdn_hist + ple_conv_hist + n_qsa_tot * ic * (2 * id_d * 2) + 16
    kv_32k_bytes = n_qsa_tot * (2 * kv_qsa * 2 + (id_d * 2) // ic) * c.max_resident_context
    n_leaves = max(1, (c.max_resident_context // ic) // c.qsa_box_leaf_size)
    qsa_box_tree_bytes = n_qsa_tot * (2 * n_leaves - 1) * (2 * id_d) * 4
    hot_ple_bf16_bytes, ple_directory_bytes = c.hot_ple_rows * (ple_head_d * 2), ple_total_rows * 4
    res_common = kv_32k_bytes + c.history_versions * hist_version_bytes + qsa_box_tree_bytes + c.workspace_bytes
    resident_l4_32k_bytes = packed_student_bytes + hot_ple_bf16_bytes + ple_directory_bytes + res_common

    host_ple_bf16_bytes, host_ple_int8_bytes = ple_total_rows * (ple_head_d * 2), ple_total_rows * (ple_head_d + 2)
    gib, p_buf, f_buf = 1 << 30, 134_217_728, 2 * 4096 * d * 4
    host_arena_bf16_bytes = (4 * p_buf + 2 * f_buf + 3 * gib) + host_ple_bf16_bytes
    max_layer = 2 * (gdn_layer_params + 2 * hc_group_params + shared_router_params + ne * expert_params)
    max_layer += 2 * ple_injection_params + 8 * c.i64_addressing_scalars
    l4_construct_bytes = 4 * p_buf + 4 * f_buf + 96 * d * d + 10 * gib + max_layer
    l4_construct_bytes += c.option_c_large_slots * expert_params * 2
    sel_sub = n_l * ne * d + n_l * d + 2 * n_l * (hc_d * c_n) + n_l * sh_ex
    selective_main_params = sel_sub + n_l * 8 * 8 * (d + fm)
    l4_heal_o6_bytes = packed_student_bytes + 5 * gib + 8 * selective_main_params
    l4_heal_o6_rollback_bytes = packed_student_bytes + 5 * gib + 14 * selective_main_params
    a100_infer_bytes = packed_student_bytes + host_ple_bf16_bytes + res_common
    a100_train = sel_sub + n_l * 2 * expert_params + (draft + nm * c.mtp_physical_slots * expert_params)
    a100_heal_bytes = packed_student_bytes + host_ple_bf16_bytes + 10 * gib + 8 * a100_train

    l4_cap = 22_000_000_000
    l4_resident_admitted_22gb = resident_l4_32k_bytes <= l4_cap
    l4_construct_admitted_22gb = l4_construct_bytes <= l4_cap
    l4_heal_o6_admitted_22gb = l4_heal_o6_bytes <= l4_cap
    l4_heal_rollback_admitted_22gb = l4_heal_o6_rollback_bytes <= l4_cap
    host_ple_admitted_53gb = host_arena_bf16_bytes <= 53_000_000_000
    student_within_12b_cap = student_core_params <= 12_000_000_000
    lean_theorems = list(LEAN_M60_THEOREM_REFS_V80)
    loc = locals()
    return {k: loc[k] for k in _LEDGER_KEYS_V80}


def verify_lean_m60_ledger_parity_v80(cfg: Qwen4OptionCConfigV80 | None = None) -> dict[str, Any]:
    """Verify exact bit-for-bit integer parity against all 25 Lean Module #60 Part X constants."""
    ledger = compute_qwen4_option_c_ledger_v80(cfg)
    mm = {
        k: {"expected": e, "actual": int(ledger[k])} for k, e in _EXPECTED_M60_CORE_V80.items() if int(ledger[k]) != e
    }
    offsets_ok = tuple(ledger["ple_prime_offsets"]) == PLE_PRIME_OFFSETS_V80
    parity_exact, checked_keys = (not mm) and offsets_ok, len(_EXPECTED_M60_CORE_V80)
    return {
        "parity_exact": parity_exact,
        "checked_keys": checked_keys,
        "offsets_exact": offsets_ok,
        "mismatches": mm,
        "ledger": ledger,
    }


verify_qwen4_option_c_ledgers_v80 = verify_lean_m60_ledger_parity_v80


def check_qwen4_admission_v80(
    mode: str = "infer", cfg: Qwen4OptionCConfigV80 | None = None, *, dtype: torch.dtype | str = torch.bfloat16
) -> dict[str, Any]:
    """Check hardware admission against Lean #60 limits (pricing execution dtype elem_bytes for L4/Host/A100)."""
    if mode not in _ADMISSION_TABLE:
        raise ValueError(f"Unknown admission mode {mode!r}; expected one of {sorted(_ADMISSION_TABLE)}")
    dt_map = {"bfloat16": 2, "bf16": 2, "float16": 2, "fp16": 2, "float32": 4, "fp32": 4, "float64": 8, "fp64": 8}
    dt_key = str(dtype).replace("torch.", "").lower()
    if dt_key not in dt_map:
        raise ValueError(f"Unsupported execution dtype {dtype!r}")
    elem_b, ledger = dt_map[dt_key], compute_qwen4_option_c_ledger_v80(cfg)
    field_key, limit = _ADMISSION_TABLE[mode]
    req = int(ledger[field_key])
    if elem_b > 2:
        em = (elem_b - 2) // 2
        if mode == "host_ple":
            req += em * int(ledger["host_ple_bf16_bytes"])
        else:
            req += em * (int(ledger["packed_student_bytes"]) // 2 + int(ledger["hot_ple_bf16_bytes"]))
    admitted, headroom_bytes = req <= limit, limit - req
    student_core_params, within_12b_cap = int(ledger["student_core_params"]), bool(ledger["student_within_12b_cap"])
    out_adm = {k: v for k, v in (("mode", mode), ("dtype", dt_key), ("admitted", admitted), ("required_bytes", req))}
    out_adm.update(limit_bytes=limit, headroom_bytes=headroom_bytes, student_core_params=student_core_params)
    out_adm["within_12b_cap"] = within_12b_cap
    return out_adm


def classify_qwen4_tensor_name_v80(name: str) -> str:
    """Classify a HuggingFace ``Qwen4-35B-A3B`` safetensors weight key into its streaming/precision bucket."""
    if not isinstance(name, str) or not name:
        raise ValueError("Tensor name must be a non-empty string")
    if name.startswith("mtp.") or ".mtp." in name:
        is_exp = ".experts.gate_up_proj" in name or ".experts.down_proj" in name
        return "mtp_routed_experts_w8" if is_exp else "mtp_fixed_core"
    for tokens, bucket in _TENSOR_BUCKET_RULES:
        if any(tok in name for tok in tokens):
            return bucket
    return "hc_or_norm_core"


def summarize_qwen4_safetensors_index_v80(
    index_path: str | Path, *, require_complete: bool = True, expected_ple_shards: int | None = None
) -> dict[str, Any]:
    """Parse HF ``model.safetensors.index.json`` and fail-close on shard, PLE partition, or addressing gaps."""
    raw = json.loads(Path(index_path).read_text(encoding="utf-8"))
    weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Invalid safetensors index: missing non-empty weight_map")
    buckets: dict[str, int] = {}
    shard_counts: dict[str, int] = {}
    ple_parts: dict[str, set[int]] = {}
    declared_totals, present_ids, ple_addr_seen = set(), set(), set()
    for tensor_name, shard_file in weight_map.items():
        t_str, sf = str(tensor_name), str(shard_file)
        b = classify_qwen4_tensor_name_v80(t_str)
        buckets[b], shard_counts[sf] = buckets.get(b, 0) + 1, shard_counts.get(sf, 0) + 1
        if (m := _SHARD_RE.search(sf)) is not None:
            present_ids.add(int(m.group(1)))
            declared_totals.add(int(m.group(2)))
        if (pm := _PLE_PART_RE.search(t_str)) is not None:
            ple_parts.setdefault(t_str[: pm.start()], set()).add(int(pm.group(1)))
        ple_addr_seen.update(tok for tok in _REQ_PLE_ADDR if tok in t_str)
    missing: list[str] = []
    if declared_totals:
        if len(declared_totals) != 1:
            missing.append(f"inconsistent_shard_totals:{sorted(declared_totals)}")
        elif absent := sorted(set(range(1, next(iter(declared_totals)) + 1)) - present_ids):
            missing.append(f"missing_shards:{absent[:8]}")
    if buckets.get("ple_table_shard", 0) > 0 and len(ple_addr_seen) < 3:
        missing.append(f"missing_ple_addressing:{sorted(set(_REQ_PLE_ADDR) - ple_addr_seen)}")
    if expected_ple_shards is not None and expected_ple_shards > 0 and not ple_parts:
        missing.append(f"missing_ple_partitions:{list(range(min(expected_ple_shards, 8)))}")
    for part_ids in ple_parts.values():
        n_exp = expected_ple_shards if expected_ple_shards is not None else (max(part_ids) + 1)
        if absent_p := sorted(set(range(n_exp)) - part_ids):
            missing.append(f"missing_ple_partitions:{absent_p[:8]}")
        if extra_p := sorted(p for p in part_ids if p >= n_exp):
            missing.append(f"unexpected_ple_partitions:{extra_p[:8]}")
    if require_complete and missing:
        raise ValueError(f"Incomplete safetensors checkpoint index: {missing}")
    return dict(
        num_tensors=len(weight_map),
        num_shards=len(shard_counts),
        ple_partition_count=sum(len(s) for s in ple_parts.values()),
        is_complete=not missing,
        missing_requirements=missing,
        bucket_counts=dict(sorted(buckets.items())),
        shard_tensor_counts=dict(sorted(shard_counts.items())),
    )


def _check_budget_stat(manifest: dict[str, Any], key: str, actual: int, *, exact: bool, req: bool) -> None:
    if key in manifest or req:
        val = manifest.get(key)
        bad = (
            isinstance(val, bool)
            or not isinstance(val, int)
            or (val != actual if exact else (val <= 0 or actual < val))
        )
        if bad:
            raise ValueError(f"Rule 6 {key} ({val!r}) inconsistent with schedule ({actual})")


def validate_head_budget_manifest_v80(
    manifest: dict[str, Any], *, num_qsa_layers: int, num_heads: int, require_calibrated: bool = True
) -> dict[str, Any]:
    """Validate Rule 6 (Module #61) ``head_budget_schedule`` manifest + calibration provenance `(J, C, p)`."""
    policy, sched = str(manifest.get("budget_policy", "")), manifest.get("head_budget_schedule")
    if not isinstance(sched, list) or len(sched) != num_qsa_layers:
        raise ValueError(f"head_budget_schedule must have {num_qsa_layers} layer rows")
    flat_vals: list[int] = []
    for row in sched:
        if not isinstance(row, list) or len(row) != num_heads:
            raise ValueError(f"Each head_budget_schedule row must have {num_heads} head budgets")
        for val in row:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Head budget entries must be positive ints, got {val!r}")
            flat_vals.append(val)
    if policy not in ("lean_m61_sensitivity_optimal", "uniform_uncalibrated_fallback"):
        raise ValueError(f"Unknown Rule 6 budget_policy {policy!r}")
    calibrated = policy == "lean_m61_sensitivity_optimal"
    if require_calibrated and not calibrated:
        raise ValueError(
            f"Rule 6 production gate requires budget_policy='lean_m61_sensitivity_optimal', got {policy!r}"
        )
    if calibrated:

        def _fin(v: Any) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

        keys_cal = ("decay_exponent_p", "optimal_proxy_error", "uniform_proxy_error")
        p_val, opt_e, uni_e = (manifest.get(k) for k in keys_cal)
        for k, v in zip(keys_cal, (p_val, opt_e, uni_e), strict=True):
            if not _fin(v):
                raise ValueError(f"Rule 6 calibrated manifest requires finite numeric {k}")
        if float(p_val) <= 0.0 or float(opt_e) > float(uni_e) + 1.0e-12:
            raise ValueError("Rule 6 calibrated manifest requires decay_exponent_p > 0 and optimal <= uniform error")
        for s_name in ("j_summary", "c_summary"):
            obj = manifest.get(s_name)
            if not isinstance(obj, dict) or not all(_fin(obj.get(k)) for k in ("min", "max", "mean")):
                raise ValueError(f"Rule 6 calibrated manifest requires {s_name} with finite min/max/mean")
            if any(float(obj[k]) < 0.0 for k in ("min", "max", "mean")) or float(obj["max"]) <= 0.0:
                raise ValueError(f"Rule 6 {s_name} must contain finite nonnegative stats with max > 0")
    tot_b, min_b, max_b = sum(flat_vals), min(flat_vals), max(flat_vals)
    _check_budget_stat(manifest, "total_budget", tot_b, exact=True, req=calibrated)
    _check_budget_stat(manifest, "min_head_budget", min_b, exact=False, req=calibrated)
    _check_budget_stat(manifest, "max_head_budget", max_b, exact=True, req=False)
    out_m = {"valid": True, "budget_policy": policy, "production_certified": calibrated}
    out_m.update(total_budget=tot_b, min_head_budget=min_b, max_head_budget=max_b)
    return out_m
