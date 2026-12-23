# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 0 — Lean-certified spec loader, Aligned Module #47 ledgers, and Module #51 certification gates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.hub.derived_ledger import (
    NVIDIA_L4_PROFILE_V80,
    DeploymentPolicyV80,
    DerivedResourceLedgerV80,
    HardwareProfileV80,
    derive_resource_ledger_v80,
    is_policy_aligned_v80,
)
from chord_v80.hub.json_strict import validate_bool, validate_int, validate_mapping
from chord_v80.hub.specs_schema import load_lean_certified_specs
from chord_v80.transpile_recipe.cycle_ledger import (
    CycleLedgerV80,
    active_fraction_threshold_v80,
    cap_extra_opt_v80,
    crossover_iff_v80,
    default_expected_emitted_fraction_v80,
    default_expected_emitted_v80,
    mtp_param_accounting_ok_v80,
    resolve_default_mtp_dims_v80,
)

__all__ = [
    "CANONICAL_TARIFF_BASELINE_PRIMARY_V80",
    "MODULE51_TARIFF_KEYS_V80",
    "CycleLedgerV80",
    "LeanRecipeSpecsV80",
    "ModelGeometryV80",
    "Stage0CertificationV80",
    "active_fraction_threshold_v80",
    "build_aligned_policy_v80",
    "cap_extra_opt_v80",
    "certify_model_hub_and_ledger_v80",
    "crossover_iff_v80",
    "default_expected_emitted_fraction_v80",
    "default_expected_emitted_v80",
    "extract_model_geometry_v80",
    "load_lean_recipe_specs_v80",
    "mtp_param_accounting_ok_v80",
    "resolve_default_mtp_dims_v80",
    "verify_module51_specs_parity_v80",
]

MODULE51_TARIFF_KEYS_V80: tuple[str, ...] = (
    "seven_dense",
    "seven_split",
    "four_phys_dense",
    "four_phys_split",
    "four_hub_dense",
    "four_hub_split",
)

# Canonical Module #51 (baseline_bytes, primary_cycle_bytes) anchors preventing cross-row swaps.
CANONICAL_TARIFF_BASELINE_PRIMARY_V80: dict[str, tuple[int, int]] = {
    "seven_dense": (16_020_350_976, 17_491_417_088),
    "seven_split": (14_160_759_200, 15_631_825_312),
    "four_phys_dense": (9_589_091_328, 10_906_376_576),
    "four_phys_split": (8_528_566_400, 9_845_851_648),
    "four_hub_dense": (11_019_547_648, 12_252_063_104),
    "four_hub_split": (8_368_230_528, 9_600_745_984),
}

# Canonical Lean attention head geometry (num_q_heads, num_kv_heads, head_dim) from UniversalParetoHubV80.lean:451-455.
CANONICAL_HUB_HEAD_GEOMETRY_V80: dict[str, tuple[int, int, int]] = {
    "hubQwen2505B": (14, 2, 64),
}


@dataclass(frozen=True)
class ModelGeometryV80:
    """Architecture geometry extracted from a GQA causal LM without importing ``transformers``."""

    n_layers: int
    d_model: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    intermediate_size: int
    tied_embeddings: bool

    def __post_init__(self) -> None:
        validate_int(self.n_layers, "n_layers", min_val=1)
        validate_int(self.d_model, "d_model", min_val=1)
        validate_int(self.num_q_heads, "num_q_heads", min_val=1)
        validate_int(self.num_kv_heads, "num_kv_heads", min_val=1)
        validate_int(self.head_dim, "head_dim", min_val=1)
        validate_int(self.vocab_size, "vocab_size", min_val=2)
        validate_int(self.intermediate_size, "intermediate_size", min_val=1)
        validate_bool(self.tied_embeddings, "tied_embeddings")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "num_q_heads": self.num_q_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "intermediate_size": self.intermediate_size,
            "tied_embeddings": self.tied_embeddings,
        }


def build_aligned_policy_v80(hub_spec: Mapping[str, Any], *, seq_len: int = 4096) -> DeploymentPolicyV80:
    """Build a Module #47 ``Aligned`` ``DeploymentPolicyV80`` (`kv_dim_per_bank = 2*H.d`, `group_price = 4*H.d+4`)."""
    validate_int(seq_len, "seq_len", min_val=16)
    d_h = validate_int(hub_spec.get("d"), "hub_spec.d", min_val=1)
    pol = DeploymentPolicyV80(
        seq_len=seq_len,
        kv_dim_per_bank=2 * d_h,
        group_price=4 * d_h + 4,
        build_charge=20,
    )
    if not is_policy_aligned_v80(hub_spec, pol):
        raise ValueError(f"Constructed policy failed Module #47 Aligned check for d={d_h}")
    return pol


@dataclass(frozen=True)
class LeanRecipeSpecsV80:
    """Typed view over Modules #47–#51 certified constants from ``_lean_certified_specs.json``."""

    schema_version: str
    module_count: int
    hub_specs: dict[str, Any]
    dense_attention_bridge: dict[str, Any]
    bridge_tail_tightening: dict[str, Any]
    decode_regime_optimization: dict[str, Any]
    prompt_subcircuit_mtp: dict[str, Any]


def load_lean_recipe_specs_v80(specs_path: str | Path | None = None) -> LeanRecipeSpecsV80:
    """Load and validate Modules #47–#51 certified specs from ``_lean_certified_specs.json``."""
    raw = load_lean_certified_specs(specs_path)
    raw_hub = validate_mapping(raw.get("hub_specs"), "hub_specs", non_empty=True)
    canonical_hub = validate_mapping(raw_hub.get("canonical"), "hub_specs.canonical", non_empty=True)
    return LeanRecipeSpecsV80(
        schema_version=str(raw["schema_version"]),
        module_count=int(raw["module_count"]),
        hub_specs=dict(canonical_hub),
        dense_attention_bridge=dict(
            validate_mapping(
                raw.get("dense_attention_bridge_ledgers"), "dense_attention_bridge_ledgers", non_empty=True
            )
        ),
        bridge_tail_tightening=dict(
            validate_mapping(
                raw.get("bridge_tail_tightening_ledgers"), "bridge_tail_tightening_ledgers", non_empty=True
            )
        ),
        decode_regime_optimization=dict(
            validate_mapping(
                raw.get("decode_regime_optimization_ledgers"), "decode_regime_optimization_ledgers", non_empty=True
            )
        ),
        prompt_subcircuit_mtp=dict(
            validate_mapping(raw.get("prompt_subcircuit_mtp_ledgers"), "prompt_subcircuit_mtp_ledgers", non_empty=True)
        ),
    )


def verify_module51_specs_parity_v80(specs: LeanRecipeSpecsV80) -> dict[str, Any]:
    """Verify all 6 canonical baseline/primary anchors, 18 ``capExtraOpt`` caps, and 6 speed floors."""
    psm = specs.prompt_subcircuit_mtp
    dro = specs.decode_regime_optimization["decode_exact_constants"]
    e_num = int(dro["emission90_num"])
    e_den = int(dro["emission90_den"])
    tariffs: Mapping[str, Any] = psm["six_tariff_thresholds_and_speeds"]
    mismatches: list[str] = []
    checked = 0
    for key in MODULE51_TARIFF_KEYS_V80:
        row = tariffs[key]
        b_base = int(row["baseline_bytes"])
        c_prim = int(row["primary_cycle_bytes"])
        exp_b, exp_c = CANONICAL_TARIFF_BASELINE_PRIMARY_V80[key]
        checked += 1
        if (b_base, c_prim) != (exp_b, exp_c):
            mismatches.append(f"{key}.anchor: got={(b_base, c_prim)} != exp={(exp_b, exp_c)}")
        for suffix, s_num, s_den in (("3p4x", 34, 10), ("2p7x", 27, 10), ("1p0x", 1, 1)):
            got = cap_extra_opt_v80(b_base, c_prim, e_num, e_den, s_num, s_den)
            exp = int(row[f"aux_cap_{suffix}"])
            checked += 1
            if got != exp:
                mismatches.append(f"{key}.aux_cap_{suffix}: got={got} != exp={exp}")
        speed_scaled = (b_base * e_num * 1_000_000) // (e_den * (c_prim + 512 * 1024 * 1024))
        exp_speed = int(row["speed_512mib_scaled_1e6"])
        checked += 1
        if speed_scaled != exp_speed:
            mismatches.append(f"{key}.speed_512mib_scaled_1e6: got={speed_scaled} != exp={exp_speed}")
    if mismatches:
        raise ValueError(f"Module #51 parity check failed: {mismatches}")
    return {
        "passed": True,
        "checked_invariants": checked,
        "emission90_num": e_num,
        "emission90_den": e_den,
        "module_count": specs.module_count,
    }


def extract_model_geometry_v80(model: Any) -> ModelGeometryV80:
    """Extract architecture geometry from any HF ``Qwen2ForCausalLM`` or synthetic GQA model."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("Model must expose non-empty .layers (or .model.layers)")
    first_attn = getattr(layers[0], "self_attn", None)
    if first_attn is None:
        raise ValueError("First transformer layer must expose .self_attn")
    cfg = getattr(model, "config", getattr(inner, "config", None))
    q_proj = getattr(first_attn, "q_proj", None)
    k_proj = getattr(first_attn, "k_proj", None)
    if q_proj is None or k_proj is None:
        raise ValueError("self_attn must expose q_proj and k_proj")
    d_model = int(q_proj.weight.shape[1])
    q_out = int(q_proj.weight.shape[0])
    k_out = int(k_proj.weight.shape[0])
    head_dim = int(getattr(first_attn, "head_dim", getattr(cfg, "head_dim", 0) or 0))
    num_q_heads = int(getattr(first_attn, "num_heads", getattr(cfg, "num_attention_heads", 0) or 0))
    if head_dim <= 0 and num_q_heads > 0:
        head_dim = q_out // num_q_heads
    if num_q_heads <= 0 and head_dim > 0:
        num_q_heads = q_out // head_dim
    if head_dim <= 0 or num_q_heads <= 0:
        raise ValueError("Unable to infer num_q_heads and head_dim from self_attn")
    num_kv_heads = int(
        getattr(first_attn, "num_key_value_heads", getattr(cfg, "num_key_value_heads", k_out // head_dim))
    )
    if num_q_heads * head_dim != q_out:
        raise ValueError(
            f"Inconsistent Q head geometry on layer 0: {num_q_heads} * {head_dim} != q_proj.out_features ({q_out})"
        )
    if num_kv_heads * head_dim != k_out:
        raise ValueError(
            f"Inconsistent KV head geometry on layer 0: {num_kv_heads} * {head_dim} != k_proj.out_features ({k_out})"
        )
    lm_head = getattr(model, "lm_head", None)
    embed = getattr(inner, "embed_tokens", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        vocab_size = int(lm_head.weight.shape[0])
    elif embed is not None and hasattr(embed, "weight"):
        vocab_size = int(embed.weight.shape[0])
    else:
        vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
    mlp = getattr(layers[0], "mlp", None)
    if mlp is None:
        raise ValueError("Layer 0 missing required .mlp")
    gate_or_up = getattr(mlp, "gate_proj", getattr(mlp, "up_proj", None))
    if gate_or_up is None or not hasattr(gate_or_up, "weight"):
        raise ValueError("Layer 0 missing required mlp.gate_proj / mlp.up_proj")
    inter = int(gate_or_up.weight.shape[0])
    # Unconditionally require ALL canonical Qwen2 attention & SwiGLU projections + head metadata on EVERY layer!
    req_attn_projs = (
        ("q_proj", (q_out, d_model)),
        ("k_proj", (k_out, d_model)),
        ("v_proj", (k_out, d_model)),
        ("o_proj", (d_model, q_out)),
    )
    req_mlp_projs = (
        ("gate_proj", (inter, d_model)),
        ("up_proj", (inter, d_model)),
        ("down_proj", (d_model, inter)),
    )
    for li, lyr in enumerate(layers):
        sa = getattr(lyr, "self_attn", None)
        if sa is None:
            raise ValueError(f"Layer {li} missing .self_attn")
        for attr, exp_v in (
            ("head_dim", head_dim),
            ("num_heads", num_q_heads),
            ("num_attention_heads", num_q_heads),
            ("num_key_value_heads", num_kv_heads),
            ("num_key_value_groups", num_q_heads // max(1, num_kv_heads)),
        ):
            val = getattr(sa, attr, None)
            if val is not None and int(val) != exp_v:
                raise ValueError(f"Inconsistent {attr} on layer {li}: got {int(val)} != {exp_v}")
        sa_cfg = getattr(sa, "config", None)
        if sa_cfg is not None:
            for attr, exp_v in (
                ("head_dim", head_dim),
                ("num_attention_heads", num_q_heads),
                ("num_key_value_heads", num_kv_heads),
            ):
                val = getattr(sa_cfg, attr, None)
                if val is not None and int(val) != exp_v:
                    raise ValueError(f"Inconsistent self_attn.config.{attr} on layer {li}: got {int(val)} != {exp_v}")
        for pname, exp_shape in req_attn_projs:
            proj = getattr(sa, pname, None)
            if proj is None or not hasattr(proj, "weight"):
                raise ValueError(f"Layer {li} missing required self_attn.{pname}")
            if tuple(proj.weight.shape) != exp_shape:
                raise ValueError(
                    f"Inconsistent {pname} shape on layer {li}: got {tuple(proj.weight.shape)} != {exp_shape}"
                )
        lyr_mlp = getattr(lyr, "mlp", None)
        if lyr_mlp is None:
            raise ValueError(f"Layer {li} missing required .mlp")
        for pname, exp_shape in req_mlp_projs:
            proj = getattr(lyr_mlp, pname, None)
            if proj is None or not hasattr(proj, "weight"):
                raise ValueError(f"Layer {li} missing required mlp.{pname}")
            if tuple(proj.weight.shape) != exp_shape:
                raise ValueError(
                    f"Inconsistent {pname} shape on layer {li}: got {tuple(proj.weight.shape)} != {exp_shape}"
                )
    has_both = (
        lm_head is not None and embed is not None and hasattr(lm_head, "weight") and hasattr(embed, "weight")
    )
    if has_both:
        if _is_fake_mode_active():
            tied = lm_head.weight is embed.weight
        else:
            tied = (lm_head.weight is embed.weight) or (
                lm_head.weight.shape == embed.weight.shape and lm_head.weight.data_ptr() == embed.weight.data_ptr()
            )
    else:
        tied = False
    return ModelGeometryV80(
        n_layers=len(layers),
        d_model=d_model,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        intermediate_size=inter,
        tied_embeddings=tied,
    )


@dataclass(frozen=True)
class Stage0CertificationV80:
    """Stage 0 pre-transpile certification binding Aligned Module #47 ledgers & canonical Module #51 gates."""

    geometry: ModelGeometryV80
    hub_spec_name: str
    hub_geometry_match: bool
    policy_aligned: bool
    derived_ledger: DerivedResourceLedgerV80
    mtp_rank_r: int
    mtp_feat_n: int
    gamma: int
    expected_emitted: float
    mtp_budget_ok: bool
    mtp_bf16_bytes: int
    mtp_cap_bytes: int
    pre_transpile_baseline_bytes: int
    post_transpile_ledger: CycleLedgerV80
    valid_cycle_trace_gamma: bool
    crossover_gate: dict[str, Any]
    module51_parity: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry.to_dict(),
            "hub_spec_name": self.hub_spec_name,
            "hub_geometry_match": self.hub_geometry_match,
            "policy_aligned": self.policy_aligned,
            "derived_ledger": {
                "spec_name": self.derived_ledger.spec_name,
                "resident_weight_bytes": self.derived_ledger.resident_weight_bytes,
                "active_weight_bytes": self.derived_ledger.active_weight_bytes,
                "kv_cache_bytes": self.derived_ledger.kv_cache_bytes,
                "decode_traffic_bytes": self.derived_ledger.decode_traffic_bytes,
                "roofline_ns": self.derived_ledger.roofline_ns,
                "decode_bound": self.derived_ledger.decode_bound,
            },
            "mtp_rank_r": self.mtp_rank_r,
            "mtp_feat_n": self.mtp_feat_n,
            "gamma": self.gamma,
            "expected_emitted": self.expected_emitted,
            "mtp_budget_ok": self.mtp_budget_ok,
            "mtp_bf16_bytes": self.mtp_bf16_bytes,
            "mtp_cap_bytes": self.mtp_cap_bytes,
            "pre_transpile_baseline_bytes": self.pre_transpile_baseline_bytes,
            "post_transpile_ledger": self.post_transpile_ledger.to_dict(),
            "valid_cycle_trace_gamma": self.valid_cycle_trace_gamma,
            "crossover_gate": dict(self.crossover_gate),
            "module51_parity": dict(self.module51_parity),
        }


def certify_model_hub_and_ledger_v80(
    geometry: ModelGeometryV80,
    specs: LeanRecipeSpecsV80,
    *,
    hub_spec_name: str = "hubQwen2505B",
    gamma: int = 4,
    mtp_rank_r: int | None = None,
    mtp_feat_n: int | None = None,
    prompt_vocab_cap: int = 4096,
    context_len: int = 4096,
    active_draft_fraction: float = 0.05,
    expected_emitted: int | float | Fraction | None = None,
    target_speedup: int | float | Fraction = 2.7,
    aux_budget_bytes: int = 0,
    strict_hub_match: bool = False,
    hw: HardwareProfileV80 = NVIDIA_L4_PROFILE_V80,
) -> Stage0CertificationV80:
    """Certify a model against Aligned Module #47 ``derived_ledger`` & canonical Module #51 ``CycleLedger``."""
    if hub_spec_name not in specs.hub_specs:
        raise ValueError(f"Unknown hub_spec_name {hub_spec_name!r}; available={sorted(specs.hub_specs)}")
    validate_int(gamma, "gamma", min_val=1)
    validate_int(context_len, "context_len", min_val=16)
    validate_int(prompt_vocab_cap, "prompt_vocab_cap", min_val=1)
    validate_int(aux_budget_bytes, "aux_budget_bytes", min_val=0)
    if not (0.0 < float(active_draft_fraction) <= 1.0):
        raise ValueError(f"active_draft_fraction must be in (0, 1], got {active_draft_fraction!r}")

    if expected_emitted is None:
        exp_frac = default_expected_emitted_fraction_v80(gamma)
    elif isinstance(expected_emitted, Fraction):
        exp_frac = expected_emitted
    elif isinstance(expected_emitted, bool):
        raise ValueError("expected_emitted must be numeric > 0, got bool")
    else:
        ef = float(expected_emitted)
        if not math.isfinite(ef):
            raise ValueError(f"expected_emitted ({expected_emitted}) must lie in (0, gamma + 1 = {gamma + 1}]")
        exp_frac = Fraction(str(ef))
    if not (Fraction(0, 1) < exp_frac <= Fraction(gamma + 1, 1)):
        raise ValueError(f"expected_emitted ({float(exp_frac)}) must lie in (0, gamma + 1 = {gamma + 1}]")
    exp_emit = float(exp_frac)

    hub_spec = specs.hub_specs[hub_spec_name]
    ops_list = hub_spec.get("ops", ())
    dense_widths = [
        int(op["width"])
        for op in ops_list
        if isinstance(op, Mapping) and op.get("kind") == "feature" and int(op.get("experts", 1)) == 1
    ]
    delta_dvs = [
        int(op["dv"]) for op in ops_list if isinstance(op, Mapping) and op.get("kind") == "delta" and "dv" in op
    ]
    hub_total_layers = int(hub_spec["nt"]) + int(hub_spec.get("nr", 0))
    head_geom_req = CANONICAL_HUB_HEAD_GEOMETRY_V80.get(hub_spec_name)
    head_geom_ok = (
        (head_geom_req is None)
        or (geometry.num_q_heads, geometry.num_kv_heads, geometry.head_dim) == head_geom_req
    )
    hub_match = (
        int(hub_spec["d"]) == geometry.d_model
        and int(hub_spec["vocab"]) == geometry.vocab_size
        and hub_total_layers == geometry.n_layers
        and bool(hub_spec["tied"]) == geometry.tied_embeddings
        and geometry.num_q_heads * geometry.head_dim == geometry.d_model
        and head_geom_ok
        and (not dense_widths or geometry.intermediate_size == dense_widths[0])
        and (not delta_dvs or geometry.head_dim == delta_dvs[0])
        and (geometry.d_model < 512 or (geometry.num_q_heads >= 2 and geometry.head_dim <= 256))
    )
    if strict_hub_match and not hub_match:
        raise ValueError(
            f"Model geometry (L={geometry.n_layers}, d={geometry.d_model}, hq={geometry.num_q_heads}, "
            f"hkv={geometry.num_kv_heads}, hd={geometry.head_dim}, dff={geometry.intermediate_size}, "
            f"V={geometry.vocab_size}, tied={geometry.tied_embeddings}) does not match {hub_spec_name} "
            f"(layers={hub_total_layers}, d={hub_spec['d']}, vocab={hub_spec['vocab']}, tied={hub_spec['tied']})"
        )

    eff_cap = min(prompt_vocab_cap, geometry.vocab_size)
    r_val, n_val = resolve_default_mtp_dims_v80(geometry.d_model, mtp_rank_r, mtp_feat_n)
    mtp_ok, mtp_bytes, mtp_cap = mtp_param_accounting_ok_v80(geometry.d_model, r_val, gamma, n_val)
    parity = verify_module51_specs_parity_v80(specs)

    pol = build_aligned_policy_v80(hub_spec, seq_len=context_len)
    derived = derive_resource_ledger_v80(hub_spec, policy=pol, hw=hw, spec_name=hub_spec_name)

    per_layer_attn = 2 * geometry.d_model * (
        2 * geometry.num_q_heads * geometry.head_dim + 2 * geometry.num_kv_heads * geometry.head_dim
    )
    per_layer_mlp = 2 * (3 * geometry.d_model * geometry.intermediate_size)
    backbone_bytes = max(1, geometry.n_layers * (per_layer_attn + per_layer_mlp))
    kv_per_tok_bytes = 2 * geometry.n_layers * 2 * geometry.num_kv_heads * geometry.head_dim
    dense_kv_bytes = kv_per_tok_bytes * context_len
    lm_head_bytes = 2 * geometry.vocab_size * geometry.d_model
    input_embed_bytes = 2 * geometry.d_model
    baseline_bytes = backbone_bytes + dense_kv_bytes + lm_head_bytes + input_embed_bytes

    chord_kv_read = min(dense_kv_bytes, kv_per_tok_bytes * min(context_len, 64 * 16))
    draft_backbone_bytes = max(1, int(math.ceil(float(gamma) * float(active_draft_fraction) * float(backbone_bytes))))
    ledger = CycleLedgerV80(
        draft_backbone=draft_backbone_bytes,
        draft_mtp=gamma * mtp_bytes,
        draft_input=gamma * input_embed_bytes,
        draft_output=gamma * (2 * eff_cap * geometry.d_model),
        draft_kv_read=gamma * min(chord_kv_read, kv_per_tok_bytes * 64),
        draft_kv_write=gamma * kv_per_tok_bytes,
        verify_backbone=backbone_bytes,
        verify_input=2 * (gamma + 1) * geometry.d_model,
        verify_output=lm_head_bytes,
        verify_kv_read=chord_kv_read,
        verify_kv_write=(gamma + 1) * kv_per_tok_bytes,
        other_traffic=aux_budget_bytes,
    )
    valid_trace = ledger.valid_cycle_trace_gamma(
        geometry.d_model, geometry.vocab_size, r_val, n_val, eff_cap, gamma=gamma
    )
    gate = crossover_iff_v80(baseline_bytes, ledger.total_traffic, exp_frac, target_speedup)
    return Stage0CertificationV80(
        geometry=geometry,
        hub_spec_name=hub_spec_name,
        hub_geometry_match=hub_match,
        policy_aligned=True,
        derived_ledger=derived,
        mtp_rank_r=r_val,
        mtp_feat_n=n_val,
        gamma=gamma,
        expected_emitted=exp_emit,
        mtp_budget_ok=mtp_ok,
        mtp_bf16_bytes=mtp_bytes,
        mtp_cap_bytes=mtp_cap,
        pre_transpile_baseline_bytes=baseline_bytes,
        post_transpile_ledger=ledger,
        valid_cycle_trace_gamma=valid_trace,
        crossover_gate=gate,
        module51_parity=parity,
    )
