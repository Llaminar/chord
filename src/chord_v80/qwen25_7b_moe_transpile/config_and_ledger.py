# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B L4-Resident Chord MoE + N-Gram config, ledgers & Rule 6 manifest."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_bridge_decode.config import (
    compact_dyadic_layout_v80,
    resolve_default_cross_dtype_v80,
)
from chord_v80.dense_bridge_decode.phase2a_telemetry_v80 import (
    BUDGET_POLICY_OPTIMAL_V80,
    BUDGET_POLICY_UNIFORM_V80,
    validate_budget_policy_v80,
)
from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.neural_upscaling.ledgers import L4_24GB_TOTAL_BYTES, L4_CONDITIONAL_ARENA_CAP_BYTES
from chord_v80.swiglu_subcircuit.moe_router_and_dp import (
    QWEN25_7B_DENSE_KV_32K_BYTES,
    QWEN25_7B_OTHER_ACTIVE_BYTES,
    compute_moe_bandwidth_ledger_v80,
)
from chord_v80.swiglu_subcircuit.packed_modules import (
    QWEN25_7B_BF16_CHECKPOINT_BYTES,
    QWEN25_7B_D_FF,
    QWEN25_7B_D_MODEL,
    QWEN25_7B_N_LAYERS,
    QWEN25_7B_SWIGLU_BYTES,
)

__all__ = [
    "BUDGET_POLICY_OPTIMAL_V80",
    "BUDGET_POLICY_UNIFORM_V80",
    "CAUSAL_ROUTER_MODES_V80",
    "DEFAULT_QWEN25_7B_MODEL_ID_V80",
    "DEFAULT_QWEN25_7B_REV_V80",
    "QWEN25_7B_DENSE_PARAMS_V80",
    "QWEN25_7B_HEAD_DIM_V80",
    "QWEN25_7B_NON_SWIGLU_PARAMS_V80",
    "QWEN25_7B_NUM_KV_HEADS_V80",
    "QWEN25_7B_NUM_Q_HEADS_V80",
    "QWEN25_7B_VOCAB_SIZE_V80",
    "STEP1_SCHEMA_VERSION_V80",
    "Step1HeadBudgetManifestV80",
    "Step1ParamAndVramLedgerV80",
    "Step1TranspileConfigV80",
    "compute_step1_param_and_vram_ledger_v80",
    "validate_step1_head_budget_manifest_v80",
]

STEP1_SCHEMA_VERSION_V80: str = "chord_v80_step1_qwen25_7b_moe_ngram_v1"
DEFAULT_QWEN25_7B_MODEL_ID_V80: str = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_QWEN25_7B_REV_V80: str = "a09a35458c702b33eeacc393d103063234e8bc28"

# Strictly causal autoregressive router modes (rejects noncausal prompt_union!)
CAUSAL_ROUTER_MODES_V80: tuple[str, ...] = ("static", "linear", "quadratic", "mixed_signed")

QWEN25_7B_NUM_Q_HEADS_V80: int = 28
QWEN25_7B_NUM_KV_HEADS_V80: int = 4
QWEN25_7B_HEAD_DIM_V80: int = 128
QWEN25_7B_VOCAB_SIZE_V80: int = 152_064
QWEN25_7B_DENSE_PARAMS_V80: int = QWEN25_7B_BF16_CHECKPOINT_BYTES // 2  # 7,615,616,512
QWEN25_7B_SWIGLU_PARAMS_V80: int = QWEN25_7B_SWIGLU_BYTES // 2  # 5,703,204,864
QWEN25_7B_NON_SWIGLU_PARAMS_V80: int = QWEN25_7B_DENSE_PARAMS_V80 - QWEN25_7B_SWIGLU_PARAMS_V80  # 1,912,411,648

_RUNTIME_OVERHEAD_BYTES: int = 512 * 1024 * 1024  # 512 MiB CUDA context / allocator headroom


def _req_pos_int(val: Any, name: str, *, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
    return val


@dataclass(frozen=True)
class Step1HeadBudgetManifestV80:
    """Rule 6 Layer 2 (Lean Module #61) calibrated per-head attention budget manifest & provenance."""

    head_budget_schedule: Tensor  # int32[num_layers, num_q_heads]
    budget_policy: str
    decay_exponent_p: float
    total_budget: int
    min_open: int
    max_open: int
    optimal_proxy_cost: float
    uniform_proxy_cost: float
    strictly_beats_uniform: bool
    j_summary: dict[str, float]
    c_summary: dict[str, float]
    lean_theorem_ref: str = "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget"

    def __post_init__(self) -> None:
        if self.head_budget_schedule.ndim != 2 or self.head_budget_schedule.dtype != torch.int32:
            raise ValueError(
                f"head_budget_schedule must be 2D int32 [L, H], got "
                f"ndim={self.head_budget_schedule.ndim}, dtype={self.head_budget_schedule.dtype}"
            )
        validate_budget_policy_v80(
            self.budget_policy,
            self.head_budget_schedule,
            max_open_cap=self.max_open,
            require_calibrated=False,
        )
        if not math.isfinite(float(self.decay_exponent_p)) or float(self.decay_exponent_p) <= 0.0:
            raise ValueError(f"decay_exponent_p must be finite > 0, got {self.decay_exponent_p!r}")

    def layer_budgets(self, layer_idx: int) -> Tensor:
        """Return GPU-resident ``int32[H]`` per-head page-opening budget for layer ``layer_idx``."""
        return self.head_budget_schedule[int(layer_idx)]

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize to RFC-8259 JSON-ready Rule 6 manifest."""
        if _is_fake_mode_active():
            nl, nh = int(self.head_budget_schedule.size(0)), int(self.head_budget_schedule.size(1))
            sched_list = [[int(self.min_open)] * nh for _ in range(nl)]
        else:
            sched_list = [[int(v) for v in row] for row in self.head_budget_schedule.detach().to("cpu").tolist()]
        return {
            "budget_policy": str(self.budget_policy),
            "head_budget_schedule": sched_list,
            "num_layers": int(self.head_budget_schedule.size(0)),
            "num_q_heads": int(self.head_budget_schedule.size(1)),
            "decay_exponent_p": float(self.decay_exponent_p),
            "total_budget": int(self.total_budget),
            "min_open": int(self.min_open),
            "max_open": int(self.max_open),
            "optimal_proxy_cost": float(self.optimal_proxy_cost),
            "uniform_proxy_cost": float(self.uniform_proxy_cost),
            "strictly_beats_uniform": bool(self.strictly_beats_uniform),
            "j_summary": {str(k): float(v) for k, v in self.j_summary.items()},
            "c_summary": {str(k): float(v) for k, v in self.c_summary.items()},
            "lean_theorem_ref": str(self.lean_theorem_ref),
        }


def validate_step1_head_budget_manifest_v80(
    manifest: Step1HeadBudgetManifestV80,
    *,
    num_layers: int | None = None,
    num_q_heads: int | None = None,
    require_calibrated: bool = True,
) -> None:
    """Fail-closed Rule 6 Layer 2 validator enforcing policy, bounds, exact sum, and (J, C) provenance."""
    validate_budget_policy_v80(
        manifest.budget_policy,
        manifest.head_budget_schedule,
        num_layers=num_layers,
        num_heads=num_q_heads,
        max_open_cap=manifest.max_open,
        require_calibrated=require_calibrated,
    )
    if require_calibrated:
        if not (
            math.isfinite(manifest.optimal_proxy_cost)
            and math.isfinite(manifest.uniform_proxy_cost)
            and manifest.optimal_proxy_cost <= manifest.uniform_proxy_cost + 1.0e-12
        ):
            raise ValueError(
                f"Calibrated head budget schedule failed optimality check: "
                f"optimal_cost={manifest.optimal_proxy_cost} > uniform_cost={manifest.uniform_proxy_cost}"
            )
        if not (manifest.j_summary and manifest.c_summary):
            raise ValueError("Calibrated Rule 6 manifest requires non-empty (J, C) calibration summaries")
        for tag, summ in (("j_summary", manifest.j_summary), ("c_summary", manifest.c_summary)):
            for k, val in summ.items():
                if not math.isfinite(float(val)) or float(val) < 0.0:
                    raise ValueError(f"Invalid {tag}[{k!r}]={val!r}: must be finite and >= 0")
        if int(manifest.min_open) < 1 or int(manifest.max_open) < int(manifest.min_open):
            raise ValueError(f"Invalid manifest bounds: min={manifest.min_open}, max={manifest.max_open}")
        if not _is_fake_mode_active() and manifest.head_budget_schedule.numel() > 0:
            hb64 = manifest.head_budget_schedule.to(torch.int64)
            mn_v = int(hb64.amin().item())
            sum_v = int(hb64.sum().item())
            n_h = int(hb64.numel())
            lo_tot, hi_tot = n_h * int(manifest.min_open), n_h * int(manifest.max_open)
            if not (lo_tot <= int(manifest.total_budget) <= hi_tot):
                raise ValueError(f"Infeasible total_budget={manifest.total_budget} outside [{lo_tot}, {hi_tot}]")
            if mn_v < int(manifest.min_open):
                raise ValueError(f"head_budget_schedule min={mn_v} < declared min_open={manifest.min_open}")
            if sum_v != int(manifest.total_budget):
                raise ValueError(f"head_budget_schedule sum={sum_v} != expected total_budget={manifest.total_budget}")


@dataclass(frozen=True)
class Step1TranspileConfigV80:
    """Configuration for Step 1 Qwen2.5-7B-Instruct Dense -> ~5.9B L4-Resident Chord MoE + N-Gram."""

    # Model geometry (defaults match Qwen/Qwen2.5-7B-Instruct verbatim)
    num_layers: int = QWEN25_7B_N_LAYERS
    d_model: int = QWEN25_7B_D_MODEL
    d_ff_dense: int = QWEN25_7B_D_FF
    num_q_heads: int = QWEN25_7B_NUM_Q_HEADS_V80
    num_kv_heads: int = QWEN25_7B_NUM_KV_HEADS_V80
    head_dim: int = QWEN25_7B_HEAD_DIM_V80
    vocab_size: int = QWEN25_7B_VOCAB_SIZE_V80
    non_swiglu_params: int = QWEN25_7B_NON_SWIGLU_PARAMS_V80

    # Stage 2: Dense SwiGLU -> ~5.9B Resident Residual MoE (12,800 retained = 2,560 shared + 16 x 640, top-6 active)
    w_keep: int = 12_800
    w_shared: int = 2_560
    n_experts: int = 16
    k_active: int = 6
    partition_strategy: str = "signed_contribution_similarity"
    router_mode: str = "mixed_signed"
    router_proj_dim: int = 16
    router_cross_pairs: int = 8
    router_ridge_lambda: float = 1.0e-2
    bg_rank: int = 16
    bg_proj_dim: int = 3
    bg_ridge_lambda: float = 1.0e-1
    use_dp_heterogeneous_k: bool = False
    o6_heal_steps: int = 0
    o6_heal_lr: float = 3.0e-4
    o6_max_kl_regression: float = 0.0

    # Stage 1: Offline Value-Hadamard + Rule 6 Module #61 Calibrated Chord Bridge
    apply_hadamard: bool = True
    hadamard_verify_tol: float | None = None
    install_bridge: bool = True
    bridge_arm: str = "A7"
    max_seq_len: int = 32_768
    sink_len: int = 4
    local_window: int = 64
    page_size: int = 16
    min_cross_level: int = 4
    beam_width: int = 4
    middle_b_open: int = 32
    anchor_b_open: int = 64
    head_budget_min_open: int = 1
    head_budget_max_open: int = 64
    head_budget_mean_open: int = 32
    head_budget_exponent_p: float = 2.0
    require_calibrated_budget: bool = True
    use_cuda_graph: bool = False

    # Stage 3a: Lossless Resident N-Gram Conditional Memory (~134.7M params at 7B scale -> ~5.91B grand total)
    enable_ngram_memory: bool = True
    ngram_num_heads: int = 4
    ngram_num_buckets: int = 262_144
    ngram_embed_dim: int = 128
    ngram_ridge_lambda: float = 1.0e-2
    ngram_max_alpha: float = 0.25

    # Stage 3b: Zero-Backprop Shared-Basis MTP Speculative Head (sealed transpile_recipe.SharedBasisMTPHeadV80)
    enable_mtp_head: bool = True
    mtp_gamma: int = 4
    mtp_rank_r: int = 32
    mtp_feat_dim_n: int = 128
    mtp_active_vocab_m: int = 64
    mtp_ridge_lambda: float = 1.0e-2

    # Precision, rollback backup placement & L4 admission (restore_backup_device="cpu" frees >12.2 GiB VRAM on L4!)
    restore_backup_device: str = "cpu"
    elem_bytes: int = 2
    l4_cap_bytes: int = L4_CONDITIONAL_ARENA_CAP_BYTES
    l4_total_bytes: int = L4_24GB_TOTAL_BYTES
    seed: int = 20260861

    def validate(self) -> None:
        """Fail-closed validation of all structural, divisibility, causality, and Rule 6 invariants."""
        _req_pos_int(self.num_layers, "num_layers")
        _req_pos_int(self.d_model, "d_model")
        _req_pos_int(self.d_ff_dense, "d_ff_dense")
        _req_pos_int(self.num_q_heads, "num_q_heads")
        _req_pos_int(self.num_kv_heads, "num_kv_heads")
        _req_pos_int(self.head_dim, "head_dim")
        _req_pos_int(self.vocab_size, "vocab_size")
        _req_pos_int(self.non_swiglu_params, "non_swiglu_params", min_val=0)
        _req_pos_int(self.w_keep, "w_keep")
        _req_pos_int(self.w_shared, "w_shared", min_val=0)
        _req_pos_int(self.n_experts, "n_experts")
        _req_pos_int(self.k_active, "k_active", min_val=0)
        if self.router_mode not in CAUSAL_ROUTER_MODES_V80:
            raise ValueError(f"router_mode={self.router_mode!r} not in {CAUSAL_ROUTER_MODES_V80}")
        if self.restore_backup_device not in ("cpu", "same"):
            raise ValueError(f"restore_backup_device must be 'cpu' or 'same', got {self.restore_backup_device!r}")
        if self.w_keep > self.d_ff_dense:
            raise ValueError(f"w_keep ({self.w_keep}) cannot exceed d_ff_dense ({self.d_ff_dense})")
        if self.w_shared >= self.w_keep:
            raise ValueError(f"w_shared ({self.w_shared}) must be strictly < w_keep ({self.w_keep})")
        routed = self.w_keep - self.w_shared
        if routed % self.n_experts != 0:
            raise ValueError(f"w_keep - w_shared = {routed} must be divisible by n_experts={self.n_experts}")
        if self.k_active > self.n_experts:
            raise ValueError(f"k_active ({self.k_active}) cannot exceed n_experts ({self.n_experts})")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({self.num_q_heads}) must divide by num_kv_heads ({self.num_kv_heads})")
        if (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be a power of 2 for Value-Hadamard")
        _req_pos_int(self.head_budget_min_open, "head_budget_min_open", min_val=1)
        _req_pos_int(self.head_budget_max_open, "head_budget_max_open", min_val=self.head_budget_min_open)
        _req_pos_int(self.head_budget_mean_open, "head_budget_mean_open", min_val=self.head_budget_min_open)
        if self.head_budget_mean_open > self.head_budget_max_open:
            raise ValueError(f"mean_open ({self.head_budget_mean_open}) > max_open ({self.head_budget_max_open})")
        if not math.isfinite(float(self.head_budget_exponent_p)) or float(self.head_budget_exponent_p) <= 0.0:
            raise ValueError(f"head_budget_exponent_p must be finite > 0, got {self.head_budget_exponent_p}")
        if self.hadamard_verify_tol is not None:
            ht = float(self.hadamard_verify_tol)
            if not math.isfinite(ht) or ht <= 0.0:
                raise ValueError(f"hadamard_verify_tol must be finite > 0, got {self.hadamard_verify_tol}")
        if self.o6_heal_steps < 0 or not math.isfinite(float(self.o6_heal_lr)) or float(self.o6_heal_lr) <= 0.0:
            raise ValueError(f"Invalid O6 params: steps={self.o6_heal_steps}, lr={self.o6_heal_lr}")
        if not math.isfinite(float(self.o6_max_kl_regression)) or float(self.o6_max_kl_regression) < 0.0:
            raise ValueError(f"o6_max_kl_regression must be finite >= 0, got {self.o6_max_kl_regression}")
        _req_pos_int(self.beam_width, "beam_width")
        _req_pos_int(self.ngram_num_heads, "ngram_num_heads")
        _req_pos_int(self.ngram_num_buckets, "ngram_num_buckets")
        _req_pos_int(self.ngram_embed_dim, "ngram_embed_dim")
        _req_pos_int(self.mtp_gamma, "mtp_gamma")
        _req_pos_int(self.mtp_rank_r, "mtp_rank_r")
        _req_pos_int(self.mtp_feat_dim_n, "mtp_feat_dim_n")
        _req_pos_int(self.mtp_active_vocab_m, "mtp_active_vocab_m")
        _req_pos_int(self.elem_bytes, "elem_bytes")

    @property
    def expert_width(self) -> int:
        return (self.w_keep - self.w_shared) // self.n_experts

    @property
    def active_mlp_width(self) -> int:
        return self.w_shared + self.k_active * self.expert_width

    @property
    def rho_active_vs_dense(self) -> float:
        return float(self.active_mlp_width) / float(self.d_ff_dense)

    @property
    def total_head_budget_all_layers(self) -> int:
        return int(self.num_layers * self.num_q_heads * self.head_budget_mean_open)

    @classmethod
    def mini_smoke(
        cls,
        *,
        num_layers: int = 2,
        d_model: int = 64,
        d_ff_dense: int = 128,
        num_q_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 16,
        vocab_size: int = 256,
    ) -> Step1TranspileConfigV80:
        """Compact faithful replica of Qwen2.5-7B -> ~5.9B Step 1 config for fast smoke/unit/FakeCUDA tests."""
        attn_per_l = d_model * (num_q_heads * head_dim) + 2 * d_model * (num_kv_heads * head_dim) + (
            num_q_heads * head_dim
        ) * d_model
        non_swiglu = 2 * vocab_size * d_model + num_layers * (attn_per_l + 2 * d_model) + d_model
        w_keep = max(32, (d_ff_dense * 3) // 4)
        w_shared = max(8, w_keep // 4)
        n_experts = 4
        rem = w_keep - w_shared
        w_keep = w_shared + (rem // n_experts) * n_experts
        return cls(
            num_layers=num_layers,
            d_model=d_model,
            d_ff_dense=d_ff_dense,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            non_swiglu_params=non_swiglu,
            w_keep=w_keep,
            w_shared=w_shared,
            n_experts=n_experts,
            k_active=2,
            router_proj_dim=min(8, d_model),
            router_cross_pairs=4,
            bg_rank=min(8, d_model),
            bg_proj_dim=min(4, d_model),
            max_seq_len=128,
            sink_len=2,
            local_window=16,
            page_size=4,
            min_cross_level=2,
            beam_width=2,
            middle_b_open=4,
            anchor_b_open=8,
            head_budget_min_open=1,
            head_budget_max_open=8,
            head_budget_mean_open=4,
            ngram_num_heads=2,
            ngram_num_buckets=64,
            ngram_embed_dim=16,
            mtp_gamma=2,
            mtp_rank_r=min(8, d_model),
            mtp_feat_dim_n=min(16, d_model),
            mtp_active_vocab_m=min(32, vocab_size),
        )


@dataclass(frozen=True)
class Step1ParamAndVramLedgerV80:
    """Exact integer parameter, BF16 byte, active HBM bandwidth & multi-stage simultaneous L4 VRAM ledger."""

    dense_total_params: int
    dense_swiglu_params: int
    dense_total_bytes: int
    student_non_swiglu_params: int
    student_moe_swiglu_params: int
    student_router_and_bg_params: int
    student_ngram_params: int
    student_mtp_params: int
    student_total_params: int
    student_total_bytes: int
    param_reduction_ratio: float
    active_mlp_width: int
    rho_active_vs_dense: float
    moe_bandwidth_ledger: dict[str, Any]
    dyadic_kv_state_bytes: int
    stage_peak_vram_bytes: dict[str, int]
    l4_admission: dict[str, Any]
    fits_l4_24gb: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _router_and_bg_counts_per_layer(cfg: Step1TranspileConfigV80) -> tuple[int, int]:
    """Return ``(float_params_per_layer, int64_index_scalars_per_layer)``."""
    p_r = min(cfg.router_proj_dim, cfg.d_model)
    max_pairs = (p_r * (p_r - 1)) // 2 if p_r >= 2 else 0
    n_pairs = min(cfg.router_cross_pairs, max_pairs)
    if cfg.router_mode == "static":
        f_dim = 1
    elif cfg.router_mode == "linear":
        f_dim = 1 + p_r
    elif cfg.router_mode == "quadratic":
        f_dim = 1 + p_r + n_pairs
    else:
        f_dim = 1 + 2 * p_r + n_pairs
    router_f = p_r * cfg.d_model + cfg.n_experts * f_dim
    router_i64 = 2 * n_pairs
    p_bg = min(cfg.bg_proj_dim, cfg.d_model)
    r_bg = min(cfg.bg_rank, cfg.d_model)
    bg_f = (cfg.d_model * r_bg + cfg.n_experts * r_bg * (1 + p_bg) + p_bg * cfg.d_model) if r_bg > 0 else 0
    return router_f + bg_f, router_i64


def compute_step1_param_and_vram_ledger_v80(
    config: Step1TranspileConfigV80,
    *,
    batch_size: int = 1,
    kv_dtype: torch.dtype = torch.bfloat16,
    cal_batch_size: int = 4,
    cal_seq_len: int = 128,
) -> Step1ParamAndVramLedgerV80:
    """Compute exact Step 1 parameter, byte, B=1 HBM bandwidth & honest simultaneous-peak L4 VRAM ledger."""
    config.validate()
    if int(cal_batch_size) < 1 or int(cal_seq_len) < 1:
        raise ValueError(f"cal_batch_size ({cal_batch_size}) and cal_seq_len ({cal_seq_len}) must be >= 1")
    bpe = int(config.elem_bytes)
    dense_swiglu_p = config.num_layers * 3 * config.d_model * config.d_ff_dense
    dense_total_p = config.non_swiglu_params + dense_swiglu_p
    dense_total_b = dense_total_p * bpe

    student_moe_p = config.num_layers * 3 * config.d_model * config.w_keep
    aux_f_l, aux_i64_l = _router_and_bg_counts_per_layer(config)
    student_aux_p = config.num_layers * (aux_f_l + aux_i64_l)
    student_aux_b = config.num_layers * (aux_f_l * bpe + aux_i64_l * 8)

    if config.enable_ngram_memory:
        ng_table_p = config.ngram_num_heads * config.ngram_num_buckets * config.ngram_embed_dim
        ng_proj_p = config.d_model * (config.ngram_num_heads * config.ngram_embed_dim) + 1
        student_ngram_p = ng_table_p + ng_proj_p
    else:
        student_ngram_p = 0

    if config.enable_mtp_head:
        r_m = min(config.mtp_rank_r, config.d_model)
        n_f = min(config.mtp_feat_dim_n, config.d_model)
        student_mtp_p = config.d_model * r_m + config.mtp_gamma * r_m * n_f
    else:
        student_mtp_p = 0

    student_total_p = config.non_swiglu_params + student_moe_p + student_aux_p + student_ngram_p + student_mtp_p
    student_total_b = (
        (config.non_swiglu_params + student_moe_p + student_ngram_p + student_mtp_p) * bpe + student_aux_b
    )

    # Pure-Python integer Dyadic KV accounting (matches IncrementalDyadicBridgeCacheV80 incl. topology buffers)
    kv_el = int(kv_dtype.itemsize)
    acc_el = 4
    c_el = int(resolve_default_cross_dtype_v80(kv_dtype, None).itemsize)
    _, lvl_sz, _, n_nodes = compact_dyadic_layout_v80(config.max_seq_len, config.sink_len, config.page_size)
    n_cross = sum(lvl_sz[config.min_cross_level :]) if config.min_cross_level < len(lvl_sz) else 0
    bs, nl, hkv, dh = int(batch_size), config.num_layers, config.num_kv_heads, config.head_dim
    kv_raw = nl * 2 * bs * hkv * config.max_seq_len * dh * kv_el
    meta_b = nl * bs * hkv * n_nodes * ((2 * dh * kv_el) + (2 * dh * acc_el) + (2 * acc_el) + 1)
    cross_b = nl * bs * hkv * n_cross * dh * dh * c_el
    topo_b = nl * (n_nodes * 32 + config.max_seq_len * 8)
    kv_total_b = kv_raw + meta_b + cross_b + topo_b

    dense_mlp_b = dense_swiglu_p * bpe
    is_qwen25_7b = (
        config.num_layers == QWEN25_7B_N_LAYERS
        and config.d_model == QWEN25_7B_D_MODEL
        and config.d_ff_dense == QWEN25_7B_D_FF
        and config.max_seq_len == 32_768
    )
    if is_qwen25_7b:
        fixed_b = QWEN25_7B_OTHER_ACTIVE_BYTES + QWEN25_7B_DENSE_KV_32K_BYTES
    else:
        embed_b = config.vocab_size * config.d_model * bpe
        fixed_b = max(0, config.non_swiglu_params * bpe - embed_b) + kv_total_b
    ng_feat = config.ngram_num_heads * config.ngram_embed_dim
    ngram_active_b = (ng_feat + config.d_model * ng_feat) * bpe if config.enable_ngram_memory else 0
    aux_active_b = student_aux_b + ngram_active_b
    bw_ledger = compute_moe_bandwidth_ledger_v80(
        mlp_bytes=dense_mlp_b,
        fixed_bytes=fixed_b,
        rho_active=config.rho_active_vs_dense,
        aux_bytes=aux_active_b,
    )

    # Honest simultaneous GPU peak VRAM across all 5 lifecycle stages (R2-P0-1 + R3-P0-1(c)!)
    hadamard_vo_b = (
        nl * (config.num_kv_heads + config.num_q_heads) * dh * config.d_model * bpe if config.apply_hadamard else 0
    )
    backup_on_gpu_b = 0 if config.restore_backup_device == "cpu" else (dense_mlp_b + hadamard_vo_b)
    one_dense_mlp_b = 3 * config.d_model * config.d_ff_dense * bpe
    student_moe_b = student_moe_p * bpe
    cal_act_b = 3 * int(cal_batch_size) * int(cal_seq_len) * config.d_model * max(bpe, 4)
    # Partition FP64 workspace + Layer-0 collector/partition overhead (~413 MB at 7B)
    partition_fp64_b = 5 * config.w_keep * config.d_model * 8 + one_dense_mlp_b
    # Eager PyTorch 2.16 MTP FP64 scratch: w64 (8B) + abs(w64) (8B) + 3x bool masks (3B) = 19 B/elem
    mtp_fp64_b = (config.vocab_size * config.d_model * 19) if config.enable_mtp_head else 0
    # During MTP fit on CUDA with restore_backup_device=="cpu", moe_layers temporarily offload to CPU RAM!
    mtp_resident_b = (student_total_b - student_moe_b) if config.restore_backup_device == "cpu" else student_total_b
    stage_dense_load_b = dense_total_b + cal_act_b + _RUNTIME_OVERHEAD_BYTES
    stage_construct_b = (
        max(dense_total_b, student_total_b + one_dense_mlp_b)
        + backup_on_gpu_b
        + partition_fp64_b
        + cal_act_b
        + _RUNTIME_OVERHEAD_BYTES
    )
    stage_mtp_fit_b = mtp_resident_b + backup_on_gpu_b + mtp_fp64_b + cal_act_b + _RUNTIME_OVERHEAD_BYTES
    stage_decode_b = student_total_b + backup_on_gpu_b + kv_total_b + _RUNTIME_OVERHEAD_BYTES
    # Incremental restore frees N-gram/MTP first and swaps 1 MLP layer at a time (no simultaneous dense+MoE!)
    stage_restore_b = (
        max(dense_total_b, student_total_b)
        + one_dense_mlp_b
        + (hadamard_vo_b if config.restore_backup_device == "cpu" else 0)
        + backup_on_gpu_b
        + _RUNTIME_OVERHEAD_BYTES
    )
    stage_peaks = {
        "dense_load_bytes": stage_dense_load_b,
        "moe_construct_peak_bytes": stage_construct_b,
        "mtp_fit_peak_bytes": stage_mtp_fit_b,
        "cached_decode_peak_bytes": stage_decode_b,
        "incremental_restore_peak_bytes": stage_restore_b,
    }
    est_peak = max(stage_peaks.values())
    admitted = bool(est_peak <= config.l4_cap_bytes)
    l4_adm = {
        "admitted": admitted,
        "estimated_peak_bytes": est_peak,
        "cap_bytes": int(config.l4_cap_bytes),
        "device_total_bytes": int(config.l4_total_bytes),
        "headroom_bytes": int(config.l4_total_bytes) - est_peak,
        "restore_backup_device": config.restore_backup_device,
        "backup_on_gpu_bytes": backup_on_gpu_b,
        "stage_peaks_bytes": stage_peaks,
        "reason": "admitted" if admitted else f"peak_bytes={est_peak} exceeds cap_bytes={config.l4_cap_bytes}",
    }

    return Step1ParamAndVramLedgerV80(
        dense_total_params=dense_total_p,
        dense_swiglu_params=dense_swiglu_p,
        dense_total_bytes=dense_total_b,
        student_non_swiglu_params=config.non_swiglu_params,
        student_moe_swiglu_params=student_moe_p,
        student_router_and_bg_params=student_aux_p,
        student_ngram_params=student_ngram_p,
        student_mtp_params=student_mtp_p,
        student_total_params=student_total_p,
        student_total_bytes=student_total_b,
        param_reduction_ratio=float(dense_total_p - student_total_p) / float(max(1, dense_total_p)),
        active_mlp_width=config.active_mlp_width,
        rho_active_vs_dense=config.rho_active_vs_dense,
        moe_bandwidth_ledger=bw_ledger,
        dyadic_kv_state_bytes=kv_total_b,
        stage_peak_vram_bytes=stage_peaks,
        l4_admission=l4_adm,
        fits_l4_24gb=admitted,
    )
