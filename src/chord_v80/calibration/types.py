# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration, token batch, stage coverage, audit, and bundle dataclasses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
from torch import Tensor

from chord_v80.calibration.catalogue import CalibrationAxisSpec, validate_axes_catalogue_v80
from chord_v80.calibration.constants import (
    _MAX_VALID_SEED,
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    CANONICAL_HUBS_V80,
    _canonicalize_device_v80,
    _check_bool,
    _check_float,
    _check_int,
)


@dataclass(frozen=True)
class UniversalCalibrationConfigV80:
    """Configuration for the Universal Calibration & Evaluation Coverage Builder (`§4.2.2`)."""

    hub_name: str
    hidden_size: int
    vocab_size: int
    ops_length: int

    device: str = "cuda"
    seed: int = 20261219

    ridge_mu: float = 1e-3
    innovation_delta: float = 0.05
    feature_norm_bound: float = 1.0
    max_tail_fraction: float = 0.05

    min_rows_per_cell: int = 64
    max_selected_feature_rows: int = 8192
    max_context_tokens: int = 8192

    stage_ids: tuple[int, ...] | None = None
    candidate_chunk_size: int = 256
    context_chunk_size: int = 128
    vocab_chunk_size: int = 4096
    refresh_every: int = 256

    spectral_rank_cap: int | None = None
    jacobi_sweeps: int | None = None
    eig_residual_tol: float = 1e-6
    eig_orth_tol: float = 1e-6
    inverse_residual_tol: float = 1e-8
    max_condition_bound: float = 1e10

    vocab_multiplier_max: float = 4.0
    behavior_multiplier_max: float = 4.0
    spectral_multiplier_max: float | None = None
    spectral_additive_max: float | None = None

    exposure_floors: tuple[float, ...] = ()
    probability_floors: tuple[float, ...] = ()
    required_behavior_ids: tuple[int, ...] = ()
    required_transition_ids: tuple[int, ...] = ()

    hedge_rounds: int = 32
    hedge_eta: float | None = None
    hedge_loss_bound: float | None = None
    hedge_oracle_epsilon: float = 0.0

    split_salt: str = "chord-v80-calibration-v1"
    split_modulus: int = 10000
    cal_cut: int = 8000
    val_cut: int = 9000

    rollout_max_new_tokens: int = 256
    rollout_mode: Literal["greedy", "sample"] = "sample"
    rollout_temperature: float = 1.0

    require_all_cells: bool = True
    require_full_stage_audit: bool = True
    require_probability_floors: bool = False
    require_local_certificate: bool = False

    matrix_ledger_cap_bytes: int = 1 << 30
    workspace_cap_bytes: int | None = None

    model_revision: str | None = None
    tokenizer_revision: str | None = None

    self_test_only: bool = False

    def resolved_device(self) -> torch.device:
        return _canonicalize_device_v80(self.device)

    def resolved_stage_ids(self) -> tuple[int, ...]:
        if self.stage_ids is None:
            return tuple(range(self.ops_length + 1))
        return tuple(self.stage_ids)

    def resolved_spectral_rank_cap(self) -> int:
        if self.spectral_rank_cap is not None:
            return self.spectral_rank_cap
        return (19 * self.hidden_size + 19) // 20

    def is_canonical_hub_exact(self) -> bool:
        spec = CANONICAL_HUBS_V80.get(self.hub_name)
        if spec is None:
            return False
        return (
            self.hidden_size == spec.hidden_size
            and self.vocab_size == spec.vocab_size
            and self.ops_length == spec.ops_length
        )

    def validate(
        self,
        *,
        axes: Sequence[CalibrationAxisSpec] | None = None,
        cluster_sizes: Sequence[int] | None = None,
    ) -> None:
        """Fail-closed validation of ALL structural, numerical, split, floor, and device constraints (`§4.2.3`)."""
        if not isinstance(self.hub_name, str) or not self.hub_name.strip():
            raise ValueError("hub_name must be a non-empty string")
        d = _check_int(self.hidden_size, "hidden_size", min_val=1)
        v = _check_int(self.vocab_size, "vocab_size", min_val=2)
        ops_l = _check_int(self.ops_length, "ops_length", min_val=0)
        _check_int(self.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
        _check_bool(self.self_test_only, "self_test_only")
        _check_bool(self.require_all_cells, "require_all_cells")
        _check_bool(self.require_full_stage_audit, "require_full_stage_audit")
        _check_bool(self.require_probability_floors, "require_probability_floors")
        _check_bool(self.require_local_certificate, "require_local_certificate")

        # Production GPU-purity device gate (`#666`)
        dev = torch.device(self.device)
        if dev.type != "cuda" and not self.self_test_only:
            raise ValueError(
                f"Production execution requires a CUDA device (`#666`); got device={self.device!r} "
                f"with self_test_only=False"
            )

        # Canonical Hub dimension match check in production when a canonical Hub name is requested
        if self.hub_name in CANONICAL_HUBS_V80 and not self.self_test_only:
            spec = CANONICAL_HUBS_V80[self.hub_name]
            if (d, v, ops_l) != (spec.hidden_size, spec.vocab_size, spec.ops_length):
                raise ValueError(
                    f"Canonical hub {self.hub_name!r} requires (d={spec.hidden_size}, V={spec.vocab_size}, "
                    f"ops_length={spec.ops_length}), got ({d}, {v}, {ops_l})"
                )

        _check_float(self.ridge_mu, "ridge_mu", min_val=0.0, strict_min=True)
        _check_float(self.innovation_delta, "innovation_delta", min_val=0.0, strict_min=True)
        _check_float(self.feature_norm_bound, "feature_norm_bound", min_val=0.0, strict_min=True)
        _check_float(self.max_tail_fraction, "max_tail_fraction", min_val=0.0, max_val=0.05)

        min_rows = _check_int(self.min_rows_per_cell, "min_rows_per_cell", min_val=1)
        max_rows = _check_int(self.max_selected_feature_rows, "max_selected_feature_rows", min_val=1)
        _check_int(self.max_context_tokens, "max_context_tokens", min_val=2)
        _check_int(self.candidate_chunk_size, "candidate_chunk_size", min_val=1)
        _check_int(self.context_chunk_size, "context_chunk_size", min_val=1)
        _check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=v - 1)
        _check_int(self.refresh_every, "refresh_every", min_val=1)

        if self.spectral_rank_cap is not None:
            _check_int(self.spectral_rank_cap, "spectral_rank_cap", min_val=1, max_val=d)
        if self.jacobi_sweeps is not None:
            _check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1)
        _check_float(self.eig_residual_tol, "eig_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.eig_orth_tol, "eig_orth_tol", min_val=0.0, strict_min=True)
        _check_float(self.inverse_residual_tol, "inverse_residual_tol", min_val=0.0, strict_min=True)
        _check_float(self.max_condition_bound, "max_condition_bound", min_val=1.0)

        _check_float(self.vocab_multiplier_max, "vocab_multiplier_max", min_val=1.0)
        _check_float(self.behavior_multiplier_max, "behavior_multiplier_max", min_val=1.0)
        if self.spectral_multiplier_max is not None:
            _check_float(self.spectral_multiplier_max, "spectral_multiplier_max", min_val=0.0, strict_min=True)
        if self.spectral_additive_max is not None:
            _check_float(self.spectral_additive_max, "spectral_additive_max", min_val=0.0)

        _check_int(self.hedge_rounds, "hedge_rounds", min_val=1)
        if self.hedge_eta is not None:
            _check_float(self.hedge_eta, "hedge_eta", min_val=0.0, strict_min=True)
        if self.hedge_loss_bound is not None:
            _check_float(self.hedge_loss_bound, "hedge_loss_bound", min_val=0.0, strict_min=True)
        _check_float(self.hedge_oracle_epsilon, "hedge_oracle_epsilon", min_val=0.0)

        if not isinstance(self.split_salt, str) or not self.split_salt:
            raise ValueError("split_salt must be a non-empty string")
        mod = _check_int(self.split_modulus, "split_modulus", min_val=3)
        c_cut = _check_int(self.cal_cut, "cal_cut", min_val=1, max_val=mod - 2)
        _check_int(self.val_cut, "val_cut", min_val=c_cut + 1, max_val=mod - 1)

        _check_int(self.rollout_max_new_tokens, "rollout_max_new_tokens", min_val=1)
        if self.rollout_mode not in ("greedy", "sample"):
            raise ValueError(f"rollout_mode must be 'greedy' or 'sample', got {self.rollout_mode!r}")
        _check_float(self.rollout_temperature, "rollout_temperature", min_val=0.0, strict_min=True)

        cap_b = _check_int(self.matrix_ledger_cap_bytes, "matrix_ledger_cap_bytes", min_val=1)
        if 32 * d * d > cap_b:
            raise ValueError(f"Four FP64 [d,d] matrices ({32 * d * d} bytes) exceed matrix_ledger_cap_bytes ({cap_b})")
        if self.workspace_cap_bytes is not None:
            ws_b = _check_int(self.workspace_cap_bytes, "workspace_cap_bytes", min_val=1)
            if 32 * d * d > ws_b:
                raise ValueError(
                    f"Single-stage FP64 4-matrix workspace ({32 * d * d} bytes) exceeds workspace_cap_bytes ({ws_b})"
                )

        # Stage IDs validation (unique, in [0, ops_length], full stage coverage check)
        if self.stage_ids is not None:
            seen_s: set[int] = set()
            for idx, sid in enumerate(self.stage_ids):
                s_int = _check_int(sid, f"stage_ids[{idx}]", min_val=0, max_val=ops_l)
                if s_int in seen_s:
                    raise ValueError(f"Duplicate stage_id {s_int} in stage_ids")
                seen_s.add(s_int)
            if not seen_s:
                raise ValueError("stage_ids must be non-empty when supplied")
            if self.require_full_stage_audit and len(seen_s) != ops_l + 1:
                raise ValueError(
                    f"require_full_stage_audit=True requires all {ops_l + 1} stages [0..{ops_l}], "
                    f"got {len(seen_s)} stage_ids"
                )

        # Exposure floor feasibility (`sum gamma_j <= 1`, each strictly positive when configured)
        if self.exposure_floors:
            e_sum = 0.0
            for idx, g_val in enumerate(self.exposure_floors):
                gv = _check_float(g_val, f"exposure_floors[{idx}]", min_val=0.0, max_val=1.0, strict_min=True)
                e_sum += gv
            if e_sum > 1.0 + 1e-9:
                raise ValueError(f"exposure_floors sum ({e_sum}) > 1.0 (infeasible)")

        # Student tokenwise probability-floor feasibility under Eq. (1.7): sum_j |C_j| * beta_j <= 1!
        if self.probability_floors:
            for idx, b_val in enumerate(self.probability_floors):
                _check_float(b_val, f"probability_floors[{idx}]", min_val=0.0, max_val=1.0, strict_min=True)
            if cluster_sizes is not None:
                if len(self.probability_floors) != len(cluster_sizes):
                    raise ValueError(
                        f"len(probability_floors)={len(self.probability_floors)} != "
                        f"len(cluster_sizes)={len(cluster_sizes)}"
                    )
                pf_sum = sum(int(sz) * float(bf) for sz, bf in zip(cluster_sizes, self.probability_floors, strict=True))
                if pf_sum > 1.0 + 1e-12:
                    raise ValueError(
                        f"Infeasible student probability_floors under Eq. (1.7): "
                        f"sum_j |C_j| * beta_j = {pf_sum:.6g} > 1.0"
                    )
        elif self.require_probability_floors:
            raise ValueError("require_probability_floors=True requires non-empty probability_floors")

        for idx, bid in enumerate(self.required_behavior_ids):
            _check_int(bid, f"required_behavior_ids[{idx}]", min_val=0, max_val=len(CANONICAL_BEHAVIOR_STATES_V80) - 1)
        for idx, tid in enumerate(self.required_transition_ids):
            _check_int(
                tid, f"required_transition_ids[{idx}]", min_val=0, max_val=len(CANONICAL_BEHAVIOR_TRANSITIONS_V80) - 1
            )

        if axes is not None:
            val_axes = validate_axes_catalogue_v80(axes)
            req_rows = sum(ax.min_feature_rows for ax in val_axes if ax.required)
            if self.require_all_cells and req_rows > max_rows:
                raise ValueError(f"Required cell floor rows ({req_rows}) exceed max_selected_feature_rows ({max_rows})")
            _ = min_rows


@dataclass(frozen=True)
class CalibrationTokenBatchV80:
    """Context-preserving packed token batch (`§4.3.1`)."""

    input_ids: Tensor  # [B, T] int64
    doc_ids: Tensor  # [B, T] int64
    attention_mask: Tensor  # [B, T] bool
    score_mask: Tensor  # [B, T-1] bool
    cell_ids: Tensor  # [B, T] int64
    behavior_ids: Tensor  # [B, T] int64
    record_ids: tuple[str, ...]
    has_padding: bool = True
    valid_token_count: int | None = None

    def validate(self, vocab_size: int | None = None) -> None:
        if self.input_ids.ndim != 2 or self.input_ids.dtype != torch.int64:
            raise ValueError(
                f"input_ids must be [B, T] int64, got {tuple(self.input_ids.shape)} {self.input_ids.dtype}"
            )
        bsz, seqlen = int(self.input_ids.shape[0]), int(self.input_ids.shape[1])
        if bsz < 1 or seqlen < 2:
            raise ValueError(f"CalibrationTokenBatchV80 requires B>=1, T>=2; got ({bsz}, {seqlen})")
        for nm, t, dt, shp in (
            ("doc_ids", self.doc_ids, torch.int64, (bsz, seqlen)),
            ("attention_mask", self.attention_mask, torch.bool, (bsz, seqlen)),
            ("score_mask", self.score_mask, torch.bool, (bsz, seqlen - 1)),
            ("cell_ids", self.cell_ids, torch.int64, (bsz, seqlen)),
            ("behavior_ids", self.behavior_ids, torch.int64, (bsz, seqlen)),
        ):
            if tuple(int(s) for s in t.shape) != shp or t.dtype != dt:
                raise ValueError(f"{nm} must be {shp} {dt}, got {tuple(t.shape)} {t.dtype}")
            if t.device != self.input_ids.device:
                raise ValueError(f"{nm} device {t.device} != input_ids device {self.input_ids.device}")
        if vocab_size is not None and type(self.input_ids) is torch.Tensor and self.input_ids.device.type == "cpu":
            if bool(((self.input_ids < 0) | (self.input_ids >= vocab_size)).any().item()):
                raise ValueError(f"input_ids out of range [0, {vocab_size - 1}]")


@dataclass(frozen=True)
class StageCoverageV80:
    """Pure-device spectral & Mahalanobis coverage diagnostics for one Hub stage (`§4.3.2`)."""

    stage_id: int
    n_selected: Tensor
    weight_sum: Tensor
    log_det: Tensor
    log_gain: Tensor
    potential_upper: Tensor
    max_lev: Tensor
    high_innovation_count: Tensor
    inverse_residual: Tensor
    condition_bound: Tensor
    kappa_est: Tensor
    spectral_95_rank: Tensor
    retained_rank: Tensor
    trace_total: Tensor
    tail_trace: Tensor
    tail_fraction: Tensor
    additive_allowance: Tensor
    eig_residual: Tensor
    eig_orth_error: Tensor
    numerical_ok: Tensor
    coverage_ok: Tensor
    raw_information_mu: Tensor | None = None
    normalized_mu: Tensor | None = None
    normalized_max_lev: Tensor | None = None
    candidate_pool_exhausted: Tensor | None = None
    kappa_upper: Tensor | None = None
    spectral_slack_allowance: Tensor | None = None
    dom_verified: Tensor | None = None
    audited_cal_gram_trace: Tensor | None = None
    audited_cal_gram_frob_sq: Tensor | None = None
    audited_cal_gram_proj: Tensor | None = None
    audited_target_gram_frob_sq: Tensor | None = None
    audited_target_gram_proj: Tensor | None = None


@dataclass(frozen=True)
class CalibrationCoverageAuditV80:
    """Four-level calibration coverage audit (`§4.3.3`): keeps structural, coverage,
    execution-level KL, and functional evidence strictly separate."""

    vocab_cal_mass: Tensor
    vocab_target_mass: Tensor
    behavior_cal_mass: Tensor
    behavior_target_mass: Tensor

    vocab_ratio: Tensor
    behavior_ratio: Tensor

    cell_counts: Tensor
    exposure_floor_ok: Tensor
    probability_floor_ok: Tensor | None

    vocabulary_ok: Tensor
    behavioral_ok: Tensor
    spectral_ok: Tensor
    numerical_ok: Tensor

    stage_reports: tuple[StageCoverageV80, ...]

    local_ok: Tensor | None
    diameter_ok: Tensor | None
    source_budget: Tensor | None
    terminal_kl_upper: Tensor | None

    hedge_certificate_ok: Tensor | None
    split_disjoint: bool

    coverage_ok: Tensor
    execution_certificate_ok: Tensor | None
    phase: Literal["design", "validation", "frozen_eval"] = "design"
    student_prob_floor_bound: Tensor | None = None
    student_direct_bregman_kl: Tensor | None = None
    regime_cell_counts: Tensor | None = None
    selected_cell_counts: Tensor | None = None
    required_cells_ok: Tensor | None = None
    behavior_cal_transition_counts: Tensor | None = None
    behavior_target_transition_counts: Tensor | None = None
    behavior_transition_ratio: Tensor | None = None
    split_disjoint_ok: Tensor | None = None


@dataclass(frozen=True)
class UniversalCalibrationBundleV80:
    """Frozen orchestration bundle with consumer-native views and provenance (`§4.3.4`)."""

    cfg: UniversalCalibrationConfigV80
    axes: tuple[CalibrationAxisSpec, ...]

    cal_train_ids: Tensor
    cal_val_ids: Tensor
    test_ids: Tensor

    cal_train_doc_ids: Tensor
    cal_val_doc_ids: Tensor
    test_doc_ids: Tensor

    cal_batches: Mapping[str, tuple[CalibrationTokenBatchV80, ...]]
    val_batches: Mapping[str, tuple[CalibrationTokenBatchV80, ...]]
    eval_batches: Mapping[str, tuple[CalibrationTokenBatchV80, ...]]

    test_batches: Mapping[str, tuple[Mapping[str, Tensor], ...]]

    niah_probes: tuple[Any, ...]
    retrieval_probes: tuple[Any, ...]
    functional_tasks: tuple[Mapping[str, Any], ...]

    calibration_code_texts: tuple[str, ...]

    vocab_taxonomy: Any
    domain_names: tuple[str, ...]
    domain_weights: Tensor
    cell_weights: Tensor

    selected_record_ids: tuple[str, ...]
    split_manifest: Mapping[str, Any]
    provenance: Mapping[str, Any]

    audit: CalibrationCoverageAuditV80
    selected_feature_mask: Tensor | None = None
    selected_feature_indices: Tensor | None = None
    selected_feature_masks_by_stage: Mapping[int, Tensor] | None = None
    selected_feature_indices_by_stage: Mapping[int, Tensor] | None = None
    selection_numerical_ok_by_stage: Mapping[int, Tensor] | None = None
    selected_record_mask: Tensor | None = None
    ref_batches: tuple[CalibrationTokenBatchV80, ...] = ()
    rollout_cal_behavior_counts: Tensor | None = None
    rollout_cal_transition_counts: Tensor | None = None
    rollout_valid_ok: Tensor | None = None
    rollout_token_disjoint: bool = True
    rollout_token_disjoint_ok: Tensor | None = None
    eval_record_texts: tuple[str, ...] = ()


class StageFeatureProviderV80(Protocol):
    def __call__(self, stage_id: int, batch: CalibrationTokenBatchV80) -> Tensor: ...


class TeacherRolloutProviderV80(Protocol):
    def __call__(
        self,
        batch: CalibrationTokenBatchV80,
        *,
        max_new_tokens: int,
        mode: str,
        temperature: float,
        generator: torch.Generator,
    ) -> Mapping[str, Tensor]: ...
