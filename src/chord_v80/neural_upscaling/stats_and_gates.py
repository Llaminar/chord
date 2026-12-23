# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Cluster-level stratified bootstrap & fail-closed preregistered evaluation gates (§10, R9-07/R9-10)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.neural_upscaling.bootstrap_ops import (
    _INT_DTYPES,
    _stratified_cluster_bootstrap_device_v80,
    gpu_stratified_cluster_bootstrap_v80,
    stratified_cluster_means_device_v80,
)

__all__ = [
    "_INT_DTYPES",
    "_stratified_cluster_bootstrap_device_v80",
    "authenticate_live_evidence_v80",
    "compute_equal_problem_stratum_weights_v80",
    "compute_equal_stratum_weights_v80",
    "evaluate_upscaling_gates_v80",
    "gpu_stratified_cluster_bootstrap_v80",
    "stratified_cluster_means_device_v80",
]

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_BAD_PROV_TOKENS: tuple[str, ...] = ("synthetic", "mini", "mock", "dummy")
_LIVE_EXEC_TOKENS_V80: dict[str, dict[str, Any]] = {}


def _is_valid_digest_v80(val: Any) -> bool:
    return type(val) is str and _HEX64_RE.match(val) is not None and len(set(val)) >= 4


def _is_clean_prov_str_v80(val: Any) -> bool:
    return type(val) is str and bool(val.strip()) and not any(tok in val.lower() for tok in _BAD_PROV_TOKENS)


def _is_fin_num_v80(val: Any) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _canonical_gate_panel_sha256_v80(
    composite_task_diff_lcb: Any,
    protected_vs_direct_lcbs: Any,
    protected_vs_dense_lcbs: Any,
    closed_book_vs_direct_lcb: Any,
    calibration_increase_ucb: Any,
) -> str | None:
    """Compute canonical SHA-256 over the 5 locked capability-panel gate metrics (binds verifier to gate, R9-07!)."""
    if not (
        _is_fin_num_v80(composite_task_diff_lcb)
        and _is_fin_num_v80(closed_book_vs_direct_lcb)
        and _is_fin_num_v80(calibration_increase_ucb)
        and isinstance(protected_vs_direct_lcbs, Mapping)
        and isinstance(protected_vs_dense_lcbs, Mapping)
        and len(protected_vs_direct_lcbs) > 0
        and len(protected_vs_dense_lcbs) > 0
        and all(type(k) is str and _is_fin_num_v80(v) for k, v in protected_vs_direct_lcbs.items())
        and all(type(k) is str and _is_fin_num_v80(v) for k, v in protected_vs_dense_lcbs.items())
    ):
        return None
    payload = {
        "composite_task_diff_lcb": float(composite_task_diff_lcb),
        "protected_vs_direct_lcbs": {str(k): float(v) for k, v in protected_vs_direct_lcbs.items()},
        "protected_vs_dense_lcbs": {str(k): float(v) for k, v in protected_vs_dense_lcbs.items()},
        "closed_book_vs_direct_lcb": float(closed_book_vs_direct_lcb),
        "calibration_increase_ucb": float(calibration_increase_ucb),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _provenance_core_valid_v80(
    *,
    model_id: Any,
    revision: Any,
    manifest_sha256: Any,
    split_sha256: Any,
    vocab_size: Any,
    d_model: Any,
    n_layers: Any,
) -> bool:
    """Shared geometry & provenance predicate ensuring minting, verifier & gate never disagree (R8-05/R9-07!)."""
    counts_ok = all(type(n) is int for n in (vocab_size, d_model, n_layers))
    geom_ok = counts_ok and vocab_size >= 32_000 and d_model >= 1024 and n_layers >= 16
    mid_ok = _is_clean_prov_str_v80(model_id) and _is_clean_prov_str_v80(revision)
    msha_ok = _is_valid_digest_v80(manifest_sha256)
    ssha_ok = (
        isinstance(split_sha256, Mapping)
        and set(split_sha256.keys()) == {"calibration", "validation", "evaluation"}
        and all(_is_valid_digest_v80(v) for v in split_sha256.values())
    )
    distinct_ok = (
        msha_ok
        and ssha_ok
        and len({manifest_sha256, split_sha256["calibration"], split_sha256["validation"], split_sha256["evaluation"]})
        == 4
    )
    return bool(geom_ok and mid_ok and distinct_ok)


def _mint_live_execution_token_v80(
    *,
    model_id: str,
    revision: str,
    manifest_sha256: str,
    split_sha256: Mapping[str, str],
    vocab_size: int,
    d_model: int,
    n_layers: int,
    post_tokenization_quotas_satisfied: bool,
    corpus_disjoint_ok: bool,
    ozaki_fp64_env_ok: bool,
) -> str | None:
    """Mint an in-process attestation token ONLY on genuine live CUDA + Ozaki + full provenance (R6-04/R9-07)."""
    if (
        not torch.cuda.is_available()
        or os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") != "1"
        or os.environ.get("CUBLAS_EMULATION_STRATEGY") != "performant"
        or post_tokenization_quotas_satisfied is not True
        or corpus_disjoint_ok is not True
        or ozaki_fp64_env_ok is not True
        or not _provenance_core_valid_v80(
            model_id=model_id,
            revision=revision,
            manifest_sha256=manifest_sha256,
            split_sha256=split_sha256,
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
        )
    ):
        return None
    token = secrets.token_hex(32)
    if len(_LIVE_EXEC_TOKENS_V80) >= 64:
        _LIVE_EXEC_TOKENS_V80.pop(next(iter(_LIVE_EXEC_TOKENS_V80)))
    _LIVE_EXEC_TOKENS_V80[token] = {
        "model_id": str(model_id),
        "revision": str(revision),
        "manifest_sha256": str(manifest_sha256),
        "split_sha256": {str(k): str(v) for k, v in split_sha256.items()},
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "verified_ok": False,
        "verified_panel_sha256": None,
        "verified_eval_clusters": None,
        "verified_eval_strata": None,
    }
    return token


def _req_finite_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    return float(val)


def _req_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def authenticate_live_evidence_v80(
    *,
    synthetic_verification_only: bool,
    synthetic_model_detected: bool,
    device_type: str,
    cuda_available: bool,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_eval_clusters: int,
    n_eval_strata: int,
    capability_panel_metrics: Mapping[str, Any] | None,
    live_evidence_provenance: Mapping[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Fail-closed live authenticity check bound to runtime CUDA, Ozaki env & in-process attestation (R6-04/R9-07)."""
    reasons: list[str] = []
    if (
        type(synthetic_verification_only) is not bool
        or type(synthetic_model_detected) is not bool
        or type(cuda_available) is not bool
    ):
        reasons.append("invalid_bool_control_type")
    elif synthetic_verification_only or synthetic_model_detected:
        reasons.append("synthetic_flag_or_model")
    if type(device_type) is not str or device_type != "cuda" or cuda_available is not True:
        reasons.append("non_cuda_execution")
    if not torch.cuda.is_available():
        reasons.append("runtime_cuda_unavailable")
    if (
        os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") != "1"
        or os.environ.get("CUBLAS_EMULATION_STRATEGY") != "performant"
    ):
        reasons.append("runtime_ozaki_env_inactive")

    counts_ok = all(type(n) is int for n in (vocab_size, d_model, n_layers, n_eval_clusters, n_eval_strata))
    if not counts_ok:
        reasons.append("invalid_integer_count")
    else:
        if vocab_size < 32_000 or d_model < 1024 or n_layers < 16:
            reasons.append("miniature_model_geometry")
        if n_eval_clusters < 1024 or n_eval_strata < 4:
            reasons.append("miniature_eval_panel")

    panel_valid = isinstance(capability_panel_metrics, Mapping) and len(capability_panel_metrics) > 0
    gate_panel_sha: str | None = None
    if not panel_valid:
        reasons.append("missing_capability_panel")
    elif capability_panel_metrics is not None:
        gate_panel_sha = _canonical_gate_panel_sha256_v80(
            capability_panel_metrics.get("composite_task_diff_lcb"),
            capability_panel_metrics.get("protected_vs_direct_lcbs"),
            capability_panel_metrics.get("protected_vs_dense_lcbs"),
            capability_panel_metrics.get("closed_book_vs_direct_lcb"),
            capability_panel_metrics.get("calibration_increase_ucb"),
        )
    att: dict[str, Any] | None = None
    if not isinstance(live_evidence_provenance, Mapping):
        reasons.append("missing_live_provenance")
    else:
        mid = live_evidence_provenance.get("model_id")
        rev = live_evidence_provenance.get("revision")
        msha = live_evidence_provenance.get("manifest_sha256")
        ssha = live_evidence_provenance.get("split_sha256")
        if not (_is_clean_prov_str_v80(mid) and _is_clean_prov_str_v80(rev)):
            reasons.append("invalid_model_provenance")
        msha_ok = _is_valid_digest_v80(msha)
        if not msha_ok:
            reasons.append("invalid_manifest_sha256")
        ssha_ok = (
            isinstance(ssha, Mapping)
            and set(ssha.keys()) == {"calibration", "validation", "evaluation"}
            and all(_is_valid_digest_v80(v) for v in ssha.values())
        )
        if not ssha_ok:
            reasons.append("invalid_split_sha256")
        elif msha_ok and len({msha, ssha["calibration"], ssha["validation"], ssha["evaluation"]}) != 4:
            reasons.append("duplicate_corpus_digests")
        if live_evidence_provenance.get("post_tokenization_quotas_satisfied") is not True:
            reasons.append("quotas_not_verified_post_tokenization")
        if live_evidence_provenance.get("corpus_disjoint_ok") is not True:
            reasons.append("corpus_disjointness_unverified")
        if live_evidence_provenance.get("ozaki_fp64_env_ok") is not True:
            reasons.append("ozaki_fp64_env_unverified")
        if panel_valid and capability_panel_metrics is not None:
            psha = live_evidence_provenance.get("capability_panel_sha256")
            try:
                exp_sha = hashlib.sha256(
                    json.dumps(capability_panel_metrics, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                        "utf-8"
                    )
                ).hexdigest()
            except (TypeError, ValueError):
                reasons.append("invalid_capability_panel")
            else:
                if gate_panel_sha is None:
                    reasons.append("invalid_capability_panel")
                if not _is_valid_digest_v80(psha) or psha != exp_sha:
                    reasons.append("capability_panel_sha256_mismatch")
        tok = live_evidence_provenance.get("runtime_attestation_token")
        att = _LIVE_EXEC_TOKENS_V80.get(tok) if type(tok) is str else None
        att_core_ok = att is not None and _provenance_core_valid_v80(
            model_id=att.get("model_id"),
            revision=att.get("revision"),
            manifest_sha256=att.get("manifest_sha256"),
            split_sha256=att.get("split_sha256"),
            vocab_size=att.get("vocab_size"),
            d_model=att.get("d_model"),
            n_layers=att.get("n_layers"),
        )
        if not (
            att is not None
            and att_core_ok
            and counts_ok
            and ssha_ok
            and att["model_id"] == mid
            and att["revision"] == rev
            and att["manifest_sha256"] == msha
            and att["split_sha256"] == dict(ssha)
            and att["vocab_size"] == vocab_size
            and att["d_model"] == d_model
            and att["n_layers"] == n_layers
        ):
            reasons.append("unverified_runtime_attestation")

    passed = len(reasons) == 0 and gate_panel_sha is not None
    # R9-07: Bind verifier outcome, canonical gate panel SHA & eval cluster/strata counts to token record!
    if att is not None:
        if passed:
            att["verified_ok"] = True
            att["verified_panel_sha256"] = gate_panel_sha
            att["verified_eval_clusters"] = int(n_eval_clusters)
            att["verified_eval_strata"] = int(n_eval_strata)
        else:
            att["verified_ok"] = False
            att["verified_panel_sha256"] = None
            att["verified_eval_clusters"] = None
            att["verified_eval_strata"] = None
    return passed, reasons


def evaluate_upscaling_gates_v80(
    *,
    three_way_matched: bool,
    kl_base: float,
    kl_direct: float,
    kl_cand: float,
    kl_cut_diff_ucb: float,
    kl_half_rec_lcb: float,
    composite_task_diff_lcb: float,
    protected_vs_direct_lcbs: Mapping[str, float],
    protected_vs_dense_lcbs: Mapping[str, float],
    closed_book_vs_direct_lcb: float,
    calibration_increase_ucb: float,
    solvers_ok: bool = True,
    integrity_ok: bool = True,
    synthetic_verification_only: bool = False,
    live_evidence_authenticated: bool = False,
    runtime_attestation_token: str | None = None,
    evidence_mode: str = "locked_capability_panel",
    required_protected_keys: Sequence[str] = ("scaffold", "world"),
    kl_cut_threshold: float = 0.05,
    kl_rec_threshold: float = 0.50,
    protected_direct_margin: float = -0.01,
    protected_dense_margin: float = -0.02,
    closed_book_margin: float = -0.02,
    calibration_max_increase: float = 0.01,
) -> dict[str, Any]:
    """Fail-closed evaluation of Astra §10 preregistered primary pass/kill rules (R9-07 verifier-bound!)."""
    matched_b = _req_strict_bool(three_way_matched, "three_way_matched")
    solvers_b = _req_strict_bool(solvers_ok, "solvers_ok")
    integrity_b = _req_strict_bool(integrity_ok, "integrity_ok")
    synth_b = _req_strict_bool(synthetic_verification_only, "synthetic_verification_only")
    auth_b = _req_strict_bool(live_evidence_authenticated, "live_evidence_authenticated")
    gate_panel_sha = _canonical_gate_panel_sha256_v80(
        composite_task_diff_lcb,
        protected_vs_direct_lcbs,
        protected_vs_dense_lcbs,
        closed_book_vs_direct_lcb,
        calibration_increase_ucb,
    )
    att_rec = _LIVE_EXEC_TOKENS_V80.get(runtime_attestation_token) if type(runtime_attestation_token) is str else None
    token_base_ok = (
        att_rec is not None
        and _provenance_core_valid_v80(
            model_id=att_rec.get("model_id"),
            revision=att_rec.get("revision"),
            manifest_sha256=att_rec.get("manifest_sha256"),
            split_sha256=att_rec.get("split_sha256"),
            vocab_size=att_rec.get("vocab_size"),
            d_model=att_rec.get("d_model"),
            n_layers=att_rec.get("n_layers"),
        )
        and att_rec.get("verified_ok") is True
        and type(att_rec.get("verified_eval_clusters")) is int
        and att_rec["verified_eval_clusters"] >= 1024
        and type(att_rec.get("verified_eval_strata")) is int
        and att_rec["verified_eval_strata"] >= 4
        and _is_valid_digest_v80(att_rec.get("verified_panel_sha256"))
        and bool(torch.cuda.is_available())
        and os.environ.get("CUBLAS_EMULATE_DOUBLE_PRECISION") == "1"
        and os.environ.get("CUBLAS_EMULATION_STRATEGY") == "performant"
    )
    token_panel_ok = bool(
        token_base_ok
        and gate_panel_sha is not None
        and att_rec is not None
        and att_rec.get("verified_panel_sha256") == gate_panel_sha
    )
    eff_auth_b = bool(auth_b and token_base_ok and token_panel_ok)
    req_prot = tuple(str(k) for k in required_protected_keys)
    if not req_prot:
        raise ValueError("required_protected_keys must be non-empty")
    if evidence_mode not in ("locked_capability_panel", "kl_only_synthetic"):
        raise ValueError(f"Unsupported evidence_mode={evidence_mode!r}")

    cut_thr = _req_finite_real(kl_cut_threshold, "kl_cut_threshold")
    rec_thr = _req_finite_real(kl_rec_threshold, "kl_rec_threshold")
    if not (0.0 < cut_thr < 1.0) or not (0.0 < rec_thr < 1.0):
        raise ValueError("kl_cut_threshold and kl_rec_threshold must lie strictly in (0, 1)")
    prot_d_m = _req_finite_real(protected_direct_margin, "protected_direct_margin")
    prot_p_m = _req_finite_real(protected_dense_margin, "protected_dense_margin")
    cb_m = _req_finite_real(closed_book_margin, "closed_book_margin")
    cal_max = _req_finite_real(calibration_max_increase, "calibration_max_increase")
    if cal_max < 0.0:
        raise ValueError("calibration_max_increase must be nonnegative")

    kls_fin = _is_fin_num_v80(kl_base) and _is_fin_num_v80(kl_direct) and _is_fin_num_v80(kl_cand)
    stats_fin = (
        _is_fin_num_v80(kl_cut_diff_ucb)
        and _is_fin_num_v80(kl_half_rec_lcb)
        and _is_fin_num_v80(composite_task_diff_lcb)
        and _is_fin_num_v80(closed_book_vs_direct_lcb)
        and _is_fin_num_v80(calibration_increase_ucb)
    )
    req_prot_set = set(req_prot)
    keys_d = set(protected_vs_direct_lcbs.keys())
    keys_p = set(protected_vs_dense_lcbs.keys())
    keys_aligned = keys_d == keys_p
    prot_d_nonempty = (
        keys_aligned
        and req_prot_set.issubset(keys_d)
        and all(_is_fin_num_v80(v) for v in protected_vs_direct_lcbs.values())
    )
    prot_p_nonempty = (
        keys_aligned
        and req_prot_set.issubset(keys_p)
        and all(_is_fin_num_v80(v) for v in protected_vs_dense_lcbs.values())
    )

    denom_ok = bool(kls_fin and float(kl_base) > 0.0 and float(kl_direct) > 0.0 and float(kl_cand) >= 0.0)
    r_kl_point: float | None = (1.0 - float(kl_cand) / float(kl_base)) if denom_ok else None
    rel_cut_vs_direct: float | None = ((float(kl_direct) - float(kl_cand)) / float(kl_direct)) if denom_ok else None

    kl_cut_pass = bool(
        denom_ok
        and stats_fin
        and rel_cut_vs_direct is not None
        and (rel_cut_vs_direct >= cut_thr)
        and (float(kl_cut_diff_ucb) < 0.0)
    )
    kl_rec_pass = bool(
        denom_ok and stats_fin and r_kl_point is not None and (r_kl_point > rec_thr) and (float(kl_half_rec_lcb) > 0.0)
    )
    comp_pass = bool(stats_fin and (float(composite_task_diff_lcb) > 0.0))
    prot_d_ok = bool(prot_d_nonempty and all(float(v) >= prot_d_m for v in protected_vs_direct_lcbs.values()))
    prot_p_ok = bool(prot_p_nonempty and all(float(v) >= prot_p_m for v in protected_vs_dense_lcbs.values()))
    cb_ok = bool(stats_fin and (float(closed_book_vs_direct_lcb) >= cb_m))
    cal_ok = bool(stats_fin and (float(calibration_increase_ucb) <= cal_max))
    panel_complete = evidence_mode == "locked_capability_panel"
    core_metrics_ok = bool(
        denom_ok
        and stats_fin
        and kl_cut_pass
        and kl_rec_pass
        and comp_pass
        and prot_d_ok
        and prot_p_ok
        and cb_ok
        and cal_ok
    )

    checks = {
        "three_way_budget_matched": matched_b,
        "all_solvers_ok": solvers_b,
        "pipeline_integrity_and_replay_ok": integrity_b,
        "non_synthetic_live_evidence": not synth_b,
        "live_evidence_authenticated": eff_auth_b,
        "locked_capability_panel_complete": panel_complete,
        "finite_and_positive_kl_denominators": denom_ok and stats_fin,
        "kl_cut_over_direct_ge_threshold": kl_cut_pass,
        "kl_recovery_of_base_gt_threshold": kl_rec_pass,
        "composite_reasoning_code_lcb_gt_0": comp_pass,
        "protected_noninferior_vs_direct": prot_d_ok,
        "protected_noninferior_vs_dense": prot_p_ok,
        "closed_book_noninferior_vs_direct": cb_ok,
        "calibration_error_within_bound": cal_ok,
    }
    passed = all(checks.values())
    failed_gates: Sequence[str] = [k for k, ok in checks.items() if not ok]
    if passed:
        verdict = "PASS"
    elif (not panel_complete) and matched_b and solvers_b and integrity_b:
        verdict = "INCOMPLETE_KL_ONLY_NO_CAPABILITY_PANEL"
    elif synth_b and matched_b and solvers_b and integrity_b:
        verdict = "INCOMPLETE_SYNTHETIC_VERIFICATION_ONLY"
    elif (
        ((not auth_b) or (not token_base_ok) or ((not token_panel_ok) and core_metrics_ok))
        and matched_b
        and solvers_b
        and integrity_b
    ):
        verdict = "INCOMPLETE_UNAUTHENTICATED_LIVE_EVIDENCE"
    else:
        verdict = "KILL_OR_INCONCLUSIVE"
    return {
        "passed": passed,
        "verdict": verdict,
        "evidence_mode": evidence_mode,
        "r_kl_point": r_kl_point,
        "rel_cut_vs_direct_point": rel_cut_vs_direct,
        "thresholds": {
            "kl_cut_threshold": cut_thr,
            "kl_rec_threshold": rec_thr,
            "protected_direct_margin": prot_d_m,
            "protected_dense_margin": prot_p_m,
            "closed_book_margin": cb_m,
            "calibration_max_increase": cal_max,
        },
        "checks": checks,
        "failed_gates": list(failed_gates),
    }


@torch.no_grad()
def compute_equal_stratum_weights_v80(strata_ids: Tensor) -> Tensor:
    """Compute FP64 normalized weights giving equal total mass to every present stratum in ``O(M)`` memory (R5-04)."""
    if strata_ids.ndim != 1 or int(strata_ids.numel()) == 0:
        raise ValueError("strata_ids must be a non-empty 1D tensor")
    m_rows, s = int(strata_ids.numel()), strata_ids.detach().to(dtype=torch.long)
    s_sorted, perm = torch.sort(s)
    is_new = torch.ones((m_rows,), device=s.device, dtype=torch.bool)
    if m_rows > 1:
        is_new[1:] = s_sorted[1:] != s_sorted[:-1]
    gid = torch.cumsum(is_new.to(dtype=torch.long), dim=0) - 1
    ones_f = torch.ones((m_rows,), device=s.device, dtype=torch.float64)
    counts = torch.zeros_like(ones_f).scatter_add_(0, gid, ones_f)
    inv_counts = torch.empty_like(ones_f).scatter_(0, perm, 1.0 / counts.gather(0, gid).clamp_min(1.0))
    return inv_counts / inv_counts.sum().clamp_min(1e-300)


@torch.no_grad()
def compute_equal_problem_stratum_weights_v80(strata_ids: Tensor, problem_ids: Tensor) -> Tensor:
    """Compute equal-problem-per-stratum FP64 weights in ``O(M)`` memory & zero host sync (R5-04/R5-06)."""
    if strata_ids.ndim != 1 or problem_ids.ndim != 1 or int(strata_ids.numel()) == 0:
        raise ValueError("strata_ids and problem_ids must be non-empty 1D tensors")
    m_rows = int(strata_ids.numel())
    if m_rows != int(problem_ids.numel()):
        raise ValueError("strata_ids and problem_ids must have identical length")
    s = strata_ids.detach().to(dtype=torch.long)
    dev, p = s.device, problem_ids.detach().to(device=s.device, dtype=torch.long)
    perm1 = torch.argsort(p, stable=True)
    perm = perm1.index_select(0, torch.argsort(s.index_select(0, perm1), stable=True))
    s_ord, p_ord = s.index_select(0, perm), p.index_select(0, perm)
    new_sp = torch.ones((m_rows,), device=dev, dtype=torch.bool)
    new_s = new_sp.clone()
    if m_rows > 1:
        diff_s = s_ord[1:] != s_ord[:-1]
        new_s[1:], new_sp[1:] = diff_s, diff_s | (p_ord[1:] != p_ord[:-1])
    sp_gid = torch.cumsum(new_sp.to(dtype=torch.long), dim=0) - 1
    s_gid = torch.cumsum(new_s.to(dtype=torch.long), dim=0) - 1
    ones_f = torch.ones((m_rows,), device=dev, dtype=torch.float64)
    tok_per_sp = torch.zeros_like(ones_f).scatter_add_(0, sp_gid, ones_f)
    prob_per_s = torch.zeros_like(ones_f).scatter_add_(0, s_gid, new_sp.to(dtype=torch.float64))
    raw_ord = 1.0 / (tok_per_sp.gather(0, sp_gid) * prob_per_s.gather(0, s_gid)).clamp_min(1.0)
    raw = torch.empty_like(raw_ord).scatter_(0, perm, raw_ord)
    return raw / raw.sum().clamp_min(1e-300)
