# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-device cluster bootstrap, exact observable estimators & locked 10-gate pass/kill evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.hub.run_provenance import validate_run_provenance_v80

__all__ = [
    "cluster_bootstrap_ci_v80",
    "estimate_recreation_observables_v80",
    "evaluate_blackbox_recreation_gates_v80",
]


def _req_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a strict bool, got {type(val).__name__}: {val!r}")
    return val


def _req_finite(val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fval = float(val)
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {fval}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fval}")
    return fval


def _req_pos_int(val: Any, name: str, *, min_val: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")
    return int(val)


_HEX64_RE_V80 = re.compile(r"\A[0-9a-f]{64}\Z")
_CUDA_DEV_RE_V80 = re.compile(r"\Acuda(?::([0-9]+))?\Z")
_SPLIT_ROLE_KIND_V80: dict[str, str] = {
    **dict.fromkeys(("heldout_eval", "eval_prompts", "fact_eval"), "eval"),
    **dict.fromkeys(("protected_eval", "protected_eval_prompts"), "prot"),
    **dict.fromkeys(("train", "train_prompts", "protected_train", "protected_train_prompts", "fact_train"), "train"),
    "eval_cluster_ids": "meta",
}
_PREREGISTERED_GATE_THRESHOLDS_V80: dict[str, float] = {
    "min_efficiency_80": 2.0,
    "min_efficiency_95": 4.0,
    "max_zipf_rel_err": 0.20,
    "max_zb_pred_err": 0.05,
    "min_retrieval_retention": 0.95,
    "max_protected_regression": 0.02,
    "max_seq_kl_ucb_95": 0.005,
}
_LIVE_EVAL_ATTESTATION_TOKENS_V80: dict[str, str] = {}
_LIVE_ATTESTATION_LOCK_V80 = threading.Lock()


def _evidence_attestation_digest_v80(
    evidence: Mapping[str, Any], *, thresholds: Mapping[str, float] | None = None
) -> str:
    """Compute canonical SHA-256 over evidence payload + locked gate thresholds (excluding token)."""
    payload: dict[str, Any] = dict(evidence)
    prov = payload.get("run_provenance")
    if isinstance(prov, Mapping):
        prov_c: dict[str, Any] = dict(prov)
        ext = prov_c.get("extra")
        if isinstance(ext, Mapping):
            prov_c["extra"] = {k: v for k, v in ext.items() if k != "live_eval_attestation_token"}
        payload["run_provenance"] = prov_c
    payload["_attested_gate_thresholds"] = dict(
        _PREREGISTERED_GATE_THRESHOLDS_V80 if thresholds is None else thresholds
    )
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _mint_live_eval_attestation_token_v80(
    evidence: Mapping[str, Any], *, thresholds: Mapping[str, float] | None = None
) -> str:
    """Mint an unforgeable single-use, payload+threshold-bound attestation token ONLY on active CUDA."""
    if not torch.cuda.is_available() or int(torch.cuda.device_count()) < 1:
        raise RuntimeError("Refusing to mint live capability evaluation attestation token without active CUDA GPU")
    digest = _evidence_attestation_digest_v80(evidence, thresholds=thresholds)
    token = secrets.token_hex(32)
    with _LIVE_ATTESTATION_LOCK_V80:
        _LIVE_EVAL_ATTESTATION_TOKENS_V80[token] = digest
    return token


def _parse_cuda_device_ordinal_v80(val: str) -> int:
    m = _CUDA_DEV_RE_V80.match(val.strip())
    if m is None:
        raise ValueError(f"live_certified provenance requires ASCII cuda[:<int>] device spec, got {val!r}")
    return 0 if m.group(1) is None else int(m.group(1))


def _validate_live_cli_argv_v80(argv_list: list[str], max_gpu_count: int) -> None:
    """Validate recorded live CLI argv against the package's exact argument parser & active GPU inventory."""
    from chord_v80.blackbox_recreation.cli import build_arg_parser_v80  # noqa: PLC0415

    if "--" in argv_list:
        raise ValueError(f"Refusing live_certified PASS on argv containing '--' separator: {argv_list!r}")
    if "--live-hf" not in argv_list:
        raise ValueError(f"live_certified provenance requires explicit '--live-hf' in argv, got {argv_list!r}")
    if any(tok.lower().startswith(("--smo", "--self")) for tok in argv_list):
        raise ValueError(f"Refusing live_certified PASS on smoke/self-test CLI argv={argv_list!r}")
    parsed = build_arg_parser_v80(raise_on_error=True).parse_args(argv_list)
    if not bool(parsed.live_hf) or bool(parsed.smoke) or bool(parsed.self_test):
        raise ValueError(f"live_certified provenance requires --live-hf mode, got {argv_list!r}")
    dev_vals: list[str] = []
    idx = 0
    while idx < len(argv_list):
        tok = argv_list[idx]
        if tok == "--device":
            dev_vals.append(argv_list[idx + 1])
            idx += 2
            continue
        if tok.startswith("--device="):
            dev_vals.append(tok.split("=", 1)[1])
        idx += 1
    if not dev_vals:
        raise ValueError(f"live_certified provenance requires explicit CUDA --device in argv, got {argv_list!r}")
    for d_spec in dev_vals:
        ord_i = _parse_cuda_device_ordinal_v80(d_spec)
        if ord_i < 0 or ord_i >= max_gpu_count:
            raise ValueError(f"live_certified CUDA device ordinal {ord_i} out of available gpu_count={max_gpu_count}")


def _validate_live_certified_provenance_v80(
    prov_raw: Mapping[str, Any], evidence: Mapping[str, Any], thresholds: Mapping[str, float]
) -> None:
    """Affirmatively validate live provenance, active CUDA inventory & atomic payload-bound token."""
    extra, runtime = prov_raw.get("extra"), prov_raw.get("runtime")
    if not isinstance(extra, Mapping) or not isinstance(runtime, Mapping):
        raise ValueError("live_certified provenance requires explicit extra and runtime Mappings")
    if type(runtime.get("cuda_available")) is not bool or runtime.get("cuda_available") is not True:
        raise ValueError("live_certified provenance requires strict bool runtime.cuda_available is True")
    gpu_cnt, gpu_name, gpu_vram = runtime.get("gpu_count"), runtime.get("gpu_name"), runtime.get("gpu_total_vram_bytes")
    if type(gpu_cnt) is not int or gpu_cnt < 1:
        raise ValueError(f"live_certified provenance requires int runtime.gpu_count >= 1, got {gpu_cnt!r}")
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        raise ValueError(f"live_certified provenance requires non-empty runtime.gpu_name, got {gpu_name!r}")
    if type(gpu_vram) is not int or gpu_vram <= 0:
        raise ValueError(f"live_certified provenance requires positive int gpu_total_vram_bytes, got {gpu_vram!r}")
    if not torch.cuda.is_available():
        raise ValueError("Refusing live_certified PASS on offline non-CUDA host runtime")
    active_gpus = int(torch.cuda.device_count())
    if active_gpus < 1 or gpu_cnt > active_gpus:
        raise ValueError(f"Recorded gpu_count={gpu_cnt} inconsistent with active gpu_count={active_gpus}")

    dataset_splits = prov_raw.get("dataset_splits")
    if not isinstance(dataset_splits, Mapping) or len(dataset_splits) < 2:
        raise ValueError("live_certified provenance requires distinct held-out eval & protected dataset_splits digests")
    by_role: dict[str, set[str]] = {"eval": set(), "prot": set(), "train": set(), "meta": set()}
    for s_name, s_hex in dataset_splits.items():
        if not isinstance(s_hex, str) or _HEX64_RE_V80.match(s_hex) is None or len(set(s_hex)) < 4:
            raise ValueError(f"Invalid non-trivial 64-hex digest for dataset_splits[{s_name!r}]")
        role = _SPLIT_ROLE_KIND_V80.get(str(s_name))
        if role is None:
            raise ValueError(f"Unrecognized or ambiguous dataset_splits role {s_name!r}")
        by_role[role].add(s_hex)
    if not by_role["eval"] or not by_role["prot"]:
        raise ValueError("live_certified provenance requires explicit held-out eval and protected eval content splits")
    role_sets = list(by_role.values())
    if any(not role_sets[i].isdisjoint(role_sets[j]) for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("live_certified provenance requires pairwise disjoint digests across all split roles")

    prov_model_id = str(prov_raw.get("model_id", "")).strip()
    if not prov_model_id or any(tok in prov_model_id.lower() for tok in ("synthetic", "mini", "mock", "dummy")):
        raise ValueError(f"Refusing live_certified PASS on synthetic/non-live model_id={prov_model_id!r}")
    m_rev, m_revs = prov_raw.get("model_revision"), prov_raw.get("model_revisions")
    has_single_rev = isinstance(m_rev, str) and bool(m_rev.strip())
    has_pair_revs = False
    if m_revs is not None and m_revs != {}:
        if (
            not isinstance(m_revs, Mapping)
            or not {"teacher", "student"}.issubset(set(m_revs.keys()))
            or not all(isinstance(v, str) and bool(v.strip()) for v in m_revs.values())
        ):
            raise ValueError(f"live_certified model_revisions requires teacher & student strings, got {m_revs!r}")
        has_pair_revs = True
    if not (has_single_rev or has_pair_revs):
        raise ValueError("live_certified provenance requires model_revision or teacher/student model_revisions")
    prov_argv = prov_raw.get("argv")
    if (
        not isinstance(prov_argv, Sequence)
        or isinstance(prov_argv, (str, bytes))
        or len(prov_argv) == 0
        or not all(isinstance(tok, str) for tok in prov_argv)
    ):
        raise ValueError(f"live_certified provenance requires non-empty string argv, got {prov_argv!r}")
    _validate_live_cli_argv_v80(list(prov_argv), min(gpu_cnt, active_gpus))
    if extra.get("mode") != "live_capability_eval" or extra.get("evaluation_mode") != "live_certified":
        raise ValueError("live_certified provenance requires extra.mode=='live_capability_eval' & 'live_certified'")
    if _req_strict_bool(extra.get("synthetic_verification_only"), "extra.synthetic_verification_only") is not False:
        raise ValueError("Contradictory nested run_provenance.extra.synthetic_verification_only")
    if _req_strict_bool(extra.get("integrity_verified"), "extra.integrity_verified") is not True:
        raise ValueError("live_certified provenance requires extra.integrity_verified is True")
    if _req_strict_bool(extra.get("splits_disjoint"), "extra.splits_disjoint") is not True:
        raise ValueError("live_certified provenance requires extra.splits_disjoint is True")
    att_tok = extra.get("live_eval_attestation_token")
    if not isinstance(att_tok, str):
        raise ValueError("Refusing live_certified PASS without verified live capability execution attestation token")
    expected_digest = _evidence_attestation_digest_v80(evidence, thresholds=thresholds)
    with _LIVE_ATTESTATION_LOCK_V80:
        stored = _LIVE_EVAL_ATTESTATION_TOKENS_V80.get(att_tok)
        if stored is None:
            raise ValueError(
                "Refusing live_certified PASS without verified live capability execution attestation token"
            )
        if stored != expected_digest:
            raise ValueError("Refusing live_certified PASS: attestation token does not match evidence payload digest")
        _LIVE_EVAL_ATTESTATION_TOKENS_V80.pop(att_tok)


@torch.no_grad()
def cluster_bootstrap_ci_v80(
    values: Tensor,
    cluster_ids: Tensor,
    *,
    n_resamples: int = 200,
    alpha: float = 0.05,
    seed: int = 2026,
    num_clusters: int | None = None,
) -> dict[str, Any]:
    """Pure-device overflow-safe cluster-level bootstrap CI (zero CPU ops, zero ``torch.unique``)."""
    if values.ndim != 1 or cluster_ids.ndim != 1 or int(values.shape[0]) != int(cluster_ids.shape[0]):
        raise ValueError("values and cluster_ids must be 1D tensors of matching length")
    n_obs = int(values.shape[0])
    if n_obs == 0:
        raise ValueError("values must be non-empty")
    if cluster_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cluster_ids must be int32/int64, got {cluster_ids.dtype}")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 10:
        raise ValueError(f"n_resamples must be int >= 10, got {n_resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")
    if num_clusters is not None and (
        isinstance(num_clusters, bool) or not isinstance(num_clusters, int) or num_clusters < 1
    ):
        raise ValueError(f"num_clusters must be None or positive int, got {num_clusters!r}")
    a_f = _req_finite(alpha, "alpha", min_val=1.0e-6, max_val=0.5)

    dev = values.device
    v64 = values.to(torch.float64)
    c_ids = cluster_ids.to(device=dev, dtype=torch.int64)
    # Keep ALL validation flags purely on-device (ZERO pre-computation or mid-graph host syncs!).
    fin_ok = torch.isfinite(v64).all()
    nonneg_ok = (c_ids >= 0).all()
    v_clean = torch.where(fin_ok, v64, torch.zeros_like(v64))
    c_clean = torch.where(nonneg_ok, c_ids, torch.zeros_like(c_ids))

    # Overflow-safe normalization BEFORE any summation (handles [1e308, 1e308] cleanly!).
    v_scale = v_clean.abs().amax()
    has_nz = v_scale > 0.0
    safe_vs = torch.where(has_nz, v_scale, torch.ones_like(v_scale))
    v_norm = v_clean / safe_vs

    # Pure-device cluster compression WITHOUT torch.unique OR mid-graph D2H host syncs!
    order = torch.argsort(c_clean, stable=True)
    c_sorted = c_clean.index_select(0, order)
    v_sorted = v_norm.index_select(0, order)
    is_new = torch.ones((n_obs,), device=dev, dtype=torch.int64)
    if n_obs > 1:
        is_new[1:] = (c_sorted[1:] != c_sorted[:-1]).to(torch.int64)
    dense_ids = torch.cumsum(is_new, dim=0) - 1
    k_t = dense_ids[-1] + 1

    sums = torch.zeros((n_obs,), device=dev, dtype=torch.float64)
    cnts = torch.zeros((n_obs,), device=dev, dtype=torch.float64)
    sums.scatter_add_(0, dense_ids, v_sorted)
    cnts.scatter_add_(0, dense_ids, torch.ones_like(v_sorted))
    c_range = torch.arange(n_obs, device=dev, dtype=torch.int64)
    valid_c = c_range < k_t
    k_f = k_t.to(torch.float64)
    point_t = (sums.sum() / float(n_obs)) * safe_vs
    # Pure-device deterministic splitmix64-style index generator (ZERO CPU randint / H2D / mid-graph D2H!).
    grid = torch.arange(n_resamples * n_obs, device=dev, dtype=torch.int64)
    h = (grid + int(seed) * 1_000_003 + 0x9E3779B9) * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407
    h = torch.bitwise_xor(h, torch.bitwise_right_shift(h, 30)) * 2_246_822_519
    h = torch.bitwise_xor(h, torch.bitwise_right_shift(h, 27))
    idx = torch.remainder(h.abs(), k_t).reshape(n_resamples, n_obs)

    v_mask = valid_c.to(torch.float64).unsqueeze(0)
    flat_idx = idx.reshape(-1)
    boot_sums = (sums.index_select(0, flat_idx).reshape(n_resamples, n_obs) * v_mask).sum(dim=-1)
    boot_cnts = (cnts.index_select(0, flat_idx).reshape(n_resamples, n_obs) * v_mask).sum(dim=-1)
    boot_means_n = boot_sums / boot_cnts.clamp_min(1.0)
    sorted_b, _ = torch.sort(boot_means_n)
    sorted_scaled = sorted_b * safe_vs

    lo_idx = max(0, min(n_resamples - 1, int(math.floor((a_f / 2.0) * (n_resamples - 1)))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - a_f / 2.0) * (n_resamples - 1)))))
    ucb_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - a_f) * (n_resamples - 1)))))
    lcb_idx = max(0, min(n_resamples - 1, int(math.floor(a_f * (n_resamples - 1)))))

    packed = torch.stack(
        [
            point_t,
            sorted_scaled[lo_idx],
            sorted_scaled[hi_idx],
            sorted_scaled[lcb_idx],
            sorted_scaled[ucb_idx],
            k_f,
            fin_ok.to(torch.float64),
            nonneg_ok.to(torch.float64),
        ]
    )
    if is_fake(packed):
        k_clusters = int(num_clusters) if num_clusters is not None else n_obs
        mean_f, lo_f, hi_f, lcb_f, ucb_f = 0.5, 0.4, 0.6, 0.42, 0.58
    else:
        vals_cpu = packed.detach().to("cpu").tolist()
        if vals_cpu[6] < 0.5:
            raise ValueError("values must be finite for cluster bootstrap")
        if vals_cpu[7] < 0.5:
            raise ValueError("cluster_ids must be non-negative integers")
        obs_k = int(round(vals_cpu[5]))
        if num_clusters is not None and obs_k != int(num_clusters):
            raise ValueError(f"Observed {obs_k} unique clusters != declared num_clusters={num_clusters}")
        k_clusters = obs_k
        mean_f, lo_f, hi_f, lcb_f, ucb_f = (float(vals_cpu[i]) for i in range(5))
    return {
        "mean": mean_f,
        "ci_low": lo_f,
        "ci_high": hi_f,
        "lcb": lcb_f,
        "ucb": ucb_f,
        "num_clusters": k_clusters,
        "degenerate_single_cluster": k_clusters < 2,
        "num_observations": n_obs,
        "n_resamples": n_resamples,
        "estimand": "sequence_weighted_cluster_ratio",
    }


def estimate_recreation_observables_v80(
    ladder_points: Sequence[Mapping[str, Any]],
    *,
    d_eff_fisher: float,
    rho_zb: float,
    fcd_divergence_rate: float,
    horizon_len: int,
    acquisition_mode: str = "targeted",
    known_d_inf_floor: float = 0.0,
) -> dict[str, Any]:
    """Estimate ``(d_eff, beta_zipf, b_baseline, d_inf_floor, eta_oracle, h_crit, rho_zb)``."""
    if len(ladder_points) < 2:
        raise ValueError(f"At least 2 ladder points required, got {len(ladder_points)}")
    if acquisition_mode not in ("passive", "targeted"):
        raise ValueError(f"acquisition_mode must be 'passive' or 'targeted', got {acquisition_mode!r}")
    _req_pos_int(horizon_len, "horizon_len", min_val=1)
    d_eff_f = _req_finite(d_eff_fisher, "d_eff_fisher", min_val=0.0)
    rho_f = _req_finite(rho_zb, "rho_zb", min_val=0.0, max_val=1.0)
    div_f = _req_finite(fcd_divergence_rate, "fcd_divergence_rate", min_val=0.0, max_val=1.0)
    floor_ref = _req_finite(known_d_inf_floor, "known_d_inf_floor", min_val=0.0, max_val=0.99)

    pts: list[tuple[float, float, float]] = []
    for idx, pt in enumerate(ladder_points):
        toks = _req_finite(pt.get("tokens"), f"ladder_points[{idx}].tokens", min_val=0.0)
        bits = _req_finite(pt.get("wire_bits"), f"ladder_points[{idx}].wire_bits", min_val=0.0)
        sc = _req_finite(pt.get("score"), f"ladder_points[{idx}].score", min_val=0.0, max_val=1.0)
        pts.append((toks, bits, sc))

    for idx in range(1, len(pts)):
        if pts[idx][0] <= pts[idx - 1][0]:
            raise ValueError(
                f"ladder_points tokens must be strictly increasing, got {pts[idx - 1][0]} then {pts[idx][0]}"
            )
        if pts[idx][1] < pts[idx - 1][1]:
            raise ValueError(
                f"ladder_points wire_bits must be non-decreasing, got {pts[idx - 1][1]} then {pts[idx][1]}"
            )
    if pts[0][0] != 0.0 or pts[0][1] != 0.0:
        raise ValueError(f"ladder_points[0] must be the zero-cost baseline (tokens=0, wire_bits=0), got {pts[0][:2]}")

    b_baseline = pts[0][2]
    max_score = max(p[2] for p in pts)
    d_inf_emp = max(0.0, 1.0 - max_score)

    # Unbiased log-log fit of reducible error (1 - score - known_d_inf_floor) vs positive tokens.
    xs: list[float] = []
    ys: list[float] = []
    for toks, _, sc in pts:
        err = (1.0 - sc) - floor_ref
        if toks > 0.0 and err > 1.0e-12:
            xs.append(math.log(toks))
            ys.append(math.log(err))

    slope_identifiable, decay_slope = False, 0.0
    beta_est: float | None = None
    if len(xs) >= 2:
        mx, my = sum(xs) / float(len(xs)), sum(ys) / float(len(ys))
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        if sxx > 1.0e-12:
            decay_slope = -sxy / sxx
            if decay_slope > 1.0e-4:
                if acquisition_mode == "targeted":
                    slope_identifiable, beta_est = True, 1.0 + decay_slope
                elif decay_slope < 0.999:
                    slope_identifiable, beta_est = True, 1.0 / (1.0 - decay_slope)

    tot_bits, score_gain = pts[-1][1] - pts[0][1], pts[-1][2] - b_baseline
    eta_oracle = (score_gain / (tot_bits / 1000.0)) if tot_bits > 0.0 else 0.0
    # Non-constant critical compounding horizon from per-step divergence hazard:
    if div_f <= 0.0:
        h_crit: float | None = None
    else:
        eps_step = -math.log(max(1.0 - div_f, 1.0e-6)) / float(horizon_len)
        h_crit = 1.0 / max(eps_step, 1.0e-12)

    return {
        "d_eff": d_eff_f,
        "beta_zipf": beta_est,
        "decay_slope": decay_slope,
        "slope_identifiable": slope_identifiable,
        "b_baseline": b_baseline,
        "d_inf_floor": d_inf_emp,
        "eta_oracle_gain_per_kbit": eta_oracle,
        "h_crit": h_crit,
        "rho_zb": rho_f,
    }


def evaluate_blackbox_recreation_gates_v80(
    evidence: Mapping[str, Any],
    *,
    required_protected_tiers: Sequence[str],
    evaluation_mode: str = "live_certified",
    min_efficiency_80: float = 2.0,
    min_efficiency_95: float = 4.0,
    max_zipf_rel_err: float = 0.20,
    max_zb_pred_err: float = 0.05,
    min_retrieval_retention: float = 0.95,
    max_protected_regression: float = 0.02,
    max_seq_kl_ucb_95: float = 0.005,
) -> dict[str, Any]:
    """Locked 10-gate pass/kill evaluator (`#2071 §6.7`) bound to protected-tier manifest & held-out provenance."""
    if not isinstance(evidence, Mapping):
        raise ValueError("evidence must be a Mapping")
    if evaluation_mode not in ("live_certified", "synthetic_smoke"):
        raise ValueError(f"Unsupported evaluation_mode: {evaluation_mode!r}")
    if not required_protected_tiers or not all(isinstance(t, str) and t.strip() for t in required_protected_tiers):
        raise ValueError("required_protected_tiers must be a non-empty sequence of non-empty tier names")
    req_tier_set = set(required_protected_tiers)
    if len(req_tier_set) != len(required_protected_tiers):
        raise ValueError("required_protected_tiers contains duplicate tier names")

    # Require EXPLICIT, strictly typed origin fields & consistent provenance (zero silent omissions!).
    ev_mode_field = evidence.get("evaluation_mode")
    if not isinstance(ev_mode_field, str) or ev_mode_field != evaluation_mode:
        raise ValueError(f"Explicit evaluation_mode={evaluation_mode!r} required in evidence, got {ev_mode_field!r}")
    syn_flag = _req_strict_bool(evidence.get("synthetic_verification_only"), "synthetic_verification_only")
    if evaluation_mode == "live_certified" and syn_flag is not False:
        raise ValueError("Refusing live_certified gate evaluation unless synthetic_verification_only is strictly False")
    if evaluation_mode == "synthetic_smoke" and syn_flag is not True:
        raise ValueError("Refusing synthetic_smoke gate evaluation unless synthetic_verification_only is strictly True")

    if "required_protected_tiers" in evidence:
        ev_req = evidence["required_protected_tiers"]
        if not isinstance(ev_req, Sequence) or isinstance(ev_req, (str, bytes)) or set(ev_req) != req_tier_set:
            raise ValueError(f"Contradictory evidence required_protected_tiers ({ev_req!r}) vs {sorted(req_tier_set)}")

    eff_thresholds = {
        "min_efficiency_80": _req_finite(min_efficiency_80, "min_efficiency_80", min_val=1.0),
        "min_efficiency_95": _req_finite(min_efficiency_95, "min_efficiency_95", min_val=1.0),
        "max_zipf_rel_err": _req_finite(max_zipf_rel_err, "max_zipf_rel_err", min_val=0.0, max_val=1.0),
        "max_zb_pred_err": _req_finite(max_zb_pred_err, "max_zb_pred_err", min_val=0.0, max_val=1.0),
        "min_retrieval_retention": _req_finite(
            min_retrieval_retention, "min_retrieval_retention", min_val=0.0, max_val=1.0
        ),
        "max_protected_regression": _req_finite(
            max_protected_regression, "max_protected_regression", min_val=0.0, max_val=1.0
        ),
        "max_seq_kl_ucb_95": _req_finite(max_seq_kl_ucb_95, "max_seq_kl_ucb_95", min_val=0.0),
    }
    if evaluation_mode == "live_certified" and eff_thresholds != _PREREGISTERED_GATE_THRESHOLDS_V80:
        raise ValueError("Refusing live_certified gate evaluation with overridden preregistered thresholds")

    prov_raw = evidence.get("run_provenance")
    if evaluation_mode == "live_certified" and not isinstance(prov_raw, Mapping):
        raise ValueError("live_certified gate evaluation requires a validated run_provenance Mapping in evidence")
    if prov_raw is not None:
        if not isinstance(prov_raw, Mapping):
            raise ValueError("evidence run_provenance must be a Mapping when provided")
        validate_run_provenance_v80(dict(prov_raw))
        extra = prov_raw.get("extra")
        if evaluation_mode == "live_certified":
            _validate_live_certified_provenance_v80(prov_raw, evidence, eff_thresholds)
        elif isinstance(extra, Mapping):
            if "synthetic_verification_only" in extra:
                extra_syn = _req_strict_bool(
                    extra["synthetic_verification_only"], "run_provenance.extra.synthetic_verification_only"
                )
                if extra_syn != syn_flag:
                    raise ValueError(
                        f"Contradictory nested run_provenance.extra.synthetic_verification_only={extra_syn!r}"
                    )
            if "evaluation_mode" in extra and extra["evaluation_mode"] != evaluation_mode:
                raise ValueError(
                    f"Contradictory nested run_provenance.extra.evaluation_mode={extra['evaluation_mode']!r}"
                )

    all_solvers_ok = _req_strict_bool(evidence.get("all_solvers_ok"), "all_solvers_ok")
    all_certs_valid = _req_strict_bool(evidence.get("all_certificates_valid"), "all_certificates_valid")
    eff80 = _req_finite(evidence.get("active_token_speedup_80"), "active_token_speedup_80", min_val=0.0)
    eff95 = _req_finite(evidence.get("active_token_speedup_95"), "active_token_speedup_95", min_val=0.0)
    o2_kl_gain = _req_finite(evidence.get("o2_kl_improvement_matched_calls"), "o2_kl_improvement_matched_calls")
    o2_bit_ok = _req_strict_bool(evidence.get("o2_holds_under_bit_control"), "o2_holds_under_bit_control")
    zipf_id = _req_strict_bool(evidence.get("zipf_slope_identifiable"), "zipf_slope_identifiable")
    zipf_err_raw = evidence.get("zipf_slope_rel_err")
    zipf_err = (
        _req_finite(zipf_err_raw, "zipf_slope_rel_err", min_val=0.0) if zipf_err_raw is not None else float("inf")
    )
    fcd_beats_rand = _req_strict_bool(evidence.get("fcd_beats_matched_random"), "fcd_beats_matched_random")
    zb_pred_err = _req_finite(evidence.get("zb_ceiling_pred_abs_err"), "zb_ceiling_pred_abs_err", min_val=0.0)
    fact_fano_ok = _req_strict_bool(evidence.get("parametric_respects_fano"), "parametric_respects_fano")
    ret_acc = _req_finite(
        evidence.get("retrieval_fact_retention"), "retrieval_fact_retention", min_val=0.0, max_val=1.0
    )
    seq_kl_ucb = _req_finite(evidence.get("full_seq_kl_forward_ucb"), "full_seq_kl_forward_ucb", min_val=0.0)
    full_seq_kl_measured = _req_strict_bool(evidence.get("full_seq_kl_measured"), "full_seq_kl_measured")
    n_eval_seqs = _req_pos_int(evidence.get("num_eval_sequences"), "num_eval_sequences", min_val=1)
    n_kl_clusters = _req_pos_int(evidence.get("seq_kl_ci_n_clusters"), "seq_kl_ci_n_clusters", min_val=1)
    if n_kl_clusters > n_eval_seqs:
        raise ValueError(f"seq_kl_ci_n_clusters={n_kl_clusters} cannot exceed num_eval_sequences={n_eval_seqs}")

    prot_raw = evidence.get("protected_tier_regressions")
    if not isinstance(prot_raw, Mapping) or len(prot_raw) == 0:
        raise ValueError("protected_tier_regressions must be a non-empty Mapping[str, float]")
    if set(prot_raw.keys()) != req_tier_set:
        raise ValueError(
            f"protected_tier_regressions keys {sorted(prot_raw.keys())} != "
            f"required_protected_tiers {sorted(req_tier_set)}"
        )
    worst_prot_reg, worst_prot_name = 0.0, ""
    for tier_name in sorted(prot_raw):
        rv = _req_finite(prot_raw[tier_name], f"protected_tier_regressions[{tier_name!r}]", min_val=-1.0, max_val=1.0)
        if not worst_prot_name or rv > worst_prot_reg:
            worst_prot_reg, worst_prot_name = rv, tier_name

    g10 = (
        full_seq_kl_measured
        and (n_eval_seqs >= 1)
        and (n_kl_clusters >= 2)
        and (seq_kl_ucb <= eff_thresholds["max_seq_kl_ucb_95"])
    )
    gates: dict[str, bool] = {
        "G0_all_solvers_and_certs_ok": all_solvers_ok and all_certs_valid,
        "G1_active_efficiency_80": eff80 >= eff_thresholds["min_efficiency_80"],
        "G2_active_efficiency_95": eff95 >= eff_thresholds["min_efficiency_95"],
        "G3_o2_topk_gain": (o2_kl_gain > 0.0) and o2_bit_ok,
        "G4_zipf_exponent_match": zipf_id and (zipf_err <= eff_thresholds["max_zipf_rel_err"]),
        "G5_fcd_beats_random": fcd_beats_rand,
        "G6_zero_backprop_ceiling": zb_pred_err <= eff_thresholds["max_zb_pred_err"],
        "G7_independent_fact_fano": fact_fano_ok,
        "G8_retrieval_retention_95": ret_acc >= eff_thresholds["min_retrieval_retention"],
        "G9_protected_noninferiority": worst_prot_reg <= eff_thresholds["max_protected_regression"],
        "G10_full_seq_kl_95": g10,
    }
    all_passed = all(gates.values())
    if evaluation_mode == "synthetic_smoke":
        verdict = "SYNTHETIC_SMOKE_OK" if (all_solvers_ok and all_certs_valid) else "SYNTHETIC_SMOKE_FAIL"
        live_only = ["G1_active_efficiency_80", "G2_active_efficiency_95"]
    else:
        verdict = "PASS" if all_passed else "FAIL"
        live_only = []
    return {
        "evaluation_mode": evaluation_mode,
        "verdict": verdict,
        "all_gates_passed": all_passed,
        "gates": gates,
        "live_certified_only_gates": live_only,
        "required_protected_tiers": sorted(req_tier_set),
        "worst_protected_tier": worst_prot_name,
        "worst_protected_regression": worst_prot_reg,
        "failed_gates": [k for k, v in gates.items() if not v],
    }
