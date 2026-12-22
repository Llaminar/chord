# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Paired statistics (exact 0.5-ULP McNemar), QA EM/F1, retention ratios, and Gate 11 builders."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

import torch

from chord_v80.skill_discovery.stats_pure import paired_bootstrap_ci_pure_v80

_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_WHITESPACE_RE = re.compile(r"\s+")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_SPECIAL_QA_ANSWERS: frozenset[str] = frozenset({"yes", "no", "noanswer"})
SUPPORTED_BRIDGE_ARMS_V80: tuple[str, ...] = ("A5", "A7", "A8")
_GATE11_REQUIRED_INT_KEYS: tuple[str, ...] = (
    "seq_len",
    "sink_len",
    "local_window",
    "page_size",
    "middle_b_open",
    "anchor_b_open",
    "min_cross_level",
)


def _require_strict_int_v80(name: str, value: Any, *, min_value: int = 0) -> int:
    """Validate that ``value`` is a strict Python ``int`` (rejecting ``bool``) >= ``min_value``."""
    if type(value) is not int:
        raise ValueError(f"{name} must be a strict int (not bool), got {type(value).__name__}: {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def exact_binomial_tail_half_ieee_v80(k: int, m: int, *, two_sided: bool = False) -> float:
    """Exact IEEE-754 rounded ``Pr(Bin(m, 0.5) <= k)`` (<= 0.5 ULP for arbitrarily large ``m``)."""
    if m < 0:
        raise ValueError(f"m must be >= 0, got {m}")
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    num = sum(math.comb(m, j) for j in range(k + 1))
    den_shift = (m - 1) if two_sided else m
    if den_shift <= 0:
        return min(1.0, float(num))
    # Exact Python Fraction.__float__ performs IEEE-754 round-to-nearest-even (0.5 ULP error!)
    val = float(Fraction(num, 1 << den_shift))
    return min(1.0, val)


def exact_mcnemar_test_ieee_v80(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Exact conditional paired McNemar contingency counts and <=0.5-ULP p-values (arm A vs B)."""
    n = len(outcomes_a)
    if n == 0 or len(outcomes_b) != n:
        raise ValueError(f"outcomes_a ({n}) and outcomes_b ({len(outcomes_b)}) must be non-empty and equal length")
    n11 = n10 = n01 = n00 = 0
    for a_v, b_v in zip(outcomes_a, outcomes_b, strict=True):
        ba, bb = bool(a_v), bool(b_v)
        if ba and bb:
            n11 += 1
        elif ba and not bb:
            n10 += 1
        elif not ba and bb:
            n01 += 1
        else:
            n00 += 1
    m = n10 + n01
    if m == 0:
        p_two, p_gt = 1.0, 1.0
    else:
        p_two = exact_binomial_tail_half_ieee_v80(min(n10, n01), m, two_sided=True)
        p_gt = exact_binomial_tail_half_ieee_v80(n01, m, two_sided=False)
    rate_a = 100.0 * float(n11 + n10) / float(n)
    rate_b = 100.0 * float(n11 + n01) / float(n)
    return {
        "num_tasks": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "rate_a_pct": rate_a,
        "rate_b_pct": rate_b,
        "delta_pp": rate_a - rate_b,
        "exact_p_two_sided": float(p_two),
        "exact_p_greater": float(p_gt),
    }


def normalize_qa_answer_v80(text: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization (lowercase, strip punct & English articles)."""
    lowered = str(text).lower().translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def _single_qa_f1_v80(pred_norm: str, gold_norm: str) -> float:
    """Compute HotpotQA/SQuAD token F1 (assigning 0.0 to mismatched yes/no/noanswer)."""
    if (pred_norm in _SPECIAL_QA_ANSWERS or gold_norm in _SPECIAL_QA_ANSWERS) and pred_norm != gold_norm:
        return 0.0
    pred_toks = pred_norm.split()
    gold_toks = gold_norm.split()
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = float(num_same) / float(len(pred_toks))
    recall = float(num_same) / float(len(gold_toks))
    return (2.0 * precision * recall) / (precision + recall)


def compute_qa_em_f1_v80(prediction: str, gold_answers: Sequence[str]) -> dict[str, Any]:
    """Compute best Exact Match (bool) and token F1 (float in [0, 1]) over acceptable gold answers."""
    valid_golds = [str(g) for g in gold_answers if str(g).strip()]
    if not valid_golds:
        raise ValueError("gold_answers must contain at least one non-empty string")
    pred_norm = normalize_qa_answer_v80(prediction)
    best_em = False
    best_f1 = 0.0
    for gold in valid_golds:
        gold_norm = normalize_qa_answer_v80(gold)
        if pred_norm == gold_norm:
            best_em = True
            best_f1 = 1.0
            break
        f1 = _single_qa_f1_v80(pred_norm, gold_norm)
        if f1 > best_f1:
            best_f1 = f1
    return {
        "exact_match": best_em,
        "f1": float(best_f1),
        "normalized_prediction": pred_norm,
    }


def compute_retention_ratio_v80(chord_score: float, dense_score: float) -> float | None:
    """Return strictly finite ``chord_score / dense_score`` when ``dense_score > 0``, else ``None``."""
    c_val = float(chord_score)
    d_val = float(dense_score)
    if not (math.isfinite(c_val) and math.isfinite(d_val)):
        raise ValueError(f"Scores must be finite, got chord={chord_score!r}, dense={dense_score!r}")
    if d_val <= 0.0:
        return None
    ratio = c_val / d_val
    return ratio if math.isfinite(ratio) else None


def compute_paired_binary_summary_v80(
    dense_outcomes: Sequence[bool | int],
    chord_outcomes: Sequence[bool | int],
    *,
    seed: int = 20260901,
    n_bootstrap: int = 2000,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Compute exact <=0.5-ULP paired McNemar, finite retention ratio, and bootstrap CI."""
    n = len(dense_outcomes)
    if n == 0 or len(chord_outcomes) != n:
        raise ValueError(
            f"dense_outcomes ({n}) and chord_outcomes ({len(chord_outcomes)}) must be non-empty and equal length"
        )
    dense_bools = [bool(x) for x in dense_outcomes]
    chord_bools = [bool(x) for x in chord_outcomes]
    mc = exact_mcnemar_test_ieee_v80(chord_bools, dense_bools)
    dense_rate = float(sum(dense_bools)) / float(n)
    chord_rate = float(sum(chord_bools)) / float(n)
    # Build host summary vector on CPU first before moving to device (clean host-reporting boundary)
    diff_t = torch.tensor(
        [float(int(c) - int(d)) for c, d in zip(chord_bools, dense_bools, strict=True)],
        dtype=torch.float64,
    ).to(device=torch.device(device))
    boot = paired_bootstrap_ci_pure_v80(
        diff_t,
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        scale_factor=100.0,
    )
    return {
        "num_items": n,
        "dense_rate": dense_rate,
        "chord_rate": chord_rate,
        "delta_pp": float(mc["delta_pp"]),
        "retention_ratio": compute_retention_ratio_v80(chord_rate, dense_rate),
        "mcnemar": {
            "n11_both_pass": int(mc["n11"]),
            "n10_chord_only": int(mc["n10"]),
            "n01_dense_only": int(mc["n01"]),
            "n00_both_fail": int(mc["n00"]),
            "exact_p_two_sided": float(mc["exact_p_two_sided"]),
            "exact_p_chord_gt_dense": float(mc["exact_p_greater"]),
        },
        "bootstrap_ci_pp": boot,
    }


def compute_paired_continuous_summary_v80(
    dense_scores: Sequence[float],
    chord_scores: Sequence[float],
    *,
    seed: int = 20260901,
    n_bootstrap: int = 2000,
    device: str | torch.device = "cpu",
    scale_factor: float = 100.0,
) -> dict[str, Any]:
    """Compute paired mean delta, finite retention ratio, and bootstrap CI for continuous scores."""
    n = len(dense_scores)
    if n == 0 or len(chord_scores) != n:
        raise ValueError(
            f"dense_scores ({n}) and chord_scores ({len(chord_scores)}) must be non-empty and equal length"
        )
    d_vals = [float(x) for x in dense_scores]
    c_vals = [float(x) for x in chord_scores]
    if any(not math.isfinite(x) for x in d_vals) or any(not math.isfinite(x) for x in c_vals):
        raise ValueError("All dense_scores and chord_scores must be finite floats")
    dense_mean = sum(d_vals) / float(n)
    chord_mean = sum(c_vals) / float(n)
    diff_t = torch.tensor(
        [c - d for c, d in zip(c_vals, d_vals, strict=True)],
        dtype=torch.float64,
    ).to(device=torch.device(device))
    boot = paired_bootstrap_ci_pure_v80(
        diff_t,
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        scale_factor=float(scale_factor),
    )
    return {
        "num_items": n,
        "dense_mean": dense_mean,
        "chord_mean": chord_mean,
        "delta": chord_mean - dense_mean,
        "delta_pp": (chord_mean - dense_mean) * float(scale_factor),
        "retention_ratio": compute_retention_ratio_v80(chord_mean, dense_mean),
        "bootstrap_ci_pp": boot,
    }


def build_gate11_free_generation_evidence_v80(
    *,
    evaluated_arm: str,
    seq_len: int,
    sink_len: int,
    local_window: int,
    page_size: int,
    middle_b_open: int,
    anchor_b_open: int,
    dense_outcomes: Sequence[bool | int],
    chord_outcomes: Sequence[bool | int],
    min_cross_level: int = 4,
    per_benchmark_rates: Mapping[str, Mapping[str, Any]] | None = None,
    verified_transpiled: bool = True,
    calib_table_sha256: str | None = None,
    tolerance: float = 1.0e-12,
    seed: int = 20260901,
    n_bootstrap: int = 2000,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Build strict Gate 11 ``free_generation_evidence`` with per-benchmark regression protection."""
    arm_str = str(evaluated_arm).strip()
    if arm_str not in SUPPORTED_BRIDGE_ARMS_V80:
        raise ValueError(f"evaluated_arm must be in {SUPPORTED_BRIDGE_ARMS_V80}, got {evaluated_arm!r}")
    if type(verified_transpiled) is not bool:
        raise ValueError("verified_transpiled must be a strict bool")
    cfg_vals = {
        "seq_len": _require_strict_int_v80("seq_len", seq_len, min_value=1),
        "sink_len": _require_strict_int_v80("sink_len", sink_len, min_value=0),
        "local_window": _require_strict_int_v80("local_window", local_window, min_value=1),
        "page_size": _require_strict_int_v80("page_size", page_size, min_value=1),
        "middle_b_open": _require_strict_int_v80("middle_b_open", middle_b_open, min_value=0),
        "anchor_b_open": _require_strict_int_v80("anchor_b_open", anchor_b_open, min_value=0),
        "min_cross_level": _require_strict_int_v80("min_cross_level", min_cross_level, min_value=0),
    }
    tol = float(tolerance)
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")

    clean_sha: str | None = None
    if calib_table_sha256 is not None:
        raw_sha = str(calib_table_sha256).strip()
        if not _HEX64_RE.fullmatch(raw_sha):
            raise ValueError(f"calib_table_sha256 must be a 64-hex SHA-256 string, got {calib_table_sha256!r} (`P0.3`)")
        clean_sha = raw_sha.lower()

    paired = compute_paired_binary_summary_v80(
        dense_outcomes,
        chord_outcomes,
        seed=seed,
        n_bootstrap=n_bootstrap,
        device=device,
    )
    dense_rate = float(paired["dense_rate"])
    bridge_rate = float(paired["chord_rate"])
    agg_no_reg = bool(bridge_rate >= dense_rate - tol)

    regressed_benches: list[str] = []
    clean_per_bench: dict[str, dict[str, Any]] = {}
    if per_benchmark_rates is not None:
        sub_total = 0
        w_dense = 0.0
        w_bridge = 0.0
        for bname, info in sorted(per_benchmark_rates.items()):
            rec = dict(info)
            n_sub = _require_strict_int_v80(
                f"per_benchmark_rates[{bname!r}].num_prompts", rec.get("num_prompts"), min_value=1
            )
            d_r = float(rec["dense_rate"])
            b_r = float(rec["bridge_rate"])
            if not (math.isfinite(d_r) and math.isfinite(b_r) and 0.0 <= d_r <= 1.0 and 0.0 <= b_r <= 1.0):
                raise ValueError(f"per_benchmark_rates[{bname!r}] rates must be finite in [0, 1]")
            sub_total += n_sub
            w_dense += float(n_sub) * d_r
            w_bridge += float(n_sub) * b_r
            clean_per_bench[str(bname)] = rec
            if b_r < d_r - tol:
                regressed_benches.append(str(bname))
        if sub_total != int(paired["num_items"]):
            raise ValueError(f"per_benchmark_rates sum ({sub_total}) != num_prompts ({int(paired['num_items'])})")
        if (
            abs((w_dense / float(sub_total)) - dense_rate) > 1.0e-12
            or abs((w_bridge / float(sub_total)) - bridge_rate) > 1.0e-12
        ):
            raise ValueError("Weighted per_benchmark_rates disagree with aggregate dense/bridge pass rates (`P0.3`)")
    per_bench_no_reg = len(regressed_benches) == 0
    no_regression = bool(verified_transpiled and agg_no_reg and per_bench_no_reg)

    evidence: dict[str, Any] = {
        "evaluated_arm": arm_str,
        **cfg_vals,
        "num_prompts": int(paired["num_items"]),
        "dense_pass_rate": dense_rate,
        "bridge_pass_rate": bridge_rate,
        "no_regression": no_regression,
        "aggregate_no_regression": agg_no_reg,
        "per_benchmark_no_regression": per_bench_no_reg,
        "regressed_benchmarks": regressed_benches,
        "verified_transpiled": verified_transpiled,
        "a8_calibrated": bool(clean_sha is not None) if arm_str == "A8" else False,
        "calib_table_sha256": clean_sha,
        "retention_ratio": paired["retention_ratio"],
        "delta_pp": float(paired["delta_pp"]),
        "mcnemar": paired["mcnemar"],
        "bootstrap_ci_pp": paired["bootstrap_ci_pp"],
    }
    if per_benchmark_rates is not None:
        evidence["per_benchmark_rates"] = clean_per_bench
    return evidence


def validate_gate11_binding_v80(
    evidence: Mapping[str, Any],
    bridge_config: Mapping[str, Any],
    *,
    require_a8: bool = False,
    expected_calib_sha256: str | None = None,
) -> bool:
    """Verify strict Gate 11 config-binding, A8 calib SHA, weighted per-benchmark & finite bounds (`P0.3`)."""
    arm = evidence.get("evaluated_arm")
    if not isinstance(arm, str) or arm not in SUPPORTED_BRIDGE_ARMS_V80:
        return False
    if arm != bridge_config.get("evaluated_arm"):
        return False
    if require_a8 and arm != "A8":
        return False
    if evidence.get("verified_transpiled") is not True:
        return False
    if arm == "A8":
        sha = evidence.get("calib_table_sha256")
        if evidence.get("a8_calibrated") is not True or not isinstance(sha, str) or not _HEX64_RE.fullmatch(sha):
            return False
        exp_sha = (
            expected_calib_sha256 if expected_calib_sha256 is not None else bridge_config.get("calib_table_sha256")
        )
        if exp_sha is not None and (not isinstance(exp_sha, str) or sha.lower() != exp_sha.strip().lower()):
            return False
    for key in _GATE11_REQUIRED_INT_KEYS:
        if type(evidence.get(key)) is not int or type(bridge_config.get(key)) is not int:
            return False
        if evidence[key] != bridge_config[key]:
            return False
    num_prompts = evidence.get("num_prompts")
    no_reg = evidence.get("no_regression")
    d_rate = evidence.get("dense_pass_rate")
    b_rate = evidence.get("bridge_pass_rate")
    if type(num_prompts) is not int or num_prompts < 1 or type(no_reg) is not bool:
        return False
    if not (isinstance(d_rate, (int, float)) and isinstance(b_rate, (int, float))):
        return False
    if type(d_rate) is bool or type(b_rate) is bool:
        return False
    df, bf = float(d_rate), float(b_rate)
    if not (math.isfinite(df) and math.isfinite(bf) and 0.0 <= df <= 1.0 and 0.0 <= bf <= 1.0):
        return False
    pbr = evidence.get("per_benchmark_rates")
    if not isinstance(pbr, Mapping) or len(pbr) == 0:
        return False
    total_sub = 0
    w_dense = 0.0
    w_bridge = 0.0
    for rec in pbr.values():
        if not isinstance(rec, Mapping):
            return False
        sub_n = rec.get("num_prompts")
        sub_d = rec.get("dense_rate")
        sub_b = rec.get("bridge_rate")
        if type(sub_n) is not int or sub_n < 1:
            return False
        if type(sub_d) is bool or type(sub_b) is bool:
            return False
        if not (isinstance(sub_d, (int, float)) and isinstance(sub_b, (int, float))):
            return False
        sdf, sbf = float(sub_d), float(sub_b)
        if not (math.isfinite(sdf) and math.isfinite(sbf) and 0.0 <= sdf <= 1.0 and 0.0 <= sbf <= 1.0):
            return False
        if no_reg and sbf < sdf - 1.0e-12:
            return False
        total_sub += sub_n
        w_dense += float(sub_n) * sdf
        w_bridge += float(sub_n) * sbf
    if total_sub != num_prompts:
        return False
    if (
        abs((w_dense / float(num_prompts)) - df) > 1.0e-12
        or abs((w_bridge / float(num_prompts)) - bf) > 1.0e-12
    ):
        return False
    if no_reg and (
        bf < df - 1.0e-12
        or evidence.get("aggregate_no_regression") is not True
        or evidence.get("per_benchmark_no_regression") is not True
    ):
        return False
    return True
