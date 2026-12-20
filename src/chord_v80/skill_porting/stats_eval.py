# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pure-PyTorch/stdlib exact McNemar tests, GPU paired/crossed bootstrap CIs, and 9-arm statistics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


def _exact_binomial_tail_half(k: int, m: int, *, two_sided: bool = False) -> float:
    """Exact ``Pr(Bin(m, 0.5) <= k)`` (or ``min(1, 2 * ...)`` when ``two_sided=True``) using exact
    integer ``math.comb`` with subnormal-preserving bitshift scaling (N03: ``(1075,0) -> 5e-324``!)."""
    if m < 0:
        raise ValueError(f"m must be >= 0, got {m}")
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    num = sum(math.comb(m, j) for j in range(k + 1))
    exp_shift = (1 - m) if two_sided else (-m)
    if num.bit_length() < 1020:
        val = math.ldexp(float(num), exp_shift)
    else:
        log_val = math.log(num) + float(exp_shift) * math.log(2.0)
        val = 0.0 if log_val < -745.2 else math.exp(log_val)
    return min(1.0, val)


def exact_mcnemar_test_v80(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
) -> dict[str, Any]:
    """Compute exact conditional paired McNemar contingency counts and p-values comparing
    arm A against arm B (aligned index-by-index on identical task order)."""
    n = len(outcomes_a)
    if n == 0 or len(outcomes_b) != n:
        raise ValueError(f"outcomes_a ({n}) and outcomes_b ({len(outcomes_b)}) must be non-empty and equal length")
    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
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
        p_two = 1.0
        p_gt = 1.0
    else:
        p_two = _exact_binomial_tail_half(min(n10, n01), m, two_sided=True)
        p_gt = _exact_binomial_tail_half(n01, m, two_sided=False)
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


@torch.no_grad()
def paired_bootstrap_ci_tensor_v80(
    diff_per_task: torch.Tensor,
    *,
    n_bootstrap: int = 10000,
    seed: int = 20260801,
    chunk_size: int = 2048,
    alpha: float = 0.05,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Pure-device GPU paired bootstrap percentile CI (ZERO ``.item()``, ZERO ``lift_fresh``!)."""
    if diff_per_task.ndim != 1 or int(diff_per_task.shape[0]) < 1:
        raise ValueError(f"diff_per_task must be 1D with N >= 1, got {tuple(diff_per_task.shape)}")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")

    dev = diff_per_task.device
    d64 = diff_per_task.to(dtype=torch.float64)
    n = int(d64.shape[0])
    gen = generator
    if gen is None and not torch._subclasses.fake_tensor.is_fake(d64):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

    boot_means: list[torch.Tensor] = []
    done = 0
    while done < n_bootstrap:
        cur = min(chunk_size, n_bootstrap - done)
        idx = torch.randint(0, n, (cur, n), generator=gen, device=dev, dtype=torch.int64)
        boot_means.append(d64[idx].mean(dim=1))
        done += cur
    all_means = torch.cat(boot_means, dim=0)
    sorted_m, _ = torch.sort(all_means)
    lo_idx = max(0, min(n_bootstrap - 1, int(math.floor((alpha / 2.0) * (n_bootstrap - 1)))))
    hi_idx = max(0, min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_bootstrap - 1)))))
    return {
        "mean_pp": d64.mean(),
        "ci_low_pp": sorted_m[lo_idx],
        "ci_high_pp": sorted_m[hi_idx],
        "boot_std_pp": all_means.std(unbiased=True),
    }


@torch.no_grad()
def paired_bootstrap_ci_v80(
    diff_per_task: torch.Tensor,
    *,
    n_bootstrap: int = 10000,
    seed: int = 20260801,
    chunk_size: int = 2048,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Deterministic GPU/device paired bootstrap percentile CI exported to Python floats."""
    raw = paired_bootstrap_ci_tensor_v80(
        diff_per_task, n_bootstrap=n_bootstrap, seed=seed, chunk_size=chunk_size, alpha=alpha
    )
    packed = torch.stack([raw["mean_pp"], raw["ci_low_pp"], raw["ci_high_pp"], raw["boot_std_pp"]])
    vals = [float(x) for x in packed.detach().to("cpu").tolist()]
    return {
        "mean_pp": vals[0],
        "ci_low_pp": vals[1],
        "ci_high_pp": vals[2],
        "boot_std_pp": vals[3],
        "n_bootstrap": int(n_bootstrap),
    }


@torch.no_grad()
def crossed_random_panel_bootstrap_tensor_v80(
    real_outcomes: torch.Tensor,
    random_matrix: torch.Tensor,
    *,
    n_bootstrap: int = 10000,
    seed: int = 20260802,
    chunk_size: int = 2048,
    alpha: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Pure-device paired + crossed (task x seed) bootstrap CI tensors (ZERO ``.item()``!)."""
    if real_outcomes.ndim != 1 or int(real_outcomes.shape[0]) < 1:
        raise ValueError(f"real_outcomes must be 1D [N>=1], got {tuple(real_outcomes.shape)}")
    if (
        random_matrix.ndim != 2
        or int(random_matrix.shape[0]) < 1
        or int(random_matrix.shape[1]) != int(real_outcomes.shape[0])
    ):
        raise ValueError(
            f"random_matrix must be 2D [K>=1, N={int(real_outcomes.shape[0])}], got {tuple(random_matrix.shape)}"
        )
    if n_bootstrap < 100 or chunk_size < 1:
        raise ValueError("n_bootstrap must be >= 100 and chunk_size >= 1")

    dev = real_outcomes.device
    t64 = real_outcomes.to(device=dev, dtype=torch.float64) * 100.0
    r64 = random_matrix.to(device=dev, dtype=torch.float64) * 100.0
    k_seeds, n_tasks = int(r64.shape[0]), int(r64.shape[1])

    diff_paired = t64 - r64.mean(dim=0)
    paired_t = paired_bootstrap_ci_tensor_v80(
        diff_paired, n_bootstrap=n_bootstrap, seed=seed, chunk_size=chunk_size, alpha=alpha
    )

    gen: torch.Generator | None = None
    if not torch._subclasses.fake_tensor.is_fake(t64):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 17)
    crossed_means: list[torch.Tensor] = []
    done = 0
    while done < n_bootstrap:
        cur = min(chunk_size, n_bootstrap - done)
        t_idx = torch.randint(0, n_tasks, (cur, n_tasks), generator=gen, device=dev, dtype=torch.int64)
        s_idx = torch.randint(0, k_seeds, (cur, k_seeds), generator=gen, device=dev, dtype=torch.int64)
        real_b = t64[t_idx].mean(dim=1)
        r_by_seed_t = r64[:, t_idx].mean(dim=2).transpose(0, 1)
        rand_b = r_by_seed_t.gather(1, s_idx).mean(dim=1)
        crossed_means.append(real_b - rand_b)
        done += cur
    all_crossed = torch.cat(crossed_means, dim=0)
    sorted_c, _ = torch.sort(all_crossed)
    lo_idx = max(0, min(n_bootstrap - 1, int(math.floor((alpha / 2.0) * (n_bootstrap - 1)))))
    hi_idx = max(0, min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_bootstrap - 1)))))

    per_seed_rates = r64.mean(dim=1)
    seed_std = per_seed_rates.std(unbiased=True) if k_seeds > 1 else torch.zeros((), device=dev, dtype=torch.float64)
    return {
        "random_mean_pct": per_seed_rates.mean(),
        "random_std_pct": seed_std,
        "per_seed_pct": per_seed_rates,
        "mean_delta_pp": paired_t["mean_pp"],
        "paired_low_pp": paired_t["ci_low_pp"],
        "paired_high_pp": paired_t["ci_high_pp"],
        "crossed_low_pp": sorted_c[lo_idx],
        "crossed_high_pp": sorted_c[hi_idx],
    }


@torch.no_grad()
def crossed_random_panel_bootstrap_v80(
    real_outcomes: torch.Tensor,
    random_matrix: torch.Tensor,
    *,
    n_bootstrap: int = 10000,
    seed: int = 20260802,
    chunk_size: int = 2048,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired task-only bootstrap CI AND crossed (task x seed) bootstrap CI."""
    raw = crossed_random_panel_bootstrap_tensor_v80(
        real_outcomes, random_matrix, n_bootstrap=n_bootstrap, seed=seed, chunk_size=chunk_size, alpha=alpha
    )
    scalars = torch.stack(
        [
            raw["random_mean_pct"], raw["random_std_pct"], raw["mean_delta_pp"],
            raw["paired_low_pp"], raw["paired_high_pp"], raw["crossed_low_pp"], raw["crossed_high_pp"],
        ]
    )
    sv = [float(x) for x in scalars.detach().to("cpu").tolist()]
    return {
        "k_seeds": int(random_matrix.shape[0]),
        "random_mean_pct": sv[0],
        "random_std_pct": sv[1],
        "per_seed_pct": [float(x) for x in raw["per_seed_pct"].detach().to("cpu").tolist()],
        "mean_delta_pp": sv[2],
        "paired_ci95_pp": [sv[3], sv[4]],
        "crossed_ci95_pp": [sv[5], sv[6]],
    }


def _align_arm_vectors(
    arm_results: Mapping[str, Sequence[Mapping[str, Any]]],
    field: str,
) -> tuple[list[Any], dict[str, list[bool]]]:
    """Align binary outcomes for ``field`` (``passed`` or ``syntax_valid``) across all arms by ``task_id``."""
    if not arm_results:
        raise ValueError("arm_results must be non-empty")
    ref_name = next(iter(arm_results))
    ref_rows = arm_results[ref_name]
    if len(ref_rows) == 0:
        raise ValueError(f"Arm {ref_name!r} has zero tasks")
    task_order = [r["task_id"] for r in ref_rows]
    ref_set = set(task_order)
    if len(ref_set) != len(task_order):
        raise ValueError(f"Duplicate task_id in arm {ref_name!r}")

    aligned: dict[str, list[bool]] = {}
    for arm_name, rows in arm_results.items():
        by_tid: dict[Any, bool] = {}
        for r in rows:
            tid = r["task_id"]
            if tid in by_tid:
                raise ValueError(f"Duplicate task_id {tid!r} in arm {arm_name!r}")
            by_tid[tid] = bool(r[field])
        if set(by_tid.keys()) != ref_set:
            raise ValueError(f"Arm {arm_name!r} task_id set does not match reference arm {ref_name!r}")
        aligned[arm_name] = [by_tid[tid] for tid in task_order]
    return task_order, aligned


def _bool_vec_to_device_f64(vals: Sequence[bool], device: torch.device) -> torch.Tensor:
    """Pure-device conversion avoiding ``aten.lift_fresh`` on CUDA/FakeTensor."""
    return torch.cat([torch.full((1,), 1.0 if b else 0.0, device=device, dtype=torch.float64) for b in vals], dim=0)


def evaluate_nine_arm_statistics_v80(
    *,
    donor_results: Sequence[Mapping[str, Any]],
    before_results: Sequence[Mapping[str, Any]],
    real_results: Sequence[Mapping[str, Any]],
    random_results_by_seed: Mapping[str, Sequence[Mapping[str, Any]]],
    recipient_only_results: Sequence[Mapping[str, Any]],
    device: torch.device | None = None,
    n_bootstrap: int = 10000,
    seed: int = 20260801,
    required_gates_passed: bool = True,
    gate_block_reasons: Sequence[str] = (),
    min_comparators: int = 7,
) -> dict[str, Any]:
    """Compute complete 9-arm paired statistical analysis with closed-loop confirmatory IUT gating
    (B01/B03: strictly requires ``required_gates_passed``, ``>= min_comparators`` comparators,
    ``p_max <= 0.05``, and positive paired random-panel CI lower bound)."""
    if len(random_results_by_seed) == 0:
        raise ValueError("random_results_by_seed must contain at least one random control arm")

    dev = torch.device("cpu") if device is None else device
    all_arms: dict[str, Sequence[Mapping[str, Any]]] = {
        "arm0_donor": donor_results,
        "arm1_before": before_results,
        "arm2_real_transfer": real_results,
        "arm4_recipient_only_matched": recipient_only_results,
    }
    sorted_rand_keys = sorted(random_results_by_seed.keys())
    for rk in sorted_rand_keys:
        all_arms[rk] = random_results_by_seed[rk]

    task_order, pass_vecs = _align_arm_vectors(all_arms, "passed")
    _, syn_vecs = _align_arm_vectors(all_arms, "syntax_valid")
    n_tasks = len(task_order)

    pass_t = {name: _bool_vec_to_device_f64(vec, dev) for name, vec in pass_vecs.items()}
    syn_t = {name: _bool_vec_to_device_f64(vec, dev) for name, vec in syn_vecs.items()}

    def _pair_report(
        arm_a: str,
        arm_b: str,
        metric_vecs: Mapping[str, list[bool]],
        metric_t: Mapping[str, torch.Tensor],
        seed_off: int,
    ) -> dict[str, Any]:
        mc = exact_mcnemar_test_v80(metric_vecs[arm_a], metric_vecs[arm_b])
        diff_t = (metric_t[arm_a] - metric_t[arm_b]) * 100.0
        ci = paired_bootstrap_ci_v80(diff_t, n_bootstrap=n_bootstrap, seed=seed + seed_off)
        return {
            "arm_a": arm_a,
            "arm_b": arm_b,
            **mc,
            "bootstrap_ci95_pp": [ci["ci_low_pp"], ci["ci_high_pp"]],
            "bootstrap_std_pp": ci["boot_std_pp"],
        }

    comparisons_pass: list[dict[str, Any]] = [
        _pair_report("arm0_donor", "arm1_before", pass_vecs, pass_t, 1),
        _pair_report("arm2_real_transfer", "arm1_before", pass_vecs, pass_t, 2),
        _pair_report("arm2_real_transfer", "arm4_recipient_only_matched", pass_vecs, pass_t, 3),
        _pair_report("arm4_recipient_only_matched", "arm1_before", pass_vecs, pass_t, 4),
    ]
    comparisons_syntax: list[dict[str, Any]] = [
        _pair_report("arm2_real_transfer", "arm1_before", syn_vecs, syn_t, 101),
        _pair_report("arm2_real_transfer", "arm4_recipient_only_matched", syn_vecs, syn_t, 102),
    ]

    iut_component_ps: list[float] = []
    for cmp_rep in (comparisons_pass[1], comparisons_pass[2]):
        iut_component_ps.append(cmp_rep["exact_p_two_sided"] if cmp_rep["delta_pp"] > 0.0 else 1.0)

    for idx_r, rk in enumerate(sorted_rand_keys):
        c_pass = _pair_report("arm2_real_transfer", rk, pass_vecs, pass_t, 10 + idx_r)
        comparisons_pass.append(c_pass)
        iut_component_ps.append(c_pass["exact_p_two_sided"] if c_pass["delta_pp"] > 0.0 else 1.0)
        comparisons_syntax.append(_pair_report("arm2_real_transfer", rk, syn_vecs, syn_t, 110 + idx_r))

    rand_pass_mat = torch.stack([pass_t[rk] for rk in sorted_rand_keys], dim=0)
    random_panel_pass = crossed_random_panel_bootstrap_v80(
        pass_t["arm2_real_transfer"], rand_pass_mat, n_bootstrap=n_bootstrap, seed=seed + 200
    )
    rand_syn_mat = torch.stack([syn_t[rk] for rk in sorted_rand_keys], dim=0)
    random_panel_syntax = crossed_random_panel_bootstrap_v80(
        syn_t["arm2_real_transfer"], rand_syn_mat, n_bootstrap=n_bootstrap, seed=seed + 300
    )

    iut_max_p = max(iut_component_ps)
    # B03: Hard confirmatory floors ALWAYS enforced even on direct API / programmatic calls!
    eff_min_comparators = max(7, int(min_comparators))
    eff_min_tasks = 200
    comparators_ok = len(iut_component_ps) >= eff_min_comparators
    sample_size_ok = n_tasks >= eff_min_tasks
    block_reasons = list(gate_block_reasons)
    if not required_gates_passed and len(block_reasons) == 0:
        block_reasons.append("required_upstream_gates_failed")
    if not comparators_ok:
        block_reasons.append(f"insufficient_comparators({len(iut_component_ps)}<{eff_min_comparators})")
    if not sample_size_ok:
        block_reasons.append(f"insufficient_confirmatory_tasks({n_tasks}<{eff_min_tasks})")

    confirmatory_pass = bool(
        required_gates_passed
        and comparators_ok
        and sample_size_ok
        and iut_max_p <= 0.05
        and random_panel_pass["paired_ci95_pp"][0] > 0.0
    )

    arm_summaries = {
        name: {
            "num_tasks": n_tasks,
            "passed": sum(1 for x in pass_vecs[name] if x),
            "pass_at_1_pct": 100.0 * float(sum(1 for x in pass_vecs[name] if x)) / float(n_tasks),
            "syntax_valid": sum(1 for x in syn_vecs[name] if x),
            "syntax_valid_pct": 100.0 * float(sum(1 for x in syn_vecs[name] if x)) / float(n_tasks),
            "newly_invalid_vs_before": sum(
                1 for a, b in zip(syn_vecs[name], syn_vecs["arm1_before"], strict=True) if b and not a
            ),
        }
        for name in all_arms
    }

    return {
        "num_tasks": n_tasks,
        "task_ids": list(task_order),
        "arm_summaries": arm_summaries,
        "comparisons_pass_at_1": comparisons_pass,
        "comparisons_syntax_valid": comparisons_syntax,
        "random_panel_pass_at_1": {"seed_arms": sorted_rand_keys, **random_panel_pass},
        "random_panel_syntax_valid": {"seed_arms": sorted_rand_keys, **random_panel_syntax},
        "confirmatory_iut": {
            "num_comparators": len(iut_component_ps),
            "min_comparators_required": int(min_comparators),
            "required_gates_passed": bool(required_gates_passed),
            "gate_block_reasons": block_reasons,
            "component_p_values": iut_component_ps,
            "intersection_union_p_max": float(iut_max_p),
            "random_panel_ci95_positive": bool(random_panel_pass["paired_ci95_pp"][0] > 0.0),
            "confirmatory_superiority_passed": confirmatory_pass,
        },
    }
