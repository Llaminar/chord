# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Matched-byte intra-layer KV-group split planners (pure-GPU & host export, §2.7, §2.13)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.bellman import (
    BellmanCertificateV80,
    gpu_joint_bellman_dp_certified_v80,
)
from chord_v80.dense_to_hybrid.ledgers import (
    QWEN25_0P5B_HEAD_DIM,
    DenseToHybridRecipeConfigV80,
    GroupRoutingSpecV80,
    compute_group_storage_bytes_v80,
)
from chord_v80.dense_to_hybrid.validators import (
    GroupOperatorModeV80,
    _no_autocast_ctx,
    _validate_bool_strict,
    _validate_int_strict,
)


def build_matched_byte_split_plan_gpu_v80(
    single_group_kl: Tensor,
    single_group_ret: Tensor,
    *,
    single_group_kl_w26: Tensor | None = None,
    single_group_ret_w26: Tensor | None = None,
    n_retained_groups: int = 12,
    retained_mode: GroupOperatorModeV80 = "static_dyadic",
    seqlen: int = 8192,
    converted_window: int = 32,
    n_w26_groups: int = 6,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_count: bool = True,
) -> tuple[BellmanCertificateV80, int, int, int, bool]:
    """100% pure-device equal-byte intra-layer Bellman DP (``B06``/``B17``: ZERO ``lift_fresh``, ZERO host syncs).

    When ``n_w26_groups > 0``, encodes exact ``(n_retained, n_w26)`` in radix ``R = n_sites + 1``
    so the Bellman DP certifies the EXACT 3-action table
    ``{0: design_d(W=converted_window), 1: design_d(W=26), 2: retained_mode}`` that will be materialized.
    Returns ``(cert, b_dd, b_dd26, b_ret, uses_three_actions)``.
    """
    if (
        single_group_kl.ndim != 2
        or single_group_ret.ndim != 2
        or tuple(single_group_kl.shape) != tuple(single_group_ret.shape)
    ):
        raise ValueError("single_group_kl and single_group_ret must be matching 2D [L, G] tensors")
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    exact_c = _validate_bool_strict(exact_count, "exact_count")
    n_layers, n_kv = int(single_group_kl.size(0)), int(single_group_kl.size(1))
    n_sites = n_layers * n_kv
    n_ret = _validate_int_strict(n_retained_groups, "n_retained_groups", min_val=0, max_val=n_sites)
    n_w26 = _validate_int_strict(n_w26_groups, "n_w26_groups", min_val=0, max_val=n_sites)
    dev = single_group_kl.device

    b_ret = compute_group_storage_bytes_v80(
        retained_mode,
        seqlen,
        window_size=r_cfg.adaptive_window,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
        archive_capacity=r_cfg.bounded_archive_capacity,
    )
    b_dd = compute_group_storage_bytes_v80(
        "design_d",
        seqlen,
        window_size=converted_window,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
    )
    b_dd26 = compute_group_storage_bytes_v80(
        "design_d",
        seqlen,
        window_size=26,
        sink_tokens=r_cfg.sink_tokens,
        page_size=r_cfg.page_size,
        head_dim=head_dim,
    )

    with _no_autocast_ctx(dev):
        kl32_f = single_group_kl.reshape(n_sites).to(dtype=torch.float64)
        ret32_f = single_group_ret.reshape(n_sites).to(dtype=torch.float64)
        z_col = torch.zeros((n_sites,), device=dev, dtype=torch.float64)

        if n_w26 > 0 and converted_window != 26:
            kl26_f = (
                kl32_f
                if single_group_kl_w26 is None
                else single_group_kl_w26.to(device=dev, dtype=torch.float64).reshape(n_sites)
            )
            ret26_f = (
                ret32_f
                if single_group_ret_w26 is None
                else single_group_ret_w26.to(device=dev, dtype=torch.float64).reshape(n_sites)
            )
            radix = n_sites + 1
            kl_mat = torch.stack((kl32_f, kl26_f, z_col), dim=1)
            ret_mat = torch.stack((ret32_f, ret26_f, z_col), dim=1)
            byt_mat = torch.stack(
                (
                    torch.full((n_sites,), b_dd, device=dev, dtype=torch.int64),
                    torch.full((n_sites,), b_dd26, device=dev, dtype=torch.int64),
                    torch.full((n_sites,), b_ret, device=dev, dtype=torch.int64),
                ),
                dim=1,
            )
            bin_mat = torch.stack(
                (
                    torch.zeros((n_sites,), device=dev, dtype=torch.int64),
                    torch.ones((n_sites,), device=dev, dtype=torch.int64),
                    torch.full((n_sites,), radix, device=dev, dtype=torch.int64),
                ),
                dim=1,
            )
            target_bin = n_ret * radix + n_w26
            val_mat = torch.ones((n_sites, 3), device=dev, dtype=torch.bool)
            cert = gpu_joint_bellman_dp_certified_v80(
                kl_mat,
                ret_mat,
                byt_mat,
                bin_mat,
                val_mat,
                target_bin,
                price_kl=r_cfg.price_kl,
                price_ret=r_cfg.price_retrieval,
                price_bytes=r_cfg.price_bytes,
                unit_bytes=1,
                discretization_exact=True,
                max_bin_rounding_bytes=0,
                exact_budget_bin=True,
            )
            return cert, b_dd, b_dd26, b_ret, True

        kl_mat = torch.stack((kl32_f, z_col), dim=1)
        ret_mat = torch.stack((ret32_f, z_col), dim=1)
        byt_mat = torch.stack(
            (
                torch.full((n_sites,), b_dd, device=dev, dtype=torch.int64),
                torch.full((n_sites,), b_ret, device=dev, dtype=torch.int64),
            ),
            dim=1,
        )
        bin_mat = torch.stack(
            (
                torch.zeros((n_sites,), device=dev, dtype=torch.int64),
                torch.ones((n_sites,), device=dev, dtype=torch.int64),
            ),
            dim=1,
        )
        cert = gpu_joint_bellman_dp_certified_v80(
            kl_mat,
            ret_mat,
            byt_mat,
            bin_mat,
            torch.ones((n_sites, 2), device=dev, dtype=torch.bool),
            n_ret,
            price_kl=r_cfg.price_kl,
            price_ret=r_cfg.price_retrieval,
            price_bytes=r_cfg.price_bytes,
            unit_bytes=max(1, abs(b_ret - b_dd)),
            discretization_exact=True,
            max_bin_rounding_bytes=0,
            exact_budget_bin=exact_c,
        )
        return cert, b_dd, b_dd26, b_ret, False


def build_matched_byte_split_plan_v80(
    single_group_kl: Sequence[Sequence[float]] | Tensor,
    single_group_ret: Sequence[Sequence[float]] | Tensor,
    *,
    single_group_kl_w26: Sequence[Sequence[float]] | Tensor | None = None,
    single_group_ret_w26: Sequence[Sequence[float]] | Tensor | None = None,
    n_retained_groups: int = 12,
    retained_mode: GroupOperatorModeV80 = "static_dyadic",
    seqlen: int = 8192,
    converted_window: int = 32,
    n_w26_groups: int = 6,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    cfg: DenseToHybridRecipeConfigV80 | None = None,
    exact_count: bool = True,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Construct exact certified equal-byte intra-layer KV-group split plan (``B06``/``B07``/``B17``, §2.7, §2.13)."""
    r_cfg = DenseToHybridRecipeConfigV80() if cfg is None else cfg
    if isinstance(single_group_kl, Tensor):
        if single_group_kl.ndim != 2 or int(single_group_kl.size(0)) == 0 or int(single_group_kl.size(1)) == 0:
            raise ValueError("single_group_kl must be a nonempty 2D tensor")
        n_layers, n_kv = int(single_group_kl.size(0)), int(single_group_kl.size(1))
        dev = single_group_kl.device if device is None else device
        kl_t = single_group_kl.to(device=dev, dtype=torch.float64)
    else:
        n_layers = len(single_group_kl)
        if n_layers == 0 or len(single_group_kl[0]) == 0:
            raise ValueError("single_group_kl must be a nonempty 2D table")
        n_kv = len(single_group_kl[0])
        dev = device if device is not None else (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        kl_t = torch.tensor([[float(x) for x in row] for row in single_group_kl], dtype=torch.float64, device=dev)

    ret_t = (
        single_group_ret.to(device=dev, dtype=torch.float64)
        if isinstance(single_group_ret, Tensor)
        else torch.tensor([[float(x) for x in row] for row in single_group_ret], dtype=torch.float64, device=dev)
    )
    kl26_t = (
        None
        if single_group_kl_w26 is None
        else (
            single_group_kl_w26.to(device=dev, dtype=torch.float64)
            if isinstance(single_group_kl_w26, Tensor)
            else torch.tensor(
                [[float(x) for x in row] for row in single_group_kl_w26], dtype=torch.float64, device=dev
            )
        )
    )
    ret26_t = (
        None
        if single_group_ret_w26 is None
        else (
            single_group_ret_w26.to(device=dev, dtype=torch.float64)
            if isinstance(single_group_ret_w26, Tensor)
            else torch.tensor(
                [[float(x) for x in row] for row in single_group_ret_w26], dtype=torch.float64, device=dev
            )
        )
    )

    cert, b_dd, b_dd26, b_ret, uses_three = build_matched_byte_split_plan_gpu_v80(
        kl_t,
        ret_t,
        single_group_kl_w26=kl26_t,
        single_group_ret_w26=ret26_t,
        n_retained_groups=n_retained_groups,
        retained_mode=retained_mode,
        seqlen=seqlen,
        converted_window=converted_window,
        n_w26_groups=n_w26_groups,
        head_dim=head_dim,
        cfg=r_cfg,
        exact_count=exact_count,
    )
    is_feasible = bool(cert.feasible.item())
    if not is_feasible:
        return {
            "routing_grid": None,
            "retained_mask": None,
            "n_retained_groups": 0,
            "n_mixed_layers": 0,
            "total_exact_bytes": None,
            "bellman_selected_bytes": None,
            "bellman_feasible": False,
            "bellman_eps_slack": None,
            "bellman_delta_slack": None,
            "bellman_certified_gap": None,
        }

    acts = [int(x) for x in cert.selected_actions.detach().cpu().tolist()]
    ret_act = 2 if uses_three else 1
    routing_grid: list[list[GroupRoutingSpecV80]] = []
    total_exact_bytes = 0
    mixed_layers = 0
    for l_idx in range(n_layers):
        row_specs: list[GroupRoutingSpecV80] = []
        n_ret_l = 0
        for g_idx in range(n_kv):
            a = acts[l_idx * n_kv + g_idx]
            if a == ret_act:
                n_ret_l += 1
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode=retained_mode,
                        window_size=r_cfg.adaptive_window,
                        sink_tokens=r_cfg.sink_tokens,
                        page_size=r_cfg.page_size,
                        extra_page_budget=r_cfg.adaptive_extra_page_budget,
                        archive_capacity=r_cfg.bounded_archive_capacity,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_ret
            elif uses_three and a == 1:
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode="design_d",
                        window_size=26,
                        sink_tokens=r_cfg.sink_tokens,
                        write_rank=1,
                        page_size=r_cfg.page_size,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_dd26
            else:
                row_specs.append(
                    GroupRoutingSpecV80(
                        op_mode="design_d",
                        window_size=converted_window,
                        sink_tokens=r_cfg.sink_tokens,
                        write_rank=1,
                        page_size=r_cfg.page_size,
                        rotary_dim=head_dim,
                    )
                )
                total_exact_bytes += b_dd
        if 0 < n_ret_l < n_kv:
            mixed_layers += 1
        routing_grid.append(row_specs)

    cert_bytes = int(cert.selected_bytes.item())
    if total_exact_bytes != cert_bytes:
        raise RuntimeError(f"Certified vs materialized byte mismatch: {cert_bytes} != {total_exact_bytes}")
    eps_s = float(cert.eps_slack.item())
    del_s = float(cert.delta_slack.item())
    gap_s = float(cert.certified_gap.item())
    return {
        "routing_grid": routing_grid,
        "retained_mask": [[acts[l_i * n_kv + g_i] == ret_act for g_i in range(n_kv)] for l_i in range(n_layers)],
        "n_retained_groups": sum(1 for a in acts if a == ret_act),
        "n_mixed_layers": mixed_layers,
        "total_exact_bytes": total_exact_bytes,
        "bellman_selected_bytes": cert_bytes,
        "bellman_feasible": True,
        "bellman_eps_slack": eps_s if math.isfinite(eps_s) else None,
        "bellman_delta_slack": del_s if math.isfinite(del_s) else None,
        "bellman_certified_gap": gap_s if math.isfinite(gap_s) else None,
    }
