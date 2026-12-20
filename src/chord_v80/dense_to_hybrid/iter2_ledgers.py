# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Iteration-2 affine window ledgers, trace-cumulant byte accounting, and 5 O(1) tracks (`DHI01`–`DHI17`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from chord_v80.dense_to_hybrid.ledgers import (
    QWEN25_0P5B_HEAD_DIM,
    QWEN25_0P5B_NUM_KV_HEADS,
    QWEN25_0P5B_NUM_LAYERS,
    adaptive_bounded_group_bytes_v80,
    design_d_group_bytes_v80,
    exact_streaming_cache_ledger_v80,
)
from chord_v80.dense_to_hybrid.validators import _validate_bool_strict, _validate_int_strict

ITER2_CANDIDATE_WINDOWS: tuple[int, ...] = (16, 32, 64, 128, 256)


def design_d_group_bytes_iter2_v80(
    window_size: int,
    *,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    kv_elem_bytes: int = 2,
    state_elem_bytes: int = 4,
    include_trace_cumulant: bool = False,
) -> int:
    """Exact Design-D KV-group bytes with transparent ``+4 B`` trace-cumulant accounting (``DHI01``/``DHI05``)."""
    inc_tau = _validate_bool_strict(include_trace_cumulant, "include_trace_cumulant")
    sb = _validate_int_strict(state_elem_bytes, "state_elem_bytes", min_val=1)
    base_b = design_d_group_bytes_v80(
        window_size,
        sink_tokens=sink_tokens,
        head_dim=head_dim,
        kv_elem_bytes=kv_elem_bytes,
        state_elem_bytes=sb,
    )
    return base_b + (sb if inc_tau else 0)


def verify_affine_window_conservation_v80(
    windows_a: Sequence[int],
    windows_b: Sequence[int],
    *,
    sink_tokens: int = 4,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    include_trace_cumulant: bool = False,
) -> dict[str, Any]:
    """Verify Lean ``DHI01``: equal group count and equal ``sum(W_i)`` imply bit-exact equal total bytes."""
    wa = [_validate_int_strict(w, "window_a", min_val=0) for w in windows_a]
    wb = [_validate_int_strict(w, "window_b", min_val=0) for w in windows_b]
    bytes_a = sum(
        design_d_group_bytes_iter2_v80(
            w, sink_tokens=sink_tokens, head_dim=head_dim, include_trace_cumulant=include_trace_cumulant
        )
        for w in wa
    )
    bytes_b = sum(
        design_d_group_bytes_iter2_v80(
            w, sink_tokens=sink_tokens, head_dim=head_dim, include_trace_cumulant=include_trace_cumulant
        )
        for w in wb
    )
    same_count = len(wa) == len(wb)
    same_sum = sum(wa) == sum(wb)
    return {
        "count_a": len(wa),
        "count_b": len(wb),
        "window_sum_a": sum(wa),
        "window_sum_b": sum(wb),
        "bytes_a": bytes_a,
        "bytes_b": bytes_b,
        "conserved_equal_bytes": same_count and same_sum and (bytes_a == bytes_b),
    }


@dataclass(frozen=True)
class Iter2TrackSpecV80:
    """Immutable specification for one preregistered Iteration-2 ``O(1)`` streaming track (``DHI16``–``DHI17``)."""

    name: str
    n_ab1024: int
    n_ab512: int
    window_sum_budget: int
    candidate_windows: tuple[int, ...] = ITER2_CANDIDATE_WINDOWS
    sink_tokens: int = 4
    ab_window_size: int = 32
    write_rank: int = 3
    include_trace_cumulant: bool = True
    reference_window_hist: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Iter2TrackSpecV80.name must be a nonempty string")
        _validate_int_strict(self.n_ab1024, "n_ab1024", min_val=0)
        _validate_int_strict(self.n_ab512, "n_ab512", min_val=0)
        _validate_int_strict(self.window_sum_budget, "window_sum_budget", min_val=0)
        _validate_int_strict(self.sink_tokens, "sink_tokens", min_val=0, max_val=256)
        _validate_int_strict(self.ab_window_size, "ab_window_size", min_val=0)
        _validate_int_strict(self.write_rank, "write_rank", min_val=1, max_val=3)
        _validate_bool_strict(self.include_trace_cumulant, "include_trace_cumulant")
        if not self.candidate_windows:
            raise ValueError("candidate_windows must be nonempty")
        prev = -1
        for w in self.candidate_windows:
            wi = _validate_int_strict(w, "candidate_window", min_val=0)
            if wi <= prev:
                raise ValueError(f"candidate_windows must be strictly increasing, got {self.candidate_windows}")
            prev = wi


def iter2_track_exact_bytes_v80(
    spec: Iter2TrackSpecV80,
    *,
    n_sites: int,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    seqlen_ref: int = 8192,
) -> dict[str, Any]:
    """Compute exact raw affine bytes (matching Lean ``DHI16``) and trace-adjusted bytes (``+4 B/conv group``)."""
    ns = _validate_int_strict(n_sites, "n_sites", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    t_ref = _validate_int_strict(seqlen_ref, "seqlen_ref", min_val=1)
    n_ret = spec.n_ab1024 + spec.n_ab512
    if n_ret > ns:
        raise ValueError(f"Track {spec.name!r}: retained groups ({n_ret}) > n_sites ({ns})")
    n_conv = ns - n_ret
    b_ab1024 = adaptive_bounded_group_bytes_v80(
        1024, window_size=spec.ab_window_size, sink_tokens=spec.sink_tokens, head_dim=d
    )
    b_ab512 = adaptive_bounded_group_bytes_v80(
        512, window_size=spec.ab_window_size, sink_tokens=spec.sink_tokens, head_dim=d
    )
    fixed_dd_0 = design_d_group_bytes_v80(0, sink_tokens=spec.sink_tokens, head_dim=d)
    per_tok_bytes = 2 * d * 2  # BF16/FP16 K+V per token

    raw_bytes = (
        spec.n_ab1024 * b_ab1024
        + spec.n_ab512 * b_ab512
        + n_conv * fixed_dd_0
        + spec.window_sum_budget * per_tok_bytes
    )
    trace_overhead = 4 * n_conv if spec.include_trace_cumulant else 0
    deployed_bytes = raw_bytes + trace_overhead
    dense_ref = ns * per_tok_bytes * t_ref
    dense_128k = ns * per_tok_bytes * 131_072
    return {
        "track_name": spec.name,
        "n_sites": ns,
        "n_ab1024": spec.n_ab1024,
        "n_ab512": spec.n_ab512,
        "n_converted_design_d": n_conv,
        "window_sum_budget": spec.window_sum_budget,
        "raw_affine_bytes": raw_bytes,
        "trace_cumulant_overhead_bytes": trace_overhead,
        "deployed_total_bytes": deployed_bytes,
        "compression_ratio_ref": dense_ref / float(deployed_bytes),
        "compression_ratio_128k": dense_128k / float(deployed_bytes),
    }


def _scale_iter2_track_for_sites(
    name: str,
    *,
    n_sites: int,
    frac_ab1024: float,
    frac_ab512: float,
    mean_w_target: float,
    candidate_windows: tuple[int, ...],
    write_rank: int,
    include_trace_cumulant: bool,
) -> Iter2TrackSpecV80:
    n_ab1024 = max(1 if frac_ab1024 > 0.0 else 0, round(n_sites * frac_ab1024))
    n_ab512 = round(n_sites * frac_ab512) if frac_ab512 > 0.0 else 0
    if n_ab1024 + n_ab512 >= n_sites:
        n_ab512 = 0
        n_ab1024 = max(0, n_sites - 1)
    n_conv = n_sites - n_ab1024 - n_ab512
    w_min = candidate_windows[0]
    w_max = candidate_windows[-1]
    step = 16
    raw_sum = round((n_conv * mean_w_target) / step) * step
    w_sum = max(n_conv * w_min, min(n_conv * w_max, raw_sum))
    return Iter2TrackSpecV80(
        name=name,
        n_ab1024=n_ab1024,
        n_ab512=n_ab512,
        window_sum_budget=w_sum,
        candidate_windows=candidate_windows,
        write_rank=write_rank,
        include_trace_cumulant=include_trace_cumulant,
    )


def build_iter2_preregistered_tracks_v80(
    *,
    n_layers: int = QWEN25_0P5B_NUM_LAYERS,
    n_kv_heads: int = QWEN25_0P5B_NUM_KV_HEADS,
    candidate_windows: tuple[int, ...] = ITER2_CANDIDATE_WINDOWS,
    write_rank: int = 3,
    include_trace_cumulant: bool = True,
) -> tuple[Iter2TrackSpecV80, ...]:
    """Build all 5 preregistered Iteration-2 tracks (exact Lean ``DHI16`` counts at 48 sites, scaled otherwise)."""
    nl = _validate_int_strict(n_layers, "n_layers", min_val=1)
    ng = _validate_int_strict(n_kv_heads, "n_kv_heads", min_val=1)
    n_sites = nl * ng
    if n_sites == 48 and candidate_windows == ITER2_CANDIDATE_WINDOWS:
        return (
            Iter2TrackSpecV80(
                name="Iter2_Bounded4_D18Beat_39p1x",
                n_ab1024=4,
                n_ab512=0,
                window_sum_budget=896,
                candidate_windows=candidate_windows,
                write_rank=write_rank,
                include_trace_cumulant=include_trace_cumulant,
                reference_window_hist=((64, 2), (32, 6), (16, 36)),
            ),
            Iter2TrackSpecV80(
                name="Iter2_Bounded4_Het_32p8x",
                n_ab1024=4,
                n_ab512=0,
                window_sum_budget=2816,
                candidate_windows=candidate_windows,
                write_rank=write_rank,
                include_trace_cumulant=include_trace_cumulant,
                reference_window_hist=((256, 4), (128, 4), (64, 10), (32, 14), (16, 12)),
            ),
            Iter2TrackSpecV80(
                name="Iter2_Bounded6_MixedCap_33p3x",
                n_ab1024=4,
                n_ab512=2,
                window_sum_budget=1280,
                candidate_windows=candidate_windows,
                write_rank=write_rank,
                include_trace_cumulant=include_trace_cumulant,
                reference_window_hist=((128, 2), (64, 4), (32, 12), (16, 24)),
            ),
            Iter2TrackSpecV80(
                name="Iter2_Bounded6_FullCap_30p0x",
                n_ab1024=6,
                n_ab512=0,
                window_sum_budget=1056,
                candidate_windows=candidate_windows,
                write_rank=write_rank,
                include_trace_cumulant=include_trace_cumulant,
                reference_window_hist=((128, 2), (64, 2), (32, 4), (16, 34)),
            ),
            Iter2TrackSpecV80(
                name="Iter2_Split12_v2_Het_18p1x",
                n_ab1024=12,
                n_ab512=0,
                window_sum_budget=1088,
                candidate_windows=candidate_windows,
                write_rank=write_rank,
                include_trace_cumulant=include_trace_cumulant,
                reference_window_hist=((128, 2), (64, 4), (32, 6), (16, 24)),
            ),
        )
    return (
        _scale_iter2_track_for_sites(
            "Iter2_Bounded4_D18Beat_39p1x",
            n_sites=n_sites,
            frac_ab1024=4.0 / 48.0,
            frac_ab512=0.0,
            mean_w_target=896.0 / 44.0,
            candidate_windows=candidate_windows,
            write_rank=write_rank,
            include_trace_cumulant=include_trace_cumulant,
        ),
        _scale_iter2_track_for_sites(
            "Iter2_Bounded4_Het_32p8x",
            n_sites=n_sites,
            frac_ab1024=4.0 / 48.0,
            frac_ab512=0.0,
            mean_w_target=64.0,
            candidate_windows=candidate_windows,
            write_rank=write_rank,
            include_trace_cumulant=include_trace_cumulant,
        ),
        _scale_iter2_track_for_sites(
            "Iter2_Bounded6_MixedCap_33p3x",
            n_sites=n_sites,
            frac_ab1024=4.0 / 48.0,
            frac_ab512=2.0 / 48.0,
            mean_w_target=1280.0 / 42.0,
            candidate_windows=candidate_windows,
            write_rank=write_rank,
            include_trace_cumulant=include_trace_cumulant,
        ),
        _scale_iter2_track_for_sites(
            "Iter2_Bounded6_FullCap_30p0x",
            n_sites=n_sites,
            frac_ab1024=6.0 / 48.0,
            frac_ab512=0.0,
            mean_w_target=1056.0 / 42.0,
            candidate_windows=candidate_windows,
            write_rank=write_rank,
            include_trace_cumulant=include_trace_cumulant,
        ),
        _scale_iter2_track_for_sites(
            "Iter2_Split12_v2_Het_18p1x",
            n_sites=n_sites,
            frac_ab1024=12.0 / 48.0,
            frac_ab512=0.0,
            mean_w_target=1088.0 / 36.0,
            candidate_windows=candidate_windows,
            write_rank=write_rank,
            include_trace_cumulant=include_trace_cumulant,
        ),
    )


def iter2_exact_streaming_cache_ledger_v80(
    seqlen: int = 8192,
    *,
    n_layers: int = QWEN25_0P5B_NUM_LAYERS,
    n_kv_heads: int = QWEN25_0P5B_NUM_KV_HEADS,
    head_dim: int = QWEN25_0P5B_HEAD_DIM,
    include_trace_cumulant: bool = False,
) -> dict[str, Any]:
    """Exact geometry-faithful Iteration-2 streaming cache ledger matching Lean ``DHI16``–``DHI17`` (``B03``)."""
    t = _validate_int_strict(seqlen, "seqlen", min_val=1)
    nl = _validate_int_strict(n_layers, "n_layers", min_val=1)
    ng = _validate_int_strict(n_kv_heads, "n_kv_heads", min_val=1)
    d = _validate_int_strict(head_dim, "head_dim", min_val=1)
    inc_tau = _validate_bool_strict(include_trace_cumulant, "include_trace_cumulant")
    n_sites = nl * ng
    dense_bytes = n_sites * (2 * d * 2) * t
    tracks = build_iter2_preregistered_tracks_v80(
        n_layers=nl, n_kv_heads=ng, include_trace_cumulant=inc_tau
    )
    track_bytes = {
        tr.name: iter2_track_exact_bytes_v80(tr, n_sites=n_sites, head_dim=d, seqlen_ref=t)
        for tr in tracks
    }
    ab512_b = adaptive_bounded_group_bytes_v80(512, window_size=32, sink_tokens=4, head_dim=d)
    ab1024_b = adaptive_bounded_group_bytes_v80(1024, window_size=32, sink_tokens=4, head_dim=d)
    out: dict[str, Any] = {
        "seqlen": t,
        "n_layers": nl,
        "n_kv_heads": ng,
        "head_dim": d,
        "include_trace_cumulant": inc_tau,
        "dense_bytes": dense_bytes,
        "bounded_cap1024_1group_bytes": ab1024_b,
        "bounded_cap512_1group_bytes": ab512_b,
        "tracks": track_bytes,
    }
    if nl == QWEN25_0P5B_NUM_LAYERS and ng == QWEN25_0P5B_NUM_KV_HEADS and d == QWEN25_0P5B_HEAD_DIM:
        out["d18_bytes"] = exact_streaming_cache_ledger_v80(t)["d18_bytes"]
    return out
