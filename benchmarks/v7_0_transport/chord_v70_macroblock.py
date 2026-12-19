# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.0 Lean-Synced Macro-Block Student, Hybrid Teacher Reference & HF Adapter.

Implements the Qwen3.5/3.8-isomorphic Chord v7.0 student architecture synchronized with
`Chord/ATGWeightTransportV70.lean` (`Chord.V70`, 57 verified public theorems):

  - Exact gain-free / unit-offset (`1 + w`) RMSNorm (`rms_norm_v70`, `RMSNormV70`,
    `RMSNormGatedV70`) matching `rmsNorm_orthogonal_equivariant` and
    `rmsNorm_retained_width_transport`.
  - Exact 3-factor Clos-Monarch linear layer (`Clos3LinearV70`) matching Lean `closDense`
    (`W[i, j] = B3[i] @ diag(B2[:, i, j]) @ B1[j]`) for both square and rectangular maps.
  - Exact document-segmented width-4 conjunctive SiLU convolution (`SegConjConv4SiLU`)
    matching `siluAct_eq_conj3_exact` and `segConjConv4_silu_exact`
    (`w_a = w_b = w_T / 2`, `w_c = 0`, `m2 = 1`, `m3 = 0`).
  - Exact Delta pre-read to post-read algebraic lift (`delta_post_read_from_pre_read`)
    matching `delta_postRead_from_preRead` with zero extra recurrent state and native
    asymmetric `(r_k, r_v)` Delta state banks (`r_k != r_v`).
  - Optional BIBO-stable oscillatory RoPE complex-pole scan (`OscillatoryRoPEScanV70`)
    matching `oscRoPEScan` and `oscillatory_rope_scan_bibo`.
  - Intermediate semantic paged retrieval interface at EVERY macro-block boundary
    (`PositiveNullAnchorPagedAttentionV70`) supporting:
      * `"exact"`: causal partial-RoPE gated GQA attention,
      * `"anchor_exact"`: exact positive-null anchor embedding
        matching `ordinarySoftmax_anchor_and_cov_invariant` (`C'_c = C_c`) with
        cancellation-free unshifted accumulation,
      * `"paged_secant"`: local exact window + exact Lean §VI.4 symmetric-ball rank-r
        Secant Page Cache (`pageSecantZ`, `pageSecantLowRankApprox`) returning per-query/head
        pre-gate retrieval error certificates (`eps_r`, separating analytical secant error
        from a conservative FP rounding enclosure) matching
        `paged_secantLowRank_retrieval_cert` / `paged_ball_mixed_secant_remote_cert`.
  - Multi-stage (`>= 2`) SwiGLU FFN on alternating reversible rails
    (`AlternatingRailSwiGLUV70`, invertible on the two-rail pair `(u, v)` via
    `forward_rails` / `inverse`, paired with `SwiGLUFFNV70` sub-layers).
  - Clean `QwenHybridTeacher` reference (3x Gated DeltaNet + 1x Partial-RoPE Gated Full
    Attention per macro-block) and official HuggingFace `Qwen3_5ForConditionalGeneration`
    language-backbone + LM-head (`Qwen3.5-0.8B` / `Qwen3.8-27B`) canonical weight adapter
    `extract_qwen35_or_38_macroblocks`.

Implementation is cleanly modularized under `benchmarks/v7_0_transport/macroblock_v73/`:
  - `macroblock_v73/config_and_norms.py`
  - `macroblock_v73/delta_net.py`
  - `macroblock_v73/grouped_paged.py`
  - `macroblock_v73/model.py`
  - `macroblock_v73/selftest.py`

This module remains a 100% backward-compatible re-export facade (every public and
`_`-prefixed symbol from the original monolith) and CLI `--self-test` entrypoint.
"""
from __future__ import annotations

import importlib as _importlib
import sys as _sys
from pathlib import Path as _Path

_v70_dir = _Path(__file__).resolve().parent
_pkg_init = (_v70_dir / "macroblock_v73" / "__init__.py").resolve()


def _resolve_canonical_macroblock_pkg():
    for _cand in ("benchmarks.v7_0_transport.macroblock_v73", "macroblock_v73"):
        _mod = _sys.modules.get(_cand)
        if _mod is not None:
            _mf = getattr(_mod, "__file__", None)
            if _mf and _Path(_mf).resolve() == _pkg_init and hasattr(_mod, "ChordV70Model"):
                return _mod
    if __package__:
        return _importlib.import_module(f"{__package__}.macroblock_v73")
    _v70_str = str(_v70_dir)
    _added = False
    if _v70_str not in _sys.path:
        _sys.path.insert(0, _v70_str)
        _added = True
    try:
        return _importlib.import_module("macroblock_v73")
    finally:
        if _added and _v70_str in _sys.path:
            _sys.path.remove(_v70_str)


_macroblock_pkg = _resolve_canonical_macroblock_pkg()
_macroblock_selftest = _sys.modules.get(f"{_macroblock_pkg.__name__}.selftest")
if _macroblock_selftest is None:
    _macroblock_selftest = _importlib.import_module(f"{_macroblock_pkg.__name__}.selftest")
for _cand in ("benchmarks.v7_0_transport.macroblock_v73", "macroblock_v73"):
    if _cand in _sys.modules:
        _sys.modules.setdefault(f"{_cand}.selftest", _macroblock_selftest)
del _importlib, _sys, _Path, _v70_dir, _pkg_init, _resolve_canonical_macroblock_pkg, _cand

# Configs, presets, IEEE/FP bounds, norms, RoPE, Clos-3 & reversible rails
QwenHybridTeacherConfig = _macroblock_pkg.QwenHybridTeacherConfig
planted_128_teacher_config = _macroblock_pkg.planted_128_teacher_config
qwen35_0p8b_config = _macroblock_pkg.qwen35_0p8b_config
qwen38_27b_config = _macroblock_pkg.qwen38_27b_config
ChordV70Config = _macroblock_pkg.ChordV70Config
_scaled_l2_norm = _macroblock_pkg._scaled_l2_norm
_ieee_subnormal_or_nonfinite_mask = _macroblock_pkg._ieee_subnormal_or_nonfinite_mask
_has_ieee_subnormal_or_nonfinite = _macroblock_pkg._has_ieee_subnormal_or_nonfinite
_is_safe_normal_f64 = _macroblock_pkg._is_safe_normal_f64
_all_safe_normal_or_zero_f64 = _macroblock_pkg._all_safe_normal_or_zero_f64
_gamma_for_dtype = _macroblock_pkg._gamma_for_dtype
_validated_spectral_ub_f64 = _macroblock_pkg._validated_spectral_ub_f64
_safe_normal_mask_f64 = _macroblock_pkg._safe_normal_mask_f64
_nan_to_inf_max_f64 = _macroblock_pkg._nan_to_inf_max_f64
_gamma_f64_tensor = _macroblock_pkg._gamma_f64_tensor
_batched_validated_spectral_ub_f64 = _macroblock_pkg._batched_validated_spectral_ub_f64
_gamma_f64 = _macroblock_pkg._gamma_f64
_max_cert_f64 = _macroblock_pkg._max_cert_f64
_compute_doc_segment_ids = _macroblock_pkg._compute_doc_segment_ids
rms_norm_v70 = _macroblock_pkg.rms_norm_v70
RMSNormV70 = _macroblock_pkg.RMSNormV70
RMSNormGatedV70 = _macroblock_pkg.RMSNormGatedV70
Clos3LinearV70 = _macroblock_pkg.Clos3LinearV70
_make_linear_or_clos3 = _macroblock_pkg._make_linear_or_clos3
apply_partial_rope = _macroblock_pkg.apply_partial_rope
SwiGLUFFNV70 = _macroblock_pkg.SwiGLUFFNV70
AlternatingRailSwiGLUV70 = _macroblock_pkg.AlternatingRailSwiGLUV70

# Gated DeltaNet, conjunctive SiLU conv, oscillatory RoPE scan & Delta sub-layers
doc_masked_causal_conv1d = _macroblock_pkg.doc_masked_causal_conv1d
SegConjConv4SiLU = _macroblock_pkg.SegConjConv4SiLU
delta_post_read_from_pre_read = _macroblock_pkg.delta_post_read_from_pre_read
_safe_l2_norm = _macroblock_pkg._safe_l2_norm
run_gated_delta_recurrence = _macroblock_pkg.run_gated_delta_recurrence
OscillatoryRoPEScanV70 = _macroblock_pkg.OscillatoryRoPEScanV70
ChordV70DeltaBank = _macroblock_pkg.ChordV70DeltaBank
ChordV70DeltaSubLayer = _macroblock_pkg.ChordV70DeltaSubLayer
QwenGatedDeltaNetMixer = _macroblock_pkg.QwenGatedDeltaNetMixer
QwenDeltaSubLayer = _macroblock_pkg.QwenDeltaSubLayer

# Exact, positive-null anchor, paged-secant & grouped-paged attention + certificates
_LazyPagedSecantCert = _macroblock_pkg._LazyPagedSecantCert
_exact_attn_fp_bound = _macroblock_pkg._exact_attn_fp_bound
PositiveNullAnchorPagedAttentionV70 = _macroblock_pkg.PositiveNullAnchorPagedAttentionV70

# MacroBlock, Student/Teacher Models & official HF Qwen3.5/3.8 adapter
ChordV70AttnSubLayer = _macroblock_pkg.ChordV70AttnSubLayer
ChordV70MacroBlock = _macroblock_pkg.ChordV70MacroBlock
ChordV70Model = _macroblock_pkg.ChordV70Model
QwenAttnSubLayer = _macroblock_pkg.QwenAttnSubLayer
QwenHybridTeacherBlock = _macroblock_pkg.QwenHybridTeacherBlock
QwenHybridTeacher = _macroblock_pkg.QwenHybridTeacher
QwenHybridTeacherModel = _macroblock_pkg.QwenHybridTeacherModel
CanonicalDeltaSubLayerWeights = _macroblock_pkg.CanonicalDeltaSubLayerWeights
CanonicalAttnSubLayerWeights = _macroblock_pkg.CanonicalAttnSubLayerWeights
CanonicalMacroBlockWeights = _macroblock_pkg.CanonicalMacroBlockWeights
CanonicalTeacherWeights = _macroblock_pkg.CanonicalTeacherWeights
_resolve_teacher_config = _macroblock_pkg._resolve_teacher_config
_check_tensor = _macroblock_pkg._check_tensor
_resolve_norm_gain = _macroblock_pkg._resolve_norm_gain
_resolve_tied_or_untied_lm_head = _macroblock_pkg._resolve_tied_or_untied_lm_head
extract_qwen35_or_38_macroblocks = _macroblock_pkg.extract_qwen35_or_38_macroblocks
_export_hf_rmsnorm_weight = _macroblock_pkg._export_hf_rmsnorm_weight
export_teacher_to_hf_state_dict = _macroblock_pkg.export_teacher_to_hf_state_dict
expected_hf_qwen_tensor_shapes = _macroblock_pkg.expected_hf_qwen_tensor_shapes
count_parameters = _macroblock_pkg.count_parameters

# Self-test helpers & CLI entrypoint
_max_err_nan_prop = _macroblock_selftest._max_err_nan_prop
_assert_finite_le = _macroblock_selftest._assert_finite_le
_assert_raises = _macroblock_selftest._assert_raises
self_test = _macroblock_selftest.self_test
main = _macroblock_selftest.main

__all__ = list(_macroblock_pkg.__all__)


if __name__ == "__main__":
    main()
