# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Chord v7.3 Lean-Synced Macro-Block Package (`macroblock_v73`).

Clean modular layout of `benchmarks/v7_0_transport/chord_v70_macroblock.py`:
  - `config_and_norms.py`: configs, verified presets, IEEE/FP bounds, norms, RoPE, Clos-3 & reversible rails
  - `delta_net.py`: Gated DeltaNet, `SegConjConv4SiLU`, oscillatory RoPE scan & Delta sub-layers
  - `grouped_paged.py`: exact, `anchor_exact`, `paged_secant` & `grouped_paged` attention + certificates
  - `model.py`: `ChordV70MacroBlock`, `ChordV70Model`, `QwenHybridTeacher` & official HF adapter
  - `selftest.py`: full FP64 Lean-identity & HF schema self-test suite (lazily loaded via PEP 562)
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

_THIS_INIT_PATH = Path(__file__).resolve()
_CORE_SUBMODULES: tuple[str, ...] = ("config_and_norms", "delta_net", "grouped_paged", "model")
_ALL_SUBMODULES: tuple[str, ...] = _CORE_SUBMODULES + ("selftest",)
_CANONICAL_PKG_NAMES: tuple[str, ...] = ("benchmarks.v7_0_transport.macroblock_v73", "macroblock_v73")


def _find_loaded_sibling_pkg() -> Any | None:
    """Return an already-initialized sibling alias of `macroblock_v73`, if loaded."""
    for cand_name in _CANONICAL_PKG_NAMES:
        if cand_name == __name__:
            continue
        mod = sys.modules.get(cand_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve() == _THIS_INIT_PATH and hasattr(mod, "ChordV70Model"):
            return mod
    return None


def _alias_submodules_from_sibling() -> None:
    """Reuse already-loaded submodule objects across bare and package-qualified imports."""
    sibling = _find_loaded_sibling_pkg()
    if sibling is None:
        return
    sib_prefix = sibling.__name__
    for sub in _ALL_SUBMODULES:
        sub_mod = sys.modules.get(f"{sib_prefix}.{sub}")
        if sub_mod is not None:
            sys.modules.setdefault(f"{__name__}.{sub}", sub_mod)


_alias_submodules_from_sibling()

from .config_and_norms import (
    AlternatingRailSwiGLUV70,
    ChordV70Config,
    Clos3LinearV70,
    QwenHybridTeacherConfig,
    RMSNormGatedV70,
    RMSNormV70,
    SwiGLUFFNV70,
    _all_safe_normal_or_zero_f64,
    _batched_validated_spectral_ub_f64,
    _compute_doc_segment_ids,
    _gamma_f64,
    _gamma_f64_tensor,
    _gamma_for_dtype,
    _has_ieee_subnormal_or_nonfinite,
    _ieee_subnormal_or_nonfinite_mask,
    _is_safe_normal_f64,
    _make_linear_or_clos3,
    _max_cert_f64,
    _nan_to_inf_max_f64,
    _safe_normal_mask_f64,
    _scaled_l2_norm,
    _validated_spectral_ub_f64,
    apply_partial_rope,
    planted_128_teacher_config,
    qwen35_0p8b_config,
    qwen38_27b_config,
    rms_norm_v70,
)
from .delta_net import (
    ChordV70DeltaBank,
    ChordV70DeltaSubLayer,
    OscillatoryRoPEScanV70,
    QwenDeltaSubLayer,
    QwenGatedDeltaNetMixer,
    SegConjConv4SiLU,
    _safe_l2_norm,
    delta_post_read_from_pre_read,
    doc_masked_causal_conv1d,
    run_gated_delta_recurrence,
)
from .grouped_paged import (
    PositiveNullAnchorPagedAttentionV70,
    _LazyPagedSecantCert,
    _exact_attn_fp_bound,
)
from .model import (
    CanonicalAttnSubLayerWeights,
    CanonicalDeltaSubLayerWeights,
    CanonicalMacroBlockWeights,
    CanonicalTeacherWeights,
    ChordV70AttnSubLayer,
    ChordV70MacroBlock,
    ChordV70Model,
    QwenAttnSubLayer,
    QwenHybridTeacher,
    QwenHybridTeacherBlock,
    QwenHybridTeacherModel,
    _check_tensor,
    _export_hf_rmsnorm_weight,
    _resolve_norm_gain,
    _resolve_teacher_config,
    _resolve_tied_or_untied_lm_head,
    count_parameters,
    expected_hf_qwen_tensor_shapes,
    export_teacher_to_hf_state_dict,
    extract_qwen35_or_38_macroblocks,
)

_SELFTEST_EXPORTS: frozenset[str] = frozenset(
    {
        "_assert_finite_le",
        "_assert_raises",
        "_max_err_nan_prop",
        "main",
        "self_test",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SELFTEST_EXPORTS:
        selftest_mod = sys.modules.get(f"{__name__}.selftest")
        if selftest_mod is None:
            sibling = _find_loaded_sibling_pkg()
            if sibling is not None:
                selftest_mod = sys.modules.get(f"{sibling.__name__}.selftest")
                if selftest_mod is not None:
                    sys.modules.setdefault(f"{__name__}.selftest", selftest_mod)
        if selftest_mod is None:
            selftest_mod = importlib.import_module(".selftest", __name__)
        for cand_name in _CANONICAL_PKG_NAMES:
            if cand_name != __name__ and cand_name in sys.modules:
                sys.modules.setdefault(f"{cand_name}.selftest", selftest_mod)
        val = getattr(selftest_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SELFTEST_EXPORTS))


__all__ = [
    "AlternatingRailSwiGLUV70",
    "CanonicalAttnSubLayerWeights",
    "CanonicalDeltaSubLayerWeights",
    "CanonicalMacroBlockWeights",
    "CanonicalTeacherWeights",
    "ChordV70AttnSubLayer",
    "ChordV70Config",
    "ChordV70DeltaBank",
    "ChordV70DeltaSubLayer",
    "ChordV70MacroBlock",
    "ChordV70Model",
    "Clos3LinearV70",
    "OscillatoryRoPEScanV70",
    "PositiveNullAnchorPagedAttentionV70",
    "QwenAttnSubLayer",
    "QwenDeltaSubLayer",
    "QwenGatedDeltaNetMixer",
    "QwenHybridTeacher",
    "QwenHybridTeacherBlock",
    "QwenHybridTeacherConfig",
    "QwenHybridTeacherModel",
    "RMSNormGatedV70",
    "RMSNormV70",
    "SegConjConv4SiLU",
    "SwiGLUFFNV70",
    "apply_partial_rope",
    "count_parameters",
    "delta_post_read_from_pre_read",
    "doc_masked_causal_conv1d",
    "expected_hf_qwen_tensor_shapes",
    "export_teacher_to_hf_state_dict",
    "extract_qwen35_or_38_macroblocks",
    "main",
    "planted_128_teacher_config",
    "qwen35_0p8b_config",
    "qwen38_27b_config",
    "rms_norm_v70",
    "run_gated_delta_recurrence",
    "self_test",
]
