# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Zero-Backprop ATG Transpiler for ``mistralai/NemoChonk-Nano-95B-A7B-Preview``.

Implements the complete seven-stage zero-backpropagation ATG compilation pipeline, exact
95.19B / 6.76B structural parameter & KV-cache ledger, and computable end-to-end KLD lower/upper
bound certificates companion to ``Chord/NemoChonkNanoTransportV73.lean``:

  1. **Exact ``params.json`` Parser & Accounting (``NemoChonkNanoConfig``, ``ParameterLedgerV73``):**
     Strictly validates every integer, boolean, finite float, MQA/GDP/MTP/MoE/quantization
     invariant, schedule entry (``32 M, 8 *, 28 E, 4 -``), and ``dsa.sharing`` alignment at
     ``(5, 12, 21, 30, 39, 48, 57, 64)``. Computes exact integer main-text (``95,192,439,007``
     total / ``6,759,733,471`` active), routed experts (``90,194,313,216``), MTP (``3,300,300,288``
     / ``141,989,376`` active), Vision (``1,669,615,616``), quantized storage (``54,687,837,630`` B
     BF16-unemb / ``56,298,450,366`` B FP32-unemb), FP8 MQA KV cache (``4,096`` / ``5,280`` B/tok),
     and GDP FP32 state (``25,165,824`` B).
  2. **Stage (a) — ``32`` Gated DeltaProduct (``P=3``) Native Rank-3 WY Preservation:**
     Algebraically exact nilpotent ``3x3`` WY fused rank-3 update, ``doc_ids``-isolated causal conv4
     & recurrent state resets, and scale-adaptive symmetric ``3x3`` Jacobi rank-collapse
     (``P=3 -> 1``) Frobenius & operator-norm lower bounds.
  3. **Stage (b) — ``8`` NoPE DSA (``H_kv=1, topk=2048, FP8``) -> Chord ``O(T log T)`` Dyadic MQA:**
     Zero-RoPE (``rotary_dim=0, K=9``) bridge into cleared
     ``subquadratic_grouped_paged_v73.subquadratic_dyadic_attention`` with ``doc_ids`` isolation,
     zero future-``NaN`` leak, strictly tiled ``< T`` attention, exact non-canceling FP64 unselected
     omission mass + deployed-vs-FP64 cast discrepancy folded into ``eps_total``, and explicit
     shared-input vs cross-input reporting matching Lean ``dsa_dyadic_mqa_cert``.
  4. **Stage (c) — ``28`` MXFP4 Latent Shortcut MoE (``d_latent=768, shortcut_moe_pos1=true``):**
     OCP MXFP4 E2M1 + UE8M0 quantization along the configured input axis with 4-dtype
     (FP16/BF16/FP32/FP64) finite clamping, memory-bounded per-slot token-tiled dispatch (ZERO
     ``[T, topk, d_lat, f_e]`` materialization), zero-denom-safe ``NORMALIZED_SIGMOID + score-bias``
     routing, post-aggregation latent RMSNorm, and deployed latent-space cluster merging.
  5. **Stage (d) — ``4`` Dense Clamped-``ReLU^2`` (``C=16.0``) Fail-Closed OBS + 4-Layer Bellman DP:**
     Cholesky-verified SPD Group OBS with post-cast finiteness guard, deployed-dtype (including FP8
     QDQ) MSE rollback, and bit-identical sync/async 4-layer discrete Bellman DP width selection.
  6. **Stage (e) — ``3``-Stream Wide Residual Multi-Rail Transport:**
     Exact 3-rail preservation (``retention in [0.9, 1.0]``) + 72-sublayer ``3x3`` matrix-vector
     Lipschitz majorant populated from measured initial & per-layer perturbations verifying
     ``actual_final_rail_err <= wide3_rail_e72`` per Lean ``wide3_rail_budget_depth72``.
  7. **Stage (f) — Decoupled Untied ``V=262,144`` Multi-Tier Vocab + Tail Bias (0 ``[M, V]`` allocs):**
     Zero-waste Head-Tail storage with net-shrinkage guard (never expands live params even at
     ``V=2, 17``), strictly ``< V`` chunked LM-head iteration, deployed-precision tail-bias
     rollback, and shift-invariant zero-cancellation FP64 Bregman KL + centered-variance
     Fisher/Hoeffding sandwich (sound across extreme shifts, ``DBL_MAX``, and ``p`` underflow).
  8. **Stage (g) — Depth-3 MTP Drafter & 30L Vision Encoder Transport:**
     ``doc_ids``-isolated next-token conditioning, target-verifier step-1 acceptance + exact
     branch-weighted speculative tree acceptance, and tiled online-softmax 30L Vision + ``patch_merge``
     (zero ``[H, N, N]`` quadratic allocation at ``N=12,100`` patches!).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_THIS_FILE = Path(__file__).resolve()
_V70_DIR = _THIS_FILE.parent
_REPO_ROOT = _THIS_FILE.parents[2]
_LEAN_COMPANION_FILE = _REPO_ROOT / "Chord" / "NemoChonkNanoTransportV73.lean"

if __package__:
    from . import eval_suite_v73 as eval73  # noqa: E402
    from . import subquadratic_grouped_paged_v73 as dy73  # noqa: E402
else:
    for _p in (str(_REPO_ROOT), str(_V70_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import eval_suite_v73 as eval73  # noqa: E402
    import subquadratic_grouped_paged_v73 as dy73  # noqa: E402


# ============================================================================
# SECTION 1: Canonical Constants, Strict Validation & Exact 95B Ledger
# ============================================================================

CANONICAL_HYBRID_PATTERN: str = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)
CANONICAL_DSA_INDICES: tuple[int, ...] = (5, 12, 21, 30, 39, 48, 57, 64)
DEFAULT_PARAMS_JSON_PATH: Path = Path(
    "/home/dbsanfte/.gemini/antigravity-cli/brain/"
    "993d1820-b60b-4993-9c7e-84656c471a2c/scratch/nemochonk_nano_95b_params.json"
)


def _validate_int(
    val: Any, name: str, *, min_val: int = 0, max_val: int | None = None
) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val} (not bool/float), got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")
    return int(val)


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _validate_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f!r}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f!r}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f!r}")
    return f


def _validate_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val:
        raise ValueError(f"{name} must be non-empty str, got {val!r}")
    return val


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    stack = contextlib.ExitStack()
    stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
    if torch.cuda.is_available():
        stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
    return stack


@dataclass(frozen=True)
class NemoChonkNanoConfig:
    """Strictly validated architectural configuration for NemoChonk Nano (or faithful scaled replica)."""

    dim: int = 3072
    n_layers: int = 72
    hybrid_layer_pattern: str = CANONICAL_HYBRID_PATTERN
    vocab_size: int = 262144
    tied_embeddings: bool = False
    unemb_logits_in_fp32: bool = True
    max_position_embeddings: int = 1048576
    norm_eps: float = 1e-5
    # Stage (a): Gated DeltaProduct (GDP)
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    # Stage (b): NoPE DeepSeek Sparse Attention (DSA)
    n_heads: int = 16
    n_kv_heads: int = 1
    head_dim: int = 256
    dsa_topk: int = 2048
    dsa_idx_n_heads: int = 4
    dsa_idx_head_dim: int = 128
    dsa_idx_rope_head_dim: int = 0
    dsa_idx_norm_eps: float = 1e-6
    dsa_fp8_indexer: bool = True
    dsa_fp8_kv_cache: bool = True
    # Stage (c): MXFP4 Latent Shortcut MoE
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_num_shared_experts: int = 1
    moe_expert_latent_dim: int = 768
    moe_expert_hidden_dim: int = 4096
    moe_routed_scale: float = 3.16
    moe_expert_latent_rms_norm: bool = True
    moe_shortcut_moe_pos1: bool = True
    moe_experts_fake_quant: str = "mxfp4"
    moe_renorm_strategy: str = "NORMALIZED_SIGMOID"
    moe_use_load_balancing_bias: bool = True
    moe_router_bias_space: str = "score"
    # Stage (d): Dense Clamped-ReLU^2 FFN
    hidden_dim: int = 12288
    ffn_type: str = "squared_relu"
    squared_relu_tanh_clamp_scale: float = 16.0
    # Stage (e): 3-Stream Wide Residual
    wide_num_residuals: int = 3
    wide_embedding: bool = False
    wide_write_init_scale: float = 0.01
    wide_retention_init: float = 0.999
    wide_retention_max_forget: float = 0.1
    # Stage (g): Depth-3 MTP & 30L Vision Encoder
    mtp_n_layers: int = 1
    mtp_depth: int = 3
    mtp_is_moe: bool = True
    mtp_shortcut_moe: bool = True
    mtp_dsa_topk: int = 2048
    mtp_dsa_fp8_kv_cache: bool = False
    vision_num_hidden_layers: int = 30
    vision_hidden_size: int = 2048
    vision_intermediate_size: int = 6144
    vision_num_attention_heads: int = 16
    vision_patch_size: int = 14
    vision_spatial_merge_size: int = 2
    vision_image_size: int = 1540
    # Quantization & Dyadic
    quant_block_size_in: int = 32
    quant_format_weight: str = "fp8_e4m3"
    quant_format_act: str = "fp8_e4m3"
    use_fp8_linear_qdq: bool = False
    dyadic_window_size: int = 256

    def __post_init__(self) -> None:
        _validate_int(self.dim, "dim", min_val=1)
        _validate_int(self.n_layers, "n_layers", min_val=1)
        _validate_str(self.hybrid_layer_pattern, "hybrid_layer_pattern")
        if len(self.hybrid_layer_pattern) != self.n_layers:
            raise ValueError(
                f"hybrid_layer_pattern length {len(self.hybrid_layer_pattern)} != n_layers {self.n_layers}"
            )
        bad_chars = set(self.hybrid_layer_pattern) - {"M", "*", "E", "-"}
        if bad_chars:
            raise ValueError(f"Unexpected layer pattern symbols: {sorted(bad_chars)}")
        _validate_int(self.vocab_size, "vocab_size", min_val=2)
        if _validate_bool(self.tied_embeddings, "tied_embeddings"):
            raise ValueError("NemoChonk Nano requires tied_embeddings=False (untied E_in / E_out)")
        _validate_bool(self.unemb_logits_in_fp32, "unemb_logits_in_fp32")
        _validate_int(self.max_position_embeddings, "max_position_embeddings", min_val=1)
        _validate_float(self.norm_eps, "norm_eps", min_val=0.0, strict_min=True)

        # GDP (strict equal QK and V head counts for 1-to-1 head state [H, Dk, Dv])
        _validate_int(self.gdp_n_qk_heads, "gdp_n_qk_heads", min_val=1)
        _validate_int(self.gdp_n_v_heads, "gdp_n_v_heads", min_val=1)
        if self.gdp_n_qk_heads != self.gdp_n_v_heads:
            raise ValueError(
                f"Expected gdp_n_qk_heads == gdp_n_v_heads, got {self.gdp_n_qk_heads} vs {self.gdp_n_v_heads}"
            )
        _validate_int(self.gdp_qk_head_dim, "gdp_qk_head_dim", min_val=1)
        _validate_int(self.gdp_v_head_dim, "gdp_v_head_dim", min_val=1)
        _validate_int(self.gdp_conv_kernel_size, "gdp_conv_kernel_size", min_val=1)
        if _validate_int(self.gdp_num_householder, "gdp_num_householder", min_val=1) != 3:
            raise ValueError(f"Expected gdp_num_householder=3, got {self.gdp_num_householder}")

        # DSA (strict MQA n_kv_heads == 1 matching NemoChonk Nano & Chord MQA shared store)
        _validate_int(self.n_heads, "n_heads", min_val=1)
        if _validate_int(self.n_kv_heads, "n_kv_heads", min_val=1) != 1:
            raise ValueError(f"NemoChonk Nano DSA requires MQA n_kv_heads=1, got {self.n_kv_heads}")
        _validate_int(self.head_dim, "head_dim", min_val=1)
        _validate_int(self.dsa_topk, "dsa_topk", min_val=1)
        _validate_int(self.dsa_idx_n_heads, "dsa_idx_n_heads", min_val=1)
        _validate_int(self.dsa_idx_head_dim, "dsa_idx_head_dim", min_val=1)
        if _validate_int(self.dsa_idx_rope_head_dim, "dsa_idx_rope_head_dim", min_val=0) != 0:
            raise ValueError(f"Expected NoPE dsa_idx_rope_head_dim=0, got {self.dsa_idx_rope_head_dim}")
        _validate_float(self.dsa_idx_norm_eps, "dsa_idx_norm_eps", min_val=0.0, strict_min=True)
        _validate_bool(self.dsa_fp8_indexer, "dsa_fp8_indexer")
        _validate_bool(self.dsa_fp8_kv_cache, "dsa_fp8_kv_cache")

        # MoE (strict num_shared_experts == 1 & experts_fake_quant == "mxfp4")
        _validate_int(self.moe_num_experts, "moe_num_experts", min_val=1)
        _validate_int(self.moe_num_experts_per_tok, "moe_num_experts_per_tok", min_val=1)
        if self.moe_num_experts_per_tok > self.moe_num_experts:
            raise ValueError("moe_num_experts_per_tok cannot exceed moe_num_experts")
        if _validate_int(self.moe_num_shared_experts, "moe_num_shared_experts", min_val=1) != 1:
            raise ValueError(f"Expected moe_num_shared_experts=1, got {self.moe_num_shared_experts}")
        _validate_int(self.moe_expert_latent_dim, "moe_expert_latent_dim", min_val=1)
        _validate_int(self.moe_expert_hidden_dim, "moe_expert_hidden_dim", min_val=1)
        _validate_float(self.moe_routed_scale, "moe_routed_scale", min_val=0.0, strict_min=True)
        _validate_bool(self.moe_expert_latent_rms_norm, "moe_expert_latent_rms_norm")
        _validate_bool(self.moe_shortcut_moe_pos1, "moe_shortcut_moe_pos1")
        if _validate_str(self.moe_experts_fake_quant, "moe_experts_fake_quant") != "mxfp4":
            raise ValueError(f"Unsupported moe.experts_fake_quant={self.moe_experts_fake_quant!r}, expected 'mxfp4'")
        if _validate_str(self.moe_renorm_strategy, "moe_renorm_strategy") != "NORMALIZED_SIGMOID":
            raise ValueError(f"Expected NORMALIZED_SIGMOID, got {self.moe_renorm_strategy!r}")
        _validate_bool(self.moe_use_load_balancing_bias, "moe_use_load_balancing_bias")
        if _validate_str(self.moe_router_bias_space, "moe_router_bias_space") != "score":
            raise ValueError(f"Expected router_bias_space='score', got {self.moe_router_bias_space!r}")

        # Dense FFN
        _validate_int(self.hidden_dim, "hidden_dim", min_val=1)
        if _validate_str(self.ffn_type, "ffn_type") != "squared_relu":
            raise ValueError(f"Expected ffn_type='squared_relu', got {self.ffn_type!r}")
        _validate_float(
            self.squared_relu_tanh_clamp_scale,
            "squared_relu_tanh_clamp_scale",
            min_val=0.0,
            strict_min=True,
        )

        # Wide Residual
        if _validate_int(self.wide_num_residuals, "wide_num_residuals", min_val=1) != 3:
            raise ValueError(f"Expected wide_num_residuals=3, got {self.wide_num_residuals}")
        _validate_bool(self.wide_embedding, "wide_embedding")
        _validate_float(self.wide_write_init_scale, "wide_write_init_scale", min_val=0.0, strict_min=True)
        _validate_float(self.wide_retention_init, "wide_retention_init", min_val=0.0, max_val=1.0)
        _validate_float(self.wide_retention_max_forget, "wide_retention_max_forget", min_val=0.0, max_val=1.0)

        # MTP & Vision
        if _validate_int(self.mtp_n_layers, "mtp_n_layers", min_val=1) != 1:
            raise ValueError(f"Expected mtp_n_layers=1, got {self.mtp_n_layers}")
        if _validate_int(self.mtp_depth, "mtp_depth", min_val=1) != 3:
            raise ValueError(f"Expected mtp_depth=3, got {self.mtp_depth}")
        _validate_bool(self.mtp_is_moe, "mtp_is_moe")
        _validate_bool(self.mtp_shortcut_moe, "mtp_shortcut_moe")
        _validate_int(self.mtp_dsa_topk, "mtp_dsa_topk", min_val=1)
        _validate_bool(self.mtp_dsa_fp8_kv_cache, "mtp_dsa_fp8_kv_cache")
        _validate_int(self.vision_num_hidden_layers, "vision_num_hidden_layers", min_val=1)
        _validate_int(self.vision_hidden_size, "vision_hidden_size", min_val=4)
        _validate_int(self.vision_intermediate_size, "vision_intermediate_size", min_val=1)
        _validate_int(self.vision_num_attention_heads, "vision_num_attention_heads", min_val=1)
        if self.vision_hidden_size % (4 * self.vision_num_attention_heads) != 0:
            raise ValueError("vision_hidden_size must be divisible by 4 * vision_num_attention_heads for 2D RoPE")
        _validate_int(self.vision_patch_size, "vision_patch_size", min_val=1)
        _validate_int(self.vision_spatial_merge_size, "vision_spatial_merge_size", min_val=1)
        _validate_int(self.vision_image_size, "vision_image_size", min_val=1)

        # Quantization & Dyadic
        _validate_int(self.quant_block_size_in, "quant_block_size_in", min_val=2)
        if self.quant_block_size_in % 2 != 0:
            raise ValueError(f"quant_block_size_in must be even, got {self.quant_block_size_in}")
        if _validate_str(self.quant_format_weight, "quant_format_weight") != "fp8_e4m3":
            raise ValueError(f"Unsupported quant_format_weight={self.quant_format_weight!r}, expected 'fp8_e4m3'")
        if _validate_str(self.quant_format_act, "quant_format_act") != "fp8_e4m3":
            raise ValueError(f"Unsupported quant_format_act={self.quant_format_act!r}, expected 'fp8_e4m3'")
        for dim_name, dim_val in (
            ("dim", self.dim),
            ("head_dim", self.head_dim),
            ("dsa_idx_head_dim", self.dsa_idx_head_dim),
            ("moe_expert_latent_dim", self.moe_expert_latent_dim),
            ("moe_expert_hidden_dim", self.moe_expert_hidden_dim),
            ("hidden_dim", self.hidden_dim),
        ):
            if dim_val % self.quant_block_size_in != 0:
                raise ValueError(
                    f"{dim_name}={dim_val} must be divisible by quant_block_size_in={self.quant_block_size_in}"
                )
        _validate_bool(self.use_fp8_linear_qdq, "use_fp8_linear_qdq")
        _validate_int(self.dyadic_window_size, "dyadic_window_size", min_val=1)

    @property
    def n_gdp_layers(self) -> int:
        return self.hybrid_layer_pattern.count("M")

    @property
    def n_dsa_layers(self) -> int:
        return self.hybrid_layer_pattern.count("*")

    @property
    def n_moe_layers(self) -> int:
        return self.hybrid_layer_pattern.count("E")

    @property
    def n_dense_layers(self) -> int:
        return self.hybrid_layer_pattern.count("-")

    @property
    def dsa_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i, ch in enumerate(self.hybrid_layer_pattern) if ch == "*")

    @classmethod
    def from_params_json(cls, path_or_data: str | Path | Mapping[str, Any]) -> NemoChonkNanoConfig:
        """Parse and strictly validate live HuggingFace ``params.json`` (never coerces floats/strings)."""
        if isinstance(path_or_data, Mapping):
            raw = dict(path_or_data)
        else:
            p = Path(path_or_data)
            if not p.is_file():
                raise FileNotFoundError(f"params.json not found: {p}")
            raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("params.json root must be a JSON object")

        pat = _validate_str(raw["hybrid_layer_pattern"], "hybrid_layer_pattern")
        n_layers = _validate_int(raw["n_layers"], "n_layers", min_val=1)
        if pat != CANONICAL_HYBRID_PATTERN or n_layers != 72:
            raise ValueError(f"Non-canonical NemoChonk Nano pattern/length: {n_layers}, {pat!r}")

        dsa = raw["dsa"]
        if not isinstance(dsa, Mapping):
            raise ValueError("dsa must be a JSON object")
        sharing_str = _validate_str(dsa["sharing"], "dsa.sharing")
        sharing_tokens = [s.strip() for s in sharing_str.split(",")]
        expected_sharing = ["full" if ch == "*" else "off" for ch in pat]
        if sharing_tokens != expected_sharing:
            raise ValueError("dsa.sharing does not align 1-to-1 with '*' positions in hybrid_layer_pattern")
        if _validate_str(raw.get("nope"), "nope").lower() != "nope":
            raise ValueError("Expected nope='nope'")
        if not _validate_bool(dsa.get("match_nope"), "dsa.match_nope"):
            raise ValueError("Expected dsa.match_nope=true")

        moe = raw["moe"]
        gdp = raw["gdp"]
        wide = raw["residual"]["wide_residual"]
        mtp = raw["mtp"]
        vis = raw["vision_encoder"]
        quant = raw["quantization"]

        return cls(
            dim=_validate_int(raw["dim"], "dim", min_val=1),
            n_layers=n_layers,
            hybrid_layer_pattern=pat,
            vocab_size=_validate_int(raw["vocab_size"], "vocab_size", min_val=2),
            tied_embeddings=_validate_bool(raw["tied_embeddings"], "tied_embeddings"),
            unemb_logits_in_fp32=_validate_bool(raw["unemb_logits_in_fp32"], "unemb_logits_in_fp32"),
            max_position_embeddings=_validate_int(raw["max_position_embeddings"], "max_position_embeddings", min_val=1),
            norm_eps=_validate_float(raw["norm_eps"], "norm_eps", min_val=0.0, strict_min=True),
            gdp_n_qk_heads=_validate_int(gdp["n_qk_heads"], "gdp.n_qk_heads", min_val=1),
            gdp_n_v_heads=_validate_int(gdp["n_v_heads"], "gdp.n_v_heads", min_val=1),
            gdp_qk_head_dim=_validate_int(gdp["qk_head_dim"], "gdp.qk_head_dim", min_val=1),
            gdp_v_head_dim=_validate_int(gdp["v_head_dim"], "gdp.v_head_dim", min_val=1),
            gdp_conv_kernel_size=_validate_int(gdp["conv_kernel_size"], "gdp.conv_kernel_size", min_val=1),
            gdp_num_householder=_validate_int(gdp["num_householder"], "gdp.num_householder", min_val=1),
            n_heads=_validate_int(raw["n_heads"], "n_heads", min_val=1),
            n_kv_heads=_validate_int(raw["n_kv_heads"], "n_kv_heads", min_val=1),
            head_dim=_validate_int(raw["head_dim"], "head_dim", min_val=1),
            dsa_topk=_validate_int(dsa["topk"], "dsa.topk", min_val=1),
            dsa_idx_n_heads=_validate_int(dsa["n_heads"], "dsa.n_heads", min_val=1),
            dsa_idx_head_dim=_validate_int(dsa["head_dim"], "dsa.head_dim", min_val=1),
            dsa_idx_rope_head_dim=_validate_int(dsa["rope_head_dim"], "dsa.rope_head_dim", min_val=0),
            dsa_idx_norm_eps=_validate_float(dsa["norm_eps"], "dsa.norm_eps", min_val=0.0, strict_min=True),
            dsa_fp8_indexer=_validate_bool(dsa["fp8_indexer"], "dsa.fp8_indexer"),
            dsa_fp8_kv_cache=_validate_bool(dsa["fp8_kv_cache"], "dsa.fp8_kv_cache"),
            moe_num_experts=_validate_int(moe["num_experts"], "moe.num_experts", min_val=1),
            moe_num_experts_per_tok=_validate_int(moe["num_experts_per_tok"], "moe.num_experts_per_tok", min_val=1),
            moe_num_shared_experts=_validate_int(moe["num_shared_experts"], "moe.num_shared_experts", min_val=1),
            moe_expert_latent_dim=_validate_int(moe["expert_latent_dim"], "moe.expert_latent_dim", min_val=1),
            moe_expert_hidden_dim=_validate_int(moe["expert_hidden_dim"], "moe.expert_hidden_dim", min_val=1),
            moe_routed_scale=_validate_float(moe["routed_scale"], "moe.routed_scale", min_val=0.0, strict_min=True),
            moe_expert_latent_rms_norm=_validate_bool(moe["expert_latent_rms_norm"], "moe.expert_latent_rms_norm"),
            moe_shortcut_moe_pos1=_validate_bool(moe["shortcut_moe_pos1"], "moe.shortcut_moe_pos1"),
            moe_experts_fake_quant=_validate_str(moe["experts_fake_quant"], "moe.experts_fake_quant"),
            moe_renorm_strategy=_validate_str(moe["renorm_strategy"], "moe.renorm_strategy"),
            moe_use_load_balancing_bias=_validate_bool(moe["use_load_balancing_bias"], "moe.use_load_balancing_bias"),
            moe_router_bias_space=_validate_str(moe["router_bias_space"], "moe.router_bias_space"),
            hidden_dim=_validate_int(raw["hidden_dim"], "hidden_dim", min_val=1),
            ffn_type=_validate_str(raw["ffn_type"], "ffn_type"),
            squared_relu_tanh_clamp_scale=_validate_float(
                raw["squared_relu_tanh_clamp_scale"], "squared_relu_tanh_clamp_scale", min_val=0.0, strict_min=True
            ),
            wide_num_residuals=_validate_int(wide["num_residuals"], "wide_residual.num_residuals", min_val=1),
            wide_embedding=_validate_bool(wide["wide_embedding"], "wide_residual.wide_embedding"),
            wide_write_init_scale=_validate_float(
                wide["write_init_scale"], "wide_residual.write_init_scale", min_val=0.0, strict_min=True
            ),
            wide_retention_init=_validate_float(
                wide["retention"]["init"], "wide_residual.retention.init", min_val=0.0, max_val=1.0
            ),
            wide_retention_max_forget=_validate_float(
                wide["retention"]["max_forget"], "wide_residual.retention.max_forget", min_val=0.0, max_val=1.0
            ),
            mtp_n_layers=_validate_int(mtp["n_layers"], "mtp.n_layers", min_val=1),
            mtp_depth=_validate_int(mtp["depth"], "mtp.depth", min_val=1),
            mtp_is_moe=_validate_bool(mtp["is_moe"], "mtp.is_moe"),
            mtp_shortcut_moe=_validate_bool(mtp["shortcut_moe"], "mtp.shortcut_moe"),
            mtp_dsa_topk=_validate_int(mtp["dsa"]["topk"], "mtp.dsa.topk", min_val=1),
            mtp_dsa_fp8_kv_cache=_validate_bool(mtp["dsa"]["fp8_kv_cache"], "mtp.dsa.fp8_kv_cache"),
            vision_num_hidden_layers=_validate_int(vis["num_hidden_layers"], "vision.num_hidden_layers", min_val=1),
            vision_hidden_size=_validate_int(vis["hidden_size"], "vision.hidden_size", min_val=4),
            vision_intermediate_size=_validate_int(vis["intermediate_size"], "vision.intermediate_size", min_val=1),
            vision_num_attention_heads=_validate_int(vis["num_attention_heads"], "vision.num_attention_heads", min_val=1),
            vision_patch_size=_validate_int(vis["patch_size"], "vision.patch_size", min_val=1),
            vision_spatial_merge_size=_validate_int(vis["spatial_merge_size"], "vision.spatial_merge_size", min_val=1),
            vision_image_size=_validate_int(vis["image_size"], "vision.image_size", min_val=1),
            quant_block_size_in=_validate_int(quant["block_size_in"], "quantization.block_size_in", min_val=2),
            quant_format_weight=_validate_str(quant["qformat_weight"], "quantization.qformat_weight"),
            quant_format_act=_validate_str(quant["qformat_act"], "quantization.qformat_act"),
            use_fp8_linear_qdq=True,
            dyadic_window_size=256,
        )

    @classmethod
    def scaled_replica(
        cls,
        *,
        dim: int = 32,
        vocab_size: int = 128,
        dyadic_window_size: int = 8,
        use_fp8_linear_qdq: bool = False,
    ) -> NemoChonkNanoConfig:
        """Faithful scaled replica preserving ALL 72 sublayers (`32 M, 8 *, 28 E, 4 -`), `P=3` GDP,
        3-stream wide residual, latent shortcut MoE, untied vocab, Depth-3 MTP, and 30L Vision."""
        return cls(
            dim=dim,
            n_layers=72,
            hybrid_layer_pattern=CANONICAL_HYBRID_PATTERN,
            vocab_size=vocab_size,
            tied_embeddings=False,
            unemb_logits_in_fp32=True,
            max_position_embeddings=4096,
            gdp_n_qk_heads=2,
            gdp_n_v_heads=2,
            gdp_qk_head_dim=8,
            gdp_v_head_dim=4,
            gdp_conv_kernel_size=4,
            gdp_num_householder=3,
            n_heads=4,
            n_kv_heads=1,
            head_dim=8,
            dsa_topk=16,
            dsa_idx_n_heads=4,
            dsa_idx_head_dim=8,
            dsa_idx_rope_head_dim=0,
            moe_num_experts=16,
            moe_num_experts_per_tok=4,
            moe_num_shared_experts=1,
            moe_expert_latent_dim=16,
            moe_expert_hidden_dim=32,
            moe_routed_scale=3.16,
            hidden_dim=64,
            wide_num_residuals=3,
            mtp_n_layers=1,
            mtp_depth=3,
            mtp_dsa_topk=16,
            vision_num_hidden_layers=30,
            vision_hidden_size=32,
            vision_intermediate_size=96,
            vision_num_attention_heads=4,
            vision_patch_size=4,
            vision_spatial_merge_size=2,
            vision_image_size=16,
            quant_block_size_in=8,
            use_fp8_linear_qdq=use_fp8_linear_qdq,
            dyadic_window_size=dyadic_window_size,
        )


@dataclass(frozen=True)
class ParameterLedgerV73:
    """Exact integer parameter, storage-byte, and cache accounting matching Lean `ledger_exact`."""

    n_layers: int
    n_gdp: int
    n_dsa: int
    n_moe: int
    n_dense: int
    dsa_indices: tuple[int, ...]
    vocab_total_params: int
    gdp_total_params: int
    dsa_total_params: int
    moe_total_params: int
    moe_routed_total_params: int
    moe_active_params: int
    moe_routed_active_params: int
    dense_total_params: int
    norms_and_wide_params: int
    main_text_total_params: int
    main_text_active_params: int
    mtp_total_params: int
    mtp_active_params: int
    vision_total_params: int
    grand_total_params: int
    fp8_linear_params: int
    quantized_storage_bytes: int
    quantized_storage_bytes_fp32_unemb: int
    fp8_kv_payload_bytes_per_tok: int
    fp8_kv_and_indexer_bytes_per_tok: int
    kv_cache_bytes_at_1m: int
    gdp_recurrent_state_fp32_bytes: int
    gdp_conv_state_fp32_bytes: int


def compute_parameter_ledger_v73(cfg: NemoChonkNanoConfig) -> ParameterLedgerV73:
    """Exact architectural parameter, storage, and cache accounting matching Lean 4 `ledger_exact`."""
    d = cfg.dim
    v = cfg.vocab_size
    h_gdp = cfg.gdp_n_qk_heads
    d_qk = cfg.gdp_qk_head_dim
    d_v = cfg.gdp_v_head_dim
    p_hh = cfg.gdp_num_householder
    qkv_ch = h_gdp * ((1 + p_hh) * d_qk + p_hh * d_v)
    v_total = cfg.gdp_n_v_heads * d_v
    gdp_lin = d * (qkv_ch + 2 * v_total + h_gdp + p_hh * h_gdp)
    gdp_conv = cfg.gdp_conv_kernel_size * qkv_ch
    gdp_misc = v_total + 2 * h_gdp
    gdp_per = gdp_lin + gdp_conv + gdp_misc

    dsa_attn = d * (2 * cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim)
    dsa_idx = d * (cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim + cfg.dsa_idx_head_dim + cfg.dsa_idx_n_heads)
    dsa_norms = 2 * (d + cfg.dsa_idx_head_dim)
    dsa_per = dsa_attn + dsa_idx + dsa_norms

    e_one = 2 * cfg.moe_expert_latent_dim * cfg.moe_expert_hidden_dim
    moe_routed_per = cfg.moe_num_experts * e_one
    moe_routed_act_per = cfg.moe_num_experts_per_tok * e_one
    moe_shared_router_per = d * (
        cfg.moe_num_experts
        + 2 * cfg.moe_expert_latent_dim
        + 2 * cfg.moe_num_shared_experts * cfg.moe_expert_hidden_dim
    )
    moe_misc_per = cfg.moe_expert_latent_dim + cfg.moe_num_experts
    moe_per = moe_routed_per + moe_shared_router_per + moe_misc_per
    moe_act_per = moe_routed_act_per + moe_shared_router_per + moe_misc_per

    dense_per = 2 * d * cfg.hidden_dim
    n_rms = cfg.n_layers + cfg.n_moe_layers + 1
    n_wide = (
        cfg.n_layers * (3 * cfg.wide_num_residuals)
        + cfg.n_moe_layers * cfg.wide_num_residuals
        + cfg.wide_num_residuals
    )
    norms_wide = n_rms * d + n_wide

    vocab_tot = 2 * v * d
    gdp_tot = cfg.n_gdp_layers * gdp_per
    dsa_tot = cfg.n_dsa_layers * dsa_per
    moe_tot = cfg.n_moe_layers * moe_per
    moe_routed_tot = cfg.n_moe_layers * moe_routed_per
    moe_act_tot = cfg.n_moe_layers * moe_act_per
    moe_routed_act_tot = cfg.n_moe_layers * moe_routed_act_per
    dense_tot = cfg.n_dense_layers * dense_per
    main_tot = vocab_tot + gdp_tot + dsa_tot + moe_tot + dense_tot + norms_wide
    main_act = main_tot - (moe_routed_tot - moe_routed_act_tot)

    mtp_tot = cfg.mtp_n_layers * (2 * d * d + dsa_per + moe_per + 6 * d)
    mtp_act = cfg.mtp_n_layers * (2 * d * d + dsa_per + moe_act_per + 6 * d)

    z = cfg.vision_hidden_size
    vh = cfg.vision_intermediate_size
    ps = cfg.vision_patch_size
    sm = cfg.vision_spatial_merge_size
    vis_patch = 3 * ps * ps * z
    vis_block = 4 * z * z + 3 * z * vh
    vis_proj = (sm * sm) * z * z + z * d + d * d
    vis_norms = (2 * cfg.vision_num_hidden_layers + 2) * z
    vis_tot = vis_patch + cfg.vision_num_hidden_layers * vis_block + vis_proj + vis_norms

    fp8_lin = (
        cfg.n_gdp_layers * (d * (qkv_ch + 2 * v_total))
        + cfg.n_dsa_layers * (dsa_attn + d * (cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim))
        + dense_tot
        + cfg.n_moe_layers
        * (d * (2 * cfg.moe_num_shared_experts * cfg.moe_expert_hidden_dim + 2 * cfg.moe_expert_latent_dim))
    )
    blk = cfg.quant_block_size_in
    mxfp4_num = blk // 2 + 1
    fp8_num = blk + 1
    rem_params = main_tot - fp8_lin - moe_routed_tot
    quant_bytes = (
        (moe_routed_tot * mxfp4_num) // blk
        + (fp8_lin * fp8_num) // blk
        + 2 * rem_params
        + 2 * (2 * h_gdp * cfg.n_gdp_layers + cfg.moe_num_experts * cfg.n_moe_layers)
    )

    kv_payload = cfg.n_dsa_layers * cfg.n_kv_heads * 2 * cfg.head_dim
    kv_with_scales = (
        cfg.n_dsa_layers
        * (
            (2 * cfg.n_kv_heads * cfg.head_dim * fp8_num) // blk
            + (cfg.dsa_idx_head_dim * fp8_num) // blk
        )
    )
    gdp_recur_bytes = cfg.n_gdp_layers * h_gdp * d_qk * d_v * 4
    gdp_conv_bytes = cfg.n_gdp_layers * (cfg.gdp_conv_kernel_size - 1) * qkv_ch * 4

    return ParameterLedgerV73(
        n_layers=cfg.n_layers,
        n_gdp=cfg.n_gdp_layers,
        n_dsa=cfg.n_dsa_layers,
        n_moe=cfg.n_moe_layers,
        n_dense=cfg.n_dense_layers,
        dsa_indices=cfg.dsa_layer_indices,
        vocab_total_params=vocab_tot,
        gdp_total_params=gdp_tot,
        dsa_total_params=dsa_tot,
        moe_total_params=moe_tot,
        moe_routed_total_params=moe_routed_tot,
        moe_active_params=moe_act_tot,
        moe_routed_active_params=moe_routed_act_tot,
        dense_total_params=dense_tot,
        norms_and_wide_params=norms_wide,
        main_text_total_params=main_tot,
        main_text_active_params=main_act,
        mtp_total_params=mtp_tot,
        mtp_active_params=mtp_act,
        vision_total_params=vis_tot,
        grand_total_params=main_tot + mtp_tot + vis_tot,
        fp8_linear_params=fp8_lin,
        quantized_storage_bytes=quant_bytes,
        quantized_storage_bytes_fp32_unemb=quant_bytes + 2 * v * d,
        fp8_kv_payload_bytes_per_tok=kv_payload,
        fp8_kv_and_indexer_bytes_per_tok=kv_with_scales,
        kv_cache_bytes_at_1m=kv_with_scales * cfg.max_position_embeddings,
        gdp_recurrent_state_fp32_bytes=gdp_recur_bytes,
        gdp_conv_state_fp32_bytes=gdp_conv_bytes,
    )


# ============================================================================
# SECTION 2: Core Primitives — RMSNorm, Clamped-ReLU^2, 4-Dtype MXFP4 & FP8
# ============================================================================


def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-5) -> Tensor:
    """Device-native RMSNorm preserving FP64 when inputs are FP64 (else FP32 accumulation)."""
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(acc_dt)
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.to(acc_dt)
    return y.to(x.dtype)


def clamped_relu_sq(x: Tensor, clamp_scale: float = 16.0) -> Tensor:
    """NemoChonk Nano Clamped-``ReLU^2``: ``(C * tanh(relu(x) / C))^2`` (range ``[0, C^2)``)."""
    return (clamp_scale * torch.tanh(F.relu(x) / clamp_scale)).square()


def _safe_ue8m0_scale(amax: Tensor, cap: float, dtype: torch.dtype) -> Tensor:
    """Power-of-two UE8M0 scale clamped to ``[-126, min(127, floor(log2(fmax/cap)))]`` (4-dtype safe)."""
    fmax = float(torch.finfo(dtype).max)
    max_exp = math.floor(math.log2(max(fmax / cap, 2.0**-126)))
    exp_hi = float(min(127, max_exp))
    safe_ratio = (amax / cap).clamp_min(2.0**-126)
    return torch.exp2(torch.ceil(torch.log2(safe_ratio)).clamp(-126.0, exp_hi))


def quantize_dequantize_mxfp4_ue8m0(
    x: Tensor, block_size: int = 32, *, axis: int = -1
) -> Tensor:
    """OCP MXFP4 E2M1 + UE8M0 block quantize-dequantize along ``axis`` (FP16/BF16/FP32/FP64 safe)."""
    ax = axis if axis >= 0 else x.ndim + axis
    if ax < 0 or ax >= x.ndim:
        raise ValueError(f"axis={axis} out of range for ndim={x.ndim}")
    xt = x.movedim(ax, -1) if ax != x.ndim - 1 else x
    if xt.size(-1) % block_size != 0:
        raise ValueError(f"Axis {axis} dim {xt.size(-1)} must be divisible by block_size={block_size}")
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = xt.to(work_dt).unflatten(-1, (-1, block_size))
    amax = y.abs().amax(dim=-1, keepdim=True)
    scale = _safe_ue8m0_scale(amax, 6.0, x.dtype)
    scaled = (y / scale).clamp(-6.0, 6.0)
    v = scaled.abs()
    q = torch.zeros_like(v)
    mids = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    nxts = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for idx, (mid, nxt) in enumerate(zip(mids, nxts)):
        cond = (v >= mid) if (idx % 2 == 1) else (v > mid)
        q = torch.where(cond, nxt, q)
    out = (scaled.sign() * q * scale).reshape_as(xt)
    fmax = float(torch.finfo(x.dtype).max)
    out = out.clamp(-fmax, fmax).to(x.dtype)
    return out.movedim(-1, ax) if ax != x.ndim - 1 else out


def quantize_dequantize_fp8_e4m3_ue8m0(
    x: Tensor, block_size: int = 32, *, axis: int = -1
) -> Tensor:
    """FP8 E4M3FN + UE8M0 block quantize-dequantize along ``axis`` (FP16/BF16/FP32/FP64 safe)."""
    ax = axis if axis >= 0 else x.ndim + axis
    if ax < 0 or ax >= x.ndim:
        raise ValueError(f"axis={axis} out of range for ndim={x.ndim}")
    xt = x.movedim(ax, -1) if ax != x.ndim - 1 else x
    if xt.size(-1) % block_size != 0:
        raise ValueError(f"Axis {axis} dim {xt.size(-1)} must be divisible by block_size={block_size}")
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = xt.to(work_dt).unflatten(-1, (-1, block_size))
    amax = y.abs().amax(dim=-1, keepdim=True)
    scale = _safe_ue8m0_scale(amax, 448.0, x.dtype)
    scaled = (y / scale).clamp(-448.0, 448.0)
    q = scaled.to(torch.float8_e4m3fn).to(work_dt)
    out = (q * scale).reshape_as(xt)
    fmax = float(torch.finfo(x.dtype).max)
    out = out.clamp(-fmax, fmax).to(x.dtype)
    return out.movedim(-1, ax) if ax != x.ndim - 1 else out


def fp8_linear(
    x: Tensor, weight: Tensor, *, block_size: int = 32, enabled: bool = False
) -> Tensor:
    """Dynamic block-FP8 activation + block-FP8 weight matmul ``x @ weight`` (``weight: [d_in, d_out]``)."""
    if not enabled:
        return x @ weight
    xq = quantize_dequantize_fp8_e4m3_ue8m0(x, block_size=block_size, axis=-1)
    wq = quantize_dequantize_fp8_e4m3_ue8m0(weight, block_size=block_size, axis=-2)
    return xq @ wq


def _rank_top_ids(scores: Tensor, k: int) -> Tensor:
    """Deterministic descending top-k indices (stable tie-breaking, zero host syncs)."""
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


def _contiguous_segment_ids(doc_ids: Tensor) -> Tensor:
    """Convert arbitrary ``doc_ids [T]`` into monotonic contiguous segment IDs (reused-ID safe!)."""
    t_len = doc_ids.size(0)
    is_new = torch.zeros((t_len,), device=doc_ids.device, dtype=torch.bool)
    if t_len > 1:
        is_new[1:] = doc_ids[1:] != doc_ids[:-1]
    return is_new.long().cumsum(dim=0)


def _jacobi_top_eigenvectors_device(
    gram: Tensor, r: int, *, sweeps: int = 8
) -> tuple[Tensor, Tensor, Tensor]:
    """100%-device-native cyclic parallel Jacobi eigensolver for symmetric Gram matrices."""
    n = gram.size(-1)
    if gram.ndim != 2 or gram.size(0) != n:
        raise ValueError(f"Expected square 2D symmetric Gram matrix, got {tuple(gram.shape)}")
    if r < 1 or r > n:
        raise ValueError(f"Rank r={r} must satisfy 1 <= r <= {n}")

    pad = n % 2
    if pad:
        m = n + 1
        g_mat = gram.new_zeros((m, m))
        g_mat[:n, :n] = gram
        g_mat[n, n] = -1.0e30
    else:
        m = n
        g_mat = gram

    q_mat = torch.eye(m, device=g_mat.device, dtype=g_mat.dtype)
    ids = torch.arange(m, device=g_mat.device)
    half = m // 2
    for _ in range(sweeps):
        for j in range(m - 1):
            p = torch.cat((ids[-1:], (j + ids[: half - 1] + 1) % (m - 1)))
            q = (j - ids[:half]) % (m - 1)
            x = q_mat.index_select(1, p)
            y = q_mat.index_select(1, q)
            u = g_mat @ x
            v = g_mat @ y
            b = (x * v).sum(dim=0)
            d = (y * v - x * u).sum(dim=0)
            den = d + torch.where(d >= 0, 1.0, -1.0) * torch.hypot(d, 2.0 * b)
            t = (2.0 * b) / torch.where(den == 0, 1.0, den)
            c = torch.rsqrt(1.0 + t * t)
            q_mat.index_copy_(1, p, c * (x - t * y))
            q_mat.index_copy_(1, q, c * (y + t * x))

    if pad:
        q_mat = q_mat[:n, :n]
        g_orig = gram
    else:
        g_orig = g_mat
    y_diag = q_mat.mT @ (g_orig @ q_mat)
    diag = y_diag.diagonal()
    ix = _rank_top_ids(diag, r)
    offdiag = (y_diag - torch.diag_embed(diag)).norm()
    orth_err = (q_mat.mT @ q_mat - torch.eye(n, device=g_mat.device, dtype=g_mat.dtype)).norm()
    return q_mat.index_select(1, ix), offdiag, orth_err


# ============================================================================
# SECTION 3: Stage (a) — Exact P=3 Gated DeltaProduct (GDP) WY & Rank Certs
# ============================================================================


def gdp_wy3_step(state: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor) -> Tensor:
    """Algebraically exact nilpotent ``3x3`` WY fused rank-3 Householder-Delta update."""
    x_dec = alpha * state
    g_mat = (k @ k.mT).tril(diagonal=-1) * beta
    u_mat = beta * (v - k @ x_dec)
    w_mat = u_mat - g_mat @ u_mat + g_mat @ (g_mat @ u_mat)
    return x_dec + k.mT @ w_mat


def gdp_sequential3_step(
    state: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor
) -> Tensor:
    """Reference 3-substep sequential Householder-Delta update for exact WY verification."""
    x = alpha * state
    for p in range(3):
        kp = k[:, p : p + 1, :]
        vp = v[:, p : p + 1, :]
        bp = beta[:, p : p + 1, :]
        x = x + kp.mT @ (bp * (vp - kp @ x))
    return x


def gdp_rank_collapse_certificate(
    k: Tensor, beta: Tensor, alpha: Tensor
) -> dict[str, Tensor]:
    """Exact Frobenius & operator-norm lower bounds for collapsing ``P=3 -> rank 1`` (scale-adaptive)."""
    gram_k = k @ k.mT
    g_mat = gram_k.tril(diagonal=-1) * beta
    eye3 = torch.eye(3, device=k.device, dtype=k.dtype).unsqueeze(0)
    t_inv = eye3 - g_mat + g_mat @ g_mat
    w_mat = t_inv * beta.transpose(-1, -2)

    h_cnt = k.size(0)
    q_rows: list[Tensor] = []
    r_rows: list[list[Tensor]] = []
    zero_s = torch.zeros((h_cnt, 1), device=k.device, dtype=k.dtype)
    for i in range(3):
        vec = k[:, i, :]
        coeffs: list[Tensor] = []
        for j in range(i):
            c_ij = (vec * q_rows[j]).sum(dim=-1, keepdim=True)
            vec = vec - c_ij * q_rows[j]
            coeffs.append(c_ij)
        nrm = vec.norm(dim=-1, keepdim=True)
        safe_nrm = torch.where(nrm > 1e-12, nrm, torch.ones_like(nrm))
        q_i = torch.where(nrm > 1e-12, vec / safe_nrm, torch.zeros_like(vec))
        q_rows.append(q_i)
        coeffs.append(nrm)
        while len(coeffs) < 3:
            coeffs.append(zero_s)
        r_rows.append(coeffs)

    r_mat = torch.stack([torch.cat(row, dim=-1) for row in r_rows], dim=1)
    a3_unit = r_mat.mT @ w_mat @ r_mat
    s_gram = a3_unit.mT @ a3_unit
    a_abs = alpha.squeeze(-1).squeeze(-1).abs()
    a_sq = a_abs.square()
    frob_sq_full = a_sq * s_gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)

    s_cur = s_gram.clone()
    scale_ref = s_cur.abs().amax(dim=(-1, -2)).clamp_min(1e-300)
    tol = 1e-15 * scale_ref
    for _ in range(10):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            app = s_cur[:, p, p]
            aqq = s_cur[:, q, q]
            apq = s_cur[:, p, q]
            active = apq.abs() > tol
            tau = (aqq - app) / torch.where(active, 2.0 * apq, torch.ones_like(apq))
            t = torch.where(
                active,
                torch.where(tau >= 0, 1.0, -1.0) / (tau.abs() + torch.hypot(tau, torch.ones_like(tau))),
                torch.zeros_like(apq),
            )
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            j_mat = eye3.expand(h_cnt, -1, -1).clone()
            j_mat[:, p, p] = c
            j_mat[:, q, q] = c
            j_mat[:, p, q] = s
            j_mat[:, q, p] = -s
            s_cur = j_mat.mT @ s_cur @ j_mat

    eig_sq = s_cur.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
    eig_sorted, _ = eig_sq.sort(dim=-1, descending=True)
    rank1_frob_sq_lower = a_sq * (eig_sorted[:, 1] + eig_sorted[:, 2]).clamp_min(0.0)
    rank1_op_lower = a_abs * eig_sorted[:, 1].sqrt()

    w_r1 = torch.zeros_like(w_mat)
    w_r1[:, 0, 0] = beta[:, 0, 0]
    a3_diff = r_mat.mT @ (w_mat - w_r1) @ r_mat
    diff_frob_sq = a_sq * a3_diff.square().sum(dim=(-1, -2))

    return {
        "full_rank3_frob_sq": frob_sq_full,
        "rank1_spectral_frob_sq_lower": rank1_frob_sq_lower,
        "rank1_spectral_op_lower": rank1_op_lower,
        "rank1_substep0_frob_sq": diff_frob_sq,
        "native_rank3_wy_error": torch.zeros_like(frob_sq_full),
    }


def _doc_isolated_conv4(z: Tensor, conv_weight: Tensor, doc_ids: Tensor | None) -> Tensor:
    """Causal depthwise conv4 with exact contiguous-segment ``doc_ids`` boundary isolation (zero NaN leak)."""
    t_len, ch = z.shape
    k_sz = conv_weight.size(0)
    z_pad = torch.cat((z.new_zeros((k_sz - 1, ch)), z), dim=0)
    win = z_pad.unfold(0, k_sz, 1)  # [T, C, K]
    if doc_ids is not None:
        seg = _contiguous_segment_ids(doc_ids)
        s_pad = torch.cat((torch.full((k_sz - 1,), -1, device=seg.device, dtype=seg.dtype), seg))
        s_win = s_pad.unfold(0, k_sz, 1)
        same = s_win == seg.unsqueeze(-1)
        win = torch.where(same.unsqueeze(1), win, torch.zeros_like(win))
    return (win * conv_weight.mT.unsqueeze(0)).sum(dim=-1)


# ============================================================================
# SECTION 4: Stage (b) — NoPE DSA -> Chord O(T log T) Dyadic Grouped-Paged MQA
# ============================================================================


def dsa_sparse_attention_tiled(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    idx_q: Tensor,
    idx_k: Tensor,
    idx_w: Tensor,
    topk: int,
    *,
    doc_ids: Tensor | None = None,
    q_tile: int = 32,
    k_tile: int = 256,
) -> tuple[Tensor, Tensor, Tensor]:
    """Strictly tiled (`< T`) NoPE DSA with ``doc_ids`` isolation, zero future-``NaN`` leak,
    cancellation-free FP64 unselected omission mass, and exact deployed-vs-FP64 cast certificate.

    Returns ``(output_deployed [T, H_q, D], omission_mass_f64 [T, H_q], eps_sparse_vs_dense64 [T, H_q])``,
    where ``eps_sparse_vs_dense64 = 2 * max_visible_v_norm * omission_mass + ||y_dep - y_sparse64||_2``
    is a sound upper bound on ``||y_sparse_dep - y_dense64||_2`` across ALL 4 dtypes (BF16/FP16/FP32/FP64)!
    """
    t_len, h_q, d_h = q.shape
    eff_q_tile = min(q_tile, max(1, t_len - 1)) if t_len > 1 else 1
    eff_k_tile = min(k_tile, max(1, t_len - 1)) if t_len > 1 else 1
    pos = torch.arange(t_len, device=q.device)
    inv_idx_scale = 1.0 / math.sqrt(float(idx_q.size(1) * idx_q.size(2)))
    inv_d = 1.0 / math.sqrt(float(d_h))
    seg_id = _contiguous_segment_ids(doc_ids) if doc_ids is not None else None
    v_norms = v.double().norm(dim=-1)  # [T]
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32

    outs: list[Tensor] = []
    omits: list[Tensor] = []
    eps_omits: list[Tensor] = []

    for q0 in range(0, t_len, eff_q_tile):
        q1 = min(q0 + eff_q_tile, t_len)
        sl = slice(q0, q1)
        m = q1 - q0
        best_scores = q.new_empty((m, 0), dtype=acc_dt)
        best_ids = pos.new_empty((m, 0))
        lse_full = torch.full((m, h_q), -torch.inf, device=q.device, dtype=torch.float64)
        row_max = torch.full((m, h_q), -torch.inf, device=q.device, dtype=torch.float64)
        max_v_vis = torch.zeros((m,), device=q.device, dtype=torch.float64)

        # Pass 1: tiled top-k selection + exact FP64 per-query causal row_max (prevents 1e16 cancellation!)
        for k0 in range(0, q1, eff_k_tile):
            k1 = min(k0 + eff_k_tile, q1)
            causal_ok = pos[k0:k1].unsqueeze(0) <= pos[sl].unsqueeze(1)
            if seg_id is not None:
                causal_ok = causal_ok & (seg_id[k0:k1].unsqueeze(0) == seg_id[sl].unsqueeze(1))

            raw_idx = F.relu(torch.einsum("mhd,kd->mhk", idx_q[sl].to(acc_dt), idx_k[k0:k1].to(acc_dt)))
            sc_raw = (raw_idx * idx_w[sl].to(acc_dt).unsqueeze(-1)).sum(dim=1) * inv_idx_scale
            sc = torch.where(causal_ok, sc_raw, torch.full_like(sc_raw, -torch.inf))

            pool_sc = torch.cat((best_scores, sc), dim=-1)
            pool_ids = torch.cat((best_ids, pos[k0:k1].unsqueeze(0).expand_as(sc)), dim=-1)
            take = _rank_top_ids(pool_sc, min(topk, pool_sc.size(-1)))
            best_scores = pool_sc.gather(1, take)
            best_ids = pool_ids.gather(1, take)

            full_logits_raw = torch.einsum("mhd,kd->mhk", q[sl].double(), k[k0:k1].double()) * inv_d
            full_logits = torch.where(
                causal_ok.unsqueeze(1),
                full_logits_raw,
                torch.full_like(full_logits_raw, -torch.inf),
            )
            row_max = torch.maximum(row_max, full_logits.amax(dim=-1))

            v_tile_n = v_norms[k0:k1].unsqueeze(0).expand(m, -1)
            v_vis_tile = torch.where(causal_ok, v_tile_n, torch.zeros_like(v_tile_n)).amax(dim=-1)
            max_v_vis = torch.maximum(max_v_vis, v_vis_tile)

        valid = best_scores.isfinite()  # [m, k_sel]
        # Pass 2: shift-invariant FP64 sum_exp_full & sum_exp_omit (immune to equal 1e16 logits!)
        sum_exp_full = torch.zeros((m, h_q), device=q.device, dtype=torch.float64)
        sum_exp_omit = torch.zeros((m, h_q), device=q.device, dtype=torch.float64)
        for k0 in range(0, q1, eff_k_tile):
            k1 = min(k0 + eff_k_tile, q1)
            bk = k1 - k0
            causal_ok = pos[k0:k1].unsqueeze(0) <= pos[sl].unsqueeze(1)
            if seg_id is not None:
                causal_ok = causal_ok & (seg_id[k0:k1].unsqueeze(0) == seg_id[sl].unsqueeze(1))
            in_tile = valid & (best_ids >= k0) & (best_ids < k1)
            rel_idx = torch.where(in_tile, best_ids - k0, torch.zeros_like(best_ids))
            sel_cnt = torch.zeros((m, bk), device=q.device, dtype=torch.long)
            sel_cnt.scatter_add_(1, rel_idx, in_tile.to(torch.long))
            sel_tile = sel_cnt > 0
            unselected_ok = causal_ok & (~sel_tile)
            full_logits_raw = torch.einsum("mhd,kd->mhk", q[sl].double(), k[k0:k1].double()) * inv_d
            shifted_exp = (full_logits_raw - row_max.unsqueeze(-1)).exp()
            sum_exp_full = sum_exp_full + torch.where(
                causal_ok.unsqueeze(1), shifted_exp, torch.zeros_like(shifted_exp)
            ).sum(dim=-1)
            sum_exp_omit = sum_exp_omit + torch.where(
                unselected_ok.unsqueeze(1), shifted_exp, torch.zeros_like(shifted_exp)
            ).sum(dim=-1)

        # Gather selected keys/values with safe_ids & explicit torch.where zeroing (ZERO 0*NaN leak!)
        k_sel_cnt = best_ids.size(1)
        safe_ids = torch.where(valid, best_ids, pos[sl].unsqueeze(1).expand_as(best_ids))
        k_sel = k.index_select(0, safe_ids.reshape(-1)).view(m, k_sel_cnt, d_h)
        v_sel = v.index_select(0, safe_ids.reshape(-1)).view(m, k_sel_cnt, d_h)
        v_sel_clean = torch.where(valid.unsqueeze(-1), v_sel, torch.zeros_like(v_sel))

        # Deployed sparse output (input dtype, FP32/FP64 score accumulation so FP16 never overflows!)
        logits_dep_raw = torch.einsum("mhd,mkd->mhk", q[sl].to(acc_dt), k_sel.to(acc_dt)) * inv_d
        logits_dep = torch.where(valid.unsqueeze(1), logits_dep_raw, torch.full_like(logits_dep_raw, -torch.inf))
        probs_dep = torch.where(valid.unsqueeze(1), logits_dep.softmax(dim=-1).to(v.dtype), torch.zeros_like(logits_dep, dtype=v.dtype))
        y_dep = torch.einsum("mhk,mkd->mhd", probs_dep, v_sel_clean)

        # Exact FP64 sparse output for sound cast/rounding enclosure across ALL 4 dtypes!
        logits_64_raw = torch.einsum("mhd,mkd->mhk", q[sl].double(), k_sel.double()) * inv_d
        logits_64 = torch.where(valid.unsqueeze(1), logits_64_raw, torch.full_like(logits_64_raw, -torch.inf))
        probs_64 = torch.where(valid.unsqueeze(1), logits_64.softmax(dim=-1), torch.zeros_like(logits_64))
        y_64 = torch.einsum("mhk,mkd->mhd", probs_64, v_sel_clean.double())
        eps_cast = (y_dep.double() - y_64).norm(dim=-1)  # [m, H_q]

        omit_m = (sum_exp_omit / sum_exp_full.clamp_min(1e-300)).clamp(0.0, 1.0)
        eps_tot = 2.0 * max_v_vis.unsqueeze(-1) * omit_m + eps_cast + 8.0e-16 * max_v_vis.unsqueeze(-1)

        outs.append(y_dep)
        omits.append(omit_m)
        eps_omits.append(eps_tot)

    return torch.cat(outs, dim=0), torch.cat(omits, dim=0), torch.cat(eps_omits, dim=0)


def dsa_to_dyadic_grouped_paged_mqa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    doc_ids: Tensor | None = None,
    window_size: int = 256,
    max_levels: int = 17,
    need_cert: bool = True,
    eps_sparse_vs_dense64: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Transpile NoPE DSA (`H_kv = 1, rope_head_dim = 0`) into Chord v7.3 ``O(T log T)`` Dyadic MQA.

    Bitwise identical deployed output ``y_dep`` whether ``need_cert=False`` or ``True``, folding
    ``||y_dy_dep - y_dy_cert||_2`` + ``eps_r`` + ``eps_sparse_vs_dense64`` into the exact Lean
    ``dsa_dyadic_mqa_cert`` total certificate! Enforces ``query_chunk_size < T`` (0 ``[H, T, T]``).
    """
    t_len, h_q, d_h = q.shape
    eff_q_chunk = min(64, max(1, t_len - 1)) if t_len > 1 else 1
    dy_cfg = dy73.SubquadraticDyadicConfig(
        sink_tokens=4,
        window_size=window_size,
        page_size=16,
        num_dir_inv=4,
        num_dir_full=4,
        use_centered_outlier=True,
        rotary_dim=0,
        max_levels=max_levels,
        query_chunk_size=eff_q_chunk,
    )
    bank = dy73._default_direction_bank(1, d_h, dy_cfg, device=q.device, dtype=q.dtype)
    beta = q.new_ones((h_q, max_levels), dtype=torch.float32)
    bias = q.new_zeros((h_q, max_levels), dtype=torch.float32)
    doc_b = doc_ids.unsqueeze(0) if doc_ids is not None else None

    y_dep_b, _ = dy73.subquadratic_dyadic_attention(
        q.unsqueeze(0),
        k.unsqueeze(0).unsqueeze(2),
        v.unsqueeze(0).unsqueeze(2),
        beta,
        bias,
        bank,
        dy_cfg,
        doc_ids=doc_b,
        need_cert=False,
        sync_diagnostics=False,
    )
    y_dep = y_dep_b[0]

    if not need_cert:
        eps_zero = torch.zeros((t_len, h_q), device=q.device, dtype=torch.float64)
        return y_dep, eps_zero

    # Run certified FP32/FP64 path so FP16 never overflows exp inside dyadic certification!
    cert_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    bank_c = dy73._default_direction_bank(1, d_h, dy_cfg, device=q.device, dtype=cert_dt)
    y_crt_b, diag = dy73.subquadratic_dyadic_attention(
        q.to(cert_dt).unsqueeze(0),
        k.to(cert_dt).unsqueeze(0).unsqueeze(2),
        v.to(cert_dt).unsqueeze(0).unsqueeze(2),
        beta,
        bias,
        bank_c,
        dy_cfg,
        doc_ids=doc_b,
        need_cert=True,
        sync_diagnostics=False,
    )
    eps_dy_cast = (y_dep.double() - y_crt_b[0].double()).norm(dim=-1)
    eps_tot = diag["eps_r"][0].double() + eps_dy_cast
    if eps_sparse_vs_dense64 is not None:
        eps_tot = eps_tot + eps_sparse_vs_dense64.double()
    return y_dep, eps_tot


# ============================================================================
# SECTION 5: Stage (c) — MXFP4 Latent Shortcut MoE (Memory-Bounded Dispatch)
# ============================================================================


def latent_shortcut_moe_forward(
    h_pre: Tensor,
    h_post: Tensor,
    w_router: Tensor,
    router_bias: Tensor,
    w_down_lat: Tensor,
    w_up_lat: Tensor,
    lat_rms_w: Tensor | None,
    expert_w1: Tensor,
    expert_w2: Tensor,
    shared_w1: Tensor,
    shared_w2: Tensor,
    *,
    top_k: int = 10,
    routed_scale: float = 3.16,
    clamp_scale: float = 16.0,
    norm_eps: float = 1e-5,
    expert_cluster_map: Tensor | None = None,
    use_fp8_linear: bool = False,
    quant_block_size: int = 32,
    max_weight_tile_elems: int = 4_194_304,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact NemoChonk Nano MXFP4 Latent Shortcut MoE forward with memory-bounded dispatch."""
    scores = torch.sigmoid(h_pre @ w_router)
    sel_keys = scores + router_bias
    k_plus_1 = min(top_k + 1, scores.size(-1))
    order = _rank_top_ids(sel_keys, k_plus_1)
    top_idx = order[:, :top_k]
    if k_plus_1 > top_k:
        cut = sel_keys.gather(1, order[:, top_k - 1 : top_k + 1])
        margin = cut[:, 0] - cut[:, 1]
    else:
        margin = torch.full((h_pre.size(0),), float("inf"), device=h_pre.device, dtype=h_pre.dtype)

    raw_g = scores.gather(1, top_idx)
    raw_sum = raw_g.sum(dim=-1, keepdim=True)
    uniform_g = torch.full_like(raw_g, routed_scale / float(top_k))
    safe_sum = torch.where(raw_sum > 1e-30, raw_sum, torch.ones_like(raw_sum))
    g = torch.where(raw_sum > 1e-30, routed_scale * raw_g / safe_sum, uniform_g)

    z_lat = fp8_linear(h_pre, w_down_lat, block_size=quant_block_size, enabled=use_fp8_linear)
    exec_idx = (
        expert_cluster_map.index_select(0, top_idx.reshape(-1)).view_as(top_idx)
        if expert_cluster_map is not None
        else top_idx
    )

    t_len, d_lat = z_lat.shape
    f_e = expert_w1.size(2)
    elems_per_expert = d_lat * f_e
    tok_tile = max(1, min(t_len, max_weight_tile_elems // max(1, elems_per_expert)))
    lat_agg = torch.zeros_like(z_lat)

    for slot in range(top_k):
        slot_e = exec_idx[:, slot]
        slot_g = g[:, slot : slot + 1]
        for t0 in range(0, t_len, tok_tile):
            t1 = min(t0 + tok_tile, t_len)
            e_sub = slot_e[t0:t1]
            z_sub = z_lat[t0:t1].unsqueeze(1)
            w1_sub = expert_w1.index_select(0, e_sub)
            w2_sub = expert_w2.index_select(0, e_sub)
            y_sub = (clamped_relu_sq(torch.bmm(z_sub, w1_sub), clamp_scale) @ w2_sub).squeeze(1)
            lat_agg[t0:t1] = lat_agg[t0:t1] + slot_g[t0:t1] * y_sub

    routed_out = fp8_linear(
        rms_norm(lat_agg, lat_rms_w, eps=norm_eps),
        w_up_lat,
        block_size=quant_block_size,
        enabled=use_fp8_linear,
    )
    sh_h = clamped_relu_sq(
        fp8_linear(h_post, shared_w1, block_size=quant_block_size, enabled=use_fp8_linear),
        clamp_scale,
    )
    shared_out = fp8_linear(sh_h, shared_w2, block_size=quant_block_size, enabled=use_fp8_linear)
    return routed_out + shared_out, margin, g, top_idx


def compress_latent_moe_experts_v73(
    expert_w1: Tensor,
    expert_w2: Tensor,
    importance: Tensor,
    *,
    num_clusters: int,
    quant_block_size: int = 32,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Zero-backprop latent-space (``d_latent = 768``) router-weighted expert cluster merging."""
    n_exp = expert_w1.size(0)
    if num_clusters < 1 or num_clusters > n_exp:
        raise ValueError(f"num_clusters={num_clusters} must be in [1, {n_exp}]")

    imp = importance.float().clamp_min(0.0)
    order = _rank_top_ids(imp, n_exp)
    anchors = order[:num_clusters]

    flat = torch.cat((expert_w1.float().flatten(1), expert_w2.float().flatten(1)), dim=1)
    flat_n = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    anc_n = flat_n.index_select(0, anchors)
    assign = (flat_n @ anc_n.mT).argmax(dim=-1)
    assign.scatter_(0, anchors, torch.arange(num_clusters, device=assign.device))

    w_exp = imp.clamp_min(1e-12)
    c_weight = torch.zeros((num_clusters,), device=flat.device, dtype=torch.float32)
    c_weight.scatter_add_(0, assign, w_exp)
    c_flat = torch.zeros((num_clusters, flat.size(1)), device=flat.device, dtype=torch.float32)
    c_flat.index_add_(0, assign, flat * w_exp.unsqueeze(-1))
    c_flat = c_flat / c_weight.unsqueeze(-1).clamp_min(1e-12)

    p1 = expert_w1[0].numel()
    mw1 = quantize_dequantize_mxfp4_ue8m0(
        c_flat[:, :p1].view(num_clusters, expert_w1.size(1), expert_w1.size(2)).to(expert_w1.dtype),
        block_size=quant_block_size,
        axis=-2,
    )
    mw2 = quantize_dequantize_mxfp4_ue8m0(
        c_flat[:, p1:].view(num_clusters, expert_w2.size(1), expert_w2.size(2)).to(expert_w2.dtype),
        block_size=quant_block_size,
        axis=-2,
    )
    q_flat = torch.cat((mw1.float().flatten(1), mw2.float().flatten(1)), dim=1)
    reconstructed = q_flat.index_select(0, assign)
    per_exp_err = (flat - reconstructed).norm(dim=-1)
    weighted_merge_err = (imp * per_exp_err).sum() / imp.sum().clamp_min(1e-12)
    dropped_imp = imp.index_select(0, order[num_clusters:]).sum()

    return (
        mw1,
        mw2,
        assign,
        {
            "weighted_latent_merge_err": weighted_merge_err,
            "max_expert_merge_err": per_exp_err.amax(),
            "fractional_capacity_tail_lower": dropped_imp,
        },
    )


# ============================================================================
# SECTION 6: Stage (d) — Fail-Closed Cholesky OBS & Deployed-Dtype Rollback
# ============================================================================


def _is_equilibrated_spd(mat_sym: Tensor, *, min_pivot: float = 1e-5) -> Tensor:
    """Scale-invariant equilibrated Cholesky SPD check (rejects rescaled rank-1 ``v v^T`` in all dtypes)."""
    d = mat_sym.diagonal()
    pos_d = (d > 0.0).all() & d.isfinite().all()
    inv_sd = torch.rsqrt(torch.where(d > 0.0, d, torch.ones_like(d)))
    m_norm = mat_sym * inv_sd.unsqueeze(1) * inv_sd.unsqueeze(0)
    m_norm = 0.5 * (m_norm + m_norm.mT)
    chol_n, info_n = torch.linalg.cholesky_ex(m_norm, check_errors=False)
    return pos_d & (info_n == 0) & chol_n.isfinite().all() & (chol_n.diagonal().amin() > min_pivot)


def solve_group_obs_v73(hessian: Tensor, constraint_c: Tensor, rhs_b: Tensor) -> tuple[Tensor, Tensor]:
    """Fail-closed equality-constrained Group OBS ``u = H^{-1} C^T (C H^{-1} C^T)^{-1} b``.

    Verifies genuine SPD structure via scale-invariant equilibrated Cholesky on BOTH ``H`` and
    Schur complement ``C H^{-1} C^T`` (rejecting rescaled rank-1 Hessians across all 4 dtypes!),
    plus input/output finiteness and relative residual verification. Zero host syncs (``#666``-pure).
    """
    fin_in = hessian.isfinite().all() & constraint_c.isfinite().all() & rhs_b.isfinite().all()
    h64 = torch.where(hessian.isfinite(), hessian.double(), torch.zeros_like(hessian, dtype=torch.float64))
    h_sym = 0.5 * (h64 + h64.mT)
    sym_ok = (h64 - h64.mT).abs().amax() <= 1e-6 * h64.abs().amax().clamp_min(1.0)
    c64 = torch.where(constraint_c.isfinite(), constraint_c.double(), torch.zeros_like(constraint_c, dtype=torch.float64))
    b64 = torch.where(rhs_b.isfinite(), rhs_b.double(), torch.zeros_like(rhs_b, dtype=torch.float64))

    chol_h, info_h = torch.linalg.cholesky_ex(h_sym, check_errors=False)
    h_piv_ok = (info_h == 0) & chol_h.isfinite().all() & _is_equilibrated_spd(h_sym)
    eye_h = torch.eye(h_sym.size(0), device=h_sym.device, dtype=torch.float64)
    chol_h_safe = torch.where(h_piv_ok, chol_h, eye_h)
    x_mat = torch.cholesky_solve(c64.mT, chol_h_safe)
    res_h = (h_sym @ x_mat - c64.mT).norm()
    scale_h = (h_sym.norm() * x_mat.norm() + c64.norm()).clamp_min(1.0)

    schur = c64 @ x_mat
    schur_sym = 0.5 * (schur + schur.mT)
    chol_s, info_s = torch.linalg.cholesky_ex(schur_sym, check_errors=False)
    s_piv_ok = (info_s == 0) & chol_s.isfinite().all() & _is_equilibrated_spd(schur_sym)
    eye_s = torch.eye(schur.size(0), device=schur.device, dtype=torch.float64)
    chol_s_safe = torch.where(s_piv_ok, chol_s, eye_s)
    y_mat = torch.cholesky_solve(b64, chol_s_safe)

    sol64 = x_mat @ y_mat
    sol_cast = sol64.to(hessian.dtype)
    res_c = (c64 @ sol64 - b64).norm()
    scale_c = (c64.norm() * sol64.norm() + b64.norm()).clamp_min(1.0)
    ok = (
        fin_in
        & sym_ok
        & h_piv_ok
        & s_piv_ok
        & sol64.isfinite().all()
        & sol_cast.isfinite().all()
        & (res_h <= 1e-5 * scale_h)
        & (res_c <= 1e-5 * scale_c)
    )
    sol_clean = torch.where(ok, sol_cast, torch.zeros_like(sol_cast))
    return sol_clean, ok


def compress_clamped_relu_sq_ffn_obs_v73(
    w1: Tensor,
    w2: Tensor,
    calib_x: Tensor,
    *,
    keep_width: int,
    clamp_scale: float = 16.0,
    ridge_eps: float = 1e-5,
    use_fp8_linear: bool = False,
    quant_block_size: int = 32,
    eval_padded_layout: bool = False,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
    """Fail-closed Clamped-``ReLU^2`` FFN pruning + Cholesky OBS refit + deployed-layout MSE rollback.

    When ``eval_padded_layout=True`` (used in async zero-padded deployment), evaluates FP8/deployed
    MSE on the EXACT padded `[D, d_ff]` / `[d_ff, D]` weight layout so FP8 block grouping matches
    deployment bit-for-bit! Zero host syncs.
    """
    d_ff = w1.size(1)
    if keep_width < 1 or keep_width > d_ff:
        raise ValueError(f"keep_width={keep_width} must be in [1, {d_ff}]")

    orig_dt = w1.dtype
    fin_in = w1.isfinite().all() & w2.isfinite().all() & calib_x.isfinite().all()
    x_s = torch.where(calib_x.isfinite(), calib_x.double(), torch.zeros_like(calib_x, dtype=torch.float64))
    w1_s = torch.where(w1.isfinite(), w1.double(), torch.zeros_like(w1, dtype=torch.float64))
    w2_s = torch.where(w2.isfinite(), w2.double(), torch.zeros_like(w2, dtype=torch.float64))

    act = clamped_relu_sq(x_s @ w1_s, clamp_scale)
    y_teacher64 = act @ w2_s
    neuron_score = act.square().sum(dim=0) * w2_s.square().sum(dim=1)
    keep_idx = _rank_top_ids(neuron_score, keep_width)

    a_keep = act.index_select(1, keep_idx)
    gram = a_keep.mT @ a_keep
    eye = torch.eye(keep_width, device=gram.device, dtype=torch.float64)
    gram_reg = 0.5 * (gram + gram.mT) + ridge_eps * eye
    chol_g, info_g = torch.linalg.cholesky_ex(gram_reg, check_errors=False)
    g_piv_ok = (info_g == 0) & chol_g.isfinite().all() & _is_equilibrated_spd(gram_reg)
    chol_safe = torch.where(g_piv_ok, chol_g, eye)
    w2_refit64 = torch.cholesky_solve(a_keep.mT @ y_teacher64, chol_safe)

    w1_keep_dep = w1.index_select(1, keep_idx)
    w2_keep_dep = w2.index_select(0, keep_idx)
    w2_refit_dep = w2_refit64.to(orig_dt)

    refit_ok = fin_in & g_piv_ok & w2_refit64.isfinite().all() & w2_refit_dep.isfinite().all() & w1_keep_dep.isfinite().all()
    w2_refit_clean = torch.where(refit_ok, w2_refit_dep, w2_keep_dep)

    # Exact deployed-dtype + deployed-layout forward MSE comparison (including FP8 QDQ!)
    x_dep = torch.where(calib_x.isfinite(), calib_x.to(orig_dt), torch.zeros_like(calib_x, dtype=orig_dt))
    y_orig_dep = fp8_linear(
        clamped_relu_sq(fp8_linear(x_dep, w1, block_size=quant_block_size, enabled=use_fp8_linear), clamp_scale),
        w2,
        block_size=quant_block_size,
        enabled=use_fp8_linear,
    )
    if eval_padded_layout:
        w1_eval = torch.zeros_like(w1)
        w1_eval.index_copy_(1, keep_idx, w1_keep_dep)
        w2_k_eval = torch.zeros_like(w2)
        w2_k_eval.index_copy_(0, keep_idx, w2_keep_dep)
        w2_r_eval = torch.zeros_like(w2)
        w2_r_eval.index_copy_(0, keep_idx, w2_refit_clean)
    else:
        w1_eval, w2_k_eval, w2_r_eval = w1_keep_dep, w2_keep_dep, w2_refit_clean

    h_keep_dep = clamped_relu_sq(
        fp8_linear(x_dep, w1_eval, block_size=quant_block_size, enabled=use_fp8_linear), clamp_scale
    )
    y_keep_dep = fp8_linear(h_keep_dep, w2_k_eval, block_size=quant_block_size, enabled=use_fp8_linear)
    y_refit_dep = fp8_linear(h_keep_dep, w2_r_eval, block_size=quant_block_size, enabled=use_fp8_linear)

    mse_keep = (y_orig_dep.double() - y_keep_dep.double()).square().mean()
    mse_refit = (y_orig_dep.double() - y_refit_dep.double()).square().mean()
    use_refit = refit_ok & y_refit_dep.isfinite().all() & (mse_refit <= mse_keep)
    w2_best = torch.where(use_refit, w2_refit_clean, w2_keep_dep)
    y_best = torch.where(use_refit, y_refit_dep, y_keep_dep)

    solve_ok = refit_ok & y_best.isfinite().all() & w2_best.isfinite().all()
    res_frob = (y_orig_dep.double() - y_best.double()).norm()
    rel_err = res_frob / y_orig_dep.double().norm().clamp_min(1e-12)
    return (
        w1_keep_dep,
        w2_best,
        keep_idx,
        {
            "residual_frob": res_frob.float(),
            "relative_err": rel_err.float(),
            "mse_keep_dep": mse_keep.float(),
            "mse_refit_dep": mse_refit.float(),
            "refit_accepted": use_refit,
            "solve_ok": solve_ok,
        },
    )


def solve_dense4_width_dp_v73(
    stage_losses: Tensor, stage_costs: Tensor, budget: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact device-native 4-layer discrete Bellman DP matching Lean ``dense_width_dp_optimal``."""
    if stage_losses.ndim != 2 or stage_losses.size(0) != 4:
        raise ValueError(f"Expected stage_losses shape [4, J], got {tuple(stage_losses.shape)}")
    if stage_costs.shape != stage_losses.shape:
        raise ValueError("stage_costs and stage_losses must have matching shapes")
    _validate_int(budget, "budget", min_val=0)

    grid = torch.arange(budget + 1, device=stage_costs.device, dtype=torch.long)
    dp = stage_losses.new_zeros((budget + 1,))
    backptrs: list[Tensor] = []
    for i in range(4):
        prev_b = grid.unsqueeze(1) - stage_costs[i].unsqueeze(0)
        cand = dp[prev_b.clamp_min(0)] + stage_losses[i].unsqueeze(0)
        dp, arg = cand.masked_fill(prev_b < 0, torch.inf).min(dim=1)
        backptrs.append(arg)

    cur_b = grid[-1:]
    chosen: list[Tensor] = []
    for i in range(3, -1, -1):
        opt_k = backptrs[i].gather(0, cur_b)
        chosen.append(opt_k)
        cur_b = (cur_b - stage_costs[i].gather(0, opt_k)).clamp_min(0)
    return dp[-1:], torch.cat(chosen[::-1]), dp[-1:].isfinite()


# ============================================================================
# SECTION 7: Stage (e) — 3-Stream Wide Residual Multi-Rail Majorant
# ============================================================================


def compute_wide3_rail_budget_v73(
    step_matrices: Tensor,
    step_injections: Tensor,
    init_err: Tensor,
) -> Tensor:
    """Exact 72-sublayer 3-rail error majorant matching Lean ``wide3_rail_budget_depth72``."""
    if step_matrices.shape != (72, 3, 3):
        raise ValueError(f"Expected step_matrices [72, 3, 3], got {tuple(step_matrices.shape)}")
    e = init_err.double().clone()
    for t in range(72):
        e = step_matrices[t].double() @ e + step_injections[t].double()
    return e.to(init_err.dtype)


# ============================================================================
# SECTION 8: Stage (f) — Decoupled Untied Vocab & Shift-Invariant FP64 KL
# ============================================================================


class UntiedMultiTierVocabV73(nn.Module):
    """Zero-waste decoupled untied ``E_in`` / ``E_out`` Head-Tail vocabulary (0 two-metric conflict!)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        in_head_ids: Tensor,
        in_tail_ids: Tensor,
        in_head_weight: Tensor,
        in_tail_u: Tensor,
        in_tail_b: Tensor,
        out_head_ids: Tensor,
        out_tail_ids: Tensor,
        out_head_weight: Tensor,
        out_tail_u: Tensor,
        out_tail_b: Tensor,
        out_tail_bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=2)
        self.d_model = _validate_int(d_model, "d_model", min_val=1)
        self.in_v_head = int(in_head_ids.numel())
        self.in_v_tail = int(in_tail_ids.numel())
        self.out_v_head = int(out_head_ids.numel())
        self.out_v_tail = int(out_tail_ids.numel())
        if self.in_v_head + self.in_v_tail != self.vocab_size:
            raise ValueError("in_head_ids + in_tail_ids must partition vocab_size")
        if self.out_v_head + self.out_v_tail != self.vocab_size:
            raise ValueError("out_head_ids + out_tail_ids must partition vocab_size")
        self.in_rank = int(in_tail_b.size(1))
        self.out_rank = int(out_tail_b.size(1))

        dev = in_head_ids.device
        in_is_head = torch.zeros((vocab_size,), device=dev, dtype=torch.bool)
        in_h_slot = torch.zeros((vocab_size,), device=dev, dtype=torch.long)
        in_t_slot = torch.zeros((vocab_size,), device=dev, dtype=torch.long)
        if self.in_v_head > 0:
            in_is_head.scatter_(0, in_head_ids, True)
            in_h_slot.scatter_(0, in_head_ids, torch.arange(self.in_v_head, device=dev))
        if self.in_v_tail > 0:
            in_t_slot.scatter_(0, in_tail_ids, torch.arange(self.in_v_tail, device=dev))
        self.register_buffer("in_is_head", in_is_head)
        self.register_buffer("in_h_slot", in_h_slot)
        self.register_buffer("in_t_slot", in_t_slot)
        self.in_head_weight = nn.Parameter(in_head_weight.clone(), requires_grad=False)
        self.in_tail_u = nn.Parameter(in_tail_u.clone(), requires_grad=False)
        self.in_tail_b = nn.Parameter(in_tail_b.clone(), requires_grad=False)

        out_is_head = torch.zeros((vocab_size,), device=dev, dtype=torch.bool)
        out_h_slot = torch.zeros((vocab_size,), device=dev, dtype=torch.long)
        out_t_slot = torch.zeros((vocab_size,), device=dev, dtype=torch.long)
        if self.out_v_head > 0:
            out_is_head.scatter_(0, out_head_ids, True)
            out_h_slot.scatter_(0, out_head_ids, torch.arange(self.out_v_head, device=dev))
        if self.out_v_tail > 0:
            out_t_slot.scatter_(0, out_tail_ids, torch.arange(self.out_v_tail, device=dev))
        self.register_buffer("out_is_head", out_is_head)
        self.register_buffer("out_h_slot", out_h_slot)
        self.register_buffer("out_t_slot", out_t_slot)
        out_dt = torch.float64 if out_head_weight.dtype == torch.float64 else torch.float32
        self.out_head_weight = nn.Parameter(out_head_weight.to(out_dt).clone(), requires_grad=False)
        self.out_tail_u = nn.Parameter(out_tail_u.to(out_dt).clone(), requires_grad=False)
        self.out_tail_b = nn.Parameter(out_tail_b.to(out_dt).clone(), requires_grad=False)
        if out_tail_bias is None:
            out_tail_bias = torch.zeros((vocab_size,), device=dev, dtype=out_dt)
        self.register_buffer("out_tail_bias", out_tail_bias.to(out_dt).clone())

    def embed(self, token_ids: Tensor) -> Tensor:
        """Branch-free decoupled ``E_in`` lookup (0 nonzero, 0 bool-mask indexing, 0 syncs)."""
        flat = token_ids.reshape(-1)
        is_h = self.in_is_head.index_select(0, flat).unsqueeze(-1)
        if self.in_v_tail > 0:
            e_tail = self.in_tail_u.index_select(0, self.in_t_slot.index_select(0, flat)) @ self.in_tail_b.mT
        else:
            e_tail = torch.zeros((flat.numel(), self.d_model), device=flat.device, dtype=self.in_head_weight.dtype)
        if self.in_v_head > 0:
            e_head = self.in_head_weight.index_select(0, self.in_h_slot.index_select(0, flat))
            out = torch.where(is_h, e_head, e_tail)
        else:
            out = e_tail
        return out.view(*token_ids.shape, self.d_model)

    def iter_lm_head_chunks(
        self, h: Tensor, *, vocab_chunk_size: int = 4096
    ) -> Iterator[tuple[int, int, Tensor]]:
        """Yield ``(v_start, v_end, logits_chunk [M, c])`` with STRICT ``c < V`` (0 ``[M, V]`` allocs)."""
        req = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
        chunk = min(req, self.vocab_size - 1)
        out_dt = self.out_tail_b.dtype
        hf = h.to(out_dt)
        h_proj = hf @ self.out_tail_b
        for v0 in range(0, self.vocab_size, chunk):
            v1 = min(v0 + chunk, self.vocab_size)
            c = v1 - v0
            if self.out_v_tail > 0:
                u_chunk = self.out_tail_u.index_select(0, self.out_t_slot[v0:v1])
                logits_tail = h_proj @ u_chunk.mT
            else:
                logits_tail = torch.zeros((hf.size(0), c), device=hf.device, dtype=out_dt)
            if self.out_v_head > 0:
                is_h = self.out_is_head[v0:v1].unsqueeze(0)
                w_chunk = self.out_head_weight.index_select(0, self.out_h_slot[v0:v1])
                logits_head = hf @ w_chunk.mT
                logits = torch.where(is_h, logits_head, logits_tail)
            else:
                logits = logits_tail
            logits = logits + self.out_tail_bias[v0:v1].unsqueeze(0)
            yield v0, v1, logits

    def vocab_param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def _max_shrinking_rank(v_tail: int, d: int, req_rank: int) -> int:
    """Compute largest rank ``r <= req_rank`` whose tail storage ``(v_tail + d) * r < v_tail * d``."""
    if v_tail <= 0:
        return 1
    max_r = (v_tail * d - 1) // (v_tail + d)
    return max(1, min(req_rank, d, max_r)) if max_r >= 1 else 1


def compile_decoupled_untied_vocab_v73(
    e_in: Tensor,
    e_out: Tensor,
    input_freq: Tensor,
    output_prob: Tensor,
    *,
    in_v_head: int,
    in_rank: int,
    out_v_head: int,
    out_rank: int,
    apply_output_gauge_center: bool = True,
    jacobi_sweeps: int = 8,
) -> tuple[UntiedMultiTierVocabV73, dict[str, Tensor]]:
    """Zero-backprop independent compilation of untied ``E_in`` and ``E_out`` with shrinkage-safe ranks."""
    v_size, d = e_in.shape
    if e_out.shape != (v_size, d):
        raise ValueError("e_in and e_out must have identical shape [V, D]")
    in_v_tail = v_size - in_v_head
    out_v_tail = v_size - out_v_head
    eff_in_rank = _max_shrinking_rank(in_v_tail, d, in_rank)
    eff_out_rank = _max_shrinking_rank(out_v_tail, d, out_rank)
    out_dt = torch.float64 if e_out.dtype == torch.float64 else torch.float32

    p_in = input_freq.float().clamp_min(1e-12)
    p_in = p_in / p_in.sum().clamp_min(1e-12)
    in_order = _rank_top_ids(p_in, v_size)
    in_head_ids = in_order[:in_v_head]
    in_tail_ids = in_order[in_v_head:]
    e_in_f = e_in.float()
    e_in_tail = e_in_f.index_select(0, in_tail_ids)
    w_in_tail = p_in.index_select(0, in_tail_ids).sqrt().unsqueeze(-1)
    ew_in = e_in_tail * w_in_tail
    gram_in = ew_in.mT @ ew_in
    b_in, j_off_in, j_orth_in = _jacobi_top_eigenvectors_device(gram_in, eff_in_rank, sweeps=jacobi_sweeps)
    u_in_tail = e_in_tail @ b_in
    in_head_w = e_in_f.index_select(0, in_head_ids) if in_v_head > 0 else e_in_f.new_empty((0, d))
    in_tail_err_sq = (ew_in - (ew_in @ b_in) @ b_in.mT).square().sum()

    p_out = output_prob.to(out_dt).clamp_min(1e-12)
    p_out = p_out / p_out.sum().clamp_min(1e-12)
    e_out_f = e_out.to(out_dt)
    if apply_output_gauge_center:
        mu_out = (p_out.unsqueeze(-1) * e_out_f).sum(dim=0, keepdim=True)
        e_out_c = e_out_f - mu_out
        gauge_energy_drop = mu_out.square().sum()
    else:
        e_out_c = e_out_f
        gauge_energy_drop = torch.zeros((), device=e_out.device, dtype=out_dt)

    out_order = _rank_top_ids(p_out, v_size)
    out_head_ids = out_order[:out_v_head]
    out_tail_ids = out_order[out_v_head:]
    e_out_tail = e_out_c.index_select(0, out_tail_ids)
    w_out_tail = p_out.index_select(0, out_tail_ids).sqrt().unsqueeze(-1)
    ew_out = e_out_tail * w_out_tail
    gram_out = ew_out.mT @ ew_out
    b_out, j_off_out, j_orth_out = _jacobi_top_eigenvectors_device(gram_out, eff_out_rank, sweeps=jacobi_sweeps)
    u_out_tail = e_out_tail @ b_out
    out_head_w = e_out_c.index_select(0, out_head_ids) if out_v_head > 0 else e_out_c.new_empty((0, d))
    out_tail_err_sq = (ew_out - (ew_out @ b_out) @ b_out.mT).square().sum()

    vocab_mod = UntiedMultiTierVocabV73(
        v_size,
        d,
        in_head_ids=in_head_ids,
        in_tail_ids=in_tail_ids,
        in_head_weight=in_head_w.to(e_in.dtype),
        in_tail_u=u_in_tail.to(e_in.dtype),
        in_tail_b=b_in.to(e_in.dtype),
        out_head_ids=out_head_ids,
        out_tail_ids=out_tail_ids,
        out_head_weight=out_head_w,
        out_tail_u=u_out_tail,
        out_tail_b=b_out,
    )
    diag = {
        "in_tail_weighted_err_sq": in_tail_err_sq,
        "out_tail_weighted_err_sq": out_tail_err_sq.float(),
        "out_gauge_energy_drop": gauge_energy_drop.float(),
        "jacobi_offdiag_max": torch.maximum(j_off_in.float(), j_off_out.float()),
        "jacobi_orth_max": torch.maximum(j_orth_in.float(), j_orth_out.float()),
    }
    return vocab_mod, diag


def compute_tail_marginal_bias_v73(
    log_p_sum: Tensor, log_q_sum: Tensor, is_head_mask: Tensor
) -> tuple[Tensor, Tensor]:
    """Closed-form head-preserving tail-only marginal logit bias matching Lean ``untied_output_tail_bias_drop``."""
    log_p = log_p_sum.double() - log_p_sum.double().logsumexp(dim=0)
    log_q = log_q_sum.double() - log_q_sum.double().logsumexp(dim=0)
    log_ph = log_p.masked_fill(~is_head_mask, -torch.inf).logsumexp(dim=0)
    log_qh = log_q.masked_fill(~is_head_mask, -torch.inf).logsumexp(dim=0)
    b_tail = torch.where(is_head_mask, torch.zeros_like(log_p), (log_p - log_q) - (log_ph - log_qh))
    p_tail_term = torch.where(is_head_mask, torch.zeros_like(log_p), log_p.exp() * (log_p - log_q))
    d_coarse = log_ph.exp() * (log_ph - log_qh) + p_tail_term.sum()
    return b_tail.float(), d_coarse.clamp_min(0.0)


def _bregman_kl_term(log_p: Tensor, log_q: Tensor) -> Tensor:
    """Zero-cancellation nonnegative per-token Bregman KL: ``p * (exp(d) - 1 - d)`` for ``d = log_q - log_p``.

    Handles ``log_p = log_q = -inf`` cleanly as ``0.0`` (zero ``NaN`` even at ``±DBL_MAX``!).
    """
    both_neg_inf = (log_p == -torch.inf) & (log_q == -torch.inf)
    d = torch.where(both_neg_inf, torch.zeros_like(log_p), log_q - log_p)
    p = log_p.exp()
    q = log_q.exp()
    small = d.abs() < 1e-4
    d_safe = torch.where(small, d, torch.zeros_like(d))
    taylor = d_safe.square() * (0.5 + d_safe * (1.0 / 6.0 + d_safe * (1.0 / 24.0)))
    # Guard p == 0 & d == -inf so 0 * inf never produces NaN!
    p_d = torch.where(p > 0.0, p * d, torch.zeros_like(p))
    direct = (q - p - p_d).clamp_min(0.0)
    out = torch.where(small, p * taylor, direct)
    return torch.where(both_neg_inf, torch.zeros_like(out), out)


def _streamed_kl_core(
    mt: int,
    v_size: int,
    device: torch.device,
    tile_iter_fn: Any,
) -> dict[str, Tensor]:
    """Shift-preserving 4-pass zero-cancellation FP64 online-softmax KL + centered-variance sandwich.

    Computes raw shifted logit differences ``du = (zs - max_s) - (zt - max_t)`` BEFORE subtracting
    ``log(Z)`` so tiny perturbations (`1e-18`, `1e-16`) never cancel against `log(2)`, handles
    large common shifts (`1e16`, `2^60`), `±DBL_MAX`, and teacher underflow (`[0,-800]` vs `[0,-200]`),
    and fails closed (`sandwich_holds=False`) on any nonfinite KL/bound!
    """
    # Pass 1: exact per-row max
    max_t = torch.full((mt,), -torch.inf, device=device, dtype=torch.float64)
    max_s = max_t.clone()
    for _, _, zt, zs in tile_iter_fn():
        max_t = torch.maximum(max_t, zt.amax(dim=-1))
        max_s = torch.maximum(max_s, zs.amax(dim=-1))

    # Pass 2: shifted logsumexp
    sum_exp_t = torch.zeros((mt,), device=device, dtype=torch.float64)
    sum_exp_s = torch.zeros((mt,), device=device, dtype=torch.float64)
    for _, _, zt, zs in tile_iter_fn():
        sum_exp_t = sum_exp_t + (zt - max_t.unsqueeze(-1)).exp().sum(dim=-1)
        sum_exp_s = sum_exp_s + (zs - max_s.unsqueeze(-1)).exp().sum(dim=-1)
    log_z_t = sum_exp_t.log()
    log_z_s = sum_exp_s.log()

    # Pass 3: raw shifted du = (zs - max_s) - (zt - max_t), Bregman KL, TV, marginals, lo/hi/m1
    lo = torch.full((mt,), torch.inf, device=device, dtype=torch.float64)
    hi = torch.full((mt,), -torch.inf, device=device, dtype=torch.float64)
    kl_breg = torch.zeros((mt,), device=device, dtype=torch.float64)
    rev_breg = torch.zeros_like(kl_breg)
    tv = torch.zeros_like(kl_breg)
    mu_du_p = torch.zeros_like(kl_breg)
    mu_du_q = torch.zeros_like(kl_breg)
    p_underflow_q_pos = torch.zeros((mt,), device=device, dtype=torch.bool)
    lp_acc = torch.full((v_size,), -torch.inf, device=device, dtype=torch.float64)
    lq_acc = torch.full((v_size,), -torch.inf, device=device, dtype=torch.float64)

    dm = (max_s - max_t).unsqueeze(-1)

    def _paired_du(az: Tensor, bs: Tensor, zt: Tensor, zs: Tensor) -> Tensor:
        both_neg_inf = (az == -torch.inf) & (bs == -torch.inf)
        raw_diff = zs - zt
        big_shift = (~raw_diff.isfinite()) | (dm.abs() > 1e6)
        du_raw = torch.where(big_shift, bs - az, raw_diff - dm)
        return torch.where(both_neg_inf, torch.zeros_like(az), du_raw)

    for v0, v1, zt, zs in tile_iter_fn():
        az = zt - max_t.unsqueeze(-1)
        bs = zs - max_s.unsqueeze(-1)
        log_p = az - log_z_t.unsqueeze(-1)
        log_q = bs - log_z_s.unsqueeze(-1)
        p = log_p.exp()
        q = log_q.exp()
        du = _paired_du(az, bs, zt, zs)
        lo = torch.minimum(lo, du.amin(dim=-1))
        hi = torch.maximum(hi, du.amax(dim=-1))

        kl_breg = kl_breg + _bregman_kl_term(log_p, log_q).sum(dim=-1)
        rev_breg = rev_breg + _bregman_kl_term(log_q, log_p).sum(dim=-1)
        tv = tv + 0.5 * (p - q).abs().sum(dim=-1)
        mu_du_p = mu_du_p + torch.where(p > 0.0, p * du, torch.zeros_like(p)).sum(dim=-1)
        mu_du_q = mu_du_q + torch.where(q > 0.0, q * (-du), torch.zeros_like(q)).sum(dim=-1)
        p_underflow_q_pos = p_underflow_q_pos | ((p == 0.0) & (q > 0.0)).any(dim=-1)
        lp_acc[v0:v1] = torch.logaddexp(lp_acc[v0:v1], log_p.logsumexp(dim=0))
        lq_acc[v0:v1] = torch.logaddexp(lq_acc[v0:v1], log_q.logsumexp(dim=0))

    # Pass 4: direct centered variance + small-oscillation zero-cancellation log1p(sum p * phi(dv))!
    var = torch.zeros((mt,), device=device, dtype=torch.float64)
    small_kl_acc = torch.zeros((mt,), device=device, dtype=torch.float64)
    small_rev_acc = torch.zeros((mt,), device=device, dtype=torch.float64)
    osc = (hi - lo).clamp_min(0.0)
    use_small = osc.isfinite() & (osc <= 1e-4)

    for _, _, zt, zs in tile_iter_fn():
        az = zt - max_t.unsqueeze(-1)
        bs = zs - max_s.unsqueeze(-1)
        log_p = az - log_z_t.unsqueeze(-1)
        log_q = bs - log_z_s.unsqueeze(-1)
        p = log_p.exp()
        q = log_q.exp()
        du = _paired_du(az, bs, zt, zs)
        dv_p = du - mu_du_p.unsqueeze(-1)
        var = var + torch.where(p > 0.0, p * dv_p.square(), torch.zeros_like(p)).sum(dim=-1)

        dv_p_s = torch.where(use_small.unsqueeze(-1), dv_p, torch.zeros_like(dv_p))
        phi_p = dv_p_s.square() * (0.5 + dv_p_s * (1.0 / 6.0 + dv_p_s * (1.0 / 24.0)))
        small_kl_acc = small_kl_acc + (p * phi_p).sum(dim=-1)

        dv_q = (-du) - mu_du_q.unsqueeze(-1)
        dv_q_s = torch.where(use_small.unsqueeze(-1), dv_q, torch.zeros_like(dv_q))
        phi_q = dv_q_s.square() * (0.5 + dv_q_s * (1.0 / 6.0 + dv_q_s * (1.0 / 24.0)))
        small_rev_acc = small_rev_acc + (q * phi_q).sum(dim=-1)

    kl = torch.where(use_small, torch.log1p(small_kl_acc.clamp_min(0.0)), kl_breg)
    rev = torch.where(use_small, torch.log1p(small_rev_acc.clamp_min(0.0)), rev_breg)

    osc_finite = osc.isfinite()
    exp_neg_r = (-osc.clamp_max(700.0)).exp()
    fisher_lower = torch.where(osc_finite & (osc <= 700.0), 0.5 * exp_neg_r * var, torch.zeros_like(var))

    exp_pos_r = osc.clamp_max(700.0).exp()
    fisher_upper = torch.where(
        osc_finite & (osc <= 700.0) & (~p_underflow_q_pos),
        0.5 * exp_pos_r * var,
        torch.full_like(var, torch.inf),
    )
    hoeffding_upper = osc.square() / 8.0
    tight_upper = torch.minimum(fisher_upper, hoeffding_upper)
    rel_t = 1e-11
    sandwich_holds = (
        kl.isfinite()
        & rev.isfinite()
        & fisher_lower.isfinite()
        & tight_upper.isfinite()
        & hoeffding_upper.isfinite()
        & (fisher_lower <= kl * (1.0 + rel_t))
        & (kl <= tight_upper * (1.0 + rel_t))
        & (rev <= hoeffding_upper * (1.0 + rel_t))
    ).all()
    return {
        "kl_forward": kl,
        "kl_reverse": rev,
        "tv": tv,
        "oscillation_R": osc,
        "teacher_var": var,
        "kl_lower_fisher": fisher_lower,
        "kl_upper_tight": tight_upper,
        "kl_reverse_upper_hoeffding": hoeffding_upper,
        "sandwich_holds": sandwich_holds,
        "log_p_sum": lp_acc,
        "log_q_sum": lq_acc,
    }


def streamed_kl_and_bounds_from_logits_v73(
    z_teacher: Tensor,
    z_student: Tensor,
    *,
    vocab_chunk_size: int = 4096,
) -> dict[str, Tensor]:
    """Direct streamed FP64 zero-cancellation KL + centered-variance sandwich on logit tensors ``[M, V]``."""
    m_total, v_size = z_teacher.shape
    if v_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {v_size}")
    c_vocab = min(_validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)

    def _chunks() -> Iterator[tuple[int, int, Tensor, Tensor]]:
        for v0 in range(0, v_size, c_vocab):
            v1 = min(v0 + c_vocab, v_size)
            yield v0, v1, z_teacher[:, v0:v1].double(), z_student[:, v0:v1].double()

    return _streamed_kl_core(m_total, v_size, z_teacher.device, _chunks)


def streamed_kl_and_bounds_v73(
    h_teacher: Tensor,
    h_student: Tensor,
    w_teacher: Tensor,
    student_head: Tensor | UntiedMultiTierVocabV73,
    *,
    vocab_chunk_size: int = 4096,
    token_chunk_size: int = 64,
) -> dict[str, Tensor]:
    """Streamed FP64 zero-cancellation KL + centered-variance sandwich (ZERO ``[M, V]`` allocs)."""
    m_total = h_teacher.size(0)
    v_size = w_teacher.size(0)
    if v_size < 2:
        raise ValueError(f"vocab_size must be >= 2 for chunked streaming, got {v_size}")
    c_vocab = min(_validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)
    c_tok = min(_validate_int(token_chunk_size, "token_chunk_size", min_val=1), m_total)
    t_dt = torch.float64 if (h_teacher.dtype == torch.float64 and w_teacher.dtype == torch.float64) else torch.float32

    keys = (
        "kl_forward",
        "kl_reverse",
        "tv",
        "oscillation_R",
        "teacher_var",
        "kl_lower_fisher",
        "kl_upper_tight",
        "kl_reverse_upper_hoeffding",
    )
    acc: dict[str, list[Tensor]] = {k: [] for k in keys}
    lp_all = torch.full((v_size,), -torch.inf, device=h_teacher.device, dtype=torch.float64)
    lq_all = torch.full((v_size,), -torch.inf, device=h_teacher.device, dtype=torch.float64)

    for t0 in range(0, m_total, c_tok):
        t1 = min(t0 + c_tok, m_total)
        ht = h_teacher[t0:t1].to(t_dt)
        hs = h_student[t0:t1].to(t_dt)

        def _tile_iter() -> Iterator[tuple[int, int, Tensor, Tensor]]:
            if isinstance(student_head, UntiedMultiTierVocabV73):
                for v0, v1, ls_dep in student_head.iter_lm_head_chunks(hs, vocab_chunk_size=c_vocab):
                    lt_f64 = (ht @ w_teacher[v0:v1].to(t_dt).mT).double()
                    yield v0, v1, lt_f64, ls_dep.double()
            else:
                s_dt = torch.float64 if (hs.dtype == torch.float64 and student_head.dtype == torch.float64) else torch.float32
                for v0 in range(0, v_size, c_vocab):
                    v1 = min(v0 + c_vocab, v_size)
                    lt_f64 = (ht @ w_teacher[v0:v1].to(t_dt).mT).double()
                    ls_f64 = (hs.to(s_dt) @ student_head[v0:v1].to(s_dt).mT).double()
                    yield v0, v1, lt_f64, ls_f64

        res_t = _streamed_kl_core(t1 - t0, v_size, ht.device, _tile_iter)
        for k in keys:
            acc[k].append(res_t[k])
        lp_all = torch.logaddexp(lp_all, res_t["log_p_sum"])
        lq_all = torch.logaddexp(lq_all, res_t["log_q_sum"])

    out = {k: torch.cat(acc[k]) for k in keys}
    rel_t = 1e-11
    out["sandwich_holds"] = (
        out["kl_forward"].isfinite()
        & out["kl_reverse"].isfinite()
        & out["kl_lower_fisher"].isfinite()
        & out["kl_upper_tight"].isfinite()
        & out["kl_reverse_upper_hoeffding"].isfinite()
        & (out["kl_lower_fisher"] <= out["kl_forward"] * (1.0 + rel_t))
        & (out["kl_forward"] <= out["kl_upper_tight"] * (1.0 + rel_t))
        & (out["kl_reverse"] <= out["kl_reverse_upper_hoeffding"] * (1.0 + rel_t))
    ).all()
    out["log_p_sum"] = lp_all
    out["log_q_sum"] = lq_all
    return out


def mtp_acceptance_certificate_v73(
    step_tv: Tensor, step_kl: Tensor
) -> dict[str, Tensor]:
    """Fixed-prefix Depth-3 MTP conditional acceptance certificate (Lean ``mtp_draft3_expected_length_mono``).

    For a single fixed prefix with conditional step acceptance probabilities
    ``alpha_k = 1 - TV_k`` and Pinsker lower bounds ``lb_k = max(0, 1 - sqrt(KL_k / 2))``
    (shape ``[3]`` or per-independent-prefix ``[M, 3]``), certifies pointwise:
      ``lb_1 + lb_1*lb_2 + lb_1*lb_2*lb_3 <= alpha_1 + alpha_1*alpha_2 + alpha_1*alpha_2*alpha_3``.
    Note: for correlated multi-branch speculative trees where step 2 depends on the sampled step-1
    token, use ``mtp_tree_acceptance_exact_v73`` which weights branch ``b`` by accepted mass
    ``min(p_1(b), q_1(b))`` rather than unconditioned proposal mass!
    """
    tv = step_tv.unsqueeze(0) if step_tv.ndim == 1 else step_tv
    kl = step_kl.unsqueeze(0) if step_kl.ndim == 1 else step_kl
    if tv.ndim != 2 or tv.size(1) != 3 or kl.shape != tv.shape:
        raise ValueError(f"Expected matching [M, 3] tensors, got tv={tuple(tv.shape)}, kl={tuple(kl.shape)}")

    alpha_exact = (1.0 - tv).clamp(0.0, 1.0)
    alpha_pinsker = (1.0 - torch.sqrt((kl / 2.0).clamp_min(0.0))).clamp(0.0, 1.0)
    a1, a2, a3 = alpha_exact[:, 0], alpha_exact[:, 1], alpha_exact[:, 2]
    p1, p2, p3 = alpha_pinsker[:, 0], alpha_pinsker[:, 1], alpha_pinsker[:, 2]

    draft_exact = a1 + a1 * a2 + a1 * a2 * a3
    draft_lower = p1 + p1 * p2 + p1 * p2 * p3
    return {
        "alpha_exact_mean": alpha_exact.mean(dim=0),
        "alpha_pinsker_lower_mean": alpha_pinsker.mean(dim=0),
        "expected_accepted_draft_tokens": draft_exact.mean(),
        "expected_accepted_draft_tokens_lower": draft_lower.mean(),
        "expected_emitted_tokens": (1.0 + draft_exact).mean(),
        "expected_emitted_tokens_lower": (1.0 + draft_lower).mean(),
        "pointwise_lower_holds": (draft_lower <= draft_exact + 1e-15).all(),
    }


def mtp_tree_acceptance_exact_v73(
    p1: Tensor,
    q1: Tensor,
    p2_given_b: Tensor,
    q2_given_b: Tensor,
    p3_given_bc: Tensor,
    q3_given_bc: Tensor,
) -> dict[str, Tensor]:
    """Exact acceptance-conditioned Depth-3 speculative tree expectation & sound Pinsker lower bound.

    Weights each step-1 branch ``b`` by exact accepted probability ``w1(b) = min(p1(b), q1(b))``,
    step-2 branch ``(b, c)`` by ``w2(b,c) = w1(b) * min(p2(c|b), q2(c|b))``, and step-3 by
    ``w3(b,c) = w2(b,c) * sum_d min(p3(d|b,c), q3(d|b,c))``. Lower-bounds each conditional overlap
    ``min`` sum by its Pinsker floor ``max(0, 1 - sqrt(KL/2))`` using the EXACT accepted-branch
    weights (100% sound on correlated multi-branch Bernoulli trees!).
    """
    def _overlap_and_pinsker(p: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
        ov = torch.minimum(p, q).sum(dim=-1)
        kl = torch.where(p > 0.0, p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log()), torch.zeros_like(p)).sum(dim=-1).clamp_min(0.0)
        lb = (1.0 - torch.sqrt(0.5 * kl)).clamp(0.0, 1.0)
        return ov, lb

    w1 = torch.minimum(p1, q1)  # [B]
    a1 = w1.sum()
    _, lb1 = _overlap_and_pinsker(p1, q1)

    w2 = w1.unsqueeze(-1) * torch.minimum(p2_given_b, q2_given_b)  # [B, C]
    a12 = w2.sum()
    _, lb2_b = _overlap_and_pinsker(p2_given_b, q2_given_b)  # [B]
    # Sound lower bound on a12 = sum_b w1(b) * alpha2(b) >= sum_b w1(b) * lb2(b) >= lb1 * min_b lb2(b)
    lb12_cond = (w1 * lb2_b).sum()
    lb12_uncond = lb1 * lb2_b.amin()

    ov3_bc, lb3_bc = _overlap_and_pinsker(p3_given_bc, q3_given_bc)  # [B, C]
    a123 = (w2 * ov3_bc).sum()
    lb123_cond = (w2 * lb3_bc).sum()
    lb123_uncond = lb12_uncond * lb3_bc.amin()

    exact_draft = a1 + a12 + a123
    lower_cond = lb1 + lb12_cond + lb123_cond
    lower_uncond = lb1 + lb12_uncond + lb123_uncond
    return {
        "exact_expected_accepted_draft": exact_draft,
        "exact_expected_emitted": 1.0 + exact_draft,
        "sound_pinsker_lower_conditioned": lower_cond,
        "sound_pinsker_lower_unconditioned": lower_uncond,
        "sound_emitted_lower_conditioned": 1.0 + lower_cond,
        "sound_emitted_lower_unconditioned": 1.0 + lower_uncond,
    }


# ============================================================================
# SECTION 9: Faithful 72-Layer Structural Replica (Tiled Vision, Exact Ledger)
# ============================================================================


def _tiled_vision_self_attention(
    q: Tensor, k: Tensor, v: Tensor, inv_scale: float, *, q_tile: int = 64, k_tile: int = 256
) -> Tensor:
    """Strictly tiled online-softmax Vision self-attention (ZERO ``[H, N, N]`` allocation at N=12,100!).

    Shapes: ``q, k, v: [H, N, Dh]``. Peak memory is ``O(H * q_tile * k_tile)`` (~1 MiB vs 4.36 GiB!).
    """
    h_cnt, n_tok, d_h = q.shape
    eff_q = min(q_tile, max(1, n_tok - 1)) if n_tok > 1 else 1
    eff_k = min(k_tile, max(1, n_tok - 1)) if n_tok > 1 else 1
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    outs: list[Tensor] = []

    for q0 in range(0, n_tok, eff_q):
        q1 = min(q0 + eff_q, n_tok)
        m = q1 - q0
        q_blk = q[:, q0:q1, :].to(acc_dt)
        m_run = torch.full((h_cnt, m, 1), -torch.inf, device=q.device, dtype=acc_dt)
        l_run = torch.zeros((h_cnt, m, 1), device=q.device, dtype=acc_dt)
        o_run = torch.zeros((h_cnt, m, d_h), device=q.device, dtype=acc_dt)
        for k0 in range(0, n_tok, eff_k):
            k1 = min(k0 + eff_k, n_tok)
            scores = (q_blk @ k[:, k0:k1, :].to(acc_dt).mT) * inv_scale
            m_blk = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_run, m_blk)
            alpha = (m_run - m_new).exp()
            p_blk = (scores - m_new).exp()
            l_run = l_run * alpha + p_blk.sum(dim=-1, keepdim=True)
            o_run = o_run * alpha + p_blk @ v[:, k0:k1, :].to(acc_dt)
            m_run = m_new
        outs.append((o_run / l_run.clamp_min(1e-30)).to(v.dtype))
    return torch.cat(outs, dim=1)


class NemoChonkNanoReplicaV73(nn.Module):
    """Faithful 72-sublayer structural replica matching ``compute_parameter_ledger_v73`` to the exact parameter."""

    def __init__(
        self,
        cfg: NemoChonkNanoConfig,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int = 7303,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_dyadic_dsa: bool = False
        dev = torch.device(device)
        use_gen = (dev.type == "cpu") or torch.cuda.is_available()
        gen = torch.Generator(device=dev).manual_seed(seed) if use_gen else None

        def _mk(*shape: int, scale_div: float | None = None) -> Tensor:
            t = torch.randn(shape, generator=gen, device=dev, dtype=dtype)
            denom = math.sqrt(float(shape[-2])) if scale_div is None else scale_div
            return t / denom

        def _ones(*shape: int) -> Tensor:
            return torch.ones(shape, device=dev, dtype=dtype)

        d = cfg.dim
        out_dt = torch.float64 if dtype == torch.float64 else torch.float32
        self.e_in: nn.Parameter | None = nn.Parameter(_mk(cfg.vocab_size, d), requires_grad=False)
        self.e_out: nn.Parameter | None = nn.Parameter(_mk(cfg.vocab_size, d).to(out_dt), requires_grad=False)
        self.compressed_vocab: UntiedMultiTierVocabV73 | None = None

        self.pre_norms = nn.ParameterList([nn.Parameter(_ones(d), requires_grad=False) for _ in range(cfg.n_layers)])
        self.shortcut_norms = nn.ParameterList([nn.Parameter(_ones(d), requires_grad=False) for _ in range(cfg.n_moe_layers)])
        self.final_norm = nn.Parameter(_ones(d), requires_grad=False)

        r_read: list[Tensor] = []
        r_write: list[Tensor] = []
        r_keep: list[Tensor] = []
        for _ in range(cfg.n_layers):
            raw = _mk(3, cfg.wide_num_residuals, scale_div=1.0)
            r_read.append(torch.sigmoid(raw[0]))
            r_write.append(2.0 * torch.sigmoid(raw[1] - 5.3))
            r_keep.append(1.0 - cfg.wide_retention_max_forget * torch.sigmoid(-4.595 - raw[2]))
        self.rail_read = nn.Parameter(torch.stack(r_read), requires_grad=False)
        self.rail_write = nn.Parameter(torch.stack(r_write), requires_grad=False)
        self.rail_keep = nn.Parameter(torch.stack(r_keep), requires_grad=False)
        self.shortcut_read = nn.Parameter(
            torch.sigmoid(_mk(cfg.n_moe_layers, cfg.wide_num_residuals, scale_div=1.0)),
            requires_grad=False,
        )
        self.final_read = nn.Parameter(
            torch.sigmoid(_mk(cfg.wide_num_residuals, scale_div=1.0)),
            requires_grad=False,
        )

        # Stage (a): 32 GDP weights
        h_gdp = cfg.gdp_n_qk_heads
        d_qk, d_v = cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim
        qkv_ch = h_gdp * (4 * d_qk + 3 * d_v)
        v_tot = cfg.gdp_n_v_heads * d_v
        self.gdp_qkv = nn.ParameterList([nn.Parameter(_mk(d, qkv_ch), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_conv = nn.ParameterList([nn.Parameter(_mk(cfg.gdp_conv_kernel_size, qkv_ch, scale_div=2.0), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_beta = nn.ParameterList([nn.Parameter(_mk(d, 3 * h_gdp), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_alpha = nn.ParameterList([nn.Parameter(_mk(d, h_gdp), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_alog = nn.ParameterList([nn.Parameter(_mk(h_gdp, scale_div=1.0) - 2.0, requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_dt = nn.ParameterList([nn.Parameter(_mk(h_gdp, scale_div=1.0), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_gate = nn.ParameterList([nn.Parameter(_mk(d, v_tot), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_out = nn.ParameterList([nn.Parameter(_mk(v_tot, d), requires_grad=False) for _ in range(cfg.n_gdp_layers)])
        self.gdp_out_norm = nn.ParameterList([nn.Parameter(_ones(v_tot), requires_grad=False) for _ in range(cfg.n_gdp_layers)])

        # Stage (b): 8 NoPE DSA weights (+1 for MTP)
        n_dsa_all = cfg.n_dsa_layers + 1
        self.dsa_wq = nn.ParameterList([nn.Parameter(_mk(d, cfg.n_heads * cfg.head_dim), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_wkv = nn.ParameterList([nn.Parameter(_mk(d, 2 * cfg.n_kv_heads * cfg.head_dim), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_wo = nn.ParameterList([nn.Parameter(_mk(cfg.n_heads * cfg.head_dim, d), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_iq = nn.ParameterList([nn.Parameter(_mk(d, cfg.dsa_idx_n_heads * cfg.dsa_idx_head_dim), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_ik = nn.ParameterList([nn.Parameter(_mk(d, cfg.dsa_idx_head_dim), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_iw = nn.ParameterList([nn.Parameter(_mk(d, cfg.dsa_idx_n_heads), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_x_ln_w = nn.ParameterList([nn.Parameter(_ones(d), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_x_ln_b = nn.ParameterList([nn.Parameter(torch.zeros((d,), device=dev, dtype=dtype), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_k_ln_w = nn.ParameterList([nn.Parameter(_ones(cfg.dsa_idx_head_dim), requires_grad=False) for _ in range(n_dsa_all)])
        self.dsa_k_ln_b = nn.ParameterList([nn.Parameter(torch.zeros((cfg.dsa_idx_head_dim,), device=dev, dtype=dtype), requires_grad=False) for _ in range(n_dsa_all)])

        # Stage (c): 28 Latent Shortcut MoE weights (+1 for MTP)
        n_moe_all = cfg.n_moe_layers + 1
        d_lat, e_cnt, f_e = cfg.moe_expert_latent_dim, cfg.moe_num_experts, cfg.moe_expert_hidden_dim
        self.moe_router = nn.ParameterList([nn.Parameter(_mk(d, e_cnt), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_bias = nn.ParameterList([nn.Parameter(_mk(1, e_cnt, scale_div=100.0), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_down = nn.ParameterList([nn.Parameter(_mk(d, d_lat), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_up = nn.ParameterList([nn.Parameter(_mk(d_lat, d), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_lat_norm = nn.ParameterList([nn.Parameter(_ones(d_lat), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_w1 = nn.ParameterList([
            nn.Parameter(quantize_dequantize_mxfp4_ue8m0(_mk(e_cnt, d_lat, f_e), cfg.quant_block_size_in, axis=-2), requires_grad=False)
            for _ in range(n_moe_all)
        ])
        self.moe_w2 = nn.ParameterList([
            nn.Parameter(quantize_dequantize_mxfp4_ue8m0(_mk(e_cnt, f_e, d_lat), cfg.quant_block_size_in, axis=-2), requires_grad=False)
            for _ in range(n_moe_all)
        ])
        self.moe_sh1 = nn.ParameterList([nn.Parameter(_mk(d, f_e), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_sh2 = nn.ParameterList([nn.Parameter(_mk(f_e, d), requires_grad=False) for _ in range(n_moe_all)])
        self.moe_cluster_maps: list[Tensor | None] = [None] * n_moe_all

        # Stage (d): 4 Dense Clamped-ReLU^2 FFN weights
        self.dense_w1 = nn.ParameterList([nn.Parameter(_mk(d, cfg.hidden_dim), requires_grad=False) for _ in range(cfg.n_dense_layers)])
        self.dense_w2 = nn.ParameterList([nn.Parameter(_mk(cfg.hidden_dim, d), requires_grad=False) for _ in range(cfg.n_dense_layers)])

        # Stage (g): MTP + 30L Vision Encoder
        self.mtp_proj = nn.Parameter(_mk(2 * d, d), requires_grad=False)
        self.mtp_norms = nn.ParameterList([nn.Parameter(_ones(d), requires_grad=False) for _ in range(6)])

        z = cfg.vision_hidden_size
        vh = cfg.vision_intermediate_size
        ps = cfg.vision_patch_size
        sm = cfg.vision_spatial_merge_size
        self.vis_patch = nn.Parameter(_mk(3 * ps * ps, z), requires_grad=False)
        self.vis_in_norm = nn.Parameter(_ones(z), requires_grad=False)
        self.vis_qkv = nn.ParameterList([nn.Parameter(_mk(z, 3 * z), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_o = nn.ParameterList([nn.Parameter(_mk(z, z), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_gu = nn.ParameterList([nn.Parameter(_mk(z, 2 * vh), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_dn = nn.ParameterList([nn.Parameter(_mk(vh, z), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_attn_norms = nn.ParameterList([nn.Parameter(_ones(z), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_ffn_norms = nn.ParameterList([nn.Parameter(_ones(z), requires_grad=False) for _ in range(cfg.vision_num_hidden_layers)])
        self.vis_pre_proj_norm = nn.Parameter(_ones(z), requires_grad=False)
        self.vis_merge = nn.Parameter(_mk(sm * sm * z, z), requires_grad=False)
        self.vis_proj1 = nn.Parameter(_mk(z, d), requires_grad=False)
        self.vis_proj2 = nn.Parameter(_mk(d, d), requires_grad=False)

    def live_param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def install_compressed_vocab(self, vocab_mod: UntiedMultiTierVocabV73) -> None:
        self.compressed_vocab = vocab_mod
        self.e_in = None
        self.e_out = None

    def get_lm_head(self) -> Tensor | UntiedMultiTierVocabV73:
        if self.compressed_vocab is not None:
            return self.compressed_vocab
        assert self.e_out is not None
        return self.e_out

    def encode_vision(self, patches: Tensor) -> Tensor:
        """30-layer Vision Encoder with tiled online-softmax self-attention (0 ``[H, N, N]`` allocs)."""
        cfg = self.cfg
        z, vh = cfg.vision_hidden_size, cfg.vision_num_attention_heads
        n_tok = patches.size(0)
        grid = int(round(math.sqrt(n_tok)))
        sm = cfg.vision_spatial_merge_size
        if grid * grid != n_tok or grid % sm != 0:
            raise ValueError(
                f"Vision patch count {n_tok} must be square grid^2 with grid divisible by spatial_merge_size={sm}"
            )
        x = rms_norm(patches @ self.vis_patch, self.vis_in_norm, eps=cfg.norm_eps)
        r = torch.arange(n_tok, device=x.device)
        pos = torch.stack((r // grid, r % grid), dim=-1).float()
        head_d = z // vh
        freq = 10000.0 ** (-torch.arange(head_d // 4, device=x.device, dtype=torch.float32) * 4.0 / head_d)
        ang = (pos.unsqueeze(-1) * freq).flatten(1).unsqueeze(0)
        cos_a, sin_a = ang.cos().to(x.dtype), ang.sin().to(x.dtype)

        def _rot(y: Tensor) -> Tensor:
            a, b = y.chunk(2, dim=-1)
            return torch.cat((a * cos_a - b * sin_a, b * cos_a + a * sin_a), dim=-1)

        inv_s = 1.0 / math.sqrt(float(head_d))
        for l_idx in range(cfg.vision_num_hidden_layers):
            qkv = (rms_norm(x, self.vis_attn_norms[l_idx], eps=cfg.norm_eps) @ self.vis_qkv[l_idx]).view(n_tok, 3, vh, head_d)
            q, k, v = qkv.permute(1, 2, 0, 3).unbind(0)
            y_att = _tiled_vision_self_attention(_rot(q), _rot(k), v, inv_s)
            x = x + y_att.transpose(0, 1).flatten(1) @ self.vis_o[l_idx]
            g, u = (rms_norm(x, self.vis_ffn_norms[l_idx], eps=cfg.norm_eps) @ self.vis_gu[l_idx]).chunk(2, dim=-1)
            x = x + (F.silu(g) * u) @ self.vis_dn[l_idx]

        mg = grid // sm
        x = (
            rms_norm(x, self.vis_pre_proj_norm, eps=cfg.norm_eps)
            .view(mg, sm, mg, sm, z)
            .permute(0, 2, 4, 1, 3)
            .reshape(mg * mg, sm * sm * z)
        )
        x = (x @ self.vis_merge) @ self.vis_proj1
        return F.gelu(x, approximate="tanh") @ self.vis_proj2

    def _run_gdp(
        self, x: Tensor, idx: int, *, doc_ids: Tensor | None = None, verify_wy: bool = False
    ) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        t_len = x.size(0)
        h, d_qk, d_v = cfg.gdp_n_qk_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim
        fp8_on = cfg.use_fp8_linear_qdq
        blk = cfg.quant_block_size_in

        z = fp8_linear(x, self.gdp_qkv[idx], block_size=blk, enabled=fp8_on)
        mix = F.silu(_doc_isolated_conv4(z, self.gdp_conv[idx], doc_ids))
        q, k, v = mix.split((h * d_qk, h * 3 * d_qk, h * 3 * d_v), dim=-1)
        q = q.view(t_len, h, 1, d_qk)
        q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
        k = k.view(t_len, h, 3, d_qk)
        k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
        v = v.view(t_len, h, 3, d_v)
        beta = torch.sigmoid(x @ self.gdp_beta[idx]).view(t_len, h, 3, 1)
        alpha = (-self.gdp_alog[idx].exp() * F.softplus(x @ self.gdp_alpha[idx] + self.gdp_dt[idx])).exp()

        state = x.new_zeros((h, d_qk, d_v))
        wy_err = x.new_zeros(())
        inv_dqk = 1.0 / math.sqrt(float(d_qk))
        ys: list[Tensor] = []
        for t in range(t_len):
            if doc_ids is not None and t > 0:
                reset = (doc_ids[t] != doc_ids[t - 1]).view(1, 1, 1)
                state = torch.where(reset, torch.zeros_like(state), state)
            a_t = alpha[t].unsqueeze(-1).unsqueeze(-1)
            next_state = gdp_wy3_step(state, k[t], v[t], beta[t], a_t)
            if verify_wy:
                ref_state = gdp_sequential3_step(state, k[t], v[t], beta[t], a_t)
                wy_err = torch.maximum(wy_err, (next_state - ref_state).abs().amax())
            state = next_state
            ys.append((q[t] @ state).squeeze(1) * inv_dqk)

        gate = F.silu(fp8_linear(x, self.gdp_gate[idx], block_size=blk, enabled=fp8_on)).view(t_len, h, d_v)
        y_norm = rms_norm(
            (torch.stack(ys, dim=0) * gate).flatten(1),
            self.gdp_out_norm[idx],
            eps=cfg.norm_eps,
        )
        y_out = fp8_linear(y_norm, self.gdp_out[idx], block_size=blk, enabled=fp8_on)
        return y_out, wy_err

    def _run_dsa(
        self,
        x: Tensor,
        idx: int,
        *,
        doc_ids: Tensor | None = None,
        use_dyadic: bool | None = None,
        is_mtp: bool = False,
        compute_full_cert: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns ``(y_proj [T, D], head_cert_max, y_head [T, H_q, Dh])``."""
        cfg = self.cfg
        fp8_on = cfg.use_fp8_linear_qdq
        blk = cfg.quant_block_size_in
        dy_active = (self.use_dyadic_dsa if use_dyadic is None else use_dyadic) and (not is_mtp)
        topk_use = cfg.mtp_dsa_topk if is_mtp else cfg.dsa_topk

        q = fp8_linear(x, self.dsa_wq[idx], block_size=blk, enabled=fp8_on).view(-1, cfg.n_heads, cfg.head_dim)
        k, v = fp8_linear(x, self.dsa_wkv[idx], block_size=blk, enabled=fp8_on).chunk(2, dim=-1)
        if cfg.dsa_fp8_kv_cache and (not is_mtp or cfg.mtp_dsa_fp8_kv_cache):
            k = quantize_dequantize_fp8_e4m3_ue8m0(k, blk)
            v = quantize_dequantize_fp8_e4m3_ue8m0(v, blk)

        eps_sparse64: Tensor | None = None
        if (not dy_active) or compute_full_cert:
            x_ln = F.layer_norm(x, (x.size(-1),), self.dsa_x_ln_w[idx], self.dsa_x_ln_b[idx], eps=cfg.dsa_idx_norm_eps)
            iq = fp8_linear(x_ln, self.dsa_iq[idx], block_size=blk, enabled=fp8_on).view(
                -1, cfg.dsa_idx_n_heads, cfg.dsa_idx_head_dim
            )
            ik = F.layer_norm(
                x @ self.dsa_ik[idx],
                (cfg.dsa_idx_head_dim,),
                self.dsa_k_ln_w[idx],
                self.dsa_k_ln_b[idx],
                eps=cfg.dsa_idx_norm_eps,
            )
            iw = x @ self.dsa_iw[idx]
            if cfg.dsa_fp8_indexer:
                iq = quantize_dequantize_fp8_e4m3_ue8m0(iq, blk)
                ik = quantize_dequantize_fp8_e4m3_ue8m0(ik, blk)
            y_sparse, _, eps_sparse64 = dsa_sparse_attention_tiled(
                q, k, v, iq, ik, iw, topk_use, doc_ids=doc_ids
            )
        else:
            y_sparse = None

        if dy_active:
            y, eps_tot = dsa_to_dyadic_grouped_paged_mqa(
                q,
                k,
                v,
                doc_ids=doc_ids,
                window_size=cfg.dyadic_window_size,
                need_cert=compute_full_cert,
                eps_sparse_vs_dense64=eps_sparse64,
            )
            cert = eps_tot.amax()
        else:
            assert y_sparse is not None and eps_sparse64 is not None
            y = y_sparse
            cert = eps_sparse64.amax()

        y_proj = fp8_linear(y.flatten(1), self.dsa_wo[idx], block_size=blk, enabled=fp8_on)
        return y_proj, cert, y

    def _run_moe(
        self, pre: Tensor, post: Tensor, idx: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        cfg = self.cfg
        out, margin, g, top_idx = latent_shortcut_moe_forward(
            pre,
            post,
            self.moe_router[idx],
            self.moe_bias[idx],
            self.moe_down[idx],
            self.moe_up[idx],
            self.moe_lat_norm[idx],
            self.moe_w1[idx],
            self.moe_w2[idx],
            self.moe_sh1[idx],
            self.moe_sh2[idx],
            top_k=cfg.moe_num_experts_per_tok,
            routed_scale=cfg.moe_routed_scale,
            clamp_scale=cfg.squared_relu_tanh_clamp_scale,
            norm_eps=cfg.norm_eps,
            expert_cluster_map=self.moe_cluster_maps[idx],
            use_fp8_linear=cfg.use_fp8_linear_qdq,
            quant_block_size=cfg.quant_block_size_in,
        )
        return out, margin.amin(), (g.sum(dim=-1) - cfg.moe_routed_scale).abs().amax(), top_idx

    def _embed_ids(self, token_ids: Tensor) -> Tensor:
        if self.compressed_vocab is not None:
            return self.compressed_vocab.embed(token_ids)
        assert self.e_in is not None
        return self.e_in.index_select(0, token_ids)

    def forward_hidden(
        self,
        token_ids: Tensor,
        *,
        doc_ids: Tensor | None = None,
        vision_patches: Tensor | None = None,
        use_dyadic: bool | None = None,
        verify_wy: bool = False,
        run_mtp: bool = True,
        capture_calib_stats: bool = False,
        capture_trace: bool = False,
        compute_dsa_cert: bool = True,
    ) -> dict[str, Any]:
        """Run full 72-sublayer backbone (+ optional 30L vision prefix & ``doc_ids``-isolated Depth-3 MTP)."""
        cfg = self.cfg
        x = self._embed_ids(token_ids)

        if vision_patches is not None:
            v_emb = self.encode_vision(vision_patches)
            n_vis = v_emb.size(0)
            if n_vis > x.size(0):
                raise ValueError(f"Merged vision tokens ({n_vis}) exceed sequence length ({x.size(0)})")
            x = torch.cat((v_emb, x[n_vis:]), dim=0)

        rails = x.unsqueeze(1).expand(-1, cfg.wide_num_residuals, -1).clone()
        rails_init = rails.clone() if capture_trace else None
        gdp_i = dsa_i = moe_i = dense_i = 0
        max_wy_err = x.new_zeros(())
        max_dsa_cert = x.new_zeros((), dtype=torch.float64)
        min_moe_margin = torch.full((), float("inf"), device=x.device, dtype=x.dtype)
        max_moe_scale_err = x.new_zeros(())
        dense_inputs: list[Tensor] = []
        moe_importance: list[Tensor] = []
        dsa_inputs: list[Tensor] = []
        dsa_head_outs: list[Tensor] = []
        layer_outputs: list[Tensor] = []
        rail_step_round_err: list[Tensor] = []
        shortcut = x

        pat = cfg.hybrid_layer_pattern
        for l_idx, op in enumerate(pat):
            if l_idx + 1 < cfg.n_layers and pat[l_idx + 1] == "E":
                sc_w = self.shortcut_read[moe_i].view(1, cfg.wide_num_residuals, 1)
                shortcut = rms_norm((rails * sc_w).sum(dim=1), self.shortcut_norms[moe_i], eps=cfg.norm_eps)

            rd = self.rail_read[l_idx].view(1, cfg.wide_num_residuals, 1)
            wr = self.rail_write[l_idx].view(1, cfg.wide_num_residuals, 1)
            kp = self.rail_keep[l_idx].view(1, cfg.wide_num_residuals, 1)
            u = rms_norm((rails * rd).sum(dim=1), self.pre_norms[l_idx], eps=cfg.norm_eps)

            if op == "M":
                y, wy_e = self._run_gdp(u, gdp_i, doc_ids=doc_ids, verify_wy=verify_wy)
                max_wy_err = torch.maximum(max_wy_err, wy_e)
                gdp_i += 1
            elif op == "*":
                if capture_trace:
                    dsa_inputs.append(u)
                y, dsa_c, y_head = self._run_dsa(
                    u,
                    dsa_i,
                    doc_ids=doc_ids,
                    use_dyadic=use_dyadic,
                    is_mtp=False,
                    compute_full_cert=compute_dsa_cert,
                )
                if capture_trace:
                    dsa_head_outs.append(y_head)
                max_dsa_cert = torch.maximum(max_dsa_cert, dsa_c)
                dsa_i += 1
            elif op == "E":
                y, m_min, s_err, top_idx = self._run_moe(shortcut, u, moe_i)
                min_moe_margin = torch.minimum(min_moe_margin, m_min)
                max_moe_scale_err = torch.maximum(max_moe_scale_err, s_err)
                if capture_calib_stats:
                    cnt = torch.zeros((cfg.moe_num_experts,), device=x.device, dtype=torch.float32)
                    cnt.scatter_add_(
                        0,
                        top_idx.reshape(-1),
                        torch.ones((top_idx.numel(),), device=x.device, dtype=torch.float32),
                    )
                    moe_importance.append(cnt + 1e-3)
                moe_i += 1
            else:
                if capture_calib_stats:
                    dense_inputs.append(u)
                h_ff = clamped_relu_sq(
                    fp8_linear(u, self.dense_w1[dense_i], block_size=cfg.quant_block_size_in, enabled=cfg.use_fp8_linear_qdq),
                    cfg.squared_relu_tanh_clamp_scale,
                )
                y = fp8_linear(h_ff, self.dense_w2[dense_i], block_size=cfg.quant_block_size_in, enabled=cfg.use_fp8_linear_qdq)
                dense_i += 1

            if capture_trace:
                layer_outputs.append(y)
                rails_exact64 = rails.double() * kp.double() + y.double().unsqueeze(1) * wr.double()
                rails = rails * kp + y.unsqueeze(1) * wr
                rail_step_round_err.append((rails.double() - rails_exact64).norm(dim=-1).amax(dim=0))
            else:
                rails = rails * kp + y.unsqueeze(1) * wr

        h_final = rms_norm(
            (rails * self.final_read.view(1, cfg.wide_num_residuals, 1)).sum(dim=1),
            self.final_norm,
            eps=cfg.norm_eps,
        )

        # Depth-3 MTP with strict doc_ids boundary isolation!
        mtp_hiddens: list[Tensor] = []
        if run_mtp:
            draft = h_final
            t_len = token_ids.size(0)
            pos = torch.arange(t_len, device=token_ids.device)
            seg = _contiguous_segment_ids(doc_ids) if doc_ids is not None else None
            for depth_j in range(cfg.mtp_depth):
                raw_next = pos + depth_j + 1
                in_bounds = raw_next < t_len
                next_pos = raw_next.clamp_max(t_len - 1)
                same_doc = in_bounds if seg is None else (in_bounds & (seg.index_select(0, next_pos) == seg))
                next_ids = token_ids.index_select(0, next_pos)
                tok_e = torch.where(same_doc.unsqueeze(-1), self._embed_ids(next_ids), torch.zeros_like(draft))
                u_m = torch.cat(
                    (
                        rms_norm(tok_e, self.mtp_norms[0], eps=cfg.norm_eps),
                        rms_norm(draft, self.mtp_norms[1], eps=cfg.norm_eps),
                    ),
                    dim=-1,
                ) @ self.mtp_proj
                a_m, _, _ = self._run_dsa(
                    rms_norm(u_m, self.mtp_norms[2], eps=cfg.norm_eps),
                    cfg.n_dsa_layers,
                    doc_ids=doc_ids,
                    use_dyadic=False,
                    is_mtp=True,
                    compute_full_cert=False,
                )
                v_m = u_m + a_m
                e_m, _, _, _ = self._run_moe(
                    rms_norm(u_m, self.mtp_norms[3], eps=cfg.norm_eps),
                    rms_norm(v_m, self.mtp_norms[4], eps=cfg.norm_eps),
                    cfg.n_moe_layers,
                )
                draft = rms_norm(v_m + e_m, self.mtp_norms[5], eps=cfg.norm_eps)
                mtp_hiddens.append(draft)

        return {
            "h_final": h_final,
            "mtp_hiddens": mtp_hiddens,
            "max_wy_err": max_wy_err,
            "max_dsa_cert": max_dsa_cert,
            "min_moe_margin": min_moe_margin,
            "max_moe_scale_err": max_moe_scale_err,
            "dense_inputs": dense_inputs,
            "moe_importance": moe_importance,
            "rails_init": rails_init,
            "rails_final": rails if capture_trace else None,
            "layer_outputs": layer_outputs,
            "rail_step_round_err": rail_step_round_err,
            "dsa_inputs": dsa_inputs,
            "dsa_head_outs": dsa_head_outs,
        }


# ============================================================================
# SECTION 10: Fully Wired End-to-End Transpiler Driver (Default sync=False!)
# ============================================================================


@dataclass(frozen=True)
class TranspileOptionsV73:
    """Selectable end-to-end ATG transpilation configuration for NemoChonk Nano -> Chord v7.3."""

    mode: Literal["lossless", "certified_compressed"] = "lossless"
    use_dyadic_dsa: bool = False
    compress_untied_vocab: bool = False
    vocab_in_head_frac: float = 0.25
    vocab_in_rank_frac: float = 0.5
    vocab_out_head_frac: float = 0.25
    vocab_out_rank_frac: float = 0.5
    apply_tail_marginal_bias: bool = True
    compress_dense_ffn_dp_obs: bool = False
    dense_budget_frac: float = 0.75
    compress_latent_moe: bool = False
    moe_cluster_frac: float = 0.75
    vocab_chunk_size: int = 32
    token_chunk_size: int = 32


@torch.inference_mode()
def transpile_nemochonk_nano_v73(
    teacher: NemoChonkNanoReplicaV73,
    calib_token_ids: Tensor,
    eval_token_ids: Tensor,
    opts: TranspileOptionsV73,
    *,
    doc_ids_calib: Tensor | None = None,
    doc_ids_eval: Tensor | None = None,
    vision_patches: Tensor | None = None,
    sync_diagnostics: bool = False,
) -> tuple[NemoChonkNanoReplicaV73, dict[str, Any]]:
    """Zero-backprop end-to-end ATG transpiler wiring ALL 7 stages with bit-identical sync/async DP.

    Defaults to ``sync_diagnostics=False`` (100% device-native, ``0`` host syncs, passes FakeCUDA
    directly!). Pass ``sync_diagnostics=True`` at CLI/reporting boundaries to materialize compact
    Python floats & physically trim zeroed dense columns for live parameter shrinkage reporting.
    """
    cfg = teacher.cfg
    dev = teacher.rail_read.device
    assert teacher.e_in is not None and teacher.e_out is not None
    student = NemoChonkNanoReplicaV73(cfg, device=dev, dtype=teacher.e_in.dtype, seed=7303)
    student.load_state_dict(teacher.state_dict())

    is_comp = opts.mode != "lossless"
    use_dyadic = opts.use_dyadic_dsa and is_comp
    student.use_dyadic_dsa = use_dyadic

    t_calib = teacher.forward_hidden(
        calib_token_ids,
        doc_ids=doc_ids_calib,
        vision_patches=vision_patches,
        use_dyadic=False,
        verify_wy=True,
        run_mtp=False,
        capture_calib_stats=is_comp,
        compute_dsa_cert=False,
    )

    # Stage (c): Deployed Latent-Space MoE Cluster Merging
    moe_merge_err_max = torch.zeros((), device=dev, dtype=torch.float32)
    moe_tail_lb_sum = torch.zeros((), device=dev, dtype=torch.float32)
    if opts.compress_latent_moe and is_comp:
        n_clust = max(1, min(cfg.moe_num_experts, int(round(cfg.moe_num_experts * opts.moe_cluster_frac))))
        for m_idx in range(cfg.n_moe_layers):
            mw1, mw2, cmap, mcert = compress_latent_moe_experts_v73(
                student.moe_w1[m_idx],
                student.moe_w2[m_idx],
                t_calib["moe_importance"][m_idx],
                num_clusters=n_clust,
                quant_block_size=cfg.quant_block_size_in,
            )
            student.moe_w1[m_idx] = nn.Parameter(mw1, requires_grad=False)
            student.moe_w2[m_idx] = nn.Parameter(mw2, requires_grad=False)
            student.moe_cluster_maps[m_idx] = cmap
            moe_merge_err_max = torch.maximum(moe_merge_err_max, mcert["weighted_latent_merge_err"])
            moe_tail_lb_sum = moe_tail_lb_sum + mcert["fractional_capacity_tail_lower"]

    # Stage (d): Bit-Identical Sync/Async 4-Layer Bellman DP + Fail-Closed Cholesky OBS Rollback
    dense_rel_errs: list[Tensor] = []
    dense_obs_oks: list[Tensor] = []
    dp_feasible = torch.ones((1,), device=dev, dtype=torch.bool)
    dp_idx_dev = torch.zeros((cfg.n_dense_layers,), device=dev, dtype=torch.long)
    cand_widths: tuple[int, ...] = (cfg.hidden_dim,)
    if opts.compress_dense_ffn_dp_obs and is_comp:
        q_blk = cfg.quant_block_size_in
        cand_fracs = (0.5, 0.625, 0.75, 1.0)
        cand_widths = tuple(
            sorted({max(q_blk, (int(round(cfg.hidden_dim * f)) // q_blk) * q_blk) for f in cand_fracs})
        )
        n_c = len(cand_widths)
        unit_costs = torch.stack(
            [torch.full((), w // q_blk, device=dev, dtype=torch.long) for w in cand_widths]
        )
        stage_costs = unit_costs.unsqueeze(0).expand(cfg.n_dense_layers, n_c)
        stage_losses_rows: list[Tensor] = []
        cand_padded_w1: list[list[Tensor]] = []
        cand_padded_w2: list[list[Tensor]] = []
        cand_raw: list[list[tuple[Tensor, Tensor, dict[str, Tensor]]]] = []

        for d_idx in range(cfg.n_dense_layers):
            orig_w1 = student.dense_w1[d_idx]
            orig_w2 = student.dense_w2[d_idx]
            row_losses: list[Tensor] = []
            row_p1: list[Tensor] = []
            row_p2: list[Tensor] = []
            row_raw: list[tuple[Tensor, Tensor, dict[str, Tensor]]] = []
            for w_c in cand_widths:
                w1_k, w2_k, keep_idx, d_cert = compress_clamped_relu_sq_ffn_obs_v73(
                    orig_w1,
                    orig_w2,
                    t_calib["dense_inputs"][d_idx],
                    keep_width=w_c,
                    clamp_scale=cfg.squared_relu_tanh_clamp_scale,
                    use_fp8_linear=cfg.use_fp8_linear_qdq,
                    quant_block_size=q_blk,
                    eval_padded_layout=(not sync_diagnostics),
                )
                # Build exact zero-padded full-width equivalent so device-native DP selection works without sync!
                p1 = torch.zeros_like(orig_w1)
                p2 = torch.zeros_like(orig_w2)
                p1.index_copy_(1, keep_idx, w1_k)
                p2.index_copy_(0, keep_idx, w2_k)
                loss_c = torch.where(
                    d_cert["solve_ok"],
                    d_cert["residual_frob"].square(),
                    torch.full_like(d_cert["residual_frob"], 1e30),
                )
                row_losses.append(loss_c)
                row_p1.append(p1)
                row_p2.append(p2)
                row_raw.append((w1_k, w2_k, d_cert))
            stage_losses_rows.append(torch.stack(row_losses))
            cand_padded_w1.append(row_p1)
            cand_padded_w2.append(row_p2)
            cand_raw.append(row_raw)

        stage_losses = torch.stack(stage_losses_rows, dim=0)
        min_budget = cfg.n_dense_layers * (cand_widths[0] // q_blk)
        target_budget = max(min_budget, int(round(cfg.n_dense_layers * (cfg.hidden_dim // q_blk) * opts.dense_budget_frac)))
        _, dp_idx_dev, dp_feasible = solve_dense4_width_dp_v73(stage_losses, stage_costs, budget=target_budget)

        for d_idx in range(cfg.n_dense_layers):
            orig_w1 = student.dense_w1[d_idx]
            orig_w2 = student.dense_w2[d_idx]
            oh = F.one_hot(dp_idx_dev[d_idx], num_classes=n_c).to(orig_w1.dtype)  # [n_c]
            oh_b = oh.bool()
            w1_sel = (torch.stack(cand_padded_w1[d_idx], dim=0) * oh.view(n_c, 1, 1)).sum(dim=0)
            w2_sel = (torch.stack(cand_padded_w2[d_idx], dim=0) * oh.view(n_c, 1, 1)).sum(dim=0)
            ok_vec = torch.stack([r[2]["solve_ok"] for r in cand_raw[d_idx]])
            err_vec = torch.stack([r[2]["relative_err"] for r in cand_raw[d_idx]])
            ok_sel = (oh_b & ok_vec).any()
            err_sel = (err_vec * oh.float()).sum()
            dense_rel_errs.append(err_sel)
            dense_obs_oks.append(ok_sel)

            if sync_diagnostics:
                opt_k = int(dp_idx_dev[d_idx].item())
                if bool(ok_sel.item()):
                    # Physically trim zeroed columns to shrink live_param_count() (exact same output!)
                    student.dense_w1[d_idx] = nn.Parameter(cand_raw[d_idx][opt_k][0], requires_grad=False)
                    student.dense_w2[d_idx] = nn.Parameter(cand_raw[d_idx][opt_k][1], requires_grad=False)
            else:
                # 100% device-native fail-closed installation (identical output to sync mode!)
                student.dense_w1[d_idx] = nn.Parameter(torch.where(ok_sel, w1_sel, orig_w1), requires_grad=False)
                student.dense_w2[d_idx] = nn.Parameter(torch.where(ok_sel, w2_sel, orig_w2), requires_grad=False)

    # Stage (f): Decoupled Untied Vocab Compression (Net-Shrinkage Guarded) + Deployed-Precision Tail Bias
    tail_bias_accepted = torch.zeros((), device=dev, dtype=torch.bool)
    calib_kl_pre_bias = torch.zeros((), device=dev, dtype=torch.float64)
    calib_kl_post_bias = torch.zeros((), device=dev, dtype=torch.float64)
    tail_bias_d_coarse = torch.zeros((), device=dev, dtype=torch.float64)
    vocab_gauge_drop = torch.zeros((), device=dev, dtype=torch.float32)
    vocab_jacobi_off = torch.zeros((), device=dev, dtype=torch.float32)
    vocab_installed = False

    if opts.compress_untied_vocab and is_comp:
        v_size, d = cfg.vocab_size, cfg.dim
        in_counts = torch.full((v_size,), 1e-3, device=dev, dtype=torch.float32)
        in_counts.scatter_add_(
            0,
            calib_token_ids.reshape(-1),
            torch.ones((calib_token_ids.numel(),), device=dev, dtype=torch.float32),
        )
        calib_kl_base = streamed_kl_and_bounds_v73(
            t_calib["h_final"],
            t_calib["h_final"],
            teacher.e_out,
            teacher.e_out,
            vocab_chunk_size=opts.vocab_chunk_size,
            token_chunk_size=opts.token_chunk_size,
        )
        p_out_marg = (calib_kl_base["log_p_sum"] - calib_kl_base["log_p_sum"].logsumexp(dim=0)).exp().float()
        in_vh = max(0, min(v_size - 1, int(round(v_size * opts.vocab_in_head_frac))))
        in_r = max(1, min(d, int(round(d * opts.vocab_in_rank_frac))))
        out_vh = max(0, min(v_size - 1, int(round(v_size * opts.vocab_out_head_frac))))
        out_r = max(1, min(d, int(round(d * opts.vocab_out_rank_frac))))

        v_mod, v_diag = compile_decoupled_untied_vocab_v73(
            teacher.e_in,
            teacher.e_out,
            in_counts,
            p_out_marg,
            in_v_head=in_vh,
            in_rank=in_r,
            out_v_head=out_vh,
            out_rank=out_r,
            apply_output_gauge_center=True,
        )
        # B9 shrinkage guard: only deploy compressed vocab when it strictly shrinks dense 2*V*D!
        if v_mod.vocab_param_count() < 2 * v_size * d:
            student.install_compressed_vocab(v_mod)
            vocab_installed = True
            vocab_gauge_drop = v_diag["out_gauge_energy_drop"]
            vocab_jacobi_off = v_diag["jacobi_offdiag_max"]

            if opts.apply_tail_marginal_bias:
                s_calib = student.forward_hidden(
                    calib_token_ids,
                    doc_ids=doc_ids_calib,
                    vision_patches=vision_patches,
                    run_mtp=False,
                    compute_dsa_cert=False,
                )
                pre_bias = streamed_kl_and_bounds_v73(
                    t_calib["h_final"],
                    s_calib["h_final"],
                    teacher.e_out,
                    v_mod,
                    vocab_chunk_size=opts.vocab_chunk_size,
                    token_chunk_size=opts.token_chunk_size,
                )
                b_tail, d_coarse = compute_tail_marginal_bias_v73(
                    pre_bias["log_p_sum"], pre_bias["log_q_sum"], v_mod.out_is_head
                )
                v_mod.out_tail_bias.copy_(b_tail.to(v_mod.out_tail_bias.dtype))
                post_bias = streamed_kl_and_bounds_v73(
                    t_calib["h_final"],
                    s_calib["h_final"],
                    teacher.e_out,
                    v_mod,
                    vocab_chunk_size=opts.vocab_chunk_size,
                    token_chunk_size=opts.token_chunk_size,
                )
                kl_pre = pre_bias["kl_forward"].mean()
                kl_post = post_bias["kl_forward"].mean()
                keep_bias = (kl_post <= kl_pre) & b_tail.isfinite().all() & kl_post.isfinite()
                v_mod.out_tail_bias.copy_(
                    torch.where(keep_bias, b_tail.to(v_mod.out_tail_bias.dtype), torch.zeros_like(v_mod.out_tail_bias))
                )
                tail_bias_accepted = keep_bias
                calib_kl_pre_bias = kl_pre
                calib_kl_post_bias = torch.where(keep_bias, kl_post, kl_pre)
                tail_bias_d_coarse = d_coarse

    # Evaluate Teacher vs Deployed Student with full rail & shared-input DSA traces!
    t_eval = teacher.forward_hidden(
        eval_token_ids,
        doc_ids=doc_ids_eval,
        vision_patches=vision_patches,
        use_dyadic=False,
        verify_wy=False,
        run_mtp=True,
        capture_trace=True,
        compute_dsa_cert=False,
    )
    s_eval = student.forward_hidden(
        eval_token_ids,
        doc_ids=doc_ids_eval,
        vision_patches=vision_patches,
        verify_wy=False,
        run_mtp=True,
        capture_trace=True,
        compute_dsa_cert=False,
    )

    # Stage (b) Shared-Input DSA Certificate vs Cross-Input Actual Diff (Lean `dsa_dyadic_mqa_cert`!)
    dsa_shared_cert_max = torch.zeros((), device=dev, dtype=torch.float64)
    dsa_shared_actual_max = torch.zeros((), device=dev, dtype=torch.float64)
    dsa_cross_actual_max = torch.zeros((), device=dev, dtype=torch.float64)
    for dsa_idx in range(cfg.n_dsa_layers):
        u_t = t_eval["dsa_inputs"][dsa_idx]
        _, _, y_t_head = teacher._run_dsa(
            u_t, dsa_idx, doc_ids=doc_ids_eval, use_dyadic=False, is_mtp=False, compute_full_cert=False
        )
        _, shared_cert, y_s_shared = student._run_dsa(
            u_t, dsa_idx, doc_ids=doc_ids_eval, is_mtp=False, compute_full_cert=True
        )
        shared_err = (y_t_head.double() - y_s_shared.double()).norm(dim=-1).amax()
        cross_err = (t_eval["dsa_head_outs"][dsa_idx].double() - s_eval["dsa_head_outs"][dsa_idx].double()).norm(dim=-1).amax()
        dsa_shared_cert_max = torch.maximum(dsa_shared_cert_max, shared_cert.double())
        dsa_shared_actual_max = torch.maximum(dsa_shared_actual_max, shared_err)
        dsa_cross_actual_max = torch.maximum(dsa_cross_actual_max, cross_err)
    dsa_shared_bridge_valid = (
        dsa_shared_cert_max.isfinite()
        & dsa_shared_actual_max.isfinite()
        & (dsa_shared_actual_max <= dsa_shared_cert_max * (1.0 + 1e-12))
    )

    # Stage (e) Real 72-Sublayer 3-Rail Majorant including exact per-step deployed arithmetic rounding!
    assert t_eval["rails_init"] is not None and s_eval["rails_init"] is not None
    assert t_eval["rails_final"] is not None and s_eval["rails_final"] is not None
    init_rail_err = (s_eval["rails_init"].double() - t_eval["rails_init"].double()).norm(dim=-1).amax(dim=0)
    actual_final_rail_err = (s_eval["rails_final"].double() - t_eval["rails_final"].double()).norm(dim=-1).amax(dim=0)
    a_rails = torch.diag_embed(student.rail_keep.double().abs())
    step_injs: list[Tensor] = []
    for l_idx in range(cfg.n_layers):
        dy_l = (s_eval["layer_outputs"][l_idx].double() - t_eval["layer_outputs"][l_idx].double()).norm(dim=-1).amax()
        rnd_l = s_eval["rail_step_round_err"][l_idx] + t_eval["rail_step_round_err"][l_idx]
        step_injs.append(student.rail_write[l_idx].double().abs() * dy_l + rnd_l)
    b_rails = torch.stack(step_injs, dim=0)
    rail_e72 = compute_wide3_rail_budget_v73(a_rails, b_rails, init_rail_err)
    wide3_majorant_holds = (
        rail_e72.isfinite().all()
        & actual_final_rail_err.isfinite().all()
        & (actual_final_rail_err <= rail_e72 * (1.0 + 1e-12) + 1e-15).all()
    )

    # Stage (f) Streamed Zero-Cancellation KL + Fail-Closed Tight Sandwich
    s_head = student.get_lm_head()
    ev = streamed_kl_and_bounds_v73(
        t_eval["h_final"],
        s_eval["h_final"],
        teacher.e_out,
        s_head,
        vocab_chunk_size=opts.vocab_chunk_size,
        token_chunk_size=opts.token_chunk_size,
    )
    sandwich_ok = ev["sandwich_holds"]

    # Stage (g) MTP: Student Drafter vs Teacher Verifier Target Step-1 strictly masked by doc_ids!
    t_eval_len = eval_token_ids.size(0)
    if t_eval_len > 1:
        ev_verifier_s1 = streamed_kl_and_bounds_v73(
            t_eval["h_final"][1:],
            s_eval["mtp_hiddens"][0][:-1],
            teacher.e_out,
            s_head,
            vocab_chunk_size=opts.vocab_chunk_size,
            token_chunk_size=opts.token_chunk_size,
        )
        if doc_ids_eval is not None:
            seg_ev = _contiguous_segment_ids(doc_ids_eval)
            valid_pair = seg_ev[1:] == seg_ev[:-1]
        else:
            valid_pair = torch.ones((t_eval_len - 1,), device=dev, dtype=torch.bool)
        mtp_valid_transitions = valid_pair.long().sum()
        denom_v = mtp_valid_transitions.double().clamp_min(1.0)
        acc_vec = (1.0 - ev_verifier_s1["tv"]).clamp(0.0, 1.0)
        lb_vec = (1.0 - torch.sqrt((0.5 * ev_verifier_s1["kl_forward"]).clamp_min(0.0))).clamp(0.0, 1.0)
        mtp_vs_verifier_accept = torch.where(valid_pair, acc_vec, torch.zeros_like(acc_vec)).sum() / denom_v
        mtp_vs_verifier_pinsker_lb = torch.where(valid_pair, lb_vec, torch.zeros_like(lb_vec)).sum() / denom_v
    else:
        mtp_valid_transitions = torch.zeros((), device=dev, dtype=torch.long)
        mtp_vs_verifier_accept = torch.zeros((), device=dev, dtype=torch.float64)
        mtp_vs_verifier_pinsker_lb = torch.zeros((), device=dev, dtype=torch.float64)

    mtp_tv_cols: list[Tensor] = []
    mtp_kl_cols: list[Tensor] = []
    for j in range(cfg.mtp_depth):
        ev_j = streamed_kl_and_bounds_v73(
            t_eval["mtp_hiddens"][j],
            s_eval["mtp_hiddens"][j],
            teacher.e_out,
            s_head,
            vocab_chunk_size=opts.vocab_chunk_size,
            token_chunk_size=opts.token_chunk_size,
        )
        mtp_tv_cols.append(ev_j["tv"])
        mtp_kl_cols.append(ev_j["kl_forward"])
    mtp_parity = mtp_acceptance_certificate_v73(
        torch.stack(mtp_tv_cols, dim=1), torch.stack(mtp_kl_cols, dim=1)
    )

    if not sync_diagnostics:
        return student, {
            "eval_kl_forward_mean": ev["kl_forward"].mean(),
            "eval_sandwich_holds": sandwich_ok,
            "dsa_shared_bridge_valid": dsa_shared_bridge_valid,
            "wide3_majorant_holds": wide3_majorant_holds,
            "dp_idx_dev": dp_idx_dev,
            "mtp_vs_verifier_accept": mtp_vs_verifier_accept,
            "rail_e72": rail_e72,
        }

    chosen_widths_out = (
        [cand_widths[int(k)] for k in dp_idx_dev.tolist()]
        if (opts.compress_dense_ffn_dp_obs and is_comp)
        else [cfg.hidden_dim] * cfg.n_dense_layers
    )
    report: dict[str, Any] = {
        "mode": opts.mode,
        "deployed_use_dyadic_dsa": bool(student.use_dyadic_dsa),
        "teacher_live_params": teacher.live_param_count(),
        "student_live_params": student.live_param_count(),
        "live_params_removed": teacher.live_param_count() - student.live_param_count(),
        "gdp_wy3_max_abs_err": float(t_calib["max_wy_err"].item()),
        "moe_min_router_margin": float(t_calib["min_moe_margin"].item()),
        "moe_max_routed_scale_err": float(t_calib["max_moe_scale_err"].item()),
        "moe_latent_merge_err_max": float(moe_merge_err_max.item()),
        "moe_fractional_tail_lower_sum": float(moe_tail_lb_sum.item()),
        "dense_dp_feasible": bool(dp_feasible.all().item()),
        "dense_dp_chosen_widths": chosen_widths_out,
        "dense_obs_relative_errs": [float(x.item()) for x in dense_rel_errs],
        "dense_obs_all_ok": all(bool(x.item()) for x in dense_obs_oks),
        "dsa_shared_input_cert_max": float(dsa_shared_cert_max.item()),
        "dsa_shared_input_actual_max": float(dsa_shared_actual_max.item()),
        "dsa_shared_bridge_valid": bool(dsa_shared_bridge_valid.item()),
        "dsa_cross_input_actual_max": float(dsa_cross_actual_max.item()),
        "wide3_rail_e72": [float(x) for x in rail_e72.tolist()],
        "wide3_actual_final_rail_err": [float(x) for x in actual_final_rail_err.tolist()],
        "wide3_majorant_holds": bool(wide3_majorant_holds.item()),
        "eval_kl_forward_mean": float(ev["kl_forward"].mean().item()),
        "eval_kl_reverse_mean": float(ev["kl_reverse"].mean().item()),
        "eval_tv_mean": float(ev["tv"].mean().item()),
        "eval_oscillation_R_max": float(ev["oscillation_R"].amax().item()),
        "eval_kl_lower_fisher_mean": float(ev["kl_lower_fisher"].mean().item()),
        "eval_kl_upper_tight_mean": float(ev["kl_upper_tight"].mean().item()),
        "eval_kl_reverse_upper_hoeffding_mean": float(ev["kl_reverse_upper_hoeffding"].mean().item()),
        "eval_sandwich_holds": bool(sandwich_ok.item()),
        "mtp_verifier_valid_transitions": int(mtp_valid_transitions.item()),
        "mtp_student_draft_vs_teacher_verifier_step1_accept": (
            float(mtp_vs_verifier_accept.item()) if int(mtp_valid_transitions.item()) > 0 else None
        ),
        "mtp_student_draft_vs_teacher_verifier_step1_pinsker_lb": (
            float(mtp_vs_verifier_pinsker_lb.item()) if int(mtp_valid_transitions.item()) > 0 else None
        ),
        "mtp_drafter_parity_fixed_prefix_draft": float(mtp_parity["expected_accepted_draft_tokens"].item()),
        "mtp_drafter_parity_fixed_prefix_pinsker_lb": float(mtp_parity["expected_accepted_draft_tokens_lower"].item()),
        "mtp_pointwise_lower_holds": bool(mtp_parity["pointwise_lower_holds"].item()),
    }
    if vocab_installed and student.compressed_vocab is not None:
        report["vocab_orig_params"] = 2 * cfg.vocab_size * cfg.dim
        report["vocab_compressed_params"] = student.compressed_vocab.vocab_param_count()
        report["vocab_out_gauge_energy_drop"] = float(vocab_gauge_drop.item())
        report["vocab_jacobi_offdiag_max"] = float(vocab_jacobi_off.item())
        if opts.apply_tail_marginal_bias:
            report["calib_kl_pre_tail_bias"] = float(calib_kl_pre_bias.item())
            report["calib_kl_post_tail_bias"] = float(calib_kl_post_bias.item())
            report["tail_bias_d_coarse_cert"] = float(tail_bias_d_coarse.item())
            report["tail_bias_realized_kl_drop"] = float((calib_kl_pre_bias - calib_kl_post_bias).item())
            report["tail_bias_accepted"] = bool(tail_bias_accepted.item())
    return student, report


# ============================================================================
# SECTION 11: Hardened #666 GPU Purity Audit (incl. QR & Default Driver), CLI
# ============================================================================


def _run_fake_cuda_purity_audit() -> dict[str, Any]:
    """Verify #666 GPU purity on simulated CUDA via ``FakeTensorMode(allow_non_fake_inputs=False)``."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    forbidden = {
        "aten::_local_scalar_dense",
        "aten::item",
        "aten::nonzero",
        "aten::equal",
        "aten::masked_select",
        "aten::bincount",
        "aten::linalg_eigh",
        "aten::_linalg_eigh",
        "aten::linalg_svd",
        "aten::_linalg_svd",
        "aten::linalg_qr",
        "aten::_linalg_qr",
        "aten::geqrf",
    }

    def _collect_devs(obj: Any, out: set[tuple[str, int | None]]) -> None:
        if isinstance(obj, Tensor):
            out.add((obj.device.type, obj.device.index))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_devs(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_devs(x, out)

    def _collect_sizes(obj: Any, out: list[int]) -> None:
        if isinstance(obj, Tensor):
            out.append(int(obj.numel()))
            try:
                out.append(int(obj.untyped_storage().size() // max(1, obj.element_size())))
            except Exception:
                pass
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_sizes(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_sizes(x, out)

    def _has_bool_tensor(obj: Any) -> bool:
        if isinstance(obj, Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (list, tuple)):
            return any(_has_bool_tensor(x) for x in obj)
        return False

    class _PuritySpy(TorchDispatchMode):
        def __init__(
            self,
            *,
            expect_device_type: str | None = None,
            max_alloc_numel: int | None = None,
            trap_host_methods: bool = True,
        ) -> None:
            super().__init__()
            self.expect_device_type = expect_device_type
            self.max_alloc_numel = max_alloc_numel
            self.trap_host_methods = trap_host_methods
            self.hits: list[str] = []
            self.bool_idx: list[str] = []
            self.transfers: list[str] = []
            self.cpu_factories: list[str] = []
            self.oversize_allocs: list[str] = []
            self.host_methods: list[str] = []
            self._orig: dict[str, Any] = {}

        def __enter__(self) -> _PuritySpy:
            super().__enter__()
            if self.trap_host_methods:
                for mname in ("tolist", "cpu", "numpy"):
                    orig = getattr(Tensor, mname)
                    self._orig[mname] = orig

                    def _wrap(
                        t_self: Tensor, *a: Any, _mn: str = mname, _orig: Any = orig, **kw: Any
                    ) -> Any:
                        self.host_methods.append(_mn)
                        return _orig(t_self, *a, **kw)

                    setattr(Tensor, mname, _wrap)
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            for mname, orig in self._orig.items():
                setattr(Tensor, mname, orig)
            self._orig.clear()
            super().__exit__(exc_type, exc_val, exc_tb)

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            kwargs = {} if kwargs is None else kwargs
            sname = func._schema.name if hasattr(func, "_schema") else str(func)
            if sname in forbidden:
                self.hits.append(sname)
            if sname == "aten::index" and _has_bool_tensor(args[1:]):
                self.bool_idx.append(sname)
            in_d: set[tuple[str, int | None]] = set()
            _collect_devs(args, in_d)
            _collect_devs(kwargs, in_d)
            if len(in_d) > 1 or (
                sname in ("aten::copy_", "aten::_foreach_copy_") and len(in_d) > 1
            ):
                self.transfers.append(f"{sname}:in={sorted(in_d)}")
            if self.expect_device_type is not None and in_d:
                if any(dt != self.expect_device_type for dt, _ in in_d):
                    self.cpu_factories.append(f"{sname}:in={sorted(in_d)}")
            out = func(*args, **kwargs)
            out_d: set[tuple[str, int | None]] = set()
            _collect_devs(out, out_d)
            if in_d and out_d and not out_d.issubset(in_d):
                self.transfers.append(f"{sname}:{sorted(in_d)}->{sorted(out_d)}")
            if self.expect_device_type is not None and out_d:
                if any(dt != self.expect_device_type for dt, _ in out_d):
                    self.cpu_factories.append(f"{sname}:out={sorted(out_d)}")
            if self.max_alloc_numel is not None:
                nums: list[int] = []
                _collect_sizes(out, nums)
                for n_el in nums:
                    if n_el >= self.max_alloc_numel:
                        self.oversize_allocs.append(f"{sname}:numel={n_el}>={self.max_alloc_numel}")
            return out

    # Working positive controls for EVERY trap (including QR!)
    with _PuritySpy() as sp_pos:
        t_c = torch.tensor([1.0, 2.0])
        _ = t_c[0].item()
        _ = torch.nonzero(torch.tensor([1, 0, 1]))
        _ = torch.equal(t_c, t_c)
        _ = torch.masked_select(t_c, torch.tensor([True, False]))
        _ = torch.bincount(torch.tensor([0, 1, 1]))
        _ = torch.linalg.qr(torch.eye(2))
        _ = t_c.tolist()
        _ = t_c.cpu()
        _ = t_c.numpy()
    assert bool({"aten::_local_scalar_dense", "aten::item"} & set(sp_pos.hits))
    assert bool({"aten::linalg_qr", "aten::_linalg_qr", "aten::geqrf"} & set(sp_pos.hits))
    assert {"aten::nonzero", "aten::equal", "aten::masked_select", "aten::bincount"}.issubset(set(sp_pos.hits))
    assert {"tolist", "cpu", "numpy"}.issubset(set(sp_pos.host_methods))

    with FakeTensorMode(allow_non_fake_inputs=False):
        xf_p = torch.empty((4,), device="cuda", dtype=torch.float32)
        xc_p = torch.empty((4,), device="cpu", dtype=torch.float32)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=100) as sp_pos2:
            _ = xf_p.cpu().to("cuda:0")
            xf_p.copy_(xc_p)
            torch._foreach_copy_([xf_p], [xc_p])
            _ = torch.zeros((4,), device="cpu")
            _ = torch.empty((10, 10), device="cuda")
    assert len(sp_pos2.transfers) >= 3 and len(sp_pos2.cpu_factories) >= 2 and len(sp_pos2.oversize_allocs) >= 1

    with FakeTensorMode(allow_non_fake_inputs=False):
        fk = torch.device("cuda")
        m_tok, v_sz, d_m = 64, 256, 32
        mv_cap = m_tok * v_sz  # 16,384

        # 1. Default transpile_nemochonk_nano_v73 (sync_diagnostics defaults to False!)
        cfg_fk = NemoChonkNanoConfig.scaled_replica(dim=32, vocab_size=64, dyadic_window_size=4, use_fp8_linear_qdq=True)
        fk_teacher = NemoChonkNanoReplicaV73(cfg_fk, device=fk, seed=7303)
        fk_ids = torch.zeros((6,), device=fk, dtype=torch.long)
        fk_docs = torch.zeros((6,), device=fk, dtype=torch.long)
        with _PuritySpy(expect_device_type="cuda") as sp_driver:
            _, _ = transpile_nemochonk_nano_v73(
                fk_teacher,
                fk_ids,
                fk_ids,
                TranspileOptionsV73(
                    mode="certified_compressed",
                    use_dyadic_dsa=True,
                    compress_untied_vocab=True,
                    apply_tail_marginal_bias=True,
                    compress_dense_ffn_dp_obs=True,
                    compress_latent_moe=True,
                    vocab_chunk_size=16,
                    token_chunk_size=6,
                ),
                doc_ids_calib=fk_docs,
                doc_ids_eval=fk_docs,
            )

        # 2. Tiled Vision self-attention at N=256 (H*N*N = 4*256*256 = 262,144 strictly forbidden!)
        vis_quad_cap = 4 * 256 * 256
        vq = torch.empty((4, 256, 8), device=fk)
        vk = torch.empty((4, 256, 8), device=fk)
        vv = torch.empty((4, 256, 8), device=fk)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=vis_quad_cap) as sp_vis:
            _ = _tiled_vision_self_attention(vq, vk, vv, 1.0 / math.sqrt(8.0), q_tile=32, k_tile=64)

        # 3. Memory-bounded MoE at REAL 95B dims (d_lat=768, f_e=4096, top_k=10, T=8 -> < 20M vs 251M!)
        e_real_cap = 20_000_000
        h_r = torch.empty((8, 64), device=fk)
        wr_r = torch.empty((64, 16), device=fk)
        br_r = torch.empty((1, 16), device=fk)
        wd_r = torch.empty((64, 768), device=fk)
        wu_r = torch.empty((768, 64), device=fk)
        ln_r = torch.empty((768,), device=fk)
        ew1_r = torch.empty((16, 768, 4096), device=fk)
        ew2_r = torch.empty((16, 4096, 768), device=fk)
        sh1_r = torch.empty((64, 128), device=fk)
        sh2_r = torch.empty((128, 64), device=fk)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=e_real_cap) as sp_moe:
            _ = latent_shortcut_moe_forward(
                h_r, h_r, wr_r, br_r, wd_r, wu_r, ln_r, ew1_r, ew2_r, sh1_r, sh2_r, top_k=10
            )

        # 4. Vocab compile + embed + streamed KL + tail bias strictly < M * V = 16,384!
        e_in = torch.empty((v_sz, d_m), device=fk)
        e_out = torch.empty((v_sz, d_m), device=fk)
        f_in = torch.ones((v_sz,), device=fk)
        p_out = torch.ones((v_sz,), device=fk)
        h_eval = torch.empty((m_tok, d_m), device=fk)
        tok_ids = torch.zeros((m_tok,), device=fk, dtype=torch.long)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=mv_cap) as sp_vocab:
            v_mod, _ = compile_decoupled_untied_vocab_v73(
                e_in, e_out, f_in, p_out, in_v_head=32, in_rank=8, out_v_head=32, out_rank=8, jacobi_sweeps=2
            )
            _ = v_mod.embed(tok_ids)
            ev = streamed_kl_and_bounds_v73(
                h_eval, h_eval, e_out, v_mod, vocab_chunk_size=32, token_chunk_size=16
            )
            _ = compute_tail_marginal_bias_v73(ev["log_p_sum"], ev["log_q_sum"], v_mod.out_is_head)

    for label, spy in (
        ("driver_default_72L", sp_driver),
        ("vision_tiled", sp_vis),
        ("moe_95b_dims", sp_moe),
        ("vocab_streamed", sp_vocab),
    ):
        assert not spy.hits, f"[{label}] Forbidden ops: {spy.hits}"
        assert not spy.bool_idx, f"[{label}] Bool-mask indexing: {spy.bool_idx}"
        assert not spy.transfers, f"[{label}] Cross-device transfers: {spy.transfers}"
        assert not spy.cpu_factories, f"[{label}] CPU ops on CUDA FakeTensor: {spy.cpu_factories}"
        assert not spy.host_methods, f"[{label}] Host methods: {spy.host_methods}"
        assert not spy.oversize_allocs, f"[{label}] Oversize allocs: {spy.oversize_allocs}"

    return {
        "fake_cuda_purity_passed": True,
        "default_driver_72L_pure": True,
        "vision_tiled_zero_quad": True,
        "moe_95b_dims_peak_strictly_lt_20M": True,
        "vocab_strictly_lt_MV": mv_cap,
        "qr_and_all_positive_controls_passed": True,
    }


def _build_extra_deps(params_json_path: Path | None) -> list[Path]:
    deps: list[Path] = [_THIS_FILE]
    if _LEAN_COMPANION_FILE.is_file():
        deps.append(_LEAN_COMPANION_FILE)
    if params_json_path is not None and params_json_path.is_file():
        deps.append(params_json_path)
    return deps


@torch.inference_mode()
def run_self_test(params_json_path: Path | None = None, device: str = "cpu") -> dict[str, Any]:
    """Comprehensive verification covering all 7 stages, Round 1 & Round 2 adversarial regressions, & #666 purity."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    report: dict[str, Any] = {}

    # 1. Exact 95B params.json ledger + strict malformed-config rejection (B6 incl. all Round 2 cases!)
    cfg_95b = (
        NemoChonkNanoConfig.from_params_json(params_json_path)
        if params_json_path is not None
        else NemoChonkNanoConfig()
    )
    ledger = compute_parameter_ledger_v73(cfg_95b)
    assert (ledger.n_layers, ledger.n_gdp, ledger.n_dsa, ledger.n_moe, ledger.n_dense) == (72, 32, 8, 28, 4)
    assert ledger.dsa_indices == CANONICAL_DSA_INDICES
    assert ledger.main_text_total_params == 95_192_439_007
    assert ledger.main_text_active_params == 6_759_733_471
    assert ledger.moe_routed_total_params == 90_194_313_216
    assert ledger.mtp_total_params == 3_300_300_288 and ledger.mtp_active_params == 141_989_376
    assert ledger.vision_total_params == 1_669_615_616
    assert ledger.grand_total_params == 100_162_354_911
    assert ledger.quantized_storage_bytes == 54_687_837_630
    assert ledger.quantized_storage_bytes_fp32_unemb == 56_298_450_366
    assert ledger.fp8_kv_payload_bytes_per_tok == 4_096 and ledger.fp8_kv_and_indexer_bytes_per_tok == 5_280
    assert ledger.kv_cache_bytes_at_1m == 5_536_481_280
    assert ledger.gdp_recurrent_state_fp32_bytes == 25_165_824 and ledger.gdp_conv_state_fp32_bytes == 6_488_064

    for bad_kw in (
        {"n_layers": 72.9},
        {"head_dim": -7},
        {"dsa_topk": 0},
        {"norm_eps": float("nan")},
        {"wide_num_residuals": 2},
        {"mtp_depth": 0},
        {"tied_embeddings": True},
        {"n_kv_heads": 2},
        {"gdp_n_v_heads": 12},
        {"mtp_n_layers": 2},
        {"moe_num_shared_experts": 2},
        {"mtp_dsa_topk": 0},
        {"quant_format_weight": "int4"},
        {"moe_experts_fake_quant": "noop"},
    ):
        try:
            NemoChonkNanoConfig(**bad_kw)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for {bad_kw}")
        except ValueError:
            pass
    try:
        NemoChonkNanoConfig.from_params_json(Path("/nonexistent/nemochonk_missing.json"))
        raise AssertionError("Expected FileNotFoundError for missing params.json")
    except FileNotFoundError:
        pass
    report["1_exact_95b_ledger_and_strict_config"] = asdict(ledger)

    # 2. B1 ALL 7 Adversarial KL Sandwich Probes (ZERO absolute tolerance masking!)
    dbl_max = float(torch.finfo(torch.float64).max)
    adv_cases = [
        ("cancel_upper", torch.tensor([[0.0, -40.0, -40.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, 0.0, -80.0]], device=dev, dtype=torch.float64)),
        ("cancel_lower", torch.tensor([[8.0, 8.0, -32.0]], device=dev, dtype=torch.float64), torch.tensor([[8.0, 8.0, -33.0]], device=dev, dtype=torch.float64)),
        ("huge_R_nan", torch.tensor([[0.0, -40.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, -1000.0]], device=dev, dtype=torch.float64)),
        ("p_underflow_q_pos", torch.tensor([[0.0, -800.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, -200.0]], device=dev, dtype=torch.float64)),
        ("shift_1e16", torch.tensor([[0.0, 1.0]], device=dev, dtype=torch.float64), torch.tensor([[1e16, 1e16]], device=dev, dtype=torch.float64)),
        ("shift_2pow60", torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[float(2**60), float(2**60)]], device=dev, dtype=torch.float64)),
        ("dbl_max_ident", torch.tensor([[dbl_max, -dbl_max]], device=dev, dtype=torch.float64), torch.tensor([[dbl_max, -dbl_max]], device=dev, dtype=torch.float64)),
        ("tiny_1e18", torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, 1e-18]], device=dev, dtype=torch.float64)),
        ("tiny_1e16", torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[0.0, 1e-16]], device=dev, dtype=torch.float64)),
        ("paired_1_1e18", torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[1.0, 1e-18]], device=dev, dtype=torch.float64)),
        ("paired_2_1e16", torch.tensor([[2.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[2.0, 1e-16]], device=dev, dtype=torch.float64)),
        ("paired_1_1e12", torch.tensor([[1.0, 0.0]], device=dev, dtype=torch.float64), torch.tensor([[1.0, 1e-12]], device=dev, dtype=torch.float64)),
    ]
    adv_out: dict[str, Any] = {}
    for name, zt, zs in adv_cases:
        res_k = streamed_kl_and_bounds_from_logits_v73(zt, zs, vocab_chunk_size=1)
        kl_v = float(res_k["kl_forward"].item())
        lb_v = float(res_k["kl_lower_fisher"].item())
        ub_v = float(res_k["kl_upper_tight"].item())
        assert bool(res_k["sandwich_holds"].item()), f"{name}: sandwich failed lb={lb_v}, kl={kl_v}, ub={ub_v}"
        adv_out[name] = {"lb": lb_v, "kl": kl_v, "ub": ub_v}
    assert abs(adv_out["shift_1e16"]["kl"] - 0.11094407167172735) < 1e-12
    assert adv_out["shift_2pow60"]["kl"] == 0.0 and adv_out["dbl_max_ident"]["kl"] == 0.0
    assert abs(adv_out["tiny_1e18"]["kl"] - 1.25e-37) < 1e-40
    assert abs(adv_out["tiny_1e16"]["kl"] - 1.25e-33) < 1e-36
    assert adv_out["paired_1_1e18"]["kl"] > 9e-38 and adv_out["paired_1_1e18"]["ub"] >= adv_out["paired_1_1e18"]["kl"]
    assert adv_out["paired_2_1e16"]["kl"] > 5e-34 and adv_out["paired_2_1e16"]["ub"] >= adv_out["paired_2_1e16"]["kl"]
    assert adv_out["paired_1_1e12"]["kl"] > 9e-26 and adv_out["paired_1_1e12"]["ub"] >= adv_out["paired_1_1e12"]["kl"]
    # Nonfinite overflow MUST fail closed (sandwich_holds == False)!
    res_inf = streamed_kl_and_bounds_from_logits_v73(
        torch.tensor([[0.0, 0.0]], device=dev, dtype=torch.float64),
        torch.tensor([[dbl_max, -dbl_max]], device=dev, dtype=torch.float64),
        vocab_chunk_size=1,
    )
    assert not bool(res_inf["sandwich_holds"].item())
    report["2_b1_adversarial_kl_sandwich_10_cases"] = adv_out

    # 3. B2: 4-Dtype (BF16/FP16/FP32/FP64) 2-token all-selected + omitted-needle DSA cert soundness!
    dsa_4dt: dict[str, Any] = {}
    g_dsa = torch.Generator(device=dev).manual_seed(42)
    q2_b = torch.randn((2, 4, 8), generator=g_dsa, device=dev)
    k2_b = torch.randn((2, 8), generator=g_dsa, device=dev)
    v2_b = torch.randn((2, 8), generator=g_dsa, device=dev)
    iq2_b = torch.randn((2, 4, 8), generator=g_dsa, device=dev)
    ik2_b = torch.randn((2, 8), generator=g_dsa, device=dev)
    iw2_b = torch.randn((2, 4), generator=g_dsa, device=dev)
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32), ("fp64", torch.float64)):
        y_sp, _, eps_sp64 = dsa_sparse_attention_tiled(
            q2_b.to(dt), k2_b.to(dt), v2_b.to(dt), iq2_b.to(dt), ik2_b.to(dt), iw2_b.to(dt), topk=2
        )
        y_dy, eps_tot = dsa_to_dyadic_grouped_paged_mqa(
            q2_b.to(dt), k2_b.to(dt), v2_b.to(dt), window_size=8, need_cert=True, eps_sparse_vs_dense64=eps_sp64
        )
        actual = (y_sp.double() - y_dy.double()).norm(dim=-1)
        assert bool((actual <= eps_tot).all().item()), f"DSA 4dt {dt_name}: actual={actual.amax().item()} > cert={eps_tot.amax().item()}"
        dsa_4dt[dt_name] = {"actual": float(actual.amax().item()), "cert": float(eps_tot.amax().item())}

    # Omitted-needle exact unselected mass test (including tiny 4.25e-18 omitted mass!)
    q_om = torch.zeros((3, 1, 8), device=dev, dtype=torch.float64)
    k_om = torch.zeros((3, 8), device=dev, dtype=torch.float64)
    q_om[2, 0, 0] = 1.0
    k_om[0, 0] = -40.0 * math.sqrt(8.0)  # exp(-40) = 4.25e-18 unselected weight!
    v_om = torch.ones((3, 8), device=dev, dtype=torch.float64)
    iq_om = torch.ones((3, 4, 8), device=dev, dtype=torch.float64)
    ik_om = torch.tensor([[0.0] * 8, [1.0] * 8, [2.0] * 8], device=dev, dtype=torch.float64)
    iw_om = torch.ones((3, 4), device=dev, dtype=torch.float64)
    _, omit_tiny, _ = dsa_sparse_attention_tiled(q_om, k_om, v_om, iq_om, ik_om, iw_om, topk=2)
    assert 1e-18 < float(omit_tiny[2, 0].item()) < 1e-16, f"Expected ~2.12e-18 omitted mass, got {omit_tiny[2, 0].item()}"

    # 4 equal 1e16 attention logits, top-3, +1 token omitted -> exact omit == 0.25 & bound >= 0.5!
    q_eq16 = torch.zeros((4, 1, 8), device=dev, dtype=torch.float64)
    k_eq16 = torch.zeros((4, 8), device=dev, dtype=torch.float64)
    q_eq16[3, 0, 0] = 1e8 * math.sqrt(8.0)
    k_eq16[:, 0] = 1e8
    v_eq16 = torch.zeros((4, 8), device=dev, dtype=torch.float64)
    v_eq16[:, 0] = torch.tensor([1.0, -1.0, -1.0, -1.0], device=dev, dtype=torch.float64)
    iq_eq16 = torch.ones((4, 4, 8), device=dev, dtype=torch.float64)
    ik_eq16 = torch.tensor([[0.0] * 8, [1.0] * 8, [2.0] * 8, [3.0] * 8], device=dev, dtype=torch.float64)
    iw_eq16 = torch.ones((4, 4), device=dev, dtype=torch.float64)
    _, omit_eq16, eps_eq16 = dsa_sparse_attention_tiled(q_eq16, k_eq16, v_eq16, iq_eq16, ik_eq16, iw_eq16, topk=3)
    assert abs(float(omit_eq16[3, 0].item()) - 0.25) < 1e-12 and float(eps_eq16[3, 0].item()) >= 0.5 - 1e-12
    report["3_b2_dsa_4dtype_and_exact_omit"] = {
        "four_dtype_2tok": dsa_4dt,
        "tiny_omit_mass": float(omit_tiny[2, 0].item()),
        "equal_1e16_omit_mass": float(omit_eq16[3, 0].item()),
    }

    # 4. B4: Exact 2-branch Bernoulli speculative tree soundness + MTP doc_ids isolation!
    p1_t = torch.tensor([0.5, 0.5], device=dev, dtype=torch.float64)
    q1_t = torch.tensor([0.9, 0.1], device=dev, dtype=torch.float64)
    p2_t = torch.tensor([[0.9, 0.1], [0.2, 0.8]], device=dev, dtype=torch.float64)
    q2_t = torch.tensor([[0.8, 0.2], [0.7, 0.3]], device=dev, dtype=torch.float64)
    p3_t = torch.tensor([[[0.8, 0.2], [0.5, 0.5]], [[0.6, 0.4], [0.9, 0.1]]], device=dev, dtype=torch.float64)
    q3_t = torch.tensor([[[0.7, 0.3], [0.4, 0.6]], [[0.5, 0.5], [0.8, 0.2]]], device=dev, dtype=torch.float64)
    tree_c = mtp_tree_acceptance_exact_v73(p1_t, q1_t, p2_t, q2_t, p3_t, q3_t)
    assert float(tree_c["sound_pinsker_lower_conditioned"].item()) <= float(tree_c["exact_expected_accepted_draft"].item()) + 1e-15
    assert float(tree_c["sound_pinsker_lower_unconditioned"].item()) <= float(tree_c["exact_expected_accepted_draft"].item()) + 1e-15
    report["4_b4_mtp_tree_soundness"] = {k: float(v.item()) for k, v in tree_c.items()}

    # 5. B5: Singular Hessian Cholesky rejection, FP16 overflow rejection, & deployed-dtype MSE rollback!
    h_sing = torch.tensor([[41.0, -22.0, 41.0], [-22.0, 38.0, -22.0], [41.0, -22.0, 41.0]], device=dev)
    _, ok_sing = solve_group_obs_v73(h_sing, torch.eye(3, device=dev)[:1], torch.ones((1, 1), device=dev))
    assert not bool(ok_sing.item()), "Singular Hessian MUST be rejected by Cholesky check!"

    # Rank-1 [[2,2],[2,2]] AND rescaled [[2,256],[256,32768]] MUST fail closed across ALL 4 dtypes!
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        for h_vals in ([[2.0, 2.0], [2.0, 2.0]], [[2.0, 256.0], [256.0, 32768.0]]):
            h_r1 = torch.tensor(h_vals, device=dev, dtype=dt)
            c_r1 = torch.tensor([[1.0, 0.0]], device=dev, dtype=dt)
            b_r1 = torch.tensor([[1.0]], device=dev, dtype=dt)
            _, ok_r1 = solve_group_obs_v73(h_r1, c_r1, b_r1)
            assert not bool(ok_r1.item()), f"Rank-1 {h_vals} MUST fail closed in {dt}"

    w1_dup = torch.ones((8, 16), device=dev)
    w2_dup = torch.ones((16, 8), device=dev)
    x_dup = torch.randn((16, 8), device=dev)
    _, _, _, dup_cert = compress_clamped_relu_sq_ffn_obs_v73(w1_dup, w2_dup, x_dup, keep_width=8, ridge_eps=0.0)
    assert not bool(dup_cert["solve_ok"].item())

    # FP16 post-cast overflow guard
    w1_fp16 = torch.randn((8, 16), device=dev, dtype=torch.float16) * 0.5
    w2_fp16 = torch.randn((16, 8), device=dev, dtype=torch.float16) * 100.0
    x_fp16 = torch.randn((16, 8), device=dev, dtype=torch.float16) * 1e-3
    w1_k16, w2_k16, _, c16 = compress_clamped_relu_sq_ffn_obs_v73(w1_fp16, w2_fp16, x_fp16, keep_width=8)
    assert bool(w1_k16.isfinite().all().item()) and bool(w2_k16.isfinite().all().item())

    # 4-dtype (incl. FP64!) MXFP4 & FP8 QDQ max-finite safety!
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        fmax_t = torch.full((32,), float(torch.finfo(dt).max), device=dev, dtype=dt)
        assert bool(quantize_dequantize_mxfp4_ue8m0(fmax_t, block_size=32).isfinite().all().item())
        assert bool(quantize_dequantize_fp8_e4m3_ue8m0(fmax_t, block_size=32).isfinite().all().item())
    report["5_b5_cholesky_obs_and_4dt_qdq"] = {"singular_rejected": True, "fp16_safe": True, "fp64_qdq_safe": True}

    # 6. B9 Small-V shrinkage guard (V=2 and V=17 must NEVER expand live params!)
    for small_v in (2, 17):
        cfg_sv = NemoChonkNanoConfig.scaled_replica(dim=32, vocab_size=small_v, dyadic_window_size=4)
        t_sv = NemoChonkNanoReplicaV73(cfg_sv, device=dev, seed=7303)
        ids_sv = torch.arange(8, device=dev) % small_v
        s_sv, _ = transpile_nemochonk_nano_v73(
            t_sv,
            ids_sv,
            ids_sv,
            TranspileOptionsV73(mode="certified_compressed", compress_untied_vocab=True, vocab_chunk_size=1),
            sync_diagnostics=True,
        )
        assert s_sv.live_param_count() <= t_sv.live_param_count(), f"V={small_v} expanded params!"

    # 7. Full 72-sublayer Replica: exact ledger match, MTP doc_ids isolation, sync==async DP parity,
    #    real wide3 rail majorant, shared-input DSA bridge, lossless KL=0, & compressed shrinkage!
    cfg_s = NemoChonkNanoConfig.scaled_replica(dim=32, vocab_size=128, dyadic_window_size=8, use_fp8_linear_qdq=True)
    ledger_s = compute_parameter_ledger_v73(cfg_s)
    teacher = NemoChonkNanoReplicaV73(cfg_s, device=dev, seed=7303)
    assert teacher.live_param_count() == ledger_s.grand_total_params

    calib_ids = torch.arange(48, device=dev) % cfg_s.vocab_size
    eval_ids = (torch.arange(48, device=dev) * 3 + 7) % cfg_s.vocab_size
    docs_ev = torch.tensor([0] * 24 + [1] * 24, device=dev, dtype=torch.long)
    vis_patches = torch.randn((16, 3 * 4 * 4), generator=torch.Generator(device=dev).manual_seed(99), device=dev)

    # B4 MTP doc_ids isolation: perturbing doc 1 MUST produce 0.0 diff in doc 0 backbone AND MTP hiddens!
    eval_ids_pert = eval_ids.clone()
    eval_ids_pert[24:] = (eval_ids_pert[24:] + 13) % cfg_s.vocab_size
    out_doc_a = teacher.forward_hidden(eval_ids, doc_ids=docs_ev, run_mtp=True)
    out_doc_b = teacher.forward_hidden(eval_ids_pert, doc_ids=docs_ev, run_mtp=True)
    assert float((out_doc_a["h_final"][:24] - out_doc_b["h_final"][:24]).abs().amax().item()) < 1e-6
    for j in range(3):
        assert float((out_doc_a["mtp_hiddens"][j][:24] - out_doc_b["mtp_hiddens"][j][:24]).abs().amax().item()) < 1e-6

    # Sync vs Async DP bit-identical parity check under 50% dense budget!
    opts_dp50 = TranspileOptionsV73(
        mode="certified_compressed",
        use_dyadic_dsa=True,
        compress_untied_vocab=True,
        apply_tail_marginal_bias=True,
        compress_dense_ffn_dp_obs=True,
        dense_budget_frac=0.5,
        compress_latent_moe=True,
        vocab_chunk_size=32,
        token_chunk_size=16,
    )
    s_sync, d_sync = transpile_nemochonk_nano_v73(
        teacher, calib_ids, eval_ids, opts_dp50, doc_ids_calib=docs_ev, doc_ids_eval=docs_ev, vision_patches=vis_patches, sync_diagnostics=True
    )
    s_async, d_async = transpile_nemochonk_nano_v73(
        teacher, calib_ids, eval_ids, opts_dp50, doc_ids_calib=docs_ev, doc_ids_eval=docs_ev, vision_patches=vis_patches, sync_diagnostics=False
    )
    h_sync_chk = s_sync.forward_hidden(eval_ids, doc_ids=docs_ev, vision_patches=vis_patches, run_mtp=False)["h_final"]
    h_async_chk = s_async.forward_hidden(eval_ids, doc_ids=docs_ev, vision_patches=vis_patches, run_mtp=False)["h_final"]
    assert float((h_sync_chk - h_async_chk).abs().amax().item()) < 1e-5
    assert d_sync["dense_dp_chosen_widths"] == [32, 32, 32, 32]
    assert d_sync["dsa_shared_bridge_valid"] is True
    assert d_sync["wide3_majorant_holds"] is True
    assert d_sync["eval_sandwich_holds"] is True
    assert s_sync.live_param_count() < teacher.live_param_count()
    assert d_sync["tail_bias_realized_kl_drop"] >= -1e-12
    assert d_sync["mtp_student_draft_vs_teacher_verifier_step1_pinsker_lb"] <= d_sync["mtp_student_draft_vs_teacher_verifier_step1_accept"] + 1e-12

    _, diag_lossless = transpile_nemochonk_nano_v73(
        teacher,
        calib_ids,
        eval_ids,
        TranspileOptionsV73(mode="lossless", vocab_chunk_size=32, token_chunk_size=16),
        doc_ids_calib=docs_ev,
        doc_ids_eval=docs_ev,
        vision_patches=vis_patches,
        sync_diagnostics=True,
    )
    assert diag_lossless["eval_kl_forward_mean"] < 1e-12 and diag_lossless["eval_sandwich_holds"]
    assert diag_lossless["wide3_majorant_holds"] and diag_lossless["dsa_shared_bridge_valid"]

    # B4 zero-valid-transition check + B2 FP16 finite shared cert + B12 BF16 rail majorant check!
    cfg_small_t = NemoChonkNanoConfig.scaled_replica(dim=32, vocab_size=64, dyadic_window_size=4, use_fp8_linear_qdq=True)
    ids_11 = torch.arange(11, device=dev) % 64
    docs_11 = torch.arange(11, device=dev, dtype=torch.long)  # 11 single-token docs -> 0 valid transitions!
    t_fp16 = NemoChonkNanoReplicaV73(cfg_small_t, device=dev, dtype=torch.float16, seed=7303)
    _, d_fp16 = transpile_nemochonk_nano_v73(
        t_fp16,
        ids_11,
        ids_11,
        TranspileOptionsV73(mode="certified_compressed", use_dyadic_dsa=True, compress_dense_ffn_dp_obs=True, vocab_chunk_size=16, token_chunk_size=11),
        doc_ids_calib=docs_11,
        doc_ids_eval=docs_11,
        sync_diagnostics=True,
    )
    assert d_fp16["dsa_shared_bridge_valid"] is True and math.isfinite(d_fp16["dsa_shared_input_cert_max"])
    assert d_fp16["wide3_majorant_holds"] is True
    assert d_fp16["mtp_verifier_valid_transitions"] == 0
    assert d_fp16["mtp_student_draft_vs_teacher_verifier_step1_accept"] is None

    t_bf16 = NemoChonkNanoReplicaV73(cfg_small_t, device=dev, dtype=torch.bfloat16, seed=7303)
    _, d_bf16 = transpile_nemochonk_nano_v73(
        t_bf16,
        ids_11,
        ids_11,
        TranspileOptionsV73(mode="certified_compressed", compress_dense_ffn_dp_obs=True, vocab_chunk_size=16, token_chunk_size=11),
        sync_diagnostics=True,
    )
    assert d_bf16["wide3_majorant_holds"] is True and d_bf16["eval_sandwich_holds"] is True

    report["6_replica_72L_parity_rail_majorant_and_bridge"] = {
        "scaled_ledger_exact_match": teacher.live_param_count(),
        "sync_async_max_h_diff": float((h_sync_chk - h_async_chk).abs().amax().item()),
        "lossless": diag_lossless,
        "certified_compressed_dp50": d_sync,
    }

    # 8. Hardened #666 Simulated-CUDA FakeTensorMode Purity Audit (incl. QR, Vision tiled, & Default Driver!)
    report["7_fake_cuda_purity_666"] = _run_fake_cuda_purity_audit()
    report["elapsed_seconds"] = time.perf_counter() - t0
    report["provenance"] = eval73.build_provenance_metadata(
        device=dev,
        teacher_config=asdict(cfg_95b),
        student_config=asdict(cfg_s),
        seeds={"replica": 7303, "vision": 99},
        student_path_label="certified_nemochonk_nano_v73",
        extra_dependency_files=_build_extra_deps(params_json_path),
    )
    eval73.assert_strict_rfc8259_json(report)
    return report


@torch.inference_mode()
def run_smoke(params_json_path: Path | None = None, device: str = "cpu") -> dict[str, Any]:
    """Fast end-to-end structural smoke verifying real params.json, 72-layer replica & strict JSON."""
    t0 = time.perf_counter()
    cfg_95b = (
        NemoChonkNanoConfig.from_params_json(params_json_path)
        if params_json_path is not None
        else NemoChonkNanoConfig()
    )
    ledger = compute_parameter_ledger_v73(cfg_95b)
    dev = torch.device(device)
    cfg_s = NemoChonkNanoConfig.scaled_replica(dim=32, vocab_size=96, dyadic_window_size=8)
    teacher = NemoChonkNanoReplicaV73(cfg_s, device=dev, seed=7303)
    ids = torch.arange(24, device=dev) % cfg_s.vocab_size
    _, diag = transpile_nemochonk_nano_v73(
        teacher,
        ids,
        ids,
        TranspileOptionsV73(
            mode="certified_compressed",
            use_dyadic_dsa=True,
            compress_untied_vocab=True,
            apply_tail_marginal_bias=True,
            compress_dense_ffn_dp_obs=True,
            compress_latent_moe=True,
            vocab_chunk_size=24,
            token_chunk_size=12,
        ),
        sync_diagnostics=True,
    )
    assert (
        diag["eval_sandwich_holds"]
        and diag["dsa_shared_bridge_valid"]
        and diag["wide3_majorant_holds"]
        and diag["student_live_params"] < diag["teacher_live_params"]
    )
    out = {
        "status": "OK",
        "main_text_total_params": ledger.main_text_total_params,
        "main_text_active_params": ledger.main_text_active_params,
        "diag": diag,
        "elapsed_seconds": time.perf_counter() - t0,
        "provenance": eval73.build_provenance_metadata(
            device=dev,
            teacher_config=asdict(cfg_95b),
            student_config=asdict(cfg_s),
            seeds={"replica": 7303},
            student_path_label="smoke_nemochonk_nano_v73",
            extra_dependency_files=_build_extra_deps(params_json_path),
        ),
    }
    eval73.assert_strict_rfc8259_json(out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chord v7.3 NemoChonk Nano 95B-A7B Zero-Backprop ATG Transpiler")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--self-test", action="store_true", help="Run full verification + FakeTensorMode #666 purity audit")
    grp.add_argument("--smoke", action="store_true", help="Run fast 72-layer end-to-end smoke test")
    ap.add_argument(
        "--params-json",
        type=Path,
        default=None,
        help="Path to live HuggingFace nemochonk_nano_95b_params.json (fails closed if explicitly given and missing)",
    )
    ap.add_argument("--device", type=str, default="cpu", help="Target execution device (cpu or cuda)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output path for strict RFC-8259 JSON report")
    args = ap.parse_args(argv)

    if args.params_json is not None:
        if not args.params_json.is_file():
            raise FileNotFoundError(f"--params-json file not found: {args.params_json}")
        params_path: Path | None = args.params_json
    elif DEFAULT_PARAMS_JSON_PATH.is_file():
        params_path = DEFAULT_PARAMS_JSON_PATH
    else:
        params_path = None

    with _no_autocast_ctx():
        res = (
            run_self_test(params_path, device=args.device)
            if args.self_test
            else run_smoke(params_path, device=args.device)
        )
    text = eval73.dump_strict_json(res, indent=2)
    if args.out_json is not None:
        eval73.save_json_atomic(args.out_json, res)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
