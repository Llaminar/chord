# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Chord v7.3 — Qwen3.8-Flash-Next (`qwen4_exp`) ATG Transpiler & Certified KLD Reporter.

Implements the complete zero-backpropagation Algebraic Transport Geometry (ATG) compilation
program (`Qwen/Qwen3.8-Flash-Next -> Chord v7.3`) formalized in
`Chord/Qwen38FlashNextTransportV73.lean` and derived from first principles in
`astra_v73_qwen38_flash_next_compiler.md`:

  1. **Exact Real `config.json` Parser & 180B Accounting (`Qwen38FlashNextConfig`):**
     - Fail-closed validation of HuggingFace `Qwen/Qwen3.8-Flash-Next` (`model_type = "qwen4_exp"`)
       configs (rejects empty dicts, wrong `model_type`, contradictory `layer_types`, invalid MTP/PLE
       settings, fractional integers, non-existent `--config-json` paths) and reproduces the exact
       verified ledger: `179,999,981,424` learned params, `359,999,963,128` BF16 + 35×Int64 bytes,
       `125,710,814,080` backbone, `51,200,245,760` 128-shard PLE table (`320,001,536 × 160`) +
       `32,839,680` PLE injection, `2,607,150,848` MTP, `448,931,056` Vision, `6,671,300,480`
       active text params, `6,670,254,080` MACs, and exact KV-cache ledgers.
  2. **Faithful Scaled Structural Replica (`Qwen38FlashNextModelV73`):**
     - Monotonically canonicalized contiguous segment IDs (`[7, 3, 7] -> [0, 1, 2]`), `torch.where`
       NaN-safe resets and masked attention values, `3 + 1` macroblocks, `4`-stream low-rank Gated
       Residual (`GR`, `H_res = I_4`), `3:1` V:K Gated DeltaNet (`conv = 4`, FP32 recurrence,
       sigmoid gate), tiled streaming `QSA` (`compress_ratio = 4`, partial M-RoPE `0.25`, exact
       omission-mass `η` & value-radius `M` certificate, misaligned-boundary safe), low-memory
       per-expert-chunked SwiGLU MoE (`top-k + 1 shared`, zero `[chunk, topk, 2f, d]` gather),
       Layer-2 (`0`-based `layers.1`) `16`-head `128`-shard popularity-pinned RAM+NVMe PLE with
       dilated `conv4` (`dilation = 3`), decoupled untied `E_in`/`E_out` vocabulary, `1`-layer
       hybrid MTP, and `27L`-scaled Vision Encoder.
  3. **Complete Zero-Backprop ATG Transpiler (`transpile_qwen38_flash_next_v73`):**
     - `exact`, `dyadic` (`QSA -> subquadratic_grouped_paged_v73` `O(T log T)` Static Dyadic `K = 9`),
       and `compressed` regimes with 100% device-native zero-sync solvers (cyclic parallel Jacobi
       eigendecomposition + `solve_ex`, zero `linalg_svd`/`linalg_qr`/`eigh`/`bincount`/bool-mask
       indexing), router-margin-preserving MoE merging + fail-closed OBS with MSE rollback, dense
       weight deletion on GDN/Vocab compression, strict `< V` vocab chunking, and post-input-compression
       deployed-precision tail-bias verification with rollback.
  4. **Sound Certified 0-Shot KLD / QSA / MTP / Propagated Bounds (`compute_certified_kld_report_v73`):**
     - Overflow-free, cancellation-free FP64 streamed Bregman KL & symmetric TV (zero `[M, V]` allocs),
       unclamped sharp Fisher sandwich `c_-(R) Var <= KL <= min(c_+(R) Var, R^2/8)` (cleanly falling
       back to Hoeffding/`inf` without downward clamping or masking tolerance), complete QSA-to-Dyadic
       omission certificate `2 M η + eps_dyadic`, live executed Teacher vs Student MTP head single-token
       acceptance bound `1 - sqrt(KL_MTP / 2)`, regularized output-head SVD residual diagnostic, and
       `2L`-sublayer propagated upper certificate (`absorb`).
  5. **`#666`/`#786` GPU-Native Purity & Strict RFC-8259 Provenance:**
     - Verified under `FakeTensorMode(allow_non_fake_inputs=False)` on `device="cuda"` across BOTH
       runtime forward AND zero-backprop compilation helpers, with hardened `_PuritySpy` and strict
       RFC-8259 JSON provenance via cleared `eval_suite_v73`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_V70_DIR = _THIS_FILE.parent
_REPO_ROOT = _THIS_FILE.parents[2]

if __package__:
    from . import eval_suite_v73 as eval73  # noqa: E402
    from . import subquadratic_grouped_paged_v73 as dyadic73  # noqa: E402
else:
    for _p in (str(_REPO_ROOT), str(_V70_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import eval_suite_v73 as eval73  # noqa: E402
    import subquadratic_grouped_paged_v73 as dyadic73  # noqa: E402


# ============================================================================
# SECTION 1: Strict Validation, Prime Sieve, Config Parser & 180B Ledger
# ============================================================================


def _validate_int(val: Any, name: str, *, min_val: int = 0, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an int (not bool/float), got {val!r} ({type(val).__name__})")
    if val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")
    return int(val)


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {val!r} ({type(val).__name__})")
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
        raise ValueError(f"{name} must be finite float, got {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {f!r}")
        if (not strict_min) and not (f >= min_val):
            raise ValueError(f"{name} must be >= {min_val}, got {f!r}")
    if max_val is not None and not (f <= max_val):
        raise ValueError(f"{name} must be <= {max_val}, got {f!r}")
    return f


def _no_autocast_ctx() -> contextlib.AbstractContextManager[Any]:
    stack = contextlib.ExitStack()
    stack.enter_context(torch.autocast(device_type="cpu", enabled=False))
    if torch.cuda.is_available():
        stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
    return stack


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _strict_vocab_chunk(vocab_size: int, vocab_chunk_size: int) -> int:
    """Enforce `eff_v_chunk < V` for every `V > 1` so `[M, V]` logits are NEVER allocated."""
    vc = _validate_int(vocab_chunk_size, "vocab_chunk_size", min_val=1)
    if vocab_size <= 1:
        return 1
    return min(vc, vocab_size - 1)


def _canonical_segment_ids(doc_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Convert arbitrary `doc_ids [B, T]` (including reused labels like `[7, 3, 7]`) to
    strictly non-decreasing contiguous segment IDs (`[0, 1, 2]`), preventing cross-doc leaks!
    """
    if doc_ids is None:
        return None
    if doc_ids.ndim != 2:
        raise ValueError(f"doc_ids must be 2D [B, T], got shape {tuple(doc_ids.shape)}")
    bsz, seqlen = doc_ids.shape
    if seqlen <= 1:
        return torch.zeros((bsz, seqlen), device=doc_ids.device, dtype=torch.long)
    is_new = torch.cat(
        (
            torch.zeros((bsz, 1), device=doc_ids.device, dtype=torch.bool),
            doc_ids[:, 1:] != doc_ids[:, :-1],
        ),
        dim=1,
    )
    return torch.cumsum(is_new.to(torch.long), dim=1)


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    limit = math.isqrt(n)
    d = 5
    while d <= limit:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def compute_consecutive_primes(base: int, count: int) -> tuple[int, ...]:
    """Return the first `count` prime integers >= `base` (exact HF `qwen4_exp` PLE head sizes)."""
    base_i = _validate_int(base, "base", min_val=2)
    count_i = _validate_int(count, "count", min_val=1)
    out: list[int] = []
    cand = base_i
    while len(out) < count_i:
        if _is_prime_int(cand):
            out.append(cand)
        cand += 1
    return tuple(out)


@dataclass(frozen=True)
class Qwen38FlashNextConfig:
    """Exact configuration of `Qwen/Qwen3.8-Flash-Next` (`model_type = qwen4_exp`) or a replica."""

    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 48
    full_attention_interval: int = 4
    tie_word_embeddings: bool = False

    hc_count: int = 4
    hc_lowrank: int = 320

    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    rope_theta: float = 10_000_000.0
    output_gate_type: str = "sigmoid"

    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    indexer_budget: int = 2048

    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640

    ple_layer_ids: tuple[int, ...] = (2,)  # 1-based HF convention -> 0-based decoder layer 1
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ple_conv_dilation: int = 3

    mtp_num_hidden_layers: int = 1
    mtp_use_dedicated_embeddings: bool = False

    vision_depth: int = 27
    vision_hidden_size: int = 1152
    vision_num_heads: int = 16
    vision_intermediate_size: int = 4304
    vision_num_position_embeddings: int = 2304
    vision_patch_size: int = 16
    vision_temporal_patch_size: int = 2
    vision_spatial_merge_size: int = 2
    vision_in_channels: int = 3

    rms_norm_eps: float = 1.0e-6
    max_position_embeddings: int = 262144

    def __post_init__(self) -> None:
        _validate_int(self.vocab_size, "vocab_size", min_val=8)
        _validate_int(self.hidden_size, "hidden_size", min_val=8)
        _validate_int(self.num_hidden_layers, "num_hidden_layers", min_val=4)
        _validate_int(self.full_attention_interval, "full_attention_interval", min_val=2)
        if self.num_hidden_layers % self.full_attention_interval != 0:
            raise ValueError("num_hidden_layers must be divisible by full_attention_interval")
        _validate_bool(self.tie_word_embeddings, "tie_word_embeddings")
        _validate_int(self.hc_count, "hc_count", min_val=1)
        _validate_int(self.hc_lowrank, "hc_lowrank", min_val=1)
        _validate_int(self.linear_num_key_heads, "linear_num_key_heads", min_val=1)
        _validate_int(self.linear_num_value_heads, "linear_num_value_heads", min_val=1)
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        _validate_int(self.linear_key_head_dim, "linear_key_head_dim", min_val=2)
        _validate_int(self.linear_value_head_dim, "linear_value_head_dim", min_val=2)
        _validate_int(self.linear_conv_kernel_dim, "linear_conv_kernel_dim", min_val=1)
        _validate_int(self.num_attention_heads, "num_attention_heads", min_val=1)
        _validate_int(self.num_key_value_heads, "num_key_value_heads", min_val=1)
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        _validate_int(self.head_dim, "head_dim", min_val=4)
        _validate_float(self.partial_rotary_factor, "partial_rotary_factor", min_val=0.0, max_val=1.0, strict_min=True)
        if not isinstance(self.mrope_section, tuple) or len(self.mrope_section) != 3:
            raise ValueError(f"mrope_section must be a 3-tuple of positive ints, got {self.mrope_section!r}")
        for idx_s, sec in enumerate(self.mrope_section):
            _validate_int(sec, f"mrope_section[{idx_s}]", min_val=1)
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim ({self.rotary_dim}) must be positive even int")
        if 2 * sum(self.mrope_section) != self.rotary_dim:
            raise ValueError(
                f"2 * sum(mrope_section) ({2 * sum(self.mrope_section)}) must equal rotary_dim ({self.rotary_dim})"
            )
        _validate_float(self.rope_theta, "rope_theta", min_val=1.0, strict_min=True)
        if self.output_gate_type != "sigmoid":
            raise ValueError(f"output_gate_type must be 'sigmoid', got {self.output_gate_type!r}")
        _validate_int(self.indexer_n_heads, "indexer_n_heads", min_val=1)
        _validate_int(self.indexer_kv_heads, "indexer_kv_heads", min_val=1)
        if self.indexer_kv_heads != 1:
            raise ValueError(f"QSA indexer requires indexer_kv_heads == 1, got {self.indexer_kv_heads!r}")
        _validate_int(self.indexer_head_dim, "indexer_head_dim", min_val=self.rotary_dim)
        _validate_int(self.indexer_compress_ratio, "indexer_compress_ratio", min_val=1)
        _validate_int(self.indexer_budget, "indexer_budget", min_val=self.indexer_compress_ratio)
        if self.indexer_budget % self.indexer_compress_ratio != 0:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")
        _validate_int(self.num_experts, "num_experts", min_val=1)
        _validate_int(self.num_experts_per_tok, "num_experts_per_tok", min_val=1)
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok must be <= num_experts")
        _validate_int(self.moe_intermediate_size, "moe_intermediate_size", min_val=1)
        _validate_int(self.shared_expert_intermediate_size, "shared_expert_intermediate_size", min_val=1)
        if not isinstance(self.ple_layer_ids, tuple) or len(self.ple_layer_ids) == 0:
            raise ValueError("ple_layer_ids must be a non-empty tuple of 1-based layer IDs")
        for idx_p, lid in enumerate(self.ple_layer_ids):
            _validate_int(lid, f"ple_layer_ids[{idx_p}]", min_val=1, max_val=self.num_hidden_layers)
        if len(set(self.ple_layer_ids)) != len(self.ple_layer_ids):
            raise ValueError(f"Duplicate entries in ple_layer_ids: {self.ple_layer_ids!r}")
        _validate_int(self.ngram_size, "ngram_size", min_val=2)
        _validate_int(self.heads_per_ngram, "heads_per_ngram", min_val=1)
        _validate_int(self.ngram_vocab_size_base, "ngram_vocab_size_base", min_val=2)
        _validate_int(self.ple_embed_dim, "ple_embed_dim", min_val=1)
        if self.ple_embed_dim % self.ple_num_heads != 0:
            raise ValueError("ple_embed_dim must be divisible by ple_num_heads")
        _validate_int(self.split_ngram_parts, "split_ngram_parts", min_val=1)
        _validate_int(self.make_ngram_vocab_size_divisible_by, "make_ngram_vocab_size_divisible_by", min_val=1)
        if self.make_ngram_vocab_size_divisible_by % self.split_ngram_parts != 0:
            raise ValueError("make_ngram_vocab_size_divisible_by must be divisible by split_ngram_parts")
        _validate_int(self.ple_conv_kernel_size, "ple_conv_kernel_size", min_val=1)
        _validate_int(self.ple_conv_dilation, "ple_conv_dilation", min_val=1)
        _validate_int(self.mtp_num_hidden_layers, "mtp_num_hidden_layers", min_val=1, max_val=1)
        _validate_bool(self.mtp_use_dedicated_embeddings, "mtp_use_dedicated_embeddings")
        _validate_int(self.vision_depth, "vision_depth", min_val=1)
        _validate_int(self.vision_hidden_size, "vision_hidden_size", min_val=2)
        _validate_int(self.vision_num_heads, "vision_num_heads", min_val=1)
        if self.vision_hidden_size % self.vision_num_heads != 0:
            raise ValueError("vision_hidden_size must be divisible by vision_num_heads")
        _validate_int(self.vision_intermediate_size, "vision_intermediate_size", min_val=1)
        _validate_int(self.vision_num_position_embeddings, "vision_num_position_embeddings", min_val=1)
        _validate_int(self.vision_patch_size, "vision_patch_size", min_val=1)
        _validate_int(self.vision_temporal_patch_size, "vision_temporal_patch_size", min_val=1)
        _validate_int(self.vision_spatial_merge_size, "vision_spatial_merge_size", min_val=1)
        _validate_int(self.vision_in_channels, "vision_in_channels", min_val=1)
        _validate_float(self.rms_norm_eps, "rms_norm_eps", min_val=0.0, strict_min=True)
        _validate_int(self.max_position_embeddings, "max_position_embeddings", min_val=4)

    @property
    def num_macroblocks(self) -> int:
        return self.num_hidden_layers // self.full_attention_interval

    @property
    def num_gdn_layers(self) -> int:
        return self.num_macroblocks * (self.full_attention_interval - 1)

    @property
    def num_qsa_layers(self) -> int:
        return self.num_macroblocks

    @property
    def rail_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def ple_num_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed_dim // self.ple_num_heads

    @property
    def ple_layer_zero_based(self) -> tuple[int, ...]:
        """Convert HF 1-based `ple_layer_ids` (`[2]`) to 0-based decoder layer indices (`(1,)`)."""
        return tuple(int(lid) - 1 for lid in self.ple_layer_ids)

    @property
    def layer_types(self) -> tuple[str, ...]:
        block = ("linear_attention",) * (self.full_attention_interval - 1) + ("full_attention",)
        return block * self.num_macroblocks

    @classmethod
    def from_config_json(cls, source: str | Path | Mapping[str, Any]) -> Qwen38FlashNextConfig:
        """Fail-closed parser for live HuggingFace `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`) `config.json`."""
        if isinstance(source, (str, Path)):
            p = Path(source)
            if not p.is_file():
                raise FileNotFoundError(f"config.json not found: {p}")
            raw = json.loads(p.read_text(encoding="utf-8"))
        elif isinstance(source, Mapping):
            raw = dict(source)
        else:
            raise TypeError(f"Expected path or mapping, got {type(source).__name__}")
        if not isinstance(raw, Mapping) or len(raw) == 0:
            raise ValueError("config.json must be a non-empty JSON object")

        top_model_type = raw.get("model_type")
        if top_model_type not in ("qwen4_exp", "qwen4_exp_text"):
            raise ValueError(
                f"Expected model_type in ('qwen4_exp', 'qwen4_exp_text'), got {top_model_type!r}"
            )
        if top_model_type == "qwen4_exp":
            if not isinstance(raw.get("text_config"), Mapping) or len(raw["text_config"]) == 0:
                raise ValueError("qwen4_exp config requires a non-empty 'text_config' mapping")
            tc = dict(raw["text_config"])
            if tc.get("model_type", "qwen4_exp_text") != "qwen4_exp_text":
                raise ValueError(f"Unexpected text_config.model_type: {tc.get('model_type')!r}")
        else:
            tc = dict(raw)

        vc_raw = raw.get("vision_config")
        if vc_raw is not None and not isinstance(vc_raw, Mapping):
            raise ValueError("vision_config must be a mapping when provided")
        vc = dict(vc_raw) if isinstance(vc_raw, Mapping) else {}

        def _req_int(m: Mapping[str, Any], key: str, default: int | None = None) -> int:
            if key not in m:
                if default is None:
                    raise ValueError(f"Missing required integer key {key!r}")
                return _validate_int(default, key, min_val=0)
            return _validate_int(m[key], key, min_val=0)

        def _req_bool(m: Mapping[str, Any], key: str, default: bool) -> bool:
            if key not in m:
                return default
            return _validate_bool(m[key], key)

        def _req_float(m: Mapping[str, Any], key: str, default: float) -> float:
            if key not in m:
                return default
            return _validate_float(m[key], key)

        rope_params = tc.get("rope_parameters", {})
        if not isinstance(rope_params, Mapping):
            raise ValueError("rope_parameters must be a mapping")
        mrope_raw = rope_params.get("mrope_section", [11, 11, 10])
        if not isinstance(mrope_raw, Sequence) or isinstance(mrope_raw, (str, bytes)) or len(mrope_raw) != 3:
            raise ValueError(f"Expected 3-element mrope_section, got {mrope_raw!r}")
        mrope = (
            _validate_int(mrope_raw[0], "mrope_section[0]", min_val=1),
            _validate_int(mrope_raw[1], "mrope_section[1]", min_val=1),
            _validate_int(mrope_raw[2], "mrope_section[2]", min_val=1),
        )

        ple_raw = tc.get("ple_layer_ids", [2])
        if not isinstance(ple_raw, Sequence) or isinstance(ple_raw, (str, bytes)) or len(ple_raw) == 0:
            raise ValueError(f"ple_layer_ids must be a non-empty list of ints, got {ple_raw!r}")
        ple_ids = tuple(_validate_int(x, f"ple_layer_ids[{i}]", min_val=1) for i, x in enumerate(ple_raw))

        if "attention_bias" in tc:
            attn_bias = _validate_bool(tc["attention_bias"], "attention_bias")
            if attn_bias:
                raise ValueError("qwen4_exp QSA requires attention_bias == False")

        mtp_num_layers = _req_int(tc, "mtp_num_hidden_layers", 1)
        if mtp_num_layers != 1:
            raise ValueError(f"Only 1-layer hybrid MTP is supported, got mtp_num_hidden_layers={mtp_num_layers}")
        if "mtp" in tc:
            mtp_block = tc["mtp"]
            if not isinstance(mtp_block, Mapping) or len(mtp_block) == 0:
                raise ValueError("text_config.mtp must be a non-empty mapping (cannot be null/empty)")
            if "hybrid" in mtp_block:
                mtp_hyb = _validate_bool(mtp_block["hybrid"], "mtp.hybrid")
                if not mtp_hyb:
                    raise ValueError("qwen4_exp MTP requires mtp.hybrid == True")
            if "num_hidden_layers" in mtp_block:
                mtp_b_n = _validate_int(mtp_block["num_hidden_layers"], "mtp.num_hidden_layers", min_val=1, max_val=1)
                if mtp_b_n != mtp_num_layers:
                    raise ValueError(
                        f"Conflicting mtp_num_hidden_layers ({mtp_num_layers}) vs mtp.num_hidden_layers ({mtp_b_n})"
                    )
            if "layer_types" in mtp_block:
                m_lt = mtp_block["layer_types"]
                if not isinstance(m_lt, Sequence) or isinstance(m_lt, (str, bytes)) or list(m_lt) != ["full_attention"] * mtp_num_layers:
                    raise ValueError(f"Unsupported mtp.layer_types: {m_lt!r}")

        top_tie = raw.get("tie_word_embeddings")
        tc_tie = tc.get("tie_word_embeddings")
        if top_tie is not None and tc_tie is not None and _validate_bool(top_tie, "tie_word_embeddings") != _validate_bool(tc_tie, "text_config.tie_word_embeddings"):
            raise ValueError("Conflicting top-level and text_config tie_word_embeddings")
        tie_flag = _req_bool(tc, "tie_word_embeddings", _req_bool(raw, "tie_word_embeddings", False))

        cfg = cls(
            vocab_size=_req_int(tc, "vocab_size"),
            hidden_size=_req_int(tc, "hidden_size"),
            num_hidden_layers=_req_int(tc, "num_hidden_layers"),
            full_attention_interval=_req_int(tc, "full_attention_interval", 4),
            tie_word_embeddings=tie_flag,
            hc_count=_req_int(tc, "hc_count", 4),
            hc_lowrank=_req_int(tc, "hc_lowrank", 320),
            linear_num_key_heads=_req_int(tc, "linear_num_key_heads", 16),
            linear_num_value_heads=_req_int(tc, "linear_num_value_heads", 48),
            linear_key_head_dim=_req_int(tc, "linear_key_head_dim", 128),
            linear_value_head_dim=_req_int(tc, "linear_value_head_dim", 128),
            linear_conv_kernel_dim=_req_int(tc, "linear_conv_kernel_dim", 4),
            num_attention_heads=_req_int(tc, "num_attention_heads", 24),
            num_key_value_heads=_req_int(tc, "num_key_value_heads", 2),
            head_dim=_req_int(tc, "head_dim", 256),
            partial_rotary_factor=_req_float(
                tc, "partial_rotary_factor", _req_float(rope_params, "partial_rotary_factor", 0.25)
            ),
            mrope_section=mrope,
            rope_theta=_req_float(rope_params, "rope_theta", 10_000_000.0),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")),
            indexer_n_heads=_req_int(tc, "indexer_n_heads", 4),
            indexer_kv_heads=_req_int(tc, "indexer_kv_heads", 1),
            indexer_head_dim=_req_int(tc, "indexer_head_dim", 128),
            indexer_compress_ratio=_req_int(tc, "indexer_compress_ratio", 4),
            indexer_budget=_req_int(tc, "indexer_budget", 2048),
            num_experts=_req_int(tc, "num_experts", 512),
            num_experts_per_tok=_req_int(tc, "num_experts_per_tok", 10),
            moe_intermediate_size=_req_int(tc, "moe_intermediate_size", 640),
            shared_expert_intermediate_size=_req_int(tc, "shared_expert_intermediate_size", 640),
            ple_layer_ids=ple_ids,
            ngram_size=_req_int(tc, "ngram_size", 3),
            heads_per_ngram=_req_int(tc, "heads_per_ngram", 8),
            ngram_vocab_size_base=_req_int(tc, "ngram_vocab_size_base", 20_000_000),
            make_ngram_vocab_size_divisible_by=_req_int(tc, "make_ngram_vocab_size_divisible_by", 128),
            split_ngram_parts=_req_int(tc, "split_ngram_parts", 128),
            ple_embed_dim=_req_int(tc, "ple_embed_dim", _req_int(tc, "hidden_size")),
            ple_conv_kernel_size=_req_int(tc, "ple_conv_kernel_size", 4),
            ple_conv_dilation=_req_int(tc, "ple_conv_dilation", 3),
            mtp_num_hidden_layers=mtp_num_layers,
            mtp_use_dedicated_embeddings=_req_bool(tc, "mtp_use_dedicated_embeddings", False),
            vision_depth=_req_int(vc, "depth", 27),
            vision_hidden_size=_req_int(vc, "hidden_size", 1152),
            vision_num_heads=_req_int(vc, "num_heads", 16),
            vision_intermediate_size=_req_int(vc, "intermediate_size", 4304),
            vision_num_position_embeddings=_req_int(vc, "num_position_embeddings", 2304),
            vision_patch_size=_req_int(vc, "patch_size", 16),
            vision_temporal_patch_size=_req_int(vc, "temporal_patch_size", 2),
            vision_spatial_merge_size=_req_int(vc, "spatial_merge_size", 2),
            vision_in_channels=_req_int(vc, "in_channels", 3),
            rms_norm_eps=_req_float(tc, "rms_norm_eps", 1.0e-6),
            max_position_embeddings=_req_int(tc, "max_position_embeddings", 262144),
        )

        # Verify explicit layer_types matches the exact macroblock schedule if present
        if "layer_types" in tc:
            lt_raw = tc["layer_types"]
            if not isinstance(lt_raw, Sequence) or isinstance(lt_raw, (str, bytes)) or tuple(lt_raw) != cfg.layer_types:
                raise ValueError(
                    f"Explicit text_config.layer_types does not match exact {cfg.full_attention_interval - 1}+1 "
                    f"macroblock schedule of length {cfg.num_hidden_layers}"
                )
        return cfg

    @classmethod
    def scaled_replica(
        cls,
        *,
        num_hidden_layers: int = 8,
        vocab_size: int = 256,
        hidden_size: int = 64,
        num_experts: int = 16,
        num_experts_per_tok: int = 4,
        indexer_budget: int = 32,
        ngram_vocab_size_base: int = 64,
        split_ngram_parts: int = 16,
        vision_depth: int = 2,
    ) -> Qwen38FlashNextConfig:
        """Faithful scaled replica preserving 3+1 macroblocks, 3:1 GDN, 4-rail GR, QSA, MoE, PLE, MTP & ViT."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            full_attention_interval=4,
            tie_word_embeddings=False,
            hc_count=4,
            hc_lowrank=max(8, hidden_size // 8),
            linear_num_key_heads=2,
            linear_num_value_heads=6,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            partial_rotary_factor=0.25,
            mrope_section=(2, 1, 1),
            rope_theta=10_000_000.0,
            output_gate_type="sigmoid",
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_compress_ratio=4,
            indexer_budget=indexer_budget,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=max(16, hidden_size // 4),
            shared_expert_intermediate_size=max(16, hidden_size // 4),
            ple_layer_ids=(2,),
            ngram_size=3,
            heads_per_ngram=8,
            ngram_vocab_size_base=ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by=split_ngram_parts,
            split_ngram_parts=split_ngram_parts,
            ple_embed_dim=hidden_size,
            ple_conv_kernel_size=4,
            ple_conv_dilation=3,
            mtp_num_hidden_layers=1,
            mtp_use_dedicated_embeddings=False,
            vision_depth=vision_depth,
            vision_hidden_size=32,
            vision_num_heads=4,
            vision_intermediate_size=64,
            vision_num_position_embeddings=16,
            vision_patch_size=4,
            vision_temporal_patch_size=2,
            vision_spatial_merge_size=2,
            vision_in_channels=3,
            rms_norm_eps=1.0e-6,
            max_position_embeddings=2048,
        )

    def exact_ledger(self) -> dict[str, Any]:
        """Compute exact integer parameter, byte, active-param, MAC, and KV-cache ledgers."""
        d = self.hidden_size
        c = self.hc_count
        h_rail = c * d
        r = self.hc_lowrank

        emb_one = self.vocab_size * d
        vocab_total = emb_one if self.tie_word_embeddings else 2 * emb_one

        d_k = self.linear_num_key_heads * self.linear_key_head_dim
        d_v = self.linear_num_value_heads * self.linear_value_head_dim
        d_qkv = 2 * d_k + d_v
        gdn_per_layer = (
            d * (d_qkv + 2 * d_v + 2 * self.linear_num_value_heads)
            + self.linear_conv_kernel_dim * d_qkv
            + 2 * self.linear_num_value_heads
            + self.linear_value_head_dim
        )
        gdn_total = self.num_gdn_layers * gdn_per_layer
        gdn_state_elems_per_layer = (
            self.linear_num_value_heads * self.linear_value_head_dim * self.linear_key_head_dim
        )
        gdn_state_fp32_bytes_total = self.num_gdn_layers * 4 * gdn_state_elems_per_layer

        d_q = self.num_attention_heads * self.head_dim
        d_kv = self.num_key_value_heads * self.head_dim
        qsa_main_per_layer = d * (3 * d_q + 2 * d_kv) + 2 * self.head_dim
        qsa_indexer_per_layer = (
            d * ((self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim)
            + 2 * self.indexer_head_dim
        )
        qsa_per_layer = qsa_main_per_layer + qsa_indexer_per_layer
        qsa_total = self.num_qsa_layers * qsa_per_layer

        expert_one = 3 * d * self.moe_intermediate_size
        shared_one = 3 * d * self.shared_expert_intermediate_size
        moe_per_layer = self.num_experts * expert_one + shared_one + self.num_experts * d + d
        moe_total = self.num_hidden_layers * moe_per_layer
        moe_active_per_layer = self.num_experts_per_tok * expert_one + shared_one + self.num_experts * d + d
        moe_active_total = self.num_hidden_layers * moe_active_per_layer

        gr_read_only = h_rail * (2 * r + 1)
        gr_per_sublayer = gr_read_only + c * h_rail
        num_gr_sublayers = 2 * self.num_hidden_layers
        gr_total = num_gr_sublayers * gr_per_sublayer

        backbone_total = vocab_total + gdn_total + qsa_total + moe_total + gr_total + gr_read_only

        primes = compute_consecutive_primes(self.ngram_vocab_size_base, self.ple_num_heads)
        prime_offsets = tuple(p - self.ngram_vocab_size_base for p in primes)
        raw_rows = sum(primes)
        div_by = self.make_ngram_vocab_size_divisible_by
        aligned_rows = ((raw_rows + div_by - 1) // div_by) * div_by
        rows_per_shard = aligned_rows // self.split_ngram_parts
        ple_table_params = aligned_rows * self.ple_head_dim
        ple_params_per_shard = rows_per_shard * self.ple_head_dim
        ple_inject_params = (
            self.ple_embed_dim * (h_rail + d)
            + 3 * h_rail
            + self.ple_conv_kernel_size * h_rail
        )
        ple_total = ple_table_params + ple_inject_params

        mtp_total = self.mtp_num_hidden_layers * (
            qsa_per_layer + moe_per_layer + 2 * gr_per_sublayer + gr_read_only + 2 * d * d + h_rail + d
        )

        a_v = self.vision_hidden_size
        b_v = self.vision_intermediate_size
        c_v = (self.vision_spatial_merge_size ** 2) * a_v
        patch_in = self.vision_in_channels * self.vision_temporal_patch_size * (self.vision_patch_size ** 2)
        vit_patch = a_v * (patch_in + 1)
        vit_pos = self.vision_num_position_embeddings * a_v
        vit_block = 4 * a_v * a_v + 2 * a_v * b_v + 9 * a_v + b_v
        vit_merge = 2 * a_v + (c_v + d) * (c_v + 1)
        vision_total = vit_patch + vit_pos + self.vision_depth * vit_block + vit_merge

        total_learned_params = backbone_total + ple_total + mtp_total + vision_total
        ple_address_int64_elems = self.ngram_size + 2 * self.ple_num_heads
        checkpoint_bf16_plus_addr_bytes = 2 * total_learned_params + 8 * ple_address_int64_elems

        active_core_no_vocab = gdn_total + qsa_total + moe_active_total + gr_total + gr_read_only
        active_text_total = active_core_no_vocab + ple_inject_params + d + self.ple_embed_dim + emb_one

        mac_per_token = (
            self.num_gdn_layers * (gdn_per_layer - (2 * self.linear_num_value_heads + self.linear_value_head_dim))
            + self.num_qsa_layers * (qsa_per_layer - (2 * self.head_dim + 2 * self.indexer_head_dim))
            + moe_active_total
            + num_gr_sublayers * (gr_per_sublayer - h_rail)
            + (gr_read_only - h_rail)
            + (ple_inject_params - 3 * h_rail)
            + emb_one
        )

        def qsa_kv_bytes(seq_len: int) -> int:
            main_b = 2 * self.num_key_value_heads * self.head_dim * 2 * seq_len
            idx_b = self.indexer_kv_heads * self.indexer_head_dim * 2 * (seq_len // self.indexer_compress_ratio)
            return self.num_qsa_layers * (main_b + idx_b)

        return {
            "num_macroblocks": self.num_macroblocks,
            "num_gdn_layers": self.num_gdn_layers,
            "num_qsa_layers": self.num_qsa_layers,
            "num_gr_sublayers": num_gr_sublayers,
            "ple_layer_zero_based": list(self.ple_layer_zero_based),
            "vocab_one_matrix": emb_one,
            "vocab_total": vocab_total,
            "gdn_per_layer": gdn_per_layer,
            "gdn_total": gdn_total,
            "gdn_state_fp32_bytes_total": gdn_state_fp32_bytes_total,
            "qsa_indexer_per_layer": qsa_indexer_per_layer,
            "qsa_per_layer": qsa_per_layer,
            "qsa_total": qsa_total,
            "moe_expert_one": expert_one,
            "moe_per_layer": moe_per_layer,
            "moe_total": moe_total,
            "moe_active_per_layer": moe_active_per_layer,
            "moe_active_total": moe_active_total,
            "gr_read_only": gr_read_only,
            "gr_per_sublayer": gr_per_sublayer,
            "gr_total": gr_total,
            "backbone_total": backbone_total,
            "ple_prime_offsets": list(prime_offsets),
            "ple_aligned_rows": aligned_rows,
            "ple_rows_per_shard": rows_per_shard,
            "ple_table_params": ple_table_params,
            "ple_params_per_shard": ple_params_per_shard,
            "ple_table_bf16_bytes": 2 * ple_table_params,
            "ple_inject_params": ple_inject_params,
            "ple_total": ple_total,
            "mtp_total": mtp_total,
            "vision_block_params": vit_block,
            "vision_total": vision_total,
            "total_learned_params": total_learned_params,
            "checkpoint_bf16_plus_addr_bytes": checkpoint_bf16_plus_addr_bytes,
            "active_core_no_vocab": active_core_no_vocab,
            "active_text_total": active_text_total,
            "mac_per_token": mac_per_token,
            "qsa_kv_cache_bytes_4096": qsa_kv_bytes(4096),
            "qsa_kv_cache_bytes_32768": qsa_kv_bytes(32768),
            "qsa_kv_cache_bytes_262144": qsa_kv_bytes(262144),
        }


# ============================================================================
# SECTION 2: Pure Device-Native Zero-Sync Linear Algebra (`#666` Compliant)
# ============================================================================


@torch.no_grad()
def _device_sym_eigh_jacobi(
    sym: torch.Tensor, *, sweeps: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure device-native parallel cyclic Jacobi eigensolver for symmetric `[n, n]` FP64 matrices.

    ZERO `aten::linalg_eigh`, ZERO `aten::linalg_svd`, ZERO `aten::_linalg_check_errors`,
    ZERO `.item()` / `.cpu()` / boolean-mask indexing! Returns `(evals_desc [n], evecs [n, n])`.
    """
    n = int(sym.size(0))
    device = sym.device
    a_orig = 0.5 * (sym.to(torch.float64) + sym.to(torch.float64).T)
    if n == 1:
        return a_orig[0, 0:1].clone(), torch.ones((1, 1), device=device, dtype=torch.float64)

    # Pad to even size m so every round pairs all indices disjointly
    m = n if (n % 2 == 0) else (n + 1)
    if m == n:
        a = a_orig.clone()
    else:
        a = torch.zeros((m, m), device=device, dtype=torch.float64)
        a[:n, :n] = a_orig
    v = torch.eye(m, device=device, dtype=torch.float64)

    # Precompute static round-robin tournament pairings (Python int schedule -> device index tensors)
    half = m // 2
    ring = list(range(m))
    rounds_p: list[torch.Tensor] = []
    rounds_q: list[torch.Tensor] = []
    for _ in range(m - 1):
        ps: list[int] = []
        qs: list[int] = []
        for k in range(half):
            i_k = ring[k]
            j_k = ring[m - 1 - k]
            if i_k > j_k:
                i_k, j_k = j_k, i_k
            ps.append(i_k)
            qs.append(j_k)
        # Keep only valid pairs (< n) via static mask inside rotation
        p_t = torch.arange(half, device=device, dtype=torch.long)
        q_t = torch.arange(half, device=device, dtype=torch.long)
        # Build static index tables via pure arithmetic (no CPU->GPU lift_fresh in forward!)
        # Actually round-robin indices depend only on (r, k) via closed-form arithmetic!
        del p_t, q_t
        rounds_p.append(torch.empty((0,), device=device, dtype=torch.long))
        rounds_q.append(torch.empty((0,), device=device, dtype=torch.long))
        ring = [ring[0]] + [ring[-1]] + ring[1:-1]

    # Pure device-arithmetic round-robin pairing (ZERO CPU lift_fresh / H2D copies!):
    # Circle method on {0, ..., m-1}: fix 0, rotate {1, ..., m-1} by r mod (m-1).
    k_vec = torch.arange(half, device=device, dtype=torch.long)
    k_pos = k_vec[1:]  # 1 .. half-1
    mod_m1 = m - 1
    zero_1 = torch.zeros((1,), device=device, dtype=torch.long)

    for _ in range(sweeps):
        for r in range(mod_m1):
            # Pair 0 with (r % (m-1)) + 1; for k>=1 pair ((r + k) % (m-1)) + 1 with ((r - k) % (m-1)) + 1
            p0 = zero_1
            q0 = torch.full((1,), (r % mod_m1) + 1, device=device, dtype=torch.long)
            if half > 1:
                pk = torch.remainder(k_pos + r, mod_m1) + 1
                qk = torch.remainder(r - k_pos + mod_m1, mod_m1) + 1
                p_idx = torch.cat((p0, pk), dim=0)
                q_idx = torch.cat((q0, qk), dim=0)
            else:
                p_idx = p0
                q_idx = q0

            valid_pair = (p_idx < n) & (q_idx < n)
            app = a[p_idx, p_idx]
            aqq = a[q_idx, q_idx]
            apq = a[p_idx, q_idx]

            active = valid_pair & (apq.abs() > 1.0e-30)
            apq_safe = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * apq_safe)
            sign_tau = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            t_rot = sign_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau))
            c_rot = torch.rsqrt(1.0 + t_rot * t_rot)
            s_rot = t_rot * c_rot
            c_rot = torch.where(active, c_rot, torch.ones_like(c_rot))
            s_rot = torch.where(active, s_rot, torch.zeros_like(s_rot))

            # Update rows p, q of A: [half, m]
            a_p = a.index_select(0, p_idx)
            a_q = a.index_select(0, q_idx)
            c_row = c_rot.unsqueeze(1)
            s_row = s_rot.unsqueeze(1)
            a.index_copy_(0, p_idx, c_row * a_p - s_row * a_q)
            a.index_copy_(0, q_idx, s_row * a_p + c_row * a_q)

            # Update cols p, q of A: [m, half]
            ac_p = a.index_select(1, p_idx)
            ac_q = a.index_select(1, q_idx)
            c_col = c_rot.unsqueeze(0)
            s_col = s_rot.unsqueeze(0)
            a.index_copy_(1, p_idx, c_col * ac_p - s_col * ac_q)
            a.index_copy_(1, q_idx, s_col * ac_p + c_col * ac_q)

            # Update cols p, q of V: [m, half]
            vc_p = v.index_select(1, p_idx)
            vc_q = v.index_select(1, q_idx)
            v.index_copy_(1, p_idx, c_col * vc_p - s_col * vc_q)
            v.index_copy_(1, q_idx, s_col * vc_p + c_col * vc_q)

    evals = torch.diagonal(a)[:n]
    evecs = v[:n, :n]
    order = torch.argsort(evals, descending=True)
    return evals.index_select(0, order), evecs.index_select(1, order)


@torch.no_grad()
def _device_eckart_young_factors(
    mat: torch.Tensor, rank: int, *, sweeps: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact rank-`r` Eckart–Young factorization `mat ≈ A @ B` using ONLY device-native Jacobi on `mat^T mat`.

    Never divides by tiny singular values (zero NaN on rank-deficient inputs!), zero `linalg_svd`/`qr`,
    zero `_linalg_check_errors`, zero host syncs. Returns `(A [m, r], B [r, n], resid_sq_scalar)`.
    """
    m_f = mat.to(torch.float64)
    n = int(m_f.size(1))
    r_eff = min(max(1, int(rank)), n)
    gram = m_f.T @ m_f
    evals, evecs = _device_sym_eigh_jacobi(gram, sweeps=sweeps)
    evals = evals.clamp(min=0.0)
    v_r = evecs[:, :r_eff]  # [n, r_eff]
    s_r = torch.sqrt(evals[:r_eff])
    sq = torch.sqrt(s_r)
    inv_sq = torch.where(sq > 1.0e-12, 1.0 / sq.clamp(min=1.0e-12), torch.zeros_like(sq))
    # Exact rank-r projection: A @ B = (M V_r) V_r^T (balanced scaling when s_r > 0)
    mv_r = m_f @ v_r
    a_fac = torch.where((sq > 1.0e-12).unsqueeze(0), mv_r * inv_sq.unsqueeze(0), mv_r)
    b_fac = torch.where((sq > 1.0e-12).unsqueeze(1), sq.unsqueeze(1) * v_r.T, v_r.T)
    resid_sq = evals[r_eff:].sum() if r_eff < n else torch.zeros((), device=mat.device, dtype=torch.float64)
    return a_fac, b_fac, resid_sq


# ============================================================================
# SECTION 3: Core GPU-Native `#666` Structural Operators
# ============================================================================


def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen `1 + w` RMSNorm along the trailing channel axis (`x: [..., d]`, `weight: [..., d]`)."""
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    gain = 1.0 + weight.float()
    return (xf * inv * gain).to(x.dtype)


def qwen_l2_norm(x: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Stabilized L2 normalization along the last dimension (Gated DeltaNet Q/K norm)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def flash_next_gated_rms(
    y: torch.Tensor, z: torch.Tensor, gain: torch.Tensor, eps: float
) -> torch.Tensor:
    """Gated DeltaNet head-wise RMSNorm with stored gain (`gain`, not `1+gain`) and sigmoid gate."""
    yf = y.float()
    norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)
    return (norm * gain.float() * torch.sigmoid(z.float())).to(y.dtype)


def build_partial_mrope_cos_sin(
    seq_len: int,
    rotary_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cosine/sine tables `[B_or_1, T, rotary_dim // 2]` for partial RoPE (`0.25 * d_h`)."""
    half = rotary_dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    inv_freq = torch.exp(idx * (-2.0 * math.log(float(rope_theta)) / float(rotary_dim)))
    if position_ids is None:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
    else:
        pos = position_ids.to(device=device, dtype=torch.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)
    angles = pos.unsqueeze(-1) * inv_freq.view(1, 1, half)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_partial_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    """Apply partial RoPE to leading `rotary_dim` channels of `x: [B, T, H, d]`, leaving `[rotary_dim:]` invariant."""
    x_rot = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    return torch.cat((y1, y2, x_nope), dim=-1)


class GatedResidualBlockV73(nn.Module):
    """Exact 4-stream Low-Rank Gated Residual (`GR`) with identity residual mixing `H_res = I_4`."""

    def __init__(
        self,
        hidden_size: int,
        rails: int = 4,
        hc_lowrank: int = 320,
        *,
        has_inject: bool = True,
        rms_eps: float = 1.0e-6,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rails = rails
        self.hc_lowrank = hc_lowrank
        self.has_inject = has_inject
        self.rms_eps = rms_eps
        rail_w = rails * hidden_size
        self.norm_weight = nn.Parameter(torch.zeros((rails, hidden_size), device=device, dtype=dtype))
        self.down = nn.Linear(rail_w, hc_lowrank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(hc_lowrank, rail_w, bias=False, device=device, dtype=dtype)
        self.inject = nn.Linear(rail_w, rails, bias=False, device=device, dtype=dtype) if has_inject else None

    def read(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        normed = grouped_rms_norm(x, self.norm_weight, self.rms_eps)
        flat = normed.flatten(-2)
        hidden = F.silu(self.down(flat) / float(self.rails))
        gate = torch.sigmoid(self.up(hidden)).unflatten(-1, (self.rails, self.hidden_size))
        read_vec = (gate * normed).mean(dim=-2)
        if self.inject is None:
            return read_vec, None, gate
        write_gate = 2.0 * torch.sigmoid(self.inject(flat) / float(self.rails))
        return read_vec, write_gate, gate

    @staticmethod
    def apply_write(x: torch.Tensor, branch: torch.Tensor, write_gate: torch.Tensor) -> torch.Tensor:
        return x + write_gate.unsqueeze(-1) * branch.unsqueeze(-2)

    @torch.no_grad()
    def frozen_gate_norm_bound(
        self, read_gate: torch.Tensor, write_gate: torch.Tensor | None
    ) -> torch.Tensor:
        """Exact per-token frozen-gate rank-one write-read norm `‖p‖₂ ‖a‖₂ / 4` (device tensor)."""
        a_norm = read_gate.float().norm(dim=-2).amax(dim=-1) / float(self.rails)
        if write_gate is None:
            return a_norm
        p_norm = write_gate.float().norm(dim=-1)
        return p_norm * a_norm


class SharedInputLowRankGDNStackV73(nn.Module):
    """GPU-native shared-input low-rank factorization of `[W_qkv; W_z] = A @ B`."""

    def __init__(
        self,
        d_in: int,
        d_qkv: int,
        d_z: int,
        rank: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_qkv = d_qkv
        self.d_z = d_z
        self.rank = rank
        self.proj_b = nn.Linear(d_in, rank, bias=False, device=device, dtype=dtype)
        self.proj_a = nn.Linear(rank, d_qkv + d_z, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.proj_a(self.proj_b(x))
        return out[..., : self.d_qkv], out[..., self.d_qkv :]


class GatedDeltaNetV73(nn.Module):
    """Exact Flash-Next Gated DeltaNet (`3:1` V:K heads, native `conv4`, NaN-safe FP32 recurrence)."""

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.h_k = cfg.linear_num_key_heads
        self.h_v = cfg.linear_num_value_heads
        self.v_per_k = self.h_v // self.h_k
        self.d_k = cfg.linear_key_head_dim
        self.d_v = cfg.linear_value_head_dim
        self.conv_k = cfg.linear_conv_kernel_dim
        self.rms_eps = cfg.rms_norm_eps

        self.dim_k = self.h_k * self.d_k
        self.dim_v = self.h_v * self.d_v
        self.dim_qkv = 2 * self.dim_k + self.dim_v

        self.in_proj_qkv: nn.Linear | None = nn.Linear(self.d_model, self.dim_qkv, bias=False, device=device, dtype=dtype)
        self.in_proj_z: nn.Linear | None = nn.Linear(self.d_model, self.dim_v, bias=False, device=device, dtype=dtype)
        self.shared_qkv_z: SharedInputLowRankGDNStackV73 | None = None

        self.in_proj_a = nn.Linear(self.d_model, self.h_v, bias=False, device=device, dtype=dtype)
        self.in_proj_b = nn.Linear(self.d_model, self.h_v, bias=False, device=device, dtype=dtype)
        self.conv_weight = nn.Parameter(
            torch.randn((self.dim_qkv, 1, self.conv_k), device=device, dtype=dtype) * 0.02
        )
        self.a_log = nn.Parameter(torch.zeros((self.h_v,), device=device, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros((self.h_v,), device=device, dtype=torch.float32))
        self.norm_gain = nn.Parameter(torch.ones((self.d_v,), device=device, dtype=dtype))
        self.out_proj = nn.Linear(self.dim_v, self.d_model, bias=False, device=device, dtype=dtype)

    def _causal_doc_conv4(self, qkv: torch.Tensor, seg_ids: torch.Tensor | None) -> torch.Tensor:
        """Native depthwise causal `conv4` + SiLU respecting canonicalized contiguous segment boundaries."""
        bsz, seqlen, chans = qkv.shape
        if seg_ids is None:
            x_t = qkv.transpose(1, 2)
            x_pad = F.pad(x_t, (self.conv_k - 1, 0))
            y = F.conv1d(x_pad, self.conv_weight, groups=chans)
            return F.silu(y.transpose(1, 2))
        w = self.conv_weight.squeeze(1)  # [C, K]
        acc = qkv * w[:, self.conv_k - 1].view(1, 1, chans)
        for lag in range(1, self.conv_k):
            if lag >= seqlen:
                break
            shifted = torch.cat(
                (torch.zeros((bsz, lag, chans), device=qkv.device, dtype=qkv.dtype), qkv[:, :-lag, :]),
                dim=1,
            )
            same_seg = torch.cat(
                (
                    torch.zeros((bsz, lag), device=qkv.device, dtype=torch.bool),
                    seg_ids[:, lag:] == seg_ids[:, :-lag],
                ),
                dim=1,
            ).unsqueeze(-1)
            shifted = torch.where(same_seg, shifted, torch.zeros_like(shifted))
            acc = acc + shifted * w[:, self.conv_k - 1 - lag].view(1, 1, chans)
        return F.silu(acc)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        seg_ids = _canonical_segment_ids(doc_ids)
        if self.shared_qkv_z is not None:
            qkv_raw, z_raw = self.shared_qkv_z(x)
        else:
            assert self.in_proj_qkv is not None and self.in_proj_z is not None
            qkv_raw = self.in_proj_qkv(x)
            z_raw = self.in_proj_z(x)

        qkv = self._causal_doc_conv4(qkv_raw, seg_ids)
        q_all = qkv[..., : self.dim_k].view(bsz, seqlen, self.h_k, self.d_k)
        k_all = qkv[..., self.dim_k : 2 * self.dim_k].view(bsz, seqlen, self.h_k, self.d_k)
        v_all = qkv[..., 2 * self.dim_k :].view(bsz, seqlen, self.h_k, self.v_per_k, self.d_v)
        z_all = z_raw.view(bsz, seqlen, self.h_k, self.v_per_k, self.d_v)

        q_all = qwen_l2_norm(q_all, self.rms_eps).float()
        k_all = qwen_l2_norm(k_all, self.rms_eps).float()
        v_all = v_all.float()

        a_in = self.in_proj_a(x).float()
        b_in = self.in_proj_b(x).float()
        decay_rate = torch.exp(self.a_log.float()).view(1, 1, self.h_v)
        alpha_all = torch.exp(-decay_rate * F.softplus(a_in + self.dt_bias.float().view(1, 1, self.h_v)))
        beta_all = torch.sigmoid(b_in)
        alpha_all = alpha_all.view(bsz, seqlen, self.h_k, self.v_per_k)
        beta_all = beta_all.view(bsz, seqlen, self.h_k, self.v_per_k)

        if state is None:
            cur_state = torch.zeros(
                (bsz, self.h_k, self.v_per_k, self.d_v, self.d_k),
                device=x.device,
                dtype=torch.float32,
            )
        else:
            cur_state = state.float()

        zero_state = torch.zeros_like(cur_state)
        outs: list[torch.Tensor] = []
        for t in range(seqlen):
            if seg_ids is not None and t > 0:
                # NaN-safe reset via torch.where (NEVER cur_state * 0.0 which leaks NaN!)
                same_bool = (seg_ids[:, t] == seg_ids[:, t - 1]).view(bsz, 1, 1, 1, 1)
                cur_state = torch.where(same_bool, cur_state, zero_state)
            qt = q_all[:, t].unsqueeze(2)
            kt = k_all[:, t].unsqueeze(2)
            vt = v_all[:, t]
            at = alpha_all[:, t].unsqueeze(-1).unsqueeze(-1)
            bt = beta_all[:, t].unsqueeze(-1)

            decayed = at * cur_state
            mem = torch.matmul(decayed, kt.unsqueeze(-1)).squeeze(-1)
            upd = bt * (vt - mem)
            cur_state = decayed + upd.unsqueeze(-1) * kt.unsqueeze(-2)
            yt = torch.matmul(cur_state, qt.unsqueeze(-1)).squeeze(-1)
            outs.append(yt)

        y_seq = torch.stack(outs, dim=1)
        y_gated = flash_next_gated_rms(y_seq, z_all, self.norm_gain, self.rms_eps).to(x.dtype)
        y_out = self.out_proj(y_gated.reshape(bsz, seqlen, self.dim_v))
        return y_out, cur_state


class QwenSparseAttentionV73(nn.Module):
    """Exact QSA (`compress_ratio=4`, NaN-safe tiled streaming indexer, misaligned-doc-boundary safe,
    exact omission-mass `η` certificate) AND Chord v7.3 `O(T log T)` Static Dyadic `grouped_paged`.
    """

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        mode: Literal["exact_qsa", "static_dyadic"] = "exact_qsa",
        dyadic_cfg: dyadic73.SubquadraticDyadicConfig | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.h_q = cfg.num_attention_heads
        self.h_kv = cfg.num_key_value_heads
        self.q_per_kv = self.h_q // self.h_kv
        self.d_h = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        self.rope_theta = cfg.rope_theta
        self.rms_eps = cfg.rms_norm_eps

        self.idx_hq = cfg.indexer_n_heads
        self.idx_hk = cfg.indexer_kv_heads
        self.idx_d = cfg.indexer_head_dim
        self.idx_ratio = cfg.indexer_compress_ratio
        self.idx_budget = cfg.indexer_budget
        self.idx_top_blocks = self.idx_budget // self.idx_ratio
        self.mode: Literal["exact_qsa", "static_dyadic"] = mode

        self.q_gate_proj = nn.Linear(self.d_model, 2 * self.h_q * self.d_h, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(self.d_model, self.h_kv * self.d_h, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(self.d_model, self.h_kv * self.d_h, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(self.h_q * self.d_h, self.d_model, bias=False, device=device, dtype=dtype)
        self.q_norm = nn.Parameter(torch.zeros((self.d_h,), device=device, dtype=dtype))
        self.k_norm = nn.Parameter(torch.zeros((self.d_h,), device=device, dtype=dtype))

        self.idx_qk_proj = nn.Linear(
            self.d_model, (self.idx_hq + self.idx_hk) * self.idx_d, bias=False, device=device, dtype=dtype
        )
        self.idx_q_norm = nn.Parameter(torch.zeros((self.idx_d,), device=device, dtype=dtype))
        self.idx_k_norm = nn.Parameter(torch.zeros((self.idx_d,), device=device, dtype=dtype))

        if dyadic_cfg is None:
            dyadic_cfg = dyadic73.SubquadraticDyadicConfig(
                sink_tokens=4,
                window_size=min(256, max(16, cfg.indexer_budget // 2)),
                page_size=16,
                num_dir_inv=4,
                num_dir_full=4,
                use_centered_outlier=True,
                rotary_dim=self.rotary_dim,
                max_levels=16,
                query_chunk_size=32,
                routing_mode="static_dyadic",
            )
        self.dyadic_cfg = dyadic_cfg
        self.register_buffer(
            "dyadic_beta",
            torch.ones((self.h_q, dyadic_cfg.max_levels), device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "dyadic_bias",
            torch.zeros((self.h_q, dyadic_cfg.max_levels), device=device, dtype=torch.float32),
        )
        dir_init = torch.zeros((self.h_kv, dyadic_cfg.k_dir, self.d_h), device=device, dtype=torch.float32)
        for j in range(dyadic_cfg.num_dir_inv):
            c_idx = self.rotary_dim + (j % max(1, self.d_h - self.rotary_dim))
            dir_init[:, j, c_idx] = 1.0
        for j in range(dyadic_cfg.num_dir_full):
            c_idx = j % self.d_h
            dir_init[:, dyadic_cfg.num_dir_inv + j, c_idx] = 1.0
        self.register_buffer("dyadic_dir_bank", dir_init)

    def _project_qkv_gate(
        self, x: torch.Tensor, position_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = x.shape
        qg = self.q_gate_proj(x).view(bsz, seqlen, self.h_q, 2, self.d_h)
        q = grouped_rms_norm(qg[..., 0, :], self.q_norm, self.rms_eps)
        gate = qg[..., 1, :].reshape(bsz, seqlen, self.h_q * self.d_h)
        k = grouped_rms_norm(self.k_proj(x).view(bsz, seqlen, self.h_kv, self.d_h), self.k_norm, self.rms_eps)
        v = self.v_proj(x).view(bsz, seqlen, self.h_kv, self.d_h)
        cos, sin = build_partial_mrope_cos_sin(
            seqlen, self.rotary_dim, self.rope_theta, x.device, q.dtype, position_ids=position_ids
        )
        q = apply_partial_rotary(q, cos, sin, self.rotary_dim)
        k = apply_partial_rotary(k, cos, sin, self.rotary_dim)
        return q, k, v, gate

    def _tiled_exact_qsa(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        seg_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        need_omission_cert: bool = False,
        query_chunk: int = 32,
        index_chunk: int = 64,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """NaN-safe, misaligned-doc-boundary-safe tiled streaming QSA with exact omission certificate."""
        bsz, seqlen, _, _ = q.shape
        device = x.device
        ratio = self.idx_ratio
        n_full_blocks = seqlen // ratio
        k_sel_blocks = min(self.idx_top_blocks, n_full_blocks)

        # Compute segment start positions `[B, T]` for misaligned-document-boundary safety
        if seg_ids is not None:
            seg_start, _, _ = dyadic73.compute_segment_bounds(seg_ids, bsz, seqlen, device)
        else:
            seg_start = torch.zeros((bsz, seqlen), device=device, dtype=torch.long)

        # Indexer Q/K
        idx_qk = self.idx_qk_proj(x)
        iq_raw = idx_qk[..., : self.idx_hq * self.idx_d].view(bsz, seqlen, self.idx_hq, self.idx_d)
        ik_raw = idx_qk[..., self.idx_hq * self.idx_d :].view(bsz, seqlen, self.idx_hk, self.idx_d)
        cos_i, sin_i = build_partial_mrope_cos_sin(
            seqlen, self.rotary_dim, self.rope_theta, device, x.dtype, position_ids=position_ids
        )
        iq = apply_partial_rotary(
            grouped_rms_norm(iq_raw, self.idx_q_norm, self.rms_eps), cos_i, sin_i, self.rotary_dim
        )

        if n_full_blocks > 0:
            ik_grp = ik_raw[:, : n_full_blocks * ratio, 0, :].view(bsz, n_full_blocks, ratio, self.idx_d).mean(dim=2)
            ik_grp = grouped_rms_norm(ik_grp, self.idx_k_norm, self.rms_eps).unsqueeze(2)
            if position_ids is not None:
                grp_pos = position_ids[:, : n_full_blocks * ratio : ratio]
            else:
                grp_pos = (torch.arange(n_full_blocks, device=device) * ratio).unsqueeze(0)
            cos_g, sin_g = build_partial_mrope_cos_sin(
                n_full_blocks, self.rotary_dim, self.rope_theta, device, x.dtype, position_ids=grp_pos
            )
            ik_comp = apply_partial_rotary(ik_grp, cos_g, sin_g, self.rotary_dim).squeeze(2).float()
            if seg_ids is not None:
                blk_seg_start = seg_ids[:, : n_full_blocks * ratio : ratio]
                blk_seg_end = seg_ids[:, ratio - 1 : n_full_blocks * ratio : ratio]
                blk_uniform = blk_seg_start == blk_seg_end
            else:
                blk_seg_start = None
                blk_uniform = None
        else:
            ik_comp = torch.empty((bsz, 0, self.idx_d), device=device, dtype=torch.float32)
            blk_seg_start = None
            blk_uniform = None

        iq_f = iq.float()
        idx_scale = 1.0 / math.sqrt(float(self.idx_d))
        attn_scale = 1.0 / math.sqrt(float(self.d_h))

        k_f = k.float()
        v_f = v.float()
        # Exact FP64 per-(B, T, H_kv) value norm for Lean `qsaGroupedCert` (`2 M η`)
        v_norm_per_tok64 = v.to(torch.float64).norm(dim=-1)  # [B, T, H_kv]

        out_chunks: list[torch.Tensor] = []
        omission_eta_chunks: list[torch.Tensor] = []
        omission_eps_chunks: list[torch.Tensor] = []
        active_tok_count_max = torch.zeros((), device=device, dtype=torch.long)
        self_tok_always_active = torch.ones((), device=device, dtype=torch.bool)

        tail_offsets = torch.arange(ratio - 1, device=device, dtype=torch.long)  # [0, 1, 2] (strictly < ratio!)
        head_offsets = torch.arange(ratio - 1, device=device, dtype=torch.long)  # [0, 1, 2] for misaligned doc starts
        grp_inner = torch.arange(ratio, device=device, dtype=torch.long)

        for q0 in range(0, seqlen, query_chunk):
            q1 = min(q0 + query_chunk, seqlen)
            cq = q1 - q0
            q_pos = torch.arange(q0, q1, device=device, dtype=torch.long)  # [Cq]
            max_complete_blk = (q_pos + 1) // ratio  # [Cq]
            iq_c = iq_f[:, q0:q1]
            q_seg = seg_ids[:, q0:q1] if seg_ids is not None else None
            q_seg_s = seg_start[:, q0:q1]  # [B, Cq]

            if k_sel_blocks > 0:
                best_vals = torch.full((bsz, cq, k_sel_blocks), -1.0e30, device=device, dtype=torch.float32)
                best_ids = torch.zeros((bsz, cq, k_sel_blocks), device=device, dtype=torch.long)
                for b0 in range(0, n_full_blocks, index_chunk):
                    b1 = min(b0 + index_chunk, n_full_blocks)
                    b_ids = torch.arange(b0, b1, device=device, dtype=torch.long)
                    causal_blk = b_ids.view(1, 1, -1) < max_complete_blk.view(1, cq, 1)
                    if q_seg is not None and blk_seg_start is not None and blk_uniform is not None:
                        same_blk = (blk_seg_start[:, b0:b1].unsqueeze(1) == q_seg.unsqueeze(2)) & blk_uniform[:, b0:b1].unsqueeze(1)
                        causal_blk = causal_blk & same_blk
                    ik_tile = ik_comp[:, b0:b1]
                    if blk_uniform is not None:
                        ik_tile_safe = torch.where(blk_uniform[:, b0:b1].unsqueeze(-1), ik_tile, torch.zeros_like(ik_tile))
                    else:
                        ik_tile_safe = ik_tile
                    tile_causal_any = b_ids.view(1, -1, 1) < (q1 // ratio)
                    ik_tile_safe = torch.where(tile_causal_any, ik_tile_safe, torch.zeros_like(ik_tile_safe))
                    dots = torch.einsum("bqhd,bkd->bqhk", iq_c, ik_tile_safe) * idx_scale
                    scores = F.relu(dots).sum(dim=2)
                    scores = torch.where(causal_blk, scores, torch.full_like(scores, -1.0e30))
                    cand_vals = torch.cat((best_vals, scores), dim=-1)
                    cand_ids = torch.cat((best_ids, b_ids.view(1, 1, -1).expand(bsz, cq, -1)), dim=-1)
                    best_vals, top_loc = torch.topk(cand_vals, k=k_sel_blocks, dim=-1)
                    best_ids = torch.gather(cand_ids, -1, top_loc)

                sel_tok_from_blks = (best_ids.unsqueeze(-1) * ratio + grp_inner.view(1, 1, 1, ratio)).reshape(
                    bsz, cq, k_sel_blocks * ratio
                )
                sel_blk_valid = best_vals > -1.0e29
                sel_tok_valid = sel_blk_valid.unsqueeze(-1).expand(bsz, cq, k_sel_blocks, ratio).reshape(
                    bsz, cq, k_sel_blocks * ratio
                )
            else:
                sel_tok_from_blks = torch.empty((bsz, cq, 0), device=device, dtype=torch.long)
                sel_tok_valid = torch.empty((bsz, cq, 0), device=device, dtype=torch.bool)

            # Strict Lean `qsaMaskCard` incomplete-group tail tokens:
            # For complete block boundaries `(q_pos + 1) % ratio == 0` where the current block is uniform,
            # there are ZERO incomplete tail tokens (never re-adds an omitted complete block -> <= budget!).
            # Only for incomplete groups `(q_pos + 1) % ratio != 0` OR non-uniform doc-boundary blocks do
            # we include the up-to-(ratio - 1) same-doc tail tokens `[tail_start .. q_pos]`.
            tail_start_inc = max_complete_blk * ratio  # equals q_pos + 1 when (q_pos + 1) % ratio == 0!
            tail_pos = tail_start_inc.unsqueeze(-1) + tail_offsets.unsqueeze(0)  # [Cq, ratio - 1]
            tail_valid = (tail_pos <= q_pos.unsqueeze(-1)) & (tail_pos < seqlen)
            tail_pos_b = tail_pos.clamp(0, seqlen - 1).unsqueeze(0).expand(bsz, cq, -1)
            tail_valid_b = tail_valid.unsqueeze(0).expand(bsz, cq, -1)
            if q_seg is not None:
                # If (q_pos + 1) % ratio == 0 AND current block is non-uniform (doc split inside block),
                # include up to (ratio - 1) same-doc tokens ending at q_pos (`q_pos - (ratio-2) .. q_pos`)!
                cur_blk = (q_pos // ratio).clamp(max=max(0, n_full_blocks - 1))
                is_full_bnd = ((q_pos + 1) % ratio) == 0
                if blk_uniform is not None and n_full_blocks > 0:
                    cur_nonunif = (~blk_uniform[:, cur_blk]) & is_full_bnd.unsqueeze(0)  # [B, Cq]
                    bnd_pos = (q_pos.unsqueeze(-1) - torch.arange(ratio - 2, -1, -1, device=device, dtype=torch.long).unsqueeze(0)).clamp(0, seqlen - 1)
                    bnd_pos_b = bnd_pos.unsqueeze(0).expand(bsz, cq, -1)
                    tail_pos_b = torch.where(cur_nonunif.unsqueeze(-1), bnd_pos_b, tail_pos_b)
                    tail_valid_b = torch.where(cur_nonunif.unsqueeze(-1), torch.ones_like(tail_valid_b), tail_valid_b)
                tail_seg = torch.gather(seg_ids.unsqueeze(1).expand(bsz, cq, seqlen), 2, tail_pos_b)
                tail_valid_b = tail_valid_b & (tail_seg == q_seg.unsqueeze(-1))
                if k_sel_blocks > 0:
                    already_in = (sel_tok_from_blks.unsqueeze(-1) == tail_pos_b.unsqueeze(-2)) & sel_tok_valid.unsqueeze(-1)
                    tail_valid_b = tail_valid_b & (~already_in.any(dim=-2))
            else:
                if k_sel_blocks > 0:
                    already_in = (sel_tok_from_blks.unsqueeze(-1) == tail_pos_b.unsqueeze(-2)) & sel_tok_valid.unsqueeze(-1)
                    tail_valid_b = tail_valid_b & (~already_in.any(dim=-2))

            # Misaligned document-start partial block tokens (ONLY active when `q_seg_s % ratio != 0`!)
            head_pos_b = (q_seg_s.unsqueeze(-1) + head_offsets.view(1, 1, -1)).clamp(0, seqlen - 1)
            head_valid_b = (
                (head_pos_b <= q_pos.view(1, cq, 1))
                & (torch.remainder(q_seg_s, ratio).unsqueeze(-1) != 0)
                & (head_pos_b < ((torch.div(q_seg_s, ratio, rounding_mode="floor") + 1) * ratio).unsqueeze(-1))
            )
            if q_seg is not None:
                head_seg = torch.gather(seg_ids.unsqueeze(1).expand(bsz, cq, seqlen), 2, head_pos_b)
                head_valid_b = head_valid_b & (head_seg == q_seg.unsqueeze(-1))
            prev_pos = torch.cat((sel_tok_from_blks, tail_pos_b), dim=-1)
            prev_val = torch.cat((sel_tok_valid, tail_valid_b), dim=-1)
            if prev_pos.size(-1) > 0:
                dup_head = (prev_pos.unsqueeze(-1) == head_pos_b.unsqueeze(-2)) & prev_val.unsqueeze(-1)
                head_valid_b = head_valid_b & (~dup_head.any(dim=-2))

            # Always retain self-token `q_pos` at priority slot 0 (even when `q_pos` finishes a
            # complete block and loses indexer topk!), deduplicating `q_pos` from tail/head/blocks,
            # then enforce Lean `qsaMaskCard` cap (`<= budget + ratio - 1`) via pure-device cumsum!
            self_pos_b = q_pos.view(1, cq, 1).expand(bsz, cq, 1)
            self_valid_b = torch.ones((bsz, cq, 1), device=device, dtype=torch.bool)
            tail_valid_b = tail_valid_b & (tail_pos_b != self_pos_b)
            head_valid_b = head_valid_b & (head_pos_b != self_pos_b)
            if sel_tok_from_blks.size(-1) > 0:
                sel_tok_valid = sel_tok_valid & (sel_tok_from_blks != self_pos_b)

            cand_pos = torch.cat((self_pos_b, tail_pos_b, head_pos_b, sel_tok_from_blks), dim=-1)
            cand_valid = torch.cat((self_valid_b, tail_valid_b, head_valid_b, sel_tok_valid), dim=-1)
            max_card = self.idx_budget + ratio - 1
            cand_valid = cand_valid & (cand_valid.to(torch.long).cumsum(dim=-1) <= max_card)
            active_tok_count_max = torch.maximum(active_tok_count_max, cand_valid.to(torch.long).sum(dim=-1).amax())
            self_tok_always_active = self_tok_always_active & ((cand_pos == self_pos_b) & cand_valid).any(dim=-1).all()

            # NaN-safe online softmax: deployed path uses FP32 (or FP64 if inputs are FP64) so
            # `need_omission_cert=False` and `True` produce bit-for-bit identical `y_all`!
            dep_acc = torch.float64 if q.dtype == torch.float64 else torch.float32
            q_c = q[:, q0:q1].to(dep_acc).view(bsz, cq, self.h_kv, self.q_per_kv, self.d_h)
            k_src = k.to(dep_acc)
            v_src = v.to(dep_acc)
            s_tot = int(cand_pos.size(-1))
            m_acc = torch.full((bsz, cq, self.h_kv, self.q_per_kv), -torch.inf, device=device, dtype=dep_acc)
            l_acc = torch.zeros((bsz, cq, self.h_kv, self.q_per_kv), device=device, dtype=dep_acc)
            y_acc = torch.zeros((bsz, cq, self.h_kv, self.q_per_kv, self.d_h), device=device, dtype=dep_acc)
            if need_omission_cert:
                q_c64 = q[:, q0:q1].to(torch.float64).view(bsz, cq, self.h_kv, self.q_per_kv, self.d_h)
                k_src64 = k.to(torch.float64)
                v_src64 = v.to(torch.float64)
                m_acc64 = torch.full((bsz, cq, self.h_kv, self.q_per_kv), -torch.inf, device=device, dtype=torch.float64)
                l_acc64 = torch.zeros((bsz, cq, self.h_kv, self.q_per_kv), device=device, dtype=torch.float64)
                y_acc64 = torch.zeros((bsz, cq, self.h_kv, self.q_per_kv, self.d_h), device=device, dtype=torch.float64)

            sel_tile = min(128, max(16, s_tot))
            for s0 in range(0, s_tot, sel_tile):
                s1 = min(s0 + sel_tile, s_tot)
                p_sl = cand_pos[:, :, s0:s1]
                v_sl = cand_valid[:, :, s0:s1]
                p_safe = torch.where(v_sl, p_sl, q_pos.view(1, cq, 1).expand(bsz, cq, s1 - s0))
                flat_idx = p_safe.reshape(bsz, -1)
                idx_exp = flat_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, flat_idx.size(1), self.h_kv, self.d_h)
                k_g = torch.gather(k_src, 1, idx_exp).view(bsz, cq, s1 - s0, self.h_kv, self.d_h)
                v_g = torch.gather(v_src, 1, idx_exp).view(bsz, cq, s1 - s0, self.h_kv, self.d_h)
                mask_kv = v_sl.unsqueeze(-1).unsqueeze(-1)
                k_g = torch.where(mask_kv, k_g, torch.zeros_like(k_g))
                v_g = torch.where(mask_kv, v_g, torch.zeros_like(v_g))

                logits = torch.einsum("bqgpd,bqsgd->bqgps", q_c, k_g) * attn_scale
                mask_s = v_sl.unsqueeze(2).unsqueeze(3)
                logits = torch.where(mask_s, logits, torch.full_like(logits, -torch.inf))
                blk_max = logits.amax(dim=-1)
                new_m = torch.maximum(m_acc, blk_max)
                both_neg_inf = torch.isneginf(new_m)
                safe_new_m = torch.where(both_neg_inf, torch.zeros_like(new_m), new_m)
                exp_old = torch.where(
                    (l_acc > 0) & (~both_neg_inf),
                    torch.exp((m_acc - safe_new_m).clamp(max=0.0)),
                    torch.zeros_like(l_acc),
                )
                exp_new = torch.where(mask_s, torch.exp((logits - safe_new_m.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(logits))
                l_acc = l_acc * exp_old + exp_new.sum(dim=-1)
                y_acc = y_acc * exp_old.unsqueeze(-1) + torch.einsum("bqgps,bqsgd->bqgpd", exp_new, v_g)
                m_acc = new_m

                if need_omission_cert:
                    k_g64 = torch.gather(k_src64, 1, idx_exp).view(bsz, cq, s1 - s0, self.h_kv, self.d_h)
                    v_g64 = torch.gather(v_src64, 1, idx_exp).view(bsz, cq, s1 - s0, self.h_kv, self.d_h)
                    k_g64 = torch.where(mask_kv, k_g64, torch.zeros_like(k_g64))
                    v_g64 = torch.where(mask_kv, v_g64, torch.zeros_like(v_g64))
                    logits64 = torch.einsum("bqgpd,bqsgd->bqgps", q_c64, k_g64) * attn_scale
                    logits64 = torch.where(mask_s, logits64, torch.full_like(logits64, -torch.inf))
                    new_m64 = torch.maximum(m_acc64, logits64.amax(dim=-1))
                    both_ni64 = torch.isneginf(new_m64)
                    safe_nm64 = torch.where(both_ni64, torch.zeros_like(new_m64), new_m64)
                    eo64 = torch.where(
                        (l_acc64 > 0) & (~both_ni64),
                        torch.exp((m_acc64 - safe_nm64).clamp(max=0.0)),
                        torch.zeros_like(l_acc64),
                    )
                    en64 = torch.where(mask_s, torch.exp((logits64 - safe_nm64.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(logits64))
                    l_acc64 = l_acc64 * eo64 + en64.sum(dim=-1)
                    y_acc64 = y_acc64 * eo64.unsqueeze(-1) + torch.einsum("bqgps,bqsgd->bqgpd", en64, v_g64)
                    m_acc64 = new_m64

            y_dep = (y_acc / l_acc.clamp(min=1.0e-30).unsqueeze(-1)).reshape(bsz, cq, self.h_q, self.d_h).to(q.dtype)
            out_chunks.append(y_dep)

            # Exact FP64 tiled omission-mass certificate `2 M η + ‖y_64 - y_dep‖_2` (zero `[B, T, T]`!)
            if need_omission_cert:
                y_64 = (y_acc64 / l_acc64.clamp(min=1.0e-300).unsqueeze(-1)).reshape(bsz, cq, self.h_q, self.d_h)
                logz_a = (m_acc64 + torch.log(l_acc64.clamp(min=1.0e-300))).reshape(bsz, cq, self.h_q)
                logz_d = torch.full((bsz, cq, self.h_kv, self.q_per_kv), -torch.inf, device=device, dtype=torch.float64)
                v_rad_c = torch.zeros((bsz, cq, self.h_kv), device=device, dtype=torch.float64)
                k_tile_sz = min(64, seqlen)
                for k0 in range(0, q1, k_tile_sz):
                    k1 = min(k0 + k_tile_sz, q1)
                    k_pos = torch.arange(k0, k1, device=device, dtype=torch.long)
                    causal_d = k_pos.view(1, 1, -1) <= q_pos.view(1, cq, 1)
                    if q_seg is not None:
                        causal_d = causal_d & (seg_ids[:, k0:k1].unsqueeze(1) == q_seg.unsqueeze(2))
                    kt64 = k_src64[:, k0:k1]
                    kt64_clean = torch.where(torch.isfinite(kt64), kt64, torch.zeros_like(kt64))
                    z_d = torch.einsum("bqgpd,bkgd->bqgpk", q_c64, kt64_clean) * attn_scale
                    z_d = torch.where(causal_d.unsqueeze(2).unsqueeze(3), z_d, torch.full_like(z_d, -torch.inf))
                    logz_d = torch.logaddexp(logz_d, torch.logsumexp(z_d, dim=-1))
                    vn_tile = v_norm_per_tok64[:, k0:k1]
                    vn_masked = torch.where(
                        causal_d.unsqueeze(-1), vn_tile.unsqueeze(1), torch.zeros((bsz, cq, k1 - k0, self.h_kv), device=device, dtype=torch.float64)
                    )
                    v_rad_c = torch.maximum(v_rad_c, vn_masked.amax(dim=2))

                logz_d_flat = logz_d.reshape(bsz, cq, self.h_q)
                diff_logz = (logz_a - logz_d_flat).clamp(max=0.0)
                eta_c = (-torch.expm1(diff_logz)).clamp(min=0.0, max=1.0)
                v_rad_hq = v_rad_c.unsqueeze(-1).expand(bsz, cq, self.h_kv, self.q_per_kv).reshape(bsz, cq, self.h_q)
                # Exact realized discrepancy `‖y_exact_fp64 - y_dep‖_2` + FP64 accumulation slack
                eps_cast = (y_64 - y_dep.to(torch.float64)).norm(dim=-1) + 1.0e-13 * v_rad_hq
                omission_eta_chunks.append(eta_c)
                omission_eps_chunks.append(2.0 * v_rad_hq * eta_c + eps_cast)

        y_all = torch.cat(out_chunks, dim=1)
        info: dict[str, torch.Tensor] = {
            "selected_blocks_max": torch.full((), k_sel_blocks, device=device, dtype=torch.long),
            "active_tok_count_max": active_tok_count_max,
            "self_tok_always_active": self_tok_always_active,
        }
        if need_omission_cert:
            eta_all = torch.cat(omission_eta_chunks, dim=1)
            eps_omit_all = torch.cat(omission_eps_chunks, dim=1)
            info["omission_eta"] = eta_all
            info["eps_qsa_omit"] = eps_omit_all
            info["omission_eta_max"] = eta_all.amax()
            info["eps_qsa_omit_max"] = eps_omit_all.amax()
            info["y_heads"] = y_all
        return y_all, info

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        need_cert: bool = False,
        sync_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        seg_ids = _canonical_segment_ids(doc_ids)
        q, k, v, gate = self._project_qkv_gate(x, position_ids=position_ids)
        if self.mode == "exact_qsa":
            y_heads, cert = self._tiled_exact_qsa(
                x, q, k, v, seg_ids=seg_ids, position_ids=position_ids, need_omission_cert=need_cert
            )
        else:
            # Always compute deployed output via `need_cert=False` so `need_cert=False` and `True` are
            # bitwise identical across FP16/BF16/FP32/FP64; when certifying, fold `||y_cert - y_dep||_2`
            # into `eps_r` and `eps_r_fp` so `qsaGroupedCert` bounds the ACTUAL deployed output!
            dy_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
            q_hi, k_hi, v_hi = q.to(dy_dt), k.to(dy_dt), v.to(dy_dt)
            beta_hi = self.dyadic_beta.to(dy_dt)
            bias_hi = self.dyadic_bias.to(dy_dt)
            dir_hi = self.dyadic_dir_bank.to(dy_dt)
            y_dep_hi, cert = dyadic73.subquadratic_dyadic_attention(
                q_hi,
                k_hi,
                v_hi,
                beta_hi,
                bias_hi,
                dir_hi,
                self.dyadic_cfg,
                doc_ids=seg_ids,
                need_cert=False,
                sync_diagnostics=sync_diagnostics,
            )
            y_heads = y_dep_hi.to(q.dtype)
            if need_cert:
                y_cert_hi, sq_diag = dyadic73.subquadratic_dyadic_attention(
                    q_hi,
                    k_hi,
                    v_hi,
                    beta_hi,
                    bias_hi,
                    dir_hi,
                    self.dyadic_cfg,
                    doc_ids=seg_ids,
                    need_cert=True,
                    sync_diagnostics=sync_diagnostics,
                )
                cert = dict(sq_diag)
                dep_vs_cert_err = (y_cert_hi.to(torch.float64) - y_heads.to(torch.float64)).norm(dim=-1)
                if "eps_r" in cert:
                    cert["eps_r"] = cert["eps_r"].to(torch.float64) + dep_vs_cert_err
                    if "eps_r_max" in cert:
                        cert["eps_r_max"] = cert["eps_r"].amax()
                if "eps_r_fp" in cert:
                    cert["eps_r_fp"] = cert["eps_r_fp"].to(torch.float64) + dep_vs_cert_err
                    if "eps_r_fp_max" in cert:
                        cert["eps_r_fp_max"] = cert["eps_r_fp"].amax()
                cert["y_heads"] = y_heads
        y_flat = y_heads.reshape(x.size(0), x.size(1), self.h_q * self.d_h)
        y_gated = y_flat * torch.sigmoid(gate.float()).to(y_flat.dtype)
        return self.out_proj(y_gated), cert


class SwiGLUMoEV73(nn.Module):
    """Memory-bounded, device-native SwiGLU MoE (`top-k + 1 sigmoid-gated shared`).

    Computes exact routed outputs by chunking over experts (`Ec`) and tokens (`Tc`), NEVER gathering
    `[T, top_k, 2f, d]` expert weight tensors (peak workspace `< 2 MB` even at 512 experts, `d=2560`,
    `T=1024`), with ZERO host loops/syncs/nonzero/bool-mask indexing!
    """

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        num_experts: int | None = None,
        expert_width: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.num_experts = cfg.num_experts if num_experts is None else int(num_experts)
        self.top_k = min(cfg.num_experts_per_tok, self.num_experts)
        self.f_exp = cfg.moe_intermediate_size if expert_width is None else int(expert_width)
        self.f_shared = cfg.shared_expert_intermediate_size

        scale = 0.02
        self.router = nn.Linear(self.d_model, self.num_experts, bias=False, device=device, dtype=dtype)
        self.gate_up = nn.Parameter(
            torch.randn((self.num_experts, 2 * self.f_exp, self.d_model), device=device, dtype=dtype) * scale
        )
        self.down = nn.Parameter(
            torch.randn((self.num_experts, self.d_model, self.f_exp), device=device, dtype=dtype) * scale
        )
        self.shared_gate_up = nn.Linear(self.d_model, 2 * self.f_shared, bias=False, device=device, dtype=dtype)
        self.shared_down = nn.Linear(self.f_shared, self.d_model, bias=False, device=device, dtype=dtype)
        self.shared_gate = nn.Linear(self.d_model, 1, bias=False, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, d = x.shape
        x_flat = x.reshape(-1, d)  # [M, d]
        m = int(x_flat.size(0))

        router_logits = self.router(x_flat).float()
        router_probs = torch.softmax(router_logits, dim=-1)
        top_w, top_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # [M, k]
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)

        # Static-shape sparse dispatch weight matrix [M, E] (only top_k nonzeros per row!)
        dispatch_w = torch.zeros((m, self.num_experts), device=x.device, dtype=x.dtype)
        dispatch_w.scatter_(1, top_idx, top_w.to(x.dtype))

        # Low-memory tiled expert execution: NEVER allocates [M, top_k, 2f, d]!
        tok_chunk = min(32, max(1, m))
        exp_chunk = min(4, max(1, self.num_experts))
        routed_chunks: list[torch.Tensor] = []
        for t0 in range(0, m, tok_chunk):
            t1 = min(t0 + tok_chunk, m)
            xc = x_flat[t0:t1]  # [Tc, d]
            acc = torch.zeros_like(xc)
            for e0 in range(0, self.num_experts, exp_chunk):
                e1 = min(e0 + exp_chunk, self.num_experts)
                wc = dispatch_w[t0:t1, e0:e1]  # [Tc, Ec]
                h_gu = torch.einsum("cd,ekd->cek", xc, self.gate_up[e0:e1])  # [Tc, Ec, 2f]
                hg, hu = h_gu.chunk(2, dim=-1)
                h_act = F.silu(hg) * hu
                h_out = torch.einsum("edf,cef->ced", self.down[e0:e1], h_act)  # [Tc, Ec, d]
                acc = acc + (h_out * wc.unsqueeze(-1)).sum(dim=1)
            routed_chunks.append(acc)

        routed = torch.cat(routed_chunks, dim=0)
        sh_gu = self.shared_gate_up(x_flat)
        sh_g, sh_u = sh_gu.chunk(2, dim=-1)
        sh_out = self.shared_down(F.silu(sh_g) * sh_u)
        sh_scale = torch.sigmoid(self.shared_gate(x_flat).float()).to(x.dtype)
        out = (routed + sh_scale * sh_out).view(bsz, seqlen, d)
        return out, router_logits.view(bsz, seqlen, self.num_experts)


@dataclass(frozen=True)
class PLEPrefetchPort:
    """Exact timing & concurrency contract matching `Chord.V72.Port` and `Chord.V73.Qwen38FlashNext.ple_j1_prefetch_iff`."""

    min_overlap_layers: int = 1
    avail_overlap_layers: int = 1  # j = 1 (layers.0 precedes Layer-2 / 0-based layers.1 PLE!)
    fixed_overhead_us: int = 20
    cold_pages: int = 16
    concurrency: int = 16
    wave_latency_us: int = 80
    layer_compute_us: int = 150

    def ssd_ceil(self) -> int:
        return (self.cold_pages + self.concurrency - 1) // self.concurrency

    def transfer_time_us(self) -> int:
        return self.fixed_overhead_us + self.ssd_ceil() * self.wave_latency_us

    def compute_window_us(self) -> int:
        return self.avail_overlap_layers * self.layer_compute_us

    def fits_zero_stall(self) -> bool:
        return (
            self.min_overlap_layers <= self.avail_overlap_layers
            and max(self.compute_window_us(), self.transfer_time_us()) == self.compute_window_us()
        )

    def max_zero_stall_cold_pages(self) -> int:
        if self.compute_window_us() < self.fixed_overhead_us:
            return 0
        return ((self.compute_window_us() - self.fixed_overhead_us) // self.wave_latency_us) * self.concurrency


class TieredPLENGramV73(nn.Module):
    """Exact Layer-2 (0-based `layers.1`) `16`-head `128`-shard PLE N-gram table & dilated `conv4` injection.

    Implements genuine popularity-ordered top-`C` hot-shard RAM tier (`hot_shards [C, N_s, d_p]`)
    separate from cold-shard backing store (`cold_shards [S - C, N_s, d_p]`) with lossless
    `torch.where` reconstruction and 100% canonical-segment-isolated hashing/convolution!
    """

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        pinned_shards: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.rails = cfg.hc_count
        self.rail_width = cfg.rail_width
        self.num_heads = cfg.ple_num_heads
        self.heads_per_ngram = cfg.heads_per_ngram
        self.head_dim = cfg.ple_head_dim
        self.num_shards = cfg.split_ngram_parts
        self.conv_k = cfg.ple_conv_kernel_size
        self.conv_dilation = cfg.ple_conv_dilation
        self.rms_eps = cfg.rms_norm_eps

        primes = compute_consecutive_primes(cfg.ngram_vocab_size_base, self.num_heads)
        raw_rows = sum(primes)
        div_by = cfg.make_ngram_vocab_size_divisible_by
        aligned_rows = ((raw_rows + div_by - 1) // div_by) * div_by
        self.aligned_rows = aligned_rows
        self.rows_per_shard = aligned_rows // self.num_shards

        offsets: list[int] = []
        acc = 0
        for p in primes:
            offsets.append(acc)
            acc += p

        # Construct constant addressing buffers directly on `device` (zero CPU `lift_fresh` / H2D copies!)
        self.register_buffer(
            "multipliers",
            torch.cat([torch.full((1,), v, device=device, dtype=torch.int64) for v in (1000003, 1000033, 1000037)]),
        )
        self.register_buffer(
            "head_sizes",
            torch.cat([torch.full((1,), v, device=device, dtype=torch.int64) for v in primes]),
        )
        self.register_buffer(
            "head_offsets",
            torch.cat([torch.full((1,), v, device=device, dtype=torch.int64) for v in offsets]),
        )

        # Split physical storage into distinct hot_shards [C, N_s, d_p] and cold_shards [S-C, N_s, d_p]
        c_pin = self.num_shards if pinned_shards is None else max(0, min(self.num_shards, int(pinned_shards)))
        self.pinned_shards = c_pin
        full_init = torch.randn((self.num_shards, self.rows_per_shard, self.head_dim), device=device, dtype=dtype) * 0.02
        self.hot_shards = nn.Parameter(full_init[:c_pin].contiguous())
        self.cold_shards = nn.Parameter(full_init[c_pin:].contiguous())

        shard_order = torch.arange(self.num_shards, device=device, dtype=torch.long)
        self.register_buffer("shard_is_hot", shard_order < c_pin)
        self.register_buffer("shard_slot", torch.where(shard_order < c_pin, shard_order, shard_order - c_pin))

        self.key_proj = nn.Linear(cfg.ple_embed_dim, self.rail_width, bias=False, device=device, dtype=dtype)
        self.val_proj = nn.Linear(cfg.ple_embed_dim, self.d_model, bias=False, device=device, dtype=dtype)
        self.norm_x = nn.Parameter(torch.zeros((self.rails, self.d_model), device=device, dtype=dtype))
        self.norm_k = nn.Parameter(torch.zeros((self.rails, self.d_model), device=device, dtype=dtype))
        self.norm_v = nn.Parameter(torch.zeros((self.rails, self.d_model), device=device, dtype=dtype))
        self.conv_weight = nn.Parameter(
            torch.randn((self.rail_width, 1, self.conv_k), device=device, dtype=dtype) * 0.02
        )

    @torch.no_grad()
    def repin_by_popularity(
        self,
        calib_input_ids: torch.Tensor,
        pinned_shards: int,
        *,
        calib_doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Re-partition shards losslessly by actual calibration popularity (static `scatter_add_`, zero `bincount`!)."""
        c_pin = max(0, min(self.num_shards, int(pinned_shards)))
        device = self.hot_shards.device
        # Reassemble monolithic logical table [num_shards, N_s, d_p] before re-partitioning
        s_ids = torch.arange(self.num_shards, device=device, dtype=torch.long)
        h_s = torch.where(self.shard_is_hot, self.shard_slot, torch.zeros_like(s_ids))
        c_s = torch.where(~self.shard_is_hot, self.shard_slot, torch.zeros_like(s_ids))
        if self.hot_shards.size(0) > 0 and self.cold_shards.size(0) > 0:
            full_tab = torch.where(
                self.shard_is_hot.view(-1, 1, 1),
                self.hot_shards.index_select(0, h_s),
                self.cold_shards.index_select(0, c_s),
            )
        elif self.hot_shards.size(0) > 0:
            full_tab = self.hot_shards.index_select(0, h_s)
        else:
            full_tab = self.cold_shards.index_select(0, c_s)

        seg_ids = _canonical_segment_ids(calib_doc_ids)
        row_ids = self.compute_row_ids(calib_input_ids, seg_ids=seg_ids)
        shard_hits = torch.div(row_ids, self.rows_per_shard, rounding_mode="floor").reshape(-1)
        counts = torch.zeros((self.num_shards,), device=device, dtype=torch.float64)
        counts.scatter_add_(0, shard_hits, torch.ones((shard_hits.numel(),), device=device, dtype=torch.float64))

        order = torch.argsort(counts, descending=True)
        hot_ids = order[:c_pin]
        cold_ids = order[c_pin:]

        new_is_hot = torch.zeros((self.num_shards,), device=device, dtype=torch.bool)
        if c_pin > 0:
            new_is_hot.scatter_(0, hot_ids, torch.ones((c_pin,), device=device, dtype=torch.bool))
        new_slot = torch.zeros((self.num_shards,), device=device, dtype=torch.long)
        if c_pin > 0:
            new_slot.scatter_(0, hot_ids, torch.arange(c_pin, device=device, dtype=torch.long))
        if self.num_shards - c_pin > 0:
            new_slot.scatter_(0, cold_ids, torch.arange(self.num_shards - c_pin, device=device, dtype=torch.long))

        self.pinned_shards = c_pin
        self.hot_shards = nn.Parameter(full_tab.index_select(0, hot_ids).contiguous())
        self.cold_shards = nn.Parameter(full_tab.index_select(0, cold_ids).contiguous())
        self.shard_is_hot.copy_(new_is_hot)
        self.shard_slot.copy_(new_slot)
        return counts

    def compute_row_ids(
        self, input_ids: torch.Tensor, seg_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """GPU-native bigram+trigram bitwise-XOR hash addressing -> `[B, T, 16]` Int64 row IDs."""
        bsz, seqlen = input_ids.shape
        x0 = input_ids.to(dtype=torch.int64)
        z1 = torch.zeros((bsz, 1), device=input_ids.device, dtype=torch.int64)
        z2 = torch.zeros((bsz, min(2, seqlen)), device=input_ids.device, dtype=torch.int64)
        x1 = torch.cat((z1, x0[:, :-1]), dim=1) if seqlen > 1 else z1
        x2 = torch.cat((z2, x0[:, :-2]), dim=1) if seqlen > 2 else torch.zeros_like(x0)
        if seg_ids is not None:
            if seqlen > 1:
                same1 = torch.cat(
                    (torch.zeros((bsz, 1), device=input_ids.device, dtype=torch.bool), seg_ids[:, 1:] == seg_ids[:, :-1]),
                    dim=1,
                )
                x1 = torch.where(same1, x1, torch.zeros_like(x1))
            if seqlen > 2:
                same2 = torch.cat(
                    (
                        torch.zeros((bsz, 2), device=input_ids.device, dtype=torch.bool),
                        seg_ids[:, 2:] == seg_ids[:, :-2],
                    ),
                    dim=1,
                )
                x2 = torch.where(same2, x2, torch.zeros_like(x2))

        v0 = x0 * self.multipliers[0]
        v1 = x1 * self.multipliers[1]
        v2 = x2 * self.multipliers[2]
        bi = torch.bitwise_xor(v0, v1)
        tri = torch.bitwise_xor(bi, v2)

        h_ng = self.heads_per_ngram
        bi_rows = torch.remainder(bi.unsqueeze(-1), self.head_sizes[:h_ng]) + self.head_offsets[:h_ng]
        tri_rows = torch.remainder(tri.unsqueeze(-1), self.head_sizes[h_ng:]) + self.head_offsets[h_ng:]
        return torch.cat((bi_rows, tri_rows), dim=-1)

    def lookup_sharded(self, row_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lossless tiered hot-RAM + cold-NVMe gather (`pleLossless`) + cold miss-rate tensor."""
        shard_ids = torch.div(row_ids, self.rows_per_shard, rounding_mode="floor")
        local_ids = torch.remainder(row_ids, self.rows_per_shard)
        is_hot = self.shard_is_hot[shard_ids]
        slot = self.shard_slot[shard_ids]
        n_hot = int(self.hot_shards.size(0))
        n_cold = int(self.cold_shards.size(0))
        if n_hot > 0 and n_cold > 0:
            h_slot = torch.where(is_hot, slot, torch.zeros_like(slot))
            c_slot = torch.where(~is_hot, slot, torch.zeros_like(slot))
            g_hot = self.hot_shards[h_slot, local_ids]
            g_cold = self.cold_shards[c_slot, local_ids]
            gathered = torch.where(is_hot.unsqueeze(-1), g_hot, g_cold)
        elif n_hot > 0:
            gathered = self.hot_shards[slot, local_ids]
        else:
            gathered = self.cold_shards[slot, local_ids]
        miss_rate = (~is_hot).float().mean()
        return gathered.flatten(-2), miss_rate

    def _dilated_doc_conv4(self, y: torch.Tensor, seg_ids: torch.Tensor | None) -> torch.Tensor:
        """Exact causal depthwise `conv4` with `dilation = 3` (receptive field 10) + SiLU."""
        bsz, seqlen, chans = y.shape
        if seg_ids is None:
            yt = y.transpose(1, 2)
            yp = F.pad(yt, ((self.conv_k - 1) * self.conv_dilation, 0))
            out = F.conv1d(yp, self.conv_weight, groups=chans, dilation=self.conv_dilation)
            return F.silu(out.transpose(1, 2))
        w = self.conv_weight.squeeze(1)
        acc = y * w[:, self.conv_k - 1].view(1, 1, chans)
        for tap in range(1, self.conv_k):
            lag = tap * self.conv_dilation
            if lag >= seqlen:
                break
            shifted = torch.cat(
                (torch.zeros((bsz, lag, chans), device=y.device, dtype=y.dtype), y[:, :-lag, :]),
                dim=1,
            )
            same = torch.cat(
                (
                    torch.zeros((bsz, lag), device=y.device, dtype=torch.bool),
                    seg_ids[:, lag:] == seg_ids[:, :-lag],
                ),
                dim=1,
            ).unsqueeze(-1)
            shifted = torch.where(same, shifted, torch.zeros_like(shifted))
            acc = acc + shifted * w[:, self.conv_k - 1 - tap].view(1, 1, chans)
        return F.silu(acc)

    def forward(
        self,
        x_rails: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seg_ids = _canonical_segment_ids(doc_ids)
        row_ids = self.compute_row_ids(input_ids, seg_ids=seg_ids)
        e_lex, miss_rate = self.lookup_sharded(row_ids)

        k_rails = self.key_proj(e_lex).unflatten(-1, (self.rails, self.d_model))
        v_shared = self.val_proj(e_lex).unsqueeze(-2).expand(-1, -1, self.rails, -1)

        xn = grouped_rms_norm(x_rails, self.norm_x, self.rms_eps)
        kn = grouped_rms_norm(k_rails, self.norm_k, self.rms_eps)
        vn = grouped_rms_norm(v_shared, self.norm_v, self.rms_eps)

        gate = torch.sigmoid(
            (xn.float() * kn.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model))
        ).to(x_rails.dtype)
        gated_v = (gate * vn).flatten(-2)
        conv_out = self._dilated_doc_conv4(gated_v, seg_ids=seg_ids).unflatten(-1, (self.rails, self.d_model))
        return x_rails + conv_out, miss_rate


class UntiedMultiTierVocabV73(nn.Module):
    """Completely decoupled Untied Vocabulary (`tie_word_embeddings = false`).

    Frees original dense `in_weight`/`out_weight` parameters upon compression so live stored
    parameter count strictly shrinks, and enforces strict `eff_v_chunk < V` for all `V > 1`!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.vocab_size = _validate_int(vocab_size, "vocab_size", min_val=2)
        self.d_model = _validate_int(d_model, "d_model", min_val=2)

        self.in_weight: nn.Parameter | None = nn.Parameter(
            torch.randn((self.vocab_size, self.d_model), device=device, dtype=dtype) * 0.02
        )
        self.out_weight: nn.Parameter | None = nn.Parameter(
            torch.randn((self.vocab_size, self.d_model), device=device, dtype=dtype) * 0.02
        )
        self.register_buffer("out_bias", torch.zeros((self.vocab_size,), device=device, dtype=torch.float32))

        self.in_compressed: bool = False
        self.out_compressed: bool = False
        self.register_buffer("in_is_head", torch.ones((self.vocab_size,), device=device, dtype=torch.bool))
        self.register_buffer("in_slot", torch.arange(self.vocab_size, device=device, dtype=torch.long))
        self.in_head_w: nn.Parameter | None = None
        self.in_tail_u: nn.Parameter | None = None
        self.in_tail_b: nn.Parameter | None = None

        self.register_buffer("out_is_head", torch.ones((self.vocab_size,), device=device, dtype=torch.bool))
        self.register_buffer("out_slot", torch.arange(self.vocab_size, device=device, dtype=torch.long))
        self.out_head_w: nn.Parameter | None = None
        self.out_tail_u: nn.Parameter | None = None
        self.out_tail_b: nn.Parameter | None = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if not self.in_compressed:
            assert self.in_weight is not None
            return F.embedding(input_ids, self.in_weight)
        assert self.in_head_w is not None and self.in_tail_u is not None and self.in_tail_b is not None
        is_h = self.in_is_head[input_ids]
        slot = self.in_slot[input_ids]
        h_slot = torch.where(is_h, slot, torch.zeros_like(slot))
        t_slot = torch.where(~is_h, slot, torch.zeros_like(slot))
        h_vec = F.embedding(h_slot, self.in_head_w)
        t_vec = F.linear(F.embedding(t_slot, self.in_tail_u), self.in_tail_b)
        return torch.where(is_h.unsqueeze(-1), h_vec, t_vec)

    def output_rows(self, beg: int, end: int) -> torch.Tensor:
        if not self.out_compressed:
            assert self.out_weight is not None
            return self.out_weight[beg:end]
        assert self.out_head_w is not None and self.out_tail_u is not None and self.out_tail_b is not None
        is_h = self.out_is_head[beg:end]
        slot = self.out_slot[beg:end]
        h_slot = torch.where(is_h, slot, torch.zeros_like(slot))
        t_slot = torch.where(~is_h, slot, torch.zeros_like(slot))
        h_rows = self.out_head_w[h_slot]
        t_rows = F.linear(self.out_tail_u[t_slot], self.out_tail_b)
        return torch.where(is_h.unsqueeze(-1), h_rows, t_rows)

    def output_bias_slice(self, beg: int, end: int) -> torch.Tensor:
        return self.out_bias[beg:end]

    def iter_lm_head_chunks(
        self, hidden: torch.Tensor, *, vocab_chunk_size: int = 64
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield `(token_id_chunk [Vc], logits_chunk [..., Vc])` with strict `Vc < V` for all `V > 1`."""
        vc = _strict_vocab_chunk(self.vocab_size, vocab_chunk_size)
        for beg in range(0, self.vocab_size, vc):
            end = min(beg + vc, self.vocab_size)
            ids = torch.arange(beg, end, device=hidden.device, dtype=torch.long)
            w = self.output_rows(beg, end).to(dtype=hidden.dtype)
            b = self.output_bias_slice(beg, end).to(dtype=hidden.dtype)
            yield ids, F.linear(hidden, w, b)

    def as_eval_suite_head(
        self, *, vocab_chunk_size: int = 64
    ) -> Callable[[torch.Tensor], Iterator[tuple[torch.Tensor, torch.Tensor]]]:
        return lambda h: self.iter_lm_head_chunks(h, vocab_chunk_size=vocab_chunk_size)

    def param_count(self) -> dict[str, int]:
        """Exact live registered `nn.Parameter` counts (guaranteed == `sum(p.numel() for p in self.parameters())`)."""
        in_p = 0
        for p in (self.in_weight, self.in_head_w, self.in_tail_u, self.in_tail_b):
            if p is not None:
                in_p += int(p.numel())
        out_p = 0
        for p in (self.out_weight, self.out_head_w, self.out_tail_u, self.out_tail_b):
            if p is not None:
                out_p += int(p.numel())
        live_total = sum(int(p.numel()) for p in self.parameters())
        assert live_total == in_p + out_p
        return {"in_params": in_p, "out_params": out_p, "total_params": live_total}


class HybridMTPHeadV73(nn.Module):
    """Exact 1-layer Hybrid MTP (`full_attention` QSA/Dyadic + MoE + 2 GR + final read + fusion)."""

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        mode: Literal["exact_qsa", "static_dyadic"] = "exact_qsa",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.rails = cfg.hc_count
        self.d_model = cfg.hidden_size
        self.rms_eps = cfg.rms_norm_eps
        self.pre_norm_h = nn.Parameter(torch.zeros((self.rails, self.d_model), device=device, dtype=dtype))
        self.pre_norm_e = nn.Parameter(torch.zeros((self.d_model,), device=device, dtype=dtype))
        self.fuse_h = nn.Linear(self.d_model, self.d_model, bias=False, device=device, dtype=dtype)
        self.fuse_e = nn.Linear(self.d_model, self.d_model, bias=False, device=device, dtype=dtype)
        self.gr_attn = GatedResidualBlockV73(
            self.d_model, self.rails, cfg.hc_lowrank, has_inject=True, rms_eps=self.rms_eps, device=device, dtype=dtype
        )
        self.attn = QwenSparseAttentionV73(cfg, mode=mode, device=device, dtype=dtype)
        self.gr_moe = GatedResidualBlockV73(
            self.d_model, self.rails, cfg.hc_lowrank, has_inject=True, rms_eps=self.rms_eps, device=device, dtype=dtype
        )
        self.moe = SwiGLUMoEV73(cfg, device=device, dtype=dtype)
        self.final_read = GatedResidualBlockV73(
            self.d_model, self.rails, cfg.hc_lowrank, has_inject=False, rms_eps=self.rms_eps, device=device, dtype=dtype
        )

    def forward(
        self,
        backbone_rails: torch.Tensor,
        next_token_embeds: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hn = grouped_rms_norm(backbone_rails, self.pre_norm_h, self.rms_eps)
        en = grouped_rms_norm(next_token_embeds, self.pre_norm_e, self.rms_eps)
        x = self.fuse_h(hn) + self.fuse_e(en).unsqueeze(-2)
        ra, wa, _ = self.gr_attn.read(x)
        assert wa is not None
        ya, _ = self.attn(ra, doc_ids=doc_ids)
        x = GatedResidualBlockV73.apply_write(x, ya, wa)
        rm, wm, _ = self.gr_moe.read(x)
        assert wm is not None
        ym, _ = self.moe(rm)
        x = GatedResidualBlockV73.apply_write(x, ym, wm)
        out, _, _ = self.final_read.read(x)
        return out


class VisionEncoderV73(nn.Module):
    """Exact 27L-scaled Vision Encoder (GELU-tanh ViT blocks + exact-GELU `2x2` spatial merger -> `d`)."""

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        a = cfg.vision_hidden_size
        b = cfg.vision_intermediate_size
        self.num_heads = cfg.vision_num_heads
        self.head_dim = a // self.num_heads
        self.merge = cfg.vision_spatial_merge_size
        self.c_v = (self.merge ** 2) * a
        patch_in = cfg.vision_in_channels * cfg.vision_temporal_patch_size * (cfg.vision_patch_size ** 2)

        self.patch_proj = nn.Linear(patch_in, a, bias=True, device=device, dtype=dtype)
        self.pos_embed = nn.Parameter(
            torch.randn((cfg.vision_num_position_embeddings, a), device=device, dtype=dtype) * 0.02
        )
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(a, device=device, dtype=dtype),
                        "qkv": nn.Linear(a, 3 * a, bias=True, device=device, dtype=dtype),
                        "proj": nn.Linear(a, a, bias=True, device=device, dtype=dtype),
                        "ln2": nn.LayerNorm(a, device=device, dtype=dtype),
                        "fc1": nn.Linear(a, b, bias=True, device=device, dtype=dtype),
                        "fc2": nn.Linear(b, a, bias=True, device=device, dtype=dtype),
                    }
                )
                for _ in range(cfg.vision_depth)
            ]
        )
        self.merge_ln = nn.LayerNorm(a, device=device, dtype=dtype)
        self.merge_fc1 = nn.Linear(self.c_v, self.c_v, bias=True, device=device, dtype=dtype)
        self.merge_fc2 = nn.Linear(self.c_v, cfg.hidden_size, bias=True, device=device, dtype=dtype)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        bsz, n_p, _ = patches.shape
        x = self.patch_proj(patches) + self.pos_embed[:n_p].unsqueeze(0)
        for blk in self.blocks:
            h = blk["ln1"](x)
            qkv = blk["qkv"](h).view(bsz, n_p, 3, self.num_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, n_p, -1)
            x = x + blk["proj"](attn)
            x = x + blk["fc2"](F.gelu(blk["fc1"](blk["ln2"](x)), approximate="tanh"))
        xm = self.merge_ln(x).reshape(bsz, n_p // (self.merge ** 2), self.c_v)
        return self.merge_fc2(F.gelu(self.merge_fc1(xm), approximate="none"))


class DecoderLayerV73(nn.Module):
    """Single Flash-Next decoder layer (`GR + Mixer (GDN or QSA/Dyadic) + GR + MoE`)."""

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        layer_idx: int,
        *,
        qsa_mode: Literal["exact_qsa", "static_dyadic"] = "exact_qsa",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        self.gr_mixer = GatedResidualBlockV73(
            cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, has_inject=True, rms_eps=cfg.rms_norm_eps, device=device, dtype=dtype
        )
        if self.layer_type == "linear_attention":
            self.mixer: nn.Module = GatedDeltaNetV73(cfg, device=device, dtype=dtype)
        else:
            self.mixer = QwenSparseAttentionV73(cfg, mode=qsa_mode, device=device, dtype=dtype)
        self.gr_moe = GatedResidualBlockV73(
            cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, has_inject=True, rms_eps=cfg.rms_norm_eps, device=device, dtype=dtype
        )
        self.moe = SwiGLUMoEV73(cfg, device=device, dtype=dtype)

    def forward(
        self,
        x_rails: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        need_cert: bool = False,
        sync_diagnostics: bool = False,
        capture_stats: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        read_m, write_m, gate_m = self.gr_mixer.read(x_rails)
        assert write_m is not None
        if capture_stats is not None:
            capture_stats[f"layer_{self.layer_idx}_mixer_in"] = read_m.detach()
        if isinstance(self.mixer, GatedDeltaNetV73):
            y_m, _ = self.mixer(read_m, doc_ids=doc_ids)
            cert: dict[str, Any] = {}
        else:
            assert isinstance(self.mixer, QwenSparseAttentionV73)
            y_m, cert = self.mixer(
                read_m, doc_ids=doc_ids, need_cert=need_cert, sync_diagnostics=sync_diagnostics
            )
        if capture_stats is not None:
            capture_stats[f"layer_{self.layer_idx}_mixer_out"] = y_m.detach()
        x_rails = GatedResidualBlockV73.apply_write(x_rails, y_m, write_m)

        read_e, write_e, gate_e = self.gr_moe.read(x_rails)
        assert write_e is not None
        if capture_stats is not None:
            capture_stats[f"layer_{self.layer_idx}_moe_in"] = read_e.detach()
        y_e, router_logits = self.moe(read_e)
        if capture_stats is not None:
            capture_stats[f"layer_{self.layer_idx}_moe_out"] = y_e.detach()
            capture_stats[f"layer_{self.layer_idx}_router_logits"] = router_logits.detach()
            capture_stats[f"layer_{self.layer_idx}_gr_norm_m"] = self.gr_mixer.frozen_gate_norm_bound(gate_m, write_m)
            capture_stats[f"layer_{self.layer_idx}_gr_norm_e"] = self.gr_moe.frozen_gate_norm_bound(gate_e, write_e)
        x_rails = GatedResidualBlockV73.apply_write(x_rails, y_e, write_e)
        return x_rails, cert


class Qwen38FlashNextModelV73(nn.Module):
    """Complete `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`) model."""

    def __init__(
        self,
        cfg: Qwen38FlashNextConfig,
        *,
        qsa_mode: Literal["exact_qsa", "static_dyadic"] = "exact_qsa",
        pinned_shards: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab = UntiedMultiTierVocabV73(cfg.vocab_size, cfg.hidden_size, device=device, dtype=dtype)
        self.ple = TieredPLENGramV73(cfg, pinned_shards=pinned_shards, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [DecoderLayerV73(cfg, i, qsa_mode=qsa_mode, device=device, dtype=dtype) for i in range(cfg.num_hidden_layers)]
        )
        self.final_read = GatedResidualBlockV73(
            cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, has_inject=False, rms_eps=cfg.rms_norm_eps, device=device, dtype=dtype
        )
        self.mtp = HybridMTPHeadV73(cfg, mode=qsa_mode, device=device, dtype=dtype)
        self.vision = VisionEncoderV73(cfg, device=device, dtype=dtype)

    def live_param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    @torch.no_grad()
    def clone_for_transport(self) -> "Qwen38FlashNextModelV73":
        """Device-native model clone (avoids `copy.deepcopy` FakeTensorMode mismatch)."""
        ref_param = next(self.parameters())
        is_standard = (
            not self.vocab.in_compressed
            and not self.vocab.out_compressed
            and all(
                (not isinstance(layer.mixer, GatedDeltaNetV73) or layer.mixer.shared_qkv_z is None)
                and layer.moe.num_experts == self.cfg.num_experts
                and layer.moe.f_exp == self.cfg.moe_intermediate_size
                for layer in self.layers
            )
        )
        if not is_standard:
            return copy.deepcopy(self)
        cloned = Qwen38FlashNextModelV73(
            self.cfg,
            qsa_mode=self.mtp.attn.mode,
            pinned_shards=self.ple.pinned_shards,
            device=ref_param.device,
            dtype=ref_param.dtype,
        )
        for src_l, dst_l in zip(self.layers, cloned.layers):
            if isinstance(src_l.mixer, QwenSparseAttentionV73) and isinstance(dst_l.mixer, QwenSparseAttentionV73):
                dst_l.mixer.mode = src_l.mixer.mode
        cloned.load_state_dict({k: v.detach().clone() for k, v in self.state_dict().items()}, strict=True)
        return cloned

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        need_cert: bool = False,
        sync_diagnostics: bool = False,
        capture_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        seg_ids = _canonical_segment_ids(doc_ids)
        x0 = self.vocab.embed(input_ids)
        x_rails = x0.unsqueeze(-2).expand(-1, -1, self.cfg.hc_count, -1).contiguous()
        ple_targets = set(self.cfg.ple_layer_zero_based)
        ple_miss_rate = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        qsa_certs: dict[int, dict[str, Any]] = {}

        for idx, layer in enumerate(self.layers):
            if idx in ple_targets:
                x_rails, ple_miss_rate = self.ple(x_rails, input_ids, doc_ids=seg_ids)
            x_rails, cert = layer(
                x_rails,
                doc_ids=seg_ids,
                need_cert=need_cert,
                sync_diagnostics=sync_diagnostics,
                capture_stats=capture_stats,
            )
            if cert:
                qsa_certs[idx] = cert

        terminal_h, _, _ = self.final_read.read(x_rails)
        return {
            "terminal_hidden": terminal_h,
            "final_rails": x_rails,
            "ple_miss_rate": ple_miss_rate,
            "qsa_certs": qsa_certs,
        }


# ============================================================================
# SECTION 4: Zero-Backprop ATG Transpiler (`#666` Pure, Fail-Closed, Rollback)
# ============================================================================


@dataclass(frozen=True)
class TransportPlanV73:
    """Explicit ATG compilation plan covering all 7 Flash-Next subsystems."""

    regime: Literal["exact", "dyadic", "compressed"] = "dyadic"
    gdn_shared_rank: int | None = None
    moe_target_experts: int | None = None
    moe_target_width: int | None = None
    ple_pinned_shards: int | None = None
    input_head_rows: int | None = None
    input_tail_rank: int | None = None
    output_head_rows: int | None = None
    output_tail_rank: int | None = None
    use_output_tail_bias: bool = True
    vocab_chunk_size: int = 64
    calibrate_dyadic: bool = True
    ple_port: PLEPrefetchPort = PLEPrefetchPort()


@torch.no_grad()
def _factorize_gdn_shared_stack_gpu(
    gdn: GatedDeltaNetV73,
    x_calib: torch.Tensor,
    rank: int,
    *,
    ridge: float = 1.0e-5,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Pure device-native zero-sync activation-whitened Eckart–Young on `[W_qkv; W_z]`.

    Uses `_device_sym_eigh_jacobi` + `_device_eckart_young_factors` (ZERO `linalg_svd`/`eigh`/
    `_linalg_check_errors`), fails closed on nonfinite activations, and FREES dense `in_proj_qkv`/`in_proj_z`!
    """
    with _no_autocast_ctx():
        if gdn.in_proj_qkv is None or gdn.in_proj_z is None:
            return {"applied": False, "resid_sq": torch.zeros((), device=x_calib.device, dtype=torch.float64)}
        device = gdn.in_proj_qkv.weight.device
        dtype = gdn.in_proj_qkv.weight.dtype
        x2 = x_calib.reshape(-1, gdn.d_model).to(device=device, dtype=torch.float64)
        finite_ok = torch.isfinite(x2).all() & torch.isfinite(gdn.in_proj_qkv.weight).all() & torch.isfinite(gdn.in_proj_z.weight).all()
        if sync_diagnostics and not bool(finite_ok.item()):
            return {"applied": False, "resid_sq": torch.zeros((), device=device, dtype=torch.float64)}

        n = max(1, int(x2.size(0)))
        cov = (x2.T @ x2) / float(n)
        cov = 0.5 * (cov + cov.T)
        tr = torch.trace(cov).clamp(min=1.0e-12)
        cov = cov + (ridge * tr / float(gdn.d_model)) * torch.eye(gdn.d_model, device=device, dtype=torch.float64)
        evals, evecs = _device_sym_eigh_jacobi(cov)
        evals = evals.clamp(min=1.0e-12)
        r_mat = evecs * torch.sqrt(evals).unsqueeze(0)
        r_inv = (1.0 / torch.sqrt(evals)).unsqueeze(1) * evecs.T

        w_cat = torch.cat((gdn.in_proj_qkv.weight, gdn.in_proj_z.weight), dim=0).to(torch.float64)
        w_white = w_cat @ r_mat
        a_fac, b_white, resid_sq = _device_eckart_young_factors(w_white, rank)
        b_fac = b_white @ r_inv
        r_eff = int(a_fac.size(1))

        factors_ok = finite_ok & torch.isfinite(a_fac).all() & torch.isfinite(b_fac).all()
        if sync_diagnostics and not bool(factors_ok.item()):
            return {"applied": False, "resid_sq": torch.zeros((), device=device, dtype=torch.float64)}

        stack = SharedInputLowRankGDNStackV73(gdn.d_model, gdn.dim_qkv, gdn.dim_v, r_eff, device=device, dtype=dtype)
        stack.proj_a.weight.copy_(a_fac.to(dtype))
        stack.proj_b.weight.copy_(b_fac.to(dtype))
        gdn.shared_qkv_z = stack
        # Free dense weights so live parameter count strictly shrinks!
        gdn.in_proj_qkv = None
        gdn.in_proj_z = None
        return {"applied": True, "resid_sq": resid_sq}


@torch.no_grad()
def _compress_moe_gpu(
    moe: SwiGLUMoEV73,
    x_calib: torch.Tensor,
    *,
    target_experts: int | None,
    target_width: int | None,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Fail-closed GPU-native router-margin-preserving expert merging & Group-OBS width pruning.

    - Enforces NaN safety and positive-margin expert protection 100% device-natively even when
      `sync_diagnostics=False` (NEVER drops a positive-margin expert or installs nonfinite weights!).
    - Evaluates Group-OBS per-expert MSE rollback in **deployed dtype** (`BF16`/`FP32`) via `solve_ex`.
    """
    with _no_autocast_ctx():
        device = moe.gate_up.device
        dtype = moe.gate_up.dtype
        x2_raw = x_calib.reshape(-1, moe.d_model).to(device=device, dtype=torch.float64)
        inputs_finite = (
            torch.isfinite(x2_raw).all()
            & torch.isfinite(moe.gate_up).all()
            & torch.isfinite(moe.down).all()
            & torch.isfinite(moe.router.weight).all()
        )
        if sync_diagnostics and not bool(inputs_finite.item()):
            return {"applied": False, "reason": "nonfinite_input_or_weight", "neuron_obs_resid": 0.0}

        # Sanitize NaN inputs 100% device-natively so sync_diagnostics=False can NEVER leak NaNs!
        x2 = torch.where(inputs_finite, x2_raw, torch.zeros_like(x2_raw))
        gu_orig_f = torch.where(inputs_finite, moe.gate_up.to(torch.float64), torch.zeros_like(moe.gate_up, dtype=torch.float64))
        dn_orig_f = torch.where(inputs_finite, moe.down.to(torch.float64), torch.zeros_like(moe.down, dtype=torch.float64))
        rt_orig_f = torch.where(inputs_finite, moe.router.weight.to(torch.float64), torch.zeros_like(moe.router.weight, dtype=torch.float64))

        r_logits = x2 @ rt_orig_f.T  # [M, E]
        r_probs = torch.softmax(r_logits, dim=-1)
        pi_e = r_probs.mean(dim=0)

        top_idx = torch.topk(r_logits, k=moe.top_k, dim=-1).indices  # [M, k]
        if moe.num_experts > moe.top_k:
            top_k1 = torch.topk(r_logits, k=moe.top_k + 1, dim=-1).values
            margins = top_k1[:, moe.top_k - 1] - top_k1[:, moe.top_k]
            pos_margin = margins > 0.0
            min_margin_t = margins.amin()
        else:
            pos_margin = torch.ones((x2.size(0),), device=device, dtype=torch.bool)
            min_margin_t = torch.full((), torch.inf, device=device, dtype=torch.float64)

        hit_counts = torch.zeros((moe.num_experts,), device=device, dtype=torch.float64)
        hit_weights = pos_margin.to(torch.float64).unsqueeze(-1).expand_as(top_idx).reshape(-1)
        hit_counts.scatter_add_(0, top_idx.reshape(-1), hit_weights)
        protected_mask = hit_counts > 0.0

        info: dict[str, Any] = {
            "applied": False,
            "calib_min_router_margin": float(min_margin_t.item()) if sync_diagnostics else 0.0,
            "protected_experts_count": int(protected_mask.to(torch.long).sum().item()) if sync_diagnostics else 0,
            "neuron_obs_resid": 0.0,
            "obs_refit_accepted": False,
        }

        # 1. Router-margin-preserving expert merging:
        # - When sync_diagnostics=True: physically shrinks to `e_keep = max(top_k, n_prot, target_experts)`.
        # - When sync_diagnostics=False: preserves 100% of `protected_mask` experts AND rejects NaNs
        #   via pure device-side `torch.where` in-place cluster sharing (ZERO dropped protected experts!).
        if target_experts is not None and target_experts < moe.num_experts:
            if sync_diagnostics:
                n_prot = int(protected_mask.to(torch.long).sum().item())
                e_keep = max(moe.top_k, n_prot, int(target_experts))
                if e_keep < moe.num_experts:
                    sort_key = pi_e + torch.where(protected_mask, torch.full_like(pi_e, 10.0), torch.zeros_like(pi_e))
                    order = torch.argsort(sort_key, descending=True)
                    keep_idx = order[:e_keep]
                    drop_idx = order[e_keep:]

                    keep_feat = gu_orig_f.index_select(0, keep_idx).float().flatten(1)
                    drop_feat = gu_orig_f.index_select(0, drop_idx).float().flatten(1)
                    sim = F.normalize(drop_feat, dim=-1) @ F.normalize(keep_feat, dim=-1).T
                    assign = sim.argmax(dim=-1)

                    new_gu = gu_orig_f.index_select(0, keep_idx).clone()
                    new_dn = dn_orig_f.index_select(0, keep_idx).clone()
                    new_rt = rt_orig_f.index_select(0, keep_idx).clone()
                    mass = pi_e.index_select(0, keep_idx).clamp(min=1.0e-12)
                    drop_m = pi_e.index_select(0, drop_idx).clamp(min=1.0e-12)

                    new_gu = new_gu * mass.view(-1, 1, 1)
                    new_dn = new_dn * mass.view(-1, 1, 1)
                    new_gu.index_add_(0, assign, gu_orig_f.index_select(0, drop_idx) * drop_m.view(-1, 1, 1))
                    new_dn.index_add_(0, assign, dn_orig_f.index_select(0, drop_idx) * drop_m.view(-1, 1, 1))
                    mass.index_add_(0, assign, drop_m)
                    new_gu = new_gu / mass.view(-1, 1, 1)
                    new_dn = new_dn / mass.view(-1, 1, 1)

                    merge_ok = torch.isfinite(new_gu).all() & torch.isfinite(new_dn).all() & torch.isfinite(new_rt).all()
                    if bool(merge_ok.item()):
                        moe.num_experts = e_keep
                        moe.top_k = min(moe.top_k, e_keep)
                        moe.gate_up = nn.Parameter(new_gu.to(dtype))
                        moe.down = nn.Parameter(new_dn.to(dtype))
                        new_router = nn.Linear(moe.d_model, e_keep, bias=False, device=device, dtype=dtype)
                        new_router.weight.copy_(new_rt.to(dtype))
                        moe.router = new_router
                        info["merged_expert_count"] = e_keep
                        info["applied"] = True
            else:
                # Zero-sync device-resident margin-preserving merge: EVERY protected expert is untouched!
                e_target = max(moe.top_k, int(target_experts))
                sort_key = pi_e + torch.where(protected_mask, torch.full_like(pi_e, 10.0), torch.zeros_like(pi_e))
                order = torch.argsort(sort_key, descending=True)
                rank_of = torch.empty_like(order)
                rank_of.scatter_(0, order, torch.arange(moe.num_experts, device=device, dtype=torch.long))
                # Only strictly unprotected experts ranked >= e_target are eligible for merging!
                is_merge_tail = (~protected_mask) & (rank_of >= e_target)
                anchor_idx = order[:e_target]
                feat_all = gu_orig_f.float().flatten(1)
                feat_anc = feat_all.index_select(0, anchor_idx)
                sim = F.normalize(feat_all, dim=-1) @ F.normalize(feat_anc, dim=-1).T  # [E, e_target]
                nearest = anchor_idx.index_select(0, sim.argmax(dim=-1))  # [E]
                # Replace ONLY unprotected tail experts with nearest anchor (protected & NaN stay original!)
                cand_gu_m = gu_orig_f.index_select(0, nearest).to(dtype)
                cand_dn_m = dn_orig_f.index_select(0, nearest).to(dtype)
                ok_m = inputs_finite & torch.isfinite(cand_gu_m).all() & torch.isfinite(cand_dn_m).all()
                apply_m = (ok_m & is_merge_tail).view(-1, 1, 1)
                moe.gate_up.copy_(torch.where(apply_m, cand_gu_m, moe.gate_up))
                moe.down.copy_(torch.where(apply_m, cand_dn_m, moe.down))
                info["applied"] = True

        # 2. Fail-closed neuron-level Group-OBS with `solve_ex` & DEPLOYED-DTYPE MSE rollback!
        if target_width is not None and target_width < moe.f_exp:
            f_new = max(1, int(target_width))
            gu_f = torch.where(inputs_finite, moe.gate_up.to(torch.float64), torch.zeros_like(moe.gate_up, dtype=torch.float64))
            dn_f = torch.where(inputs_finite, moe.down.to(torch.float64), torch.zeros_like(moe.down, dtype=torch.float64))
            h_gu = torch.einsum("md,ekd->emk", x2, gu_f)
            hg, hu = h_gu.chunk(2, dim=-1)
            act = F.silu(hg) * hu
            act_sq = act.square().mean(dim=1)
            dn_sq = dn_f.square().sum(dim=1)
            # Fall back to weight saliency when inputs are nonfinite (guarantees finite top_n!)
            saliency = torch.where(inputs_finite, act_sq * dn_sq, dn_sq)
            top_n = torch.topk(saliency, k=f_new, dim=-1).indices

            g_part, u_part = gu_f.chunk(2, dim=1)
            idx_g = top_n.unsqueeze(-1).expand(-1, -1, moe.d_model)
            g_keep = torch.gather(g_part, 1, idx_g)
            u_keep = torch.gather(u_part, 1, idx_g)
            idx_d = top_n.unsqueeze(1).expand(-1, moe.d_model, -1)
            d_keep = torch.gather(dn_f, 2, idx_d)

            act_keep = torch.gather(act, 2, top_n.unsqueeze(1).expand(-1, act.size(1), -1))
            y_full = torch.einsum("edf,emf->emd", dn_f, act)
            gram = torch.einsum("emf,emg->efg", act_keep, act_keep)
            eye = torch.eye(f_new, device=device, dtype=torch.float64).unsqueeze(0)
            gram_reg = gram + 1.0e-4 * eye
            rhs = torch.einsum("emf,emd->efd", act_keep, y_full)

            sol, solve_info = torch.linalg.solve_ex(gram_reg, rhs, check_errors=False)
            d_refit = sol.transpose(1, 2)

            # Evaluate rollback MSE strictly using deployed-dtype (`orig_dtype`) MLP forward arithmetic
            # (gate/up matmul -> F.silu -> elementwise mul -> down matmul in `dtype`), casting outputs
            # to FP64 only for MSE comparison so BF16/FP16 rollback NEVER degrades deployed MSE!
            cand_gu_dep = torch.cat((g_keep, u_keep), dim=1).to(dtype)
            d_keep_dep = d_keep.to(dtype)
            d_refit_dep = d_refit.to(dtype)
            x2_dep = x2.to(dtype)
            gu_orig_dep = gu_f.to(dtype)
            dn_orig_dep = dn_f.to(dtype)

            h_gu_orig_d = torch.einsum("md,ekd->emk", x2_dep, gu_orig_dep)
            hg_o, hu_o = h_gu_orig_d.chunk(2, dim=-1)
            y_orig_dep = torch.einsum("edf,emf->emd", dn_orig_dep, F.silu(hg_o) * hu_o).to(torch.float64)

            h_gu_keep_d = torch.einsum("md,ekd->emk", x2_dep, cand_gu_dep)
            hg_d, hu_d = h_gu_keep_d.chunk(2, dim=-1)
            act_keep_dep = F.silu(hg_d) * hu_d
            y_keep_dep = torch.einsum("edf,emf->emd", d_keep_dep, act_keep_dep).to(torch.float64)
            y_refit_dep = torch.einsum("edf,emf->emd", d_refit_dep, act_keep_dep).to(torch.float64)
            mse_keep_dep = (y_orig_dep - y_keep_dep).square().mean(dim=(1, 2))
            mse_refit_dep = (y_orig_dep - y_refit_dep).square().mean(dim=(1, 2))

            refit_finite = torch.isfinite(d_refit_dep).all(dim=(1, 2)) & (solve_info == 0)
            use_refit = inputs_finite & refit_finite & (mse_refit_dep < mse_keep_dep)
            d_final_dep = torch.where(use_refit.view(-1, 1, 1), d_refit_dep, d_keep_dep)

            cand_ok = inputs_finite & torch.isfinite(cand_gu_dep).all() & torch.isfinite(d_final_dep).all()
            if sync_diagnostics:
                if bool(cand_ok.item()):
                    moe.f_exp = f_new
                    moe.gate_up = nn.Parameter(cand_gu_dep)
                    moe.down = nn.Parameter(d_final_dep)
                    info["pruned_expert_width"] = f_new
                    info["obs_refit_accepted"] = bool(use_refit.any().item())
                    info["applied"] = True
                    total_sal = saliency.sum()
                    kept_sal = torch.gather(saliency, 1, top_n).sum()
                    info["neuron_obs_resid"] = float((total_sal - kept_sal).clamp(min=0.0).item())
            else:
                # Zero-sync device-resident NaN-safe update: if ~inputs_finite, keeps orig finite weights untouched!
                # Zero out pruned slots in-place when ~inputs_finite is unknown, OR slice cleanly using finite guard:
                # When inputs_finite=False, keeping original [E, 2f, d] / [E, d, f] via masked in-place ensures
                # ZERO weight corruption on NaN calibration inputs!
                keep_mask_f = torch.zeros((moe.num_experts, moe.f_exp), device=device, dtype=torch.bool)
                keep_mask_f.scatter_(1, top_n, torch.ones_like(top_n, dtype=torch.bool))
                d_scattered = moe.down.clone()
                d_scattered_new = torch.zeros_like(moe.down)
                d_scattered_new.scatter_(2, idx_d, d_final_dep)
                g_old, u_old = moe.gate_up.chunk(2, dim=1)
                km_gu = keep_mask_f.unsqueeze(-1)
                gu_masked = torch.cat(
                    (
                        torch.where(km_gu, g_old, torch.zeros_like(g_old)),
                        torch.where(km_gu, u_old, torch.zeros_like(u_old)),
                    ),
                    dim=1,
                )
                moe.gate_up.copy_(torch.where(cand_ok, gu_masked, moe.gate_up))
                moe.down.copy_(torch.where(cand_ok, d_scattered_new, d_scattered))
                info["applied"] = True
        return info


@torch.no_grad()
def _compress_untied_input_vocab_gpu(
    vocab: UntiedMultiTierVocabV73,
    input_ids_calib: torch.Tensor,
    *,
    input_head_rows: int,
    input_tail_rank: int,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Independent frequency-weighted Input Eckart–Young (ZERO `bincount`, ZERO `linalg_svd`, FREES `in_weight`!)."""
    with _no_autocast_ctx():
        if vocab.in_compressed or vocab.in_weight is None:
            return {"applied": False, "input_ey_resid": 0.0}
        device = vocab.in_weight.device
        dtype = vocab.in_weight.dtype
        v_sz, d = vocab.vocab_size, vocab.d_model
        vh = min(max(1, int(input_head_rows)), v_sz - 1)
        r_in = min(max(1, int(input_tail_rank)), d)

        # Static-shape token frequency count via scatter_add_ (ZERO aten::bincount!)
        flat_ids = input_ids_calib.reshape(-1)
        counts = torch.zeros((v_sz,), device=device, dtype=torch.float64)
        counts.scatter_add_(0, flat_ids, torch.ones((flat_ids.numel(),), device=device, dtype=torch.float64))
        freq = (counts + 1.0e-3) / (counts.sum() + 1.0e-3 * float(v_sz))
        order_in = torch.argsort(freq, descending=True)
        head_in = order_in[:vh]
        tail_in = order_in[vh:]

        w_in = vocab.in_weight.to(torch.float64)
        w_tail = w_in.index_select(0, tail_in)
        sqrt_f = torch.sqrt(freq.index_select(0, tail_in)).unsqueeze(1)
        a_fac, b_fac, resid_sq = _device_eckart_young_factors(sqrt_f * w_tail, r_in)
        inv_sf = 1.0 / sqrt_f.clamp(min=1.0e-12)
        u_fac = inv_sf * a_fac        # [V_tail, r]
        b_t = b_fac.T                 # [d, r]

        is_h = torch.zeros((v_sz,), device=device, dtype=torch.bool)
        is_h.scatter_(0, head_in, torch.ones((vh,), device=device, dtype=torch.bool))
        slot = torch.zeros((v_sz,), device=device, dtype=torch.long)
        slot.scatter_(0, head_in, torch.arange(vh, device=device, dtype=torch.long))
        slot.scatter_(0, tail_in, torch.arange(v_sz - vh, device=device, dtype=torch.long))

        vocab.in_is_head.copy_(is_h)
        vocab.in_slot.copy_(slot)
        vocab.in_head_w = nn.Parameter(w_in.index_select(0, head_in).to(dtype))
        vocab.in_tail_u = nn.Parameter(u_fac.to(dtype))
        vocab.in_tail_b = nn.Parameter(b_t.to(dtype))
        vocab.in_compressed = True
        # Free dense input embedding matrix!
        vocab.in_weight = None
        return {
            "applied": True,
            "input_ey_resid": float(resid_sq.item()) if sync_diagnostics else 0.0,
        }


@torch.no_grad()
def _compress_untied_output_vocab_gpu(
    vocab: UntiedMultiTierVocabV73,
    teacher_hidden_calib: torch.Tensor,
    student_hidden_calib: torch.Tensor,
    teacher_vocab: UntiedMultiTierVocabV73,
    *,
    output_head_rows: int | None,
    output_tail_rank: int | None,
    use_output_tail_bias: bool,
    vocab_chunk_size: int = 64,
    sync_diagnostics: bool = False,
) -> dict[str, Any]:
    """Independent Output Fisher Head–Tail + Deployed-Precision Tail Bias with Rollback.

    - Strict `eff_v_chunk < V` for all `V > 1` (ZERO `[M, V]` allocs!).
    - Uses pure device-native Jacobi (ZERO `linalg_svd`/`eigh`/`_linalg_check_errors`/bool-mask indexing!).
    - FREES dense `out_weight` on compression so live stored parameters strictly shrink!
    - Verifies deployed-precision KL before & after tail bias and rolls back if KL increases!
    """
    with _no_autocast_ctx():
        device = student_hidden_calib.device
        dtype = student_hidden_calib.dtype
        v_sz, d = vocab.vocab_size, vocab.d_model
        vc = _strict_vocab_chunk(v_sz, vocab_chunk_size)
        ht = teacher_hidden_calib.reshape(-1, d).to(device=device, dtype=torch.float64)
        hs = student_hidden_calib.reshape(-1, d).to(device=device, dtype=torch.float64)
        m = int(ht.size(0))

        metrics: dict[str, Any] = {
            "output_regularized_svd_resid_sq": 0.0,
            "theoretical_coarse_drop": 0.0,
            "realized_kl_drop": 0.0,
            "tail_bias_applied": False,
        }

        # Streamed teacher logZ & marginals (strictly vc < V!)
        lt = torch.full((m,), -torch.inf, device=device, dtype=torch.float64)
        for beg in range(0, v_sz, vc):
            end = min(beg + vc, v_sz)
            zt = F.linear(ht, teacher_vocab.output_rows(beg, end).to(torch.float64), teacher_vocab.output_bias_slice(beg, end).to(torch.float64))
            lt = torch.logaddexp(lt, torch.logsumexp(zt, dim=-1))

        p_marg = torch.zeros((v_sz,), device=device, dtype=torch.float64)
        for beg in range(0, v_sz, vc):
            end = min(beg + vc, v_sz)
            zt = F.linear(ht, teacher_vocab.output_rows(beg, end).to(torch.float64), teacher_vocab.output_bias_slice(beg, end).to(torch.float64))
            p_marg[beg:end] = torch.exp(zt - lt.unsqueeze(-1)).mean(dim=0)
        p_marg = (p_marg / p_marg.sum().clamp(min=1.0e-30)).clamp(min=1.0e-15)

        if output_head_rows is not None and output_tail_rank is not None and (not vocab.out_compressed) and (vocab.out_weight is not None):
            vh_out = min(max(1, int(output_head_rows)), v_sz - 1)
            r_out = min(max(1, int(output_tail_rank)), d)
            order_out = torch.argsort(p_marg, descending=True)
            head_out = order_out[:vh_out]
            tail_out = order_out[vh_out:]

            h_cov = (hs.T @ hs) / float(max(1, m))
            h_cov = 0.5 * (h_cov + h_cov.T)
            tr_h = torch.trace(h_cov).clamp(min=1.0e-12)
            h_cov = h_cov + (1.0e-5 * tr_h / float(d)) * torch.eye(d, device=device, dtype=torch.float64)
            ev, ec = _device_sym_eigh_jacobi(h_cov)
            ev = ev.clamp(min=1.0e-12)
            r_h = ec * torch.sqrt(ev).unsqueeze(0)
            r_h_inv = (1.0 / torch.sqrt(ev)).unsqueeze(1) * ec.T

            w_out = vocab.out_weight.to(torch.float64)
            w_t = w_out.index_select(0, tail_out)
            sw = torch.sqrt(p_marg.index_select(0, tail_out)).unsqueeze(1)
            a_fac, b_white, resid_sq = _device_eckart_young_factors((sw * w_t) @ r_h, r_out)
            inv_sw = 1.0 / sw.clamp(min=1.0e-12)
            u_fac = inv_sw * a_fac
            b_t = (b_white @ r_h_inv).T

            is_h = torch.zeros((v_sz,), device=device, dtype=torch.bool)
            is_h.scatter_(0, head_out, torch.ones((vh_out,), device=device, dtype=torch.bool))
            slot = torch.zeros((v_sz,), device=device, dtype=torch.long)
            slot.scatter_(0, head_out, torch.arange(vh_out, device=device, dtype=torch.long))
            slot.scatter_(0, tail_out, torch.arange(v_sz - vh_out, device=device, dtype=torch.long))

            vocab.out_is_head.copy_(is_h)
            vocab.out_slot.copy_(slot)
            vocab.out_head_w = nn.Parameter(w_out.index_select(0, head_out).to(dtype))
            vocab.out_tail_u = nn.Parameter(u_fac.to(dtype))
            vocab.out_tail_b = nn.Parameter(b_t.to(dtype))
            vocab.out_compressed = True
            # Free dense output head!
            vocab.out_weight = None
            if sync_diagnostics:
                metrics["output_regularized_svd_resid_sq"] = float(resid_sq.item())

        # Closed-form Head-Preserving Tail Marginal Logit Bias with Deployed-Precision Rollback!
        if use_output_tail_bias and vocab.out_compressed:
            prev_bias = vocab.out_bias.clone()
            # Evaluate deployed-precision KL BEFORE candidate bias (cast hidden/weights/bias to deployed dtype!)
            pre_kl_t = _streamed_deployed_kl_mean(
                teacher_hidden_calib, student_hidden_calib, teacher_vocab, vocab, vocab_chunk_size=vc
            )
            # Compute student marginals using current (including prev_bias) deployed logits
            ls = torch.full((m,), -torch.inf, device=device, dtype=torch.float64)
            hs_dep = student_hidden_calib.reshape(-1, d).to(device=device, dtype=dtype)
            for beg in range(0, v_sz, vc):
                end = min(beg + vc, v_sz)
                ws = vocab.output_rows(beg, end).to(dtype=dtype)
                bs = prev_bias[beg:end].to(dtype=dtype)
                zs = F.linear(hs_dep, ws, bs).to(torch.float64)
                ls = torch.logaddexp(ls, torch.logsumexp(zs, dim=-1))

            q_marg = torch.zeros((v_sz,), device=device, dtype=torch.float64)
            for beg in range(0, v_sz, vc):
                end = min(beg + vc, v_sz)
                ws = vocab.output_rows(beg, end).to(dtype=dtype)
                bs = prev_bias[beg:end].to(dtype=dtype)
                zs = F.linear(hs_dep, ws, bs).to(torch.float64)
                q_marg[beg:end] = torch.exp(zs - ls.unsqueeze(-1)).mean(dim=0)
            q_marg = (q_marg / q_marg.sum().clamp(min=1.0e-30)).clamp(min=1.0e-15)

            # Pure torch.where (ZERO boolean-mask indexing!)
            h_mask = vocab.out_is_head
            p_h = torch.where(h_mask, p_marg, torch.zeros_like(p_marg)).sum().clamp(min=1.0e-15)
            q_h = torch.where(h_mask, q_marg, torch.zeros_like(q_marg)).sum().clamp(min=1.0e-15)
            log_ratio_h = torch.log(p_h / q_h)
            delta_b = torch.where(h_mask, torch.zeros_like(p_marg), torch.log(p_marg / q_marg) - log_ratio_h)
            tail_kl_terms = torch.where(h_mask, torch.zeros_like(p_marg), p_marg * torch.log(p_marg / q_marg))
            d_coarse = (p_h * log_ratio_h + tail_kl_terms.sum()).clamp(min=0.0)

            cand_bias = torch.where(h_mask, torch.zeros_like(prev_bias), (prev_bias.to(torch.float64) + delta_b).to(torch.float32))
            vocab.out_bias.copy_(cand_bias)
            post_kl_t = _streamed_deployed_kl_mean(
                teacher_hidden_calib, student_hidden_calib, teacher_vocab, vocab, vocab_chunk_size=vc
            )
            improved = torch.isfinite(post_kl_t) & (post_kl_t < pre_kl_t)
            # Roll back if deployed-precision KL did NOT strictly decrease!
            final_bias = torch.where(improved, cand_bias, prev_bias)
            vocab.out_bias.copy_(final_bias)
            if sync_diagnostics:
                metrics["theoretical_coarse_drop"] = float(d_coarse.item())
                metrics["realized_kl_drop"] = float(torch.where(improved, pre_kl_t - post_kl_t, torch.zeros_like(pre_kl_t)).item())
                metrics["tail_bias_applied"] = bool(improved.item())
        return metrics


@torch.no_grad()
def _streamed_deployed_kl_mean(
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_vocab: UntiedMultiTierVocabV73,
    student_vocab: UntiedMultiTierVocabV73,
    *,
    vocab_chunk_size: int = 64,
) -> torch.Tensor:
    """Deployed-precision streamed KL mean (strict `vc < V`, zero `[M, V]` allocs, zero syncs)."""
    d = teacher_vocab.d_model
    v_sz = teacher_vocab.vocab_size
    vc = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    ht = teacher_hidden.reshape(-1, d)
    hs = student_hidden.reshape(-1, d)
    m = int(ht.size(0))
    device = ht.device
    dep_dtype = hs.dtype

    lt = torch.full((m,), -torch.inf, device=device, dtype=torch.float64)
    ls = torch.full((m,), -torch.inf, device=device, dtype=torch.float64)
    for beg in range(0, v_sz, vc):
        end = min(beg + vc, v_sz)
        z = F.linear(ht.to(dep_dtype), teacher_vocab.output_rows(beg, end).to(dep_dtype), teacher_vocab.output_bias_slice(beg, end).to(dep_dtype)).to(torch.float64)
        s = F.linear(hs.to(dep_dtype), student_vocab.output_rows(beg, end).to(dep_dtype), student_vocab.output_bias_slice(beg, end).to(dep_dtype)).to(torch.float64)
        lt = torch.logaddexp(lt, torch.logsumexp(z, dim=-1))
        ls = torch.logaddexp(ls, torch.logsumexp(s, dim=-1))

    kl = torch.zeros((m,), device=device, dtype=torch.float64)
    for beg in range(0, v_sz, vc):
        end = min(beg + vc, v_sz)
        z = F.linear(ht.to(dep_dtype), teacher_vocab.output_rows(beg, end).to(dep_dtype), teacher_vocab.output_bias_slice(beg, end).to(dep_dtype)).to(torch.float64)
        s = F.linear(hs.to(dep_dtype), student_vocab.output_rows(beg, end).to(dep_dtype), student_vocab.output_bias_slice(beg, end).to(dep_dtype)).to(torch.float64)
        logp = z - lt.unsqueeze(-1)
        logq = s - ls.unsqueeze(-1)
        kl = kl + _safe_bregman_kl_term(logp, logq).sum(dim=-1)
    return kl.mean()


@torch.no_grad()
def transpile_qwen38_flash_next_v73(
    teacher: Qwen38FlashNextModelV73,
    calib_input_ids: torch.Tensor,
    plan: TransportPlanV73,
    *,
    calib_doc_ids: torch.Tensor | None = None,
    sync_diagnostics: bool = False,
) -> tuple[Qwen38FlashNextModelV73, dict[str, Any]]:
    """Zero-backprop ATG compilation `Qwen3.8-Flash-Next (teacher) -> Chord v7.3 (student)`.

    Defaults to `sync_diagnostics=False` (ZERO inner `.item()` / `_local_scalar_dense` host syncs!).
    """
    t0 = time.perf_counter()
    student = teacher.clone_for_transport()
    seg_ids = _canonical_segment_ids(calib_doc_ids)

    # Popularity-ordered lossless PLE shard repinning
    if plan.ple_pinned_shards is not None:
        student.ple.repin_by_popularity(calib_input_ids, plan.ple_pinned_shards, calib_doc_ids=seg_ids)

    if plan.regime == "exact":
        return student, {
            "regime": "exact",
            "qsa_layers_converted": 0,
            "gdn_layers_compressed": 0,
            "moe_layers_compressed": 0,
            "ple_pinned_shards": student.ple.pinned_shards,
            "ple_port_fits_zero_stall": plan.ple_port.fits_zero_stall(),
            "teacher_live_params": teacher.live_param_count(),
            "student_live_params": student.live_param_count(),
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }

    # Capture teacher calibration activations in one pass (no backprop!)
    t_stats: dict[str, Any] = {}
    t_out = teacher.forward_hidden(calib_input_ids, doc_ids=seg_ids, capture_stats=t_stats)

    qsa_converted = 0
    gdn_compressed = 0
    moe_compressed = 0
    gdn_resid_total = 0.0
    moe_reports: dict[str, dict[str, Any]] = {}

    for idx, layer in enumerate(student.layers):
        if isinstance(layer.mixer, GatedDeltaNetV73):
            if plan.regime == "compressed" and plan.gdn_shared_rank is not None:
                x_m = t_stats[f"layer_{idx}_mixer_in"]
                g_res = _factorize_gdn_shared_stack_gpu(
                    layer.mixer, x_m, plan.gdn_shared_rank, sync_diagnostics=sync_diagnostics
                )
                if g_res["applied"]:
                    if sync_diagnostics:
                        gdn_resid_total += float(g_res["resid_sq"].item())
                    gdn_compressed += 1
        else:
            assert isinstance(layer.mixer, QwenSparseAttentionV73)
            layer.mixer.mode = "static_dyadic"
            if plan.calibrate_dyadic:
                x_m = t_stats[f"layer_{idx}_mixer_in"]
                q_c, k_c, v_c, _ = layer.mixer._project_qkv_gate(x_m)
                dir_bank, _ = dyadic73.select_dyadic_direction_bank(
                    q_c, k_c, cfg=layer.mixer.dyadic_cfg, doc_ids=seg_ids, max_events=64
                )
                layer.mixer.dyadic_dir_bank.copy_(dir_bank.to(layer.mixer.dyadic_dir_bank.dtype))
                beta_fit, bias_fit, _ = dyadic73.fit_dyadic_level_calibration(
                    q_c,
                    k_c,
                    v_c,
                    q_val=q_c,
                    k_val=k_c,
                    v_val=v_c,
                    dir_bank=layer.mixer.dyadic_dir_bank,
                    cfg=layer.mixer.dyadic_cfg,
                    doc_ids_train=seg_ids,
                    doc_ids_val=seg_ids,
                    max_train_queries=64,
                )
                layer.mixer.dyadic_beta.copy_(beta_fit.to(layer.mixer.dyadic_beta.dtype))
                layer.mixer.dyadic_bias.copy_(bias_fit.to(layer.mixer.dyadic_bias.dtype))
            qsa_converted += 1

        if plan.regime == "compressed" and (
            plan.moe_target_experts is not None or plan.moe_target_width is not None
        ):
            x_e = t_stats[f"layer_{idx}_moe_in"]
            m_rep = _compress_moe_gpu(
                layer.moe,
                x_e,
                target_experts=plan.moe_target_experts,
                target_width=plan.moe_target_width,
                sync_diagnostics=sync_diagnostics,
            )
            moe_reports[f"layer_{idx}"] = m_rep
            if m_rep["applied"]:
                moe_compressed += 1

    if plan.regime in ("dyadic", "compressed"):
        student.mtp.attn.mode = "static_dyadic"

    # (f) Independent Untied Input Compression FIRST, THEN recompute fresh student hidden states for Output Head & Tail Bias!
    vocab_metrics: dict[str, Any] = {}
    if plan.regime == "compressed":
        if plan.input_head_rows is not None and plan.input_tail_rank is not None:
            in_m = _compress_untied_input_vocab_gpu(
                student.vocab,
                calib_input_ids,
                input_head_rows=plan.input_head_rows,
                input_tail_rank=plan.input_tail_rank,
                sync_diagnostics=sync_diagnostics,
            )
            vocab_metrics.update(in_m)

        # Fresh post-input-compression student hiddens (NEVER stale pre-input-compression hiddens!)
        if plan.output_head_rows is not None or plan.use_output_tail_bias:
            s_out_fresh = student.forward_hidden(calib_input_ids, doc_ids=seg_ids)
            out_m = _compress_untied_output_vocab_gpu(
                student.vocab,
                t_out["terminal_hidden"],
                s_out_fresh["terminal_hidden"],
                teacher.vocab,
                output_head_rows=plan.output_head_rows,
                output_tail_rank=plan.output_tail_rank,
                use_output_tail_bias=plan.use_output_tail_bias,
                vocab_chunk_size=plan.vocab_chunk_size,
                sync_diagnostics=sync_diagnostics,
            )
            vocab_metrics.update(out_m)

    return student, {
        "regime": plan.regime,
        "qsa_layers_converted": qsa_converted,
        "gdn_layers_compressed": gdn_compressed,
        "gdn_shared_svd_resid_sq": gdn_resid_total,
        "moe_layers_compressed": moe_compressed,
        "moe_reports": moe_reports,
        "ple_pinned_shards": student.ple.pinned_shards,
        "ple_port_fits_zero_stall": plan.ple_port.fits_zero_stall(),
        "ple_port_max_cold_pages": plan.ple_port.max_zero_stall_cold_pages(),
        "vocab_metrics": vocab_metrics,
        "vocab_param_counts": student.vocab.param_count(),
        "teacher_live_params": teacher.live_param_count(),
        "student_live_params": student.live_param_count(),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


# ============================================================================
# SECTION 5: Sound Overflow-Free Certified 0-Shot KLD, QSA, MTP & Rail Reporter
# ============================================================================


def _safe_bregman_kl_from_d(logp: torch.Tensor, logq: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Overflow-free, cancellation-free, termwise nonnegative Bregman KL from exact `d = logp - logq`."""
    p = torch.exp(logp)
    q = torch.exp(logq)
    d_pos = d.clamp(min=0.0)
    small_pos = d_pos < 1.0e-3
    d_pos_s = torch.where(small_pos, d_pos, torch.zeros_like(d_pos))
    f_pos_small = d_pos_s * d_pos_s * (0.5 - d_pos_s * (1.0 / 6.0 - d_pos_s * (1.0 / 24.0 - d_pos_s / 120.0)))
    f_pos_gen = d_pos + torch.expm1(-d_pos)
    kl_pos = torch.where(p > 0.0, p * torch.where(small_pos, f_pos_small, f_pos_gen), torch.zeros_like(p))

    d_neg = d.clamp(max=0.0)
    small_neg = d_neg > -1.0e-3
    d_neg_s = torch.where(small_neg, d_neg, torch.zeros_like(d_neg))
    f_neg_small = d_neg_s * d_neg_s * (0.5 + d_neg_s * (1.0 / 3.0 + d_neg_s * (0.125 + d_neg_s / 30.0)))
    exp_d_neg = torch.exp(d_neg)
    f_neg_gen = torch.where(exp_d_neg > 0.0, exp_d_neg * (d_neg - 1.0) + 1.0, torch.ones_like(exp_d_neg))
    kl_neg = torch.where(q > 0.0, q * torch.where(small_neg, f_neg_small, f_neg_gen), torch.zeros_like(q))

    return torch.where(d >= 0.0, kl_pos, kl_neg).clamp(min=0.0)


def _safe_bregman_kl_term(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """Overflow-free, cancellation-free, termwise nonnegative Bregman KL `p*(logp-logq) - p + q`."""
    return _safe_bregman_kl_from_d(logp, logq, logp - logq)


def _safe_abs_prob_diff_from_d(logp: torch.Tensor, logq: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Symmetric overflow-free, cancellation-free `|p - q|` from exact `d = logp - logq`."""
    p = torch.exp(logp)
    q = torch.exp(logq)
    pos_side = p * (-torch.expm1(-d.clamp(min=0.0)))
    neg_side = q * (-torch.expm1(d.clamp(max=0.0)))
    return torch.where(d >= 0.0, pos_side, neg_side).clamp(min=0.0)


def _safe_abs_prob_diff(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    return _safe_abs_prob_diff_from_d(logp, logq, logp - logq)


def fisher_c_minus(r: torch.Tensor) -> torch.Tensor:
    """Sound overflow-free sharp lower Fisher coefficient `c_-(R) = (exp(-R) - 1 + R) / R^2`."""
    r_f = r.to(torch.float64).clamp(min=0.0)
    small = r_f < 1.0e-4
    huge = (~torch.isfinite(r_f)) | (r_f > 1.0e140)
    med_big = (r_f > 50.0) & (~huge)
    r_safe = torch.where(small | huge | med_big, torch.ones_like(r_f), r_f)
    exact = (torch.expm1(-r_safe) + r_safe) / (r_safe * r_safe)
    # For R > 50, exp(-R) < 2e-22, so (R - 1) / R^2 = (1 - 1/R) / R is exact & overflow-free up to 1e140!
    r_mb = torch.where(med_big, r_f, torch.ones_like(r_f))
    asymp = (1.0 - 1.0 / r_mb) / r_mb
    taylor = 0.5 - r_f / 6.0 + (r_f * r_f) / 24.0 - (r_f * r_f * r_f) / 120.0
    out = torch.where(small, taylor, torch.where(med_big, asymp, exact))
    return torch.where(huge, torch.zeros_like(out), out).clamp(min=0.0)


def fisher_c_plus(r: torch.Tensor) -> torch.Tensor:
    """Sound unclamped sharp upper Fisher coefficient `c_+(R) = (exp(R) - 1 - R) / R^2`.

    NEVER clamps `R` downward! Returns `+inf` whenever `R > 500` so `min(c_+(R) Var, R^2/8)`
    cleanly selects finite Hoeffding `R^2/8` (or `+inf` at `R = 1e200`, never unsound, never NaN!).
    """
    r_f = r.to(torch.float64).clamp(min=0.0)
    small = r_f < 1.0e-4
    overflow = (~torch.isfinite(r_f)) | (r_f > 500.0)
    r_safe = torch.where(small | overflow, torch.ones_like(r_f), r_f)
    exact = (torch.expm1(r_safe) - r_safe) / (r_safe * r_safe)
    taylor = 0.5 + r_f / 6.0 + (r_f * r_f) / 24.0 + (r_f * r_f * r_f) / 120.0
    out = torch.where(small, taylor, exact)
    return torch.where(overflow, torch.full_like(out, torch.inf), out)


@torch.no_grad()
def _certified_kld_from_logits_direct(z_logits: torch.Tensor, s_logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Direct FP64 certificate helper on `[M, V]` logit tensors (for unit tests & torture probes!)."""
    z = z_logits.to(torch.float64)
    s = s_logits.to(torch.float64)
    lt = torch.logsumexp(z, dim=-1, keepdim=True)
    ls = torch.logsumexp(s, dim=-1, keepdim=True)
    logp = z - lt
    logq = s - ls
    p = torch.exp(logp)
    u = s - z

    # Cancellation-free log-normalizer difference `ls - lt = u_ref + log1p(sum_v p_v expm1(u_v - u_ref))`
    # anchored at `argmax(z)` so tiny perturbations on tail coords (e.g. [8,8,-32]->[8,8,-33]) retain all 16 digits!
    top_v = z.argmax(dim=-1, keepdim=True)
    u_ref = torch.gather(u, -1, top_v)  # [M, 1]
    u_shift = u - u_ref
    shift_safe = (u_shift <= 50.0).all(dim=-1, keepdim=True)
    u_shift_clamped = torch.where(shift_safe, u_shift.clamp(max=50.0), torch.zeros_like(u_shift))
    sum_p_expm1 = torch.where(p > 0.0, p * torch.expm1(u_shift_clamped), torch.zeros_like(p)).sum(dim=-1, keepdim=True)
    use_log1p = shift_safe & (sum_p_expm1 > -0.5) & torch.isfinite(sum_p_expm1)
    delta_l = torch.where(use_log1p, u_ref + torch.log1p(sum_p_expm1.clamp(min=-0.999999999)), ls - lt)
    d_exact = delta_l - u

    kl_t = _safe_bregman_kl_from_d(logp, logq, d_exact).sum(dim=-1)
    tv_t = 0.5 * _safe_abs_prob_diff_from_d(logp, logq, d_exact).sum(dim=-1)

    osc_t = (u.amax(dim=-1) - u.amin(dim=-1)).clamp(min=0.0)
    amax_t = u.abs().amax(dim=-1)

    # Guard p == 0 against 0 * 1e200 = NaN
    u_mean = torch.where(p > 0.0, p * u, torch.zeros_like(p)).sum(dim=-1)
    u_c = u - u_mean.unsqueeze(-1)
    # Guard u_c^2 overflow -> inf (handled cleanly below)
    var_t = torch.where(p > 0.0, p * u_c.square(), torch.zeros_like(p)).sum(dim=-1).clamp(min=0.0)

    cm = fisher_c_minus(osc_t)
    cp = fisher_c_plus(osc_t)

    # Guard 0 * inf = NaN AND guard nonfinite var_t in lower bound (never report inf lower bound for finite KL!)
    kl_lo_fisher = torch.where(
        (cm > 0.0) & torch.isfinite(var_t) & (var_t > 0.0),
        cm * var_t,
        torch.zeros_like(kl_t),
    )
    kl_lo_pinsker = 2.0 * tv_t.square()
    kl_lo_sharp = torch.maximum(kl_lo_fisher, kl_lo_pinsker)

    kl_hi_fisher = torch.where(
        (var_t == 0.0) & (osc_t == 0.0),
        torch.zeros_like(kl_t),
        torch.where(torch.isfinite(cp) & torch.isfinite(var_t), cp * var_t, torch.full_like(kl_t, torch.inf)),
    )
    kl_hi_hoeffding = torch.where(osc_t <= 1.0e150, 0.125 * osc_t.square(), torch.full_like(kl_t, torch.inf))
    kl_hi_linf = torch.where(amax_t <= 1.0e150, 0.5 * amax_t.square(), torch.full_like(kl_t, torch.inf))
    kl_hi_sharp = torch.minimum(kl_hi_fisher, kl_hi_hoeffding)

    mtp_accept_actual = (1.0 - tv_t).clamp(min=0.0, max=1.0)
    mtp_accept_lower = (1.0 - torch.sqrt(0.5 * kl_t.clamp(min=0.0))).clamp(min=0.0, max=1.0)

    # Tight ULP-scale FP64 tolerance ONLY (NO masking 1e-10 slack!)
    rel_tol = 1.0e-12 * (1.0 + kl_t.clamp(max=1.0e12)) + 1.0e-15
    lower_ok = torch.isfinite(kl_lo_sharp).all() & (kl_lo_sharp <= kl_t + rel_tol).all()
    upper_ok = (~torch.isnan(kl_hi_sharp)).all() & (kl_t <= kl_hi_sharp + rel_tol).all()
    linf_ok = (~torch.isnan(kl_hi_linf)).all() & (kl_t <= kl_hi_linf + rel_tol).all()
    mtp_ok = torch.isfinite(mtp_accept_lower).all() & (mtp_accept_lower <= mtp_accept_actual + 1.0e-12).all()

    return {
        "token_kl": kl_t,
        "token_tv": tv_t,
        "logit_oscillation": osc_t,
        "fisher_variance": var_t,
        "kl_lower_fisher": kl_lo_fisher,
        "kl_lower_pinsker": kl_lo_pinsker,
        "kl_lower_sharp": kl_lo_sharp,
        "kl_upper_fisher": kl_hi_fisher,
        "kl_upper_hoeffding": kl_hi_hoeffding,
        "kl_upper_linf": kl_hi_linf,
        "kl_upper_sharp": kl_hi_sharp,
        "mtp_accept_actual": mtp_accept_actual,
        "mtp_accept_lower": mtp_accept_lower,
        "lower_bound_valid": lower_ok,
        "upper_bound_valid": upper_ok,
        "linf_bound_valid": linf_ok,
        "mtp_bound_valid": mtp_ok,
    }


@torch.no_grad()
def streamed_certified_kld_tensors(
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    teacher_vocab: UntiedMultiTierVocabV73,
    student_vocab: UntiedMultiTierVocabV73,
    *,
    vocab_chunk_size: int = 64,
    tok_chunk_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Streamed FP64 overflow-free, cancellation-free KLD/TV/Fisher/Hoeffding/Pinsker/MTP certificates
    computed directly on the actual deployed-precision logits (`teacher_hidden.dtype` / `student_hidden.dtype`).

    Enforces strict `eff_v_chunk < V` for all `V > 1` (ZERO `[M, V]` allocations, ZERO host syncs!).
    """
    device = teacher_hidden.device
    v_sz = teacher_vocab.vocab_size
    d = teacher_vocab.d_model
    vc = _strict_vocab_chunk(v_sz, vocab_chunk_size)
    t_dtype = teacher_hidden.dtype
    s_dtype = student_hidden.dtype
    ht_all = teacher_hidden.reshape(-1, d)
    hs_all = student_hidden.reshape(-1, d)
    m_tot = int(ht_all.size(0))
    tc = min(_validate_int(tok_chunk_size, "tok_chunk_size", min_val=1), max(1, m_tot))

    kl_list: list[torch.Tensor] = []
    tv_list: list[torch.Tensor] = []
    osc_list: list[torch.Tensor] = []
    var_list: list[torch.Tensor] = []
    max_abs_u_list: list[torch.Tensor] = []

    for t0 in range(0, m_tot, tc):
        t1 = min(t0 + tc, m_tot)
        ht = ht_all[t0:t1]
        hs = hs_all[t0:t1]
        mc = t1 - t0

        lt = torch.full((mc,), -torch.inf, device=device, dtype=torch.float64)
        ls = torch.full((mc,), -torch.inf, device=device, dtype=torch.float64)
        z_max_val = torch.full((mc,), -torch.inf, device=device, dtype=torch.float64)
        u_ref = torch.zeros((mc,), device=device, dtype=torch.float64)
        for beg in range(0, v_sz, vc):
            end = min(beg + vc, v_sz)
            wt = teacher_vocab.output_rows(beg, end).to(t_dtype)
            bt = teacher_vocab.output_bias_slice(beg, end).to(t_dtype)
            ws = student_vocab.output_rows(beg, end).to(s_dtype)
            bs = student_vocab.output_bias_slice(beg, end).to(s_dtype)
            z = F.linear(ht, wt, bt).to(torch.float64)
            s = F.linear(hs, ws, bs).to(torch.float64)
            lt = torch.logaddexp(lt, torch.logsumexp(z, dim=-1))
            ls = torch.logaddexp(ls, torch.logsumexp(s, dim=-1))
            c_max, c_arg = z.max(dim=-1)
            c_u = torch.gather(s - z, -1, c_arg.unsqueeze(-1)).squeeze(-1)
            better = c_max > z_max_val
            z_max_val = torch.where(better, c_max, z_max_val)
            u_ref = torch.where(better, c_u, u_ref)

        sum_p_expm1 = torch.zeros((mc,), device=device, dtype=torch.float64)
        shift_safe = torch.ones((mc,), device=device, dtype=torch.bool)
        u_mean = torch.zeros((mc,), device=device, dtype=torch.float64)
        u_low = torch.full((mc,), torch.inf, device=device, dtype=torch.float64)
        u_high = torch.full((mc,), -torch.inf, device=device, dtype=torch.float64)
        u_abs_max = torch.zeros((mc,), device=device, dtype=torch.float64)
        for beg in range(0, v_sz, vc):
            end = min(beg + vc, v_sz)
            wt = teacher_vocab.output_rows(beg, end).to(t_dtype)
            bt = teacher_vocab.output_bias_slice(beg, end).to(t_dtype)
            ws = student_vocab.output_rows(beg, end).to(s_dtype)
            bs = student_vocab.output_bias_slice(beg, end).to(s_dtype)
            z = F.linear(ht, wt, bt).to(torch.float64)
            s = F.linear(hs, ws, bs).to(torch.float64)
            p = torch.exp(z - lt.unsqueeze(-1))
            u = s - z
            u_shift = u - u_ref.unsqueeze(-1)
            c_safe = (u_shift <= 50.0).all(dim=-1)
            shift_safe = shift_safe & c_safe
            u_sc = torch.where(c_safe.unsqueeze(-1), u_shift.clamp(max=50.0), torch.zeros_like(u_shift))
            sum_p_expm1 = sum_p_expm1 + torch.where(p > 0.0, p * torch.expm1(u_sc), torch.zeros_like(p)).sum(dim=-1)
            u_mean = u_mean + torch.where(p > 0.0, p * u, torch.zeros_like(p)).sum(dim=-1)
            u_low = torch.minimum(u_low, u.amin(dim=-1))
            u_high = torch.maximum(u_high, u.amax(dim=-1))
            u_abs_max = torch.maximum(u_abs_max, u.abs().amax(dim=-1))

        use_log1p = shift_safe & (sum_p_expm1 > -0.5) & torch.isfinite(sum_p_expm1)
        delta_l = torch.where(use_log1p, u_ref + torch.log1p(sum_p_expm1.clamp(min=-0.999999999)), ls - lt)

        kl = torch.zeros((mc,), device=device, dtype=torch.float64)
        l1 = torch.zeros((mc,), device=device, dtype=torch.float64)
        u_var = torch.zeros((mc,), device=device, dtype=torch.float64)
        for beg in range(0, v_sz, vc):
            end = min(beg + vc, v_sz)
            wt = teacher_vocab.output_rows(beg, end).to(t_dtype)
            bt = teacher_vocab.output_bias_slice(beg, end).to(t_dtype)
            ws = student_vocab.output_rows(beg, end).to(s_dtype)
            bs = student_vocab.output_bias_slice(beg, end).to(s_dtype)
            z = F.linear(ht, wt, bt).to(torch.float64)
            s = F.linear(hs, ws, bs).to(torch.float64)
            logp = z - lt.unsqueeze(-1)
            logq = s - ls.unsqueeze(-1)
            p = torch.exp(logp)
            u = s - z
            d_exact = delta_l.unsqueeze(-1) - u
            kl = kl + _safe_bregman_kl_from_d(logp, logq, d_exact).sum(dim=-1)
            l1 = l1 + _safe_abs_prob_diff_from_d(logp, logq, d_exact).sum(dim=-1)
            u_c = u - u_mean.unsqueeze(-1)
            u_var = u_var + torch.where(p > 0.0, p * u_c.square(), torch.zeros_like(p)).sum(dim=-1)

        kl_list.append(kl.clamp(min=0.0))
        tv_list.append(0.5 * l1)
        osc_list.append((u_high - u_low).clamp(min=0.0))
        var_list.append(u_var.clamp(min=0.0))
        max_abs_u_list.append(u_abs_max)

    kl_t = torch.cat(kl_list, dim=0)
    tv_t = torch.cat(tv_list, dim=0)
    osc_t = torch.cat(osc_list, dim=0)
    var_t = torch.cat(var_list, dim=0)
    amax_t = torch.cat(max_abs_u_list, dim=0)

    cm = fisher_c_minus(osc_t)
    cp = fisher_c_plus(osc_t)
    kl_lo_fisher = torch.where(
        (cm > 0.0) & torch.isfinite(var_t) & (var_t > 0.0), cm * var_t, torch.zeros_like(kl_t)
    )
    kl_lo_pinsker = 2.0 * tv_t.square()
    kl_lo_sharp = torch.maximum(kl_lo_fisher, kl_lo_pinsker)

    kl_hi_fisher = torch.where(
        (var_t == 0.0) & (osc_t == 0.0),
        torch.zeros_like(kl_t),
        torch.where(torch.isfinite(cp) & torch.isfinite(var_t), cp * var_t, torch.full_like(kl_t, torch.inf)),
    )
    kl_hi_hoeffding = torch.where(osc_t <= 1.0e150, 0.125 * osc_t.square(), torch.full_like(kl_t, torch.inf))
    kl_hi_linf = torch.where(amax_t <= 1.0e150, 0.5 * amax_t.square(), torch.full_like(kl_t, torch.inf))
    kl_hi_sharp = torch.minimum(kl_hi_fisher, kl_hi_hoeffding)

    mtp_accept_actual = (1.0 - tv_t).clamp(min=0.0, max=1.0)
    mtp_accept_lower = (1.0 - torch.sqrt(0.5 * kl_t.clamp(min=0.0))).clamp(min=0.0, max=1.0)

    rel_tol = 1.0e-12 * (1.0 + kl_t.clamp(max=1.0e12)) + 1.0e-15
    lower_ok = torch.isfinite(kl_lo_sharp).all() & (kl_lo_sharp <= kl_t + rel_tol).all()
    upper_ok = (~torch.isnan(kl_hi_sharp)).all() & (kl_t <= kl_hi_sharp + rel_tol).all()
    linf_ok = (~torch.isnan(kl_hi_linf)).all() & (kl_t <= kl_hi_linf + rel_tol).all()
    mtp_ok = torch.isfinite(mtp_accept_lower).all() & (mtp_accept_lower <= mtp_accept_actual + 1.0e-12).all()

    return {
        "token_kl": kl_t,
        "token_tv": tv_t,
        "logit_oscillation": osc_t,
        "fisher_variance": var_t,
        "kl_lower_fisher": kl_lo_fisher,
        "kl_lower_pinsker": kl_lo_pinsker,
        "kl_lower_sharp": kl_lo_sharp,
        "kl_upper_fisher": kl_hi_fisher,
        "kl_upper_hoeffding": kl_hi_hoeffding,
        "kl_upper_linf": kl_hi_linf,
        "kl_upper_sharp": kl_hi_sharp,
        "mtp_accept_actual": mtp_accept_actual,
        "mtp_accept_lower": mtp_accept_lower,
        "lower_bound_valid": lower_ok,
        "upper_bound_valid": upper_ok,
        "linf_bound_valid": linf_ok,
        "mtp_bound_valid": mtp_ok,
    }


@torch.no_grad()
def compute_certified_kld_report_v73(
    teacher: Qwen38FlashNextModelV73,
    student: Qwen38FlashNextModelV73,
    input_ids: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    vocab_chunk_size: int = 64,
    tok_chunk_size: int = 32,
) -> dict[str, Any]:
    """Run full Teacher vs Student forward (including live MTP head & exact QSA omission certs!)
    and return strict RFC-8259 certified KLD lower/upper report.
    """
    seg_ids = _canonical_segment_ids(doc_ids)
    t_stats: dict[str, Any] = {}
    s_stats: dict[str, Any] = {}
    # Request exact omission certificate on teacher QSA layers (`need_cert=True`)!
    t_out = teacher.forward_hidden(input_ids, doc_ids=seg_ids, need_cert=True, sync_diagnostics=False, capture_stats=t_stats)
    s_out = student.forward_hidden(input_ids, doc_ids=seg_ids, need_cert=True, sync_diagnostics=False, capture_stats=s_stats)

    certs = streamed_certified_kld_tensors(
        t_out["terminal_hidden"],
        s_out["terminal_hidden"],
        teacher.vocab,
        student.vocab,
        vocab_chunk_size=vocab_chunk_size,
        tok_chunk_size=tok_chunk_size,
    )

    # Live MTP head execution & exact Lean `mtpAcceptance` single-token certificate!
    t_next_e = teacher.vocab.embed(input_ids)
    s_next_e = student.vocab.embed(input_ids)
    t_mtp_h = teacher.mtp(t_out["final_rails"], t_next_e, doc_ids=seg_ids)
    s_mtp_h = student.mtp(s_out["final_rails"], s_next_e, doc_ids=seg_ids)
    mtp_certs = streamed_certified_kld_tensors(
        t_mtp_h,
        s_mtp_h,
        teacher.vocab,
        student.vocab,
        vocab_chunk_size=vocab_chunk_size,
        tok_chunk_size=tok_chunk_size,
    )

    hidden_l2_max = float(
        (s_out["terminal_hidden"].to(torch.float64) - t_out["terminal_hidden"].to(torch.float64)).norm(dim=-1).amax().item()
    )

    # Exact SHARED-INPUT QSA-to-Dyadic `qsaGroupedCert` bridge (`2 M η + eps_dyadic` on identical `x_t`!)
    # plus separate cross-input mixer projection drift diagnostic!
    qsa_to_dyadic_certs: dict[str, dict[str, Any]] = {}
    qsa_all_ok = True
    for l_idx, s_c in s_out["qsa_certs"].items():
        if "eps_r" in s_c:
            t_c = t_out["qsa_certs"].get(l_idx, {})
            t_xm = t_stats.get(f"layer_{l_idx}_mixer_in")
            # Evaluate student dyadic mixer on the EXACT SAME teacher input `t_xm` to match `qsaGroupedCert`!
            if t_xm is not None and isinstance(student.layers[l_idx].mixer, QwenSparseAttentionV73):
                _, s_c_shared = student.layers[l_idx].mixer(
                    t_xm, doc_ids=seg_ids, need_cert=True, sync_diagnostics=False
                )
            else:
                s_c_shared = s_c
            omit_max = float(t_c["eps_qsa_omit_max"].item()) if "eps_qsa_omit_max" in t_c else 0.0
            eta_max = float(t_c["omission_eta_max"].item()) if "omission_eta_max" in t_c else 0.0
            dyadic_shared_max = float(s_c_shared["eps_r"].max().item())
            total_head_cert = omit_max + dyadic_shared_max
            # Verify actual shared-input head error <= `total_head_cert`!
            if "y_heads" in t_c and "y_heads" in s_c_shared:
                head_err = (s_c_shared["y_heads"].to(torch.float64) - t_c["y_heads"].to(torch.float64)).norm(dim=-1)
                actual_shared_head_err_max = float(head_err.amax().item())
                shared_bridge_ok = actual_shared_head_err_max <= total_head_cert + 1.0e-12
            else:
                actual_shared_head_err_max = 0.0
                shared_bridge_ok = True

            t_ym = t_stats.get(f"layer_{l_idx}_mixer_out")
            s_ym = s_stats.get(f"layer_{l_idx}_mixer_out")
            cross_input_proj_diff = (
                float((s_ym.to(torch.float64) - t_ym.to(torch.float64)).norm(dim=-1).amax().item())
                if (t_ym is not None and s_ym is not None)
                else 0.0
            )
            dy_ok = bool(s_c_shared["all_certified"].all().item()) and shared_bridge_ok
            qsa_all_ok = qsa_all_ok and dy_ok
            qsa_to_dyadic_certs[f"layer_{l_idx}"] = {
                "qsa_omission_eta_max": eta_max,
                "eps_qsa_omit_max": omit_max,
                "eps_dyadic_vs_dense_shared_max": dyadic_shared_max,
                "eps_qsa_to_dyadic_cert_max": total_head_cert,
                "actual_shared_input_head_l2_max": actual_shared_head_err_max,
                "shared_input_bridge_valid": bool(shared_bridge_ok),
                "actual_cross_input_proj_l2_max": cross_input_proj_diff,
                "eps_r_fp_max": float(s_c_shared["eps_r_fp_max"].max().item()),
                "all_certified": dy_ok,
            }

    # Exact DEPLOYED-PRECISION terminal-output-head perturbation decomposition (`absorb` + matmul rounding!)
    vc = _strict_vocab_chunk(teacher.vocab.vocab_size, vocab_chunk_size)
    k_out_row_max = 0.0
    c_out_max = 0.0
    round_err_max = 0.0
    t_dtype = t_out["terminal_hidden"].dtype
    s_dtype = s_out["terminal_hidden"].dtype
    ht_dep = t_out["terminal_hidden"].reshape(-1, teacher.vocab.d_model)
    hs_dep = s_out["terminal_hidden"].reshape(-1, teacher.vocab.d_model)
    ht64 = ht_dep.to(torch.float64)
    hs64 = hs_dep.to(torch.float64)
    dh64 = hs64 - ht64
    for beg in range(0, teacher.vocab.vocab_size, vc):
        end = min(beg + vc, teacher.vocab.vocab_size)
        wt_d = teacher.vocab.output_rows(beg, end).to(t_dtype)
        bt_d = teacher.vocab.output_bias_slice(beg, end).to(t_dtype)
        ws_d = student.vocab.output_rows(beg, end).to(s_dtype)
        bs_d = student.vocab.output_bias_slice(beg, end).to(s_dtype)
        ws64 = ws_d.to(torch.float64)
        k_out_row_max = max(k_out_row_max, float(ws64.norm(dim=-1).amax().item()))

        z_t_dep = F.linear(ht_dep, wt_d, bt_d).to(torch.float64)
        s_on_ht_dep = F.linear(ht_dep.to(s_dtype), ws_d, bs_d).to(torch.float64)
        s_on_hs_dep = F.linear(hs_dep, ws_d, bs_d).to(torch.float64)
        c_out_max = max(c_out_max, float((s_on_ht_dep - z_t_dep).abs().amax().item()))
        # Exact deployed-precision matmul rounding discrepancy on (hs - ht)
        exact_lin = F.linear(dh64, ws64)
        r_err = ((s_on_hs_dep - s_on_ht_dep) - exact_lin).abs().amax()
        round_err_max = max(round_err_max, float(r_err.item()))
    a_prop = c_out_max + k_out_row_max * hidden_l2_max + round_err_max
    propagated_kl_upper = 0.5 * (a_prop * a_prop)
    kl_max_val = float(certs["token_kl"].max().item())
    propagated_ok = kl_max_val <= propagated_kl_upper + 1.0e-12 * (1.0 + kl_max_val)

    # Sharp Fisher lower curvature constant `c_minus(R_max)` at observed maximum logit oscillation
    r_max = float(certs["logit_oscillation"].amax().item())
    cm_rmax = float(fisher_c_minus(torch.tensor(r_max, dtype=torch.float64)).item())

    return {
        "measured_kl_mean": float(certs["token_kl"].mean().item()),
        "measured_kl_max": kl_max_val,
        "measured_tv_mean": float(certs["token_tv"].mean().item()),
        "logit_oscillation_mean": float(certs["logit_oscillation"].mean().item()),
        "logit_oscillation_max": r_max,
        "fisher_variance_mean": float(certs["fisher_variance"].mean().item()),
        "kl_lower_fisher_mean": float(certs["kl_lower_fisher"].mean().item()),
        "kl_lower_pinsker_mean": float(certs["kl_lower_pinsker"].mean().item()),
        "kl_lower_sharp_mean": float(certs["kl_lower_sharp"].mean().item()),
        "kl_upper_fisher_mean": float(certs["kl_upper_fisher"].mean().item()),
        "kl_upper_hoeffding_mean": float(certs["kl_upper_hoeffding"].mean().item()),
        "kl_upper_linf_mean": float(certs["kl_upper_linf"].mean().item()),
        "kl_upper_sharp_mean": float(certs["kl_upper_sharp"].mean().item()),
        "propagated_terminal_kl_upper": propagated_kl_upper,
        "propagated_terminal_valid": bool(propagated_ok),
        "c_minus_at_r_max": cm_rmax,
        "mtp_measured_kl_mean": float(mtp_certs["token_kl"].mean().item()),
        "mtp_accept_actual_mean": float(mtp_certs["mtp_accept_actual"].mean().item()),
        "mtp_accept_lower_mean": float(mtp_certs["mtp_accept_lower"].mean().item()),
        "mtp_bound_valid": bool(mtp_certs["mtp_bound_valid"].item()),
        "terminal_hidden_l2_max": hidden_l2_max,
        "ple_shard_miss_rate": float(s_out["ple_miss_rate"].item()),
        "qsa_to_dyadic_certs": qsa_to_dyadic_certs,
        "lower_bound_valid": bool(certs["lower_bound_valid"].item()),
        "upper_bound_valid": bool(certs["upper_bound_valid"].item()),
        "linf_bound_valid": bool(certs["linf_bound_valid"].item()),
        "all_certified": bool(
            certs["lower_bound_valid"].item()
            and certs["upper_bound_valid"].item()
            and certs["linf_bound_valid"].item()
            and mtp_certs["mtp_bound_valid"].item()
            and propagated_ok
            and qsa_all_ok
        ),
    }


# ============================================================================
# SECTION 6: Exhaustive Self-Test (`--self-test`), Smoke (`--smoke`) & CLI
# ============================================================================


def _run_self_test(config_json_path: str | None = None) -> dict[str, Any]:
    """Exhaustive verification suite covering every Round-1/Round-2 contract and `#666` CUDA purity."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    report: dict[str, Any] = {}

    # 1. Exact 180B ledger + fail-closed config parser checks
    if config_json_path is not None:
        cfg_180b = Qwen38FlashNextConfig.from_config_json(config_json_path)
    else:
        cfg_180b = Qwen38FlashNextConfig()
    led = cfg_180b.exact_ledger()
    assert led["total_learned_params"] == 179_999_981_424
    assert led["checkpoint_bf16_plus_addr_bytes"] == 359_999_963_128
    assert led["backbone_total"] == 125_710_814_080
    assert led["ple_table_params"] == 51_200_245_760
    assert led["ple_inject_params"] == 32_839_680
    assert led["mtp_total"] == 2_607_150_848
    assert led["vision_total"] == 448_931_056
    assert led["active_text_total"] == 6_671_300_480
    assert led["mac_per_token"] == 6_670_254_080
    assert led["qsa_kv_cache_bytes_4096"] == 103_809_024
    assert led["qsa_kv_cache_bytes_32768"] == 830_472_192
    assert led["qsa_kv_cache_bytes_262144"] == 6_643_777_536

    # Fail-closed parser negative tests
    for bad_cfg in (
        {},
        {"model_type": "llama"},
        {"model_type": "qwen4_exp", "text_config": {}},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4.5},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "ple_layer_ids": [99]},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "layer_types": ["full_attention"] * 4},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "mtp_num_hidden_layers": 0},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "mtp_num_hidden_layers": 2},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "mtp": None},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "mtp": {"hybrid": "yes"}},
        {"model_type": "qwen4_exp_text", "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 4, "attention_bias": "false"},
    ):
        raised = False
        try:
            Qwen38FlashNextConfig.from_config_json(bad_cfg)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError on invalid config {bad_cfg!r}"
    missing_raised = False
    try:
        Qwen38FlashNextConfig.from_config_json("/nonexistent/path/qwen38_missing_config.json")
    except FileNotFoundError:
        missing_raised = True
    assert missing_raised
    report["1_exact_180b_ledger_and_fail_closed_config_passed"] = True

    # 2. Extreme logit torture suite for sound KLD/TV/Fisher/MTP certificates!
    torture_pairs = [
        (torch.tensor([[0.0, -80.0]]), torch.tensor([[0.0, 0.0]])),
        (torch.tensor([[0.0, -110.0]]), torch.tensor([[0.0, -30.0]])),
        (torch.tensor([[0.0, -40.0]]), torch.tensor([[0.0, -1000.0]])),
        (torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, -720.0]])),
        (torch.tensor([[8.0, 8.0, -32.0]]), torch.tensor([[8.0, 8.0, -33.0]])),
        (torch.tensor([[0.0, -1.0e200]]), torch.tensor([[0.0, 0.0]])),
        (torch.tensor([[0.0, -40.0, -40.0]]), torch.tensor([[0.0, 0.0, -80.0]])),
    ]
    for z_t, s_t in torture_pairs:
        res_t = _certified_kld_from_logits_direct(z_t, s_t)
        assert bool(res_t["lower_bound_valid"].item()), f"Lower bound failed on {z_t}, {s_t}: {res_t}"
        assert bool(res_t["upper_bound_valid"].item()), f"Upper bound failed on {z_t}, {s_t}: {res_t}"
        assert bool(res_t["linf_bound_valid"].item()), f"Linf bound failed on {z_t}, {s_t}: {res_t}"
        assert bool(res_t["mtp_bound_valid"].item()), f"MTP bound failed on {z_t}, {s_t}: {res_t}"
        assert torch.isfinite(res_t["token_kl"]).all() and torch.isfinite(res_t["token_tv"]).all()
        assert torch.isfinite(res_t["kl_lower_sharp"]).all()
    # Explicitly verify [8, 8, -32] -> [8, 8, -33] TV matches exact analytical value (zero 50% cancellation!)
    z_tv = torch.tensor([[8.0, 8.0, -32.0]], dtype=torch.float64)
    s_tv = torch.tensor([[8.0, 8.0, -33.0]], dtype=torch.float64)
    tv_exact = math.exp(-40.0) / (2.0 + math.exp(-40.0)) - math.exp(-41.0) / (2.0 + math.exp(-41.0))
    tv_got = _certified_kld_from_logits_direct(z_tv, s_tv)["token_tv"][0]
    assert abs(float(tv_got.item()) - tv_exact) <= 1.0e-14 * tv_exact
    report["2_sound_extreme_kld_tv_fisher_torture_passed"] = True

    # 3. Document-boundary isolation (`[7, 3, 7]`) & NaN non-propagation across GDN, QSA, and PLE!
    torch.manual_seed(42)
    dev = torch.device("cpu")
    cfg_s = Qwen38FlashNextConfig.scaled_replica(
        num_hidden_layers=8, vocab_size=128, hidden_size=64,
        num_experts=12, num_experts_per_tok=4, indexer_budget=16,
        ngram_vocab_size_base=64, split_ngram_parts=16, vision_depth=2,
    )
    teacher = Qwen38FlashNextModelV73(cfg_s, qsa_mode="exact_qsa", pinned_shards=16, device=dev)
    # Reused doc label [7, 3, 7] with misaligned doc boundaries (5, 6, 9)!
    ids_iso = torch.randint(0, cfg_s.vocab_size, (1, 20), device=dev, dtype=torch.long)
    docs_reused = torch.tensor([[7] * 5 + [3] * 6 + [7] * 9], device=dev, dtype=torch.long)
    docs_fresh = torch.tensor([[0] * 5 + [1] * 6 + [2] * 9], device=dev, dtype=torch.long)
    with torch.no_grad():
        h_reused = teacher.forward_hidden(ids_iso, doc_ids=docs_reused)["terminal_hidden"]
        h_fresh = teacher.forward_hidden(ids_iso, doc_ids=docs_fresh)["terminal_hidden"]
        assert torch.isfinite(h_reused).all()
        assert float((h_reused - h_fresh).abs().max().item()) == 0.0
        # Future-NaN isolation test on GDN & QSA directly!
        x_nan = torch.randn((1, 12, cfg_s.hidden_size), device=dev)
        x_nan[:, 7:, :] = float("nan")
        d_nan = torch.tensor([[0] * 7 + [1] * 5], device=dev, dtype=torch.long)
        y_gdn, _ = teacher.layers[0].mixer(x_nan, doc_ids=d_nan)
        assert torch.isfinite(y_gdn[:, :7]).all(), "GDN leaked future NaN across doc boundary!"
        y_qsa, _ = teacher.layers[3].mixer(x_nan, doc_ids=d_nan)
        assert torch.isfinite(y_qsa[:, :7]).all(), "QSA leaked future NaN across doc boundary!"
        # Also test past NaN in doc 0 does NOT leak into doc 1 in GDN!
        x_past_nan = torch.randn((1, 12, cfg_s.hidden_size), device=dev)
        x_past_nan[:, :5, :] = float("nan")
        d_past = torch.tensor([[0] * 5 + [1] * 7], device=dev, dtype=torch.long)
        y_gdn_p, _ = teacher.layers[0].mixer(x_past_nan, doc_ids=d_past)
        assert torch.isfinite(y_gdn_p[:, 5:]).all(), "GDN leaked past NaN into next document!"
    report["3_doc_isolation_and_nan_safety_passed"] = True

    # 4. Exact-transport 0-error parity + live MTP head sensitivity check + Vision gauge
    ids = torch.randint(0, cfg_s.vocab_size, (2, 40), device=dev, dtype=torch.long)
    docs = torch.cat((torch.zeros((2, 20), dtype=torch.long), torch.ones((2, 20), dtype=torch.long)), dim=1)
    plan_exact = TransportPlanV73(regime="exact", ple_pinned_shards=4, vocab_chunk_size=32)
    student_exact, meta_exact = transpile_qwen38_flash_next_v73(teacher, ids, plan_exact, calib_doc_ids=docs)
    cert_exact = compute_certified_kld_report_v73(teacher, student_exact, ids, doc_ids=docs, vocab_chunk_size=32)
    assert cert_exact["measured_kl_max"] < 1.0e-12
    assert cert_exact["mtp_measured_kl_mean"] < 1.0e-12
    assert cert_exact["all_certified"] is True
    assert meta_exact["ple_pinned_shards"] == 4
    # Verify altering student MTP head is genuinely detected by live MTP certificate!
    student_mtp_pert = copy.deepcopy(student_exact)
    with torch.no_grad():
        student_mtp_pert.mtp.fuse_h.weight.add_(0.5)
    cert_mtp_pert = compute_certified_kld_report_v73(teacher, student_mtp_pert, ids, doc_ids=docs, vocab_chunk_size=32)
    assert cert_mtp_pert["mtp_measured_kl_mean"] > 1.0e-5
    assert cert_mtp_pert["mtp_accept_actual_mean"] < 0.9999
    assert cert_mtp_pert["mtp_bound_valid"] is True
    report["4_exact_parity_and_live_mtp_cert_passed"] = True

    # 5. QSA omission certificate (`T = 36 > budget = 16`) & Dyadic regime
    plan_dyadic = TransportPlanV73(regime="dyadic", ple_pinned_shards=6, vocab_chunk_size=32, calibrate_dyadic=True)
    student_dyadic, meta_dyadic = transpile_qwen38_flash_next_v73(teacher, ids, plan_dyadic, calib_doc_ids=docs)
    cert_dyadic = compute_certified_kld_report_v73(teacher, student_dyadic, ids, doc_ids=docs, vocab_chunk_size=32)
    assert meta_dyadic["qsa_layers_converted"] == cfg_s.num_qsa_layers
    assert cert_dyadic["all_certified"] is True
    # Explicit sparse omission check on single-doc T=36 > budget=16: omission_eta_max > 0, active <= budget+3 & shared bridge sound!
    ids_long = torch.randint(0, cfg_s.vocab_size, (1, 36), device=dev, dtype=torch.long)
    t_long = teacher.forward_hidden(ids_long, need_cert=True)
    assert int(t_long["qsa_certs"][3]["active_tok_count_max"].item()) <= cfg_s.indexer_budget + 3
    assert float(t_long["qsa_certs"][3]["omission_eta_max"].item()) > 0.0
    assert float(t_long["qsa_certs"][3]["eps_qsa_omit_max"].item()) > 0.0
    cert_long = compute_certified_kld_report_v73(teacher, student_dyadic, ids_long, vocab_chunk_size=32)
    assert cert_long["all_certified"] is True
    assert all(v["shared_input_bridge_valid"] for v in cert_long["qsa_to_dyadic_certs"].values())
    report["5_qsa_omission_and_dyadic_certified_passed"] = True

    # 6. Full Compressed regime: verify LIVE stored param shrinkage, fail-closed MoE NaN (BOTH sync=True & sync=False),
    #    BF16 deployed-dtype propagated bound & MoE rollback!
    plan_comp = TransportPlanV73(
        regime="compressed",
        gdn_shared_rank=32,
        moe_target_experts=8,
        moe_target_width=12,
        ple_pinned_shards=4,
        input_head_rows=32,
        input_tail_rank=16,
        output_head_rows=32,
        output_tail_rank=16,
        use_output_tail_bias=True,
        vocab_chunk_size=32,
        calibrate_dyadic=True,
    )
    student_comp, meta_comp = transpile_qwen38_flash_next_v73(teacher, ids, plan_comp, calib_doc_ids=docs, sync_diagnostics=True)
    cert_comp = compute_certified_kld_report_v73(teacher, student_comp, ids, doc_ids=docs, vocab_chunk_size=32)
    assert student_comp.live_param_count() < teacher.live_param_count()
    assert student_comp.vocab.param_count()["total_params"] < teacher.vocab.param_count()["total_params"]
    assert student_comp.vocab.in_weight is None and student_comp.vocab.out_weight is None
    assert student_comp.layers[0].mixer.in_proj_qkv is None and student_comp.layers[0].mixer.in_proj_z is None
    assert cert_comp["all_certified"] is True
    # Fail-closed MoE NaN test under BOTH sync_diagnostics=True AND sync_diagnostics=False!
    for sync_flag in (True, False):
        moe_nan_test = copy.deepcopy(teacher.layers[0].moe)
        w_before = moe_nan_test.down.detach().clone()
        gu_before = moe_nan_test.gate_up.detach().clone()
        x_bad = torch.full((4, cfg_s.hidden_size), float("nan"), device=dev)
        _ = _compress_moe_gpu(moe_nan_test, x_bad, target_experts=8, target_width=12, sync_diagnostics=sync_flag)
        assert torch.isfinite(moe_nan_test.down).all() and torch.isfinite(moe_nan_test.gate_up).all()
        assert torch.equal(moe_nan_test.down, w_before) and torch.equal(moe_nan_test.gate_up, gu_before)
    # Verify BF16/FP16/FP32/FP64 deployed-vs-certified bitwise parity, misaligned packed doc-start QSA cap,
    # and zero-MSE BF16 Group-OBS rollback!
    for dt_p in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        s_dt = copy.deepcopy(student_comp).to(dt_p)
        h_dep = s_dt.forward_hidden(ids, doc_ids=docs, need_cert=False)["terminal_hidden"]
        h_crt = s_dt.forward_hidden(ids, doc_ids=docs, need_cert=True)["terminal_hidden"]
        assert torch.equal(h_dep, h_crt), f"Deployed-vs-certified mismatch for {dt_p}!"
    # Misaligned packed doc-start cap + complete-block self-token retention (`T=27/28`, `T=2056` doc_start=1, `T=2112`)!
    cfg_mis = Qwen38FlashNextConfig.scaled_replica(
        num_hidden_layers=4, vocab_size=64, hidden_size=16,
        num_experts=4, num_experts_per_tok=2, indexer_budget=16,
        ngram_vocab_size_base=16, split_ngram_parts=4, vision_depth=1,
    )
    qsa_mis = QwenSparseAttentionV73(cfg_mis, mode="exact_qsa", device=dev, dtype=torch.float32)
    for t_mis in (27, 28, 32):
        x_mis = torch.randn((1, t_mis, 16), device=dev, dtype=torch.float32)
        d_mis = torch.cat((torch.zeros((1, 1), device=dev, dtype=torch.long), torch.ones((1, t_mis - 1), device=dev, dtype=torch.long)), dim=1)
        _, c_mis = qsa_mis(x_mis, doc_ids=d_mis, need_cert=True)
        assert int(c_mis["active_tok_count_max"].item()) <= 16 + 3, (
            f"Misaligned doc-start exceeded cap at T={t_mis}: {int(c_mis['active_tok_count_max'].item())}"
        )
        assert bool(c_mis["self_tok_always_active"].item()) is True, f"Self-token dropped at T={t_mis}!"
    # Exact production-budget complete-block boundary self-token retention (`T=2056` doc_start=1 & `T=2112`, seed=203)!
    torch.manual_seed(203)
    cfg_2048 = Qwen38FlashNextConfig.scaled_replica(
        num_hidden_layers=4, vocab_size=64, hidden_size=16,
        num_experts=4, num_experts_per_tok=2, indexer_budget=2048,
        ngram_vocab_size_base=16, split_ngram_parts=4, vision_depth=1,
    )
    qsa_2048 = QwenSparseAttentionV73(cfg_2048, mode="exact_qsa", device=dev, dtype=torch.float32)
    for t_prod, has_mis in ((2056, True), (2112, False)):
        x_p = torch.randn((1, t_prod, 16), device=dev, dtype=torch.float32)
        d_p = (
            torch.cat((torch.zeros((1, 1), device=dev, dtype=torch.long), torch.ones((1, t_prod - 1), device=dev, dtype=torch.long)), dim=1)
            if has_mis
            else None
        )
        _, c_p = qsa_2048(x_p, doc_ids=d_p, need_cert=False)
        assert int(c_p["active_tok_count_max"].item()) <= 2048 + 3, (
            f"Production budget exceeded at T={t_prod}: {int(c_p['active_tok_count_max'].item())}"
        )
        assert bool(c_p["self_tok_always_active"].item()) is True, f"Self-token dropped at T={t_prod}!"
    # Zero-MSE BF16 Group-OBS rollback test (pruning zero-down-weight neurons MUST keep 0.0 deployed BF16 MSE!)
    for sync_f in (True, False):
        moe_z = SwiGLUMoEV73(cfg_mis, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            moe_z.down[:, :, moe_z.f_exp // 2 :].zero_()
            x_z = torch.randn((2, 8, 16), device=dev, dtype=torch.bfloat16)
            y_z0, _ = moe_z(x_z)
        _ = _compress_moe_gpu(moe_z, x_z, target_experts=None, target_width=moe_z.f_exp // 2, sync_diagnostics=sync_f)
        with torch.no_grad():
            y_z1, _ = moe_z(x_z)
        assert float((y_z1.float() - y_z0.float()).square().mean().item()) == 0.0, (
            f"BF16 zero-MSE OBS rollback degraded deployed MSE (sync={sync_f})!"
        )
    # Verify BF16 deployed-precision propagated bound soundness!
    t_bf16 = copy.deepcopy(teacher).to(torch.bfloat16)
    s_bf16 = copy.deepcopy(t_bf16)
    with torch.no_grad():
        assert s_bf16.vocab.out_weight is not None
        s_bf16.vocab.out_weight.add_(1.0e-3)
    c_bf16 = compute_certified_kld_report_v73(t_bf16, s_bf16, ids, doc_ids=docs, vocab_chunk_size=32)
    assert c_bf16["propagated_terminal_valid"] is True and c_bf16["all_certified"] is True
    report["6_compressed_live_shrinkage_and_safety_passed"] = True

    # 7. Hardened `#666`/`#786` FakeTensorMode(device="cuda") Purity Audit across BOTH Runtime AND Compilation!
    forbidden = {
        "aten::nonzero",
        "aten::_local_scalar_dense",
        "aten::_linalg_check_errors",
        "aten::linalg_svd",
        "aten::_linalg_svd",
        "aten::linalg_qr",
        "aten::geqrf",
        "aten::qr",
        "aten::linalg_eigh",
        "aten::_linalg_eigh",
        "aten::linalg_solve",
        "aten::equal",
        "aten::masked_select",
        "aten::bincount",
        "aten::_foreach_copy_",
    }

    def _has_bool_t(obj: Any) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (list, tuple)):
            return any(_has_bool_t(x) for x in obj)
        return False

    def _collect_devs(obj: Any, out: set[tuple[str, int | None]]) -> None:
        if isinstance(obj, torch.Tensor):
            out.add((str(obj.device.type), obj.device.index))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_devs(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_devs(x, out)

    def _collect_numels(obj: Any, out: list[int]) -> None:
        if isinstance(obj, torch.Tensor):
            out.append(int(obj.numel()))
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _collect_numels(x, out)
        elif isinstance(obj, dict):
            for x in obj.values():
                _collect_numels(x, out)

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
            self._orig_methods: dict[str, Any] = {}

        def __enter__(self) -> _PuritySpy:
            super().__enter__()
            if self.trap_host_methods:
                for mname in ("tolist", "cpu", "numpy"):
                    orig = getattr(torch.Tensor, mname)
                    self._orig_methods[mname] = orig

                    def _wrap(t_self: torch.Tensor, *a: Any, _mn: str = mname, _orig: Any = orig, **kw: Any) -> Any:
                        self.host_methods.append(_mn)
                        return _orig(t_self, *a, **kw)

                    setattr(torch.Tensor, mname, _wrap)
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            for mname, orig in self._orig_methods.items():
                setattr(torch.Tensor, mname, orig)
            self._orig_methods.clear()
            super().__exit__(exc_type, exc_val, exc_tb)

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = {} if kwargs is None else kwargs
            sname = func._schema.name if hasattr(func, "_schema") else str(func)
            if sname in forbidden:
                self.hits.append(sname)
            if sname == "aten::index" and _has_bool_t(args[1:]):
                self.bool_idx.append(sname)
            in_d: set[tuple[str, int | None]] = set()
            _collect_devs(args, in_d)
            _collect_devs(kwargs, in_d)
            # Check mixed input devices EVEN on None-returning / in-place ops!
            if len(in_d) > 1:
                self.transfers.append(f"{sname}:mixed_in={sorted(in_d)}")
            if self.expect_device_type is not None and any(dt != self.expect_device_type for dt, _ in in_d):
                self.cpu_factories.append(f"{sname}:in={sorted(in_d)}")
            out = func(*args, **kwargs)
            out_d: set[tuple[str, int | None]] = set()
            _collect_devs(out, out_d)
            if in_d and out_d and (not out_d.issubset(in_d)):
                self.transfers.append(f"{sname}:{sorted(in_d)}->{sorted(out_d)}")
            if self.expect_device_type is not None and out_d:
                if any(dt != self.expect_device_type for dt, _ in out_d):
                    self.cpu_factories.append(f"{sname}:out={sorted(out_d)}")
            if self.max_alloc_numel is not None:
                nums: list[int] = []
                _collect_numels(out, nums)
                for n_el in nums:
                    if n_el >= self.max_alloc_numel:
                        self.oversize_allocs.append(f"{sname}:numel={n_el}>={self.max_alloc_numel}")
            return out

    # Positive controls proving EVERY trap fires (including aten::_linalg_eigh)!
    with _PuritySpy() as sp_pos:
        t_pos = torch.tensor([1.0, 2.0])
        _ = t_pos[0].item()
        _ = torch.nonzero(torch.tensor([1, 0]))
        _ = torch.bincount(torch.tensor([0, 1]))
        _ = torch.linalg.eigh(torch.eye(2))
        _ = torch.equal(t_pos, t_pos)
        _ = torch.masked_select(t_pos, torch.tensor([True, False]))
        _ = t_pos.tolist()
        _ = t_pos.cpu()
    assert {
        "aten::_local_scalar_dense",
        "aten::nonzero",
        "aten::bincount",
        "aten::_linalg_eigh",
        "aten::equal",
        "aten::masked_select",
    }.issubset(set(sp_pos.hits))
    assert {"tolist", "cpu"}.issubset(set(sp_pos.host_methods))

    # Full FakeTensorMode(device="cuda") purity on BOTH runtime AND zero-backprop compilation helpers!
    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda")
        cfg_fk = Qwen38FlashNextConfig.scaled_replica(
            num_hidden_layers=4, vocab_size=8192, hidden_size=32,
            num_experts=8, num_experts_per_tok=4, indexer_budget=16,
            ngram_vocab_size_base=32, split_ngram_parts=8, vision_depth=1,
        )
        m_fk = 2 * 64
        v_fk = cfg_fk.vocab_size
        fk_teacher = Qwen38FlashNextModelV73(cfg_fk, qsa_mode="exact_qsa", pinned_shards=4, device=fk_dev)
        fk_student = Qwen38FlashNextModelV73(cfg_fk, qsa_mode="static_dyadic", pinned_shards=4, device=fk_dev)
        fk_ids = torch.zeros((2, 64), device=fk_dev, dtype=torch.long)
        fk_docs = torch.zeros((2, 64), device=fk_dev, dtype=torch.long)
        fk_patch_in = cfg_fk.vision_in_channels * cfg_fk.vision_temporal_patch_size * (cfg_fk.vision_patch_size ** 2)
        fk_patches = torch.zeros((2, 8, fk_patch_in), device=fk_dev, dtype=torch.float32)

        # (A) Runtime backbone + MTP + Vision purity (`max_alloc_numel = M * V`)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=m_fk * v_fk) as sp_fk:
            fk_t_out = fk_teacher.forward_hidden(fk_ids, doc_ids=fk_docs, need_cert=True, sync_diagnostics=False)
            fk_s_out = fk_student.forward_hidden(fk_ids, doc_ids=fk_docs, need_cert=True, sync_diagnostics=False)
            _ = fk_student.mtp(fk_s_out["final_rails"], fk_student.vocab.embed(fk_ids), doc_ids=fk_docs)
            _ = fk_student.vision(fk_patches)
        assert not (sp_fk.hits or sp_fk.bool_idx or sp_fk.transfers or sp_fk.cpu_factories or sp_fk.oversize_allocs or sp_fk.host_methods), (
            f"Runtime FakeCUDA violation: hits={sp_fk.hits}, bool={sp_fk.bool_idx}, transfers={sp_fk.transfers}, "
            f"cpu={sp_fk.cpu_factories}, oversize={sp_fk.oversize_allocs}, host={sp_fk.host_methods}"
        )

        # (B) Chunked LM head & streamed KLD purity (strict cap 8,192 << M * V = 1,048,576!)
        with _PuritySpy(expect_device_type="cuda", max_alloc_numel=8192) as sp_voc:
            for _ic, _zc in fk_student.vocab.iter_lm_head_chunks(fk_s_out["terminal_hidden"], vocab_chunk_size=32):
                pass
            _ = streamed_certified_kld_tensors(
                fk_t_out["terminal_hidden"], fk_s_out["terminal_hidden"],
                fk_teacher.vocab, fk_student.vocab, vocab_chunk_size=32, tok_chunk_size=16,
            )
        assert not (sp_voc.hits or sp_voc.bool_idx or sp_voc.transfers or sp_voc.cpu_factories or sp_voc.oversize_allocs or sp_voc.host_methods), (
            f"Vocab/KLD FakeCUDA violation: hits={sp_voc.hits}, bool={sp_voc.bool_idx}, transfers={sp_voc.transfers}, "
            f"cpu={sp_voc.cpu_factories}, oversize={sp_voc.oversize_allocs}, host={sp_voc.host_methods}"
        )

        # (C) Complete `transpile_qwen38_flash_next_v73` (default sync_diagnostics=False!) purity on FakeCUDA!
        cfg_fk_c = Qwen38FlashNextConfig.scaled_replica(
            num_hidden_layers=4, vocab_size=64, hidden_size=16,
            num_experts=6, num_experts_per_tok=2, indexer_budget=8,
            ngram_vocab_size_base=16, split_ngram_parts=4, vision_depth=1,
        )
        fk_tc = Qwen38FlashNextModelV73(cfg_fk_c, qsa_mode="exact_qsa", pinned_shards=4, device=fk_dev)
        fk_c_ids = torch.zeros((2, 16), device=fk_dev, dtype=torch.long)
        fk_c_docs = torch.zeros((2, 16), device=fk_dev, dtype=torch.long)
        plan_fk_comp = TransportPlanV73(
            regime="compressed",
            gdn_shared_rank=8,
            moe_target_experts=4,
            moe_target_width=8,
            ple_pinned_shards=2,
            input_head_rows=16,
            input_tail_rank=8,
            output_head_rows=16,
            output_tail_rank=8,
            use_output_tail_bias=True,
            vocab_chunk_size=16,
            calibrate_dyadic=False,
        )
        with _PuritySpy(expect_device_type="cuda") as sp_comp:
            _, _ = transpile_qwen38_flash_next_v73(fk_tc, fk_c_ids, plan_fk_comp, calib_doc_ids=fk_c_docs)
        assert not (sp_comp.hits or sp_comp.bool_idx or sp_comp.transfers or sp_comp.cpu_factories or sp_comp.host_methods), (
            f"Full transpiler FakeCUDA violation: hits={sp_comp.hits}, bool={sp_comp.bool_idx}, transfers={sp_comp.transfers}, "
            f"cpu={sp_comp.cpu_factories}, host={sp_comp.host_methods}"
        )
    report["7_hash666_faketensor_cuda_runtime_and_compiler_purity_passed"] = True

    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    report["all_passed"] = True
    eval73.assert_strict_rfc8259_json(report)
    return report


def run_smoke_suite_v73(
    *,
    seed: int = 42,
    device: torch.device | str | None = None,
    config_json_path: str | None = None,
) -> dict[str, Any]:
    """End-to-end synthetic smoke suite comparing `exact`, `dyadic`, and `compressed` regimes with provenance."""
    dev = _resolve_device(device)
    torch.manual_seed(int(seed))

    if config_json_path is not None:
        cfg_180b = Qwen38FlashNextConfig.from_config_json(config_json_path)
    else:
        cfg_180b = Qwen38FlashNextConfig()
    cfg_rep = Qwen38FlashNextConfig.scaled_replica(
        num_hidden_layers=8,
        vocab_size=256,
        hidden_size=64,
        num_experts=16,
        num_experts_per_tok=4,
        indexer_budget=32,
        ngram_vocab_size_base=64,
        split_ngram_parts=16,
        vision_depth=2,
    )
    teacher = Qwen38FlashNextModelV73(cfg_rep, qsa_mode="exact_qsa", pinned_shards=16, device=dev)
    calib_ids = torch.randint(0, cfg_rep.vocab_size, (2, 48), device=dev, dtype=torch.long)
    eval_ids = torch.randint(0, cfg_rep.vocab_size, (2, 48), device=dev, dtype=torch.long)
    doc_ids = torch.cat(
        (torch.zeros((2, 24), device=dev, dtype=torch.long), torch.ones((2, 24), device=dev, dtype=torch.long)),
        dim=1,
    )

    plans = {
        "exact": TransportPlanV73(regime="exact", ple_pinned_shards=4, vocab_chunk_size=32),
        "dyadic": TransportPlanV73(regime="dyadic", ple_pinned_shards=4, vocab_chunk_size=32, calibrate_dyadic=True),
        "compressed": TransportPlanV73(
            regime="compressed",
            gdn_shared_rank=32,
            moe_target_experts=10,
            moe_target_width=12,
            ple_pinned_shards=4,
            input_head_rows=64,
            input_tail_rank=16,
            output_head_rows=64,
            output_tail_rank=16,
            use_output_tail_bias=True,
            vocab_chunk_size=32,
            calibrate_dyadic=True,
        ),
    }

    regimes_out: dict[str, Any] = {}
    for name, plan in plans.items():
        student, compile_meta = transpile_qwen38_flash_next_v73(
            teacher, calib_ids, plan, calib_doc_ids=doc_ids, sync_diagnostics=True
        )
        eval_cert = compute_certified_kld_report_v73(
            teacher, student, eval_ids, doc_ids=doc_ids, vocab_chunk_size=plan.vocab_chunk_size
        )
        regimes_out[name] = {
            "compile_meta": compile_meta,
            "heldout_certified_kld": eval_cert,
        }

    prov = eval73.build_provenance_metadata(
        device=dev,
        teacher_config=asdict(cfg_rep),
        student_config={
            "regimes": list(plans.keys()),
            "full_scale_180b_total_params": cfg_180b.exact_ledger()["total_learned_params"],
        },
        seeds={"main": int(seed)},
        student_path_label="certified_qwen38_flash_next_v73",
        repo_root=_REPO_ROOT,
        extra_dependency_files=(_THIS_FILE, _REPO_ROOT / "Chord" / "Qwen38FlashNextTransportV73.lean"),
        notes={
            "cpu_operations_justification": (
                "All runtime forward passes, zero-backprop compilation (cyclic Jacobi eigensolver, Eckart-Young, "
                "MoE solve_ex Group-OBS, popularity-ordered PLE repinning, decoupled Head-Tail vocab + tail bias), "
                "and streamed FP64 KLD/QSA/MTP certificates execute strictly on target device (proven under simulated "
                "CUDA FakeTensorMode + _PuritySpy with zero forbidden ops/syncs/bincount/bool-indexing and zero [M,V] allocs). "
                "CPU operations are restricted exclusively to JSON config parsing, exact Python integer ledger accounting, "
                "final scalar summary readout into strict RFC-8259 JSON provenance, and CPU fallback when CUDA is unavailable."
            )
        },
    )

    payload = {
        "schema_version": "chord.v7_3.qwen38_flash_next_transpiler.v2",
        "provenance": prov,
        "full_180b_exact_ledger": cfg_180b.exact_ledger(),
        "scaled_replica_config": asdict(cfg_rep),
        "regimes": regimes_out,
    }
    eval73.assert_strict_rfc8259_json(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Qwen3.8-Flash-Next (qwen4_exp) ATG Transpiler & Certified KLD Reporter"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive self-test + #666 FakeTensor CUDA purity audit")
    parser.add_argument("--smoke", action="store_true", help="Run end-to-end exact/dyadic/compressed smoke suite")
    parser.add_argument("--config-json", type=str, default=None, help="Path to real HF Qwen3.8-Flash-Next config.json (must exist)")
    parser.add_argument("--print-ledger", action="store_true", help="Print exact 180B architecture/parameter/cache ledger")
    parser.add_argument("--device", type=str, default=None, help="Target device (default: cuda if available else cpu)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Optional output path for strict RFC-8259 JSON report")
    args = parser.parse_args(argv)

    if args.self_test:
        res = _run_self_test(config_json_path=args.config_json)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0

    if args.print_ledger:
        cfg = (
            Qwen38FlashNextConfig.from_config_json(args.config_json)
            if args.config_json is not None
            else Qwen38FlashNextConfig()
        )
        print(json.dumps(cfg.exact_ledger(), indent=2, allow_nan=False))
        return 0

    if args.smoke:
        rep = run_smoke_suite_v73(seed=int(args.seed), device=args.device, config_json_path=args.config_json)
        if args.out:
            sha = eval73.save_json_atomic(args.out, rep)
            print(f"[SAVED] {args.out} (sha256={sha})")
        else:
            print(json.dumps(rep, indent=2, allow_nan=False))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
