# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Official EleutherAI `lm-evaluation-harness` Adapter & Scale Suite for Chord v6.7.

Subclasses official `lm_eval.api.model.TemplateLM` and registers `@register_model("chord_v67")`
so unmodified `lm_eval.simple_evaluate` and the upstream `lm-eval` CLI (via the built-in
`--lm-eval-cli` bootstrap) work directly with `ChordV67` checkpoints across Nano/T4 -> 125M ->
340M (`fla-org` protocol) -> 1.0B–1.3B scale presets:

  - **Upstream CLI Invocation (Fresh Interpreter):**
      `python -B -Werror benchmarks/v6_7_colab/eval_lm_harness_v67.py --lm-eval-cli \\
          --model chord_v67 --model_args checkpoint=/path/to/ckpt.pt,device=cuda \\
          --tasks wikitext,lambada_openai,piqa,hellaswag`
  - **Fail-Closed Discipline:**
      - Refuses to fabricate scores if `lm-eval` is unavailable.
      - Refuses to silently evaluate uninitialized weights unless `allow_random_init=True`
        is explicitly requested (e.g. unit self-tests).
      - Refuses to modulo-wrap or clip out-of-range token IDs when a tokenizer's vocabulary
        exceeds `ChordV67.vocab` or `models_chord_v66.MAX_VOCAB` (`16,383`).
      - Preserves checkpoint `semantic_mode` unless explicitly overridden, and validates
        `semantic_proj_mode` against the actual loaded model on EVERY construction path.
      - Refuses cross-boundary tokenizer merges in `_encode_pair` that would silently drop
        continuation content, and rejects unsupported stochastic/beam/penalty generation kwargs.
  - **All 3 Official `lm-eval` Primitives Verified Against Exact PyTorch Ground Truth:**
      1. `loglikelihood` / `_loglikelihood_tokens`: exact causal left-truncation + canonical
         unpadded singleton `[1, inplen]` forward passes per request (100% batch-size invariant!),
         canonical FP64-head/terminal `is_greedy`, FP32 log-softmax, FP64 continuation sum.
      2. `loglikelihood_rolling`: exact sliding-window perplexity via official
         `lm_eval.utils.get_rolling_token_windows` & `make_disjoint_window` using the same
         canonical unpadded singleton forward pass (skipping greedy resolution).
      3. `generate_until`: exact deterministic greedy decoding with equal-length prompt grouping
         (ZERO left-padding contamination of recurrent Delta/SuffixCopy states), canonical
         singleton FP64-head/terminal greedy decisions, earliest-offset multi-stop truncation,
         and strict allowlist.
  - **Parameter- & Lean-Verified Scale Presets (`nano_t4`, `small_125m`, `medium_340m_fla`,
    `flagship_1b`):** Documents dense vs Part V Clos-3 semantic head params, `O6` `4N` state
    bytes, and 7-step cubic Newton-Schulz FLOPs synchronized with `ATGVisionAndUnifiedOptV67.lean`.
  - **Optional Chord Pareto Diagnostics Sidecar (`--no-diagnostics` to disable):** Records exact
    `lm-eval` version, decode `tok/s`, theoretical recurrent state bytes (distinguished from
    current prefix-recomputation decode), peak VRAM, and batch-size-invariant unpadded semantic
    routing metrics.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

V67_DIR = Path(__file__).resolve().parent
REPO_ROOT = V67_DIR.parents[1]
for _d in (
    REPO_ROOT / "benchmarks" / "v6_1_colab",
    REPO_ROOT / "benchmarks" / "v6_4_colab",
    REPO_ROOT / "benchmarks" / "v6_5_colab",
    REPO_ROOT / "benchmarks" / "v6_6_colab",
    V67_DIR,
):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import models_chord_v62 as v62  # noqa: E402
import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as v67  # noqa: E402
import vision_chord_v67 as vis67  # noqa: E402

try:
    import lm_eval
    from lm_eval.api.instance import Instance
    from lm_eval.api.model import TemplateLM
    from lm_eval.api.registry import MODEL_REGISTRY, register_model
    from lm_eval.models.utils import (
        Collator,
        handle_stop_sequences,
        normalize_gen_kwargs,
        postprocess_generated_text,
    )
    from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
except Exception as _lm_eval_exc:
    raise ImportError(
        "Official EleutherAI `lm-eval` (`lm-evaluation-harness`) is required for "
        "`eval_lm_harness_v67.py` (refusing to fabricate synthetic scores). "
        "Install with `pip install lm-eval` or run via `uv run --with lm-eval ...`. "
        f"Underlying import error: {_lm_eval_exc}"
    ) from _lm_eval_exc


# ---------------------------------------------------------------------------
# Strict JSON, Hashing, Seeding & Argument Parsing Helpers
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Nonstandard JSON constant {val!r} is forbidden in benchmark outputs")


def _parse_finite_float(val: str) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite JSON float {val!r} is forbidden in benchmark outputs")
    return x


def _sanitize_json_obj(obj: Any) -> Any:
    """Convert numpy/torch scalars & Path objects cleanly; fail closed on nonfinite, complex, or non-0D tensors."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        if obj.is_complex():
            raise TypeError(f"Complex torch.Tensor ({obj.dtype}) is forbidden in strict JSON outputs")
        if obj.ndim != 0:
            raise TypeError(
                f"Cannot implicitly serialize non-0D torch.Tensor of shape {tuple(obj.shape)} (strict scalar required)"
            )
        return _sanitize_json_obj(obj.detach().cpu().item())
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            raise TypeError(f"Complex numpy.ndarray ({obj.dtype}) is forbidden in strict JSON outputs")
        if obj.ndim != 0:
            raise TypeError(
                f"Cannot implicitly serialize non-0D numpy.ndarray of shape {obj.shape} (strict scalar required)"
            )
        return _sanitize_json_obj(obj.item())
    if isinstance(obj, (complex, np.complexfloating)):
        raise TypeError(f"Complex number {obj!r} is forbidden in strict JSON outputs")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Nonfinite float {v!r} encountered during JSON serialization")
        return v
    if isinstance(obj, torch.dtype):
        return str(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def save_json_strict(path: Path, data: dict[str, Any]) -> None:
    """Atomic RFC-8259 JSON write rejecting NaN/Inf before touching disk."""
    clean = _sanitize_json_obj(data)
    payload = json.dumps(clean, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp, path)


def load_json_strict(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw, parse_constant=_reject_json_constant, parse_float=_parse_finite_float)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return obj


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"Cannot parse boolean value from {val!r}")


def _parse_opt_int(val: Any, default: int | None = None, *, name: str = "option") -> int | None:
    if val is None:
        return default
    if isinstance(val, str) and val.strip().lower() in ("", "none", "null"):
        return default
    return _require_strict_int(val, name)


def _parse_opt_str(val: Any, default: str | None = None) -> str | None:
    if val is None:
        return default
    s = str(val).strip()
    if s.lower() in ("", "none", "null"):
        return default
    return s


def get_lm_eval_version() -> str:
    try:
        return str(importlib.metadata.version("lm-eval"))
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(lm_eval, "__version__", "unknown"))


# ---------------------------------------------------------------------------
# Named Benchmark Suites & Lean-Synchronized Scale Preset Economics
# ---------------------------------------------------------------------------

SUITE_PRESETS: dict[str, tuple[str, ...]] = {
    "nano_t4": (
        "wikitext",
        "lambada_openai",
        "piqa",
        "hellaswag",
    ),
    "scale_125m": (
        "wikitext",
        "lambada_openai",
        "hellaswag",
        "piqa",
        "arc_easy",
        "sciq",
    ),
    "scale_340m_fla": (
        "wikitext",
        "lambada_openai",
        "hellaswag",
        "piqa",
        "arc_easy",
        "sciq",
        "boolq",
        "winogrande",
        "swde",
        "fda",
        "squadv2",
    ),
    "scale_1b_flagship": (
        "wikitext",
        "lambada_openai",
        "hellaswag",
        "piqa",
        "arc_easy",
        "sciq",
        "boolq",
        "winogrande",
        "swde",
        "fda",
        "squadv2",
        "arc_challenge",
        "openbookqa",
        "mmlu",
        "drop",
        "triviaqa",
        "nq_open",
    ),
}


@dataclass(frozen=True)
class ChordV67ScalePreset:
    name: str
    dim: int
    depth: int
    n_heads: int
    max_len: int
    window: int
    chunk_size: int
    vocab_reference: int
    vocab_current_native: int
    tokenizer_reference: str
    enable_semantic_head: bool = True
    semantic_k_reads: int = 8
    semantic_d_mem: int = 64
    vis_dim: int = 128
    tie_embeddings: bool = True
    n_protected_heads: int = 1
    recommended_suite: str = "nano_t4"
    notes: str = ""

    def to_model_kwargs(
        self,
        *,
        vocab: int | None = None,
        max_len: int | None = None,
        semantic_proj_mode: str = "dense",
        semantic_mode: str = "dense",
    ) -> dict[str, Any]:
        eff_vocab = int(self.vocab_current_native if vocab is None else vocab)
        eff_max_len = int(self.max_len if max_len is None else max_len)
        return {
            "vocab": eff_vocab,
            "dim": int(self.dim),
            "depth": int(self.depth),
            "n_heads": int(self.n_heads),
            "max_len": eff_max_len,
            "tie_embeddings": bool(self.tie_embeddings),
            "window": int(self.window),
            "chunk_size": int(self.chunk_size),
            "enable_vision": False,
            "vis_dim": int(self.vis_dim),
            "enable_semantic_head": bool(self.enable_semantic_head),
            "semantic_k_reads": int(self.semantic_k_reads),
            "semantic_d_mem": int(self.semantic_d_mem),
            "semantic_mode": str(semantic_mode),
            "semantic_proj_mode": str(semantic_proj_mode),
            "n_protected_heads": int(self.n_protected_heads),
        }


SCALE_PRESETS: dict[str, ChordV67ScalePreset] = {
    "nano_t4": ChordV67ScalePreset(
        name="nano_t4",
        dim=512,
        depth=8,
        n_heads=8,
        max_len=1024,
        window=24,
        chunk_size=32,
        vocab_reference=16000,
        vocab_current_native=16000,
        tokenizer_reference="byte (V=258) or 16K BPE (<= v66.MAX_VOCAB=16383)",
        semantic_k_reads=8,
        semantic_d_mem=64,
        vis_dim=128,
        recommended_suite="nano_t4",
        notes="Fast Tesla T4 checkpoint verification scale (~13.7M dense-sem / ~12.3M Clos3-sem at V=16K).",
    ),
    "small_125m": ChordV67ScalePreset(
        name="small_125m",
        dim=1536,
        depth=20,
        n_heads=12,
        max_len=2048,
        window=32,
        chunk_size=32,
        vocab_reference=50257,
        vocab_current_native=16000,
        tokenizer_reference="gpt2 (V=50257; requires extended-vocab SuffixCopy > 16383)",
        semantic_k_reads=24,
        semantic_d_mem=64,
        vis_dim=128,
        recommended_suite="scale_125m",
        notes="125M-class scale (~141.0M dense-sem / ~127.6M Clos3-sem at GPT-2 V=50257).",
    ),
    "medium_340m_fla": ChordV67ScalePreset(
        name="medium_340m_fla",
        dim=3072,
        depth=26,
        n_heads=24,
        max_len=2048,
        window=32,
        chunk_size=64,
        vocab_reference=50304,
        vocab_current_native=16000,
        tokenizer_reference="EleutherAI/gpt-neox-20b (V=50254, padded 50304; requires >16383 vocab)",
        semantic_k_reads=48,
        semantic_d_mem=64,
        vis_dim=128,
        recommended_suite="scale_340m_fla",
        notes="340M fla-org comparison scale (~393.2M dense-sem / ~338.9M Clos3-sem at V=50304).",
    ),
    "flagship_1b": ChordV67ScalePreset(
        name="flagship_1b",
        dim=4096,
        depth=72,
        n_heads=32,
        max_len=4096,
        window=32,
        chunk_size=64,
        vocab_reference=50304,
        vocab_current_native=16000,
        tokenizer_reference="EleutherAI/gpt-neox-20b (V=50254, padded 50304; requires >16383 vocab)",
        semantic_k_reads=64,
        semantic_d_mem=64,
        vis_dim=128,
        recommended_suite="scale_1b_flagship",
        notes="1.0B–1.1B flagship scale (~1.105B dense-sem / ~1.008B Clos3-sem at V=50304).",
    ),
}


def _factorize_clos3(d: int) -> tuple[int, int]:
    """Exact `(a, b)` factorization matching `models_chord_v62.ClosMonarchLinear`."""
    with torch.device("meta"):
        lin = v62.ClosMonarchLinear(d, d, factors=3)
    return int(lin.a), int(lin.b)


def _rect_ns_cubic_flops(m: int, n: int, steps: int = 7) -> int:
    """Exact Lean `rectNSCubicFlops m n T = 4 * T * m * n * min(m, n)`."""
    return int(4 * steps * m * n * min(m, n))


def _clos3_params_nat(m: int, a: int, b: int) -> int:
    """Exact Lean `clos3ParamsNat m a b = m * (a * b) * (2 * a + b)`."""
    return int(m * (a * b) * (2 * a + b))


def _clos3_ns_flops(m: int, a: int, b: int, steps: int = 7) -> int:
    """Exact Lean `clos3NSFlops m a b T = 4 * T * m * (a * b) * (2 * a^2 + b^2)`."""
    return int(4 * steps * m * (a * b) * (2 * a * a + b * b))


def compute_scale_preset_economics(
    preset_name: str,
    *,
    vocab_override: int | None = None,
    ns_steps: int = 7,
) -> dict[str, Any]:
    """Compute exact parameter counts (dense vs Part V Clos-3 semantic head), O6 4N bytes,
    and 7-step cubic NS FLOPs synchronized 1-to-1 with `ATGVisionAndUnifiedOptV67.lean` Part V.

    Uses `torch.device("meta")` instantiation of real `ChordV67` (0-parameter error!) for
    backbone + embeddings, adjusting the tied embedding table cleanly when `vocab_reference`
    exceeds the current `v66.MAX_VOCAB` (`16,383`) SuffixCopy bit-packing cap.
    """
    if preset_name not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale preset {preset_name!r}; expected one of {tuple(SCALE_PRESETS)}")
    p = SCALE_PRESETS[preset_name]
    target_vocab = int(p.vocab_reference if vocab_override is None else vocab_override)
    meta_vocab = min(target_vocab, int(v66.MAX_VOCAB))
    d = int(p.dim)
    d_fine = int(p.vis_dim)
    k_read = int(p.semantic_k_reads)
    d_mem = int(p.semantic_d_mem)
    if k_read * d_mem != d:
        raise ValueError(
            f"Preset {preset_name} violates Lean Part V invariant k_reads*d_mem == dim "
            f"({k_read}*{d_mem} != {d})"
        )

    # Exact meta-device instantiation of real ChordV67 (zero RAM allocation, exact param truth!)
    with torch.device("meta"):
        m_meta = v67.ChordV67(
            vocab=meta_vocab,
            dim=d,
            depth=p.depth,
            n_heads=p.n_heads,
            max_len=p.max_len,
            tie_embeddings=p.tie_embeddings,
            window=p.window,
            chunk_size=p.chunk_size,
            enable_vision=False,
            vis_dim=d_fine,
            enable_semantic_head=p.enable_semantic_head,
            semantic_k_reads=k_read,
            semantic_d_mem=d_mem,
            n_protected_heads=p.n_protected_heads,
        )
        meta_unique_params = int(sum(param.numel() for param in m_meta.parameters()))
        meta_sem_params = (
            int(sum(param.numel() for param in m_meta.semantic_head.parameters()))
            if m_meta.semantic_head is not None
            else 0
        )

    # Exact embedding delta if target_vocab != meta_vocab (tied vs untied)
    emb_mult = 1 if p.tie_embeddings else 2
    emb_delta = (target_vocab - meta_vocab) * d * emb_mult
    total_params_dense_sem = int(meta_unique_params + emb_delta)

    # Exact Lean Part V semantic head equations (`ATGVisionAndUnifiedOptV67.lean:11033-11124`)
    a, b = _factorize_clos3(d)
    a_f, b_f = _factorize_clos3(d_fine)
    if d % d_fine != 0:
        raise ValueError(f"Preset {preset_name}: dim={d} must be divisible by vis_dim={d_fine}")
    m_f = d // d_fine

    dense_sem_params = int(6 * d * d + 2 * d * d_fine + 3 * d + 2 * k_read)
    if p.enable_semantic_head and meta_sem_params != dense_sem_params:
        raise AssertionError(
            f"SemanticEvidenceHeadV67 meta params {meta_sem_params} != Lean dense formula {dense_sem_params}"
        )
    clos3_sem_params = int(
        4 * _clos3_params_nat(1, a, b)
        + 2 * _clos3_params_nat(m_f, a_f, b_f)
        + d * 2
        + _clos3_params_nat(2, a, b)
        + d
        + 2 * k_read
    )
    sem_param_savings = dense_sem_params - clos3_sem_params
    total_params_clos3_sem = int(total_params_dense_sem - (sem_param_savings if p.enable_semantic_head else 0))

    dense_sem_ns_flops = int(
        4 * _rect_ns_cubic_flops(d, d, ns_steps)
        + 2 * _rect_ns_cubic_flops(d, d_fine, ns_steps)
        + _rect_ns_cubic_flops(d, 2, ns_steps)
        + _rect_ns_cubic_flops(d, 2 * d, ns_steps)
    )
    clos3_sem_ns_flops = int(
        4 * _clos3_ns_flops(1, a, b, ns_steps)
        + 2 * _clos3_ns_flops(m_f, a_f, b_f, ns_steps)
        + _rect_ns_cubic_flops(d, 2, ns_steps)
        + _clos3_ns_flops(2, a, b, ns_steps)
    )
    sem_ns_speedup = float(dense_sem_ns_flops) / float(clos3_sem_ns_flops)

    return {
        "preset": preset_name,
        "recommended_suite": p.recommended_suite,
        "suite_tasks": list(SUITE_PRESETS[p.recommended_suite]),
        "dim": d,
        "depth": int(p.depth),
        "n_heads": int(p.n_heads),
        "max_len": int(p.max_len),
        "window": int(p.window),
        "chunk_size": int(p.chunk_size),
        "vocab": target_vocab,
        "supported_by_current_v66_max_vocab": bool(target_vocab <= int(v66.MAX_VOCAB)),
        "current_v66_max_vocab": int(v66.MAX_VOCAB),
        "tokenizer_reference": p.tokenizer_reference,
        "clos3_factors_rail": [a, b],
        "clos3_factors_fine": [m_f, a_f, b_f],
        "semantic_head_params_dense": dense_sem_params,
        "semantic_head_params_clos3": clos3_sem_params,
        "semantic_head_param_savings": sem_param_savings,
        "total_params_dense_sem": total_params_dense_sem,
        "total_params_clos3_sem": total_params_clos3_sem,
        "o6_persistent_bytes_dense_sem": int(4 * total_params_dense_sem),
        "o6_persistent_bytes_clos3_sem": int(4 * total_params_clos3_sem),
        "adamw_persistent_bytes_dense_sem": int(8 * total_params_dense_sem),
        "semantic_head_ns_flops_dense": dense_sem_ns_flops,
        "semantic_head_ns_flops_clos3": clos3_sem_ns_flops,
        "semantic_head_ns_speedup": round(sem_ns_speedup, 2),
        "ns_steps": int(ns_steps),
        "notes": p.notes,
    }


# ---------------------------------------------------------------------------
# Tokenizers: Built-In Lossless Byte Tokenizer + Fail-Closed HF AutoTokenizer
# ---------------------------------------------------------------------------

class ChordByteTokenizer:
    """Lossless UTF-8 byte tokenizer (`V = 258`: bytes `0..255`, `eot = 256`, `pad = 257`).

    Works 100% offline with zero HuggingFace downloads and natively fits inside
    `models_chord_v66.MAX_VOCAB` (`16,383`).
    """

    vocab_size: int = 258
    eot_token_id: int = 256
    pad_token_id: int = 257
    prefix_token_id: int = 256
    eos_token: str = "<|endoftext|>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            raw = bytes(int(t) for t in token_ids if 0 <= int(t) <= 255)
            return raw.decode("utf-8", errors="replace")
        parts: list[str] = []
        buf = bytearray()
        for t in token_ids:
            ti = int(t)
            if 0 <= ti <= 255:
                buf.append(ti)
            else:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if ti == self.eot_token_id:
                    parts.append(self.eos_token)
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def descriptor(self) -> dict[str, Any]:
        return {
            "kind": "chord_byte_utf8",
            "vocab_size": self.vocab_size,
            "eot_token_id": self.eot_token_id,
            "prefix_token_id": self.prefix_token_id,
        }


class HFTokenizerAdapter:
    """Thin wrapper around HuggingFace `transformers.AutoTokenizer` with strict vocab checks."""

    def __init__(self, pretrained_name_or_path: str, trust_remote_code: bool = False):
        try:
            from transformers import AutoTokenizer
        except Exception as exc:
            raise ImportError(
                f"Loading HuggingFace tokenizer {pretrained_name_or_path!r} requires `transformers`. "
                f"Install with `pip install transformers` or use `tokenizer=byte`. Error: {exc}"
            ) from exc
        self.name_or_path = str(pretrained_name_or_path)
        self.tok = AutoTokenizer.from_pretrained(
            self.name_or_path,
            trust_remote_code=bool(trust_remote_code),
        )
        self.vocab_size = int(max(len(self.tok), int(getattr(self.tok, "vocab_size", 0) or 0)))
        eot = self.tok.eos_token_id
        if eot is None:
            eot = self.tok.bos_token_id
        if eot is None:
            raise ValueError(
                f"Tokenizer {self.name_or_path!r} defines neither eos_token_id nor bos_token_id"
            )
        self.eot_token_id = int(eot)
        self.prefix_token_id = int(self.tok.bos_token_id if self.tok.bos_token_id is not None else eot)
        self.eos_token = self.tok.eos_token or self.tok.decode([self.eot_token_id])

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(x) for x in self.tok.encode(text, add_special_tokens=bool(add_special_tokens))]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return str(self.tok.decode(token_ids, skip_special_tokens=bool(skip_special_tokens)))

    def descriptor(self) -> dict[str, Any]:
        return {
            "kind": "huggingface_auto",
            "name_or_path": self.name_or_path,
            "vocab_size": self.vocab_size,
            "eot_token_id": self.eot_token_id,
            "prefix_token_id": self.prefix_token_id,
        }


def load_tokenizer(spec: str | None, trust_remote_code: bool = False) -> ChordByteTokenizer | HFTokenizerAdapter:
    s = "byte" if spec is None else str(spec).strip()
    if s.lower() in ("", "byte", "chord_byte", "chord_byte_utf8"):
        return ChordByteTokenizer()
    return HFTokenizerAdapter(s, trust_remote_code=trust_remote_code)


# ---------------------------------------------------------------------------
# Safe Checkpoint Save/Load + Part V `semantic_proj_mode` Fail-Closed Builder
# ---------------------------------------------------------------------------

_REQUIRED_CKPT_MODEL_CFG_KEYS = frozenset(
    {
        "vocab",
        "dim",
        "depth",
        "n_heads",
        "max_len",
        "tie_embeddings",
        "window",
        "chunk_size",
        "hidden_dim",
        "use_lattice_reversible",
        "alpha",
        "conjunctive_keys",
        "packed_rails",
        "value_residual",
        "delta_lag_keys",
        "suffix_orders",
        "delta_solver",
        "n_protected_heads",
        "enable_vision",
        "vis_dim",
        "rail_gain_cap",
        "tile_size",
        "enable_semantic_head",
        "semantic_k_reads",
        "semantic_d_mem",
        "semantic_page_size",
        "semantic_open_pages",
        "semantic_mode",
        "semantic_proj_mode",
        "include_rail_memory",
    }
)

_REQUIRED_CKPT_VISION_CFG_KEYS = frozenset(
    {
        "img_channels",
        "patch_size",
        "max_grid",
        "vis_depth",
        "vis_heads",
        "n_summary_tokens",
        "use_tile_mean",
        "use_cuda_scan",
    }
)


def build_chord_v67_model(model_cfg: dict[str, Any]) -> v67.ChordV67:
    """Instantiate `ChordV67` with fail-closed validation of `vocab`, `include_rail_memory`, & Part V `semantic_proj_mode`."""
    cfg = dict(model_cfg)
    vocab = int(cfg["vocab"])
    if vocab <= 0 or vocab > int(v66.MAX_VOCAB):
        raise ValueError(
            f"ChordV67 vocab={vocab} exceeds current v6.6/v6.7 SuffixCopy packing limit "
            f"MAX_VOCAB={int(v66.MAX_VOCAB)} (refusing to wrap/clip token IDs!)."
        )
    sem_proj_mode = str(cfg.pop("semantic_proj_mode", "dense"))
    if sem_proj_mode not in ("dense", "clos3"):
        raise ValueError(f"semantic_proj_mode must be 'dense' or 'clos3', got {sem_proj_mode!r}")

    inc_rail_raw = cfg.pop("include_rail_memory", None)
    sig = inspect.signature(v67.ChordV67.__init__)
    if "semantic_proj_mode" in sig.parameters:
        cfg["semantic_proj_mode"] = sem_proj_mode
    elif sem_proj_mode != "dense":
        raise NotImplementedError(
            "Requested semantic_proj_mode='clos3', but loaded models_chord_v67.ChordV67 does not "
            "yet expose the Part V `semantic_proj_mode` argument (refusing silent fallback to 'dense')."
        )
    # Never allocate vision stem inside pure-text lm-eval harness unless explicitly configured
    cfg.setdefault("enable_vision", False)
    model = v67.ChordV67(**cfg)
    if inc_rail_raw is not None and model.semantic_head is not None:
        model.semantic_head.include_rail_memory = _parse_bool(inc_rail_raw, default=True)
    return model


def inspect_model_semantic_proj_mode(model: v67.ChordV67) -> str:
    """Inspect ALL 7 semantic-head projections & full parameter inventory on a live `ChordV67` (R2-B2 / R3-B1 / R4-B3).

    Verifies exact `d_fusion = max(d_rail, d_sem)` geometry, bias-free `fine_pos_proj`, required bias
    on `fusion_in`, strict `_BiasedClosMonarchLinear.proj` typing, lossless integer Clos-3 metadata
    (`factors == 3`, exact `b1/b2/b3` shapes), complete canonical meta-reference parameter/buffer
    inventory parity, AND reconciles both `semantic_head.semantic_proj_mode` and `model.semantic_proj_mode`.
    """
    sh = getattr(model, "semantic_head", None)
    if sh is None:
        return "none"
    d_rail = _require_strict_int(model.dim, "model.dim", min_val=1)
    k_reads = _require_strict_int(sh.k_reads, "semantic_head.k_reads", min_val=1)
    d_mem = _require_strict_int(sh.d_mem, "semantic_head.d_mem", min_val=1)
    d_sem = k_reads * d_mem
    d_fine = _require_strict_int(sh.fine_dim, "semantic_head.fine_dim", min_val=1)
    d_fusion = max(d_rail, d_sem)

    # Part V keeps `fine_pos_proj` dense (2 -> d_sem) and strictly bias-free (R4-B3)
    fpp = getattr(sh, "fine_pos_proj", None)
    if (
        not isinstance(fpp, nn.Linear)
        or _require_strict_int(fpp.in_features, "fine_pos_proj.in_features") != 2
        or _require_strict_int(fpp.out_features, "fine_pos_proj.out_features") != d_sem
        or fpp.bias is not None
        or not isinstance(fpp.weight, nn.Parameter)
        or tuple(fpp.weight.shape) != (d_sem, 2)
    ):
        raise ValueError(
            f"Expected bias-free dense semantic_head.fine_pos_proj (2 -> {d_sem}), got {type(fpp)} "
            f"({getattr(fpp, 'in_features', None)} -> {getattr(fpp, 'out_features', None)}, "
            f"bias={getattr(fpp, 'bias', None) is not None})"
        )

    biased_cls = getattr(v67, "_BiasedClosMonarchLinear", None)
    # Tuple: (name, module, exp_in, exp_out, require_bias)
    specs: list[tuple[str, Any, int, int, bool]] = [
        ("wq", getattr(sh, "wq", None), d_rail, d_sem, False),
        ("wk_rail", getattr(sh, "wk_rail", None), d_rail, d_sem, False),
        ("wv_rail", getattr(sh, "wv_rail", None), d_rail, d_sem, False),
        ("wk_fine", getattr(sh, "wk_fine", None), d_fine, d_sem, False),
        ("wv_fine", getattr(sh, "wv_fine", None), d_fine, d_sem, False),
        ("fusion_in", getattr(sh, "fusion_in", None), d_rail + d_sem, d_fusion, True),
        ("fusion_out", getattr(sh, "fusion_out", None), d_fusion, d_rail, False),
    ]
    modes: dict[str, str] = {}
    for name, mod, exp_in, exp_out, req_bias in specs:
        inner = mod
        if req_bias:
            if biased_cls is not None and isinstance(mod, biased_cls):
                outer_in = _require_strict_int(
                    getattr(mod, "in_features", None), f"semantic_head.{name}.in_features", min_val=1
                )
                outer_out = _require_strict_int(
                    getattr(mod, "out_features", None), f"semantic_head.{name}.out_features", min_val=1
                )
                if outer_in != exp_in or outer_out != exp_out:
                    raise ValueError(
                        f"semantic_head.{name} _BiasedClosMonarchLinear outer dims ({outer_in}->{outer_out}) "
                        f"do not match expected ({exp_in}->{exp_out})"
                    )
                inner = getattr(mod, "proj", None)
                if not isinstance(inner, v62.ClosMonarchLinear):
                    raise ValueError(
                        f"semantic_head.{name} _BiasedClosMonarchLinear.proj must be ClosMonarchLinear, "
                        f"got {type(inner)}"
                    )
                if getattr(inner, "bias", None) is not None:
                    raise ValueError(
                        f"semantic_head.{name} _BiasedClosMonarchLinear.proj must not carry an inner bias"
                    )
                bias_p = getattr(mod, "bias", None)
                if not isinstance(bias_p, nn.Parameter) or tuple(bias_p.shape) != (exp_out,):
                    raise ValueError(f"Malformed _BiasedClosMonarchLinear bias on semantic_head.{name}")
            elif isinstance(mod, nn.Linear):
                if not isinstance(mod.bias, nn.Parameter) or tuple(mod.bias.shape) != (exp_out,):
                    raise ValueError(
                        f"semantic_head.{name} dense Linear is missing required bias of shape ({exp_out},)"
                    )
            else:
                raise ValueError(
                    f"semantic_head.{name} must be biased nn.Linear or _BiasedClosMonarchLinear, got {type(mod)}"
                )
        else:
            if biased_cls is not None and isinstance(mod, biased_cls):
                raise ValueError(f"semantic_head.{name} must not use _BiasedClosMonarchLinear (bias not expected)")
            if getattr(mod, "bias", None) is not None:
                raise ValueError(
                    f"semantic_head.{name} must be bias-free, found unexpected bias={type(getattr(mod, 'bias')).__name__}"
                )

        if isinstance(inner, v62.ClosMonarchLinear):
            if getattr(inner, "bias", None) is not None:
                raise ValueError(f"semantic_head.{name} ClosMonarchLinear must not carry a bias attribute")
            fac = _require_strict_int(getattr(inner, "factors", None), f"semantic_head.{name}.factors", min_val=1)
            if fac != 3:
                raise ValueError(
                    f"semantic_head.{name} is a non-3-factor ClosMonarchLinear (factors={fac}); "
                    "only genuine 3-factor Clos-3 or dense projections are certified!"
                )
            in_f = _require_strict_int(getattr(inner, "in_features", None), f"semantic_head.{name}.in_features", min_val=1)
            out_f = _require_strict_int(getattr(inner, "out_features", None), f"semantic_head.{name}.out_features", min_val=1)
            if in_f != exp_in or out_f != exp_out:
                raise ValueError(
                    f"semantic_head.{name} Clos-3 dims ({in_f}->{out_f}) "
                    f"do not match expected ({exp_in}->{exp_out})"
                )
            with torch.device("meta"):
                ref_clos = v62.ClosMonarchLinear(exp_in, exp_out, factors=3)
            a_i = _require_strict_int(getattr(inner, "a", None), f"semantic_head.{name}.a", min_val=1)
            b_i = _require_strict_int(getattr(inner, "b", None), f"semantic_head.{name}.b", min_val=1)
            m_i = _require_strict_int(getattr(inner, "m", None), f"semantic_head.{name}.m", min_val=1)
            if (a_i, b_i, m_i) != (int(ref_clos.a), int(ref_clos.b), int(ref_clos.m)):
                raise ValueError(
                    f"semantic_head.{name} Clos-3 factors (a={a_i}, b={b_i}, m={m_i}) "
                    f"do not match canonical ({ref_clos.a}, {ref_clos.b}, {ref_clos.m})"
                )
            for leg_name in ("b1", "b2", "b3"):
                leg_p = getattr(inner, leg_name, None)
                ref_p = getattr(ref_clos, leg_name)
                if not isinstance(leg_p, nn.Parameter) or tuple(leg_p.shape) != tuple(ref_p.shape):
                    raise ValueError(
                        f"semantic_head.{name}.{leg_name} has invalid shape "
                        f"{tuple(leg_p.shape) if isinstance(leg_p, torch.Tensor) else type(leg_p)}, "
                        f"expected {tuple(ref_p.shape)}"
                    )
            modes[name] = "clos3"
        elif isinstance(inner, nn.Linear):
            in_f = _require_strict_int(getattr(inner, "in_features", None), f"semantic_head.{name}.in_features", min_val=1)
            out_f = _require_strict_int(getattr(inner, "out_features", None), f"semantic_head.{name}.out_features", min_val=1)
            if in_f != exp_in or out_f != exp_out:
                raise ValueError(
                    f"semantic_head.{name} dense dims ({in_f}->{out_f}) "
                    f"do not match expected ({exp_in}->{exp_out})"
                )
            if not isinstance(inner.weight, nn.Parameter) or tuple(inner.weight.shape) != (exp_out, exp_in):
                raise ValueError(
                    f"semantic_head.{name}.weight shape {tuple(inner.weight.shape)} != {(exp_out, exp_in)}"
                )
            modes[name] = "dense"
        else:
            raise TypeError(f"Unrecognized projection module on semantic_head.{name}: {type(mod)}")

    uniq = set(modes.values())
    if len(uniq) != 1:
        raise ValueError(
            f"Mixed semantic_head projection architectures detected across the 7 Part V projections: {modes}"
        )
    actual = next(iter(uniq))
    declared_sh = getattr(sh, "semantic_proj_mode", None)
    if declared_sh is not None and str(declared_sh) != actual:
        raise ValueError(
            f"semantic_head.semantic_proj_mode={declared_sh!r} conflicts with actual module architecture {actual!r}"
        )
    declared_model = getattr(model, "semantic_proj_mode", None)
    if declared_model is not None and str(declared_model) != actual:
        raise ValueError(
            f"model.semantic_proj_mode={declared_model!r} conflicts with actual semantic_head architecture {actual!r}"
        )

    # Complete canonical meta-device parameter, buffer, module, & state_dict inventory check
    # WITH remove_duplicate=False so registered aliases (`wq.extra = wq.b1`, `semantic_head.extra = wq`)
    # can NEVER escape inspection (R4-B3 / R5-B2)!
    page_sz = _require_strict_int(sh.page_size, "semantic_head.page_size", min_val=1)
    open_pg = _require_strict_int(sh.open_pages, "semantic_head.open_pages", min_val=0)
    with torch.device("meta"):
        ref_sh = v67.SemanticEvidenceHeadV67(
            rail_dim=d_rail,
            fine_dim=d_fine,
            k_reads=k_reads,
            d_mem=d_mem,
            page_size=page_sz,
            open_pages=open_pg,
            semantic_proj_mode=actual,
        )
    actual_mods = [(k, type(m)) for k, m in sh.named_modules(remove_duplicate=False)]
    ref_mods = [(k, type(m)) for k, m in ref_sh.named_modules(remove_duplicate=False)]
    if actual_mods != ref_mods:
        raise ValueError(
            f"semantic_head module tree mismatch against canonical {actual!r} reference: "
            f"actual={[(k, c.__name__) for k, c in actual_mods]} vs "
            f"expected={[(k, c.__name__) for k, c in ref_mods]}"
        )
    actual_params = [(k, tuple(p.shape), p.dtype) for k, p in sh.named_parameters(remove_duplicate=False)]
    ref_params = [(k, tuple(p.shape), p.dtype) for k, p in ref_sh.named_parameters(remove_duplicate=False)]
    if actual_params != ref_params:
        a_map = {k: (shp, dt) for k, shp, dt in actual_params}
        r_map = {k: (shp, dt) for k, shp, dt in ref_params}
        extra = sorted(set(a_map) - set(r_map))
        missing = sorted(set(r_map) - set(a_map))
        diffs = {
            k: (a_map[k], r_map[k]) for k in sorted(set(a_map) & set(r_map)) if a_map[k] != r_map[k]
        }
        raise ValueError(
            f"semantic_head parameter inventory/dtype mismatch against canonical {actual!r} reference: "
            f"extra={extra}, missing={missing}, diffs={diffs}"
        )
    actual_bufs = [(k, tuple(b.shape), b.dtype) for k, b in sh.named_buffers(remove_duplicate=False)]
    ref_bufs = [(k, tuple(b.shape), b.dtype) for k, b in ref_sh.named_buffers(remove_duplicate=False)]
    if actual_bufs != ref_bufs:
        raise ValueError(
            f"semantic_head buffer inventory/dtype mismatch against canonical {actual!r} reference: "
            f"actual={actual_bufs} vs expected={ref_bufs}"
        )
    actual_sd = {k: (tuple(v.shape), v.dtype) for k, v in sh.state_dict().items()}
    ref_sd = {k: (tuple(v.shape), v.dtype) for k, v in ref_sh.state_dict().items()}
    if actual_sd != ref_sd:
        sd_diffs = {
            k: (actual_sd[k], ref_sd[k])
            for k in sorted(set(actual_sd) & set(ref_sd))
            if actual_sd[k] != ref_sd[k]
        }
        raise ValueError(
            f"semantic_head state_dict inventory/dtype mismatch against canonical {actual!r} reference: "
            f"extra={sorted(set(actual_sd) - set(ref_sd))}, missing={sorted(set(ref_sd) - set(actual_sd))}, "
            f"diffs={sd_diffs}"
        )
    return actual


def _param_alias_signature(mod: nn.Module, *, skip_prefix: str | None = None) -> list[list[str]]:
    """Return sorted parameter-aliasing equivalence classes across `named_parameters(remove_duplicate=False)`."""
    by_id: dict[int, list[str]] = {}
    for name, p in mod.named_parameters(remove_duplicate=False):
        if skip_prefix is not None and (name == skip_prefix or name.startswith(skip_prefix + ".")):
            continue
        by_id.setdefault(id(p), []).append(name)
    return sorted(sorted(names) for names in by_id.values())


def _extract_public_scalar_attrs(mod: nn.Module, *, ignore_keys: frozenset[str]) -> dict[str, Any]:
    return {
        k: v
        for k, v in vars(mod).items()
        if not k.startswith("_")
        and k not in ignore_keys
        and not isinstance(v, (torch.Tensor, nn.Module))
    }


def _reconcile_submodule_trees(
    live_root: nn.Module,
    ref_root: nn.Module,
    *,
    ctx: str,
    skip_prefix: str | None = None,
    root_ignore_attrs: frozenset[str] = frozenset({"training", "last_reversible_stats", "semantic_mode"}),
    compare_nonpersistent_buf_values: bool = False,
) -> None:
    """Exhaustively compare module classes, alias-aware param/buffer/state_dict inventories,
    public scalar/numerical attributes (e.g. `.eps`, `bands`, `factors`), and non-persistent buffers (R5-B1 / R5-B2)."""
    def _skip(path: str) -> bool:
        return skip_prefix is not None and (path == skip_prefix or path.startswith(skip_prefix + "."))

    live_mods = [(k, m) for k, m in live_root.named_modules(remove_duplicate=False) if not _skip(k)]
    ref_mods = [(k, m) for k, m in ref_root.named_modules(remove_duplicate=False) if not _skip(k)]
    live_cls = [(k, type(m)) for k, m in live_mods]
    ref_cls = [(k, type(m)) for k, m in ref_mods]
    if live_cls != ref_cls:
        live_map = {k: c.__name__ for k, c in live_cls}
        ref_map = {k: c.__name__ for k, c in ref_cls}
        extra = sorted(set(live_map) - set(ref_map))
        missing = sorted(set(ref_map) - set(live_map))
        cls_diffs = {
            k: (live_map[k], ref_map[k]) for k in sorted(set(live_map) & set(ref_map)) if live_map[k] != ref_map[k]
        }
        raise ValueError(
            f"{ctx} submodule tree/class mismatch against canonical reference: "
            f"extra={extra[:5]}, missing={missing[:5]}, class_diffs={cls_diffs}"
        )

    live_params = [(k, tuple(p.shape), p.dtype) for k, p in live_root.named_parameters(remove_duplicate=False) if not _skip(k)]
    ref_params = [(k, tuple(p.shape), p.dtype) for k, p in ref_root.named_parameters(remove_duplicate=False) if not _skip(k)]
    if live_params != ref_params:
        lm = {k: (shp, dt) for k, shp, dt in live_params}
        rm = {k: (shp, dt) for k, shp, dt in ref_params}
        extra = sorted(set(lm) - set(rm))
        missing = sorted(set(rm) - set(lm))
        diffs = {k: (lm[k], rm[k]) for k in sorted(set(lm) & set(rm)) if lm[k] != rm[k]}
        raise ValueError(
            f"{ctx} parameter inventory/dtype mismatch against canonical reference: "
            f"extra={extra[:5]}, missing={missing[:5]}, diffs={diffs}"
        )

    if _param_alias_signature(live_root, skip_prefix=skip_prefix) != _param_alias_signature(ref_root, skip_prefix=skip_prefix):
        raise ValueError(f"{ctx} parameter aliasing topology differs from canonical reference")

    live_bufs = [(k, tuple(b.shape), b.dtype) for k, b in live_root.named_buffers(remove_duplicate=False) if not _skip(k)]
    ref_bufs = [(k, tuple(b.shape), b.dtype) for k, b in ref_root.named_buffers(remove_duplicate=False) if not _skip(k)]
    if live_bufs != ref_bufs:
        raise ValueError(
            f"{ctx} buffer inventory/dtype mismatch against canonical reference: "
            f"live_count={len(live_bufs)} vs ref_count={len(ref_bufs)}"
        )

    live_sd = {k: (tuple(v.shape), v.dtype) for k, v in live_root.state_dict().items() if not _skip(k)}
    ref_sd = {k: (tuple(v.shape), v.dtype) for k, v in ref_root.state_dict().items() if not _skip(k)}
    if live_sd != ref_sd:
        extra = sorted(set(live_sd) - set(ref_sd))
        missing = sorted(set(ref_sd) - set(live_sd))
        diffs = {k: (live_sd[k], ref_sd[k]) for k in sorted(set(live_sd) & set(ref_sd)) if live_sd[k] != ref_sd[k]}
        raise ValueError(
            f"{ctx} state_dict inventory/dtype mismatch against canonical reference: "
            f"extra={extra[:5]}, missing={missing[:5]}, diffs={diffs}"
        )

    # Reconcile EVERY public scalar/tuple/bool/str attribute on EVERY submodule (catches .eps, bands, factors, etc.!)
    sub_ignore = frozenset({"training", "last_reversible_stats", "rail_rms_scale"})
    for (m_path, live_m), (_, ref_m) in zip(live_mods, ref_mods):
        ign = root_ignore_attrs if m_path == "" else sub_ignore
        la = _extract_public_scalar_attrs(live_m, ignore_keys=ign)
        ra = _extract_public_scalar_attrs(ref_m, ignore_keys=ign)
        if set(la.keys()) != set(ra.keys()):
            raise ValueError(
                f"{ctx} attribute inventory drift on {m_path or '<root>'}: "
                f"extra={sorted(set(la) - set(ra))}, missing={sorted(set(ra) - set(la))}"
            )
        for ak, rv in ra.items():
            lv = la[ak]
            if type(lv) is not type(rv) or lv != rv:
                raise ValueError(
                    f"{ctx} live behavioral/numerical attribute drift on {m_path or '<root>'}.{ak}: "
                    f"live={lv!r} ({type(lv).__name__}) != canonical={rv!r} ({type(rv).__name__})"
                )
        if compare_nonpersistent_buf_values:
            non_pers = getattr(ref_m, "_non_persistent_buffers_set", set())
            for b_name in non_pers:
                if b_name.startswith("_"):
                    continue
                lb = live_m._buffers.get(b_name)
                rb = ref_m._buffers.get(b_name)
                if (lb is None) != (rb is None):
                    raise ValueError(f"{ctx} non-persistent buffer presence drift on {m_path}.{b_name}")
                if lb is not None and rb is not None:
                    if lb.dtype != rb.dtype or not torch.equal(lb.detach().cpu(), rb.detach().cpu()):
                        raise ValueError(
                            f"{ctx} non-persistent buffer value/dtype drift on {m_path or '<root>'}.{b_name}"
                        )


def _tensor_abs_byte_span(t: torch.Tensor) -> tuple[tuple[str, int | None], int, int, int]:
    """Return `(device_key, storage_base_ptr, abs_lo_byte, abs_hi_byte)` for a non-empty strided tensor (R7-B1)."""
    dev_key = (str(t.device.type), t.device.index)
    es = int(t.element_size())
    st_ptr = int(t.untyped_storage().data_ptr())
    data_ptr = int(t.data_ptr())
    min_rel = 0
    max_rel = 0
    for sz, stride_i in zip(t.shape, t.stride()):
        sz_i = int(sz)
        if sz_i > 1:
            delta = (sz_i - 1) * int(stride_i) * es
            if delta < 0:
                min_rel += delta
            else:
                max_rel += delta
    return dev_key, st_ptr, data_ptr + min_rel, data_ptr + max_rel + es


def _reconcile_unified_tensor_storage_and_aliases(model: v67.ChordV67, *, tie_embeddings: bool) -> None:
    """Reject ANY unexpected storage overlap, mixed param/buffer sharing, or cross-branch alias across the ENTIRE root model (R7-B1)."""
    # Canonical allowed alias pairs (each pair MUST be the exact same nn.Parameter object!)
    canonical_pairs: set[frozenset[tuple[str, str]]] = set()
    if tie_embeddings:
        canonical_pairs.add(frozenset({("param", "emb.weight"), ("param", "head.weight")}))
    for b_idx in range(len(model.blocks)):
        canonical_pairs.add(
            frozenset(
                {
                    ("param", f"blocks.{b_idx}.mixer.delta_gates.bias_param"),
                    ("param", f"blocks.{b_idx}.mixer.delta_gates.up.bias"),
                }
            )
        )

    def _is_vis(path: str) -> bool:
        return path == "vision_stem" or path.startswith("vision_stem.")

    # Unified parameter + buffer inventory (`remove_duplicate=False`)
    entries: list[tuple[str, str, torch.Tensor]] = []
    for pname, p in model.named_parameters(remove_duplicate=False):
        entries.append(("param", pname, p))
    for bname, b in model.named_buffers(remove_duplicate=False):
        entries.append(("buf", bname, b))

    # 1. Exact Python-object identity check across unified (params + buffers)
    by_obj_id: dict[int, list[tuple[str, str, torch.Tensor]]] = {}
    for item in entries:
        by_obj_id.setdefault(id(item[2]), []).append(item)
    for grp in by_obj_id.values():
        if len(grp) <= 1:
            continue
        names = {(k, n) for k, n, _ in grp}
        if len(grp) != 2 or frozenset(names) not in canonical_pairs:
            raise ValueError(
                f"ChordV67 unexpected tensor object aliasing detected across unified param/buffer inventory: "
                f"{sorted(f'{k}:{n}' for k, n in names)}"
            )

    # 2. Exact sweep-line virtual-address byte-span overlap check + shared untyped_storage check!
    # Catches: (a) distinct nn.Parameter wrappers on same storage (`nn.Parameter(norm_f.weight.detach())`),
    # (b) partially overlapping views with different data_ptr() (`buf[:64]` vs `buf[32:96]`, incl. from_numpy),
    # (c) mixed param-buffer aliases (`scan.register_buffer("rhos_x", norm_f.weight, persistent=False)`),
    # (d) cross-branch storage sharing even on disjoint slices!
    by_dev: dict[tuple[str, int | None], list[tuple[int, int, int, str, str, torch.Tensor]]] = {}
    by_storage: dict[tuple[tuple[str, int | None], int], list[tuple[str, str, torch.Tensor]]] = {}
    for kind, name, t in entries:
        if t.device.type == "meta" or t.numel() == 0:
            continue
        dev_key, st_ptr, abs_lo, abs_hi = _tensor_abs_byte_span(t)
        if st_ptr == 0:
            continue
        by_dev.setdefault(dev_key, []).append((abs_lo, abs_hi, st_ptr, kind, name, t))
        by_storage.setdefault((dev_key, st_ptr), []).append((kind, name, t))

    for dev_items in by_dev.values():
        dev_items.sort(key=lambda x: (x[0], x[1]))
        active: list[tuple[int, int, int, str, str, torch.Tensor]] = []
        for cur in dev_items:
            c_lo, c_hi, _, c_kind, c_name, c_t = cur
            still_active: list[tuple[int, int, int, str, str, torch.Tensor]] = []
            for prev in active:
                p_lo, p_hi, _, p_kind, p_name, p_t = prev
                if p_hi <= c_lo:
                    continue
                still_active.append(prev)
                pair = frozenset({(p_kind, p_name), (c_kind, c_name)})
                if pair in canonical_pairs and (p_t is c_t):
                    continue
                raise ValueError(
                    f"ChordV67 overlapping tensor storage detected between "
                    f"{p_kind}:{p_name} ([{p_lo:#x}, {p_hi:#x})) and {c_kind}:{c_name} ([{c_lo:#x}, {c_hi:#x}))"
                )
            still_active.append(cur)
            active = still_active

    for s_items in by_storage.values():
        if len(s_items) <= 1:
            continue
        # O(k) check: all canonical aliases share (kind="param", is_vis=False), so any mixed branch or kind is illegal!
        first_kind, first_name, _ = s_items[0]
        first_vis = _is_vis(first_name)
        for cur_kind, cur_name, _ in s_items[1:]:
            if (_is_vis(cur_name) != first_vis) or (cur_kind != first_kind):
                raise ValueError(
                    f"ChordV67 shared underlying storage detected between {first_kind}:{first_name} and {cur_kind}:{cur_name}"
                )


def _reconcile_model_against_canonical_reference(model: v67.ChordV67, cfg: dict[str, Any]) -> None:
    """Reconcile ENTIRE `ChordV67` (structure, aliases, numerical attrs, RoPE, & vision scan buffers) against canonical `ChordV67(**cfg)` (R5-B1 / R5-B2)."""
    # 1. Backbone + semantic_head on `meta` device (0 bytes RAM even at 1B+ scale!)
    bb_cfg = dict(cfg)
    bb_cfg["enable_vision"] = False
    for vk in _REQUIRED_CKPT_VISION_CFG_KEYS:
        bb_cfg.pop(vk, None)
    with torch.device("meta"):
        ref_bb = build_chord_v67_model(bb_cfg)
    _reconcile_submodule_trees(
        model,
        ref_bb,
        ctx="ChordV67",
        skip_prefix="vision_stem",
        root_ignore_attrs=frozenset({"training", "last_reversible_stats", "semantic_mode", "vision_stem"}),
        compare_nonpersistent_buf_values=False,
    )
    del ref_bb

    # 2. Exact canonical FP64 RoPE `cos` & `sin` tables on EVERY backbone block!
    d_head = int(cfg["dim"]) // int(cfg["n_heads"])
    max_len_i = int(cfg["max_len"])
    freq = 10000.0 ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)
    angles = torch.outer(torch.arange(max_len_i, dtype=torch.float64), freq)
    exp_cos = angles.cos()
    exp_sin = angles.sin()
    for b_idx, blk in enumerate(model.blocks):
        mx = blk.mixer
        if mx.cos.dtype != torch.float64 or not torch.equal(mx.cos.detach().cpu(), exp_cos):
            raise ValueError(f"Backbone blocks[{b_idx}].mixer.cos RoPE table drifted from canonical frequencies")
        if mx.sin.dtype != torch.float64 or not torch.equal(mx.sin.detach().cpu(), exp_sin):
            raise ValueError(f"Backbone blocks[{b_idx}].mixer.sin RoPE table drifted from canonical frequencies")

    # 3. Vision stem (always compact, <2 MB): full CPU canonical reference including non-persistent decay buffers!
    vs = getattr(model, "vision_stem", None)
    if bool(cfg["enable_vision"]):
        if vs is None:
            raise ValueError("enable_vision=True but model.vision_stem is None")
        # Fork CPU RNG so constructing reference vision_stem NEVER advances caller global RNG state!
        with torch.random.fork_rng(devices=[]):
            ref_vs = vis67.ChordVisionStemV67(
                in_channels=int(cfg["img_channels"]),
                patch_size=int(cfg["patch_size"]),
                max_grid=int(cfg["max_grid"]),
                vis_dim=int(cfg["vis_dim"]),
                vis_depth=int(cfg["vis_depth"]),
                vis_heads=int(cfg["vis_heads"]),
                rail_dim=int(cfg["dim"]),
                fine_dim=int(cfg["vis_dim"]),
                n_summary=int(cfg["n_summary_tokens"]),
                rail_rms_scale=min(0.02, float(cfg["rail_gain_cap"])),
                rail_gain_cap=float(cfg["rail_gain_cap"]),
                use_tile_mean=bool(cfg["use_tile_mean"]),
                tile_size=int(cfg["tile_size"]),
                use_cuda_scan=bool(cfg["use_cuda_scan"]),
            )
        _reconcile_submodule_trees(
            vs,
            ref_vs,
            ctx="ChordV67.vision_stem",
            root_ignore_attrs=frozenset({"training", "rail_rms_scale"}),
            compare_nonpersistent_buf_values=True,
        )
        del ref_vs

        # 4. Cross-branch submodule disjointness + unified root tensor storage/alias audit (R6-B2 / R7-B1!)
        bb_mod_ids: dict[int, str] = {}
        vis_mod_ids: dict[int, str] = {}
        for mname, mod in model.named_modules(remove_duplicate=False):
            if not mname:
                continue
            if mname == "vision_stem" or mname.startswith("vision_stem."):
                vis_mod_ids[id(mod)] = mname
            else:
                bb_mod_ids[id(mod)] = mname
        cross_mids = set(bb_mod_ids) & set(vis_mod_ids)
        if cross_mids:
            pairs = [(bb_mod_ids[mid], vis_mod_ids[mid]) for mid in sorted(cross_mids)]
            raise ValueError(
                f"ChordV67 cross-branch submodule aliasing detected between backbone and vision_stem: {pairs[:5]}"
            )
    elif vs is not None:
        raise ValueError("enable_vision=False but model.vision_stem is not None")

    # 5. Unified parameter + buffer object & byte-span storage disjointness across ENTIRE model (R7-B1!)
    _reconcile_unified_tensor_storage_and_aliases(model, tie_embeddings=bool(cfg["tie_embeddings"]))


def extract_canonical_model_cfg(
    model: v67.ChordV67,
    *,
    semantic_mode_override: str | None = None,
) -> dict[str, Any]:
    """Extract and reconcile a complete, self-describing `ChordV67` constructor config from a live instance (R2-B3 / R3-B2 / R4-B2).

    Reconciles EVERY backbone block's live behavioral attributes (`mixer.window`, `chunk_size`,
    `delta_solver`, `conjunctive_keys` + conv module classes, `delta_lag_keys`, `n_protected_heads`,
    `proj_mode`, `pointer`, `v0_logit`, `ffn` hidden width, RoPE table length) AND EVERY vision
    block's live behavioral attributes (`vis_dim`, `vis_heads`, `use_tile_mean`, `tile_size`,
    `axial_scan.use_cuda_ext`) against canonical config, explicitly rejecting drifted or
    heterogeneous instances that the checkpoint schema cannot faithfully reconstruct.
    """
    actual_proj = inspect_model_semantic_proj_mode(model)
    tied_actual = bool(model.head.weight is model.emb.weight)

    vocab_i = _require_strict_int(model.vocab, "model.vocab", min_val=1)
    dim_i = _require_strict_int(model.dim, "model.dim", min_val=1)
    n_heads_i = _require_strict_int(model.n_heads, "model.n_heads", min_val=1)
    max_len_i = _require_strict_int(model.max_len, "model.max_len", min_val=1)
    window_i = _require_strict_int(model.window, "model.window", min_val=1)
    n_prot_i = _require_strict_int(model.n_protected_heads, "model.n_protected_heads", min_val=0)
    suffix_ord_i = _require_strict_int(model.suffix_orders, "model.suffix_orders", min_val=1)
    val_res_b = bool(model.value_residual)
    delta_lag_b = bool(model.delta_lag_keys)
    pointer_b = bool(model.pointer)
    proj_mode_s = str(model.proj_mode)

    if not pointer_b or model.terminal_readout is None:
        raise ValueError(
            f"Unsupported live ChordV67 pointer/terminal_readout drift: pointer={pointer_b!r}, "
            f"terminal_readout={type(model.terminal_readout).__name__}"
        )
    if proj_mode_s != "clos3":
        raise ValueError(f"Unsupported live ChordV67 backbone proj_mode={proj_mode_s!r} (expected 'clos3')")
    if tuple(model.emb.weight.shape) != (vocab_i, dim_i):
        raise ValueError(f"model.emb.weight shape {tuple(model.emb.weight.shape)} != {(vocab_i, dim_i)}")
    if tuple(model.head.weight.shape) != (vocab_i, dim_i) or model.head.bias is not None:
        raise ValueError(
            f"model.head shape/bias mismatch: weight={tuple(model.head.weight.shape)}, bias={model.head.bias is not None}"
        )

    if len(model.blocks) == 0:
        raise ValueError("ChordV67 model must contain at least 1 backbone block")

    blk0 = model.blocks[0]
    chunk_sz = _require_strict_int(blk0.mixer.chunk_size, "blocks[0].mixer.chunk_size", min_val=1)
    hidden_d = _require_strict_int(blk0.ffn.down.in_features, "blocks[0].ffn.down.in_features", min_val=1)
    delta_solver = str(blk0.mixer.delta_solver)
    conj_keys = bool(blk0.mixer.conjunctive_keys)
    exp_d_head = dim_i // n_heads_i

    # Reconcile ALL backbone blocks against canonical top-level & block-0 behavioral settings (R4-B2!)
    for b_idx, blk in enumerate(model.blocks):
        mx = blk.mixer
        if _require_strict_int(mx.heads, f"blocks[{b_idx}].mixer.heads", min_val=1) != n_heads_i:
            raise ValueError(f"Backbone block {b_idx} mixer.heads={mx.heads} != model.n_heads={n_heads_i}")
        if _require_strict_int(mx.d, f"blocks[{b_idx}].mixer.d", min_val=1) != exp_d_head:
            raise ValueError(f"Backbone block {b_idx} mixer.d={mx.d} != expected head dim {exp_d_head}")
        if _require_strict_int(mx.window, f"blocks[{b_idx}].mixer.window", min_val=1) != window_i:
            raise ValueError(
                f"Live mixer behavioral drift in blocks[{b_idx}].mixer.window={mx.window} != model.window={window_i}"
            )
        if _require_strict_int(mx.chunk_size, f"blocks[{b_idx}].mixer.chunk_size", min_val=1) != chunk_sz:
            raise ValueError(
                f"Heterogeneous blocks[{b_idx}].mixer.chunk_size={mx.chunk_size} != blocks[0]={chunk_sz}"
            )
        if str(mx.delta_solver) != delta_solver:
            raise ValueError(
                f"Heterogeneous blocks[{b_idx}].mixer.delta_solver={mx.delta_solver!r} != blocks[0]={delta_solver!r}"
            )
        if bool(mx.conjunctive_keys) != conj_keys:
            raise ValueError(
                f"Heterogeneous blocks[{b_idx}].mixer.conjunctive_keys={mx.conjunctive_keys!r} != blocks[0]={conj_keys!r}"
            )
        exp_qk_conv_cls = v66.DocMaskedConjunctiveShortConv if conj_keys else v66.DocMaskedSignedShortConv
        if not isinstance(mx.delta_q_conv, exp_qk_conv_cls) or not isinstance(mx.delta_k_conv, exp_qk_conv_cls):
            raise ValueError(
                f"Backbone block {b_idx} delta_q/k_conv classes ({type(mx.delta_q_conv).__name__}, "
                f"{type(mx.delta_k_conv).__name__}) conflict with conjunctive_keys={conj_keys!r}"
            )
        if not isinstance(mx.delta_v_conv, v66.DocMaskedSignedShortConv):
            raise ValueError(
                f"Backbone block {b_idx} delta_v_conv must be DocMaskedSignedShortConv, got {type(mx.delta_v_conv).__name__}"
            )
        if bool(mx.delta_lag_keys) != delta_lag_b:
            raise ValueError(
                f"Live mixer behavioral drift in blocks[{b_idx}].mixer.delta_lag_keys={mx.delta_lag_keys!r} "
                f"!= model.delta_lag_keys={delta_lag_b!r}"
            )
        if _require_strict_int(mx.n_protected_heads, f"blocks[{b_idx}].mixer.n_protected_heads", min_val=0) != n_prot_i:
            raise ValueError(
                f"Live mixer behavioral drift in blocks[{b_idx}].mixer.n_protected_heads={mx.n_protected_heads} "
                f"!= model.n_protected_heads={n_prot_i}"
            )
        if str(mx.proj_mode) != proj_mode_s:
            raise ValueError(
                f"Backbone block {b_idx} mixer.proj_mode={mx.proj_mode!r} != model.proj_mode={proj_mode_s!r}"
            )
        if bool(mx.pointer is not None) != pointer_b:
            raise ValueError(f"Backbone block {b_idx} mixer.pointer presence conflicts with model.pointer={pointer_b!r}")
        if bool(mx.v0_logit is not None) != val_res_b:
            raise ValueError(
                f"Backbone block {b_idx} mixer.v0_logit presence conflicts with model.value_residual={val_res_b!r}"
            )
        if _require_strict_int(blk.ffn.down.in_features, f"blocks[{b_idx}].ffn.down.in_features", min_val=1) != hidden_d:
            raise ValueError(
                f"Heterogeneous blocks[{b_idx}].ffn hidden_dim={blk.ffn.down.in_features} != blocks[0]={hidden_d}"
            )
        if int(mx.cos.size(0)) != max_len_i or int(mx.sin.size(0)) != max_len_i:
            raise ValueError(
                f"Backbone block {b_idx} RoPE table length ({mx.cos.size(0)}, {mx.sin.size(0)}) != model.max_len={max_len_i}"
            )

    vs = getattr(model, "vision_stem", None)
    sh = getattr(model, "semantic_head", None)
    if sh is not None:
        if _require_strict_int(sh.rail_dim, "semantic_head.rail_dim", min_val=1) != dim_i:
            raise ValueError(f"semantic_head.rail_dim={sh.rail_dim} != model.dim={dim_i}")
        if not isinstance(getattr(sh, "include_rail_memory", True), bool):
            raise ValueError(
                f"semantic_head.include_rail_memory must be strict bool, got {sh.include_rail_memory!r}"
            )

    eff_sem_mode = (
        str(semantic_mode_override)
        if semantic_mode_override is not None
        else str(getattr(model, "semantic_mode", "dense"))
    )
    if eff_sem_mode not in ("dense", "paged"):
        raise ValueError(f"Unsupported live semantic_mode={eff_sem_mode!r}")

    cfg: dict[str, Any] = {
        "vocab": vocab_i,
        "dim": dim_i,
        "depth": int(len(model.blocks)),
        "n_heads": n_heads_i,
        "max_len": max_len_i,
        "tie_embeddings": tied_actual,
        "window": window_i,
        "chunk_size": chunk_sz,
        "hidden_dim": hidden_d,
        "use_lattice_reversible": bool(model.use_lattice_reversible),
        "alpha": float(model.alpha),
        "conjunctive_keys": conj_keys,
        "packed_rails": bool(model.packed_rails),
        "value_residual": val_res_b,
        "delta_lag_keys": delta_lag_b,
        "suffix_orders": suffix_ord_i,
        "delta_solver": delta_solver,
        "n_protected_heads": n_prot_i,
        "enable_vision": bool(vs is not None),
        "vis_dim": int(sh.fine_dim) if sh is not None else (int(vs.vis_dim) if vs is not None else 128),
        "rail_gain_cap": float(getattr(model, "rail_gain_cap", 0.04)),
        "tile_size": _require_strict_int(getattr(model, "tile_size", 4), "model.tile_size", min_val=1),
        "enable_semantic_head": bool(sh is not None),
        "semantic_k_reads": int(sh.k_reads) if sh is not None else 4,
        "semantic_d_mem": int(sh.d_mem) if sh is not None else 64,
        "semantic_page_size": int(sh.page_size) if sh is not None else 16,
        "semantic_open_pages": int(sh.open_pages) if sh is not None else 4,
        "semantic_mode": eff_sem_mode,
        # Keep constructor-valid projection mode ("dense"/"clos3") separate from diagnostic label "none" (Adv C)
        "semantic_proj_mode": ("dense" if actual_proj == "none" else actual_proj),
        "include_rail_memory": bool(getattr(sh, "include_rail_memory", True)) if sh is not None else True,
    }
    if vs is not None:
        vs_in_ch = _require_strict_int(vs.in_channels, "vision_stem.in_channels", min_val=1)
        vs_patch = _require_strict_int(vs.patch_size, "vision_stem.patch_size", min_val=1)
        vs_max_g = _require_strict_int(vs.max_grid, "vision_stem.max_grid", min_val=1)
        vs_dim = _require_strict_int(vs.vis_dim, "vision_stem.vis_dim", min_val=1)
        vs_heads = _require_strict_int(vs.vis_heads, "vision_stem.vis_heads", min_val=1)
        vs_nsum = _require_strict_int(vs.n_summary, "vision_stem.n_summary", min_val=1)
        vs_tile = _require_strict_int(vs.tile_size, "vision_stem.tile_size", min_val=1)
        vs_utm = bool(vs.use_tile_mean)
        if _require_strict_int(vs.rail_dim, "vision_stem.rail_dim", min_val=1) != dim_i:
            raise ValueError(f"vision_stem.rail_dim={vs.rail_dim} != model.dim={dim_i}")
        if sh is not None and _require_strict_int(vs.fine_dim, "vision_stem.fine_dim", min_val=1) != int(sh.fine_dim):
            raise ValueError(f"vision_stem.fine_dim={vs.fine_dim} != semantic_head.fine_dim={sh.fine_dim}")
        if vs_tile != cfg["tile_size"]:
            raise ValueError(f"vision_stem.tile_size={vs_tile} != model.tile_size={cfg['tile_size']}")
        if abs(float(vs.rail_gain_cap) - cfg["rail_gain_cap"]) > 1e-12:
            raise ValueError(
                f"vision_stem.rail_gain_cap={vs.rail_gain_cap} != model.rail_gain_cap={cfg['rail_gain_cap']}"
            )
        exp_pos_g = max(1, vs_max_g // 2)
        if tuple(vs.pos_y.shape) != (exp_pos_g, vs_dim) or tuple(vs.pos_x.shape) != (exp_pos_g, vs_dim):
            raise ValueError(
                f"vision_stem pos_y/pos_x shapes ({tuple(vs.pos_y.shape)}, {tuple(vs.pos_x.shape)}) "
                f"!= expected ({exp_pos_g}, {vs_dim}) for max_grid={vs_max_g}"
            )
        if (
            int(vs.patch_embed.in_channels) != vs_in_ch
            or int(vs.patch_embed.out_channels) != vs_dim
            or tuple(vs.patch_embed.kernel_size) != (vs_patch, vs_patch)
            or tuple(vs.patch_embed.stride) != (vs_patch, vs_patch)
        ):
            raise ValueError("vision_stem.patch_embed geometry conflicts with vision_stem metadata")
        if tuple(vs.summary_queries.shape) != (1, vs_nsum, vs_dim):
            raise ValueError(
                f"vision_stem.summary_queries shape {tuple(vs.summary_queries.shape)} != {(1, vs_nsum, vs_dim)}"
            )

        # Reconcile ALL vision blocks against canonical stem config (R4-B2!)
        scan_flags = {bool(blk.axial_scan.use_cuda_ext) for blk in vs.blocks}
        if len(scan_flags) > 1:
            raise ValueError(f"Mixed use_cuda_scan flags across vision_stem blocks: {scan_flags}")
        use_cuda_scan_val = next(iter(scan_flags)) if scan_flags else True
        for v_idx, vblk in enumerate(vs.blocks):
            if _require_strict_int(vblk.vis_dim, f"vision_stem.blocks[{v_idx}].vis_dim", min_val=1) != vs_dim:
                raise ValueError(f"vision_stem.blocks[{v_idx}].vis_dim={vblk.vis_dim} != {vs_dim}")
            if _require_strict_int(vblk.vis_heads, f"vision_stem.blocks[{v_idx}].vis_heads", min_val=1) != vs_heads:
                raise ValueError(f"vision_stem.blocks[{v_idx}].vis_heads={vblk.vis_heads} != {vs_heads}")
            if bool(vblk.use_tile_mean) != vs_utm:
                raise ValueError(
                    f"Live vision behavioral drift in vision_stem.blocks[{v_idx}].use_tile_mean="
                    f"{vblk.use_tile_mean!r} != vision_stem.use_tile_mean={vs_utm!r}"
                )
            if _require_strict_int(vblk.tile_size, f"vision_stem.blocks[{v_idx}].tile_size", min_val=1) != vs_tile:
                raise ValueError(
                    f"Live vision behavioral drift in vision_stem.blocks[{v_idx}].tile_size="
                    f"{vblk.tile_size} != vision_stem.tile_size={vs_tile}"
                )
        cfg.update(
            {
                "img_channels": vs_in_ch,
                "patch_size": vs_patch,
                "max_grid": vs_max_g,
                "vis_depth": int(len(vs.blocks)),
                "vis_heads": vs_heads,
                "n_summary_tokens": vs_nsum,
                "use_tile_mean": vs_utm,
                "use_cuda_scan": bool(use_cuda_scan_val),
            }
        )
    # Full canonical reference reconciliation: submodule classes, alias-aware param/buffer/state_dict
    # inventories, ALL public numerical attrs (.eps, bands, factors, etc.), RoPE tables, & vision scan buffers!
    _reconcile_model_against_canonical_reference(model, cfg)
    return cfg


def save_chord_v67_checkpoint(
    path: Path,
    model: v67.ChordV67,
    model_cfg: dict[str, Any] | None = None,
    *,
    tokenizer_spec: str = "byte",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a self-describing, `weights_only=True`-safe `ChordV67` checkpoint (schema v2).

    Extracts and validates the COMPLETE live model configuration (including `tie_embeddings`,
    `window`, `semantic_page_size`, `semantic_open_pages`, `include_rail_memory`, vision flags,
    and all 7 semantic projections) so checkpoint round-trips NEVER silently alter model behavior!
    """
    live_cfg = extract_canonical_model_cfg(model)
    if model_cfg is not None:
        # Validate any explicitly supplied behavioral fields against the live model
        for k, v in model_cfg.items():
            if k in live_cfg and k != "semantic_mode":
                if live_cfg[k] != v:
                    raise ValueError(
                        f"save_chord_v67_checkpoint config mismatch for {k!r}: "
                        f"supplied={v!r} vs live model={live_cfg[k]!r}"
                    )
        if "semantic_mode" in model_cfg and model_cfg["semantic_mode"] is not None:
            sm = _validate_semantic_mode_arg(model_cfg["semantic_mode"])
            if sm is not None:
                live_cfg["semantic_mode"] = sm
    payload = {
        "format": "chord_v67_lm_ckpt_v2",
        "arch": "ChordV67",
        "model_cfg": live_cfg,
        "tokenizer_spec": str(tokenizer_spec),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra_meta": dict(extra_meta or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return {"path": str(path), "sha256": file_sha256(path)}


def _validate_semantic_mode_arg(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("", "none", "null"):
        return None
    if s not in ("dense", "paged"):
        raise ValueError(f"semantic_mode must be 'dense' or 'paged', got {val!r}")
    return s


def _validate_semantic_proj_mode_arg(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("", "none", "null"):
        return None
    if s not in ("dense", "clos3"):
        raise ValueError(f"semantic_proj_mode must be 'dense' or 'clos3', got {val!r}")
    return s


_SUPPORTED_CKPT_FORMAT = "chord_v67_lm_ckpt_v2"
_SUPPORTED_CKPT_ARCH = "ChordV67"


def load_chord_v67_checkpoint(
    path: Path,
    *,
    device: torch.device,
    override_semantic_mode: str | None = None,
    expected_semantic_proj_mode: str | None = None,
    allow_missing_tokenizer_spec: bool = False,
) -> tuple[v67.ChordV67, dict[str, Any], str | None, str]:
    """Load a `ChordV67` checkpoint with `weights_only=True`, enforcing format/arch/tokenizer, schema, & pre-load tying (R3-B2 / R4-B4)."""
    ckpt_path = path.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ChordV67 checkpoint not found: {ckpt_path}")
    sha = file_sha256(ckpt_path)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "state_dict" not in obj or "model_cfg" not in obj:
        raise ValueError(
            f"Checkpoint {ckpt_path} must be a dict containing 'model_cfg' and 'state_dict'"
        )
    # 0. Enforce supported checkpoint format version, arch declaration, & tokenizer metadata (R4-B4!)
    ckpt_fmt = obj.get("format")
    if ckpt_fmt != _SUPPORTED_CKPT_FORMAT:
        raise ValueError(
            f"Unsupported or missing checkpoint format at {ckpt_path}: got {ckpt_fmt!r}, "
            f"expected {_SUPPORTED_CKPT_FORMAT!r}"
        )
    ckpt_arch = obj.get("arch")
    if ckpt_arch != _SUPPORTED_CKPT_ARCH:
        raise ValueError(
            f"Unsupported or missing checkpoint arch at {ckpt_path}: got {ckpt_arch!r}, "
            f"expected {_SUPPORTED_CKPT_ARCH!r}"
        )
    raw_tok_spec = obj.get("tokenizer_spec")
    if raw_tok_spec is None:
        if not allow_missing_tokenizer_spec:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing required 'tokenizer_spec' metadata "
                "(pass an explicit tokenizer=... override rather than silently substituting byte tokenization!)"
            )
        tok_spec_val: str | None = None
    else:
        if not isinstance(raw_tok_spec, str) or not raw_tok_spec.strip():
            raise ValueError(
                f"Checkpoint {ckpt_path} has malformed tokenizer_spec={raw_tok_spec!r} (expected non-empty string)"
            )
        tok_spec_val = raw_tok_spec.strip()

    if not isinstance(obj["model_cfg"], dict) or not isinstance(obj["state_dict"], dict):
        raise ValueError(f"Checkpoint {ckpt_path} has malformed model_cfg or state_dict")
    model_cfg = dict(obj["model_cfg"])
    sd = obj["state_dict"]

    # 1. Enforce complete required behavioral configuration fields (NO silent constructor defaults!)
    missing_req = sorted(_REQUIRED_CKPT_MODEL_CFG_KEYS - set(model_cfg.keys()))
    if missing_req:
        raise ValueError(
            f"Checkpoint {ckpt_path} model_cfg is missing required behavioral field(s): {missing_req} "
            "(refusing silent fallback to constructor defaults!)"
        )
    if bool(model_cfg["enable_vision"]):
        missing_vis = sorted(_REQUIRED_CKPT_VISION_CFG_KEYS - set(model_cfg.keys()))
        if missing_vis:
            raise ValueError(
                f"Vision-enabled checkpoint {ckpt_path} model_cfg is missing required vision field(s): {missing_vis}"
            )
    if not isinstance(model_cfg["tie_embeddings"], bool):
        raise ValueError(f"Checkpoint {ckpt_path} tie_embeddings must be strict bool, got {model_cfg['tie_embeddings']!r}")

    # 2. Verify serialized emb.weight & head.weight equality/dtype BEFORE loading a tied checkpoint!
    if model_cfg["tie_embeddings"]:
        if "emb.weight" in sd and "head.weight" in sd:
            if not isinstance(sd["emb.weight"], torch.Tensor) or not isinstance(sd["head.weight"], torch.Tensor):
                raise ValueError(f"Checkpoint {ckpt_path} emb.weight/head.weight must be tensors")
            if sd["emb.weight"].dtype != sd["head.weight"].dtype or not torch.equal(sd["emb.weight"], sd["head.weight"]):
                raise ValueError(
                    f"Checkpoint {ckpt_path} declares tie_embeddings=True, but serialized emb.weight and "
                    "head.weight tensors differ in dtype or values (refusing silent weight overwrite!)"
                )

    ckpt_sem_mode = _validate_semantic_mode_arg(model_cfg.get("semantic_mode"))
    if ckpt_sem_mode is None:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid/missing semantic_mode={model_cfg.get('semantic_mode')!r}")
    ov_sem_mode = _validate_semantic_mode_arg(override_semantic_mode)
    eff_sem_mode = ov_sem_mode if ov_sem_mode is not None else ckpt_sem_mode
    model_cfg["semantic_mode"] = eff_sem_mode

    req_proj = _validate_semantic_proj_mode_arg(expected_semantic_proj_mode)
    ckpt_proj_cfg = _validate_semantic_proj_mode_arg(model_cfg.get("semantic_proj_mode"))
    if ckpt_proj_cfg is None:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid semantic_proj_mode={model_cfg.get('semantic_proj_mode')!r}")
    if req_proj is not None and req_proj != ckpt_proj_cfg:
        raise ValueError(
            f"Requested semantic_proj_mode={req_proj!r} conflicts with checkpoint model_cfg "
            f"semantic_proj_mode={ckpt_proj_cfg!r} at {ckpt_path}"
        )

    model = build_chord_v67_model(model_cfg)
    # R6-B1: Enforce exact tensor type, shape, & dtype parity BEFORE load_state_dict()
    # so FP64/FP16/BF16 checkpoint tensors can NEVER silently cast into canonical FP32/FP64 targets!
    dst_sd = model.state_dict()
    if set(sd.keys()) != set(dst_sd.keys()):
        extra_sd = sorted(set(sd.keys()) - set(dst_sd.keys()))
        missing_sd = sorted(set(dst_sd.keys()) - set(sd.keys()))
        raise ValueError(
            f"Checkpoint {ckpt_path} state_dict key mismatch: extra={extra_sd[:5]}, missing={missing_sd[:5]}"
        )
    for sd_k, dst_t in dst_sd.items():
        src_t = sd[sd_k]
        if not isinstance(src_t, torch.Tensor):
            raise ValueError(
                f"Checkpoint {ckpt_path} state_dict[{sd_k!r}] must be a torch.Tensor, got {type(src_t).__name__}"
            )
        if tuple(src_t.shape) != tuple(dst_t.shape) or src_t.dtype != dst_t.dtype:
            raise ValueError(
                f"Checkpoint {ckpt_path} state_dict[{sd_k!r}] shape/dtype mismatch: "
                f"got shape={tuple(src_t.shape)}, dtype={src_t.dtype}; "
                f"expected shape={tuple(dst_t.shape)}, dtype={dst_t.dtype}"
            )
    model.load_state_dict(sd, strict=True)
    if bool(model.head.weight is model.emb.weight) != bool(model_cfg["tie_embeddings"]):
        raise ValueError(
            f"Checkpoint {ckpt_path} embedding-tying invariant violated after load: expected {model_cfg['tie_embeddings']}"
        )
    actual_proj = inspect_model_semantic_proj_mode(model)
    if req_proj is not None and req_proj != actual_proj:
        raise ValueError(
            f"Requested semantic_proj_mode={req_proj!r}, but loaded checkpoint {ckpt_path} has "
            f"actual semantic_head projection architecture {actual_proj!r} (refusing silent substitution!)"
        )
    if actual_proj != "none" and ckpt_proj_cfg != actual_proj:
        raise ValueError(
            f"Checkpoint {ckpt_path} declared semantic_proj_mode={ckpt_proj_cfg!r} but actual "
            f"loaded modules are {actual_proj!r}"
        )

    # 3. Post-load round-trip config verification: reconstructed live cfg MUST match requested cfg verbatim!
    reconstructed_cfg = extract_canonical_model_cfg(model, semantic_mode_override=eff_sem_mode)
    for k in _REQUIRED_CKPT_MODEL_CFG_KEYS:
        if reconstructed_cfg.get(k) != model_cfg.get(k):
            raise ValueError(
                f"Post-load config drift on {k!r} for checkpoint {ckpt_path}: "
                f"expected={model_cfg.get(k)!r} vs reconstructed={reconstructed_cfg.get(k)!r}"
            )
    if bool(model_cfg["enable_vision"]):
        for k in _REQUIRED_CKPT_VISION_CFG_KEYS:
            if reconstructed_cfg.get(k) != model_cfg.get(k):
                raise ValueError(
                    f"Post-load vision config drift on {k!r} for checkpoint {ckpt_path}: "
                    f"expected={model_cfg.get(k)!r} vs reconstructed={reconstructed_cfg.get(k)!r}"
                )

    # Keep `reconstructed_cfg["semantic_proj_mode"]` as the canonical constructor config ("dense"/"clos3")
    # so re-exporting a disabled-semantic-head model never fails (Adv C)!
    model.to(device=device)
    model.eval()
    return model, reconstructed_cfg, tok_spec_val, sha


# ---------------------------------------------------------------------------
# Optional Chord Pareto Diagnostics Sidecar
# ---------------------------------------------------------------------------

@dataclass
class ChordParetoDiagnostics:
    lm_eval_version: str
    torch_version: str
    device: str
    requested_dtype: str
    effective_dtype: str
    dtype: str
    model_params: int
    semantic_proj_mode: str
    semantic_mode: str
    max_length: int
    theoretical_recurrent_state_bytes_at_max_len: int
    decode_execution_mode: str = "full_prefix_recomputation"
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    tokenizer: dict[str, Any] | None = None
    loglikelihood_calls: int = 0
    loglikelihood_requests: int = 0
    loglikelihood_tokens_scored: int = 0
    loglikelihood_wall_sec: float = 0.0
    decode_requests: int = 0
    decode_tokens_generated: int = 0
    decode_wall_sec: float = 0.0
    semantic_aux_samples: int = 0
    semantic_open_fraction_sum: float = 0.0
    semantic_open_fraction_count: int = 0
    semantic_cert_l2_sum: float = 0.0
    semantic_cert_l2_count: int = 0
    semantic_top1_mass_sum: float = 0.0
    semantic_top1_mass_count: int = 0
    semantic_cont_top1_mass_sum: float = 0.0
    semantic_cont_top1_mass_count: int = 0
    semantic_cont_cert_l2_sum: float = 0.0
    semantic_cont_cert_l2_count: int = 0
    semantic_cont_open_fraction_sum: float = 0.0
    semantic_cont_open_fraction_count: int = 0
    peak_vram_mb: float = 0.0

    def reset_counters(self) -> None:
        """Reset all evaluation-local counters & timers while preserving immutable model metadata (R2-B5)."""
        self.loglikelihood_calls = 0
        self.loglikelihood_requests = 0
        self.loglikelihood_tokens_scored = 0
        self.loglikelihood_wall_sec = 0.0
        self.decode_requests = 0
        self.decode_tokens_generated = 0
        self.decode_wall_sec = 0.0
        self.semantic_aux_samples = 0
        self.semantic_open_fraction_sum = 0.0
        self.semantic_open_fraction_count = 0
        self.semantic_cert_l2_sum = 0.0
        self.semantic_cert_l2_count = 0
        self.semantic_top1_mass_sum = 0.0
        self.semantic_top1_mass_count = 0
        self.semantic_cont_top1_mass_sum = 0.0
        self.semantic_cont_top1_mass_count = 0
        self.semantic_cont_cert_l2_sum = 0.0
        self.semantic_cont_cert_l2_count = 0
        self.semantic_cont_open_fraction_sum = 0.0
        self.semantic_cont_open_fraction_count = 0
        self.peak_vram_mb = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["decode_tok_per_s"] = (
            round(self.decode_tokens_generated / self.decode_wall_sec, 3)
            if self.decode_wall_sec > 0.0
            else 0.0
        )
        d["loglikelihood_tok_per_s"] = (
            round(self.loglikelihood_tokens_scored / self.loglikelihood_wall_sec, 3)
            if self.loglikelihood_wall_sec > 0.0
            else 0.0
        )
        d["avg_semantic_open_fraction"] = (
            round(self.semantic_open_fraction_sum / float(self.semantic_open_fraction_count), 6)
            if self.semantic_open_fraction_count > 0
            else None
        )
        d["avg_semantic_cert_l2"] = (
            round(self.semantic_cert_l2_sum / float(self.semantic_cert_l2_count), 6)
            if self.semantic_cert_l2_count > 0
            else None
        )
        d["avg_semantic_top1_mass"] = (
            round(self.semantic_top1_mass_sum / float(self.semantic_top1_mass_count), 6)
            if self.semantic_top1_mass_count > 0
            else None
        )
        d["avg_semantic_cont_top1_mass"] = (
            round(self.semantic_cont_top1_mass_sum / float(self.semantic_cont_top1_mass_count), 6)
            if self.semantic_cont_top1_mass_count > 0
            else None
        )
        d["avg_semantic_cont_cert_l2"] = (
            round(self.semantic_cont_cert_l2_sum / float(self.semantic_cont_cert_l2_count), 6)
            if self.semantic_cont_cert_l2_count > 0
            else None
        )
        d["avg_semantic_cont_open_fraction"] = (
            round(self.semantic_cont_open_fraction_sum / float(self.semantic_cont_open_fraction_count), 6)
            if self.semantic_cont_open_fraction_count > 0
            else None
        )
        return d


def estimate_theoretical_recurrent_state_bytes(model: v67.ChordV67, seq_len: int) -> int:
    """Theoretical FP32 recurrent state bytes (Delta state + sliding window K & V + semantic KV).

    Matches standard KV-cache accounting (counting BOTH K and V tensors for sliding-window
    attention, consistent with upstream `zoology/mixers/slide_attn.py`). Note: current greedy
    decoding recomputes prefixes rather than maintaining a persistent incremental cache.
    """
    depth = len(model.blocks)
    d = int(model.dim)
    n_heads = int(model.n_heads)
    head_dim = d // n_heads
    delta_elems = depth * n_heads * head_dim * head_dim
    win_kv_elems = depth * 2 * min(int(seq_len), int(model.window)) * d
    sem_kv_elems = (
        int(seq_len) * 2 * int(model.semantic_head.k_reads * model.semantic_head.d_mem)
        if model.semantic_head is not None
        else 0
    )
    return int((delta_elems + win_kv_elems + sem_kv_elems) * 4)


# ---------------------------------------------------------------------------
# Strict Greedy Generation Kwargs Normalization & Stop Truncation Helpers
# ---------------------------------------------------------------------------

_SUPPORTED_GREEDY_GEN_KWARGS = frozenset(
    {
        "until",
        "max_gen_toks",
        "max_new_tokens",
        "max_tokens",
        "max_completion_tokens",
        "do_sample",
        "temperature",
        "num_beams",
        "num_return_sequences",
        "eos_token_id",
    }
)


def _canonicalize_until(raw_until: Any) -> tuple[str, ...]:
    """Canonicalize stop specification (`None`, `str`, or `list/tuple[str]`) without char splitting."""
    if raw_until is None:
        return ()
    if isinstance(raw_until, str):
        return (raw_until,)
    if isinstance(raw_until, (list, tuple)):
        out: list[str] = []
        for item in raw_until:
            if not isinstance(item, str):
                raise TypeError(f"Stop sequence entries in `until` must be str, got {type(item)}: {item!r}")
            out.append(item)
        return tuple(out)
    raise TypeError(f"`until` must be None, str, or sequence of str, got {type(raw_until)}: {raw_until!r}")


def _truncate_earliest_stop(text: str, stop_seqs: list[str] | tuple[str, ...]) -> str:
    """Truncate `text` at the minimum matching character offset across ALL non-empty stop sequences."""
    min_idx: int | None = None
    for term in stop_seqs:
        if not term:
            continue
        pos = text.find(term)
        if pos != -1 and (min_idx is None or pos < min_idx):
            min_idx = pos
    return text if min_idx is None else text[:min_idx]


def _require_strict_int(val: Any, name: str, *, min_val: int | None = None) -> int:
    """Lossless integer validation rejecting booleans, fractional floats (incl. np.longdouble!), and nonfinite inputs."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Option {name!r} requires a strict integer, got bool {val!r}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        # Check finiteness & integrality in ORIGINAL precision before narrowing (blocks np.longdouble bypass, R3-B4!)
        if not bool(np.isfinite(val)) or bool(val != np.trunc(val)):
            raise ValueError(f"Option {name!r} requires an exact integer, got fractional/nonfinite {val!r}")
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s or (s[0] in "+-" and not s[1:].isdigit()) or (s[0] not in "+-" and not s.isdigit()):
            raise ValueError(f"Option {name!r} requires a strict integer string, got {val!r}")
        iv = int(s)
    else:
        raise ValueError(f"Option {name!r} requires a strict integer, got {type(val).__name__}: {val!r}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Option {name!r} must be >= {min_val}, got {iv}")
    return iv


def _validate_and_normalize_greedy_gen_kwargs(
    raw_gk: dict[str, Any] | None,
    *,
    default_max_gen_toks: int,
    eos_token_str: str | None,
    eot_token_id: int,
) -> tuple[int, tuple[str, ...]]:
    """Fail closed on ANY unsupported decoding option or fractional integer and return `(max_gen_toks, stop_seqs)`."""
    gk = dict(raw_gk) if raw_gk else {}
    unknown = sorted(k for k in gk.keys() if k not in _SUPPORTED_GREEDY_GEN_KWARGS)
    if unknown:
        raise NotImplementedError(
            f"ChordV67LM.generate_until only supports deterministic greedy decoding; "
            f"unsupported generation kwarg(s): {unknown}. Allowed: {sorted(_SUPPORTED_GREEDY_GEN_KWARGS)}."
        )

    # Reject ANY explicit sampling request (even if temperature is omitted or 0.0!)
    if "do_sample" in gk and gk["do_sample"] is not None:
        if _parse_bool(gk["do_sample"], default=False):
            raise NotImplementedError(
                "ChordV67LM.generate_until implements deterministic greedy decoding only "
                "(do_sample=True is unsupported, even when temperature is omitted or 0.0)."
            )
    if "temperature" in gk and gk["temperature"] is not None:
        if isinstance(gk["temperature"], (bool, np.bool_)):
            raise ValueError(f"temperature cannot be bool: {gk['temperature']!r}")
        temp_val = float(gk["temperature"])
        if not math.isfinite(temp_val) or temp_val != 0.0:
            raise NotImplementedError(
                f"ChordV67LM.generate_until implements deterministic greedy decoding only "
                f"(temperature={gk['temperature']!r} != 0.0 is unsupported)."
            )
    if "num_beams" in gk and gk["num_beams"] is not None:
        nb = _require_strict_int(gk["num_beams"], "num_beams", min_val=1)
        if nb != 1:
            raise NotImplementedError(
                f"ChordV67LM.generate_until does not support beam search (num_beams={gk['num_beams']!r})."
            )
    if "num_return_sequences" in gk and gk["num_return_sequences"] is not None:
        nrs = _require_strict_int(gk["num_return_sequences"], "num_return_sequences", min_val=1)
        if nrs != 1:
            raise NotImplementedError(
                f"ChordV67LM.generate_until does not support num_return_sequences={gk['num_return_sequences']!r}."
            )
    if "eos_token_id" in gk and gk["eos_token_id"] is not None:
        eid = _require_strict_int(gk["eos_token_id"], "eos_token_id", min_val=0)
        if eid != int(eot_token_id):
            raise NotImplementedError(
                f"ChordV67LM.generate_until does not support custom eos_token_id={gk['eos_token_id']!r} "
                f"(tokenizer eot_token_id={eot_token_id})."
            )

    # Validate ALL supported generation-length aliases with lossless integer checking BEFORE upstream normalization!
    gk_for_norm = {k: v for k, v in gk.items() if k not in ("eos_token_id", "num_beams", "num_return_sequences")}
    for len_alias in ("max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens"):
        if len_alias in gk_for_norm and gk_for_norm[len_alias] is not None:
            gk_for_norm[len_alias] = _require_strict_int(gk_for_norm[len_alias], len_alias, min_val=1)

    # Canonicalize `until` BEFORE calling lm-eval's helper so string stops are never split into chars!
    canon_until = list(_canonicalize_until(gk.get("until")))
    gk_for_norm["until"] = canon_until
    gk_for_norm["do_sample"] = False
    gk_for_norm["temperature"] = 0.0
    norm_gk = normalize_gen_kwargs(gk_for_norm, default_max_gen_toks=default_max_gen_toks)
    max_gen = _require_strict_int(norm_gk["max_gen_toks"], "max_gen_toks", min_val=1)
    stop_seqs = tuple(handle_stop_sequences(list(canon_until), eos=eos_token_str))
    return max_gen, stop_seqs


# ---------------------------------------------------------------------------
# Official EleutherAI `lm-evaluation-harness` Model Adapter (`chord_v67`)
# ---------------------------------------------------------------------------

@register_model("chord_v67")
class ChordV67LM(TemplateLM):
    """Official `lm-evaluation-harness` `TemplateLM` adapter for `ChordV67`."""

    backend = "causal"

    def __init__(
        self,
        checkpoint: str | None = None,
        preset: str | None = None,
        tokenizer: str | None = None,
        device: str | None = None,
        dtype: str = "float32",
        batch_size: int | str = 8,
        max_batch_size: int = 64,
        max_length: int | None = None,
        max_gen_toks: int = 256,
        semantic_proj_mode: str | None = None,
        semantic_mode: str | None = None,
        trust_remote_code: bool = False,
        record_pareto_diagnostics: bool = True,
        allow_random_init: bool = False,
        # Optional architectural overrides when `allow_random_init=True`
        vocab: int | None = None,
        dim: int | None = None,
        depth: int | None = None,
        n_heads: int | None = None,
        window: int | None = None,
        chunk_size: int | None = None,
        enable_semantic_head: bool | None = None,
        semantic_k_reads: int | None = None,
        semantic_d_mem: int | None = None,
        seed: int | None = None,
        model_instance: v67.ChordV67 | None = None,
        tokenizer_instance: ChordByteTokenizer | HFTokenizerAdapter | None = None,
    ):
        super().__init__()
        ckpt_str = _parse_opt_str(checkpoint)
        preset_str = _parse_opt_str(preset)
        tok_str = _parse_opt_str(tokenizer)
        allow_rand = _parse_bool(allow_random_init, default=False)
        trust_rc = _parse_bool(trust_remote_code, default=False)
        self._record_pareto = _parse_bool(record_pareto_diagnostics, default=True)
        req_proj_mode = _validate_semantic_proj_mode_arg(semantic_proj_mode)
        req_sem_mode = _validate_semantic_mode_arg(semantic_mode)

        if device is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(str(device))

        dtype_str = str(dtype).strip().lower()
        if dtype_str not in ("float32", "fp32", "float16", "fp16", "bfloat16", "bf16"):
            raise ValueError(f"Unsupported dtype={dtype!r}; choose float32, float16, or bfloat16")
        self._dtype_str = {
            "fp32": "float32",
            "float32": "float32",
            "fp16": "float16",
            "float16": "float16",
            "bf16": "bfloat16",
            "bfloat16": "bfloat16",
        }[dtype_str]
        self._autocast_dtype: torch.dtype | None = (
            torch.float16
            if self._dtype_str == "float16"
            else (torch.bfloat16 if self._dtype_str == "bfloat16" else None)
        )

        # Parse batch size & max_gen_toks losslessly (R3-B4)
        self._max_batch_size = _require_strict_int(max_batch_size, "max_batch_size", min_val=1)
        if isinstance(batch_size, str) and batch_size.strip().lower() == "auto":
            self._batch_size = max(1, min(16, self._max_batch_size))
        else:
            bs_int = _require_strict_int(batch_size, "batch_size", min_val=1)
            self._batch_size = min(bs_int, self._max_batch_size)

        self._max_gen_toks = _require_strict_int(max_gen_toks, "max_gen_toks", min_val=1)
        req_max_len = _parse_opt_int(max_length, name="max_length")

        # Reject ambiguous simultaneous `checkpoint` AND `model_instance` (R2-B3)
        if model_instance is not None and ckpt_str is not None:
            raise ValueError(
                "Cannot specify both `checkpoint` and `model_instance` simultaneously "
                "(refusing ambiguous provenance attribution!)."
            )

        # Load or construct ChordV67 (STRICTLY fail-closed on checkpoint/architecture mismatches!)
        ckpt_sha: str | None = None
        ckpt_tok_spec: str | None = None
        if model_instance is not None:
            if not isinstance(model_instance, v67.ChordV67):
                raise TypeError(f"model_instance must be ChordV67, got {type(model_instance)}")
            actual_proj = inspect_model_semantic_proj_mode(model_instance)
            if req_proj_mode is not None and req_proj_mode != actual_proj:
                raise ValueError(
                    f"Requested semantic_proj_mode={req_proj_mode!r}, but supplied model_instance "
                    f"has actual semantic_head projection architecture {actual_proj!r}"
                )
            eff_sem_mode = req_sem_mode if req_sem_mode is not None else str(model_instance.semantic_mode)
            # R6-B2 / R7-B2: Complete ALL independent validations (canonical extraction, tokenizer compatibility,
            # and max_length bounds) BEFORE mutating caller-owned `model_instance` via `.to()` or `.eval()`!
            extracted_cfg = extract_canonical_model_cfg(
                model_instance, semantic_mode_override=eff_sem_mode
            )
            model_max_len = int(model_instance.max_len)
            if req_max_len is not None and (req_max_len < 2 or req_max_len > model_max_len):
                raise ValueError(
                    f"max_length={req_max_len} must lie in [2, model.max_len={model_max_len}]"
                )
            if tokenizer_instance is not None:
                cand_tok: ChordByteTokenizer | HFTokenizerAdapter = tokenizer_instance
            else:
                eff_tok_spec = tok_str if tok_str is not None else "byte"
                cand_tok = load_tokenizer(eff_tok_spec, trust_remote_code=trust_rc)
            if int(cand_tok.vocab_size) > int(model_instance.vocab):
                raise ValueError(
                    f"Tokenizer vocab_size={cand_tok.vocab_size} exceeds ChordV67 model.vocab="
                    f"{model_instance.vocab} (refusing to wrap or clip token IDs!). "
                    f"Note: current v6.6/v6.7 SuffixCopy packing enforces vocab <= {int(v66.MAX_VOCAB)}."
                )
            if not (0 <= int(cand_tok.eot_token_id) < int(model_instance.vocab)):
                raise ValueError(
                    f"Tokenizer eot_token_id={cand_tok.eot_token_id} out of [0, {model_instance.vocab - 1}]"
                )
            if not (0 <= int(cand_tok.prefix_token_id) < int(model_instance.vocab)):
                raise ValueError(
                    f"Tokenizer prefix_token_id={cand_tok.prefix_token_id} out of [0, {model_instance.vocab - 1}]"
                )
            self.tokenizer = cand_tok
            self._max_length = model_max_len if req_max_len is None else req_max_len
            self.model = model_instance.to(self._device)
            self.model.eval()
            self._semantic_proj_mode = actual_proj
            self._semantic_mode = str(extracted_cfg["semantic_mode"])
            self.model_cfg = extracted_cfg
        elif ckpt_str is not None:
            has_explicit_tok = (tokenizer_instance is not None) or (tok_str is not None)
            self.model, self.model_cfg, ckpt_tok_spec, ckpt_sha = load_chord_v67_checkpoint(
                Path(ckpt_str),
                device=self._device,
                override_semantic_mode=req_sem_mode,
                expected_semantic_proj_mode=req_proj_mode,
                allow_missing_tokenizer_spec=has_explicit_tok,
            )
            self._semantic_proj_mode = inspect_model_semantic_proj_mode(self.model)
            self._semantic_mode = str(self.model_cfg["semantic_mode"])
        else:
            if not allow_rand:
                raise ValueError(
                    "No `checkpoint` was provided to ChordV67LM (refusing to silently benchmark "
                    "random weights!). Pass `checkpoint=/path/to/ckpt.pt` or explicitly set "
                    "`allow_random_init=True` for smoke/self-test verification."
                )
            eff_proj_mode = req_proj_mode if req_proj_mode is not None else "dense"
            eff_sem_mode = req_sem_mode if req_sem_mode is not None else "dense"
            seed_val = _parse_opt_int(seed, name="seed")
            if seed_val is not None:
                seed_all(seed_val)
            if preset_str is not None:
                if preset_str not in SCALE_PRESETS:
                    raise ValueError(f"Unknown preset {preset_str!r}; expected one of {tuple(SCALE_PRESETS)}")
                base_cfg = SCALE_PRESETS[preset_str].to_model_kwargs(
                    vocab=_parse_opt_int(vocab, name="vocab"),
                    max_len=req_max_len,
                    semantic_proj_mode=eff_proj_mode,
                    semantic_mode=eff_sem_mode,
                )
            else:
                base_cfg = {
                    "vocab": _parse_opt_int(vocab, 258, name="vocab"),
                    "dim": _parse_opt_int(dim, 128, name="dim"),
                    "depth": _parse_opt_int(depth, 2, name="depth"),
                    "n_heads": _parse_opt_int(n_heads, 4, name="n_heads"),
                    "max_len": (256 if req_max_len is None else req_max_len),
                    "tie_embeddings": True,
                    "window": _parse_opt_int(window, 24, name="window"),
                    "chunk_size": _parse_opt_int(chunk_size, 32, name="chunk_size"),
                    "enable_vision": False,
                    "enable_semantic_head": (
                        True if enable_semantic_head is None else _parse_bool(enable_semantic_head, True)
                    ),
                    "semantic_k_reads": _parse_opt_int(semantic_k_reads, 4, name="semantic_k_reads"),
                    "semantic_d_mem": _parse_opt_int(semantic_d_mem, 32, name="semantic_d_mem"),
                    "semantic_mode": eff_sem_mode,
                    "semantic_proj_mode": eff_proj_mode,
                }
            # Apply explicit overrides if provided alongside a preset
            for key, raw_v in (
                ("vocab", _parse_opt_int(vocab, name="vocab")),
                ("dim", _parse_opt_int(dim, name="dim")),
                ("depth", _parse_opt_int(depth, name="depth")),
                ("n_heads", _parse_opt_int(n_heads, name="n_heads")),
                ("window", _parse_opt_int(window, name="window")),
                ("chunk_size", _parse_opt_int(chunk_size, name="chunk_size")),
                ("semantic_k_reads", _parse_opt_int(semantic_k_reads, name="semantic_k_reads")),
                ("semantic_d_mem", _parse_opt_int(semantic_d_mem, name="semantic_d_mem")),
            ):
                if raw_v is not None:
                    base_cfg[key] = raw_v
            if enable_semantic_head is not None:
                base_cfg["enable_semantic_head"] = _parse_bool(enable_semantic_head, True)
            self.model = build_chord_v67_model(base_cfg).to(self._device)
            self.model.eval()
            actual_proj = inspect_model_semantic_proj_mode(self.model)
            if req_proj_mode is not None and actual_proj != req_proj_mode:
                raise ValueError(
                    f"Constructed ChordV67 has semantic_proj_mode={actual_proj!r}, "
                    f"which does not match requested {req_proj_mode!r}"
                )
            self.model_cfg = extract_canonical_model_cfg(
                self.model, semantic_mode_override=str(self.model.semantic_mode)
            )
            self._semantic_proj_mode = actual_proj
            self._semantic_mode = str(self.model.semantic_mode)

        if model_instance is None:
            # Load tokenizer and STRICTLY verify tokenizer.vocab_size <= model.vocab (ZERO modulo/clipping!)
            if tokenizer_instance is not None:
                self.tokenizer = tokenizer_instance
            else:
                eff_tok_spec = tok_str if tok_str is not None else (ckpt_tok_spec or "byte")
                self.tokenizer = load_tokenizer(eff_tok_spec, trust_remote_code=trust_rc)

            if int(self.tokenizer.vocab_size) > int(self.model.vocab):
                raise ValueError(
                    f"Tokenizer vocab_size={self.tokenizer.vocab_size} exceeds ChordV67 model.vocab="
                    f"{self.model.vocab} (refusing to wrap or clip token IDs!). "
                    f"Note: current v6.6/v6.7 SuffixCopy packing enforces vocab <= {int(v66.MAX_VOCAB)}."
                )
            if not (0 <= int(self.tokenizer.eot_token_id) < int(self.model.vocab)):
                raise ValueError(
                    f"Tokenizer eot_token_id={self.tokenizer.eot_token_id} out of [0, {self.model.vocab - 1}]"
                )
            if not (0 <= int(self.tokenizer.prefix_token_id) < int(self.model.vocab)):
                raise ValueError(
                    f"Tokenizer prefix_token_id={self.tokenizer.prefix_token_id} out of [0, {self.model.vocab - 1}]"
                )

            # Max sequence length bound
            model_max_len = int(self.model.max_len)
            if req_max_len is None:
                self._max_length = model_max_len
            else:
                if req_max_len < 2 or req_max_len > model_max_len:
                    raise ValueError(
                        f"max_length={req_max_len} must lie in [2, model.max_len={model_max_len}]"
                    )
                self._max_length = req_max_len

        total_params = int(sum(p.numel() for p in self.model.parameters()))
        effective_dtype_str = self._dtype_str if self._device.type == "cuda" else "float32"
        self.pareto = ChordParetoDiagnostics(
            lm_eval_version=get_lm_eval_version(),
            torch_version=str(torch.__version__),
            device=str(self._device),
            requested_dtype=self._dtype_str,
            effective_dtype=effective_dtype_str,
            dtype=effective_dtype_str,
            model_params=total_params,
            semantic_proj_mode=self._semantic_proj_mode,
            semantic_mode=self._semantic_mode,
            max_length=self._max_length,
            theoretical_recurrent_state_bytes_at_max_len=estimate_theoretical_recurrent_state_bytes(
                self.model, self._max_length
            ),
            checkpoint_path=ckpt_str,
            checkpoint_sha256=ckpt_sha,
            tokenizer=self.tokenizer.descriptor(),
        )

    def reset_pareto_diagnostics(self) -> None:
        """Reset evaluation-local Pareto counters and CUDA peak memory statistics (R2-B5)."""
        self.pareto.reset_counters()
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.reset_peak_memory_stats(self._device)

    @classmethod
    def create_from_arg_obj(
        cls, arg_dict: dict[str, Any], additional_config: dict[str, Any] | None = None
    ) -> "ChordV67LM":
        """Merge CLI `additional_config` cleanly with `model_args` (explicit `model_args` take precedence)."""
        merged = {k: v for k, v in (additional_config or {}).items() if v is not None}
        merged.update(arg_dict)
        return cls(**merged)

    _STRICT_INT_ARG_KEYS = frozenset(
        {
            "batch_size",
            "max_batch_size",
            "max_gen_toks",
            "max_length",
            "vocab",
            "dim",
            "depth",
            "n_heads",
            "window",
            "chunk_size",
            "semantic_k_reads",
            "semantic_d_mem",
            "seed",
        }
    )
    _OPT_INT_ARG_KEYS = frozenset(
        {
            "max_length",
            "vocab",
            "dim",
            "depth",
            "n_heads",
            "window",
            "chunk_size",
            "semantic_k_reads",
            "semantic_d_mem",
            "seed",
        }
    )

    @classmethod
    def _prevalidate_strict_int_arg_string(cls, arg_string: str | None) -> dict[str, Any]:
        """Losslessly validate integer-only textual arguments BEFORE upstream float parsing (R4-B5).

        Upstream `lm_eval.utils.simple_parse_args_string` narrows decimal strings through Python
        `float`, turning e.g. `"0.99999999999999999"` into `1.0`. Validate EVERY occurrence of
        integer-only keys using arbitrary-precision `Decimal` BEFORE `simple_parse_args_string` runs!
        """
        overrides: dict[str, Any] = {}
        if not arg_string:
            return overrides
        for raw_item in [arg for arg in str(arg_string).strip().split(",") if arg]:
            parts = raw_item.split("=")
            if len(parts) < 2:
                continue
            raw_k = parts[0]
            k_clean = raw_k.strip()
            if k_clean not in cls._STRICT_INT_ARG_KEYS:
                continue
            raw_v = "=".join(parts[1:]).strip()
            is_quoted = len(raw_v) >= 2 and raw_v[0] == raw_v[-1] and raw_v[0] in ("'", '"')
            val_txt = raw_v[1:-1].strip() if is_quoted else raw_v
            low = val_txt.lower()
            if k_clean == "batch_size" and low == "auto":
                overrides[raw_k] = "auto"
                continue
            if k_clean in cls._OPT_INT_ARG_KEYS and low in ("", "none", "null"):
                overrides[raw_k] = None
                continue
            if is_quoted:
                # Explicitly quoted strings must be pure signed integer strings (matching `_require_strict_int`)
                overrides[raw_k] = _require_strict_int(val_txt, k_clean)
                continue
            if low in ("true", "false"):
                raise ValueError(f"Option {k_clean!r} requires a strict integer, got bool string {raw_v!r}")
            if not val_txt:
                raise ValueError(f"Option {k_clean!r} requires a strict integer, got empty value")
            # Pure signed integer string fast path
            if (val_txt[0] in "+-" and val_txt[1:].isdigit()) or val_txt.isdigit():
                overrides[raw_k] = int(val_txt)
                continue
            # Arbitrary-precision Decimal check (blocks `"0.99999999999999999"`, `"1.9999999999999999999"`, etc.!)
            if len(val_txt) > 512:
                raise ValueError(f"Option {k_clean!r} textual value too long for integer parsing: {raw_v!r}")
            with localcontext() as ctx:
                ctx.prec = max(64, len(val_txt) + 32)
                try:
                    dec = Decimal(val_txt)
                except InvalidOperation as exc:
                    raise ValueError(
                        f"Option {k_clean!r} requires a strict integer, got {raw_v!r}"
                    ) from exc
                if not dec.is_finite():
                    raise ValueError(
                        f"Option {k_clean!r} requires a finite exact integer, got {raw_v!r}"
                    )
                if dec != dec.to_integral_value():
                    raise ValueError(
                        f"Option {k_clean!r} requires an exact integer, got fractional value {raw_v!r}"
                    )
                if abs(dec) > Decimal(10) ** 30:
                    raise ValueError(f"Option {k_clean!r} integer magnitude out of bounds: {raw_v!r}")
                overrides[raw_k] = int(dec)
        return overrides

    @classmethod
    def create_from_arg_string(
        cls, arg_string: str, additional_config: dict[str, Any] | None = None
    ) -> "ChordV67LM":
        """Parse comma-separated `arg_string` with lossless integer pre-validation and merge with `additional_config` (Adv D / R4-B5)."""
        from lm_eval import utils as lm_utils

        int_overrides = cls._prevalidate_strict_int_arg_string(arg_string)
        parsed = lm_utils.simple_parse_args_string(arg_string)
        parsed.update(int_overrides)
        return cls.create_from_arg_obj(parsed, additional_config)

    @property
    def eot_token_id(self) -> int:
        return int(self.tokenizer.eot_token_id)

    @property
    def prefix_token_id(self) -> int:
        return int(self.tokenizer.prefix_token_id)

    @property
    def max_length(self) -> int:
        return int(self._max_length)

    @property
    def max_gen_toks(self) -> int:
        return int(self._max_gen_toks)

    @property
    def batch_size(self) -> int:
        return int(self._batch_size)

    @property
    def device(self) -> torch.device:
        return self._device

    def tok_encode(
        self,
        string: str,
        left_truncate_len: int | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        ids = self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens or False))
        self._validate_token_ids(ids)
        if left_truncate_len is not None and len(ids) > left_truncate_len:
            ids = ids[-int(left_truncate_len):]
        return ids

    def _encode_pair(
        self, context: str, continuation: str
    ) -> tuple[list[int], list[int]]:
        """Encode `(context, continuation)` preserving lm-eval whitespace rules while FAILING CLOSED
        if a BPE/SentencePiece tokenizer merges tokens across the boundary (preventing silent drops!).
        """
        if not context:
            raise ValueError("Context cannot be empty in _encode_pair")
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tok_encode(context + continuation)
        context_enc = self.tok_encode(context)
        ctx_len = len(context_enc)
        if whole_enc[:ctx_len] != context_enc:
            raise ValueError(
                "Tokenizer merged tokens across the (context, continuation) boundary: "
                f"encode(context)={context_enc!r} is NOT a prefix of encode(context+continuation)={whole_enc!r}. "
                "Refusing to silently drop continuation content!"
            )
        continuation_enc = whole_enc[ctx_len:]
        if continuation != "" and len(continuation_enc) == 0:
            raise ValueError(
                f"Non-empty continuation {continuation!r} produced empty continuation_enc after context={context!r}"
            )
        return context_enc, continuation_enc

    def tok_decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _validate_token_ids(self, ids: list[int]) -> None:
        v = int(self.model.vocab)
        for tid in ids:
            if tid < 0 or tid >= v:
                raise ValueError(
                    f"Encoded token ID {tid} outside model vocab [0, {v - 1}] (refusing to wrap/clip!)"
                )

    def _autocast_ctx(self):
        if self._autocast_dtype is not None and self._device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=self._autocast_dtype, enabled=True)
        return contextlib.nullcontext()

    def _update_peak_vram(self) -> None:
        if self._device.type == "cuda":
            mb = float(torch.cuda.max_memory_allocated(self._device) / (1024.0 * 1024.0))
            if mb > self.pareto.peak_vram_mb:
                self.pareto.peak_vram_mb = round(mb, 2)

    @torch.no_grad()
    def _model_call(
        self,
        inps: torch.Tensor,
        *,
        positions: int | None = None,
        capture_aux: bool = False,
        valid_inplens: list[int] | None = None,
        scored_contlens: list[int] | None = None,
    ) -> torch.Tensor:
        """Execute `ChordV67` forward pass cleanly in eval/no_grad mode."""
        self.model.eval()
        need_aux = bool(capture_aux and self._record_pareto and self.model.semantic_head is not None)
        with self._autocast_ctx():
            out = self.model(
                inps,
                positions=positions,
                semantic_mode=self._semantic_mode,
                return_aux=need_aux,
            )
        if need_aux:
            logits, aux = out
            if isinstance(aux, dict):
                self._record_semantic_aux(aux, valid_inplens=valid_inplens, scored_contlens=scored_contlens)
        else:
            logits = out
        self._update_peak_vram()
        return logits

    def _record_semantic_aux(
        self,
        aux: dict[str, Any],
        *,
        valid_inplens: list[int] | None = None,
        scored_contlens: list[int] | None = None,
    ) -> None:
        """Harvest exact, unpadded, token-weighted `SemanticEvidenceHeadV67` routing diagnostics.

        Masks strictly over valid unpadded query positions `[0, inplen)` (and separately over
        scored continuation positions `[inplen - contlen, inplen)`), accumulating total FP64 sums
        and valid element counts so all metrics are 100% batch-size invariant.
        """
        recorded = False
        sh = self.model.semantic_head

        def _build_masks(b_sz: int, q_sz: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
            if valid_inplens is None:
                vm = torch.ones((b_sz, q_sz), dtype=torch.bool, device=dev)
                return vm, None
            pos = torch.arange(q_sz, device=dev).unsqueeze(0)  # [1, Q]
            inpl = torch.tensor(valid_inplens, dtype=torch.long, device=dev).unsqueeze(1)  # [B, 1]
            vm = pos < inpl  # [B, Q]
            cm: torch.Tensor | None = None
            if scored_contlens is not None:
                contl = torch.tensor(scored_contlens, dtype=torch.long, device=dev).unsqueeze(1)
                cm = vm & (pos >= (inpl - contl))
            return vm, cm

        w_mem = aux.get("weights")
        if isinstance(w_mem, torch.Tensor) and w_mem.ndim == 4 and w_mem.numel() > 0:
            # w_mem: [B, K_read, Q, M]
            b_sz, k_r, q_sz, _ = w_mem.shape
            top1 = w_mem.detach().float().max(dim=-1).values.double()  # [B, K_read, Q]
            vm_bq, cm_bq = _build_masks(b_sz, q_sz, top1.device)
            vm_bkq = vm_bq.unsqueeze(1).expand(b_sz, k_r, q_sz)
            fin_bkq = torch.isfinite(top1)
            eff_v = vm_bkq & fin_bkq
            cnt_v = int(eff_v.sum().item())
            if cnt_v > 0:
                self.pareto.semantic_top1_mass_sum += float(top1[eff_v].sum().item())
                self.pareto.semantic_top1_mass_count += cnt_v
                recorded = True
            if cm_bq is not None:
                eff_c = cm_bq.unsqueeze(1).expand(b_sz, k_r, q_sz) & fin_bkq
                cnt_c = int(eff_c.sum().item())
                if cnt_c > 0:
                    self.pareto.semantic_cont_top1_mass_sum += float(top1[eff_c].sum().item())
                    self.pareto.semantic_cont_top1_mass_count += cnt_c

        cert = aux.get("cert")
        if isinstance(cert, dict):
            cl2_t = cert.get("cert_l2_tensor")
            if isinstance(cl2_t, torch.Tensor) and cl2_t.ndim == 3 and cl2_t.numel() > 0:
                # cl2_t: [B, K_read, Q]
                b_sz, k_r, q_sz = cl2_t.shape
                cl2_d = cl2_t.detach().double()
                vm_bq, cm_bq = _build_masks(b_sz, q_sz, cl2_d.device)
                vm_bkq = vm_bq.unsqueeze(1).expand(b_sz, k_r, q_sz)
                fin_bkq = torch.isfinite(cl2_d)
                eff_v = vm_bkq & fin_bkq
                cnt_v = int(eff_v.sum().item())
                if cnt_v > 0:
                    self.pareto.semantic_cert_l2_sum += float(cl2_d[eff_v].sum().item())
                    self.pareto.semantic_cert_l2_count += cnt_v
                    recorded = True
                if cm_bq is not None:
                    eff_c = cm_bq.unsqueeze(1).expand(b_sz, k_r, q_sz) & fin_bkq
                    cnt_c = int(eff_c.sum().item())
                    if cnt_c > 0:
                        self.pareto.semantic_cont_cert_l2_sum += float(cl2_d[eff_c].sum().item())
                        self.pareto.semantic_cont_cert_l2_count += cnt_c

            # Exact unpadded per-query open_fraction matching `retrieve_paged` (`k_open / max(1, n_vis_pages)`):
            vis_mask = aux.get("vis_mask")
            if isinstance(vis_mask, torch.Tensor) and vis_mask.ndim == 3 and sh is not None:
                b_sz, q_sz, m_len = vis_mask.shape
                p_sz = int(sh.page_size)
                open_p = int(sh.open_pages)
                n_pages = (m_len + p_sz - 1) // p_sz
                pad_m = n_pages * p_sz - m_len
                vm_pad = F.pad(vis_mask.bool(), (0, pad_m), value=False) if pad_m > 0 else vis_mask.bool()
                n_vis_pages = vm_pad.view(b_sz, q_sz, n_pages, p_sz).any(dim=-1).sum(dim=-1)  # [B, Q]
                k_open = n_vis_pages.clamp_max(open_p)
                open_frac_bq = k_open.double() / n_vis_pages.clamp_min(1).double()  # [B, Q]
                vm_bq, cm_bq = _build_masks(b_sz, q_sz, open_frac_bq.device)
                cnt_v = int(vm_bq.sum().item())
                if cnt_v > 0:
                    self.pareto.semantic_open_fraction_sum += float(open_frac_bq[vm_bq].sum().item())
                    self.pareto.semantic_open_fraction_count += cnt_v
                    recorded = True
                if cm_bq is not None:
                    cnt_c = int(cm_bq.sum().item())
                    if cnt_c > 0:
                        self.pareto.semantic_cont_open_fraction_sum += float(open_frac_bq[cm_bq].sum().item())
                        self.pareto.semantic_cont_open_fraction_count += cnt_c

        if recorded:
            self.pareto.semantic_aux_samples += 1

    @torch.no_grad()
    def _canonical_singleton_greedy_token(self, prefix_ids_1d: list[int]) -> int:
        """Unconditional shape- & batch-invariant singleton + FP64-head + FP64-terminal-bonus greedy resolver (R3-B3).

        Executes EVERY exact greedy decision (`loglikelihood` `is_greedy` and `generate_until`)
        through the identical `[1, L]` singleton prefix path with FP64 `lm_head` AND FP64
        `terminal_readout` multiplication & scatter-add, guaranteeing 100% invariance across
        batch sizes, right-padding, and semantic query-norm rounding for any identical effective
        prefix (note: `generate_until` reserves generation budget space while `loglikelihood`
        uses the full causal teacher-forcing window, Adv A).
        """
        x1 = torch.tensor([prefix_ids_1d], dtype=torch.long, device=self._device)
        self.model.eval()
        with self._autocast_ctx():
            st = self.model.states(x1)
        rail_avg = (st.u + st.v) * 0.5
        rail_bad = ~torch.isfinite(rail_avg).all(dim=-1)
        has_rail_bad = bool(rail_bad.any().item())
        rail_clean = (
            torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
            if has_rail_bad
            else rail_avg
        )
        with self._autocast_ctx():
            h_full = self.model.norm_f(rail_clean)
            if self.model.semantic_head is not None:
                h_last, _ = self.model.semantic_head(
                    h_full,
                    st.meta,
                    positions=-1,
                    mode=self._semantic_mode,
                    return_aux=False,
                    rail_nonfin=(rail_bad if has_rail_bad else None),
                )
            else:
                h_last = h_full[:, -1, :]
        # Exact FP64 head projection + FP64 terminal copy bonus multiplication & scatter-add (R3-B3)!
        logits_64 = F.linear(h_last.double(), self.model.head.weight.double())
        if self.model.terminal_readout is not None and st.meta.route is not None:
            ro = self.model.terminal_readout
            weights_all = ro.scorer.weights(h_full, st.meta)
            n_seq = int(st.meta.lexical_id.size(1))
            raw_slots = torch.where(st.meta.route >= 0, st.meta.route & v66.SLOT_MASK, -1)
            t_pos = torch.arange(n_seq, dtype=torch.int64, device=h_full.device).view(1, n_seq, 1)
            slot_valid = (st.meta.route >= 0) & (raw_slots >= 0) & (raw_slots < t_pos)
            safe_slots = torch.where(slot_valid, raw_slots, torch.zeros_like(raw_slots))
            target_ids = st.meta.lexical_id.to(torch.int64).gather(1, safe_slots.flatten(1)).view_as(raw_slots)
            target_ids = torch.where(slot_valid, target_ids, torch.zeros_like(target_ids))
            target_ids_last = target_ids[:, -1, :]
            weights_last_64 = weights_all[:, -1, :].double()
            bonus_64 = ro.gamma.detach().double() * weights_last_64
            logits_64 = logits_64.scatter_add(-1, target_ids_last, bonus_64)
        self._update_peak_vram()
        if not bool(torch.isfinite(logits_64).all().item()):
            raise RuntimeError("Nonfinite logits in canonical singleton greedy resolver")
        return int(logits_64.argmax(dim=-1).item())

    # -----------------------------------------------------------------------
    # Primitive 1: Exact Causal Teacher-Forced Log-Likelihood
    # -----------------------------------------------------------------------

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str] | None, list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
        compute_is_greedy: bool = True,
    ) -> list[tuple[float, bool]]:
        del disable_tqdm
        if not requests:
            return []

        def _collate(req: tuple[tuple[str, str] | None, list[int], list[int]]):
            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        re_ord = Collator(requests, sort_fn=_collate, group_by=None)
        bs = int(override_bs) if (override_bs is not None and int(override_bs) > 0) else self._batch_size
        chunks = re_ord.get_batched(n=bs)

        results: list[tuple[float, bool]] = []
        t0 = time.perf_counter()

        for chunk in chunks:
            inps_list: list[list[int]] = []
            conts_list: list[list[int]] = []
            inplens: list[int] = []
            cache_keys: list[tuple[str, str] | None] = []

            for cache_key, context_enc, continuation_enc in chunk:
                if len(context_enc) == 0:
                    raise ValueError("context_enc cannot be empty in _loglikelihood_tokens")
                if len(continuation_enc) == 0:
                    raise ValueError("continuation_enc cannot be empty in _loglikelihood_tokens")
                if len(continuation_enc) > self.max_length:
                    raise ValueError(
                        f"Continuation length {len(continuation_enc)} exceeds max_length={self.max_length}"
                    )
                self._validate_token_ids(context_enc)
                self._validate_token_ids(continuation_enc)

                # Exact causal HFLM slicing: drop last target token so position t predicts token t+1
                full = context_enc + continuation_enc
                inp = full[-(self.max_length + 1) :][:-1]
                inplen = len(inp)
                if inplen < len(continuation_enc):
                    raise ValueError(
                        f"Internal slicing invariant violated: inplen={inplen} < contlen={len(continuation_enc)}"
                    )
                inps_list.append(inp)
                conts_list.append(continuation_enc)
                inplens.append(inplen)
                cache_keys.append(cache_key)

            # Canonical unpadded singleton forward pass per teacher-forced request (R4-B1):
            # guarantees 100% batch-size-invariant log-likelihoods & multiple-choice accuracy even
            # under sensitive semantic query-normalization geometry, while preserving exact causal
            # slicing, FP32 log-softmax, FP64 summation, and unpadded Pareto diagnostics.
            for cache_key, inp_seq, cont_toks, inplen in zip(cache_keys, inps_list, conts_list, inplens):
                contlen = len(cont_toks)
                inp_1 = torch.tensor([inp_seq], dtype=torch.long, device=self._device)
                logits_1 = self._model_call(
                    inp_1,
                    positions=None,
                    capture_aux=True,
                    valid_inplens=[inplen],
                    scored_contlens=[contlen],
                )
                self.pareto.loglikelihood_calls += 1
                # Slice exact continuation prediction positions [inplen - contlen : inplen]
                cont_logits = logits_1[0, inplen - contlen : inplen, :].float()
                if not bool(torch.isfinite(cont_logits).all().item()):
                    raise RuntimeError("Nonfinite logits produced by ChordV67 during loglikelihood evaluation")
                log_probs = F.log_softmax(cont_logits, dim=-1)
                target_t = torch.tensor(cont_toks, dtype=torch.long, device=self._device)
                if compute_is_greedy:
                    base_pos = inplen - contlen
                    is_greedy = True
                    for rel_j, tgt_id in enumerate(cont_toks):
                        if self._canonical_singleton_greedy_token(inp_seq[: base_pos + rel_j + 1]) != int(tgt_id):
                            is_greedy = False
                            break
                else:
                    is_greedy = False
                selected = log_probs.gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
                total_ll = float(selected.double().sum().item())
                if not math.isfinite(total_ll):
                    raise RuntimeError(f"Nonfinite loglikelihood {total_ll!r}")
                ans = (total_ll, is_greedy)
                results.append(ans)
                self.pareto.loglikelihood_requests += 1
                self.pareto.loglikelihood_tokens_scored += contlen
                if cache_key is not None:
                    self.cache_hook.add_partial("loglikelihood", cache_key, ans)

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        self.pareto.loglikelihood_wall_sec += time.perf_counter() - t0
        return re_ord.get_original(results)

    # -----------------------------------------------------------------------
    # Primitive 2: Exact Sliding-Window Rolling Log-Likelihood (Perplexity)
    # -----------------------------------------------------------------------

    def loglikelihood_rolling(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[float]:
        all_windows: list[tuple[int, tuple[None, list[int], list[int]]]] = []
        window_counts: list[int] = []

        for req_idx, (string,) in enumerate([req.args for req in requests]):
            tok_list = self.tok_encode(string)
            if not tok_list:
                window_counts.append(0)
                continue
            rolling_windows = list(
                map(
                    make_disjoint_window,
                    get_rolling_token_windows(
                        token_list=tok_list,
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            windows = [(None, ctx, cont) for ctx, cont in rolling_windows]
            all_windows.extend((req_idx, w) for w in windows)
            window_counts.append(len(windows))

        all_window_nlls: list[tuple[float, bool]] = []
        if all_windows:
            raw_windows = [w for _, w in all_windows]
            all_window_nlls = self._loglikelihood_tokens(
                raw_windows, disable_tqdm=disable_tqdm, override_bs=self._batch_size, compute_is_greedy=False
            )

        out: list[float] = []
        cursor = 0
        for req_idx, count in enumerate(window_counts):
            if count == 0:
                total_ll = 0.0
            else:
                total_ll = float(sum(ll for ll, _ in all_window_nlls[cursor : cursor + count]))
                cursor += count
            if not math.isfinite(total_ll):
                raise RuntimeError(f"Nonfinite rolling loglikelihood {total_ll!r}")
            out.append(total_ll)
            (string,) = requests[req_idx].args
            self.cache_hook.add_partial("loglikelihood_rolling", (string,), total_ll)
        return out

    # -----------------------------------------------------------------------
    # Primitive 3: Exact Greedy `generate_until` (Zero Left-Pad Contamination!)
    # -----------------------------------------------------------------------

    def _greedy_generate_equal_len_batch(
        self,
        prompt_ids_batch: list[list[int]],
        *,
        max_gen_toks: int,
        stop_seqs: list[str],
    ) -> tuple[list[str], int]:
        """Autoregressive greedy decode over a batch of EQUAL-length prompts (zero left-padding!)."""
        b = len(prompt_ids_batch)
        prompt_len = len(prompt_ids_batch[0])
        if any(len(p) != prompt_len for p in prompt_ids_batch):
            raise ValueError("_greedy_generate_equal_len_batch requires equal-length prompts")

        seq = torch.tensor(prompt_ids_batch, dtype=torch.long, device=self._device)
        gen_tokens: list[list[int]] = [[] for _ in range(b)]
        finished = [False] * b
        total_gen = 0
        eot_id = self.eot_token_id
        nonempty_stops = [s for s in stop_seqs if len(s) > 0]

        for _step in range(max_gen_toks):
            if all(finished):
                break
            step_in = seq[:, -self.max_length :] if seq.size(1) > self.max_length else seq
            # Unconditional canonical singleton-prefix greedy decode (R3-B3): mathematically identical
            # across batch_size=1,2,4,... AND 100% consistent with loglikelihood `is_greedy` on any
            # identical effective prefix (note `generate_until` reserves generation budget space while
            # `loglikelihood` uses the full causal teacher-forcing window, Adv A).
            next_list: list[int] = [eot_id] * b
            for bi in range(b):
                if finished[bi]:
                    continue
                tid = self._canonical_singleton_greedy_token(step_in[bi].tolist())
                next_list[bi] = tid
                total_gen += 1
                if tid == eot_id:
                    finished[bi] = True
                    continue
                if int(tid) >= int(self.tokenizer.vocab_size):
                    raise ValueError(
                        f"Model generated unmapped token ID {int(tid)} >= tokenizer.vocab_size="
                        f"{int(self.tokenizer.vocab_size)} (refusing to silently drop undecodable output token!)"
                    )
                gen_tokens[bi].append(int(tid))
                if nonempty_stops:
                    decoded = self.tok_decode(gen_tokens[bi], skip_special_tokens=True)
                    if any(st in decoded for st in nonempty_stops):
                        finished[bi] = True

            if all(finished):
                break
            next_tok = torch.tensor(next_list, dtype=torch.long, device=self._device)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)

        outputs: list[str] = []
        for toks in gen_tokens:
            raw_text = self.tok_decode(toks, skip_special_tokens=True)
            # Order-independent earliest-offset stop truncation across ALL stop sequences!
            clean_text = _truncate_earliest_stop(raw_text, stop_seqs)
            outputs.append(clean_text)
        return outputs, total_gen

    def generate_until(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[str]:
        del disable_tqdm
        if not requests:
            return []

        # Step 1: Validate & canonicalize EVERY request's gen_kwargs BEFORE grouping so
        # {"until": "AB"} and {"until": ["A", "B"]} NEVER collide in grouping keys!
        t0 = time.perf_counter()
        grouped: dict[tuple[int, tuple[str, ...]], list[tuple[int, str, dict[str, Any]]]] = {}
        for orig_idx, req in enumerate(requests):
            ctx, raw_gk = req.args
            max_gen, stop_seqs = _validate_and_normalize_greedy_gen_kwargs(
                raw_gk,
                default_max_gen_toks=self._max_gen_toks,
                eos_token_str=self.tokenizer.eos_token,
                eot_token_id=self.eot_token_id,
            )
            grouped.setdefault((max_gen, stop_seqs), []).append((orig_idx, ctx, raw_gk))

        final_results: list[str | None] = [None] * len(requests)

        for (max_gen, stop_seqs), items in grouped.items():
            # Truncate prompt contexts from the left if longer than max_ctx_len (exact HFLM rule when
            # max_gen < max_length; intentional sliding-prefix extension when max_gen >= max_length, Adv B).
            max_ctx_len = max(1, self.max_length - max_gen) if self.max_length > max_gen else self.max_length
            encoded_prompts: list[list[int]] = []
            for _orig_idx, ctx, _raw_gk in items:
                ids = self.tok_encode(ctx, left_truncate_len=max_ctx_len)
                if not ids:
                    ids = [self.prefix_token_id]
                encoded_prompts.append(ids)

            # Sub-group strictly by EXACT prompt length -> ZERO left-padding contamination!
            group_outputs: list[str | None] = [None] * len(items)
            buckets: dict[int, list[int]] = {}
            for local_i, ids in enumerate(encoded_prompts):
                buckets.setdefault(len(ids), []).append(local_i)

            for _plen in sorted(buckets.keys(), reverse=True):
                idxs = buckets[_plen]
                for start in range(0, len(idxs), self._batch_size):
                    sub_idxs = idxs[start : start + self._batch_size]
                    sub_prompts = [encoded_prompts[i] for i in sub_idxs]
                    outs, n_gen = self._greedy_generate_equal_len_batch(
                        sub_prompts, max_gen_toks=max_gen, stop_seqs=list(stop_seqs)
                    )
                    self.pareto.decode_tokens_generated += n_gen
                    for local_i, text_out in zip(sub_idxs, outs):
                        group_outputs[local_i] = text_out

            for (orig_idx, ctx, gk_orig), text_out in zip(items, group_outputs):
                assert text_out is not None
                final_results[orig_idx] = text_out
                self.pareto.decode_requests += 1
                self.cache_hook.add_partial("generate_until", (ctx, gk_orig), text_out)

        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        self.pareto.decode_wall_sec += time.perf_counter() - t0
        return [r for r in final_results if r is not None]


# ---------------------------------------------------------------------------
# Official `lm_eval.simple_evaluate` Runner
# ---------------------------------------------------------------------------

def resolve_tasks(suite: str | None, tasks_csv: str | None) -> list[str]:
    if suite is not None and tasks_csv is not None:
        raise ValueError("Specify either --suite or --tasks, not both")
    if suite is not None:
        if suite not in SUITE_PRESETS:
            raise ValueError(f"Unknown suite {suite!r}; expected one of {tuple(SUITE_PRESETS)}")
        return list(SUITE_PRESETS[suite])
    if tasks_csv is not None:
        items = [t.strip() for t in tasks_csv.split(",") if t.strip()]
        if not items:
            raise ValueError("--tasks must contain at least one task name")
        return items
    raise ValueError("Must specify --suite, --tasks, --describe-presets, or --self-test")


def run_lm_harness_eval(
    *,
    lm: ChordV67LM,
    tasks: list[str | Any],
    num_fewshot: int | None = None,
    limit: int | float | None = None,
    bootstrap_iters: int = 0,
    seed: int = 2026,
    out_path: Path | None = None,
    pareto_out_path: Path | None = None,
    log_samples: bool = False,
) -> dict[str, Any]:
    """Run unmodified `lm_eval.simple_evaluate` on `ChordV67LM` and persist strict JSON + evaluation-local Pareto sidecar."""
    # Always start with a clean evaluation-local accumulator & CUDA peak-memory window (R2-B5)!
    lm.reset_pareto_diagnostics()
    raw = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=lm.batch_size,
        device=str(lm.device),
        limit=limit,
        bootstrap_iters=bootstrap_iters,
        log_samples=log_samples,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    if raw is None:
        raise RuntimeError("lm_eval.simple_evaluate returned None")

    # Capture final evaluation peak VRAM right before snapshotting summary (Adv D)
    lm._update_peak_vram()
    pareto_summary = lm.pareto.to_summary_dict()
    report = {
        "schema_version": 1,
        "harness": "EleutherAI/lm-evaluation-harness",
        "lm_eval_version": get_lm_eval_version(),
        "registered_model_name": "chord_v67",
        "model_cfg": lm.model_cfg,
        "results": raw.get("results", {}),
        "versions": raw.get("versions", {}),
        "n-shot": raw.get("n-shot", {}),
        "higher_is_better": raw.get("higher_is_better", {}),
        "chord_pareto_diagnostics": pareto_summary,
    }
    if out_path is not None:
        save_json_strict(out_path, report)
    if pareto_out_path is not None:
        save_json_strict(pareto_out_path, pareto_summary)
    return report


# ---------------------------------------------------------------------------
# Comprehensive Offline CPU Self-Test (Ground-Truth Parity + Real simple_evaluate)
# ---------------------------------------------------------------------------

def _build_in_memory_selftest_tasks():
    """Build 3 real `lm_eval.api.task.ConfigurableTask` tasks covering all 3 official output types."""
    import datasets
    from lm_eval.api.task import ConfigurableTask

    mc_rows = [
        {"question": "Color of sky?", "choices": [" blue", " green", " rock"], "gold": 0},
        {"question": "2 + 2 =", "choices": [" 5", " 4", " 9"], "gold": 1},
        {"question": "Capital of France?", "choices": [" Paris", " Rome"], "gold": 0},
        {"question": "Opposite of hot?", "choices": [" warm", " cold"], "gold": 1},
    ]
    ppl_rows = [
        {"text": "Chord v6.7 uses reversible Q30 rails and strictly linear O(P) visual scans."},
        {"text": "Newton-Schulz polar updates keep every Clos-3 block well-conditioned during training."},
    ]
    gen_rows = [
        {"prompt": "Q: Repeat A.\nA:", "answer": "A"},
        {"prompt": "Q: Repeat B.\nA:", "answer": "B"},
        {"prompt": "Short:", "answer": "ok"},
    ]

    mc_task = ConfigurableTask(
        config={
            "task": "chord_selftest_mc",
            "custom_dataset": lambda **kw: {"validation": datasets.Dataset.from_list(mc_rows)},
            "validation_split": "validation",
            "output_type": "multiple_choice",
            "doc_to_text": "{{question}}",
            "doc_to_target": "{{gold}}",
            "doc_to_choice": "{{choices}}",
            "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
            "metadata": {"version": 1.0},
        }
    )
    ppl_task = ConfigurableTask(
        config={
            "task": "chord_selftest_ppl",
            "custom_dataset": lambda **kw: {"validation": datasets.Dataset.from_list(ppl_rows)},
            "validation_split": "validation",
            "output_type": "loglikelihood_rolling",
            "doc_to_text": "{{text}}",
            "doc_to_target": "{{text}}",
            "metric_list": [
                {"metric": "word_perplexity", "aggregation": "weighted_perplexity", "higher_is_better": False},
                {"metric": "byte_perplexity", "aggregation": "weighted_perplexity", "higher_is_better": False},
                {"metric": "bits_per_byte", "aggregation": "bits_per_byte", "higher_is_better": False},
            ],
            "metadata": {"version": 1.0},
        }
    )
    gen_task = ConfigurableTask(
        config={
            "task": "chord_selftest_gen",
            "custom_dataset": lambda **kw: {"validation": datasets.Dataset.from_list(gen_rows)},
            "validation_split": "validation",
            "output_type": "generate_until",
            "doc_to_text": "{{prompt}}",
            "doc_to_target": "{{answer}}",
            "generation_kwargs": {"until": ["\n", "."], "do_sample": False, "max_gen_toks": 8},
            "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
            "metadata": {"version": 1.0},
        }
    )
    return [mc_task, ppl_task, gen_task]


@torch.no_grad()
def _pytorch_oracle_loglikelihood(
    model: v67.ChordV67,
    context_enc: list[int],
    continuation_enc: list[int],
    max_length: int,
) -> tuple[float, bool]:
    """Unbatched single-sequence PyTorch ground truth for `loglikelihood`."""
    full = context_enc + continuation_enc
    inp = full[-(max_length + 1) :][:-1]
    t = torch.tensor([inp], dtype=torch.long)
    logits = model(t)[0].float()
    contlen = len(continuation_enc)
    cont_logits = logits[-contlen:, :]
    lp = F.log_softmax(cont_logits, dim=-1)
    tgt = torch.tensor(continuation_enc, dtype=torch.long)
    ll = float(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).double().sum().item())
    # Exact raw-logit argmax matching greedy generation under near-ties (B4)
    is_greedy = bool((cont_logits.argmax(dim=-1) == tgt).all().item())
    return ll, is_greedy


@torch.no_grad()
def _pytorch_oracle_greedy_generate(
    model: v67.ChordV67,
    tok: ChordByteTokenizer,
    prompt_ids: list[int],
    *,
    max_length: int,
    max_gen_toks: int,
    stop_seqs: list[str],
) -> str:
    """Unbatched single-sequence PyTorch ground truth for greedy `generate_until`."""
    cur = list(prompt_ids)
    gen: list[int] = []
    nonempty = [s for s in stop_seqs if len(s) > 0]
    for _ in range(max_gen_toks):
        step_in = cur[-max_length:] if len(cur) > max_length else cur
        t = torch.tensor([step_in], dtype=torch.long)
        logits = model(t)[0, -1, :].float()
        nxt = int(logits.argmax(dim=-1).item())
        if nxt == tok.eot_token_id:
            break
        gen.append(nxt)
        cur.append(nxt)
        if nonempty:
            dec = tok.decode(gen, skip_special_tokens=True)
            if any(st in dec for st in nonempty):
                break
    return _truncate_earliest_stop(tok.decode(gen, skip_special_tokens=True), stop_seqs)


def run_self_test() -> dict[str, Any]:
    """Comprehensive CPU verification of `ChordV67LM` against exact PyTorch ground truth & `lm_eval`."""
    torch.set_num_threads(1)

    # 1. Registry check
    assert "chord_v67" in MODEL_REGISTRY, "chord_v67 failed to register in lm_eval MODEL_REGISTRY"
    assert MODEL_REGISTRY["chord_v67"] is ChordV67LM

    # 2. Fail-closed guards
    try:
        ChordV67LM(allow_random_init=False)
        raise AssertionError("ChordV67LM allowed random init without checkpoint!")
    except ValueError:
        pass

    try:
        ChordV67LM(allow_random_init=True, vocab=128, dim=64, depth=2, n_heads=2, max_length=64,
                   semantic_k_reads=2, semantic_d_mem=32, tokenizer="byte")
        raise AssertionError("ChordV67LM accepted tokenizer vocab=258 > model.vocab=128!")
    except ValueError:
        pass

    try:
        build_chord_v67_model({"vocab": int(v66.MAX_VOCAB) + 1, "dim": 64, "depth": 2, "n_heads": 2, "max_len": 64})
        raise AssertionError("build_chord_v67_model accepted vocab > MAX_VOCAB!")
    except ValueError:
        pass

    # 3. Verify Lean Part V scale preset economics + exact 0-param match against real instantiated ChordV67
    preset_table = {name: compute_scale_preset_economics(name) for name in SCALE_PRESETS}
    assert preset_table["nano_t4"]["supported_by_current_v66_max_vocab"] is True
    assert preset_table["nano_t4"]["semantic_head_ns_speedup"] > 100.0
    assert preset_table["flagship_1b"]["total_params_dense_sem"] > 1_000_000_000
    assert preset_table["flagship_1b"]["semantic_head_ns_speedup"] > 1_000.0
    # Verify real CPU instantiation matches meta-device formula to 0 params on a compact model
    seed_all(2026)
    lm = ChordV67LM(
        allow_random_init=True,
        tokenizer="byte",
        device="cpu",
        dtype="float32",
        batch_size=3,
        max_length=48,
        max_gen_toks=10,
        vocab=258,
        dim=64,
        depth=2,
        n_heads=2,
        window=16,
        chunk_size=16,
        enable_semantic_head=True,
        semantic_k_reads=2,
        semantic_d_mem=32,
        seed=2026,
    )
    assert lm.pareto.model_params == sum(p.numel() for p in lm.model.parameters())

    # 4. Verify `model(ids, positions=-1)` matches `model(ids)[:, -1, :]` within FP32 GEMM precision
    probe_ids = torch.randint(0, 258, (3, 21), dtype=torch.long)
    with torch.no_grad():
        lg_full = lm.model(probe_ids)[:, -1, :]
        lg_last = lm.model(probe_ids, positions=-1)
    assert lg_full.shape == lg_last.shape and torch.allclose(lg_full, lg_last, atol=1e-5, rtol=1e-5), (
        f"ChordV67(ids, positions=-1) diverged from ChordV67(ids)[:, -1, :]: "
        f"max_diff={(lg_full - lg_last).abs().max().item()}"
    )

    # 5. Primitive 1 (`loglikelihood`): exact PyTorch parity (empty ctx, trailing space, truncation, batch right-pad)
    ll_pairs = [
        ("", "hello"),
        ("The quick ", "brown fox"),
        ("A" * 60 + " tail ", "target!"),  # triggers left truncation beyond max_length=48
        ("x", "y"),
        ("Short prompt", " longer continuation text"),
    ]
    ll_reqs = [
        Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i)
        for i, pair in enumerate(ll_pairs)
    ]
    ll_got = lm.loglikelihood(ll_reqs, disable_tqdm=True)
    for (ctx, cont), (got_ll, got_greedy) in zip(ll_pairs, ll_got):
        if ctx == "":
            c_enc = [lm.prefix_token_id]
            k_enc = lm.tok_encode(cont)
        else:
            c_enc, k_enc = lm._encode_pair(ctx, cont)
        exp_ll, exp_greedy = _pytorch_oracle_loglikelihood(lm.model, c_enc, k_enc, lm.max_length)
        assert abs(got_ll - exp_ll) < 1e-5, f"loglikelihood mismatch for {(ctx, cont)}: {got_ll} vs {exp_ll}"
        assert got_greedy == exp_greedy, f"is_greedy mismatch for {(ctx, cont)}: {got_greedy} vs {exp_greedy}"

    # 6. Primitive 2 (`loglikelihood_rolling`): exact multi-window sliding parity + empty string
    roll_texts = [
        "",
        "Short text.",
        "Chord v6.7 sliding window perplexity verification across more than forty-eight UTF-8 bytes of text!",
    ]
    roll_reqs = [
        Instance(request_type="loglikelihood_rolling", doc={}, arguments=(txt,), idx=i)
        for i, txt in enumerate(roll_texts)
    ]
    roll_got = lm.loglikelihood_rolling(roll_reqs, disable_tqdm=True)
    assert roll_got[0] == 0.0
    for txt, got_rll in zip(roll_texts[1:], roll_got[1:]):
        wins = list(
            map(
                make_disjoint_window,
                get_rolling_token_windows(
                    token_list=lm.tok_encode(txt),
                    prefix_token=lm.prefix_token_id,
                    max_seq_len=lm.max_length,
                    context_len=1,
                ),
            )
        )
        exp_rll = sum(_pytorch_oracle_loglikelihood(lm.model, c, k, lm.max_length)[0] for c, k in wins)
        assert abs(got_rll - exp_rll) < 1e-5, f"rolling loglikelihood mismatch: {got_rll} vs {exp_rll}"

    # 7. Primitive 3 (`generate_until`): mixed lengths in 1 batch vs unbatched oracle (ZERO left-pad contamination!)
    gen_specs = [
        ("Short", {"until": ["\n"], "max_gen_toks": 7, "do_sample": False}),
        ("A medium length prompt", {"until": ["\n"], "max_gen_toks": 7, "do_sample": False}),
        ("Same5", {"until": ["\n"], "max_gen_toks": 7, "do_sample": False}),  # exact length 5 == "Short" -> batched!
        ("Z" * 60, {"until": [".", "\n"], "max_gen_toks": 6, "do_sample": False}),  # truncated prompt
        ("", {"until": ["\n"], "max_gen_toks": 5, "do_sample": False}),  # empty prompt -> prefix_token_id
    ]
    gen_reqs = [
        Instance(request_type="generate_until", doc={}, arguments=spec, idx=i)
        for i, spec in enumerate(gen_specs)
    ]
    gen_got = lm.generate_until(gen_reqs, disable_tqdm=True)
    assert isinstance(lm.tokenizer, ChordByteTokenizer)
    for (prompt, gk), got_str in zip(gen_specs, gen_got):
        mg = int(gk["max_gen_toks"])
        max_ctx = max(1, lm.max_length - mg)
        p_ids = lm.tok_encode(prompt, left_truncate_len=max_ctx) or [lm.prefix_token_id]
        stops = handle_stop_sequences(gk["until"], eos=lm.tokenizer.eos_token)
        exp_str = _pytorch_oracle_greedy_generate(
            lm.model, lm.tokenizer, p_ids, max_length=lm.max_length, max_gen_toks=mg, stop_seqs=stops
        )
        assert got_str == exp_str, f"generate_until mismatch for {prompt!r}: {got_str!r} vs {exp_str!r}"

    # Fail-closed on stochastic sampling
    try:
        lm.generate_until(
            [Instance(request_type="generate_until", doc={}, arguments=("Hi", {"do_sample": True, "temperature": 0.8}), idx=0)],
            disable_tqdm=True,
        )
        raise AssertionError("generate_until failed to reject do_sample=True!")
    except NotImplementedError:
        pass

    # 8. Checkpoint save + reload via `ChordV67LM.create_from_arg_string` + real `lm_eval.simple_evaluate`!
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "chord_v67_selftest.pt"
        out_p = Path(td) / "lm_eval_selftest.json"
        pareto_p = Path(td) / "lm_eval_selftest_pareto.json"
        save_chord_v67_checkpoint(ckpt_p, lm.model, lm.model_cfg, tokenizer_spec="byte")

        arg_str = (
            f"checkpoint={ckpt_p},tokenizer=byte,device=cpu,dtype=float32,"
            f"batch_size=2,max_length=48,max_gen_toks=8"
        )
        lm_reloaded = ChordV67LM.create_from_arg_string(arg_str)
        assert lm_reloaded.pareto.checkpoint_sha256 == file_sha256(ckpt_p)

        # Bit-for-bit checkpoint reload parity
        ll_reloaded = lm_reloaded.loglikelihood(ll_reqs[:2], disable_tqdm=True)
        assert ll_reloaded == ll_got[:2], f"Checkpoint reload diverged: {ll_reloaded} vs {ll_got[:2]}"

        # Run REAL unmodified `lm_eval.simple_evaluate` on all 3 official output types!
        tasks = _build_in_memory_selftest_tasks()
        report = run_lm_harness_eval(
            lm=lm_reloaded,
            tasks=tasks,
            num_fewshot=0,
            bootstrap_iters=0,
            seed=2026,
            out_path=out_p,
            pareto_out_path=pareto_p,
        )
        parsed = load_json_strict(out_p)
        parsed_pareto = load_json_strict(pareto_p)
        for tname in ("chord_selftest_mc", "chord_selftest_ppl", "chord_selftest_gen"):
            assert tname in parsed["results"], f"Missing task {tname} in lm_eval results!"
        assert parsed_pareto["loglikelihood_tokens_scored"] > 0
        assert parsed_pareto["decode_tokens_generated"] > 0
        assert parsed_pareto["avg_semantic_top1_mass"] is not None and 0.0 <= parsed_pareto["avg_semantic_top1_mass"] <= 1.0
        assert parsed_pareto["lm_eval_version"] == get_lm_eval_version()

        # Verify string-name registry resolution `model="chord_v67"` directly through unmodified `lm_eval.simple_evaluate`
        # AND paged semantic routing diagnostics (`open_fraction`, `mean_cert_l2`)!
        paged_arg_str = f"{arg_str},semantic_mode=paged"
        raw_str_eval = lm_eval.simple_evaluate(
            model="chord_v67",
            model_args=paged_arg_str,
            tasks=[tasks[0]],
            num_fewshot=0,
            bootstrap_iters=0,
            log_samples=False,
            random_seed=2026,
            numpy_random_seed=2026,
            torch_random_seed=2026,
            fewshot_random_seed=2026,
        )
        assert raw_str_eval is not None and "chord_selftest_mc" in raw_str_eval["results"]
        lm_paged = ChordV67LM.create_from_arg_string(paged_arg_str)
        lm_paged.loglikelihood(ll_reqs[:1], disable_tqdm=True)
        paged_p = lm_paged.pareto.to_summary_dict()
        assert paged_p["avg_semantic_open_fraction"] is not None and 0.0 <= paged_p["avg_semantic_open_fraction"] <= 1.0
        assert paged_p["avg_semantic_cert_l2"] is not None and paged_p["avg_semantic_cert_l2"] >= 0.0

        # 9. Regression tests for Round 1 Astra blockers B1, B2, B3, B4, B5, B6, B8, B10!
        # B1: Paged checkpoint preserves semantic_mode="paged" by default; conflicting clos3 rejected everywhere!
        m_paged = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=48, tie_embeddings=True,
            window=16, chunk_size=16, enable_vision=False, enable_semantic_head=True,
            semantic_k_reads=2, semantic_d_mem=32, semantic_page_size=4, semantic_open_pages=1,
            semantic_mode="paged",
        ).eval()
        with torch.no_grad():
            assert m_paged.semantic_head is not None
            nn.init.normal_(m_paged.semantic_head.fusion_out.weight, std=0.2)
        paged_cfg = {
            "vocab": 258, "dim": 64, "depth": 2, "n_heads": 2, "max_len": 48, "tie_embeddings": True,
            "window": 16, "chunk_size": 16, "enable_vision": False, "enable_semantic_head": True,
            "semantic_k_reads": 2, "semantic_d_mem": 32, "semantic_page_size": 4, "semantic_open_pages": 1,
            "semantic_mode": "paged", "semantic_proj_mode": "dense",
        }
        paged_ckpt_p = Path(td) / "paged_ckpt.pt"
        save_chord_v67_checkpoint(paged_ckpt_p, m_paged, paged_cfg, tokenizer_spec="byte")
        lm_p_orig = ChordV67LM(model_instance=m_paged, tokenizer="byte", device="cpu", batch_size=2, max_length=48)
        lm_p_reloaded = ChordV67LM(checkpoint=str(paged_ckpt_p), device="cpu", batch_size=2, max_length=48)
        assert lm_p_reloaded._semantic_mode == "paged", "B1 regression: default checkpoint reload lost semantic_mode='paged'!"
        assert lm_p_orig.loglikelihood(ll_reqs[:2], disable_tqdm=True) == lm_p_reloaded.loglikelihood(ll_reqs[:2], disable_tqdm=True)
        for bad_kwargs in (
            {"checkpoint": str(ckpt_p), "semantic_proj_mode": "clos3", "device": "cpu"},
            {"model_instance": lm.model, "semantic_proj_mode": "clos3", "tokenizer": "byte", "device": "cpu"},
        ):
            try:
                ChordV67LM(**bad_kwargs)
                raise AssertionError(f"B1 regression: accepted conflicting semantic_proj_mode='clos3' for {bad_kwargs}")
            except ValueError:
                pass

        # B2: Stop grouping collision ("AB" vs ["A", "B"]) & earliest-offset multi-stop truncation
        assert _truncate_earliest_stop("xabc", ["bc", "abc"]) == "x"
        assert _truncate_earliest_stop("xabc", ["abc", "bc"]) == "x"
        r_ab = Instance(request_type="generate_until", doc={}, arguments=("A", {"until": "AB", "max_gen_toks": 3}), idx=0)
        r_list = Instance(request_type="generate_until", doc={}, arguments=("A", {"until": ["A", "B"], "max_gen_toks": 3}), idx=1)
        indep = [lm.generate_until([r_ab], disable_tqdm=True)[0], lm.generate_until([r_list], disable_tqdm=True)[0]]
        fwd_pair = lm.generate_until([r_ab, r_list], disable_tqdm=True)
        rev_pair = lm.generate_until([r_list, r_ab], disable_tqdm=True)
        assert fwd_pair == indep and list(reversed(rev_pair)) == indep, f"B2 stop collision: {indep} vs {fwd_pair} vs {rev_pair}"

        # B3: Explicit allowlist rejects ALL unsupported sampling/beam/penalty kwargs
        for bad_gk in (
            {"do_sample": True},
            {"do_sample": True, "top_p": 0.9},
            {"do_sample": True, "temperature": 0.9},
            {"temperature": 0.5},
            {"num_beams": 3},
            {"penalty_alpha": 0.5, "top_k": 4},
            {"repetition_penalty": 2.0},
            {"num_return_sequences": 2},
        ):
            try:
                lm.generate_until([Instance(request_type="generate_until", doc={}, arguments=("Hi", bad_gk), idx=0)], disable_tqdm=True)
                raise AssertionError(f"B3 regression: generate_until accepted unsupported kwargs {bad_gk!r}")
            except NotImplementedError:
                pass

        # B4: Exact raw-logit is_greedy agrees with generate_until under 1e-7 near-tie!
        m_tie = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, tie_embeddings=False,
            window=16, chunk_size=16, enable_vision=False, enable_semantic_head=False,
        ).eval()
        with torch.no_grad():
            m_tie.head.weight.zero_()
            # Make h_last nonzero on dim 0 via norm_f + emb, then set head.weight[66, :] so logit[66] - logit[0] ~ 1e-7
            x_probe = torch.tensor([[65]], dtype=torch.long)
            st_p = m_tie.states(x_probe)
            h_p = m_tie.norm_f((st_p.u + st_p.v) * 0.5)[0, 0]
            h_norm2 = float((h_p * h_p).sum().item())
            m_tie.head.weight[66].copy_(h_p * (1e-7 / max(1e-12, h_norm2)))
            if m_tie.terminal_readout is not None:
                m_tie.terminal_readout.gamma.zero_()
        lm_tie = ChordV67LM(model_instance=m_tie, tokenizer="byte", device="cpu", batch_size=2, max_length=32)
        gen_b = lm_tie.generate_until([Instance(request_type="generate_until", doc={}, arguments=("A", {"max_gen_toks": 1}), idx=0)], disable_tqdm=True)[0]
        ll_b = lm_tie.loglikelihood([Instance(request_type="loglikelihood", doc={}, arguments=("A", "B"), idx=0)], disable_tqdm=True)[0]
        ll_0 = lm_tie.loglikelihood([Instance(request_type="loglikelihood", doc={}, arguments=("A", "\x00"), idx=0)], disable_tqdm=True)[0]
        assert gen_b == "B" and ll_b[1] is True and ll_0[1] is False, f"B4 near-tie mismatch: gen={gen_b!r}, ll_b={ll_b}, ll_0={ll_0}"

        # B5: _encode_pair fails closed on cross-boundary BPE merge ("x"+"yz" -> "xy"+"z")
        class _MergingTok:
            vocab_size = 10
            eot_token_id = 0
            prefix_token_id = 0
            eos_token = "<eos>"
            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                del add_special_tokens
                out, i = [], 0
                while i < len(s):
                    if s[i:i + 2] == "xy":
                        out.append(5); i += 2
                    else:
                        out.append({"x": 2, "y": 3, "z": 4}.get(s[i], 1)); i += 1
                return out
            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                del skip_special_tokens
                return "".join({2: "x", 3: "y", 4: "z", 5: "xy"}.get(i, "") for i in ids)
            def descriptor(self) -> dict[str, Any]:
                return {"kind": "mock_bpe", "vocab_size": 10}

        lm_bpe = ChordV67LM(model_instance=lm.model, tokenizer_instance=_MergingTok(), device="cpu", max_length=48)
        try:
            lm_bpe._encode_pair("x", "yz")
            raise AssertionError("B5 regression: _encode_pair silently dropped 'y' on cross-boundary merge!")
        except ValueError:
            pass

        # B10: Batch-size invariant unpadded Pareto diagnostics (bs=1 == bs=2 == bs=3) in BOTH dense & paged modes!
        b10_reqs = [
            Instance(request_type="loglikelihood", doc={}, arguments=("Short", " ok"), idx=0),
            Instance(request_type="loglikelihood", doc={}, arguments=("A much longer prompt sequence here", " yes!"), idx=1),
            Instance(request_type="loglikelihood", doc={}, arguments=("Mid prompt text", " no"), idx=2),
        ]
        dense_top1_by_bs = []
        paged_cert_by_bs = []
        paged_of_by_bs = []
        for bs_test in (1, 2, 3):
            lm_d_bs = ChordV67LM(checkpoint=str(ckpt_p), device="cpu", batch_size=bs_test, max_length=48)
            lm_d_bs.loglikelihood(b10_reqs, disable_tqdm=True)
            dp = lm_d_bs.pareto.to_summary_dict()
            dense_top1_by_bs.append((dp["avg_semantic_top1_mass"], dp["avg_semantic_cont_top1_mass"]))

            lm_p_bs = ChordV67LM(checkpoint=str(paged_ckpt_p), device="cpu", batch_size=bs_test, max_length=48)
            lm_p_bs.loglikelihood(b10_reqs, disable_tqdm=True)
            pp = lm_p_bs.pareto.to_summary_dict()
            paged_cert_by_bs.append((pp["avg_semantic_cert_l2"], pp["avg_semantic_cont_cert_l2"]))
            paged_of_by_bs.append((pp["avg_semantic_open_fraction"], pp["avg_semantic_cont_open_fraction"]))
        for i in (1, 2):
            assert abs(dense_top1_by_bs[0][0] - dense_top1_by_bs[i][0]) < 1e-5, f"B10 dense top1 batch drift: {dense_top1_by_bs}"
            assert abs(dense_top1_by_bs[0][1] - dense_top1_by_bs[i][1]) < 1e-5, f"B10 dense cont top1 drift: {dense_top1_by_bs}"
            assert abs(paged_cert_by_bs[0][0] - paged_cert_by_bs[i][0]) < 1e-5, f"B10 paged cert drift: {paged_cert_by_bs}"
            assert abs(paged_of_by_bs[0][0] - paged_of_by_bs[i][0]) < 1e-5, f"B10 paged open_frac drift: {paged_of_by_bs}"

        # B6: Fresh-subprocess standalone upstream CLI test via `--lm-eval-cli`!
        cli_dir = Path(td) / "cli_task"
        cli_dir.mkdir(parents=True, exist_ok=True)
        (cli_dir / "data.jsonl").write_text(
            '{"question": "1+1?", "choices": [" 2", " 3"], "gold": 0}\n'
            '{"question": "Sky?", "choices": [" blue", " rock"], "gold": 0}\n',
            encoding="utf-8",
        )
        (cli_dir / "chord_cli_smoke.yaml").write_text(
            f"task: chord_cli_smoke\n"
            f"dataset_path: json\n"
            f"dataset_kwargs:\n"
            f"  data_files:\n"
            f"    validation: {cli_dir / 'data.jsonl'}\n"
            f"validation_split: validation\n"
            f"output_type: multiple_choice\n"
            f"doc_to_text: '{{{{question}}}}'\n"
            f"doc_to_target: '{{{{gold}}}}'\n"
            f"doc_to_choice: '{{{{choices}}}}'\n"
            f"metric_list:\n"
            f"  - metric: acc\n"
            f"    aggregation: mean\n"
            f"    higher_is_better: true\n"
            f"metadata:\n"
            f"  version: 1.0\n",
            encoding="utf-8",
        )
        cli_out = Path(td) / "cli_results"
        proc = subprocess.run(
            [
                sys.executable, "-B", "-Werror", str(Path(__file__).resolve()),
                "--lm-eval-cli",
                "--model", "chord_v67",
                "--model_args", f"checkpoint={ckpt_p},max_length=48",
                "--device", "cpu",
                "--batch_size", "2",
                "--include_path", str(cli_dir),
                "--tasks", "chord_cli_smoke",
                "--output_path", str(cli_out),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, (
            f"B6 standalone --lm-eval-cli subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "chord_cli_smoke" in proc.stdout, f"B6 CLI output missing chord_cli_smoke:\n{proc.stdout}"

        # A5 / Adv C: Strict 0-D non-complex scalar tensor JSON serialization
        assert _sanitize_json_obj(torch.tensor(3.5)) == 3.5
        for bad_t in (torch.tensor([1.0, 2.0]), torch.ones(1, 1), torch.tensor(complex(float("nan"), 0.0))):
            try:
                _sanitize_json_obj(bad_t)
                raise AssertionError(f"Adv C: tensor {bad_t!r} should raise TypeError")
            except TypeError:
                pass

        # 10. Regression tests for Round 2 Astra blockers R2-B2, R2-B3, R2-B4, R2-B5, R2-B6 & Adv A/D!
        # R2-B2: Inspect ALL 7 projections — reject mixed dense/Clos-3 AND 2-factor Clos!
        m_mix = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=48, enable_vision=False,
            enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode="clos3",
        ).eval()
        assert inspect_model_semantic_proj_mode(m_mix) == "clos3"
        m_mix.semantic_head.fusion_out = nn.Linear(64, 64, bias=False)
        try:
            ChordV67LM(model_instance=m_mix, semantic_proj_mode="clos3", device="cpu")
            raise AssertionError("R2-B2: accepted mixed Clos-3 + dense fusion_out!")
        except ValueError:
            pass
        m_f2 = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=48, enable_vision=False,
            enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode="dense",
        ).eval()
        m_f2.semantic_head.wq = v62.ClosMonarchLinear(64, 64, factors=2)
        try:
            inspect_model_semantic_proj_mode(m_f2)
            raise AssertionError("R2-B2: accepted 2-factor ClosMonarchLinear!")
        except ValueError:
            pass

        # R2-B3: Injected model_instance exports COMPLETE canonical cfg (paged page_size=4, open_pages=1, untied emb!)
        # AND rejects simultaneous checkpoint + model_instance!
        m_inj = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=48, tie_embeddings=False,
            window=16, chunk_size=16, enable_vision=False, enable_semantic_head=True,
            semantic_k_reads=2, semantic_d_mem=32, semantic_page_size=4, semantic_open_pages=1,
            semantic_mode="paged", semantic_proj_mode="dense",
        ).eval()
        with torch.no_grad():
            nn.init.normal_(m_inj.semantic_head.fusion_out.weight, std=0.4)
            nn.init.normal_(m_inj.head.weight, std=0.05)
        lm_inj = ChordV67LM(model_instance=m_inj, tokenizer="byte", device="cpu", batch_size=2, max_length=48)
        inj_ckpt = Path(td) / "inj_roundtrip.pt"
        save_chord_v67_checkpoint(inj_ckpt, m_inj, lm_inj.model_cfg, tokenizer_spec="byte")
        lm_inj_re = ChordV67LM(checkpoint=str(inj_ckpt), device="cpu", batch_size=2, max_length=48)
        assert lm_inj_re.model.head.weight is not lm_inj_re.model.emb.weight, "R2-B3: untied weights became tied!"
        assert lm_inj_re.model.semantic_head.page_size == 4 and lm_inj_re.model.semantic_head.open_pages == 1
        assert lm_inj.loglikelihood(ll_reqs[:2], disable_tqdm=True) == lm_inj_re.loglikelihood(ll_reqs[:2], disable_tqdm=True)
        try:
            ChordV67LM(checkpoint=str(inj_ckpt), model_instance=m_inj, device="cpu")
            raise AssertionError("R2-B3: accepted simultaneous checkpoint and model_instance!")
        except ValueError:
            pass

        # R2-B4: Exact Astra projection-shape / batching near-tie repro -> 100% consistent across [p], [p,p], and loglikelihood!
        seed_all(2026)
        m_b4 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, tie_embeddings=False,
            window=16, chunk_size=16, enable_vision=False, enable_semantic_head=False,
        ).eval()
        prompt_b4 = "abcdefghij"
        x_b4 = torch.tensor([list(prompt_b4.encode("utf-8"))], dtype=torch.long)
        with torch.no_grad():
            if m_b4.terminal_readout is not None:
                m_b4.terminal_readout.gamma.zero_()
            m_b4.head.weight.zero_()
            st_b4 = m_b4.states(x_b4)
            h_b4 = m_b4.norm_f((st_b4.u + st_b4.v) * 0.5)[0, -1]
            m_b4.head.weight[65:67] = 0.01 * h_b4
            m_b4.head.weight[66, 15] += 1e-7
        lm_b4 = ChordV67LM(model_instance=m_b4, tokenizer="byte", device="cpu", batch_size=4, max_length=32)
        g1 = lm_b4.generate_until([Instance(request_type="generate_until", doc={}, arguments=(prompt_b4, {"max_gen_toks": 1}), idx=0)], disable_tqdm=True)
        g2 = lm_b4.generate_until([
            Instance(request_type="generate_until", doc={}, arguments=(prompt_b4, {"max_gen_toks": 1}), idx=0),
            Instance(request_type="generate_until", doc={}, arguments=(prompt_b4, {"max_gen_toks": 1}), idx=1),
        ], disable_tqdm=True)
        ll_a = lm_b4.loglikelihood([Instance(request_type="loglikelihood", doc={}, arguments=(prompt_b4, "A"), idx=0)], disable_tqdm=True)[0]
        ll_b2 = lm_b4.loglikelihood([Instance(request_type="loglikelihood", doc={}, arguments=(prompt_b4, "B"), idx=0)], disable_tqdm=True)[0]
        assert g1 == ["B"] and g2 == ["B", "B"] and ll_a[1] is False and ll_b2[1] is True, (
            f"R2-B4 near-tie batch/shape divergence: g1={g1}, g2={g2}, ll_a={ll_a}, ll_b={ll_b2}"
        )

        # R2-B5: Pareto diagnostics reset cleanly at every run_lm_harness_eval boundary (no cross-run contamination!)
        lm_reloaded.loglikelihood(ll_reqs[:1], disable_tqdm=True)
        lm_reloaded.generate_until([gen_reqs[0]], disable_tqdm=True)
        r_run1 = run_lm_harness_eval(lm=lm_reloaded, tasks=[tasks[0]], num_fewshot=0, bootstrap_iters=0, seed=2026)
        r_run2 = run_lm_harness_eval(lm=lm_reloaded, tasks=[tasks[0]], num_fewshot=0, bootstrap_iters=0, seed=2026)
        p1, p2 = r_run1["chord_pareto_diagnostics"], r_run2["chord_pareto_diagnostics"]
        assert p1["loglikelihood_requests"] == p2["loglikelihood_requests"] == 10, (p1, p2)
        assert p1["decode_requests"] == p2["decode_requests"] == 0, (p1, p2)
        assert p1["avg_semantic_top1_mass"] == p2["avg_semantic_top1_mass"], (p1, p2)

        # R2-B6: Reject fractional floats & booleans on generation integer options!
        for frac_gk in (
            {"num_beams": 1.9},
            {"num_return_sequences": 1.2},
            {"eos_token_id": 256.8},
            {"max_gen_toks": 1.8},
            {"max_new_tokens": True},
        ):
            try:
                lm.generate_until([Instance(request_type="generate_until", doc={}, arguments=("Hi", frac_gk), idx=0)], disable_tqdm=True)
                raise AssertionError(f"R2-B6: accepted fractional/bool generation option {frac_gk!r}")
            except ValueError:
                pass

        # Adv A & Adv D: Effective CPU dtype provenance & create_from_arg_string duplicate-key merging!
        lm_dup = ChordV67LM.create_from_arg_string(
            f"checkpoint={ckpt_p},device=cpu,batch_size=2,dtype=float16",
            additional_config={"device": "cpu", "batch_size": 1},
        )
        assert lm_dup.batch_size == 2
        assert lm_dup.pareto.requested_dtype == "float16" and lm_dup.pareto.effective_dtype == "float32"

        # 11. Regression tests for Round 3 Astra blockers R3-B1, R3-B2, R3-B3, R3-B4!
        # R3-B1: d_sem=256 > d_rail=64 -> valid d_fusion=256 accepted; bogus d_fusion=64, missing bias, bad b3 shape, bad model.semantic_proj_mode rejected!
        m_wide_sem = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=64, enable_vision=False,
            semantic_mode="paged", semantic_page_size=4, semantic_open_pages=1,
            semantic_k_reads=4, semantic_d_mem=64,
        ).eval()
        assert inspect_model_semantic_proj_mode(m_wide_sem) == "dense"
        m_wide_bad = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=False,
            semantic_k_reads=4, semantic_d_mem=64,
        ).eval()
        m_wide_bad.semantic_head.fusion_in = nn.Linear(320, 64)
        m_wide_bad.semantic_head.fusion_out = nn.Linear(64, 64, bias=False)
        try:
            inspect_model_semantic_proj_mode(m_wide_bad)
            raise AssertionError("R3-B1: accepted invalid fusion width 64 != d_fusion=256!")
        except ValueError:
            pass
        m_nobias = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=False,
            semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_nobias.semantic_head.fusion_in = nn.Linear(128, 64, bias=False)
        try:
            inspect_model_semantic_proj_mode(m_nobias)
            raise AssertionError("R3-B1: accepted bias-free fusion_in!")
        except ValueError:
            pass
        m_bad_b3 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=False,
            semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode="clos3",
        ).eval()
        m_bad_b3.semantic_head.wk_fine.b3 = nn.Parameter(torch.ones(1))
        try:
            inspect_model_semantic_proj_mode(m_bad_b3)
            raise AssertionError("R3-B1: accepted malformed Clos-3 b3 shape!")
        except ValueError:
            pass
        m_bad_meta = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=False,
            semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode="dense",
        ).eval()
        m_bad_meta.semantic_proj_mode = "clos3"
        try:
            inspect_model_semantic_proj_mode(m_bad_meta)
            raise AssertionError("R3-B1: accepted conflicting model.semantic_proj_mode metadata!")
        except ValueError:
            pass

        # R3-B2: Reject incomplete checkpoint metadata & fake tie_embeddings=True with mismatched tensors;
        # preserve include_rail_memory=False and vision use_tile_mean/use_cuda_scan/max_grid!
        altered_missing = Path(td) / "missing_tie.pt"
        obj_inj = torch.load(inj_ckpt, map_location="cpu", weights_only=True)
        obj_m = dict(obj_inj)
        obj_m["model_cfg"] = {k: v for k, v in obj_inj["model_cfg"].items() if k != "tie_embeddings"}
        torch.save(obj_m, altered_missing)
        try:
            ChordV67LM(checkpoint=str(altered_missing), device="cpu")
            raise AssertionError("R3-B2: accepted checkpoint missing tie_embeddings!")
        except ValueError:
            pass
        altered_fake_tie = Path(td) / "fake_tie.pt"
        obj_ft = dict(obj_inj)
        obj_ft["model_cfg"] = dict(obj_inj["model_cfg"], tie_embeddings=True)
        torch.save(obj_ft, altered_fake_tie)
        try:
            ChordV67LM(checkpoint=str(altered_fake_tie), device="cpu")
            raise AssertionError("R3-B2: accepted tie_embeddings=True when emb.weight != head.weight!")
        except ValueError:
            pass
        m_norail = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=48, enable_vision=False,
            semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_norail.semantic_head.include_rail_memory = False
        nr_p = Path(td) / "norail.pt"
        save_chord_v67_checkpoint(nr_p, m_norail, tokenizer_spec="byte")
        lm_nr = ChordV67LM(checkpoint=str(nr_p), device="cpu")
        assert lm_nr.model.semantic_head.include_rail_memory is False, "R3-B2: lost include_rail_memory=False!"

        # R3-B3: Exact Astra semantic query-norm batching counterexample + FP64 terminal bonus counterexample!
        seed_all(2026)
        m_r3b3 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        with torch.no_grad():
            if m_r3b3.terminal_readout is not None:
                m_r3b3.terminal_readout.gamma.zero_()
            s_33 = m_r3b3.states(torch.tensor([[97]], dtype=torch.long))
            h_33 = m_r3b3.norm_f((s_33.u + s_33.v) * 0.5)[0, -1]
            m_r3b3.semantic_head.fusion_out.weight.normal_(0, 0.4)
            w_q33 = m_r3b3.semantic_head.wq.weight
            w_q33.sub_(((w_q33 @ h_33) / (h_33 @ h_33))[:, None] * h_33)
            m_r3b3.head.weight.zero_()
            m_r3b3.head.weight[65:67].normal_(0, 0.07, generator=torch.Generator().manual_seed(1899))
        lm_r3b3 = ChordV67LM(model_instance=m_r3b3, tokenizer="byte", batch_size=4, device="cpu")
        g_r3 = Instance(request_type="generate_until", doc={}, arguments=("a", {"max_gen_toks": 1}), idx=0)
        q_r3 = Instance(request_type="loglikelihood", doc={}, arguments=("a", "A"), idx=0)
        g_1 = lm_r3b3.generate_until([g_r3], disable_tqdm=True)
        g_2 = lm_r3b3.generate_until([g_r3, g_r3], disable_tqdm=True)
        ll_1 = lm_r3b3.loglikelihood([q_r3], disable_tqdm=True)
        ll_2 = lm_r3b3.loglikelihood([q_r3, q_r3], disable_tqdm=True)
        assert g_1 == ["B"] and g_2 == ["B", "B"] and ll_1[0][1] is False and ll_2[0][1] is False and ll_2[1][1] is False, (
            f"R3-B3 semantic batching reversal: g1={g_1}, g2={g_2}, ll1={ll_1}, ll2={ll_2}"
        )

        # R3-B3b: FP64 terminal readout multiplication & scatter-add selects exact FP64 winner A (65)!
        seed_all(2026)
        m_term = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, enable_semantic_head=False,
        ).eval()
        with torch.no_grad():
            m_term.head.weight.zero_()
            m_term.head.weight[66, 1] = -0.2156924158334732
        lm_term = ChordV67LM(model_instance=m_term, tokenizer="byte", batch_size=2, device="cpu")
        tok_term = lm_term._canonical_singleton_greedy_token(list(b"abAabAab"))
        assert tok_term == 65, f"R3-B3 FP64 terminal bonus expected 65 ('A'), got {tok_term}"

        # R3-B4: Reject fractional/bool constructor max_gen_toks AND np.longdouble non-integer!
        for bad_mg in (1.8, True, False):
            try:
                ChordV67LM(model_instance=lm.model, tokenizer="byte", max_gen_toks=bad_mg, device="cpu")
                raise AssertionError(f"R3-B4: constructor accepted max_gen_toks={bad_mg!r}")
            except ValueError:
                pass
        ld_frac = np.nextafter(np.longdouble(1), np.longdouble(2))
        if ld_frac != np.longdouble(1):
            try:
                _require_strict_int(ld_frac, "num_beams")
                raise AssertionError("R3-B4: _require_strict_int accepted fractional np.longdouble!")
            except ValueError:
                pass

        # 12. Regression tests for Round 4 Astra blockers R4-B1..R4-B5 & Advisory C!
        # R4-B1: Exact batch-size-invariant loglikelihoods & official lm_eval.simple_evaluate MC accuracy on m_r3b3!
        import datasets as hf_datasets
        from lm_eval.api.task import ConfigurableTask

        mc_r4_task = ConfigurableTask(
            config={
                "task": "chord_r4b1_mc",
                "custom_dataset": lambda **kw: {
                    "validation": hf_datasets.Dataset.from_list([{"prompt": "a", "choices": ["A", "B"], "gold": 1}])
                },
                "output_type": "multiple_choice",
                "validation_split": "validation",
                "target_delimiter": "",
                "doc_to_text": "{{prompt}}",
                "doc_to_target": "{{gold}}",
                "doc_to_choice": "{{choices}}",
                "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
                "metadata": {"version": 1.0},
            }
        )
        r4b1_lls: list[list[tuple[float, bool]]] = []
        r4b1_accs: list[float] = []
        for bs_r4 in (1, 2, 4):
            lm_b = ChordV67LM(model_instance=m_r3b3, tokenizer="byte", batch_size=bs_r4, device="cpu")
            reqs_ab = [
                Instance(request_type="loglikelihood", doc={}, arguments=("a", c), idx=i)
                for i, c in enumerate(("A", "B"))
            ]
            r4b1_lls.append(lm_b.loglikelihood(reqs_ab, disable_tqdm=True))
            ev_b = lm_eval.simple_evaluate(
                model=lm_b,
                tasks=[mc_r4_task],
                num_fewshot=0,
                bootstrap_iters=0,
                random_seed=2026,
                numpy_random_seed=2026,
                torch_random_seed=2026,
            )
            r4b1_accs.append(float(ev_b["results"]["chord_r4b1_mc"]["acc,none"]))
        assert r4b1_lls[0] == r4b1_lls[1] == r4b1_lls[2], f"R4-B1 batch-dependent LLs: {r4b1_lls}"
        assert r4b1_lls[0][1][0] > r4b1_lls[0][0][0], f"R4-B1 expected LL(B) > LL(A), got {r4b1_lls[0]}"
        assert r4b1_accs == [1.0, 1.0, 1.0], f"R4-B1 official MC acc reversed across bs: {r4b1_accs}"

        # R4-B2: Reject live per-block behavioral drift (mixer.window, delta_lag_keys, vision use_tile_mean)!
        m_wdrift = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_wdrift.blocks[1].mixer.window = 4
        try:
            ChordV67LM(model_instance=m_wdrift, tokenizer="byte", device="cpu")
            raise AssertionError("R4-B2: accepted heterogeneous mixer.window [16, 4]!")
        except ValueError:
            pass
        m_ldrift = v67.ChordV67(
            vocab=258, dim=64, depth=2, n_heads=2, max_len=32, window=16, chunk_size=16,
            enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_ldrift.blocks[1].mixer.delta_lag_keys = not bool(m_ldrift.delta_lag_keys)
        try:
            extract_canonical_model_cfg(m_ldrift)
            raise AssertionError("R4-B2: accepted block 1 delta_lag_keys drift!")
        except ValueError:
            pass
        m_vdrift = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=True,
            vis_dim=64, vis_depth=2, vis_heads=2, n_summary_tokens=4, use_tile_mean=False,
            use_cuda_scan=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_vdrift.vision_stem.blocks[1].use_tile_mean = True
        try:
            extract_canonical_model_cfg(m_vdrift)
            raise AssertionError("R4-B2: accepted vision block use_tile_mean drift!")
        except ValueError:
            pass

        # R4-B3: Reject added Clos-3 wq.bias, fusion_in.proj.bias, biased fine_pos_proj,
        # _BiasedClosMonarchLinear wrapping nn.Linear, AND fractional wq.factors = 3.5!
        def _mk_r4b3(proj_mode: str = "clos3") -> v67.ChordV67:
            return v67.ChordV67(
                vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=False,
                semantic_k_reads=2, semantic_d_mem=32, semantic_proj_mode=proj_mode,
            ).eval()

        m_b1 = _mk_r4b3("clos3")
        m_b1.semantic_head.wq.bias = nn.Parameter(torch.ones(64))
        m_b2 = _mk_r4b3("clos3")
        m_b2.semantic_head.fusion_in.proj.bias = nn.Parameter(torch.ones(64))
        m_b3 = _mk_r4b3("clos3")
        m_b3.semantic_head.fine_pos_proj = nn.Linear(2, 64, bias=True)
        m_b4_wrap = _mk_r4b3("clos3")
        m_b4_wrap.semantic_head.fusion_in.proj = nn.Linear(128, 64, bias=True)
        m_b5 = _mk_r4b3("clos3")
        m_b5.semantic_head.wq.factors = 3.5
        for tag_b3, bad_m3 in (
            ("wq.bias", m_b1),
            ("fusion_in.proj.bias", m_b2),
            ("biased fine_pos_proj", m_b3),
            ("BiasedClos wrapping Linear", m_b4_wrap),
            ("wq.factors=3.5", m_b5),
        ):
            try:
                inspect_model_semantic_proj_mode(bad_m3)
                raise AssertionError(f"R4-B3: accepted malformed semantic head ({tag_b3})!")
            except ValueError:
                pass

        # R4-B4: Enforce checkpoint format, arch, & tokenizer_spec (refuse unknown format/arch or silent byte fallback)!
        for tag_b4, mut_fn in (
            ("missing_format", lambda d: d.pop("format", None)),
            ("unknown_format", lambda d: d.__setitem__("format", "chord_v67_lm_ckpt_v99")),
            ("missing_arch", lambda d: d.pop("arch", None)),
            ("wrong_arch", lambda d: d.__setitem__("arch", "ChordV66")),
            ("missing_tokenizer_spec", lambda d: d.pop("tokenizer_spec", None)),
        ):
            bad_p = Path(td) / f"r4b4_{tag_b4}.pt"
            obj_b4 = dict(obj_inj)
            mut_fn(obj_b4)
            torch.save(obj_b4, bad_p)
            try:
                ChordV67LM(checkpoint=str(bad_p), device="cpu")
                raise AssertionError(f"R4-B4: accepted invalid checkpoint ({tag_b4})!")
            except ValueError:
                pass
        # Explicit tokenizer override allowed when tokenizer_spec is absent
        lm_tok_ov = ChordV67LM(checkpoint=str(Path(td) / "r4b4_missing_tokenizer_spec.pt"), tokenizer="byte", device="cpu")
        assert lm_tok_ov.tokenizer.vocab_size == 258

        # R4-B5: Reject precision-rounding decimal strings in create_from_arg_string BEFORE float() narrowing!
        for bad_arg_s in (
            "max_gen_toks=0.99999999999999999",
            "max_gen_toks=1.9999999999999999999",
            "batch_size=0.99999999999999999",
            "max_batch_size=0.99999999999999999",
        ):
            try:
                ChordV67LM.create_from_arg_string(bad_arg_s, {"model_instance": m_r3b3, "device": "cpu"})
                raise AssertionError(f"R4-B5: create_from_arg_string accepted fractional {bad_arg_s!r}!")
            except ValueError:
                pass

        # Adv C: Disabled-semantic-head checkpoint load -> re-export -> reload round-trips cleanly!
        nosem_p1 = Path(td) / "nosem_1.pt"
        nosem_p2 = Path(td) / "nosem_2.pt"
        save_chord_v67_checkpoint(nosem_p1, m_term, tokenizer_spec="byte")
        lm_ns1 = ChordV67LM(checkpoint=str(nosem_p1), device="cpu")
        assert lm_ns1._semantic_proj_mode == "none" and lm_ns1.model_cfg["semantic_proj_mode"] == "dense"
        save_chord_v67_checkpoint(nosem_p2, lm_ns1.model, lm_ns1.model_cfg, tokenizer_spec="byte")
        lm_ns2 = ChordV67LM(checkpoint=str(nosem_p2), device="cpu")
        assert lm_ns2._semantic_proj_mode == "none" and lm_ns2.model_cfg == lm_ns1.model_cfg

        # 13. Regression tests for Round 5 Astra blockers R5-B1, R5-B2, R5-B3!
        # R5-B1: Reject non-persistent numerical defaults drift (delta_norm.eps MC reversal repro, norm1.eps, RoPE, vision scan bands)
        # on BOTH model_instance injection AND checkpoint export, while verifying canonical round-trip preserves official MC accuracy!
        seed_all(2026)
        m_dn = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        # First confirm canonical unmodified model preserves exact official MC accuracy on ("vwuyal", ["~", "h"]) across export/reload
        dn_ckpt = Path(td) / "dn_clean.pt"
        lm_dn_ok = ChordV67LM(model_instance=m_dn, tokenizer="byte", device="cpu")
        save_chord_v67_checkpoint(dn_ckpt, m_dn, lm_dn_ok.model_cfg, tokenizer_spec="byte")
        lm_dn_re = ChordV67LM(checkpoint=str(dn_ckpt), device="cpu")
        mc_r5_task = ConfigurableTask(
            config={
                "task": "chord_r5b1_mc",
                "custom_dataset": lambda **kw: {
                    "validation": hf_datasets.Dataset.from_list([{"prompt": "vwuyal", "choices": ["~", "h"], "gold": 0}])
                },
                "output_type": "multiple_choice",
                "validation_split": "validation",
                "target_delimiter": "",
                "doc_to_text": "{{prompt}}",
                "doc_to_target": "{{gold}}",
                "doc_to_choice": "{{choices}}",
                "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
                "metadata": {"version": 1.0},
            }
        )
        ev_orig = lm_eval.simple_evaluate(
            model=lm_dn_ok, tasks=[mc_r5_task], num_fewshot=0, bootstrap_iters=0,
            random_seed=2026, numpy_random_seed=2026, torch_random_seed=2026,
        )["results"]["chord_r5b1_mc"]["acc,none"]
        ev_re = lm_eval.simple_evaluate(
            model=lm_dn_re, tasks=[mc_r5_task], num_fewshot=0, bootstrap_iters=0,
            random_seed=2026, numpy_random_seed=2026, torch_random_seed=2026,
        )["results"]["chord_r5b1_mc"]["acc,none"]
        assert ev_orig == ev_re, f"R5-B1 canonical round-trip MC drift: {ev_orig} vs {ev_re}"
        # Now mutate delta_norm.eps = 1e-3 (Astra MC reversal trigger) -> rejected on BOTH injection AND export!
        m_dn.blocks[0].mixer.delta_norm.eps = 1e-3
        try:
            save_chord_v67_checkpoint(Path(td) / "dn_bad.pt", m_dn, tokenizer_spec="byte")
            raise AssertionError("R5-B1: save_chord_v67_checkpoint accepted delta_norm.eps=1e-3 drift!")
        except ValueError:
            pass
        m_n1 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_n1.blocks[0].norm1.eps = 1e-3
        m_rp = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_rp.blocks[0].mixer.cos.mul_(0.5)
        m_vs_b = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, enable_vision=True,
            vis_dim=64, vis_depth=2, vis_heads=2, n_summary_tokens=4, use_cuda_scan=False,
            semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_vs_b.vision_stem.blocks[1].axial_scan = vis67.NormalizedBiExpScan2D(64, bands=(0.0,), use_cuda_ext=False)
        for tag_r51, bad_m51 in (
            ("delta_norm.eps", m_dn),
            ("norm1.eps", m_n1),
            ("RoPE_cos", m_rp),
            ("vision_scan_bands", m_vs_b),
        ):
            try:
                ChordV67LM(model_instance=bad_m51, tokenizer="byte", device="cpu")
                raise AssertionError(f"R5-B1: accepted numerical/non-persistent drift ({tag_r51})!")
            except ValueError:
                pass

        # R5-B2: Reject registered parameter/module aliases, replaced backbone projections, broadcastable v0_logit,
        # AND fractional outer _BiasedClosMonarchLinear.in_features!
        m_al_c = _mk_r4b3("clos3")
        m_al_c.semantic_head.wq.extra = m_al_c.semantic_head.wq.b1
        m_al_d = _mk_r4b3("dense")
        m_al_d.semantic_head.wq.extra = m_al_d.semantic_head.wq.weight
        m_al_m = _mk_r4b3("clos3")
        m_al_m.semantic_head.extra = m_al_m.semantic_head.wq
        m_bb_q = _mk_r4b3("dense")
        m_bb_q.blocks[0].mixer.wqkv = nn.Linear(64, 192, bias=False)
        m_bb_f = _mk_r4b3("dense")
        m_bb_f.blocks[0].ffn.down = nn.Linear(192, 64, bias=False)
        m_v0_b = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, value_residual=True,
            enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_v0_b.blocks[0].mixer.v0_logit = nn.Parameter(torch.zeros(1))
        m_out_f = _mk_r4b3("clos3")
        m_out_f.semantic_head.fusion_in.in_features = 128.0
        for tag_r52, bad_m52 in (
            ("clos3_alias", m_al_c),
            ("dense_alias", m_al_d),
            ("submod_alias", m_al_m),
            ("backbone_wqkv", m_bb_q),
            ("backbone_ffn_down", m_bb_f),
            ("v0_logit_1", m_v0_b),
            ("outer_in_features_float", m_out_f),
        ):
            try:
                ChordV67LM(model_instance=bad_m52, tokenizer="byte", device="cpu")
                raise AssertionError(f"R5-B2: accepted malformed/aliased model ({tag_r52})!")
            except ValueError:
                pass

        # R5-B3: Official --lm-eval-cli prevalidation rejects fractional decimals in BOTH key-val & JSON forms
        # AND losslessly normalizes exact integer decimals like 9007199254740993.0 -> 9007199254740993!
        for cli_bad_args in (
            ["--model", "chord_v67", "--model_args", f"checkpoint={ckpt_p},max_gen_toks=0.99999999999999999"],
            ["--model", "chord_v67", "-a", f"checkpoint={ckpt_p}", "max_length=7." + "9" * 200],
            ["--model", "chord_v67", "--model_args", json.dumps({"checkpoint": str(ckpt_p), "max_gen_toks": 0.5})],
            ["--model", "chord_v67", "--model_args", '{"checkpoint":"' + str(ckpt_p) + '","max_gen_toks":0.99999999999999999}'],
        ):
            try:
                _prevalidate_and_normalize_lm_eval_cli_argv(cli_bad_args)
                raise AssertionError(f"R5-B3: CLI prevalidator accepted {cli_bad_args!r}")
            except ValueError:
                pass
        norm_kv = _prevalidate_and_normalize_lm_eval_cli_argv(
            ["--model", "chord_v67", "--model_args", "max_gen_toks=9007199254740993.0"]
        )
        assert norm_kv[-1] == "max_gen_toks=9007199254740993", f"R5-B3 KV precision loss: {norm_kv}"
        norm_js = _prevalidate_and_normalize_lm_eval_cli_argv(
            ["--model", "chord_v67", "--model_args", '{"max_gen_toks":9007199254740993.0}']
        )
        assert json.loads(norm_js[-1])["max_gen_toks"] == 9007199254740993, f"R5-B3 JSON precision loss: {norm_js}"
        # Fresh-subprocess CLI rejection of precision-rounding fractional --model_args!
        proc_bad_cli = subprocess.run(
            [
                sys.executable, "-B", "-Werror", str(Path(__file__).resolve()),
                "--lm-eval-cli",
                "--model", "chord_v67",
                "--model_args", f"checkpoint={ckpt_p},max_gen_toks=0.99999999999999999",
                "--device", "cpu",
                "--include_path", str(cli_dir),
                "--tasks", "chord_cli_smoke",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc_bad_cli.returncode != 0, (
            f"R5-B3: fresh-subprocess --lm-eval-cli accepted fractional max_gen_toks!\nSTDOUT:\n{proc_bad_cli.stdout}"
        )

        # 14. Regression tests for Round 6 Astra blockers R6-B1, R6-B2, R6-B3 + fork_rng advisory!
        # R6-B1: Reject FP64 parameter dtype drift (terminal_readout.gamma exact gen counterexample & head.weight)
        # on model_instance injection, checkpoint export, AND checkpoint load!
        seed_all(2026)
        m_f64_g = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_f64_g.terminal_readout.gamma = nn.Parameter(
            torch.tensor([0.523808271111322], dtype=torch.float64), requires_grad=True
        )
        m_f64_h = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_f64_h.head.weight = nn.Parameter(m_f64_h.head.weight.detach().double(), requires_grad=True)
        for tag_61, bad_m61 in (("gamma_fp64", m_f64_g), ("head_fp64", m_f64_h)):
            try:
                ChordV67LM(model_instance=bad_m61, tokenizer="byte", device="cpu")
                raise AssertionError(f"R6-B1: ChordV67LM accepted non-canonical parameter dtype ({tag_61})!")
            except ValueError:
                pass
            try:
                save_chord_v67_checkpoint(Path(td) / f"r6b1_{tag_61}.pt", bad_m61, tokenizer_spec="byte")
                raise AssertionError(f"R6-B1: save_chord_v67_checkpoint accepted non-canonical dtype ({tag_61})!")
            except ValueError:
                pass
        # Altered-dtype checkpoint (FP64 terminal_readout.gamma in state_dict) must fail closed on load!
        obj_61 = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        obj_61["state_dict"] = dict(obj_61["state_dict"])
        obj_61["state_dict"]["terminal_readout.gamma"] = obj_61["state_dict"]["terminal_readout.gamma"].double()
        bad_61_p = Path(td) / "r6b1_ckpt_fp64.pt"
        torch.save(obj_61, bad_61_p)
        try:
            ChordV67LM(checkpoint=str(bad_61_p), device="cpu")
            raise AssertionError("R6-B1: load_chord_v67_checkpoint accepted FP64 state_dict tensor!")
        except ValueError:
            pass

        # R6-B2: Reject cross-branch parameter aliases (vision_stem <-> backbone) BEFORE .to() so caller params stay unmutated!
        seed_all(2026)
        m_xb1 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=True, vis_dim=64, vis_depth=1, vis_heads=2,
            n_summary_tokens=4, use_cuda_scan=False, semantic_k_reads=2, semantic_d_mem=32,
        )
        # Verify canonical vision extraction does NOT advance global CPU RNG state (fork_rng advisory!)
        rng_before = torch.random.get_rng_state()
        _ = extract_canonical_model_cfg(m_xb1)
        rng_after = torch.random.get_rng_state()
        assert torch.equal(rng_before, rng_after), "fork_rng advisory: extract_canonical_model_cfg mutated global CPU RNG state!"
        # Cross-branch rail_norm.weight = norm_f.weight (must reject AND leave norm_f.weight untouched at 1.0!)
        nf_before = m_xb1.norm_f.weight.detach().clone()
        m_xb1.vision_stem.rail_norm.weight = m_xb1.norm_f.weight
        try:
            ChordV67LM(model_instance=m_xb1, tokenizer="byte", device="cpu")
            raise AssertionError("R6-B2: ChordV67LM accepted cross-branch rail_norm.weight = norm_f.weight!")
        except ValueError:
            pass
        assert torch.equal(m_xb1.norm_f.weight.detach(), nf_before), (
            "R6-B2: rejected model_instance injection mutated caller norm_f.weight via vision_stem._apply!"
        )
        assert m_xb1.training, "R6-B2: rejected model_instance injection mutated caller .training flag!"
        try:
            save_chord_v67_checkpoint(Path(td) / "r6b2_xb1.pt", m_xb1, tokenizer_spec="byte")
            raise AssertionError("R6-B2: save_chord_v67_checkpoint accepted cross-branch rail_norm alias!")
        except ValueError:
            pass
        # Second cross-branch alias: vision_stem.norm_out.weight = blocks[0].norm1.weight
        m_xb2 = v67.ChordV67(
            vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
            tie_embeddings=False, enable_vision=True, vis_dim=64, vis_depth=1, vis_heads=2,
            n_summary_tokens=4, use_cuda_scan=False, semantic_k_reads=2, semantic_d_mem=32,
        ).eval()
        m_xb2.vision_stem.norm_out.weight = m_xb2.blocks[0].norm1.weight
        try:
            ChordV67LM(model_instance=m_xb2, tokenizer="byte", device="cpu")
            raise AssertionError("R6-B2: ChordV67LM accepted cross-branch norm_out.weight = blocks[0].norm1.weight!")
        except ValueError:
            pass

        # R6-B3: Prevalidate attached short flags (-a..., -b..., -M..., -sa...), unambiguous long abbreviations
        # (--model_arg, --gen_kw, --batch, --max_batch), AND --gen_kwargs (KV & JSON)!
        for cli_bad_63 in (
            ["-Mchord_v67", f"-acheckpoint={ckpt_p},max_gen_toks=0.99999999999999999"],
            ["-Mchord_v67", f"-a=checkpoint={ckpt_p},max_gen_toks=0.99999999999999999"],
            ["-Mchord_v67", '-a{"checkpoint":"' + str(ckpt_p) + '","max_gen_toks":0.99999999999999999}'],
            ["-Mchord_v67", f"-sacheckpoint={ckpt_p},max_gen_toks=0.99999999999999999"],
            ["--model", "chord_v67", "--model_arg", f"checkpoint={ckpt_p},max_gen_toks=1.9999999999999999999"],
            ["--model", "chord_v67", "--model_a=" + f"checkpoint={ckpt_p},max_gen_toks=1.9999999999999999999"],
            ["-Mchord_v67", "-b0.99999999999999999"],
            ["-Mchord_v67", "--batch=0.99999999999999999"],
            ["-Mchord_v67", "--max_batch", "1.9999999999999999999"],
            ["-Mchord_v67", "--gen_kwargs", "max_gen_toks=1.9999999999999999999"],
            ["-Mchord_v67", "--gen_kw", '{"max_new_tokens": 0.99999999999999999}'],
            ["-Mchord_v67", "--gen=max_tokens=0.99999999999999999"],
        ):
            try:
                _prevalidate_and_normalize_lm_eval_cli_argv(cli_bad_63)
                raise AssertionError(f"R6-B3: CLI prevalidator accepted {cli_bad_63!r}")
            except ValueError:
                pass
        # Exact lossless integer preservation through attached -a and --gen_kw
        norm_att = _prevalidate_and_normalize_lm_eval_cli_argv(
            ["-Mchord_v67", "-amax_gen_toks=9007199254740993.0", "--gen_kw", '{"max_gen_toks": 9007199254740993.0, "temperature": 0.0}']
        )
        assert "--model_args=max_gen_toks=9007199254740993" in norm_att, f"R6-B3 attached -a precision loss: {norm_att}"
        assert json.loads(norm_att[-1])["max_gen_toks"] == 9007199254740993, f"R6-B3 --gen_kw precision loss: {norm_att}"
        # Fresh-subprocess CLI rejections for attached -a, abbreviated --model_arg, and --gen_kwargs!
        for tag_63, extra_cli in (
            ("attached_-a", ["-Mchord_v67", f"-acheckpoint={ckpt_p},max_gen_toks=0.99999999999999999"]),
            ("abbrev_--model_arg", ["--model", "chord_v67", "--model_arg", f"checkpoint={ckpt_p},max_gen_toks=1.9999999999999999999"]),
            ("--gen_kwargs_frac", ["--model", "chord_v67", "--model_args", f"checkpoint={ckpt_p}", "--gen_kwargs", "max_gen_toks=1.9999999999999999999"]),
        ):
            p63 = subprocess.run(
                [
                    sys.executable, "-B", "-Werror", str(Path(__file__).resolve()),
                    "--lm-eval-cli",
                    *extra_cli,
                    "--device", "cpu",
                    "--include_path", str(cli_dir),
                    "--tasks", "chord_cli_smoke",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert p63.returncode != 0, f"R6-B3 fresh-subprocess accepted {tag_63}!\nSTDOUT:\n{p63.stdout}"

        # 15. Regression tests for Round 7 Astra blockers R7-B1, R7-B2, R7-B3!
        # R7-B1: Reject shared-storage distinct nn.Parameter wrappers, offset overlapping views, AND mixed
        # parameter-buffer aliases across branches (and confirm canonical tied/untied models still pass)!
        def _mk_r7_vis():
            seed_all(2026)
            return v67.ChordV67(
                vocab=258, dim=64, depth=1, n_heads=2, max_len=32, window=16, chunk_size=16,
                tie_embeddings=False, enable_vision=True, vis_dim=64, vis_depth=2, vis_heads=2,
                n_summary_tokens=4, use_cuda_scan=False, semantic_k_reads=2, semantic_d_mem=32,
            )

        m_r7_shared = _mk_r7_vis().eval()
        m_r7_shared.vision_stem.rail_norm.weight = nn.Parameter(m_r7_shared.norm_f.weight.detach())
        assert m_r7_shared.vision_stem.rail_norm.weight is not m_r7_shared.norm_f.weight
        m_r7_off = _mk_r7_vis().eval()
        shared_buf = torch.ones(96, dtype=torch.float32)
        m_r7_off.norm_f.weight = nn.Parameter(shared_buf[:64])
        m_r7_off.vision_stem.rail_norm.weight = nn.Parameter(shared_buf[32:96])
        m_r7_pbuf = _mk_r7_vis().eval()
        scan0 = m_r7_pbuf.vision_stem.blocks[0].axial_scan
        with torch.no_grad():
            m_r7_pbuf.norm_f.weight.copy_(scan0.rhos_x)
        scan0.register_buffer("rhos_x", m_r7_pbuf.norm_f.weight, persistent=False)
        for tag_71, bad_m71 in (
            ("shared_storage_param", m_r7_shared),
            ("offset_view_overlap", m_r7_off),
            ("mixed_param_buffer_alias", m_r7_pbuf),
        ):
            try:
                save_chord_v67_checkpoint(Path(td) / f"r7b1_{tag_71}.pt", bad_m71, tokenizer_spec="byte")
                raise AssertionError(f"R7-B1: save_chord_v67_checkpoint accepted {tag_71}!")
            except ValueError:
                pass
            try:
                ChordV67LM(model_instance=bad_m71, tokenizer="byte", device="cpu")
                raise AssertionError(f"R7-B1: ChordV67LM accepted {tag_71}!")
            except ValueError:
                pass

        # R7-B2: Late constructor rejections (max_length > model.max_len, bad tokenizer vocab) MUST NOT mutate
        # caller-owned parameter values OR any submodule's `.training` state!
        m_r7_late = _mk_r7_vis().train()
        with torch.no_grad():
            m_r7_late.vision_stem.rail_norm.weight.fill_(0.1)
        param_snap = {k: p.detach().clone() for k, p in m_r7_late.named_parameters()}
        train_snap = {k: mod.training for k, mod in m_r7_late.named_modules()}
        try:
            ChordV67LM(model_instance=m_r7_late, tokenizer="byte", device="cpu", max_length=33)
            raise AssertionError("R7-B2: ChordV67LM accepted max_length=33 > model.max_len=32!")
        except ValueError:
            pass
        for k, prev_t in param_snap.items():
            cur_t = dict(m_r7_late.named_parameters())[k].detach()
            assert torch.equal(cur_t, prev_t), f"R7-B2: late rejection mutated caller param {k}!"
        for k, prev_tr in train_snap.items():
            cur_tr = dict(m_r7_late.named_modules())[k].training
            assert cur_tr == prev_tr, f"R7-B2: late rejection mutated caller training state on {k}!"

        # R7-B3: All 3 YAML --config precision counterexamples rejected in fresh subprocesses!
        yaml_a = Path(td) / "r7b3_a.yaml"
        yaml_a.write_text(
            "model: hf\n"
            "model_args:\n"
            f"  checkpoint: {ckpt_p}\n"
            "  max_gen_toks: 0.99999999999999999\n"
            "gen_kwargs:\n"
            "  max_gen_toks: 1.9999999999999999999\n",
            encoding="utf-8",
        )
        yaml_b = Path(td) / "r7b3_b.yaml"
        yaml_b.write_text(
            "model: chord_v67\n"
            f'model_args: "checkpoint={ckpt_p},max_gen_toks=9007199254740993.0"\n',
            encoding="utf-8",
        )
        yaml_c = Path(td) / "r7b3_c.yaml"
        yaml_c.write_text(
            "model: chord_v67\n"
            "model_args:\n"
            f"  checkpoint: {ckpt_p}\n"
            "  max_gen_toks: 0.99999999999999999\n"
            "metadata:\n"
            "  duration: 1:00.0\n",
            encoding="utf-8",
        )
        for tag_73, cli_73 in (
            ("yaml_cli_model_override", ["-Mchord_v67", f"-C{yaml_a}"]),
            ("yaml_string_lossy_float", [f"-C{yaml_b}"]),
            ("yaml_sexagesimal_metadata", [f"-C{yaml_c}"]),
        ):
            p73 = subprocess.run(
                [
                    sys.executable, "-B", "-Werror", str(Path(__file__).resolve()),
                    "--lm-eval-cli",
                    *cli_73,
                    "--device", "cpu",
                    "--include_path", str(cli_dir),
                    "--tasks", "chord_cli_smoke",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert p73.returncode != 0, f"R7-B3 fresh-subprocess accepted {tag_73}!\nSTDOUT:\n{p73.stdout}"

        # 16. Regression tests for Round 8 Astra blockers R8-B1, R8-B2, R8-B3!
        yaml_81a = Path(td) / "r8b1_quote.yaml"
        yaml_81a.write_text(
            "model: chord_v67\n"
            f'model_args: "checkpoint={ckpt_p}"\n'
            'gen_kwargs: "until=don\'t,max_gen_toks=1.9999999999999999999"\n',
            encoding="utf-8",
        )
        yaml_81b = Path(td) / "r8b1_bracket.yaml"
        yaml_81b.write_text(
            "model: chord_v67\n"
            f'model_args: "checkpoint={ckpt_p}"\n'
            'gen_kwargs: "until=[END,max_gen_toks=1.9999999999999999999"\n',
            encoding="utf-8",
        )
        yaml_82 = Path(td) / "r8b2_empty_model.yaml"
        yaml_82.write_text(
            "model: chord_v67\n"
            "model_args:\n"
            f"  checkpoint: {ckpt_p}\n"
            "  max_gen_toks: 0.99999999999999999\n",
            encoding="utf-8",
        )
        yaml_83 = Path(td) / "r8b3_sexagesimal_round.yaml"
        yaml_83.write_text(
            "model: chord_v67\n"
            "model_args:\n"
            f"  checkpoint: {ckpt_p}\n"
            "  max_gen_toks: 9007199254740993:04.0\n",
            encoding="utf-8",
        )
        for tag_8, cli_8 in (
            ("r8b1_yaml_unbalanced_quote", [f"-C{yaml_81a}"]),
            ("r8b1_yaml_unbalanced_bracket", [f"-C{yaml_81b}"]),
            ("r8b2_empty_model_eq", ["--model=", f"-C{yaml_82}"]),
            ("r8b2_empty_model_arg", ["--model", "", f"-C{yaml_82}"]),
            ("r8b3_sexagesimal_intermediate_round", [f"-C{yaml_83}"]),
        ):
            p8 = subprocess.run(
                [
                    sys.executable, "-B", "-Werror", str(Path(__file__).resolve()),
                    "--lm-eval-cli",
                    *cli_8,
                    "--device", "cpu",
                    "--include_path", str(cli_dir),
                    "--tasks", "chord_cli_smoke",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert p8.returncode != 0, f"R8 fresh-subprocess accepted {tag_8}!\nSTDOUT:\n{p8.stdout}"

    gc.collect()
    print(
        f"[PASS] eval_lm_harness_v67 --self-test PASSED "
        f"(lm-eval={get_lm_eval_version()}, 3 primitives exact PyTorch parity, B1-B6+B8+B10+R2-B2..B6+R3-B1..B4+R4-B1..B5+R5-B1..B3+R6-B1..B3+R7-B1..B3+R8-B1..B3 regressions, "
        f"fresh-subprocess --lm-eval-cli, real simple_evaluate MC+PPL+GEN, 4 scale presets verified!)",
        flush=True,
    )
    return {"presets": preset_table, "selftest_results": report["results"]}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_exact_cli_int_token(
    key: str,
    raw_v: str,
    *,
    allow_auto: bool = False,
    allow_none: bool = False,
    reject_lossy_float_repr: bool = False,
) -> tuple[bool, Any]:
    """Validate raw CLI integer value using arbitrary-precision Decimal BEFORE upstream float narrowing (R5-B3 / R7-B3).

    Returns `(is_int_override, normalized_val)` where exact decimal integers (e.g. `9007199254740993.0`)
    are normalized to exact Python `int` (`9007199254740993`) so upstream CLI float parsing NEVER rounds them.
    When `reject_lossy_float_repr=True` (used for YAML `--config` strings re-read by upstream), rejects
    non-integer textual forms whose float parsing would lose integer precision (e.g. `9007199254740993.0`).
    """
    v_s = str(raw_v).strip()
    is_quoted = len(v_s) >= 2 and v_s[0] == v_s[-1] and v_s[0] in ("'", '"')
    val_txt = v_s[1:-1].strip() if is_quoted else v_s
    low = val_txt.lower()
    if allow_auto and low == "auto":
        return False, "auto"
    if allow_none and low in ("", "none", "null"):
        return False, None
    if is_quoted:
        return True, _require_strict_int(val_txt, key)
    if low in ("true", "false"):
        raise ValueError(f"CLI option {key!r} requires a strict integer, got bool string {raw_v!r}")
    if not val_txt:
        raise ValueError(f"CLI option {key!r} requires a strict integer, got empty value")
    if (val_txt[0] in "+-" and val_txt[1:].isdigit()) or val_txt.isdigit():
        return True, int(val_txt)
    if len(val_txt) > 512:
        raise ValueError(f"CLI option {key!r} textual value too long for integer parsing: {raw_v!r}")
    with localcontext() as ctx:
        ctx.prec = max(64, len(val_txt) + 32)
        try:
            dec = Decimal(val_txt)
        except InvalidOperation as exc:
            raise ValueError(f"CLI option {key!r} requires a strict integer, got {raw_v!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"CLI option {key!r} requires a finite exact integer, got {raw_v!r}")
        if dec != dec.to_integral_value():
            raise ValueError(f"CLI option {key!r} requires an exact integer, got fractional value {raw_v!r}")
        if abs(dec) > Decimal(10) ** 30:
            raise ValueError(f"CLI option {key!r} integer magnitude out of bounds: {raw_v!r}")
        iv = int(dec)
        if reject_lossy_float_repr:
            fv = float(val_txt)
            if not math.isfinite(fv) or fv != iv or int(fv) != iv:
                raise ValueError(
                    f"CLI/YAML option {key!r} floating representation {raw_v!r} loses integer precision under upstream float parsing"
                )
        return True, iv


_STRICT_INT_GEN_KWARGS_KEYS = frozenset(
    {
        "max_gen_toks",
        "max_new_tokens",
        "max_tokens",
        "max_completion_tokens",
        "num_beams",
        "num_return_sequences",
        "eos_token_id",
    }
)
_LM_EVAL_RUN_CLI_SCHEMA_CACHE: tuple[dict[str, tuple[str, Any]], dict[str, tuple[str, Any]]] | None = None


def _get_lm_eval_run_cli_schema() -> tuple[dict[str, tuple[str, Any]], dict[str, tuple[str, Any]]]:
    """Introspect upstream `lm_eval._cli.HarnessCLI` `run` subparser option tables once (R6-B3)."""
    global _LM_EVAL_RUN_CLI_SCHEMA_CACHE
    if _LM_EVAL_RUN_CLI_SCHEMA_CACHE is not None:
        return _LM_EVAL_RUN_CLI_SCHEMA_CACHE
    from lm_eval._cli import HarnessCLI

    run_parser = HarnessCLI()._subparsers.choices["run"]
    long_opts: dict[str, tuple[str, Any]] = {}
    short_opts: dict[str, tuple[str, Any]] = {}
    for act in run_parser._actions:
        for opt in act.option_strings:
            if opt.startswith("--"):
                long_opts[opt] = (act.dest, act.nargs)
            elif opt.startswith("-") and len(opt) == 2:
                short_opts[opt[1]] = (act.dest, act.nargs)
    _LM_EVAL_RUN_CLI_SCHEMA_CACHE = (long_opts, short_opts)
    return _LM_EVAL_RUN_CLI_SCHEMA_CACHE


def _resolve_long_cli_option(flag: str, long_opts: dict[str, tuple[str, Any]]) -> str | None:
    """Resolve an exact or unambiguous argparse prefix long option (matching Python `argparse` rules, R6-B3)."""
    if flag in long_opts:
        return flag
    if not flag.startswith("--") or len(flag) < 3:
        return None
    matches = [opt for opt in long_opts if opt.startswith(flag)]
    return matches[0] if len(matches) == 1 else None


def _decimals_to_floats(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, list):
        return [_decimals_to_floats(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _decimals_to_floats(v) for k, v in obj.items()}
    return obj


def _normalize_cli_dict_token(
    tok: str,
    *,
    strict_keys: frozenset[str],
    opt_keys: frozenset[str],
    allow_auto_key: str | None,
    ctx_name: str,
    reject_lossy_float_repr: bool = False,
) -> str:
    """Losslessly validate and normalize one raw CLI dict token (JSON or key=val) for `--model_args`/`--gen_kwargs` (R5-B3 / R6-B3 / R7-B3)."""
    from lm_eval._cli.utils import split_top_level

    s = tok.strip()
    if not s:
        return tok

    if s.startswith("{"):
        with localcontext() as ctx:
            ctx.prec = max(64, len(s) + 32)
            try:
                parsed = json.loads(s, parse_float=Decimal)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {ctx_name}: {tok!r}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object in {ctx_name}, got {type(parsed).__name__}")
        norm_obj: dict[str, Any] = {}
        for k, v in parsed.items():
            k_s = str(k).strip()
            if k_s in strict_keys:
                if allow_auto_key is not None and k_s == allow_auto_key and isinstance(v, str) and v.strip().lower() == "auto":
                    norm_obj[k] = "auto"
                elif k_s in opt_keys and v is None:
                    norm_obj[k] = None
                elif isinstance(v, bool):
                    raise ValueError(f"JSON {ctx_name} {k_s!r} requires a strict integer, got bool {v!r}")
                elif isinstance(v, int):
                    norm_obj[k] = int(v)
                elif isinstance(v, Decimal):
                    if not v.is_finite() or v != v.to_integral_value():
                        raise ValueError(f"JSON {ctx_name} {k_s!r} requires an exact integer, got {v!r}")
                    if abs(v) > Decimal(10) ** 30:
                        raise ValueError(f"JSON {ctx_name} {k_s!r} integer magnitude out of bounds: {v!r}")
                    iv = int(v)
                    if reject_lossy_float_repr and (float(v) != iv or int(float(v)) != iv):
                        raise ValueError(
                            f"JSON {ctx_name} {k_s!r} float literal {v} loses integer precision under upstream float parsing"
                        )
                    norm_obj[k] = iv
                elif isinstance(v, str):
                    norm_obj[k] = _require_strict_int(v, k_s)
                else:
                    raise ValueError(f"JSON {ctx_name} {k_s!r} requires a strict integer, got {type(v).__name__}: {v!r}")
            else:
                norm_obj[k] = _decimals_to_floats(v)
        return json.dumps(norm_obj, allow_nan=False)

    # Key=value comma-separated form (upstream `split_top_level`)
    out_parts: list[str] = []
    for item in split_top_level(s):
        if "=" not in item:
            out_parts.append(item)
            continue
        raw_k, raw_v = item.split("=", 1)
        k_clean = raw_k.strip()
        if k_clean not in strict_keys:
            out_parts.append(item)
            continue
        is_int, norm_v = _parse_exact_cli_int_token(
            k_clean,
            raw_v,
            allow_auto=(allow_auto_key is not None and k_clean == allow_auto_key),
            allow_none=(k_clean in opt_keys),
            reject_lossy_float_repr=reject_lossy_float_repr,
        )
        if is_int:
            # Emit pure exact integer text so upstream `handle_cli_value_string` uses `int()` (never lossy `float()`)!
            out_parts.append(f"{raw_k}={int(norm_v)}")
        else:
            out_parts.append(item)
    return ",".join(out_parts)


def _normalize_cli_model_args_token(tok: str) -> str:
    return _normalize_cli_dict_token(
        tok,
        strict_keys=ChordV67LM._STRICT_INT_ARG_KEYS,
        opt_keys=ChordV67LM._OPT_INT_ARG_KEYS,
        allow_auto_key="batch_size",
        ctx_name="--model_args",
    )


def _normalize_cli_gen_kwargs_token(tok: str) -> str:
    return _normalize_cli_dict_token(
        tok,
        strict_keys=_STRICT_INT_GEN_KWARGS_KEYS,
        opt_keys=_STRICT_INT_GEN_KWARGS_KEYS,
        allow_auto_key=None,
        ctx_name="--gen_kwargs",
    )


def _validate_yaml_config_strict_ints(config_path: str, *, cli_model: str | None = None) -> str | None:
    """Losslessly inspect YAML `--config` file (using exact Decimal floats AND exact `yaml.safe_load` parity,
    plus exact upstream `simple_parse_args_string` comma-split tokenization for YAML strings)
    BEFORE upstream `EvaluatorConfig` narrows floats, respecting CLI-over-YAML model precedence (R6-B3 / R7-B3 / R8-B1..B3)."""
    p = Path(config_path)
    if not p.is_file():
        return None
    import yaml

    class _DecimalSafeLoader(yaml.SafeLoader):
        pass

    def _construct_dec_float(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> Decimal:
        raw = loader.construct_scalar(node).replace("_", "").strip()
        low = raw.lower()
        if low in (".inf", "+.inf"):
            return Decimal("Infinity")
        if low == "-.inf":
            return Decimal("-Infinity")
        if low == ".nan":
            return Decimal("NaN")
        with localcontext() as ctx:
            ctx.prec = max(128, len(raw) * 2 + 64)
            if ":" in raw:
                sign = -1 if raw.startswith("-") else 1
                body = raw[1:] if raw[0] in "+-" else raw
                acc = Decimal(0)
                for part in body.split(":"):
                    acc = acc * Decimal(60) + Decimal(part)
                return acc if sign > 0 else -acc
            return Decimal(raw)

    _DecimalSafeLoader.add_constructor("tag:yaml.org,2002:float", _construct_dec_float)
    raw_text = p.read_text(encoding="utf-8")
    norm_cli_model = (cli_model.strip() or None) if cli_model is not None else None
    try:
        data = yaml.load(raw_text, Loader=_DecimalSafeLoader)
        safe_data = yaml.safe_load(raw_text)
    except Exception as exc:
        # Never silently disable validation for effective Chord evaluations!
        if norm_cli_model is None:
            try:
                raw_fallback = yaml.safe_load(raw_text)
                if isinstance(raw_fallback, dict) and raw_fallback.get("model") is not None:
                    fb_model = str(raw_fallback["model"]).strip() or None
                    if fb_model is not None and fb_model != "chord_v67":
                        return fb_model
            except Exception:
                pass
        raise ValueError(f"Failed exact Decimal YAML prevalidation on {p}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(safe_data, dict):
        return None
    yaml_model = (str(data["model"]).strip() or None) if data.get("model") is not None else None
    eff_model = norm_cli_model if norm_cli_model is not None else yaml_model
    if eff_model is not None and eff_model != "chord_v67":
        return yaml_model

    def _check_dict_field(
        val: Any,
        safe_val: Any,
        strict_keys: frozenset[str],
        opt_keys: frozenset[str],
        allow_auto_key: str | None,
        ctx_name: str,
    ) -> None:
        if isinstance(val, str):
            # R8-B1: Match upstream `EvaluatorConfig._parse_dict_args` -> `simple_parse_args_string`
            # (raw comma split, NOT quote/bracket-aware `split_top_level`!) so unbalanced quotes/brackets
            # like `until=don't,max_gen_toks=1.9999999999999999999` or `[END,...` can NEVER hide keys!
            s_raw = val.strip()
            if s_raw:
                for item in [arg for arg in s_raw.split(",") if arg]:
                    if "=" not in item:
                        continue
                    raw_k, raw_v = item.split("=", 1)
                    k_clean = raw_k.strip()
                    if k_clean not in strict_keys:
                        continue
                    _parse_exact_cli_int_token(
                        k_clean,
                        raw_v,
                        allow_auto=(allow_auto_key is not None and k_clean == allow_auto_key),
                        allow_none=(k_clean in opt_keys),
                        reject_lossy_float_repr=True,
                    )
                if s_raw.startswith("{"):
                    _normalize_cli_dict_token(
                        s_raw,
                        strict_keys=strict_keys,
                        opt_keys=opt_keys,
                        allow_auto_key=allow_auto_key,
                        ctx_name=ctx_name,
                        reject_lossy_float_repr=True,
                    )
        elif isinstance(val, dict):
            safe_map = safe_val if isinstance(safe_val, dict) else {}
            for k, v in val.items():
                k_s = str(k).strip()
                if k_s not in strict_keys:
                    continue
                if allow_auto_key is not None and k_s == allow_auto_key and isinstance(v, str) and v.strip().lower() == "auto":
                    continue
                if k_s in opt_keys and v is None:
                    continue
                if isinstance(v, bool):
                    raise ValueError(f"YAML {ctx_name}.{k_s} requires strict integer, got bool {v!r}")
                if isinstance(v, int):
                    continue
                if isinstance(v, Decimal):
                    if not v.is_finite() or v != v.to_integral_value() or abs(v) > Decimal(10) ** 30:
                        raise ValueError(f"YAML {ctx_name}.{k_s} requires exact integer, got {v!r}")
                    iv = int(v)
                    if float(v) != iv or int(float(v)) != iv:
                        raise ValueError(f"YAML {ctx_name}.{k_s} float literal {v} loses precision under yaml.safe_load")
                    # R8-B3: Directly verify exact equality against actual `yaml.safe_load` output!
                    # Catches intermediate PyYAML float rounding (e.g. sexagesimal `9007199254740993:04.0`).
                    sv = safe_map.get(k)
                    if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)):
                        raise ValueError(
                            f"YAML {ctx_name}.{k_s} yaml.safe_load produced unexpected non-numeric {sv!r} for {v}"
                        )
                    if Decimal(sv) != v:
                        raise ValueError(
                            f"YAML {ctx_name}.{k_s} loses precision under yaml.safe_load "
                            f"(exact={v} vs yaml.safe_load={sv!r})"
                        )
                    continue
                if isinstance(v, str):
                    _require_strict_int(v, f"{ctx_name}.{k_s}")
                    continue
                raise ValueError(f"YAML {ctx_name}.{k_s} requires strict integer, got {type(v).__name__}: {v!r}")

    if "model_args" in data and data["model_args"] is not None:
        _check_dict_field(
            data["model_args"],
            safe_data.get("model_args"),
            ChordV67LM._STRICT_INT_ARG_KEYS,
            ChordV67LM._OPT_INT_ARG_KEYS,
            "batch_size",
            "config.model_args",
        )
    if "gen_kwargs" in data and data["gen_kwargs"] is not None:
        _check_dict_field(
            data["gen_kwargs"],
            safe_data.get("gen_kwargs"),
            _STRICT_INT_GEN_KWARGS_KEYS,
            _STRICT_INT_GEN_KWARGS_KEYS,
            None,
            "config.gen_kwargs",
        )
    for b_key, allow_auto in (("batch_size", True), ("max_batch_size", False)):
        if b_key in data and data[b_key] is not None:
            bv = data[b_key]
            if isinstance(bv, Decimal):
                raise ValueError(f"YAML config.{b_key} requires strict integer, got float {bv!r}")
            if isinstance(bv, str):
                _parse_exact_cli_int_token(b_key, bv, allow_auto=allow_auto, reject_lossy_float_repr=True)
            elif isinstance(bv, bool) or not isinstance(bv, int):
                raise ValueError(f"YAML config.{b_key} requires strict integer, got {bv!r}")
    return yaml_model


def _prevalidate_and_normalize_lm_eval_cli_argv(argv_tail: list[str]) -> list[str]:
    """Pre-validate & losslessly normalize `--model_args`/`-a`, `--gen_kwargs`, `--batch_size`/`-b`,
    `--max_batch_size`, unambiguous long-option prefix abbreviations, attached/bundled short options,
    and YAML `--config` BEFORE upstream `lm_eval` CLI runs lossy float parsing (R5-B3 / R6-B3)."""
    if not argv_tail:
        return []
    # Preserve non-`run` subcommands (`ls`, `validate`) untouched; track optional leading `run` subcommand
    prefix: list[str] = []
    scan = list(argv_tail)
    if scan[0] in ("ls", "validate"):
        return list(argv_tail)
    if scan[0] == "run":
        prefix = ["run"]
        scan = scan[1:]

    long_opts, short_opts = _get_lm_eval_run_cli_schema()

    # Pass 1: detect target `--model` / `-M` and `--config` / `-C` across exact, abbreviated, attached, & bundled forms
    target_model: str | None = None
    config_path: str | None = None
    i = 0
    n = len(scan)
    while i < n:
        a = scan[i]
        if a == "--":
            break
        if a.startswith("--"):
            if "=" in a:
                flag, val = a.split("=", 1)
                canon = _resolve_long_cli_option(flag, long_opts)
                if canon == "--model":
                    # R8-B2: Upstream EvaluatorConfig.from_cli drops empty `--model=""`, falling back to YAML!
                    target_model = val.strip() or None
                elif canon == "--config":
                    config_path = val.strip() or None
                i += 1
            else:
                canon = _resolve_long_cli_option(a, long_opts)
                if canon == "--model" and i + 1 < n:
                    target_model = scan[i + 1].strip() or None
                    i += 2
                elif canon == "--config" and i + 1 < n:
                    config_path = scan[i + 1].strip() or None
                    i += 2
                elif canon is not None and long_opts[canon][1] is None and i + 1 < n:
                    i += 2
                else:
                    i += 1
            continue
        if a.startswith("-") and len(a) >= 2:
            j = 1
            consumed_next = False
            while j < len(a):
                c = a[j]
                info = short_opts.get(c)
                if info is None:
                    break
                dest, nargs = info
                if nargs == 0:
                    j += 1
                    continue
                rest = a[j + 1 :]
                if rest:
                    val = rest[1:] if rest.startswith("=") else rest
                    if dest == "model":
                        target_model = val.strip() or None
                    elif dest == "config":
                        config_path = val.strip() or None
                elif i + 1 < n:
                    if dest == "model":
                        target_model = scan[i + 1].strip() or None
                        consumed_next = True
                    elif dest == "config":
                        config_path = scan[i + 1].strip() or None
                        consumed_next = True
                    elif nargs is None:
                        consumed_next = True
                break
            i += 2 if consumed_next else 1
            continue
        i += 1

    if target_model is not None and target_model != "chord_v67":
        return list(argv_tail)
    if config_path is not None:
        yaml_model = _validate_yaml_config_strict_ints(config_path, cli_model=target_model)
        if target_model is None and yaml_model is not None and yaml_model != "chord_v67":
            return list(argv_tail)

    # Pass 2: validate & losslessly normalize all Chord integer options across ALL argparse spellings
    out: list[str] = list(prefix)
    i = 0
    while i < n:
        a = scan[i]
        if a == "--":
            out.extend(scan[i:])
            break
        if a.startswith("--"):
            if "=" in a:
                flag, val = a.split("=", 1)
                canon = _resolve_long_cli_option(flag, long_opts)
                if canon == "--model_args":
                    out.append(f"--model_args={_normalize_cli_model_args_token(val)}")
                elif canon == "--gen_kwargs":
                    out.append(f"--gen_kwargs={_normalize_cli_gen_kwargs_token(val)}")
                elif canon in ("--batch_size", "--max_batch_size"):
                    k_name = "max_batch_size" if canon == "--max_batch_size" else "batch_size"
                    is_int, norm_v = _parse_exact_cli_int_token(k_name, val, allow_auto=(k_name == "batch_size"))
                    out.append(f"{canon}={int(norm_v)}" if is_int else a)
                else:
                    out.append(a)
                i += 1
                continue
            canon = _resolve_long_cli_option(a, long_opts)
            if canon == "--model_args":
                out.append("--model_args")
                i += 1
                while i < n and not scan[i].startswith("-"):
                    out.append(_normalize_cli_model_args_token(scan[i]))
                    i += 1
                continue
            if canon == "--gen_kwargs":
                out.append("--gen_kwargs")
                i += 1
                while i < n and not scan[i].startswith("-"):
                    out.append(_normalize_cli_gen_kwargs_token(scan[i]))
                    i += 1
                continue
            if canon in ("--batch_size", "--max_batch_size"):
                out.append(canon)
                if i + 1 < n:
                    k_name = "max_batch_size" if canon == "--max_batch_size" else "batch_size"
                    is_int, norm_v = _parse_exact_cli_int_token(k_name, scan[i + 1], allow_auto=(k_name == "batch_size"))
                    out.append(str(int(norm_v)) if is_int else scan[i + 1])
                    i += 2
                else:
                    i += 1
                continue
            if canon is not None and long_opts[canon][1] is None and i + 1 < n:
                out.append(a)
                out.append(scan[i + 1])
                i += 2
                continue
            out.append(a)
            i += 1
            continue

        if a.startswith("-") and len(a) >= 2:
            zero_flags: list[str] = []
            j = 1
            handled = False
            while j < len(a):
                c = a[j]
                info = short_opts.get(c)
                if info is None:
                    break
                dest, nargs = info
                if nargs == 0:
                    zero_flags.append(f"-{c}")
                    j += 1
                    continue
                rest = a[j + 1 :]
                if rest:
                    val = rest[1:] if rest.startswith("=") else rest
                    if dest == "model_args":
                        out.extend(zero_flags)
                        out.append(f"--model_args={_normalize_cli_model_args_token(val)}")
                        i += 1
                        handled = True
                    elif dest == "batch_size":
                        out.extend(zero_flags)
                        is_int, norm_v = _parse_exact_cli_int_token("batch_size", val, allow_auto=True)
                        out.append(f"--batch_size={int(norm_v)}" if is_int else f"--batch_size={val}")
                        i += 1
                        handled = True
                else:
                    if dest == "model_args":
                        out.extend(zero_flags)
                        out.append("-a")
                        i += 1
                        while i < n and not scan[i].startswith("-"):
                            out.append(_normalize_cli_model_args_token(scan[i]))
                            i += 1
                        handled = True
                    elif dest == "batch_size":
                        out.extend(zero_flags)
                        out.append("-b")
                        if i + 1 < n:
                            is_int, norm_v = _parse_exact_cli_int_token("batch_size", scan[i + 1], allow_auto=True)
                            out.append(str(int(norm_v)) if is_int else scan[i + 1])
                            i += 2
                        else:
                            i += 1
                        handled = True
                    elif nargs is None and i + 1 < n:
                        out.append(a)
                        out.append(scan[i + 1])
                        i += 2
                        handled = True
                break
            if not handled:
                out.append(a)
                i += 1
            continue

        out.append(a)
        i += 1
    return out


def main() -> None:
    # Standalone upstream EleutherAI lm-eval CLI bootstrap (B6 / R5-B3): registers `chord_v67`,
    # losslessly pre-validates/normalizes integer-only `--model_args` before upstream float parsing,
    # then dispatches verbatim to unmodified `lm_eval.__main__.cli_evaluate()`.
    if len(sys.argv) >= 2 and sys.argv[1] == "--lm-eval-cli":
        from lm_eval.__main__ import cli_evaluate

        norm_tail = _prevalidate_and_normalize_lm_eval_cli_argv(sys.argv[2:])
        sys.argv = ["lm_eval", *norm_tail]
        cli_evaluate()
        return

    parser = argparse.ArgumentParser(
        description="Official EleutherAI lm-evaluation-harness adapter & scale suite for Chord v6.7"
    )
    parser.add_argument("--self-test", action="store_true", help="Run offline CPU ground-truth & simple_evaluate self-test")
    parser.add_argument("--describe-presets", action="store_true", help="Print Lean-verified scale & suite presets")
    parser.add_argument("--lm-eval-cli", action="store_true", help="Bootstrap `chord_v67` registration and forward remaining args to upstream `lm_eval` CLI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to saved ChordV67 checkpoint (.pt)")
    parser.add_argument("--preset", type=str, default=None, choices=list(SCALE_PRESETS.keys()))
    parser.add_argument("--suite", type=str, default=None, choices=list(SUITE_PRESETS.keys()))
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated lm-eval task names")
    parser.add_argument("--tokenizer", type=str, default=None, help="'byte' or HuggingFace tokenizer repo/path")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (default: auto)")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--max-gen-toks", type=int, default=256)
    parser.add_argument("--num-fewshot", type=int, default=None)
    parser.add_argument("--limit", type=float, default=None, help="Optional lm-eval sample limit (int or fraction)")
    parser.add_argument("--semantic-proj-mode", type=str, default=None, choices=["dense", "clos3"], help="Optional semantic projection check/override (default: preserve checkpoint)")
    parser.add_argument("--semantic-mode", type=str, default=None, choices=["dense", "paged"], help="Optional semantic retrieval override (default: preserve checkpoint)")
    parser.add_argument("--no-diagnostics", action="store_true", help="Disable semantic auxiliary Pareto diagnostics (avoids dense weight materialization at large scale)")
    parser.add_argument("--allow-random-init", action="store_true", help="Explicitly allow evaluating uninitialized weights")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=str, default=None, help="Output JSON path")
    parser.add_argument("--pareto-out", type=str, default=None, help="Optional Pareto diagnostics sidecar JSON path")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.describe_presets:
        table = {
            "lm_eval_version": get_lm_eval_version(),
            "scale_presets": {name: compute_scale_preset_economics(name) for name in SCALE_PRESETS},
            "suite_presets": {k: list(v) for k, v in SUITE_PRESETS.items()},
        }
        if args.out is not None:
            save_json_strict(Path(args.out), table)
        print(json.dumps(table, indent=2, allow_nan=False))
        return

    tasks = resolve_tasks(args.suite, args.tasks)
    lim: int | float | None = args.limit
    if lim is not None and lim >= 1.0 and float(int(lim)) == lim:
        lim = int(lim)

    lm = ChordV67LM(
        checkpoint=args.checkpoint,
        preset=args.preset,
        tokenizer=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_gen_toks=args.max_gen_toks,
        semantic_proj_mode=args.semantic_proj_mode,
        semantic_mode=args.semantic_mode,
        record_pareto_diagnostics=(not args.no_diagnostics),
        allow_random_init=args.allow_random_init,
        seed=args.seed,
    )
    out_p = Path(args.out) if args.out is not None else None
    pareto_p = Path(args.pareto_out) if args.pareto_out is not None else None
    report = run_lm_harness_eval(
        lm=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        limit=lim,
        seed=args.seed,
        out_path=out_p,
        pareto_out_path=pareto_p,
    )
    print(json.dumps(_sanitize_json_obj(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
