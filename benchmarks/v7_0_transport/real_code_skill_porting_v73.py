# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""
Chord v7.3 — Real Multi-Token Cross-Architecture Code Skill Porting (Module #37 Operational)
=============================================================================================
Zero-backpropagation (`0` gradient steps) multi-token Python code skill porting between
distinct architectures and distinct vocabularies (e.g., `Qwen/Qwen2.5-Coder-1.5B` Dense
`V=151,936` -> `Qwen/Qwen3.5-0.8B` Hybrid GatedDeltaNet `V=248,320`, or vice versa),
directly importing cleared primitives from `unified_skill_porting_v73.py` and `eval_suite_v73.py`.

Pipeline stages:
  0. Exact 1-to-1 UTF-8 byte-identical shared BPE token bijection (`build_shared_vocab_bijection_v73`)
     selecting top-`K` (`1 <= K <= min(V_A, V_B) - 2`) real Python code tokens + exact `UR12`
     remainder mass (`partitionKLChain`).
  1. Multi-layer protected FFN down-projection grafting (`graft_multilayer_ffn_protected_v73`):
     captures strictly disjoint real Python code (`D_skill`) vs English prose (`D_base`) activations
     at matched relative layer depths `l_A = round(l_B * (L_A - 1) / (L_B - 1))`, aligns source
     FFN residual deltas into target coordinate gauge via `_device_ridge_solve`, solves protected
     `DeltaW_down` via `graft_into_ffn_down_v73`, and gates each layer atomically on deployed-precision
     validation Code KL drop AND Base Prose PPL non-regression.
  2. Large-`K` (`K = 1,024..4,096`) protected shared-code-vocab readout adapter
     (`fit_large_k_shared_code_adapter_v73` + `SkillPortAdapterV73`):
     block-power + `r x r` Jacobi subspace alignment (zero `svd`/`qr`/`eigh`), chunked `[k_block, r, r]`
     per-class Fisher Pareto sweep + exact carrier `ker(B)` candidate, deployed-precision validation
     selection with atomic zero rollback, and full-vocab `UR12` partition-chain verification.
  3. Real multi-token functional evaluation (active FFN grafts + active shared-code adapter):
     - Metric 1: Held-out real Python code full-vocabulary PPL (`eff_c < V`, zero `[M, V]` alloc)
       + shared-code-event KL & `UR09` Fisher-Range-Hoeffding sandwich.
     - Metric 2: Held-out real English prose full-vocabulary PPL (`Salesforce/wikitext`) + base KL.
     - Metric 3: Real functional Python execution (`MBPP` sanitized/test) via chunked `< V`
       deterministic greedy decoding + resource-limited isolated subprocess unit-test runner
       reporting exact `pass@1` %, `syntax_valid` %, timeouts, and problem-flip diffs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import math
import os
import random
import re
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_suite_v73 as ev73  # noqa: E402
import unified_skill_porting_v73 as usp73  # noqa: E402


REAL_CODE_SKILL_PORT_SCHEMA_V73 = "chord.v7_3.real_code_skill_porting.v1"
_MAX_VALID_SEED = (1 << 63) - 1

# Canonical Python code syntax/keyword/indentation/builtin strings used as tie-breakers
# when ranking shared BPE tokens alongside empirical Python corpus frequencies.
_PYTHON_PRIORITY_STRINGS: Tuple[str, ...] = (
    "def", " def", "return", " return", "for", " for", "in", " in", "if", " if",
    "else", " else", "elif", " elif", "while", " while", "range", "len", "list",
    "dict", "set", "tuple", "str", "int", "float", "bool", "True", "False", "None",
    "import", "from", "class", "lambda", "try", "except", "with", "as", "yield",
    "assert", "and", "or", "not", "is", "break", "continue", "pass", "sorted",
    "sum", "min", "max", "abs", "enumerate", "zip", "map", "filter", "append",
    "split", "join", "strip", "replace", "items", "keys", "values", "get",
    "(", ")", "[", "]", "{", "}", ":", ",", ".", "=", "==", "!=", "<=", ">=",
    "+", "-", "*", "/", "//", "%", "**", "+=", "-=", "->", "\n", "    ",
    "        ", "            ", ":\n", "):\n", "]:", "):", "()", "[]", "{}",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
)


# =============================================================================
# 0. Strict Config & Fail-Closed Validation
# =============================================================================


@dataclass(frozen=True)
class RealCodePortConfigV73:
    """Configuration for multi-layer FFN + large-K shared-code-vocab skill porting."""

    k_shared_code_tokens: int = 1024
    num_graft_layers: int = 4
    ffn_base_lambda_grid: Tuple[float, ...] = (1.0, 10.0, 100.0)
    ffn_alpha_grid: Tuple[float, ...] = (0.25, 0.5, 1.0)
    ffn_solve_reg: float = 1e-5
    ffn_ridge_rho: float = 1.0
    min_layer_kl_drop: float = 1e-4
    max_layer_base_kl: float = 0.01
    max_base_ppl_rel_increase: float = 0.02
    adapter_rank: int = 32
    adapter_ridge_rho: float = 1.0
    adapter_solve_reg: float = 1e-6
    adapter_nullspace_tol: float = 1e-10
    adapter_lambda_grid: Tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    adapter_min_skill_kl_drop: float = 1e-4
    adapter_max_base_kl_budget: float = 0.01
    adapter_k_block_size: int = 256
    vocab_chunk_size: int = 4096
    context_chunk_size: int = 32
    jacobi_sweeps: int = 16
    power_iters: int = 8
    solve_tol: float = 1e-6
    eig_tol: float = 1e-6
    max_new_tokens: int = 256
    sandbox_timeout_sec: float = 2.0
    sandbox_memory_mb: int = 512

    def validate(
        self,
        *,
        source_vocab_size: Optional[int] = None,
        target_vocab_size: Optional[int] = None,
        target_hidden_size: Optional[int] = None,
        target_num_layers: Optional[int] = None,
    ) -> None:
        usp73._check_int(self.k_shared_code_tokens, "k_shared_code_tokens", min_val=1, max_val=1048576)
        usp73._check_int(self.num_graft_layers, "num_graft_layers", min_val=0, max_val=256)
        if not isinstance(self.ffn_base_lambda_grid, (tuple, list)) or len(self.ffn_base_lambda_grid) == 0:
            raise ValueError("ffn_base_lambda_grid must be non-empty")
        for i, v in enumerate(self.ffn_base_lambda_grid):
            usp73._check_float(v, f"ffn_base_lambda_grid[{i}]", min_val=0.0, strict_min=False)
        if not isinstance(self.ffn_alpha_grid, (tuple, list)) or len(self.ffn_alpha_grid) == 0:
            raise ValueError("ffn_alpha_grid must be non-empty")
        for i, v in enumerate(self.ffn_alpha_grid):
            usp73._check_float(v, f"ffn_alpha_grid[{i}]", min_val=0.0, strict_min=True)
        usp73._check_float(self.ffn_solve_reg, "ffn_solve_reg", min_val=0.0, strict_min=False)
        usp73._check_float(self.ffn_ridge_rho, "ffn_ridge_rho", min_val=0.0, strict_min=True)
        usp73._check_float(self.min_layer_kl_drop, "min_layer_kl_drop", min_val=0.0, strict_min=False)
        usp73._check_float(self.max_layer_base_kl, "max_layer_base_kl", min_val=0.0, strict_min=False)
        usp73._check_float(self.max_base_ppl_rel_increase, "max_base_ppl_rel_increase", min_val=0.0, strict_min=False)
        # R2-11: Cap adapter_rank <= 2048 so even a single [1, r, r] FP64 Fisher Gram stays <= 32 MiB (k_blk <= 64 MiB)!
        usp73._check_int(self.adapter_rank, "adapter_rank", min_val=1, max_val=2048)
        usp73._check_float(self.adapter_ridge_rho, "adapter_ridge_rho", min_val=0.0, strict_min=True)
        usp73._check_float(self.adapter_solve_reg, "adapter_solve_reg", min_val=0.0, strict_min=False)
        usp73._check_float(self.adapter_nullspace_tol, "adapter_nullspace_tol", min_val=0.0, strict_min=False)
        if not isinstance(self.adapter_lambda_grid, (tuple, list)) or len(self.adapter_lambda_grid) == 0:
            raise ValueError("adapter_lambda_grid must be non-empty")
        for i, v in enumerate(self.adapter_lambda_grid):
            usp73._check_float(v, f"adapter_lambda_grid[{i}]", min_val=0.0, strict_min=False)
        usp73._check_float(self.adapter_min_skill_kl_drop, "adapter_min_skill_kl_drop", min_val=0.0, strict_min=False)
        usp73._check_float(self.adapter_max_base_kl_budget, "adapter_max_base_kl_budget", min_val=0.0, strict_min=False)
        usp73._check_int(self.adapter_k_block_size, "adapter_k_block_size", min_val=1, max_val=65536)
        usp73._check_int(self.vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
        usp73._check_int(self.context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
        usp73._check_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1, max_val=256)
        usp73._check_int(self.power_iters, "power_iters", min_val=1, max_val=64)
        usp73._check_float(self.solve_tol, "solve_tol", min_val=0.0, strict_min=True)
        usp73._check_float(self.eig_tol, "eig_tol", min_val=0.0, strict_min=True)
        usp73._check_int(self.max_new_tokens, "max_new_tokens", min_val=1, max_val=4096)
        usp73._check_float(self.sandbox_timeout_sec, "sandbox_timeout_sec", min_val=0.05, strict_min=False)
        usp73._check_int(self.sandbox_memory_mb, "sandbox_memory_mb", min_val=32, max_val=16384)

        if self.adapter_rank > self.k_shared_code_tokens:
            raise ValueError(
                f"adapter_rank ({self.adapter_rank}) exceeds k_shared_code_tokens ({self.k_shared_code_tokens})"
            )
        if source_vocab_size is not None:
            usp73._check_int(source_vocab_size, "source_vocab_size", min_val=3)
            if self.k_shared_code_tokens > source_vocab_size - 2:
                raise ValueError(
                    f"k_shared_code_tokens ({self.k_shared_code_tokens}) must be <= source_vocab_size - 2 ({source_vocab_size - 2})"
                )
        if target_vocab_size is not None:
            usp73._check_int(target_vocab_size, "target_vocab_size", min_val=3)
            if self.k_shared_code_tokens > target_vocab_size - 2:
                raise ValueError(
                    f"k_shared_code_tokens ({self.k_shared_code_tokens}) must be <= target_vocab_size - 2 ({target_vocab_size - 2})"
                )
        if target_hidden_size is not None:
            usp73._check_int(target_hidden_size, "target_hidden_size", min_val=1)
            if self.adapter_rank > target_hidden_size:
                raise ValueError(
                    f"adapter_rank ({self.adapter_rank}) exceeds target_hidden_size ({target_hidden_size})"
                )
        if target_num_layers is not None:
            usp73._check_int(target_num_layers, "target_num_layers", min_val=1)
            if self.num_graft_layers > target_num_layers:
                raise ValueError(
                    f"num_graft_layers ({self.num_graft_layers}) exceeds target_num_layers ({target_num_layers})"
                )


# =============================================================================
# 1. Exact 1-to-1 Shared BPE Token Bijection (`build_shared_vocab_bijection_v73`)
# =============================================================================


def _extract_unique_decoded_utf8_map(
    tokenizer: Any,
    vocab_size: int,
) -> Dict[bytes, int]:
    """Build a unique map `utf8_bytes -> token_id` for non-special single tokens in
    `[0, min(len(tokenizer), vocab_size))` without replacement chars (`\\ufffd`)."""
    usp73._check_int(vocab_size, "vocab_size", min_val=3)
    special_ids = set()
    raw_special = getattr(tokenizer, "all_special_ids", None)
    if raw_special is not None:
        special_ids = {int(x) for x in raw_special}

    try:
        tok_len = len(tokenizer)
    except TypeError:
        tok_len = vocab_size
    limit = min(int(tok_len), int(vocab_size))

    by_bytes: Dict[bytes, List[int]] = {}
    for tid in range(limit):
        if tid in special_ids:
            continue
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except Exception:
            continue
        if not isinstance(s, str) or len(s) == 0 or "\ufffd" in s:
            continue
        by_bytes.setdefault(s.encode("utf-8"), []).append(tid)

    return {b: tids[0] for b, tids in by_bytes.items() if len(tids) == 1}


def build_shared_vocab_bijection_v73(
    tok_source: Any,
    tok_target: Any,
    *,
    source_vocab_size: int,
    target_vocab_size: int,
    k_events: int = 1024,
    code_corpus_texts: Optional[Sequence[str]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute an exact 1-to-1 UTF-8 byte-identical shared BPE token bijection between ANY two
    tokenizers (`source_ids`, `target_ids`), selecting the top-`k_events` Python code tokens
    (strictly `1 <= k_events <= min(n_shared_total, V_A - 2, V_B - 2)`) for exact `UR12`
    `partitionKLChain` cross-vocabulary alignment."""
    usp73._check_int(source_vocab_size, "source_vocab_size", min_val=3)
    usp73._check_int(target_vocab_size, "target_vocab_size", min_val=3)
    usp73._check_int(k_events, "k_events", min_val=1)
    max_v_k = min(source_vocab_size - 2, target_vocab_size - 2)
    if k_events > max_v_k:
        raise ValueError(
            f"k_events ({k_events}) must satisfy 1 <= k_events <= min(V_A - 2, V_B - 2) = {max_v_k}"
        )

    raw_a = _extract_unique_decoded_utf8_map(tok_source, source_vocab_size)
    raw_b = _extract_unique_decoded_utf8_map(tok_target, target_vocab_size)
    cand_bytes = sorted(set(raw_a.keys()) & set(raw_b.keys()))
    # Verify exact single-token encode round-trip on BOTH tokenizers for every intersected candidate!
    map_a: Dict[bytes, int] = {}
    map_b: Dict[bytes, int] = {}
    shared_bytes: List[bytes] = []
    for b in cand_bytes:
        s = b.decode("utf-8")
        sid, tid = raw_a[b], raw_b[b]
        try:
            rt_a = tok_source.encode(s, add_special_tokens=False)
            rt_b = tok_target.encode(s, add_special_tokens=False)
        except Exception:
            continue
        if len(rt_a) == 1 and int(rt_a[0]) == sid and len(rt_b) == 1 and int(rt_b[0]) == tid:
            map_a[b] = sid
            map_b[b] = tid
            shared_bytes.append(b)
    n_shared = len(shared_bytes)
    if n_shared < k_events:
        raise ValueError(
            f"Only {n_shared} exact 1-to-1 shared UTF-8 tokens found, fewer than requested k_events={k_events}"
        )

    # Count empirical Python code frequencies on target tokenizer (if corpus provided)
    tgt_id_counts: Counter[int] = Counter()
    if code_corpus_texts is not None:
        for text in code_corpus_texts:
            if not text:
                continue
            for tid in tok_target.encode(text, add_special_tokens=False):
                tgt_id_counts[int(tid)] += 1

    priority_set = {s.encode("utf-8"): (len(_PYTHON_PRIORITY_STRINGS) - idx) for idx, s in enumerate(_PYTHON_PRIORITY_STRINGS)}

    def _code_priority_score(b: bytes) -> Tuple[int, int, int, int, bytes]:
        tb = map_b[b]
        freq = tgt_id_counts.get(tb, 0)
        prio = priority_set.get(b, 0)
        # Prefer ASCII printable + newline/tab Python code tokens over rare non-ASCII tokens
        s = b.decode("utf-8")
        is_ascii_code = 1 if all((32 <= ord(ch) <= 126) or ch in ("\n", "\t") for ch in s) else 0
        has_py_char = 1 if any(ch in "_()[]{}:.,=+-*/<>!%\"' \n\t" or ch.isalnum() for ch in s) else 0
        return (freq, prio, is_ascii_code, has_py_char, b)

    ranked = sorted(shared_bytes, key=_code_priority_score, reverse=True)
    selected = ranked[:k_events]

    src_list = [map_a[b] for b in selected]
    tgt_list = [map_b[b] for b in selected]

    # Strict 1-to-1 bijection & bounds verification
    if len(set(src_list)) != k_events or len(set(tgt_list)) != k_events:
        raise RuntimeError("Shared vocabulary bijection failed 1-to-1 distinctness invariant")
    if any(i < 0 or i >= source_vocab_size for i in src_list):
        raise RuntimeError("Source shared token ID out of bounds")
    if any(i < 0 or i >= target_vocab_size for i in tgt_list):
        raise RuntimeError("Target shared token ID out of bounds")

    h = hashlib.sha256()
    for b, sid, tid in zip(selected, src_list, tgt_list):
        h.update(int(sid).to_bytes(8, "little"))
        h.update(int(tid).to_bytes(8, "little"))
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)

    dev = torch.device("cpu") if device is None else device
    return {
        "source_event_ids": torch.tensor(src_list, device=dev, dtype=torch.int64),
        "target_event_ids": torch.tensor(tgt_list, device=dev, dtype=torch.int64),
        "source_event_id_list": src_list,
        "target_event_id_list": tgt_list,
        "n_shared_total": n_shared,
        "n_selected": k_events,
        "bijection_sha256": h.hexdigest(),
        "bijection_verified_exact": True,
        "sample_tokens": [b.decode("utf-8") for b in selected[:24]],
        "corpus_covered_tokens": sum(1 for tid in tgt_list if tgt_id_counts.get(tid, 0) > 0),
    }


# =============================================================================
# 2. Unified Model Introspection (Qwen2, Qwen3.5 VLM/LM, & Miniature Models)
# =============================================================================


def unwrap_causal_backbone_v73(model: nn.Module) -> nn.Module:
    """Unwrap text backbone from `Qwen2ForCausalLM`, `Qwen3_5ForCausalLM`,
    `Qwen3_5ForConditionalGeneration` (`.model.language_model`), or Chord miniature models."""
    m_inner = getattr(model, "model", None)
    if m_inner is not None:
        lm_inner = getattr(m_inner, "language_model", None)
        if lm_inner is not None and (hasattr(lm_inner, "layers") or hasattr(lm_inner, "embed_tokens")):
            return lm_inner
        if hasattr(m_inner, "layers") or hasattr(m_inner, "embed_tokens"):
            return m_inner
    lm_direct = getattr(model, "language_model", None)
    if lm_direct is not None and (hasattr(lm_direct, "layers") or hasattr(lm_direct, "embed_tokens")):
        return lm_direct
    tr = getattr(model, "transformer", None)
    if tr is not None:
        return tr
    if hasattr(model, "forward_hidden") and (hasattr(model, "layers") or hasattr(model, "ffns")):
        return model
    raise RuntimeError(
        f"Unsupported model type {type(model).__name__}: cannot locate text backbone (.model.language_model, .model, .transformer, or .forward_hidden)"
    )


def get_decoder_layers_v73(model: nn.Module) -> nn.ModuleList:
    """Return the `nn.ModuleList` of decoder layers (or FFN blocks for miniature models)."""
    bb = unwrap_causal_backbone_v73(model)
    for attr in ("layers", "h", "blocks", "ffns"):
        layers = getattr(bb, attr, None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return layers
    raise RuntimeError(f"Backbone {type(bb).__name__} does not expose a non-empty nn.ModuleList of layers")


def get_ffn_down_proj_v73(layer: nn.Module) -> nn.Linear:
    """Return the FFN output/down-projection `nn.Linear` of a decoder layer or FFN block."""
    direct = getattr(layer, "down_proj", None)
    if isinstance(direct, nn.Linear):
        return direct
    for mlp_attr in ("mlp", "feed_forward", "ffn"):
        mlp = getattr(layer, mlp_attr, None)
        if mlp is None:
            continue
        for proj_attr in ("down_proj", "w2", "c_proj", "fc2"):
            proj = getattr(mlp, proj_attr, None)
            if isinstance(proj, nn.Linear):
                return proj
    raise RuntimeError(f"Layer {type(layer).__name__} does not expose an nn.Linear FFN down-projection")


def get_lm_head_weights_v73(model: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return `(lm_head.weight, lm_head.bias)` from HF or miniature models."""
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        head = get_out()
        if head is not None and hasattr(head, "weight"):
            return head.weight, getattr(head, "bias", None)
    head = getattr(model, "lm_head", None)
    if head is not None and hasattr(head, "weight"):
        return head.weight, getattr(head, "bias", None)
    raise RuntimeError(f"Model {type(model).__name__} does not expose lm_head / output embeddings")


@torch.no_grad()
def forward_backbone_hidden_v73(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run hidden-only forward pass `[B, T, d]` WITHOUT invoking `lm_head` on `[B, T, V]`!"""
    bb = unwrap_causal_backbone_v73(model)
    if hasattr(bb, "forward_hidden"):
        return bb.forward_hidden(input_ids)
    kwargs: Dict[str, Any] = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = bb(**kwargs)
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    raise RuntimeError(f"Unexpected backbone output type: {type(out).__name__}")


def match_relative_layer_indices_v73(
    num_layers_source: int,
    num_layers_target: int,
    num_graft_layers: int,
) -> List[Tuple[int, int]]:
    """Map the top `num_graft_layers` target layers `l_B` to matched relative-depth source layers
    `l_A = round(l_B * (L_A - 1) / (L_B - 1))` (returns list of `(l_B, l_A)` pairs)."""
    usp73._check_int(num_layers_source, "num_layers_source", min_val=1)
    usp73._check_int(num_layers_target, "num_layers_target", min_val=1)
    usp73._check_int(num_graft_layers, "num_graft_layers", min_val=0, max_val=num_layers_target)
    if num_graft_layers == 0:
        return []
    pairs: List[Tuple[int, int]] = []
    start_b = num_layers_target - num_graft_layers
    for l_b in range(start_b, num_layers_target):
        if num_layers_target == 1 or num_layers_source == 1:
            l_a = 0
        else:
            l_a = int(round(float(l_b) * float(num_layers_source - 1) / float(num_layers_target - 1)))
            l_a = max(0, min(num_layers_source - 1, l_a))
        pairs.append((l_b, l_a))
    return pairs


# =============================================================================
# 3. GPU-Native Chunked `< V` Full-Vocab PPL, Greedy Decode, & Endpoint Capture
# =============================================================================


@torch.no_grad()
def _select_endpoint_index_device(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-device last-active-token index handling BOTH left- and right-padding (ZERO `.item()`!)."""
    dev = input_ids.device
    bsz, t_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if attention_mask is None:
        return (
            torch.full((bsz,), t_len - 1, device=dev, dtype=torch.int64),
            torch.ones((bsz,), device=dev, dtype=torch.bool),
        )
    active = attention_mask > 0
    has_active = active.any(dim=1)
    pos = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0)
    last_idx = (active.to(torch.int64) * pos).amax(dim=1)
    return last_idx, has_active


@torch.no_grad()
def evaluate_full_vocab_ppl_v73(
    model: nn.Module,
    token_id_batches: Sequence[torch.Tensor],
    *,
    adapter: Optional[usp73.SkillPortAdapterV73] = None,
    vocab_chunk_size: int = 4096,
    context_chunk_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute exact full-vocabulary next-token cross-entropy NLL and PPL strictly in chunks
    `eff_c < V` (ZERO `[M, V]` allocation!), optionally applying an active `SkillPortAdapterV73`
    under the exact `UR12` shifted-logit contract `(z_base - base_max) + delta_ev`!"""
    usp73._check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    usp73._check_int(context_chunk_size, "context_chunk_size", min_val=1, max_val=_MAX_VALID_SEED)
    if len(token_id_batches) == 0:
        raise ValueError("token_id_batches must be non-empty")

    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    v_sz = int(w_head.shape[0])
    d_model = int(w_head.shape[1])
    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)

    ev_ids: Optional[torch.Tensor] = None
    ids_ok = torch.ones((), device=dev, dtype=torch.bool)
    if adapter is not None:
        if int(adapter.target_hidden_size) != d_model:
            raise ValueError(
                f"adapter.target_hidden_size ({adapter.target_hidden_size}) != lm_head hidden size ({d_model})"
            )
        ev_ids, ids_ok = usp73._validate_event_ids_device(
            adapter.event_token_ids.to(device=dev),
            vocab_size=v_sz,
            require_strictly_lt_v_minus_1=True,
        )
        ids_ok = ids_ok & adapter.event_ids_valid.to(device=dev)

    total_tokens = 0
    for seq in token_id_batches:
        if seq.ndim != 2 or int(seq.shape[0]) < 1 or int(seq.shape[1]) < 2 or seq.dtype not in usp73._INT_DTYPES:
            raise ValueError(
                f"Each token batch must be integer 2D [B>=1, T>=2], got shape={tuple(seq.shape)}, dtype={seq.dtype}"
            )
        total_tokens += int(seq.shape[0]) * (int(seq.shape[1]) - 1)
    inv_total = 1.0 / float(total_tokens)

    mean_nll = torch.zeros((), device=dev, dtype=torch.float64)
    all_fin = ids_ok

    for seq in token_id_batches:
        seq_d = seq.to(device=dev, dtype=torch.int64)
        inp = seq_d[:, :-1]
        tgt = seq_d[:, 1:].reshape(-1)
        h_all = forward_backbone_hidden_v73(model, inp).reshape(-1, d_model)
        n_pos = int(h_all.shape[0])
        tgt_ok = ((tgt >= 0) & (tgt < v_sz)).all()
        safe_tgt = torch.where((tgt >= 0) & (tgt < v_sz), tgt, torch.zeros_like(tgt))
        all_fin = all_fin & tgt_ok & torch.isfinite(h_all).all()

        for m_lo in range(0, n_pos, context_chunk_size):
            m_hi = min(m_lo + context_chunk_size, n_pos)
            h_chunk = h_all[m_lo:m_hi]
            h_w = h_chunk.to(w_head.dtype)
            y_chunk = safe_tgt[m_lo:m_hi]
            rows = m_hi - m_lo

            delta_ev = (
                adapter.delta_event_logits(h_chunk).to(torch.float64)
                if (adapter is not None and ev_ids is not None)
                else None
            )
            if delta_ev is not None:
                all_fin = all_fin & torch.isfinite(delta_ev).all()

            # Pass 1: per-row base max `base_max`
            base_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
                all_fin = all_fin & torch.isfinite(zt).all()
                base_max = torch.maximum(base_max, zt.amax(dim=-1))

            # Pass 2: shifted max `eff_max` (including adapter delta) & target logit `z_tgt`
            eff_max = torch.full((rows,), -torch.inf, device=dev, dtype=torch.float64)
            z_tgt = torch.zeros((rows,), device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                n_c = hi - lo
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64) - base_max.unsqueeze(-1)
                if ev_ids is not None and delta_ev is not None:
                    j = ev_ids - lo
                    hit = (j >= 0) & (j < n_c)
                    add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
                    zt = zt.clone()
                    zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(rows, -1), add_v)
                eff_max = torch.maximum(eff_max, zt.amax(dim=-1))
                t_loc = y_chunk - lo
                t_hit = (t_loc >= 0) & (t_loc < n_c)
                picked = zt.gather(1, t_loc.clamp(0, n_c - 1).unsqueeze(1)).squeeze(1)
                z_tgt = torch.where(t_hit, picked, z_tgt)

            # Pass 3: max-shifted normalizer `sum_exp` -> exact `nll = (eff_max + log(sum_exp)) - z_tgt`
            sum_exp = torch.zeros((rows,), device=dev, dtype=torch.float64)
            for lo in range(0, v_sz, eff_c):
                hi = min(lo + eff_c, v_sz)
                n_c = hi - lo
                bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
                zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64) - base_max.unsqueeze(-1)
                if ev_ids is not None and delta_ev is not None:
                    j = ev_ids - lo
                    hit = (j >= 0) & (j < n_c)
                    add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
                    zt = zt.clone()
                    zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(rows, -1), add_v)
                sum_exp = sum_exp + torch.exp(zt - eff_max.unsqueeze(-1)).sum(dim=-1)

            # B06: Subtract `z_tgt` from `eff_max` BEFORE adding `log(sum_exp)` so `1e16 + log(2) - 1e16` never cancels!
            row_nll = (eff_max - z_tgt) + torch.log(sum_exp.clamp_min(1e-300))
            all_fin = all_fin & torch.isfinite(row_nll).all()
            mean_nll = mean_nll + (row_nll * inv_total).sum()

    # Fail closed if `mean_nll > 709.0` (exp overflow) instead of silently clamping PPL downward!
    ppl_ok = all_fin & torch.isfinite(mean_nll) & (mean_nll <= 709.0)
    ppl = torch.exp(mean_nll.clamp_max(709.0))
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    return {
        "nll": torch.where(all_fin, mean_nll, nan_s),
        "ppl": torch.where(ppl_ok, ppl, nan_s),
        "num_tokens": torch.full((), float(total_tokens), device=dev, dtype=torch.float64),
        "ok": ppl_ok,
    }


@torch.no_grad()
def chunked_greedy_next_token_v73(
    h_last: torch.Tensor,
    w_head: torch.Tensor,
    *,
    b_head: Optional[torch.Tensor] = None,
    adapter: Optional[usp73.SkillPortAdapterV73] = None,
    vocab_chunk_size: int = 4096,
    return_valid: bool = False,
) -> Any:
    """Compute exact greedy next-token ID `[B]` strictly in vocabulary chunks `eff_c < V`
    (ZERO `[B, V]` allocation!), applying `adapter` under exact `UR12` shifted-logit arithmetic.
    B07: Tracks device-resident per-row finiteness validity and fails closed (`-1` sentinel,
    `valid=False`) on ANY nonfinite hidden state, adapter delta, or vocabulary logit tile!"""
    if h_last.ndim != 2 or int(h_last.shape[1]) != int(w_head.shape[1]):
        raise ValueError(f"h_last must be 2D [B, {int(w_head.shape[1])}], got {tuple(h_last.shape)}")
    dev = h_last.device
    bsz = int(h_last.shape[0])
    v_sz = int(w_head.shape[0])
    eff_c = usp73._effective_vocab_chunk(v_sz, vocab_chunk_size)
    h_w = h_last.to(w_head.dtype)

    row_ok = torch.isfinite(h_last).all(dim=-1) & torch.isfinite(h_w).all(dim=-1)
    ev_ids: Optional[torch.Tensor] = None
    delta_ev: Optional[torch.Tensor] = None
    if adapter is not None:
        ev_ids, ids_ok = usp73._validate_event_ids_device(
            adapter.event_token_ids.to(device=dev),
            vocab_size=v_sz,
            require_strictly_lt_v_minus_1=True,
        )
        raw_delta = adapter.delta_event_logits(h_last).to(torch.float64)
        ad_ok = ids_ok & adapter.event_ids_valid.to(device=dev) & torch.isfinite(raw_delta).all(dim=-1)
        row_ok = row_ok & ad_ok
        delta_ev = torch.where(ad_ok.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))

    # Pass 1: base max so adapter addition uses exact UR12 shifted-logit order
    base_max = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    if ev_ids is not None:
        for lo in range(0, v_sz, eff_c):
            hi = min(lo + eff_c, v_sz)
            bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
            zt = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
            row_ok = row_ok & torch.isfinite(zt).all(dim=-1)
            base_max = torch.maximum(base_max, zt.amax(dim=-1))
    else:
        base_max.zero_()

    # Pass 2: running chunked argmax with strict nonfinite detection
    best_val = torch.full((bsz,), -torch.inf, device=dev, dtype=torch.float64)
    best_id = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    for lo in range(0, v_sz, eff_c):
        hi = min(lo + eff_c, v_sz)
        n_c = hi - lo
        bt = None if b_head is None else b_head[lo:hi].to(w_head.dtype)
        zt_raw = F.linear(h_w, w_head[lo:hi], bt).to(torch.float64)
        row_ok = row_ok & torch.isfinite(zt_raw).all(dim=-1)
        zt = zt_raw - base_max.unsqueeze(-1)
        if ev_ids is not None and delta_ev is not None:
            j = ev_ids - lo
            hit = (j >= 0) & (j < n_c)
            add_v = torch.where(hit.unsqueeze(0), delta_ev, torch.zeros_like(delta_ev))
            zt = zt.clone()
            zt.scatter_add_(1, j.clamp(0, n_c - 1).unsqueeze(0).expand(bsz, -1), add_v)
        row_ok = row_ok & torch.isfinite(zt).all(dim=-1)
        tile_val, tile_loc = zt.max(dim=-1)
        better = tile_val > best_val
        best_val = torch.where(better, tile_val, best_val)
        best_id = torch.where(better, tile_loc + lo, best_id)

    row_ok = row_ok & torch.isfinite(best_val)
    safe_id = torch.where(row_ok, best_id, torch.full_like(best_id, -1))
    if return_valid:
        return safe_id, row_ok
    return safe_id


@torch.no_grad()
def greedy_decode_chunked_v73(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    adapter: Optional[usp73.SkillPortAdapterV73] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: int = -1,
    stop_fn: Optional[Callable[[List[int]], bool]] = None,
    sync_early_stop: bool = False,
    return_details: bool = False,
    vocab_chunk_size: int = 4096,
) -> Any:
    """Deterministic greedy autoregressive decoding (`0` `[B, V]` allocs, active FFN grafts +
    active `SkillPortAdapterV73` at EVERY step!).
    - B03: Pure-device per-sequence `finished`, `lengths`, and `valid` tracking for ANY batch
      size `B >= 1` with ZERO `.item()` host syncs when `sync_early_stop=False` and `stop_fn is None`!
      Once a sequence emits `eos_token_id`, subsequent slots emit `pad_token_id` (default `-1`),
      freezing its `lengths` entry cleanly.
    - When `sync_early_stop=True` (explicit host-controlled live generation boundary) or `stop_fn`
      is provided, host-side loop termination stops as soon as ALL sequences in the batch finish!
    - B07: Nonfinite logits/adapter deltas mark `valid[b] = False` and emit `-1` fail-closed!"""
    usp73._check_int(max_new_tokens, "max_new_tokens", min_val=1, max_val=4096)
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) < 1 or int(prompt_ids.shape[1]) < 1:
        raise ValueError(f"prompt_ids must be 2D [B>=1, T>=1], got {tuple(prompt_ids.shape)}")
    if eos_token_id is not None:
        usp73._check_int(eos_token_id, "eos_token_id", min_val=0)
    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    bb = unwrap_causal_backbone_v73(model)
    is_mini = hasattr(bb, "forward_hidden")

    cur_ids = prompt_ids.to(device=dev, dtype=torch.int64)
    bsz = int(cur_ids.shape[0])
    finished = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    seq_valid = torch.ones((bsz,), device=dev, dtype=torch.bool)
    gen_lengths = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    pad_t = torch.full((bsz,), int(pad_token_id), device=dev, dtype=torch.int64)
    neg1_t = torch.full((bsz,), -1, device=dev, dtype=torch.int64)
    safe_feed_pad = torch.full(
        (bsz,),
        int(eos_token_id) if eos_token_id is not None else 0,
        device=dev,
        dtype=torch.int64,
    )

    gen_tokens: List[torch.Tensor] = []
    gen_host_ids: List[int] = []
    past_kv: Any = None

    for _ in range(max_new_tokens):
        if is_mini:
            h_seq = bb.forward_hidden(cur_ids)
            h_last = h_seq[:, -1, :]
        else:
            step_in = cur_ids if past_kv is None else cur_ids[:, -1:]
            step_mask = torch.ones_like(cur_ids)
            out = bb(input_ids=step_in, attention_mask=step_mask, past_key_values=past_kv, use_cache=True, return_dict=True)
            h_last = out.last_hidden_state[:, -1, :]
            past_kv = getattr(out, "past_key_values", None)

        next_tok, step_ok = chunked_greedy_next_token_v73(
            h_last, w_head, b_head=b_head, adapter=adapter, vocab_chunk_size=vocab_chunk_size, return_valid=True
        )
        # Only active (not-yet-finished) sequences can become invalid at this step
        seq_valid = seq_valid & (finished | step_ok)
        emit_tok = torch.where(~seq_valid, neg1_t, torch.where(finished, pad_t, next_tok))
        gen_lengths = gen_lengths + ((~finished) & seq_valid).to(torch.int64)

        if eos_token_id is not None:
            finished = finished | (next_tok == int(eos_token_id)) | (~seq_valid)
        else:
            finished = finished | (~seq_valid)

        gen_tokens.append(emit_tok.unsqueeze(1))
        feed_tok = torch.where((emit_tok >= 0) & seq_valid, emit_tok, safe_feed_pad)
        cur_ids = torch.cat((cur_ids, feed_tok.unsqueeze(1)), dim=1)

        if sync_early_stop or stop_fn is not None:
            if bool(finished.all().item()):
                break
            if stop_fn is not None and bsz == 1:
                gen_host_ids.append(int(emit_tok[0].item()))
                if stop_fn(gen_host_ids):
                    break

    tokens_out = torch.cat(gen_tokens, dim=1)
    if return_details:
        return {
            "tokens": tokens_out,
            "lengths": gen_lengths,
            "finished": finished,
            "valid": seq_valid,
        }
    return tokens_out


# =============================================================================
# 4. Stage 1 — Multi-Layer Protected FFN Down-Projection Grafting
# =============================================================================


@torch.no_grad()
def capture_endpoint_layer_and_event_tensors_v73(
    model: nn.Module,
    tokenized_prompts: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    event_token_ids: torch.Tensor,
    layer_indices: Sequence[int],
    *,
    capture_ffn_inputs: bool = False,
    vocab_chunk_size: int = 4096,
) -> Dict[str, Any]:
    """Single-pass endpoint feature, layer residual, FFN down-proj I/O, and `#786` chunked `< V`
    event-logit collector for any HF or miniature model (handles left/right padding cleanly,
    frees full `[B, T, d]` buffers immediately, and removes all forward hooks in `finally:`)."""
    if len(tokenized_prompts) == 0:
        raise ValueError("tokenized_prompts must be non-empty")
    w_head, b_head = get_lm_head_weights_v73(model)
    dev = w_head.device
    layers = get_decoder_layers_v73(model)
    unique_layers = sorted(set(int(i) for i in layer_indices))

    layer_res_buf: Dict[int, List[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    ffn_in_buf: Dict[int, List[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    ffn_out_buf: Dict[int, List[torch.Tensor]] = {l_i: [] for l_i in unique_layers}
    final_h_list: List[torch.Tensor] = []
    event_z_list: List[torch.Tensor] = []

    cur_last_idx: List[torch.Tensor] = []
    cur_batch_ar: List[torch.Tensor] = []
    cur_has_act: List[torch.Tensor] = []
    handles: List[Any] = []

    def _make_layer_hook(l_idx: int, is_direct_ffn: bool) -> Callable[..., None]:
        def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
            out_t = out[0] if isinstance(out, (tuple, list)) else out
            h_t = (inp[0] + out_t) if is_direct_ffn else out_t
            sel = h_t[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
            layer_res_buf[l_idx].append(
                torch.where(cur_has_act[0].unsqueeze(-1), sel, torch.full_like(sel, float("nan")))
            )

        return _hook

    def _make_down_hook(l_idx: int) -> Callable[..., None]:
        def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
            x_in = inp[0] if isinstance(inp, (tuple, list)) else inp
            y_out = out[0] if isinstance(out, (tuple, list)) else out
            if capture_ffn_inputs:
                sel_in = x_in[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
                ffn_in_buf[l_idx].append(
                    torch.where(cur_has_act[0].unsqueeze(-1), sel_in, torch.full_like(sel_in, float("nan")))
                )
            sel_out = y_out[cur_batch_ar[0], cur_last_idx[0], :].detach().clone()
            ffn_out_buf[l_idx].append(
                torch.where(cur_has_act[0].unsqueeze(-1), sel_out, torch.full_like(sel_out, float("nan")))
            )

        return _hook

    try:
        for l_idx in unique_layers:
            is_direct = isinstance(getattr(layers[l_idx], "down_proj", None), nn.Linear)
            handles.append(layers[l_idx].register_forward_hook(_make_layer_hook(l_idx, is_direct)))
            handles.append(get_ffn_down_proj_v73(layers[l_idx]).register_forward_hook(_make_down_hook(l_idx)))

        ev_dev = event_token_ids.to(device=dev, dtype=torch.int64)
        for inp_raw, mask_raw in tokenized_prompts:
            if (
                mask_raw is not None
                and isinstance(mask_raw, torch.Tensor)
                and mask_raw.device.type == "cpu"
                and not torch._subclasses.fake_tensor.is_fake(mask_raw)
            ):
                if bool(((mask_raw > 0).sum(dim=1) < 1).any()):
                    raise ValueError("Prompt batch has zero active attention_mask tokens")
            inp = inp_raw.to(device=dev, dtype=torch.int64)
            mask = None if mask_raw is None else mask_raw.to(device=dev)
            last_idx, has_act = _select_endpoint_index_device(inp, mask)
            batch_ar = torch.arange(int(inp.shape[0]), device=dev, dtype=torch.int64)
            cur_last_idx[:] = [last_idx]
            cur_batch_ar[:] = [batch_ar]
            cur_has_act[:] = [has_act]

            h_full = forward_backbone_hidden_v73(model, inp, attention_mask=mask)
            h_sel = h_full[batch_ar, last_idx, :].detach().clone()
            h_last = torch.where(has_act.unsqueeze(-1), h_sel, torch.full_like(h_sel, float("nan")))
            del h_full
            z_ev = usp73.extract_chunked_event_logits_v73(
                h_last, w_head, ev_dev, lm_head_bias=b_head, vocab_chunk_size=vocab_chunk_size
            )
            final_h_list.append(h_last)
            event_z_list.append(z_ev)
    finally:
        for h_ref in handles:
            h_ref.remove()

    return {
        "final_hidden": torch.cat(final_h_list, dim=0),
        "event_logits": torch.cat(event_z_list, dim=0),
        "layer_residuals": {l_idx: torch.cat(layer_res_buf[l_idx], dim=0) for l_idx in unique_layers},
        "ffn_inputs": (
            {l_idx: torch.cat(ffn_in_buf[l_idx], dim=0) for l_idx in unique_layers}
            if capture_ffn_inputs
            else {}
        ),
        "ffn_outputs": {l_idx: torch.cat(ffn_out_buf[l_idx], dim=0) for l_idx in unique_layers},
    }


def export_stage1_ffn_report_v73(raw_stage1: Mapping[str, Any]) -> Dict[str, Any]:
    """Single post-stage host readout converting pure-device Stage 1 summary tensors into a
    strict RFC-8259 JSON-serializable report dict (`B02`: zero `.item()` inside numerical loops!)."""
    layer_pairs: Sequence[Tuple[int, int]] = raw_stage1["layer_pairs"]
    if len(layer_pairs) == 0:
        hdr0 = float(raw_stage1["header_summary"][0].detach().to("cpu").item()) if "header_summary" in raw_stage1 else 1.0
        return {
            "layers_attempted": 0,
            "layers_accepted": 0,
            "baseline_ok": bool(hdr0 >= 0.5),
            "orig_val_base_ppl": None,
            "final_val_base_ppl": None,
            "final_val_code_kl": None,
            "layer_reports": [],
        }
    hdr = [float(x) for x in raw_stage1["header_summary"].detach().to("cpu").tolist()]
    rows = raw_stage1["layer_summary"].detach().to("cpu").tolist()
    dev_str = str(raw_stage1["device"])

    def _opt_f(v: float) -> Optional[float]:
        return float(v) if math.isfinite(float(v)) else None

    layer_reports: List[Dict[str, Any]] = []
    n_acc = 0
    for (l_b, l_a), row in zip(layer_pairs, rows):
        acc = bool(row[0] >= 0.5)
        if acc:
            n_acc += 1
        layer_reports.append(
            {
                "target_layer": int(l_b),
                "source_layer": int(l_a),
                "accepted": acc,
                "align_ok": bool(row[1] >= 0.5),
                "align_residual": _opt_f(row[2]),
                "best_base_lambda": _opt_f(row[3]) if acc else None,
                "best_alpha": _opt_f(row[4]) if acc else None,
                "ffn_skill_mse": _opt_f(row[5]) if acc else None,
                "val_code_kl_before": _opt_f(row[6]),
                "val_code_kl_after": _opt_f(row[7]),
                "val_base_kl_vs_orig": _opt_f(row[8]) if acc else None,
                "val_base_ppl_before": _opt_f(row[9]),
                "val_base_ppl_after": _opt_f(row[10]),
                "device": dev_str,
            }
        )
    return {
        "layers_attempted": len(layer_pairs),
        "layers_accepted": n_acc,
        "baseline_ok": bool(hdr[0] >= 0.5),
        "orig_val_base_ppl": _opt_f(hdr[1]),
        "final_val_base_ppl": _opt_f(hdr[2]),
        "final_val_code_kl": _opt_f(hdr[3]),
        "layer_reports": layer_reports,
    }


@torch.no_grad()
def graft_multilayer_ffn_protected_v73(
    source_model: nn.Module,
    target_model: nn.Module,
    *,
    source_fit_prompts: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    target_fit_prompts: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    n_skill_fit: int,
    target_val_prompts: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    source_val_event_logits: torch.Tensor,
    n_skill_val: int,
    target_val_base_ppl_batches: Sequence[torch.Tensor],
    source_event_ids: torch.Tensor,
    target_event_ids: torch.Tensor,
    cfg: RealCodePortConfigV73,
    sync_report: bool = True,
) -> Dict[str, Any]:
    """Stage 1 — Multi-layer zero-backprop protected FFN down-projection grafting across the
    top `cfg.num_graft_layers` target layers matched to relative source depths.
    - B14: Validates `cfg` and split/batch bounds fail-closed before touching any layer.
    - B01: Wraps every layer's trial sweep in an exception-safe `try/finally` transaction that
      restores `w_backup` on ANY exception and commits the winner ONLY after validation completes!
    - B02: 100% pure-device candidate selection, gating, and atomic commit (ZERO `.item()` inside
      the numerical loop; single post-stage export when `sync_report=True`, or device-only tensors
      when `sync_report=False` for strict `FakeTensorMode(device="cuda:0")`!)."""
    w_a, _ = get_lm_head_weights_v73(source_model)
    w_b, _ = get_lm_head_weights_v73(target_model)
    src_layers = get_decoder_layers_v73(source_model)
    tgt_layers = get_decoder_layers_v73(target_model)
    v_a, v_b = int(w_a.shape[0]), int(w_b.shape[0])
    cfg.validate(
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        target_hidden_size=int(w_b.shape[1]),
        target_num_layers=len(tgt_layers),
    )
    # R2-08: Validate EVERY individual prompt batch, PPL batch, and event-ID contract BEFORE any capture or early return!
    if len(source_fit_prompts) == 0 or len(target_fit_prompts) == 0 or len(target_val_prompts) == 0:
        raise ValueError("source_fit_prompts, target_fit_prompts, and target_val_prompts must be non-empty")
    if len(target_val_base_ppl_batches) == 0:
        raise ValueError("target_val_base_ppl_batches must be non-empty")

    def _validate_prompt_batches(batches: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]], label: str) -> int:
        tot = 0
        for idx, pair in enumerate(batches):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"{label}[{idx}] must be a (input_ids, attention_mask) pair")
            inp, mask = pair
            if (
                not isinstance(inp, torch.Tensor)
                or inp.ndim != 2
                or int(inp.shape[0]) < 1
                or int(inp.shape[1]) < 1
                or inp.dtype not in usp73._INT_DTYPES
            ):
                raise ValueError(
                    f"{label}[{idx}] input_ids must be integer 2D [B>=1, T>=1], got shape={getattr(inp, 'shape', None)}, dtype={getattr(inp, 'dtype', None)}"
                )
            if mask is not None:
                if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(inp.shape):
                    raise ValueError(f"{label}[{idx}] attention_mask shape must match input_ids {tuple(inp.shape)}")
            tot += int(inp.shape[0])
        return tot

    n_src_fit_obs = _validate_prompt_batches(source_fit_prompts, "source_fit_prompts")
    n_fit_obs = _validate_prompt_batches(target_fit_prompts, "target_fit_prompts")
    n_val_obs = _validate_prompt_batches(target_val_prompts, "target_val_prompts")
    for idx, seq in enumerate(target_val_base_ppl_batches):
        if (
            not isinstance(seq, torch.Tensor)
            or seq.ndim != 2
            or int(seq.shape[0]) < 1
            or int(seq.shape[1]) < 2
            or seq.dtype not in usp73._INT_DTYPES
        ):
            raise ValueError(
                f"target_val_base_ppl_batches[{idx}] must be integer 2D [B>=1, T>=2], got shape={getattr(seq, 'shape', None)}, dtype={getattr(seq, 'dtype', None)}"
            )
    if n_fit_obs != n_src_fit_obs or n_fit_obs < 2:
        raise ValueError(f"Fit prompt observation counts must match and be >= 2, got src={n_src_fit_obs}, tgt={n_fit_obs}")
    if n_val_obs < 2:
        raise ValueError(f"Validation prompt observation count must be >= 2, got {n_val_obs}")
    usp73._check_int(n_skill_fit, "n_skill_fit", min_val=1, max_val=n_fit_obs - 1)
    usp73._check_int(n_skill_val, "n_skill_val", min_val=1, max_val=n_val_obs - 1)
    if (
        source_val_event_logits.ndim != 2
        or int(source_val_event_logits.shape[0]) < n_skill_val
        or int(source_val_event_logits.shape[1]) != cfg.k_shared_code_tokens + 1
    ):
        raise ValueError(
            f"source_val_event_logits must have shape [N>={n_skill_val}, {cfg.k_shared_code_tokens + 1}], got {tuple(source_val_event_logits.shape)}"
        )
    dev = w_b.device
    _, src_ev_ok = usp73._validate_event_ids_device(
        source_event_ids.to(device=w_a.device), vocab_size=v_a, require_strictly_lt_v_minus_1=True
    )
    _, tgt_ev_ok = usp73._validate_event_ids_device(
        target_event_ids.to(device=dev), vocab_size=v_b, require_strictly_lt_v_minus_1=True
    )
    if int(source_event_ids.shape[0]) != cfg.k_shared_code_tokens or int(target_event_ids.shape[0]) != cfg.k_shared_code_tokens:
        raise ValueError(
            f"source_event_ids ({int(source_event_ids.shape[0])}) and target_event_ids ({int(target_event_ids.shape[0])}) "
            f"must both have length cfg.k_shared_code_tokens ({cfg.k_shared_code_tokens})"
        )
    ev_both_ok_t = src_ev_ok.to(device=dev) & tgt_ev_ok.to(device=dev)

    layer_pairs = match_relative_layer_indices_v73(len(src_layers), len(tgt_layers), cfg.num_graft_layers)
    if len(layer_pairs) == 0:
        zero_s = torch.zeros((), device=dev, dtype=torch.float64)
        empty_raw = {
            "layer_pairs": [],
            "header_summary": torch.stack([ev_both_ok_t.to(torch.float64), zero_s, zero_s, zero_s]),
            "layer_summary": torch.zeros((0, 11), device=dev, dtype=torch.float64),
            "device": str(dev),
        }
        return export_stage1_ffn_report_v73(empty_raw) if sync_report else empty_raw

    # Capture source activations ONCE across all matched source layers
    src_layer_idxs = [l_a for _, l_a in layer_pairs]
    src_cap = capture_endpoint_layer_and_event_tensors_v73(
        source_model,
        source_fit_prompts,
        source_event_ids,
        src_layer_idxs,
        capture_ffn_inputs=False,
        vocab_chunk_size=cfg.vocab_chunk_size,
    )

    # Pure-device baseline target validation event logits & base prose full-vocab PPL
    tgt_val_orig = capture_endpoint_layer_and_event_tensors_v73(
        target_model, target_val_prompts, target_event_ids, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    orig_val_base_logits = tgt_val_orig["event_logits"][n_skill_val:].clone()
    orig_base_ppl_res = evaluate_full_vocab_ppl_v73(
        target_model,
        target_val_base_ppl_batches,
        vocab_chunk_size=cfg.vocab_chunk_size,
        context_chunk_size=cfg.context_chunk_size,
    )
    orig_base_ppl_t = orig_base_ppl_res["ppl"]
    cur_val_sk_t = usp73.score_event_logits_f64(
        source_val_event_logits[:n_skill_val], tgt_val_orig["event_logits"][:n_skill_val]
    )["kl"]
    orig_base_ok_t = (
        ev_both_ok_t
        & orig_base_ppl_res["ok"]
        & torch.isfinite(orig_base_ppl_t)
        & (orig_base_ppl_t > 0.0)
        & torch.isfinite(cur_val_sk_t)
    )
    cur_val_ppl_t = orig_base_ppl_t.clone()
    nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float64)
    zero_s = torch.zeros((), device=dev, dtype=torch.float64)

    sorted_lams = tuple(sorted(float(x) for x in cfg.ffn_base_lambda_grid))
    sorted_alphas = tuple(sorted(float(x) for x in cfg.ffn_alpha_grid))
    layer_summary_rows: List[torch.Tensor] = []

    for l_b, l_a in layer_pairs:
        # Re-capture target layer l_b activations WITH any previously accepted earlier layers active!
        tgt_cap = capture_endpoint_layer_and_event_tensors_v73(
            target_model,
            target_fit_prompts,
            target_event_ids,
            [l_b],
            capture_ffn_inputs=True,
            vocab_chunk_size=cfg.vocab_chunk_size,
        )
        xa_res = src_cap["layer_residuals"][l_a]
        ra_out = src_cap["ffn_outputs"][l_a]
        xb_res = tgt_cap["layer_residuals"][l_b]
        hb_ffn = tgt_cap["ffn_inputs"][l_b]
        rb_out = tgt_cap["ffn_outputs"][l_b]

        w_align, ok_align, align_res = usp73._device_ridge_solve(
            xa_res, xb_res, cfg.ffn_ridge_rho, tol=cfg.solve_tol
        )
        ra_aligned_skill = ra_out[:n_skill_fit].to(torch.float64) @ w_align.to(torch.float64)
        dr_full_skill = ra_aligned_skill - rb_out[:n_skill_fit].to(torch.float64)

        down_proj = get_ffn_down_proj_v73(tgt_layers[l_b])
        w_backup = down_proj.weight.detach().clone()
        # R3-04: Detached shadow projection + functional forward hook so `down_proj.weight` is
        # NEVER mutated during candidate sweeps (`_version` stays 0 on rejection/exception/bad event IDs!)
        shadow_proj = nn.Linear(
            int(down_proj.weight.shape[1]),
            int(down_proj.weight.shape[0]),
            bias=(down_proj.bias is not None),
            device=dev,
            dtype=down_proj.weight.dtype,
        )
        if down_proj.bias is not None and shadow_proj.bias is not None:
            shadow_proj.bias.copy_(down_proj.bias.detach())

        best_w = w_backup.clone()
        layer_acc = torch.zeros((), device=dev, dtype=torch.bool)
        best_kl = cur_val_sk_t.clone()
        best_base_kl = nan_s.clone()
        best_base_ppl = cur_val_ppl_t.clone()
        best_lam = nan_s.clone()
        best_alpha = nan_s.clone()
        best_mse = nan_s.clone()
        kl_before = cur_val_sk_t.clone()
        ppl_before = cur_val_ppl_t.clone()

        trial_w_box: List[torch.Tensor] = [w_backup]

        def _shadow_trial_hook(mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: Any) -> Any:
            return F.linear(inputs[0], trial_w_box[0], getattr(mod, "bias", None))

        # B01/R3-04: Exception-safe per-layer functional sweep — `down_proj.weight` is NEVER mutated in-place
        # during trials and the temporary hook is ALWAYS removed in `finally:`!
        trial_handle = down_proj.register_forward_hook(_shadow_trial_hook)
        try:
            for lam in sorted_lams:
                lam_t = torch.full((), lam, device=dev, dtype=torch.float64)
                for alpha_s in sorted_alphas:
                    alpha_t = torch.full((), alpha_s, device=dev, dtype=torch.float64)
                    shadow_proj.weight.copy_(w_backup)
                    g_rep = usp73.graft_into_ffn_down_v73(
                        shadow_proj,
                        hb_ffn,
                        alpha_s * dr_full_skill,
                        n_skill_fit,
                        base_lambda=lam,
                        solve_reg=cfg.ffn_solve_reg,
                        solve_tol=cfg.solve_tol,
                    )
                    w_trial = torch.where(
                        orig_base_ok_t & ok_align & (g_rep["ok"] >= 0.5),
                        shadow_proj.weight.detach(),
                        w_backup,
                    )
                    trial_w_box[0] = w_trial
                    val_cap = capture_endpoint_layer_and_event_tensors_v73(
                        target_model, target_val_prompts, target_event_ids, [], vocab_chunk_size=cfg.vocab_chunk_size
                    )
                    sc_sk = usp73.score_event_logits_f64(
                        source_val_event_logits[:n_skill_val], val_cap["event_logits"][:n_skill_val]
                    )
                    sc_ba = usp73.score_event_logits_f64(
                        orig_val_base_logits, val_cap["event_logits"][n_skill_val:]
                    )
                    ppl_res = evaluate_full_vocab_ppl_v73(
                        target_model,
                        target_val_base_ppl_batches,
                        vocab_chunk_size=cfg.vocab_chunk_size,
                        context_chunk_size=cfg.context_chunk_size,
                    )
                    cand_sk = sc_sk["kl"]
                    cand_ba = sc_ba["kl"]
                    cand_ppl = ppl_res["ppl"]
                    cand_drop = cur_val_sk_t - cand_sk
                    if cfg.min_layer_kl_drop > 0.0:
                        drop_ok = (cand_drop >= float(cfg.min_layer_kl_drop)) & (cand_sk < cur_val_sk_t)
                    else:
                        drop_ok = cand_drop >= 0.0
                    if cfg.max_layer_base_kl == 0.0:
                        ba_ok = (cand_ba == 0.0) & (sc_ba["shift_equivalent"] >= 0.5)
                    else:
                        ba_ok = cand_ba <= float(cfg.max_layer_base_kl)

                    cand_ok = (
                        orig_base_ok_t
                        & ok_align
                        & (g_rep["ok"] >= 0.5)
                        & torch.isfinite(cand_sk)
                        & torch.isfinite(cand_ba)
                        & ppl_res["ok"]
                        & torch.isfinite(cand_ppl)
                        & drop_ok
                        & ba_ok
                        & (cand_ppl <= orig_base_ppl_t * (1.0 + float(cfg.max_base_ppl_rel_increase)))
                    )
                    is_better = cand_ok & (cand_sk < best_kl)
                    best_w = torch.where(is_better, w_trial, best_w)
                    layer_acc = layer_acc | is_better
                    best_kl = torch.where(is_better, cand_sk, best_kl)
                    best_base_kl = torch.where(is_better, cand_ba, best_base_kl)
                    best_base_ppl = torch.where(is_better, cand_ppl, best_base_ppl)
                    best_lam = torch.where(is_better, lam_t, best_lam)
                    best_alpha = torch.where(is_better, alpha_t, best_alpha)
                    best_mse = torch.where(is_better, g_rep["skill_mse"], best_mse)
        finally:
            trial_handle.remove()

        # R3-04: Atomic commit ONLY after trial sweep finishes without exception;
        # in sync_report=True mode skip `.copy_` when rejected so `down_proj.weight._version` stays untouched!
        if sync_report:
            if bool(layer_acc.item()):
                down_proj.weight.copy_(best_w)
        else:
            down_proj.weight.copy_(torch.where(layer_acc, best_w, w_backup))
        cur_val_sk_t = torch.where(layer_acc, best_kl, cur_val_sk_t)
        cur_val_ppl_t = torch.where(layer_acc, best_base_ppl, cur_val_ppl_t)

        layer_summary_rows.append(
            torch.stack(
                [
                    layer_acc.to(torch.float64),
                    ok_align.to(torch.float64),
                    align_res,
                    torch.where(layer_acc, best_lam, nan_s),
                    torch.where(layer_acc, best_alpha, nan_s),
                    torch.where(layer_acc, best_mse, nan_s),
                    kl_before,
                    cur_val_sk_t,
                    torch.where(layer_acc, best_base_kl, zero_s),
                    ppl_before,
                    cur_val_ppl_t,
                ]
            )
        )

    raw_out = {
        "layer_pairs": list(layer_pairs),
        "header_summary": torch.stack(
            [orig_base_ok_t.to(torch.float64), orig_base_ppl_t, cur_val_ppl_t, cur_val_sk_t]
        ),
        "layer_summary": torch.stack(layer_summary_rows, dim=0),
        "device": str(dev),
    }
    return export_stage1_ffn_report_v73(raw_out) if sync_report else raw_out


# =============================================================================
# 5. Stage 2 — Large-K (1,024..4,096) Shared-Code-Vocab Protected Adapter Solver
# =============================================================================


@torch.no_grad()
def _device_orthonormalize_columns_jacobi(
    mat: torch.Tensor,
    *,
    sweeps: int = 16,
    tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Orthonormalize tall matrix `mat [K, r]` (`K >= r`) purely via `r x r` Jacobi
    (ZERO `linalg_qr`/`linalg_svd`/`linalg_eigh`, ZERO host syncs!)."""
    m64 = mat.to(torch.float64)
    r = int(m64.shape[1])
    dev = m64.device
    col_norms = torch.sqrt(m64.square().sum(dim=0, keepdim=True).clamp_min(0.0))
    m_sc = torch.where(col_norms > 0.0, m64 / col_norms.clamp_min(1e-300), torch.zeros_like(m64))
    gram = m_sc.transpose(0, 1) @ m_sc
    evals, evecs, e_ok, _, _ = usp73._device_sym_eigh_jacobi(gram, sweeps=sweeps, tol=tol)
    keep = (evals > 1e-12 * evals.amax().clamp_min(1e-300)) & (evals > 0.0)
    inv_sq = torch.where(keep, evals.clamp_min(1e-300).rsqrt(), torch.zeros_like(evals))
    q_mat = m_sc @ (evecs * inv_sq.unsqueeze(0))
    return q_mat, e_ok & torch.isfinite(q_mat).all()


@torch.no_grad()
def _device_top_r_right_directions(
    y_mat: torch.Tensor,
    rank: int,
    *,
    power_iters: int = 8,
    jacobi_sweeps: int = 16,
    eig_tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract top-`rank` right principal directions `V_Y [K, r]` of `Y [N, K]` purely on device
    (ZERO `svd`/`qr`/`eigh`!, B05/R2-03/R3-02):
    - When `min(N, K) <= 512`: solves the EXACT smaller Gram (`N x N` dual Gram `Y Y^T` if `N <= K`,
      or `K x K` primal Gram `Y^T Y` if `K < N`) via cleared `_device_sym_eigh_jacobi` (`100%` exact
      global eigenvalues/eigenvectors, zero initialization blindness!).
    - When `min(N, K) > 512`: runs oversampled (`p = min(K, max(rank + 16, 2 * rank))`) block
      subspace iteration with top-energy row + col + irrational-phase seeding, verifies explicit
      Rayleigh–Ritz residual `||Y^T (Y V) - V diag(s^2)||_F`, AND gates dominance strictly on the
      unconditional provable spectral norm upper bound:
        `sigma_1(Y_perp)^2 <= min(||Y_perp||_F^2, ||Y_perp||_1 * ||Y_perp||_inf) <= s_min^2 * (1 + 1e-3)`
      (zero QR adversary can ever produce a false positive!).
    - In ALL branches, verifies full numerical rank (`s_r^2 > 1e-12 * s_1^2`) and orthonormality
      `(V^T V - I_r).abs().amax() <= max(1e-5, 10 * eig_tol)` before returning `ok = True`!"""
    y64 = y_mat.to(torch.float64)
    n_obs, k_ev = int(y64.shape[0]), int(y64.shape[1])
    dev = y64.device
    in_fin = torch.isfinite(y64).all()
    y_safe = torch.where(in_fin, y64, torch.zeros_like(y64))

    if rank > min(n_obs, k_ev):
        return torch.zeros((k_ev, rank), device=dev, dtype=torch.float64), torch.zeros((), device=dev, dtype=torch.bool)

    y_scale = y_safe.abs().amax()
    has_scale = in_fin & (y_scale > 0.0)
    y_u = torch.where(has_scale, y_safe / y_scale.clamp_min(1e-300), torch.zeros_like(y_safe))
    eye_r = torch.eye(rank, device=dev, dtype=torch.float64)

    if min(n_obs, k_ev) <= 512:
        if n_obs <= k_ev:
            # R2-03/R3-02: Exact dual `N x N` Gram eigensolve via Jacobi for N <= min(K, 512) -> 100.000% optimal!
            gram_n = y_u @ y_u.transpose(0, 1)  # [N, N]
            evals_n, u_n, ok_e, _, _ = usp73._device_sym_eigh_jacobi(gram_n, sweeps=jacobi_sweeps, tol=eig_tol)
            top_ev = evals_n[:rank]
            max_ev = evals_n[:1].clamp_min(1e-300)
            rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
            inv_sigma = torch.where(top_ev > 0.0, top_ev.clamp_min(1e-300).rsqrt(), torch.zeros_like(top_ev))
            v_y = (y_u.transpose(0, 1) @ u_n[:, :rank]) * inv_sigma.unsqueeze(0)  # [K, r]
        else:
            # R3-02: Exact primal `K x K` Gram eigensolve via Jacobi for K < N and K <= 512 -> 100.000% optimal!
            gram_k = y_u.transpose(0, 1) @ y_u  # [K, K]
            evals_k, v_k, ok_e, _, _ = usp73._device_sym_eigh_jacobi(gram_k, sweeps=jacobi_sweeps, tol=eig_tol)
            top_ev = evals_k[:rank]
            max_ev = evals_k[:1].clamp_min(1e-300)
            rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
            v_y = v_k[:, :rank]  # [K, r]
        orth_def = (v_y.transpose(0, 1) @ v_y - eye_r).abs().amax()
        ok = has_scale & ok_e & rank_ok & torch.isfinite(v_y).all() & (orth_def <= max(1e-5, 10.0 * eig_tol))
        return torch.where(ok, v_y, torch.zeros_like(v_y)), ok

    # R2-03/R3-02: Large-(N, K) (> 512) oversampled block subspace iteration + unconditional provable norm upper bound!
    p_sub = min(k_ev, max(rank + 16, 2 * rank))
    n_row_seed = min(n_obs, max(4, min(rank + 4, p_sub // 2)))
    row_e = y_u.square().sum(dim=1)
    _, top_rows = torch.topk(row_e, k=n_row_seed, largest=True, sorted=True)
    row_seed = y_u.index_select(0, top_rows).transpose(0, 1)  # [K, n_row_seed]
    rn = torch.sqrt(row_seed.square().sum(dim=0, keepdim=True).clamp_min(1e-300))
    row_seed = row_seed / rn

    col_e = y_u.square().sum(dim=0)
    n_col_seed = min(rank, p_sub - n_row_seed)
    q_cols = torch.zeros((k_ev, p_sub), device=dev, dtype=torch.float64)
    q_cols[:, :n_row_seed] = row_seed
    if n_col_seed > 0:
        _, top_cols = torch.topk(col_e, k=n_col_seed, largest=True, sorted=True)
        q_cols[:, n_row_seed : n_row_seed + n_col_seed].scatter_(
            0, top_cols.unsqueeze(0), torch.ones((1, n_col_seed), device=dev, dtype=torch.float64)
        )
    k_ar = torch.arange(k_ev, device=dev, dtype=torch.float64).unsqueeze(1)
    p_ar = torch.arange(1, p_sub + 1, device=dev, dtype=torch.float64).unsqueeze(0)
    sketch = torch.sin((k_ar + 0.37) * (p_ar * 1.618033988749895 + 0.71)) + 0.5 * torch.cos(
        (k_ar * k_ar + 1.0) * (p_ar * 0.4142135623730951)
    )
    q_seed = q_cols + 0.1 * sketch
    q_cur, ok_q = _device_orthonormalize_columns_jacobi(q_seed, sweeps=jacobi_sweeps, tol=eig_tol)

    n_iters = max(4, power_iters)
    for _ in range(n_iters):
        z_sub = y_u.transpose(0, 1) @ (y_u @ q_cur)  # [K, p_sub]
        q_next, ok_step = _device_orthonormalize_columns_jacobi(z_sub, sweeps=jacobi_sweeps, tol=eig_tol)
        ok_q = ok_q & ok_step
        q_cur = torch.where(z_sub.abs().amax() > 0.0, q_next, q_cur)

    proj = y_u @ q_cur  # [N, p_sub]
    small_g = proj.transpose(0, 1) @ proj  # [p_sub, p_sub]
    ev_rr, e_rr, ok_rr, _, _ = usp73._device_sym_eigh_jacobi(small_g, sweeps=jacobi_sweeps, tol=eig_tol)
    v_y = q_cur @ e_rr[:, :rank]  # [K, r]
    top_ev = ev_rr[:rank]
    max_ev = ev_rr[:1].clamp_min(1e-300)
    rank_ok = (top_ev.amin() > 0.0) & (top_ev.amin() > 1e-12 * max_ev[0])
    orth_def = (v_y.transpose(0, 1) @ v_y - eye_r).abs().amax()
    # Explicit Rayleigh–Ritz subspace residual check
    yt_yv = y_u.transpose(0, 1) @ (y_u @ v_y)
    ritz_res = torch.sqrt((yt_yv - v_y * top_ev.unsqueeze(0)).square().sum().clamp_min(0.0))
    ritz_ref = torch.sqrt(yt_yv.square().sum().clamp_min(0.0)).clamp_min(1e-300)
    ritz_ok = ritz_res <= 1e-3 * ritz_ref
    # R3-02: Provable unconditional spectral dominance upper bound on `Y_perp = Y_u - (Y_u V) V^T`:
    # `sigma_1(Y_perp)^2 <= min(||Y_perp||_F^2, ||Y_perp||_1 * ||Y_perp||_inf)` holds for EVERY matrix!
    y_perp = y_u - (y_u @ v_y) @ v_y.transpose(0, 1)
    y_perp_abs = y_perp.abs()
    frob_sq = y_perp.square().sum()
    l1_linf = y_perp_abs.sum(dim=0).amax() * y_perp_abs.sum(dim=1).amax()
    spec_ub_sq = torch.minimum(frob_sq, l1_linf)
    s_min_sq = top_ev.amin()
    dom_ok = torch.isfinite(spec_ub_sq) & (spec_ub_sq <= s_min_sq * (1.0 + 1e-3))
    ok = (
        has_scale
        & ok_q
        & ok_rr
        & rank_ok
        & ritz_ok
        & dom_ok
        & torch.isfinite(v_y).all()
        & (orth_def <= max(1e-5, 10.0 * eig_tol))
    )
    return torch.where(ok, v_y, torch.zeros_like(v_y)), ok


@torch.no_grad()
def fit_large_k_shared_code_adapter_v73(
    x_source_fit: torch.Tensor,
    x_target_fit: torch.Tensor,
    t_logits_fit: torch.Tensor,
    s_logits_fit: torch.Tensor,
    n_skill_fit: int,
    x_target_val: torch.Tensor,
    t_logits_val: torch.Tensor,
    s_logits_val: torch.Tensor,
    n_skill_val: int,
    x_target_test: torch.Tensor,
    t_logits_test: torch.Tensor,
    s_logits_test: torch.Tensor,
    n_skill_test: int,
    target_event_ids: torch.Tensor,
    target_vocab_size: int,
    cfg: RealCodePortConfigV73,
) -> Dict[str, Any]:
    """Stage 2 — Large-`K` (`K = 1,024..4,096`) zero-backprop shared-code-vocab adapter fitter
    operating purely on device (ZERO `[r*K, r*K]` or `[M, V]` allocs, ZERO `svd`/`qr`/`eigh`!):
    - Aligns carrier `U [d_B, r]` via ridge pullback + block-power `r x r` Jacobi subspace.
    - Solves exact carrier `ker(B)` candidate + canonically sorted Pareto `lambda_grid` in
      chunked `[k_block, r, r]` per-class Fisher normal equations via `linalg.solve_ex`.
    - Verifies EVERY candidate on deployed-precision held-out validation Code KL & Base KL
      using cleared `score_event_logits_f64` (`UR09` sandwich) with atomic zero rollback!"""
    dev = x_target_fit.device
    dep_dt = x_target_fit.dtype
    d_b = int(x_target_fit.shape[1])
    k_all = int(t_logits_fit.shape[1])
    k_ev = k_all - 1
    if x_source_fit.ndim != 2 or int(x_source_fit.shape[0]) != int(x_target_fit.shape[0]) or x_source_fit.device != dev:
        raise ValueError(
            f"x_source_fit must be 2D matching x_target_fit rows ({int(x_target_fit.shape[0])}) and device ({dev})"
        )
    cfg.validate(target_vocab_size=target_vocab_size, target_hidden_size=d_b)
    if k_ev != cfg.k_shared_code_tokens:
        raise ValueError(f"Event width - 1 ({k_ev}) != cfg.k_shared_code_tokens ({cfg.k_shared_code_tokens})")

    usp73._validate_split_tensors(
        "fit", x_target_fit, t_logits_fit, s_logits_fit, n_skill_fit,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    usp73._validate_split_tensors(
        "val", x_target_val, t_logits_val, s_logits_val, n_skill_val,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    usp73._validate_split_tensors(
        "test", x_target_test, t_logits_test, s_logits_test, n_skill_test,
        expected_d_b=d_b, expected_k_all=k_all, expected_dev=dev, expected_dtype=dep_dt,
    )
    _, ev_ids_ok = usp73._validate_event_ids_device(
        target_event_ids.to(device=dev), vocab_size=target_vocab_size, require_strictly_lt_v_minus_1=True
    )
    if int(target_event_ids.shape[0]) != k_ev:
        raise ValueError(f"target_event_ids length ({int(target_event_ids.shape[0])}) != k_ev ({k_ev})")

    r = cfg.adapter_rank
    xa64 = x_source_fit.to(torch.float64)
    xb64 = x_target_fit.to(torch.float64)
    t_sk = t_logits_fit[:n_skill_fit].to(torch.float64)
    s_sk = s_logits_fit[:n_skill_fit].to(torch.float64)
    s_ba = s_logits_fit[n_skill_fit:].to(torch.float64)

    # Shift-invariant relative target shifts `Y_rel [n_skill_fit, k_ev]`
    y_rel = (t_sk[:, :-1] - t_sk[:, -1:]) - (s_sk[:, :-1] - s_sk[:, -1:])

    # Step 2A: Carrier projection `U [d_B, r]` via ridge pullback + block-power `V_Y [K, r]`
    v_y, ok_vy = _device_top_r_right_directions(
        y_rel, r, power_iters=cfg.power_iters, jacobi_sweeps=cfg.jacobi_sweeps, eig_tol=cfg.eig_tol
    )
    y_proj = y_rel @ v_y  # [n_skill_fit, r]
    w_map, ok_w, res_w = usp73._device_ridge_solve(xa64, xb64, cfg.adapter_ridge_rho, tol=cfg.solve_tol)
    d_src, ok_d, res_d = usp73._device_ridge_solve(xa64[:n_skill_fit], y_proj, cfg.adapter_ridge_rho, tol=cfg.solve_tol)
    u64 = w_map.transpose(0, 1) @ d_src
    u_proj = u64.to(dep_dt)
    ok_align = ok_vy & ok_w & ok_d & torch.isfinite(u_proj).all()
    u_proj = torch.where(ok_align, u_proj, torch.zeros_like(u_proj))

    # Carrier features `H_fit = X_target @ U` in deployed dtype, promoted to FP64 for normal eqs
    h_fit_dep = x_target_fit @ u_proj
    h_s64 = h_fit_dep[:n_skill_fit].to(torch.float64)
    h_b64 = h_fit_dep[n_skill_fit:].to(torch.float64)
    n_s = float(n_skill_fit)
    n_b = float(int(x_target_fit.shape[0]) - n_skill_fit)

    # Exact per-class Fisher curvatures `p_k (1 - p_k)` on skill & base splits
    p_s = F.softmax(t_sk - t_sk.amax(dim=-1, keepdim=True), dim=-1)[:, :-1]  # [n_skill, K]
    q_b = F.softmax(s_ba - s_ba.amax(dim=-1, keepdim=True), dim=-1)[:, :-1]  # [n_base, K]
    w_s = (p_s * (1.0 - p_s) + 1e-6) / n_s
    w_b = (q_b * (1.0 - q_b) + 1e-6) / n_b

    # Carrier `ker(B)` projector `P_null [r, r]` via `r x r` Jacobi
    hb_gram = (h_b64.transpose(0, 1) @ h_b64) / max(1.0, n_b)
    d_hb, q_hb, ok_hb, _, _ = usp73._device_sym_eigh_jacobi(
        hb_gram, sweeps=cfg.jacobi_sweeps, tol=cfg.eig_tol
    )
    null_mask = (d_hb <= float(cfg.adapter_nullspace_tol)).to(torch.float64)
    p_null = (q_hb * null_mask.unsqueeze(0)) @ q_hb.transpose(0, 1)  # [r, r]
    eye_r = torch.eye(r, device=dev, dtype=torch.float64)
    # B16: Bound per-block FP64 Fisher Gram allocation `[k_blk, r, r]` strictly <= 64 MiB!
    max_k_for_vram = max(1, (64 * 1024 * 1024) // max(1, 8 * r * r))
    k_blk = min(cfg.adapter_k_block_size, k_ev, max_k_for_vram)

    def _solve_chunked_candidates(
        lam_val: Optional[float],
        use_null: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_blocks: List[torch.Tensor] = []
        ok_all = ok_align & (ok_hb if use_null else torch.ones((), device=dev, dtype=torch.bool))
        max_res = torch.zeros((), device=dev, dtype=torch.float64)
        for k0 in range(0, k_ev, k_blk):
            k1 = min(k0 + k_blk, k_ev)
            ws_b = w_s[:, k0:k1]  # [n_s, blk]
            wb_b = w_b[:, k0:k1]  # [n_b, blk]
            y_b = y_rel[:, k0:k1]  # [n_s, blk]
            # Batched [blk, r, r] per-token Fisher Gram matrices
            gs = torch.einsum("ni,nk,nj->kij", h_s64, ws_b, h_s64)
            rhs = torch.einsum("ni,nk->ki", h_s64, ws_b * y_b).unsqueeze(-1)  # [blk, r, 1]
            if use_null:
                pn = p_null.unsqueeze(0)
                lhs = pn @ gs @ pn + (eye_r - p_null).unsqueeze(0) + float(cfg.adapter_solve_reg) * pn
                rhs_eff = pn @ rhs
            else:
                gb = torch.einsum("ni,nk,nj->kij", h_b64, wb_b, h_b64)
                lhs = gs + float(lam_val or 0.0) * gb + float(cfg.adapter_solve_reg) * eye_r.unsqueeze(0)
                rhs_eff = rhs

            sol, info = torch.linalg.solve_ex(lhs, rhs_eff, check_errors=False)
            sol_fin = torch.isfinite(sol).all()
            sol_clean = torch.where(sol_fin, sol, torch.zeros_like(sol))
            # B04 & R2-02: Coordinate-independent SPD + spectral condition check via `cholesky_ex` +
            # `solve_triangular(L, I)` (`tr(A) * ||L^{-1}||_F^2 = tr(A) * tr(A^{-1}) >= kappa_2(A)`!)
            lhs_sym = 0.5 * (lhs + lhs.transpose(-1, -2))
            sym_err = (lhs - lhs.transpose(-1, -2)).abs().amax(dim=(1, 2))
            lhs_sc = lhs.abs().amax(dim=(1, 2)).clamp_min(1e-300)
            l_fac, chol_info = torch.linalg.cholesky_ex(lhs_sym, check_errors=False)
            l_diag = torch.diagonal(l_fac, dim1=-2, dim2=-1)
            chol_basic_ok = (
                (chol_info == 0).all()
                & torch.isfinite(l_fac).all()
                & (sym_err <= 1e-8 * lhs_sc).all()
                & (l_diag.amin() > 0.0)
            )
            eye_blk = eye_r.unsqueeze(0).expand_as(l_fac)
            l_safe = torch.where(chol_basic_ok, l_fac, eye_blk)
            l_inv = torch.linalg.solve_triangular(l_safe, eye_blk, upper=False)
            tr_a = torch.diagonal(lhs_sym, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
            tr_ainv = l_inv.square().sum(dim=(1, 2))
            cond_ok = (
                torch.isfinite(l_inv).all()
                & torch.isfinite(tr_ainv).all()
                & (tr_a * tr_ainv <= 1e10 * float(r * r)).all()
            )
            spd_ok = chol_basic_ok & cond_ok
            res_k = (lhs @ sol_clean - rhs_eff).abs().amax(dim=(1, 2))
            rhs_k = rhs_eff.abs().amax(dim=(1, 2))
            lhs_k = lhs.abs().amax(dim=(1, 2))
            sol_k = sol_clean.abs().amax(dim=(1, 2))
            tol_ok = torch.where(
                rhs_k == 0.0,
                (res_k <= 1e-12) & (sol_k == 0.0),
                (res_k <= float(cfg.solve_tol) * rhs_k.clamp_min(1e-300))
                & ((lhs_k * sol_k) <= 1e12 * rhs_k.clamp_min(1e-300)),
            ).all()
            blk_ok = spd_ok & (info == 0).all() & sol_fin & tol_ok
            ok_all = ok_all & blk_ok
            max_res = torch.maximum(max_res, torch.where(sol_fin, res_k.amax(), torch.full((), torch.inf, device=dev, dtype=torch.float64)))
            c_blk = (p_null.unsqueeze(0) @ sol_clean if use_null else sol_clean).squeeze(-1).transpose(0, 1)  # [r, blk]
            c_blocks.append(c_blk)

        c64 = torch.cat(c_blocks, dim=1)  # [r, K]
        c_dep = c64.to(dep_dt)
        ok_all = ok_all & torch.isfinite(c_dep).all()
        return torch.where(ok_all, c_dep, torch.zeros_like(c_dep)), ok_all, max_res

    sorted_lambdas = tuple(sorted(float(x) for x in cfg.adapter_lambda_grid))
    candidates: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
    max_solve_res = torch.maximum(res_w, res_d)

    c_null, ok_null, res_null = _solve_chunked_candidates(None, use_null=True)
    base_null_delta = (h_fit_dep[n_skill_fit:] @ c_null).abs().amax()
    ker_b_strict_ok = (
        ok_null & (base_null_delta == 0.0) & (cfg.adapter_nullspace_tol == 0.0) & (cfg.adapter_solve_reg == 0.0)
    )
    candidates.append(("approx_ker_B_protected", c_null, ok_null & ev_ids_ok))
    max_solve_res = torch.maximum(max_solve_res, res_null)

    pareto_all_ok = torch.ones((), device=dev, dtype=torch.bool)
    for lam in sorted_lambdas:
        c_l, ok_l, res_l = _solve_chunked_candidates(lam, use_null=False)
        pareto_all_ok = pareto_all_ok & ok_l
        candidates.append((f"pareto_lam_{lam:g}", c_l, ok_l & ev_ids_ok))
        max_solve_res = torch.maximum(max_solve_res, res_l)

    # Deployed-precision validation selection with atomic zero rollback (pure device!)
    inc_val_sk = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], s_logits_val[:n_skill_val])
    adapter = usp73.SkillPortAdapterV73(
        d_b, r, target_event_ids.to(device=dev), vocab_size=target_vocab_size, device=dev, dtype=dep_dt
    )
    adapter.u_proj.copy_(u_proj)

    sk_list: List[torch.Tensor] = []
    bk_list: List[torch.Tensor] = []
    sh_list: List[torch.Tensor] = []
    fl_list: List[torch.Tensor] = []
    c_stack: List[torch.Tensor] = []
    for _, c_mat, c_ok in candidates:
        adapter.c_head.copy_(c_mat)
        cand_val = adapter.apply_to_event_logits(x_target_val, s_logits_val)
        sc_s = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], cand_val[:n_skill_val])
        sc_b = usp73.score_event_logits_f64(s_logits_val[n_skill_val:], cand_val[n_skill_val:])
        fin_ok = (
            torch.isfinite(sc_s["kl"]) & torch.isfinite(sc_s["lower"]) & torch.isfinite(sc_s["upper"])
            & torch.isfinite(sc_b["kl"]) & torch.isfinite(sc_b["lower"]) & torch.isfinite(sc_b["upper"])
        )
        sw_ok = (
            (sc_s["lower"] <= sc_s["kl"]) & (sc_s["kl"] <= sc_s["upper"])
            & (sc_b["lower"] <= sc_b["kl"]) & (sc_b["kl"] <= sc_b["upper"])
        )
        sk_list.append(sc_s["kl"])
        bk_list.append(sc_b["kl"])
        sh_list.append(sc_b["shift_equivalent"])
        fl_list.append(c_ok & fin_ok & sw_ok)
        c_stack.append(c_mat)

    sk_t = torch.stack(sk_list)
    bk_t = torch.stack(bk_list)
    sh_t = torch.stack(sh_list)
    fl_t = torch.stack(fl_list)
    all_c = torch.stack(c_stack)

    achieved_drop = inc_val_sk["kl"] - sk_t
    if cfg.adapter_min_skill_kl_drop > 0.0:
        skill_ok = torch.isfinite(achieved_drop) & (achieved_drop >= float(cfg.adapter_min_skill_kl_drop)) & (sk_t < inc_val_sk["kl"])
    else:
        skill_ok = torch.isfinite(achieved_drop) & (achieved_drop >= 0.0)
    if cfg.adapter_max_base_kl_budget == 0.0:
        base_ok = (bk_t == 0.0) & (sh_t >= 0.5)
    else:
        base_ok = bk_t <= float(cfg.adapter_max_base_kl_budget)

    # R3-01: Gate acceptance on ALL certification flags (`ok_null`, `pareto_all_ok`, `ok_align`, `ok_hb`,
    # `ev_ids_ok`, finite `max_solve_res`) so an uncertified adapter can NEVER be committed!
    acc_mask = (
        fl_t
        & skill_ok
        & base_ok
        & ev_ids_ok
        & ok_align
        & ok_hb
        & ok_null
        & pareto_all_ok
        & torch.isfinite(max_solve_res)
    )
    cost = torch.where(acc_mask, sk_t, torch.full_like(sk_t, torch.inf))
    best_idx = cost.argmin().reshape(1)
    any_acc = acc_mask.any()

    u_commit = torch.where(any_acc, u_proj, torch.zeros_like(u_proj))
    c_commit = torch.where(any_acc, all_c.index_select(0, best_idx)[0], torch.zeros_like(all_c[0]))
    adapter.u_proj.copy_(u_commit)
    adapter.c_head.copy_(c_commit)

    # Committed evaluation on val & held-out test splits
    val_post = adapter.apply_to_event_logits(x_target_val, s_logits_val)
    val_sk_post = usp73.score_event_logits_f64(t_logits_val[:n_skill_val], val_post[:n_skill_val])
    val_ba_post = usp73.score_event_logits_f64(s_logits_val[n_skill_val:], val_post[n_skill_val:])

    tst_sk_pre = usp73.score_event_logits_f64(t_logits_test[:n_skill_test], s_logits_test[:n_skill_test])
    tst_post = adapter.apply_to_event_logits(x_target_test, s_logits_test)
    tst_sk_post = usp73.score_event_logits_f64(t_logits_test[:n_skill_test], tst_post[:n_skill_test])
    tst_ba_post = usp73.score_event_logits_f64(s_logits_test[n_skill_test:], tst_post[n_skill_test:])

    summary_keys = (
        "accepted",
        "selected_candidate_idx",
        "event_ids_valid",
        "align_ok",
        "nullspace_ok",
        "pareto_all_ok",
        "ker_b_strict_verified",
        "solver_residual",
        "val_skill_kl_pre",
        "val_skill_kl_post",
        "val_skill_lower",
        "val_skill_upper",
        "val_base_kl_post",
        "val_base_lower",
        "val_base_upper",
        "val_base_shift_equivalent",
        "test_skill_kl_pre",
        "test_skill_kl_post",
        "test_skill_lower",
        "test_skill_upper",
        "test_base_kl_post",
        "test_base_lower",
        "test_base_upper",
    )
    device_summary = torch.stack(
        [
            any_acc.to(torch.float64),
            best_idx[0].to(torch.float64),
            ev_ids_ok.to(torch.float64),
            ok_align.to(torch.float64),
            ok_null.to(torch.float64),
            pareto_all_ok.to(torch.float64),
            ker_b_strict_ok.to(torch.float64),
            max_solve_res,
            inc_val_sk["kl"],
            val_sk_post["kl"],
            val_sk_post["lower"],
            val_sk_post["upper"],
            val_ba_post["kl"],
            val_ba_post["lower"],
            val_ba_post["upper"],
            val_ba_post["shift_equivalent"],
            tst_sk_pre["kl"],
            tst_sk_post["kl"],
            tst_sk_post["lower"],
            tst_sk_post["upper"],
            tst_ba_post["kl"],
            tst_ba_post["lower"],
            tst_ba_post["upper"],
        ]
    )
    return {
        "adapter": adapter,
        "device_summary": device_summary,
        "summary_keys": summary_keys,
        "candidate_names": tuple(name for name, _, _ in candidates),
        "adapter_params": int(adapter.u_proj.numel() + adapter.c_head.numel()),
        "deployed_dtype": str(adapter.u_proj.dtype),
    }


def export_large_k_adapter_metrics_v73(
    raw_res: Mapping[str, Any],
    cfg: RealCodePortConfigV73,
) -> Dict[str, Any]:
    """Single post-pipeline host readout for `fit_large_k_shared_code_adapter_v73`."""
    vals = [float(x) for x in raw_res["device_summary"].detach().to("cpu").tolist()]
    keys = raw_res["summary_keys"]
    m: Dict[str, Any] = {}
    all_fin = True
    for k, v in zip(keys, vals):
        if not math.isfinite(v):
            all_fin = False
            m[k] = None
        else:
            m[k] = v

    accepted = bool(m["accepted"] is not None and m["accepted"] >= 0.5)
    cand_names = raw_res["candidate_names"]
    if accepted and m["selected_candidate_idx"] is not None:
        idx = int(round(m["selected_candidate_idx"]))
        if idx == 0:
            strict = bool(
                m["ker_b_strict_verified"] is not None
                and m["ker_b_strict_verified"] >= 0.5
                and m["val_base_kl_post"] == 0.0
                and m["val_base_shift_equivalent"] is not None
                and m["val_base_shift_equivalent"] >= 0.5
                and cfg.adapter_nullspace_tol == 0.0
                and cfg.adapter_solve_reg == 0.0
            )
            m["selected_candidate_name"] = "ker_B_protected" if strict else "approx_ker_B_protected"
        elif 0 <= idx < len(cand_names):
            m["selected_candidate_name"] = cand_names[idx]
        else:
            m["selected_candidate_name"] = "unknown"
    else:
        m["selected_candidate_name"] = "incumbent_zero_rollback"

    sw_ok = bool(
        all_fin
        and m["val_skill_lower"] <= m["val_skill_kl_post"] <= m["val_skill_upper"]
        and m["val_base_lower"] <= m["val_base_kl_post"] <= m["val_base_upper"]
        and m["test_skill_lower"] <= m["test_skill_kl_post"] <= m["test_skill_upper"]
        and m["test_base_lower"] <= m["test_base_kl_post"] <= m["test_base_upper"]
    )
    num_ok = bool(
        all_fin
        and m["event_ids_valid"] >= 0.5
        and m["align_ok"] >= 0.5
        and m["nullspace_ok"] >= 0.5
        and m["pareto_all_ok"] >= 0.5
    )
    if accepted and all_fin:
        drop_ok = bool((m["val_skill_kl_pre"] - m["val_skill_kl_post"]) >= cfg.adapter_min_skill_kl_drop)
        budget_ok = bool(
            (m["val_base_kl_post"] == 0.0 and m["val_base_shift_equivalent"] >= 0.5)
            if cfg.adapter_max_base_kl_budget == 0.0
            else (m["val_base_kl_post"] <= cfg.adapter_max_base_kl_budget)
        )
    else:
        drop_ok = not accepted
        budget_ok = bool(all_fin and m["val_base_kl_post"] == 0.0)

    m["all_metrics_finite"] = all_fin
    m["adapter_params"] = int(raw_res["adapter_params"])
    m["deployed_dtype"] = str(raw_res["deployed_dtype"])
    m["certificate_valid"] = bool(num_ok and sw_ok and drop_ok and budget_ok)
    return m


# =============================================================================
# 6. Metric 3 — Isolated, Resource-Limited Python Unit-Test Sandbox & MBPP Eval
# =============================================================================


def _should_stop_mbpp_generation(tokenizer: Any, gen_ids: Sequence[int]) -> bool:
    """Boundary detector for greedy MBPP decoding (R2-05):
    - Stops on `\\nassert ` or `\\nif __name__` in recent tail.
    - Stops on markdown fence ` ``` ` ONLY when it is a CLOSING fence (`count >= 2` OR
      `count == 1` with non-whitespace code BEFORE the fence); NEVER truncates an opening
      `\\n```python\\n` fence before the solution body is emitted!"""
    if len(gen_ids) < 8:
        return False
    full_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    tail = full_text[-96:]
    if ("\nassert " in tail) or ("\nif __name__" in tail):
        return True
    fence_count = full_text.count("```")
    if fence_count >= 2:
        return True
    if fence_count == 1:
        before_fence = full_text.split("```", 1)[0]
        if len(before_fence.strip()) > 0:
            return True
    return False


def extract_python_completion_v73(prompt_prefix: str, generated_text: str) -> str:
    """Cleanly extract a single Python function/solution completion from raw greedy output (B09/R2-05):
    - Properly parses BOTH opening markdown fences (` ```python\\n...\\n``` `) AND closing fences
      without discarding valid fenced solutions!
    - Truncates at multi-turn/test boundaries (`assert `, `if __name__`, `# Test`, top-level `def`/`class`).
    - Handles repeated `def <name>(...):` headers cleanly — INCLUDING one-line implementations
      (`def f(x): return x + 1`) and reformatted/annotated re-definitions — by replacing the
      trailing `def <name>...:` line of `prompt_prefix` rather than producing an empty header!"""
    text = generated_text
    if "```" in text:
        stripped_lead = text.lstrip()
        if stripped_lead.startswith("```"):
            # Strip opening fence header line (e.g. ```python or ```) and take body before closing ```
            nl_pos = stripped_lead.find("\n")
            after_open = stripped_lead[nl_pos + 1 :] if nl_pos != -1 else ""
            text = after_open.split("```", 1)[0]
        else:
            before_fence, rest = text.split("```", 1)
            if len(before_fence.strip()) == 0:
                nl_pos = rest.find("\n")
                after_open = rest[nl_pos + 1 :] if nl_pos != -1 else ""
                text = after_open.split("```", 1)[0]
            else:
                text = before_fence

    # Identify trailing `def <fn_name>(...):` header line in `prompt_prefix`
    prefix_lines = prompt_prefix.splitlines(keepends=True)
    def_line_idx: Optional[int] = None
    target_fn_name: Optional[str] = None
    for idx in range(len(prefix_lines) - 1, -1, -1):
        m_def = re.match(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prefix_lines[idx])
        if m_def is not None:
            def_line_idx = idx
            target_fn_name = m_def.group(1)
            break

    target_def_re = (
        re.compile(rf"^(?:async\s+)?def\s+{re.escape(target_fn_name)}\s*\(")
        if target_fn_name is not None
        else None
    )

    lines = text.splitlines()
    kept: List[str] = []
    redefines_target = False
    saw_indented_body = False
    for ln in lines:
        stripped = ln.strip()
        if ln.startswith(("assert ", "if __name__", "# Test", "# Example", "print(")):
            break
        is_top_level_def = (not ln.startswith((" ", "\t"))) and ln.startswith(("def ", "async def ", "class "))
        if is_top_level_def:
            if (
                (not redefines_target)
                and (not saw_indented_body)
                and target_def_re is not None
                and target_def_re.match(stripped) is not None
            ):
                redefines_target = True
                kept.append(ln)
                continue
            if len(kept) > 0:
                break
        if stripped and ln.startswith((" ", "\t")):
            saw_indented_body = True
        kept.append(ln)

    if redefines_target and def_line_idx is not None:
        base_prefix = "".join(prefix_lines[:def_line_idx])
        return base_prefix + "\n".join(kept) + "\n"
    return prompt_prefix + "\n".join(kept) + "\n"


def run_python_unittest_sandboxed_v73(
    candidate_code: str,
    test_assertions: Sequence[str],
    *,
    test_setup_code: str = "",
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
) -> Dict[str, Any]:
    """Execute `candidate_code` + `test_assertions` inside an isolated, timeout-bounded,
    resource-capped subprocess (`python -I -S -B`, no user site-packages, capped RAM/CPU/FSIZE,
    process-group kill on timeout).
    B10: Requires non-empty assertions, verifies compilability via `compile(..., 'exec')`
    (rejecting top-level `return 1`!), AND requires a per-run random sentinel printed AFTER all
    assertions complete (defeating `sys.exit(0)` / `os._exit(0)` false passes!)."""
    usp73._check_float(timeout_sec, "timeout_sec", min_val=0.05, strict_min=False)
    usp73._check_int(memory_mb, "memory_mb", min_val=32, max_val=16384)
    clean_asserts = [str(a) for a in test_assertions if isinstance(a, str) and len(a.strip()) > 0]
    if len(clean_asserts) == 0:
        raise ValueError("test_assertions must contain at least one non-empty assertion")

    # 1. Check non-empty Python syntax & compilability BEFORE spawning subprocess (catches top-level `return`!)
    if not isinstance(candidate_code, str) or len(candidate_code.strip()) == 0:
        return {
            "syntax_valid": False,
            "passed": False,
            "timed_out": False,
            "error_type": "EmptyCode",
            "error_msg": "Candidate code is empty",
            "elapsed_sec": 0.0,
        }
    try:
        compile(candidate_code, "<candidate>", "exec")
        syntax_valid = True
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "passed": False,
            "timed_out": False,
            "error_type": "SyntaxError",
            "error_msg": f"{exc.msg} (line {exc.lineno})",
            "elapsed_sec": 0.0,
        }

    sentinel = f"__CHORD_SANDBOX_PASS_{secrets.token_hex(12)}__"
    test_block = "\n".join(clean_asserts)
    # R2-06: Prefix sentinel with `\n` so candidate `print(..., end=" ")` never fuses onto the sentinel line!
    full_script = f"{test_setup_code}\n{candidate_code}\n{test_block}\nprint('\\n' + {sentinel!r}, flush=True)\n"
    mem_bytes = int(memory_mb) * 1024 * 1024
    cpu_sec = max(1, int(math.ceil(timeout_sec)) + 1)

    def _set_sandbox_limits() -> None:
        os.setsid()
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        except (ValueError, OSError):
            pass

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="chord_py_sandbox_") as tmpdir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-c", full_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmpdir,
            env={"PYTHONHASHSEED": "0", "PATH": ""},
            text=True,
            preexec_fn=_set_sandbox_limits,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
            elapsed = time.perf_counter() - t0
            out_lines = [ln.strip() for ln in stdout.splitlines()]
            if proc.returncode == 0 and sentinel in out_lines:
                return {
                    "syntax_valid": syntax_valid,
                    "passed": True,
                    "timed_out": False,
                    "error_type": None,
                    "error_msg": None,
                    "elapsed_sec": elapsed,
                }
            if proc.returncode == 0:
                return {
                    "syntax_valid": syntax_valid,
                    "passed": False,
                    "timed_out": False,
                    "error_type": "EarlyExitWithoutSentinel",
                    "error_msg": "Subprocess exited 0 before completing test assertions",
                    "elapsed_sec": elapsed,
                }
            err_lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            last_err = err_lines[-1] if err_lines else f"exit_code={proc.returncode}"
            err_type = last_err.split(":", 1)[0].strip() if ":" in last_err else last_err.split()[0].strip()
            return {
                "syntax_valid": syntax_valid,
                "passed": False,
                "timed_out": False,
                "error_type": err_type[:64],
                "error_msg": last_err[:240],
                "elapsed_sec": elapsed,
            }
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return {
                "syntax_valid": syntax_valid,
                "passed": False,
                "timed_out": True,
                "error_type": "TimeoutExpired",
                "error_msg": f"Exceeded {timeout_sec}s sandbox timeout",
                "elapsed_sec": time.perf_counter() - t0,
            }


def summarize_problem_flips_v73(
    base_results: Sequence[Mapping[str, Any]],
    ported_results: Sequence[Mapping[str, Any]],
    teacher_results: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute exact pass@1 %, syntax_valid %, timeout counts, and problem-flip table comparing
    `Base Target` vs `Ported Target (0 grad steps)` (and optional `Source Teacher`),
    keyed deterministically by `task_id` (invariant to row ordering, validating teacher length)."""
    n_probs = len(base_results)
    if n_probs == 0 or len(ported_results) != n_probs:
        raise ValueError("base_results and ported_results must be non-empty and have equal length")
    if teacher_results is not None and len(teacher_results) != n_probs:
        raise ValueError(f"teacher_results length ({len(teacher_results)}) != base_results length ({n_probs})")

    def _index_by_task_id(rows: Sequence[Mapping[str, Any]], label: str) -> Tuple[List[Any], Dict[Any, Mapping[str, Any]]]:
        order: List[Any] = []
        mapping: Dict[Any, Mapping[str, Any]] = {}
        for idx, r in enumerate(rows):
            tid = r.get("task_id", idx)
            if tid in mapping:
                raise ValueError(f"Duplicate task_id {tid!r} in {label}")
            order.append(tid)
            mapping[tid] = r
        return order, mapping

    base_order, base_map = _index_by_task_id(base_results, "base_results")
    _, port_map = _index_by_task_id(ported_results, "ported_results")
    if set(base_map.keys()) != set(port_map.keys()):
        raise ValueError("base_results and ported_results must cover identical task_id sets")
    if teacher_results is not None:
        _, teach_map = _index_by_task_id(teacher_results, "teacher_results")
        if set(teach_map.keys()) != set(base_map.keys()):
            raise ValueError("teacher_results task_id set does not match base_results")

    def _agg(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n_pass = sum(1 for r in rows if bool(r["passed"]))
        n_syn = sum(1 for r in rows if bool(r["syntax_valid"]))
        n_to = sum(1 for r in rows if bool(r["timed_out"]))
        return {
            "num_problems": len(rows),
            "passed": n_pass,
            "pass_at_1_pct": 100.0 * float(n_pass) / float(len(rows)),
            "syntax_valid": n_syn,
            "syntax_valid_pct": 100.0 * float(n_syn) / float(len(rows)),
            "timeouts": n_to,
        }

    flips_gain: List[Dict[str, Any]] = []
    flips_loss: List[Dict[str, Any]] = []
    both_pass = 0
    both_fail = 0
    for tid in base_order:
        b_r = base_map[tid]
        p_r = port_map[tid]
        bp, pp = bool(b_r["passed"]), bool(p_r["passed"])
        if bp and pp:
            both_pass += 1
        elif (not bp) and pp:
            flips_gain.append(
                {
                    "task_id": tid,
                    "base_error": b_r.get("error_type"),
                    "base_code_head": str(b_r.get("code", ""))[:180],
                    "ported_code_head": str(p_r.get("code", ""))[:180],
                }
            )
        elif bp and (not pp):
            flips_loss.append(
                {
                    "task_id": tid,
                    "ported_error": p_r.get("error_type"),
                    "base_code_head": str(b_r.get("code", ""))[:180],
                    "ported_code_head": str(p_r.get("code", ""))[:180],
                }
            )
        else:
            both_fail += 1

    base_agg = _agg(base_results)
    port_agg = _agg(ported_results)
    out: Dict[str, Any] = {
        "base_target": base_agg,
        "ported_target": port_agg,
        "delta_pass_at_1_pct": port_agg["pass_at_1_pct"] - base_agg["pass_at_1_pct"],
        "flip_table": {
            "both_pass": both_pass,
            "base_fail_ported_pass": len(flips_gain),
            "base_pass_ported_fail": len(flips_loss),
            "both_fail": both_fail,
            "gained_problems": flips_gain[:20],
            "regressed_problems": flips_loss[:20],
        },
    }
    if teacher_results is not None:
        out["source_teacher"] = _agg(teacher_results)
    return out


# =============================================================================
# 7. Real Dataset Loaders (MBPP + WikiText + Python Code Prefixes) & Live CLI
# =============================================================================


def _slice_code_prefixes(
    code_texts: Sequence[str],
    max_prefixes: int,
    seed: int,
    *,
    exclude_prefixes: Optional[set] = None,
) -> List[str]:
    """Deterministically slice real Python code documents (seeded order!) at statement/line
    boundaries into unique prefix strings strictly disjoint from `exclude_prefixes` (B11)."""
    indices = list(range(len(code_texts)))
    random.Random(int(seed)).shuffle(indices)
    prefixes: List[str] = []
    seen = set(exclude_prefixes) if exclude_prefixes is not None else set()
    for idx in indices:
        doc = code_texts[idx]
        lines = [ln for ln in doc.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        for frac in (0.35, 0.6, 0.8):
            cut_l = max(1, min(len(lines) - 1, int(len(lines) * frac)))
            p_str = "\n".join(lines[:cut_l]) + "\n"
            if len(p_str) >= 16 and p_str not in seen:
                seen.add(p_str)
                prefixes.append(p_str)
                if len(prefixes) >= max_prefixes:
                    return prefixes
    return prefixes


def _slice_prose_prefixes(
    prose_texts: Sequence[str],
    max_prefixes: int,
    *,
    seed: int = 20260703,
    exclude_prefixes: Optional[set] = None,
) -> List[str]:
    """Deterministically slice real English prose paragraphs into unique prefix strings strictly
    disjoint from `exclude_prefixes` (B11)."""
    indices = list(range(len(prose_texts)))
    random.Random(int(seed)).shuffle(indices)
    prefixes: List[str] = []
    seen = set(exclude_prefixes) if exclude_prefixes is not None else set()
    for idx in indices:
        doc = prose_texts[idx]
        words = doc.strip().split()
        if len(words) < 16:
            continue
        for cut_w in (12, 24, 36):
            if cut_w >= len(words):
                continue
            p_str = " ".join(words[:cut_w])
            if p_str not in seen:
                seen.add(p_str)
                prefixes.append(p_str)
                if len(prefixes) >= max_prefixes:
                    return prefixes
    return prefixes


def _extract_signature_header_only(ref_code: str) -> str:
    """Extract ONLY the `def name(args):` signature header without leaking any inline one-line
    implementation body (B09: `def f(x): return x + 1` -> `def f(x):`)!"""
    try:
        tree = ast.parse(ref_code)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args_src = ast.unparse(node.args)
                ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
                return f"{prefix} {node.name}({args_src}){ret_src}:"
    except SyntaxError:
        pass
    # Fallback bracket-aware colon search on the first `def ` line
    for ln in ref_code.splitlines():
        s = ln.lstrip()
        if s.startswith(("def ", "async def ")):
            depth = 0
            in_q: Optional[str] = None
            for i, ch in enumerate(s):
                if in_q is not None:
                    if ch == in_q and (i == 0 or s[i - 1] != "\\"):
                        in_q = None
                    continue
                if ch in ("'", '"'):
                    in_q = ch
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
                elif ch == ":" and depth == 0:
                    return s[: i + 1].rstrip()
            return s.rstrip()
    return "def solve(*args):"


def _normalize_mbpp_test_setup(task: Mapping[str, Any]) -> str:
    """Normalize BOTH full MBPP (`test_setup_code`) AND sanitized MBPP (`test_imports`) into
    a single setup-code string (B08)."""
    parts: List[str] = []
    raw_imports = task.get("test_imports", None)
    if isinstance(raw_imports, str) and raw_imports.strip():
        parts.append(raw_imports.strip())
    elif isinstance(raw_imports, (list, tuple)):
        for imp in raw_imports:
            if isinstance(imp, str) and imp.strip():
                parts.append(imp.strip())
    raw_setup = task.get("test_setup_code", None)
    if isinstance(raw_setup, str) and raw_setup.strip():
        parts.append(raw_setup.strip())
    return "\n".join(parts)


def _format_mbpp_prompt(task: Mapping[str, Any]) -> Tuple[str, str]:
    """Build a deterministic zero-shot Python completion prompt + leak-free function signature
    header from an MBPP problem row (works identically across `sanitized` and `full` schemas, B09)."""
    prompt_text = str(task.get("prompt") or task.get("text") or "").strip()
    ref_code = str(task.get("code", "")).strip()
    sig_line = _extract_signature_header_only(ref_code)
    test_list = list(task.get("test_list", ()))
    example_hint = f"# Example: {test_list[0]}\n" if len(test_list) > 0 else ""
    header = f'"""{prompt_text}"""\n{example_hint}{sig_line}\n'
    return header, sig_line


def _tokenize_prompt_list(
    tokenizer: Any,
    prompts: Sequence[str],
    max_len: int = 256,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    out: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)
        inp = enc["input_ids"]
        if inp.ndim != 2 or int(inp.shape[1]) < 1:
            continue
        out.append((inp, enc.get("attention_mask", None)))
    return out


def _tokenize_prompt_pair_aligned(
    tok_source: Any,
    tok_target: Any,
    prompts: Sequence[str],
    *,
    max_len: int = 256,
    exclude_prompts: Optional[set] = None,
    exclude_src_ids: Optional[set] = None,
    exclude_tgt_ids: Optional[set] = None,
) -> Tuple[List[Tuple[torch.Tensor, Optional[torch.Tensor]]], List[Tuple[torch.Tensor, Optional[torch.Tensor]]], List[str]]:
    """Tokenize `prompts` jointly for BOTH `tok_source` and `tok_target`, trimming any over-long
    prompt on the shared text string BEFORE tokenizing so BOTH tokenizers ALWAYS end at the EXACT
    same textual endpoint without independent token-length desynchronization (B11/R2-04/R3-03),
    AND enforcing post-truncation + post-normalization (e.g. Unicode NFC!) uniqueness and cross-split
    exclusion across BOTH decoded strings AND final source/target token-ID sequences!"""
    src_out: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    tgt_out: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    kept_prompts: List[str] = []
    seen = set(exclude_prompts) if exclude_prompts is not None else set()
    seen_src = set(exclude_src_ids) if exclude_src_ids is not None else set()
    seen_tgt = set(exclude_tgt_ids) if exclude_tgt_ids is not None else set()

    for p in prompts:
        if not p:
            continue
        # Binary-search longest shared prefix whose token length <= max_len in BOTH tokenizers
        cand = p
        ids_a = tok_source.encode(cand, add_special_tokens=False)
        ids_b = tok_target.encode(cand, add_special_tokens=False)
        if len(ids_a) > max_len or len(ids_b) > max_len:
            lo_c, hi_c = 1, len(cand)
            best_c = ""
            while lo_c <= hi_c:
                mid = (lo_c + hi_c) // 2
                sub = cand[:mid]
                if len(tok_source.encode(sub, add_special_tokens=False)) <= max_len and len(
                    tok_target.encode(sub, add_special_tokens=False)
                ) <= max_len:
                    best_c = sub
                    lo_c = mid + 1
                else:
                    hi_c = mid - 1
            cand = best_c
            if not cand:
                continue
        if cand in seen:
            continue
        enc_a = tok_source(cand, return_tensors="pt", add_special_tokens=False)
        enc_b = tok_target(cand, return_tensors="pt", add_special_tokens=False)
        inp_a, inp_b = enc_a["input_ids"], enc_b["input_ids"]
        if (
            inp_a.ndim != 2
            or inp_b.ndim != 2
            or int(inp_a.shape[1]) < 1
            or int(inp_b.shape[1]) < 1
            or int(inp_a.shape[1]) > max_len
            or int(inp_b.shape[1]) > max_len
        ):
            continue
        src_key = tuple(int(x) for x in inp_a[0].tolist())
        tgt_key = tuple(int(x) for x in inp_b[0].tolist())
        if src_key in seen_src or tgt_key in seen_tgt:
            continue
        seen.add(cand)
        seen_src.add(src_key)
        seen_tgt.add(tgt_key)
        src_out.append((inp_a, enc_a.get("attention_mask", None)))
        tgt_out.append((inp_b, enc_b.get("attention_mask", None)))
        kept_prompts.append(cand)
    return src_out, tgt_out, kept_prompts


def _pack_token_batches(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    seq_len: int = 256,
    target_tokens: int = 32768,
) -> List[torch.Tensor]:
    """Pack real token streams into `[1, seq_len]` batches plus an optional final partial tail
    batch (`>= 2` tokens) so usable next-token predictions reach `target_tokens` whenever the
    corpus supplies `n_full * seq_len + (rem_preds + 1 if rem_preds > 0 else 0)` tokens (B12/R2-07)."""
    usp73._check_int(seq_len, "seq_len", min_val=2)
    usp73._check_int(target_tokens, "target_tokens", min_val=1)
    n_full = target_tokens // (seq_len - 1)
    rem_preds = target_tokens % (seq_len - 1)
    raw_tokens_needed = n_full * seq_len + ((rem_preds + 1) if rem_preds > 0 else 0)

    buf: List[int] = []
    for txt in texts:
        if not txt or not txt.strip():
            continue
        buf.extend(int(t) for t in tokenizer.encode(txt, add_special_tokens=False))
        if len(buf) >= raw_tokens_needed:
            break

    batches: List[torch.Tensor] = []
    emitted_preds = 0
    pos = 0
    while pos + seq_len <= len(buf) and emitted_preds + (seq_len - 1) <= target_tokens:
        batches.append(torch.tensor([buf[pos : pos + seq_len]], dtype=torch.int64))
        pos += seq_len
        emitted_preds += seq_len - 1
    if emitted_preds < target_tokens and (len(buf) - pos) >= 2:
        need_toks = min(len(buf) - pos, seq_len, (target_tokens - emitted_preds) + 1)
        if need_toks >= 2:
            batches.append(torch.tensor([buf[pos : pos + need_toks]], dtype=torch.int64))
    return batches


@torch.no_grad()
def evaluate_mbpp_functional_v73(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    adapter: Optional[usp73.SkillPortAdapterV73] = None,
    max_new_tokens: int = 256,
    timeout_sec: float = 2.0,
    memory_mb: int = 512,
    vocab_chunk_size: int = 4096,
) -> List[Dict[str, Any]]:
    """Run deterministic chunked `< V` greedy decoding + sandboxed unit-test execution across
    a sequence of MBPP tasks (B03, B07, B08, B09, B10)."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0]) if len(eos_id) > 0 else None
    elif eos_id is not None:
        eos_id = int(eos_id)

    results: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        header, _ = _format_mbpp_prompt(task)
        enc = tokenizer(header, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc["input_ids"]

        def _stop_on_boundary(gen_ids: List[int]) -> bool:
            return _should_stop_mbpp_generation(tokenizer, gen_ids)

        dec = greedy_decode_chunked_v73(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            adapter=adapter,
            eos_token_id=eos_id,
            stop_fn=_stop_on_boundary,
            sync_early_stop=True,
            return_details=True,
            vocab_chunk_size=vocab_chunk_size,
        )
        valid_seq = bool(dec["valid"][0].item())
        seq_len_emitted = int(dec["lengths"][0].item())
        if not valid_seq:
            results.append(
                {
                    "task_id": task.get("task_id", idx),
                    "code": header,
                    "syntax_valid": False,
                    "passed": False,
                    "timed_out": False,
                    "error_type": "NonfiniteDecodeLogits",
                    "error_msg": "Nonfinite logits encountered during chunked greedy decoding",
                    "elapsed_sec": 0.0,
                }
            )
            continue
        emitted_ids = [t for t in dec["tokens"][0, :seq_len_emitted].detach().to("cpu").tolist() if t >= 0]
        gen_str = tokenizer.decode(emitted_ids, skip_special_tokens=True)
        cand_code = extract_python_completion_v73(header, gen_str)
        test_list = list(task.get("test_list", ()))
        setup_code = _normalize_mbpp_test_setup(task)
        sb = run_python_unittest_sandboxed_v73(
            cand_code,
            test_list,
            test_setup_code=setup_code,
            timeout_sec=timeout_sec,
            memory_mb=memory_mb,
        )
        results.append(
            {
                "task_id": task.get("task_id", idx),
                "code": cand_code,
                **sb,
            }
        )
    return results


def _select_live_cuda_dtype(dev: torch.device) -> torch.dtype:
    """Select hardware-supported live deployment dtype (B16/R2-11):
    Native BF16 ONLY on sm_80+ (L4/A100/H100) with non-emulated BF16 support;
    FP16 on pre-Ampere Turing T4 (cc 7.5); FP32 on CPU."""
    if dev.type != "cuda":
        return torch.float32
    cap_fn = getattr(torch.cuda, "get_device_capability", None)
    if not callable(cap_fn):
        return torch.float16
    try:
        major, _ = cap_fn(dev)
    except Exception:
        return torch.float16
    if int(major) < 8:
        return torch.float16
    bf16_check = getattr(torch.cuda, "is_bf16_supported", None)
    if callable(bf16_check):
        try:
            if bool(bf16_check(including_emulation=False)):
                return torch.bfloat16
        except TypeError:
            if bool(bf16_check()):
                return torch.bfloat16
    return torch.float16


def _ur12_tolerance_for_dtype(
    dtype: torch.dtype,
    full_kl: float,
    event_kl: Optional[float],
) -> float:
    """Dtype-aware UR12 full-vocab vs event-space KL parity tolerance (R2-09):
    FP64 -> 1e-10, FP32 -> 1e-6, BF16/FP16 -> 1e-5, scaled by max(1, |full_kl|, |event_kl|)."""
    if dtype == torch.float64:
        base_tol = 1e-10
    elif dtype == torch.float32:
        base_tol = 1e-6
    else:
        base_tol = 1e-5
    scale = max(
        1.0,
        abs(full_kl) if math.isfinite(full_kl) else 1.0,
        abs(event_kl) if (event_kl is not None and math.isfinite(event_kl)) else 1.0,
    )
    return base_tol * scale


def _build_live_dataset_provenance(
    *,
    code_tokens: int,
    prose_tokens: int,
    code_docs: int,
    prose_docs: int,
) -> List[ev73.DatasetProvenanceV73]:
    """Construct schema-compliant `DatasetProvenanceV73` descriptors for live HF runs (R2-01)."""
    return [
        ev73.DatasetProvenanceV73(
            name="google-research-datasets/mbpp",
            split="full(train/validation/test)+sanitized(test)",
            domain="code",
            token_count=int(code_tokens),
            n_docs=int(code_docs),
        ),
        ev73.DatasetProvenanceV73(
            name="Salesforce/wikitext",
            split="wikitext-2-raw-v1(train/validation/test)",
            domain="prose",
            token_count=int(prose_tokens),
            n_docs=int(prose_docs),
        ),
    ]


@torch.no_grad()
def _run_live_hf_real_code_port(
    source_hf: str,
    target_hf: str,
    *,
    cfg: RealCodePortConfigV73,
    n_fit: int = 128,
    n_val: int = 64,
    n_test: int = 64,
    n_mbpp_eval: int = 50,
    eval_ppl_tokens: int = 32768,
    output_json: Optional[str] = None,
    seed: int = 20260703,
) -> Dict[str, Any]:
    """Run live cross-architecture real multi-token Python code skill porting on CUDA/L4/T4
    under `@torch.no_grad()`: exact shared BPE bijection + Stage 1 multi-layer protected FFN
    graft + Stage 2 large-K protected shared-code-vocab adapter + enforced UR12 gate (B13) +
    strictly disjoint Held-Out Code PPL + WikiText Prose PPL + MBPP pass@1!"""
    source_hf = usp73._validate_model_locator(source_hf, "source_hf")
    target_hf = usp73._validate_model_locator(target_hf, "target_hf")
    usp73._check_int(n_fit, "n_fit", min_val=4, max_val=10000)
    usp73._check_int(n_val, "n_val", min_val=4, max_val=10000)
    usp73._check_int(n_test, "n_test", min_val=4, max_val=10000)
    usp73._check_int(n_mbpp_eval, "n_mbpp_eval", min_val=1, max_val=500)
    usp73._check_int(eval_ppl_tokens, "eval_ppl_tokens", min_val=512, max_val=1000000)
    usp73._check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    cfg.validate()

    from datasets import load_dataset  # type: ignore[import-untyped]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_dt = _select_live_cuda_dtype(dev)
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok_a = AutoTokenizer.from_pretrained(source_hf, trust_remote_code=False)
    tok_b = AutoTokenizer.from_pretrained(target_hf, trust_remote_code=False)
    mod_a = AutoModelForCausalLM.from_pretrained(source_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    mod_b = AutoModelForCausalLM.from_pretrained(target_hf, torch_dtype=load_dt, trust_remote_code=False).to(dev).eval()
    t_load = time.perf_counter() - t0

    w_a, _ = get_lm_head_weights_v73(mod_a)
    w_b, _ = get_lm_head_weights_v73(mod_b)
    v_a, d_a = int(w_a.shape[0]), int(w_a.shape[1])
    v_b, d_b = int(w_b.shape[0]), int(w_b.shape[1])
    cfg.validate(
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        target_hidden_size=d_b,
        target_num_layers=len(get_decoder_layers_v73(mod_b)),
    )

    # Load strictly disjoint real Python code (MBPP full train/val vs deduped test + sanitized test) & WikiText prose
    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "full", split="train"))
    mbpp_val = list(load_dataset("google-research-datasets/mbpp", "full", split="validation"))
    mbpp_full_test = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    mbpp_san_test = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))

    train_ids = {int(r["task_id"]) for r in mbpp_train}
    val_ids = {int(r["task_id"]) for r in mbpp_val}
    if not train_ids.isdisjoint(val_ids):
        raise RuntimeError("MBPP train and validation task_ids overlap")
    forbidden_test_ids = train_ids | val_ids

    # B11: Deduplicate sanitized MBPP test tasks by `task_id` while excluding train/val IDs
    mbpp_eval_tasks: List[Mapping[str, Any]] = []
    seen_eval_ids: set = set()
    for r in mbpp_san_test:
        tid = int(r["task_id"])
        if tid in forbidden_test_ids or tid in seen_eval_ids:
            continue
        seen_eval_ids.add(tid)
        mbpp_eval_tasks.append(r)
        if len(mbpp_eval_tasks) >= n_mbpp_eval:
            break
    if len(mbpp_eval_tasks) == 0:
        raise RuntimeError("No disjoint MBPP sanitized test tasks available")

    wt_train = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train") if len(str(r["text"]).strip()) > 80]
    wt_val = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation") if len(str(r["text"]).strip()) > 80]
    wt_test = [str(r["text"]) for r in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test") if len(str(r["text"]).strip()) > 80]

    code_train_docs = [str(r["code"]) for r in mbpp_train]
    code_val_docs = [str(r["code"]) for r in mbpp_val]
    seen_test_ids: set = set()
    code_test_docs: List[str] = []
    for r in mbpp_full_test + mbpp_san_test:
        tid = int(r["task_id"])
        if tid in forbidden_test_ids or tid in seen_test_ids:
            continue
        seen_test_ids.add(tid)
        code_test_docs.append(str(r["code"]))

    # Step 0: Exact 1-to-1 shared BPE token bijection ranked on Python code train split ONLY!
    bij = build_shared_vocab_bijection_v73(
        tok_a,
        tok_b,
        source_vocab_size=v_a,
        target_vocab_size=v_b,
        k_events=cfg.k_shared_code_tokens,
        code_corpus_texts=code_train_docs,
        device=dev,
    )
    ev_a = bij["source_event_ids"]
    ev_b = bij["target_event_ids"]

    # B11: Strictly disjoint cross-split prefixes AND identical decoded textual endpoints across tokenizers!
    code_fit_p = _slice_code_prefixes(code_train_docs, n_fit, seed)
    code_val_p = _slice_code_prefixes(code_val_docs, n_val, seed + 1, exclude_prefixes=set(code_fit_p))
    code_tst_p = _slice_code_prefixes(code_test_docs, n_test, seed + 2, exclude_prefixes=set(code_fit_p) | set(code_val_p))

    base_fit_p = _slice_prose_prefixes(wt_train, len(code_fit_p), seed=seed)
    base_val_p = _slice_prose_prefixes(wt_val, len(code_val_p), seed=seed + 1, exclude_prefixes=set(base_fit_p))
    base_tst_p = _slice_prose_prefixes(wt_test, len(code_tst_p), seed=seed + 2, exclude_prefixes=set(base_fit_p) | set(base_val_p))

    # R3-03: Track BOTH strings AND final source/target token-ID sequences across fit/val/test
    # so Unicode NFC/tokenizer normalization can NEVER create identical token-ID sequences across splits!
    used_prompts: set = set()
    used_src_ids: set = set()
    used_tgt_ids: set = set()

    def _tok_id_set(tok_pairs: Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]]) -> set:
        return {tuple(int(x) for x in pair[0][0].tolist()) for pair in tok_pairs}

    def _align_split(
        c_ps: Sequence[str], b_ps: Sequence[str]
    ) -> Tuple[List[Tuple[torch.Tensor, Optional[torch.Tensor]]], List[Tuple[torch.Tensor, Optional[torch.Tensor]]], List[str], int]:
        sc_a, sc_b, kc = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, c_ps, exclude_prompts=used_prompts, exclude_src_ids=used_src_ids, exclude_tgt_ids=used_tgt_ids
        )
        cur_p = used_prompts | set(kc)
        cur_s = used_src_ids | _tok_id_set(sc_a)
        cur_t = used_tgt_ids | _tok_id_set(sc_b)
        sb_a, sb_b, kb = _tokenize_prompt_pair_aligned(
            tok_a, tok_b, b_ps, exclude_prompts=cur_p, exclude_src_ids=cur_s, exclude_tgt_ids=cur_t
        )
        n_s = min(len(sc_a), len(sb_a))
        if n_s < 1:
            raise RuntimeError("Aligned split has zero valid skill/base prompt pairs")
        out_a = sc_a[:n_s] + sb_a[:n_s]
        out_b = sc_b[:n_s] + sb_b[:n_s]
        out_p = kc[:n_s] + kb[:n_s]
        used_prompts.update(out_p)
        used_src_ids.update(_tok_id_set(out_a))
        used_tgt_ids.update(_tok_id_set(out_b))
        return out_a, out_b, out_p, n_s

    src_fit_tok, tgt_fit_tok, fit_prompts, n_sf = _align_split(code_fit_p, base_fit_p)
    src_val_tok, tgt_val_tok, val_prompts, n_sv = _align_split(code_val_p, base_val_p)
    src_tst_tok, tgt_tst_tok, tst_prompts, n_st = _align_split(code_tst_p, base_tst_p)
    if not (
        set(fit_prompts).isdisjoint(val_prompts)
        and set(fit_prompts).isdisjoint(tst_prompts)
        and set(val_prompts).isdisjoint(tst_prompts)
        and _tok_id_set(src_fit_tok).isdisjoint(_tok_id_set(src_val_tok))
        and _tok_id_set(src_fit_tok).isdisjoint(_tok_id_set(src_tst_tok))
        and _tok_id_set(src_val_tok).isdisjoint(_tok_id_set(src_tst_tok))
        and _tok_id_set(tgt_fit_tok).isdisjoint(_tok_id_set(tgt_val_tok))
        and _tok_id_set(tgt_fit_tok).isdisjoint(_tok_id_set(tgt_tst_tok))
        and _tok_id_set(tgt_val_tok).isdisjoint(_tok_id_set(tgt_tst_tok))
    ):
        raise RuntimeError("Post-truncation/post-normalization fit/val/test prompt or token-ID sets are not pairwise disjoint")

    val_base_ppl_batches = _pack_token_batches(tok_b, wt_val, seq_len=256, target_tokens=min(8192, eval_ppl_tokens))
    tst_code_ppl_batches = _pack_token_batches(tok_b, code_test_docs, seq_len=256, target_tokens=eval_ppl_tokens)
    tst_base_ppl_batches = _pack_token_batches(tok_b, wt_test, seq_len=256, target_tokens=eval_ppl_tokens)

    # Pre-porting baselines on held-out Test Code PPL, Test Base Prose PPL, and MBPP functional pass@1
    t_base0 = time.perf_counter()
    base_tst_code_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_code_ppl_batches, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    base_tst_prose_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_base_ppl_batches, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    mbpp_base_res = evaluate_mbpp_functional_v73(
        mod_b, tok_b, mbpp_eval_tasks, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    mbpp_src_res = evaluate_mbpp_functional_v73(
        mod_a, tok_a, mbpp_eval_tasks, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    t_base_eval = time.perf_counter() - t_base0

    # Source reference event logits on val & test
    src_val_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_a, src_val_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size
    )
    src_tst_cap = capture_endpoint_layer_and_event_tensors_v73(
        mod_a, src_tst_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size
    )

    # Stage 1: Multi-layer protected FFN down-projection grafting
    t_s1 = time.perf_counter()
    ffn_report = graft_multilayer_ffn_protected_v73(
        mod_a,
        mod_b,
        source_fit_prompts=src_fit_tok,
        target_fit_prompts=tgt_fit_tok,
        n_skill_fit=n_sf,
        target_val_prompts=tgt_val_tok,
        source_val_event_logits=src_val_cap["event_logits"],
        n_skill_val=n_sv,
        target_val_base_ppl_batches=val_base_ppl_batches,
        source_event_ids=ev_a,
        target_event_ids=ev_b,
        cfg=cfg,
    )
    t_stage1 = time.perf_counter() - t_s1

    # Stage 2: Protected large-K shared-code-vocab readout adapter (on top of any accepted Stage-1 FFN grafts!)
    t_s2 = time.perf_counter()
    src_fit_cap = capture_endpoint_layer_and_event_tensors_v73(mod_a, src_fit_tok, ev_a, [], vocab_chunk_size=cfg.vocab_chunk_size)
    tgt_fit_cap = capture_endpoint_layer_and_event_tensors_v73(mod_b, tgt_fit_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size)
    tgt_val_cap = capture_endpoint_layer_and_event_tensors_v73(mod_b, tgt_val_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size)
    tgt_tst_cap = capture_endpoint_layer_and_event_tensors_v73(mod_b, tgt_tst_tok, ev_b, [], vocab_chunk_size=cfg.vocab_chunk_size)

    raw_s2 = fit_large_k_shared_code_adapter_v73(
        src_fit_cap["final_hidden"], tgt_fit_cap["final_hidden"], src_fit_cap["event_logits"], tgt_fit_cap["event_logits"], n_sf,
        tgt_val_cap["final_hidden"], src_val_cap["event_logits"], tgt_val_cap["event_logits"], n_sv,
        tgt_tst_cap["final_hidden"], src_tst_cap["event_logits"], tgt_tst_cap["event_logits"], n_st,
        ev_b, v_b, cfg,
    )
    adapter = raw_s2["adapter"]
    s2_metrics = export_large_k_adapter_metrics_v73(raw_s2, cfg)
    t_stage2 = time.perf_counter() - t_s2

    # Full-vocab UR12 partition-chain verification & fail-closed gate (B13!)
    w_b_head, b_b_head = get_lm_head_weights_v73(mod_b)
    ur12_full = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
        tgt_tst_cap["final_hidden"][n_st:],
        w_b_head,
        tgt_tst_cap["final_hidden"][n_st:],
        w_b_head,
        ref_bias=b_b_head,
        cand_bias=b_b_head,
        event_token_ids=ev_b,
        event_delta_logits=adapter.delta_event_logits(tgt_tst_cap["final_hidden"][n_st:]),
        vocab_chunk_size=cfg.vocab_chunk_size,
        context_chunk_size=cfg.context_chunk_size,
    )
    ur12_full_kl = float(ur12_full["kl"].item())
    ev_base_kl = s2_metrics["test_base_kl_post"]
    ur12_abs_diff = (
        abs(ur12_full_kl - ev_base_kl)
        if (math.isfinite(ur12_full_kl) and ev_base_kl is not None and math.isfinite(ev_base_kl))
        else None
    )
    ur12_tol = _ur12_tolerance_for_dtype(w_b_head.dtype, ur12_full_kl, ev_base_kl)
    ur12_verified = bool(ur12_abs_diff is not None and ur12_abs_diff <= ur12_tol)
    overall_cert_valid = bool(s2_metrics["certificate_valid"] and ur12_verified)
    s2_metrics["ur12_verified"] = ur12_verified
    s2_metrics["certificate_valid"] = overall_cert_valid

    # Post-porting evaluation (BOTH Stage 1 FFN grafts AND Stage 2 shared-code adapter active!)
    t_post0 = time.perf_counter()
    ported_tst_code_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_code_ppl_batches, adapter=adapter, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    ported_tst_prose_ppl = evaluate_full_vocab_ppl_v73(
        mod_b, tst_base_ppl_batches, adapter=adapter, vocab_chunk_size=cfg.vocab_chunk_size, context_chunk_size=cfg.context_chunk_size
    )
    mbpp_ported_res = evaluate_mbpp_functional_v73(
        mod_b, tok_b, mbpp_eval_tasks, adapter=adapter, max_new_tokens=cfg.max_new_tokens,
        timeout_sec=cfg.sandbox_timeout_sec, memory_mb=cfg.sandbox_memory_mb, vocab_chunk_size=cfg.vocab_chunk_size,
    )
    t_post_eval = time.perf_counter() - t_post0
    mbpp_summary = summarize_problem_flips_v73(mbpp_base_res, mbpp_ported_res, teacher_results=mbpp_src_res)

    peak_alloc = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    peak_res = int(torch.cuda.max_memory_reserved(dev)) if dev.type == "cuda" else 0

    src_m_rev = usp73._extract_model_revision(mod_a)
    src_t_rev = usp73._extract_tokenizer_revision(tok_a)
    tgt_m_rev = usp73._extract_model_revision(mod_b)
    tgt_t_rev = usp73._extract_tokenizer_revision(tok_b)
    eval_task_ids = [int(r["task_id"]) for r in mbpp_eval_tasks]
    rev_prov = {
        "source_hf": source_hf,
        "source_model_revision": src_m_rev,
        "source_tokenizer_revision": src_t_rev,
        "target_hf": target_hf,
        "target_model_revision": tgt_m_rev,
        "target_tokenizer_revision": tgt_t_rev,
        "deployment_dtype": str(load_dt),
    }
    split_prov = {
        "n_skill_fit": n_sf,
        "n_skill_val": n_sv,
        "n_skill_test": n_st,
        "requested_n_mbpp": n_mbpp_eval,
        "evaluated_n_mbpp": len(mbpp_eval_tasks),
        "evaluated_mbpp_task_ids": eval_task_ids,
        "fit_prompts_sha256": usp73._hash_prompt_list(fit_prompts),
        "val_prompts_sha256": usp73._hash_prompt_list(val_prompts),
        "test_prompts_sha256": usp73._hash_prompt_list(tst_prompts),
        "bijection_sha256": bij["bijection_sha256"],
    }
    code_tok_n = int(ported_tst_code_ppl["num_tokens"].item())
    prose_tok_n = int(ported_tst_prose_ppl["num_tokens"].item())
    dataset_descs = _build_live_dataset_provenance(
        code_tokens=code_tok_n,
        prose_tokens=prose_tok_n,
        code_docs=len(code_train_docs) + len(code_val_docs) + len(code_test_docs),
        prose_docs=len(wt_train) + len(wt_val) + len(wt_test),
    )
    provenance = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={"hf_model": source_hf, "hidden_size": d_a, "vocab_size": v_a, "model_revision": src_m_rev, "tokenizer_revision": src_t_rev, "splits": split_prov},
        student_config={"hf_model": target_hf, "hidden_size": d_b, "vocab_size": v_b, "model_revision": tgt_m_rev, "tokenizer_revision": tgt_t_rev, "port_config": asdict(cfg), "splits": split_prov},
        seeds={"main": seed},
        datasets=dataset_descs,
        student_path_label="real_code_skill_porting_live_hf",
        extra_dependency_files=(
            Path(__file__).resolve(),
            _THIS_DIR / "unified_skill_porting_v73.py",
            _THIS_DIR.parent.parent / "Chord" / "UnifiedRepresentationAndSkillTransportV73.lean",
        ),
        notes={"model_and_tokenizer_revisions": rev_prov, "split_provenance": split_prov},
    )

    report: Dict[str, Any] = {
        "schema_version": REAL_CODE_SKILL_PORT_SCHEMA_V73,
        "mode": "live_hf_real_code_porting",
        "certificate_valid": overall_cert_valid,
        "shared_vocab_bijection": {
            "n_shared_total": bij["n_shared_total"],
            "n_selected": bij["n_selected"],
            "bijection_sha256": bij["bijection_sha256"],
            "bijection_verified_exact": bij["bijection_verified_exact"],
            "corpus_covered_tokens": bij["corpus_covered_tokens"],
            "sample_tokens": bij["sample_tokens"],
        },
        "stage1_multilayer_ffn_graft": ffn_report,
        "stage2_shared_code_adapter": s2_metrics,
        "ur12_full_vocab_verification": {
            "full_vocab_test_base_kl": ur12_full_kl if math.isfinite(ur12_full_kl) else None,
            "event_test_base_kl": ev_base_kl,
            "abs_diff": ur12_abs_diff,
            "ur12_tol": ur12_tol,
            "ur12_verified": ur12_verified,
        },
        "heldout_full_vocab_ppl": {
            "requested_eval_ppl_tokens": eval_ppl_tokens,
            "code_tokens_evaluated": code_tok_n,
            "code_tokens_budget_met": bool(code_tok_n >= eval_ppl_tokens),
            "base_code_ppl": float(base_tst_code_ppl["ppl"].item()),
            "ported_code_ppl": float(ported_tst_code_ppl["ppl"].item()),
            "prose_tokens_evaluated": prose_tok_n,
            "prose_tokens_budget_met": bool(prose_tok_n >= eval_ppl_tokens),
            "base_prose_ppl": float(base_tst_prose_ppl["ppl"].item()),
            "ported_prose_ppl": float(ported_tst_prose_ppl["ppl"].item()),
        },
        "functional_mbpp_eval": mbpp_summary,
        "timings_sec": {
            "load": t_load,
            "baseline_eval": t_base_eval,
            "stage1_ffn_graft": t_stage1,
            "stage2_code_adapter": t_stage2,
            "post_eval": t_post_eval,
        },
        "vram_bytes": {"peak_allocated": peak_alloc, "peak_reserved": peak_res},
        "provenance": provenance,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


# =============================================================================
# 8. Deterministic Synthetic Tokenizers, Smoke Benchmark & Exhaustive Self-Test
# =============================================================================


class _SyntheticCodeTokenizer:
    """Deterministic toy byte-level tokenizer with controllable vocab permutation for exact
    cross-vocabulary bijection and multi-token decoding verification (zero HF network needed)."""

    def __init__(self, vocab_tokens: Sequence[str], *, rev: str = "syn-tok-v1") -> None:
        self._id_to_tok = list(vocab_tokens)
        self._tok_to_id = {t: i for i, t in enumerate(self._id_to_tok)}
        self.all_special_ids = [0]
        self.eos_token_id = 0
        self.name_or_path = f"synthetic_{len(self._id_to_tok)}"
        self._commit_hash = rev

    def __len__(self) -> int:
        return len(self._id_to_tok)

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        pieces: List[str] = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            if 0 <= ii < len(self._id_to_tok):
                pieces.append(self._id_to_tok[ii])
        return "".join(pieces)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        pos = 0
        # Greedy longest-match tokenization
        max_l = max(len(t) for t in self._id_to_tok[1:]) if len(self._id_to_tok) > 1 else 1
        while pos < len(text):
            matched = False
            for length in range(min(max_l, len(text) - pos), 0, -1):
                sub = text[pos : pos + length]
                tid = self._tok_to_id.get(sub, None)
                if tid is not None and tid != 0:
                    out.append(tid)
                    pos += length
                    matched = True
                    break
            if not matched:
                pos += 1
        return out

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int = 256,
    ) -> Dict[str, torch.Tensor]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation:
            ids = ids[:max_length]
        if len(ids) == 0:
            ids = [1]
        t = torch.tensor([ids], dtype=torch.int64)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def _build_synthetic_pair_tokenizers() -> Tuple[_SyntheticCodeTokenizer, _SyntheticCodeTokenizer]:
    """Build two synthetic tokenizers with DIFFERENT vocab sizes (`V_A=128`, `V_B=96`),
    permuted shared Python tokens, and distinct non-shared tokens."""
    shared_code = [
        "def", " ", "return", "for", "in", "if", "else", "range", "len", "sum",
        "(", ")", "[", "]", ":", ",", ".", "=", "+", "-", "*", "/", "%", "\n",
        "    ", "a", "b", "x", "y", "n", "s", "r", "0", "1", "2", "3", "4", "5",
        "6", "7", "8", "9", "true", "false", "the", "and", "of", "to", "is",
        "with", "from", "data", "text", "word", "line", "code", "val", "res",
        "add", "mul", "sq", "inc", "abs", "min", "max", "list",
    ]
    # Permute shared tokens differently in A vs B, and pad with distinct unshared tokens
    vocab_a = ["<eos>"] + list(shared_code) + [f"<src_only_{i}>" for i in range(128 - 1 - len(shared_code))]
    vocab_b = ["<eos>"] + list(reversed(shared_code)) + [f"<tgt_only_{i}>" for i in range(96 - 1 - len(shared_code))]
    return _SyntheticCodeTokenizer(vocab_a, rev="syn-a-v1"), _SyntheticCodeTokenizer(vocab_b, rev="syn-b-v1")


def _run_smoke(output_json: Optional[str] = None, seed: int = 20260703) -> Dict[str, Any]:
    """Run fast end-to-end cross-architecture (`MiniHybridGatedDeltaSourceV73` `V_A=128, d_A=48`
    -> `MiniDenseAttentionTargetV73` `V_B=96, d_B=32`) real multi-token code skill porting smoke
    exercising bijection + Stage 1 FFN graft + Stage 2 large-K adapter + chunked `< V` PPL +
    chunked greedy decoding + sandboxed Python unit-test evaluation!"""
    usp73._check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    src = usp73.MiniHybridGatedDeltaSourceV73(vocab_size=128, hidden_size=48, num_layers=3, device=dev, dtype=torch.float32).eval()
    tgt = usp73.MiniDenseAttentionTargetV73(vocab_size=96, hidden_size=32, num_layers=3, device=dev, dtype=torch.float32).eval()

    code_corpus = [
        "def add(a, b):\n    return a + b\n",
        "def mul(a, b):\n    return a * b\n",
        "def sq(x):\n    return x * x\n",
        "def inc(n):\n    return n + 1\n",
    ]
    bij = build_shared_vocab_bijection_v73(
        tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=48, code_corpus_texts=code_corpus, device=dev
    )
    ev_a, ev_b = bij["source_event_ids"], bij["target_event_ids"]

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=48,
        num_graft_layers=2,
        ffn_base_lambda_grid=(1.0, 10.0),
        ffn_alpha_grid=(0.25, 0.5),
        adapter_rank=8,
        adapter_lambda_grid=(0.0, 0.1, 1.0, 10.0, 100.0),
        adapter_max_base_kl_budget=0.05,
        adapter_k_block_size=16,
        vocab_chunk_size=32,
        context_chunk_size=16,
        jacobi_sweeps=10,
        power_iters=6,
        max_new_tokens=16,
    )
    cfg.validate(source_vocab_size=128, target_vocab_size=96, target_hidden_size=32, target_num_layers=3)

    # B11: Strictly disjoint, unique code vs prose prompt batches across fit/val/test (ZERO cross-split overlap!)
    code_p = [f"def add(a, b):\n    x = a + {i}\n    y = b + {10 + i}\n    " for i in range(48)]
    base_p = [f"the data word {i} and text line {100 + i} from val {200 + i}" for i in range(48)]
    assert len(set(code_p)) == 48 and len(set(base_p)) == 48

    def _tok_pair(ps: Sequence[str]) -> Tuple[List[Tuple[torch.Tensor, Optional[torch.Tensor]]], List[Tuple[torch.Tensor, Optional[torch.Tensor]]]]:
        sa, sb, _ = _tokenize_prompt_pair_aligned(tok_a, tok_b, ps)
        return sa, sb

    sf_t, tf_t = _tok_pair(code_p[:24] + base_p[:24])
    sv_t, tv_t = _tok_pair(code_p[24:36] + base_p[24:36])
    st_t, tt_t = _tok_pair(code_p[36:48] + base_p[36:48])

    val_prose_batches = [tok_b(p)["input_ids"] for p in base_p[24:32]]
    tst_code_batches = [tok_b(p)["input_ids"] for p in code_p[36:44]]
    tst_prose_batches = [tok_b(p)["input_ids"] for p in base_p[36:44]]

    # Inject a structured Python-code teacher preference into source lm_head on shared code tokens
    with torch.no_grad():
        code_sig = torch.randn((48, 48), device=dev, dtype=torch.float32) * 0.4
        src.lm_head.weight[ev_a] = src.lm_head.weight[ev_a] + code_sig.transpose(0, 1)

    src_val_cap = capture_endpoint_layer_and_event_tensors_v73(src, sv_t, ev_a, [], vocab_chunk_size=32)
    src_tst_cap = capture_endpoint_layer_and_event_tensors_v73(src, st_t, ev_a, [], vocab_chunk_size=32)

    base_code_ppl = evaluate_full_vocab_ppl_v73(tgt, tst_code_batches, vocab_chunk_size=32, context_chunk_size=16)
    base_prose_ppl = evaluate_full_vocab_ppl_v73(tgt, tst_prose_batches, vocab_chunk_size=32, context_chunk_size=16)

    ffn_rep = graft_multilayer_ffn_protected_v73(
        src, tgt,
        source_fit_prompts=sf_t, target_fit_prompts=tf_t, n_skill_fit=24,
        target_val_prompts=tv_t, source_val_event_logits=src_val_cap["event_logits"], n_skill_val=12,
        target_val_base_ppl_batches=val_prose_batches,
        source_event_ids=ev_a, target_event_ids=ev_b, cfg=cfg,
    )

    src_fit_cap = capture_endpoint_layer_and_event_tensors_v73(src, sf_t, ev_a, [], vocab_chunk_size=32)
    tgt_fit_cap = capture_endpoint_layer_and_event_tensors_v73(tgt, tf_t, ev_b, [], vocab_chunk_size=32)
    tgt_val_cap = capture_endpoint_layer_and_event_tensors_v73(tgt, tv_t, ev_b, [], vocab_chunk_size=32)
    tgt_tst_cap = capture_endpoint_layer_and_event_tensors_v73(tgt, tt_t, ev_b, [], vocab_chunk_size=32)

    # Plant low-rank shared-code target signal into source event logits for controlled Stage-2 recovery smoke
    g_sm = torch.Generator(device=dev).manual_seed(seed + 99)
    w_plant = torch.randn((32, 8), generator=g_sm, device=dev, dtype=torch.float32) * 0.35
    c_plant = torch.randn((8, 48), generator=g_sm, device=dev, dtype=torch.float32) * 0.6
    for src_c, tgt_c, ns in ((src_fit_cap, tgt_fit_cap, 24), (src_val_cap, tgt_val_cap, 12), (src_tst_cap, tgt_tst_cap, 12)):
        z_new = tgt_c["event_logits"].clone()
        z_new[:ns, :48] = z_new[:ns, :48] + ((tgt_c["final_hidden"][:ns] @ w_plant) @ c_plant).to(torch.float64)
        src_c["event_logits"] = z_new

    raw_s2 = fit_large_k_shared_code_adapter_v73(
        src_fit_cap["final_hidden"], tgt_fit_cap["final_hidden"], src_fit_cap["event_logits"], tgt_fit_cap["event_logits"], 24,
        tgt_val_cap["final_hidden"], src_val_cap["event_logits"], tgt_val_cap["event_logits"], 12,
        tgt_tst_cap["final_hidden"], src_tst_cap["event_logits"], tgt_tst_cap["event_logits"], 12,
        ev_b, 96, cfg,
    )
    adapter = raw_s2["adapter"]
    s2_m = export_large_k_adapter_metrics_v73(raw_s2, cfg)

    ported_code_ppl = evaluate_full_vocab_ppl_v73(tgt, tst_code_batches, adapter=adapter, vocab_chunk_size=32, context_chunk_size=16)
    ported_prose_ppl = evaluate_full_vocab_ppl_v73(tgt, tst_prose_batches, adapter=adapter, vocab_chunk_size=32, context_chunk_size=16)

    # Multi-token chunked greedy generation smoke with active adapter
    gen_base = greedy_decode_chunked_v73(tgt, tok_b("def add(a, b):\n")["input_ids"], max_new_tokens=8, vocab_chunk_size=32)
    gen_port = greedy_decode_chunked_v73(tgt, tok_b("def add(a, b):\n")["input_ids"], max_new_tokens=8, adapter=adapter, vocab_chunk_size=32)

    # Sandboxed Python unit-test functional smoke (verifying pass + flip table end-to-end)
    sb_base = [
        {"task_id": 1, "code": "def add(a, b):\n    return a - b\n", **run_python_unittest_sandboxed_v73("def add(a, b):\n    return a - b\n", ["assert add(2, 3) == 5"])},
        {"task_id": 2, "code": "def sq(x):\n    return x * x\n", **run_python_unittest_sandboxed_v73("def sq(x):\n    return x * x\n", ["assert sq(4) == 16"])},
    ]
    sb_port = [
        {"task_id": 1, "code": "def add(a, b):\n    return a + b\n", **run_python_unittest_sandboxed_v73("def add(a, b):\n    return a + b\n", ["assert add(2, 3) == 5"])},
        {"task_id": 2, "code": "def sq(x):\n    return x * x\n", **run_python_unittest_sandboxed_v73("def sq(x):\n    return x * x\n", ["assert sq(4) == 16"])},
    ]
    flip_smoke = summarize_problem_flips_v73(sb_base, sb_port)

    provenance = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={"arch": "MiniHybridGatedDeltaSourceV73", "V": 128, "d": 48, "bijection_sha256": bij["bijection_sha256"]},
        student_config={"arch": "MiniDenseAttentionTargetV73", "V": 96, "d": 32, "cfg": asdict(cfg)},
        seeds={"main": seed},
        student_path_label="smoke_real_code_porting",
        extra_dependency_files=(
            Path(__file__).resolve(),
            _THIS_DIR / "unified_skill_porting_v73.py",
        ),
    )
    report = {
        "schema_version": REAL_CODE_SKILL_PORT_SCHEMA_V73,
        "mode": "smoke_mini_cross_arch_code_porting",
        "shared_vocab_bijection": {
            "n_shared_total": bij["n_shared_total"],
            "n_selected": bij["n_selected"],
            "bijection_sha256": bij["bijection_sha256"],
            "bijection_verified_exact": bij["bijection_verified_exact"],
        },
        "stage1_multilayer_ffn_graft": ffn_rep,
        "stage2_shared_code_adapter": s2_m,
        "heldout_full_vocab_ppl": {
            "base_code_ppl": float(base_code_ppl["ppl"].item()),
            "ported_code_ppl": float(ported_code_ppl["ppl"].item()),
            "base_prose_ppl": float(base_prose_ppl["ppl"].item()),
            "ported_prose_ppl": float(ported_prose_ppl["ppl"].item()),
        },
        "chunked_greedy_decode_len": {"base": int(gen_base.shape[1]), "ported": int(gen_port.shape[1])},
        "sandbox_flip_smoke": flip_smoke,
        "provenance": provenance,
    }
    ev73.assert_strict_rfc8259_json(report)
    if output_json is not None:
        ev73.save_json_atomic(output_json, report)
    return report


def _run_self_test() -> Dict[str, Any]:
    """Exhaustive verification suite covering:
    1. Exact 1-to-1 shared BPE bijection (permuted vocabs, special exclusion, OOB/K>V-2 rejection),
    2. Fail-closed config & relative layer depth matching,
    3. Sandboxed Python subprocess evaluator (pass, AssertionError, SyntaxError, infinite-loop timeout kill!),
    4. Exact chunked `< V` full-vocab PPL parity against dense cross-entropy (with & without active adapter!),
    5. Exact chunked `< V` greedy argmax parity against dense argmax (with & without active adapter!),
    6. Stage 1 multi-layer FFN graft + Stage 2 large-K adapter recovery & zero-rollback on NaN,
    7. 4-dtype `#666`/`#786` `FakeTensorMode(device="cuda:0")` purity (`0` traps across large-K adapter,
       chunked PPL, chunked greedy decode, AND miniature FFN hook capture)!"""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact 1-to-1 shared BPE bijection & fail-closed validation
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    bij = build_shared_vocab_bijection_v73(
        tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=60,
        code_corpus_texts=["def add(a, b):\n    return a + b\n"], device=dev,
    )
    assert bij["bijection_verified_exact"] and bij["n_selected"] == 60 and bij["n_shared_total"] >= 60
    for sid, tid in zip(bij["source_event_id_list"], bij["target_event_id_list"]):
        assert tok_a.decode([sid]) == tok_b.decode([tid])
    assert match_relative_layer_indices_v73(28, 24, 4) == [(20, 23), (21, 25), (22, 26), (23, 27)]
    assert match_relative_layer_indices_v73(24, 28, 4) == [(24, 20), (25, 21), (26, 22), (27, 23)]

    for bad_fn in (
        lambda: RealCodePortConfigV73(k_shared_code_tokens=0).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, adapter_rank=11).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=4096, adapter_rank=2049).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=95).validate(source_vocab_size=128, target_vocab_size=96),
        lambda: RealCodePortConfigV73(num_graft_layers=5).validate(target_num_layers=4),
        lambda: build_shared_vocab_bijection_v73(tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=95),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected validation error")
        except ValueError:
            pass

    # R2-01: Verify `_build_live_dataset_provenance` passes real `ev73.build_provenance_metadata` cleanly!
    live_ds_prov = _build_live_dataset_provenance(code_tokens=32768, prose_tokens=32768, code_docs=974, prose_docs=1000)
    prov_check = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={"name": "test_src"},
        student_config={"name": "test_tgt"},
        seeds={"main": 1},
        datasets=live_ds_prov,
        student_path_label="self_test_live_prov",
    )
    ev_cfg_chk = prov_check["evaluation_config"]
    assert len(ev_cfg_chk["datasets"]) == 2 and ev_cfg_chk["datasets"][0]["domain"] == "code"
    assert ev_cfg_chk["datasets"][1]["domain"] == "prose" and ev_cfg_chk["total_declared_dataset_tokens"] == 65536

    # R2-09: Dtype-aware UR12 tolerance (`FP64: 1e-10`, `FP32: 1e-6`, `BF16/FP16: 1e-5`)!
    assert _ur12_tolerance_for_dtype(torch.float64, 0.0, 0.0) == 1e-10
    assert _ur12_tolerance_for_dtype(torch.float32, 0.0, 0.0) == 1e-6
    assert _ur12_tolerance_for_dtype(torch.bfloat16, 0.0, 0.0) == 1e-5
    assert _ur12_tolerance_for_dtype(torch.float16, 2.0, 0.0) == 2e-5
    assert 5e-7 > _ur12_tolerance_for_dtype(torch.float64, 0.0, 0.0)

    # R2-04/R3-03: Post-truncation & post-normalization (Unicode NFC!) uniqueness AND cross-split token-ID disjointness!
    p_dup_1 = "def add(a, b):\n    return a + b\n" + ("x = 1\n" * 4)
    p_dup_2 = "def add(a, b):\n    return a + b\n" + ("x = 2\n" * 4)
    sa_t1, sb_t1, k_trunc_1 = _tokenize_prompt_pair_aligned(tok_a, tok_b, [p_dup_1, p_dup_2], max_len=8)
    assert len(k_trunc_1) == 1
    _, _, k_trunc_2 = _tokenize_prompt_pair_aligned(tok_a, tok_b, [p_dup_2], max_len=8, exclude_prompts=set(k_trunc_1))
    assert len(k_trunc_2) == 0
    # R3-03: Two distinct strings mapping to identical token-IDs (e.g. NFC vs NFD) MUST be excluded!
    class _NfcTokWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            import unicodedata
            return self._inner.encode(unicodedata.normalize("NFC", text), add_special_tokens=add_special_tokens)
        def __call__(self, text: str, **kw: Any) -> Dict[str, torch.Tensor]:
            import unicodedata
            return self._inner(unicodedata.normalize("NFC", text), **kw)
    nfc_a, nfc_b = _NfcTokWrapper(tok_a), _NfcTokWrapper(tok_b)
    sa_n1, sb_n1, kn_1 = _tokenize_prompt_pair_aligned(nfc_a, nfc_b, ["def add(a, b): # caf\u00e9\n"])
    assert len(kn_1) == 1
    s_id_set = {tuple(int(x) for x in sa_n1[0][0][0].tolist())}
    t_id_set = {tuple(int(x) for x in sb_n1[0][0][0].tolist())}
    _, _, kn_2 = _tokenize_prompt_pair_aligned(
        nfc_a, nfc_b, ["def add(a, b): # cafe\u0301\n"], exclude_prompts=set(kn_1), exclude_src_ids=s_id_set, exclude_tgt_ids=t_id_set
    )
    assert len(kn_2) == 0

    # 2. Sandboxed subprocess Python evaluator (B08, B09, B10):
    #    pass, fail, syntax error, top-level return, empty assertions, sys.exit(0), opening fence, one-line def, & timeout!
    r_pass = run_python_unittest_sandboxed_v73("def f(x):\n    return x * 2\n", ["assert f(21) == 42"], timeout_sec=1.0)
    assert r_pass["syntax_valid"] and r_pass["passed"] and not r_pass["timed_out"]
    r_fail = run_python_unittest_sandboxed_v73("def f(x):\n    return x + 1\n", ["assert f(21) == 42"], timeout_sec=1.0)
    assert r_fail["syntax_valid"] and not r_fail["passed"] and r_fail["error_type"] == "AssertionError"
    r_syn = run_python_unittest_sandboxed_v73("def f(x)\n    return x\n", ["assert f(1) == 1"], timeout_sec=1.0)
    assert not r_syn["syntax_valid"] and not r_syn["passed"] and r_syn["error_type"] == "SyntaxError"
    # B10: Top-level `return 1` MUST fail compile-level syntax check!
    r_ret = run_python_unittest_sandboxed_v73("return 1\n", ["assert True"], timeout_sec=1.0)
    assert not r_ret["syntax_valid"] and not r_ret["passed"] and r_ret["error_type"] == "SyntaxError"
    # B10: Candidate calling `sys.exit(0)` before failing assertion MUST NOT pass!
    r_exit = run_python_unittest_sandboxed_v73("import sys\nsys.exit(0)\n", ["assert False"], timeout_sec=1.0)
    assert not r_exit["passed"] and r_exit["error_type"] == "EarlyExitWithoutSentinel"
    # B10: Empty assertions rejected fail-closed!
    try:
        run_python_unittest_sandboxed_v73("def f():\n    return 1\n", [], timeout_sec=1.0)
        raise AssertionError("Empty assertions must raise ValueError")
    except ValueError:
        pass
    # B08: Sanitized MBPP `test_imports` normalized cleanly!
    san_setup = _normalize_mbpp_test_setup({"test_imports": ["import math"], "test_setup_code": ""})
    r_san = run_python_unittest_sandboxed_v73("def f(x):\n    return math.isqrt(x)\n", ["assert f(9) == 3"], test_setup_code=san_setup, timeout_sec=1.0)
    assert r_san["passed"]
    # R2-06: Candidate `print(..., end=" ")` without trailing newline MUST still pass sentinel check!
    r_nonl = run_python_unittest_sandboxed_v73(
        "def f(x):\n    print('result', end=' ')\n    return x + 1\n",
        ["assert f(4) == 5"],
        timeout_sec=1.0,
    )
    assert r_nonl["syntax_valid"] and r_nonl["passed"]
    # B09/R2-05: Opening markdown fence preserved, repeated one-line `def` works, AND stop detector ignores opening fence!
    ext_fenced = extract_python_completion_v73("def f(x):\n", "```python\n    return x + 1\n```\n")
    assert run_python_unittest_sandboxed_v73(ext_fenced, ["assert f(4) == 5"], timeout_sec=1.0)["passed"]
    ext_1line_rep = extract_python_completion_v73("def f(x):\n", "```python\ndef f(x): return x + 1\n```\n")
    assert run_python_unittest_sandboxed_v73(ext_1line_rep, ["assert f(4) == 5"], timeout_sec=1.0)["passed"]
    class _FenceTok:
        def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
            return "".join(str(x) for x in ids)
    _ftok = _FenceTok()
    assert not _should_stop_mbpp_generation(_ftok, ["\n", "```", "python", "\n", " ", " ", " ", " "])
    assert _should_stop_mbpp_generation(_ftok, ["\n", "```", "python", "\n", "    return 1\n", "```", "\n", " "])
    assert _should_stop_mbpp_generation(_ftok, ["    ", "return", " ", "x", "+", "1", "\n", "```"])
    hdr_1line, sig_1line = _format_mbpp_prompt({"prompt": "Add one", "code": "def f(x: int) -> int: return x + 1", "test_list": ["assert f(1) == 2"]})
    assert "return" not in sig_1line and sig_1line == "def f(x: int) -> int:"
    r_to = run_python_unittest_sandboxed_v73("def f():\n    while True:\n        pass\n", ["f()"], timeout_sec=0.35)
    assert r_to["syntax_valid"] and not r_to["passed"] and r_to["timed_out"] and r_to["elapsed_sec"] < 2.0

    # B12/R2-07: Exact PPL batch packing including partial tail batch (`515` raw tokens -> EXACTLY `512` predictions!)
    b_510 = _pack_token_batches(tok_b, [" ".join(["a"] * 257)], seq_len=256, target_tokens=510)
    assert sum(int(b.shape[1]) - 1 for b in b_510) == 510
    b_512 = _pack_token_batches(tok_b, ["a" * 515], seq_len=256, target_tokens=512)
    assert sum(int(b.shape[1]) - 1 for b in b_512) == 512

    # 3. Exact chunked `< V` full-vocab PPL (B06: 1e16+log(2)!) & chunked greedy argmax / batched EOS / NaN fail-closed (B03, B07)!
    torch.manual_seed(17)
    mini_tgt = usp73.MiniDenseAttentionTargetV73(vocab_size=64, hidden_size=24, num_layers=2, device=dev, dtype=torch.float64).eval()
    ev_ids = torch.tensor([3, 7, 15, 31, 50], device=dev, dtype=torch.int64)
    ad = usp73.SkillPortAdapterV73(24, 4, ev_ids, vocab_size=64, device=dev, dtype=torch.float64)
    with torch.no_grad():
        ad.u_proj.copy_(torch.randn((24, 4), device=dev, dtype=torch.float64) * 0.4)
        ad.c_head.copy_(torch.randn((4, 5), device=dev, dtype=torch.float64) * 0.8)
    seq_test = torch.randint(1, 63, (2, 10), device=dev, dtype=torch.int64)
    ppl_chunked = evaluate_full_vocab_ppl_v73(mini_tgt, [seq_test], adapter=ad, vocab_chunk_size=13, context_chunk_size=5)
    with torch.no_grad():
        h_ref = mini_tgt.forward_hidden(seq_test[:, :-1]).reshape(-1, 24)
        z_ref = F.linear(h_ref, mini_tgt.lm_head.weight, getattr(mini_tgt.lm_head, "bias", None)).to(torch.float64)
        z_ref = z_ref - z_ref.amax(dim=-1, keepdim=True)
        z_ref[:, ev_ids] = z_ref[:, ev_ids] + ad.delta_event_logits(h_ref).to(torch.float64)
        nll_dense = float(F.cross_entropy(z_ref, seq_test[:, 1:].reshape(-1)).item())
    assert abs(float(ppl_chunked["nll"].item()) - nll_dense) < 1e-12
    # B06: Two equal `1e16` adapter-shifted logits -> exact NLL = log(2), PPL = 2.0!
    class _ZeroHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(1, 7, bias=False, device=dev, dtype=torch.float64)
            with torch.no_grad():
                self.lm_head.weight.zero_()
            self.layers = nn.ModuleList([nn.Identity()])
        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.ones((int(ids.shape[0]), int(ids.shape[1]), 1), device=dev, dtype=torch.float64)
    zm = _ZeroHeadModel()
    ad_1e16 = usp73.SkillPortAdapterV73(1, 1, torch.tensor([1, 2], device=dev), vocab_size=7, device=dev, dtype=torch.float64)
    with torch.no_grad():
        ad_1e16.u_proj.fill_(1.0)
        ad_1e16.c_head.fill_(1e16)
    ppl_1e16 = evaluate_full_vocab_ppl_v73(zm, [torch.tensor([[0, 1]], device=dev)], adapter=ad_1e16, vocab_chunk_size=3)
    assert bool(ppl_1e16["ok"].item()) and abs(float(ppl_1e16["ppl"].item()) - 2.0) < 1e-12
    # Chunked greedy argmax bit-for-bit parity + B07 NaN fail-closed (`-1`, `valid=False`)!
    next_chunked, v_ok = chunked_greedy_next_token_v73(h_ref, mini_tgt.lm_head.weight, adapter=ad, vocab_chunk_size=11, return_valid=True)
    assert bool(v_ok.all().item()) and torch.equal(next_chunked, z_ref.argmax(dim=-1))
    ad_nan = usp73.SkillPortAdapterV73(1, 1, torch.tensor([1, 2], device=dev), vocab_size=7, device=dev, dtype=torch.float64)
    with torch.no_grad():
        ad_nan.u_proj.fill_(float("nan"))
        ad_nan.c_head.fill_(1.0)
    tok_nan, ok_nan = chunked_greedy_next_token_v73(torch.ones((1, 1), device=dev, dtype=torch.float64), zm.lm_head.weight, adapter=ad_nan, vocab_chunk_size=3, return_valid=True)
    assert (not bool(ok_nan[0].item())) and int(tok_nan[0].item()) == -1
    # B03: Batched `B=2` EOS stops cleanly on step 0 (`lengths=[1, 1]`, post-EOS masked to `-1`, `sync_early_stop` -> shape `(2, 1)`)!
    with torch.no_grad():
        zm.lm_head.weight[1, 0] = 5.0
    dec_b2 = greedy_decode_chunked_v73(zm, torch.zeros((2, 2), device=dev, dtype=torch.int64), max_new_tokens=3, eos_token_id=1, return_details=True, vocab_chunk_size=3)
    assert dec_b2["lengths"].tolist() == [1, 1] and dec_b2["tokens"][:, 1:].tolist() == [[-1, -1], [-1, -1]]
    dec_b2_sync = greedy_decode_chunked_v73(zm, torch.zeros((2, 2), device=dev, dtype=torch.int64), max_new_tokens=3, eos_token_id=1, sync_early_stop=True, vocab_chunk_size=3)
    assert tuple(dec_b2_sync.shape) == (2, 1)

    # B05/R2-03: Exact orthogonal dominant direction `[2, 1024]`, `[520, 1024]` large-N orthogonal-to-sketch,
    # AND rank-2-at-4 returns `ok=False`!
    y_b05 = torch.zeros((2, 1024), device=dev, dtype=torch.float64)
    y_b05[0, 0] = 1.0
    y_b05[1, 1:33] = 0.99
    y_b05[1, -33:-1] = 0.99
    v_b05, ok_b05 = _device_top_r_right_directions(y_b05, 1)
    assert bool(ok_b05.item()) and abs(float((y_b05 @ v_b05).square().sum().item()) - 62.7264) < 1e-8
    y_r2 = torch.randn((8, 2), device=dev, dtype=torch.float64) @ torch.randn((2, 16), device=dev, dtype=torch.float64)
    _, ok_r4 = _device_top_r_right_directions(y_r2, 4)
    assert not bool(ok_r4.item())
    # R2-03 large-N (> 512) adversarial check: dominant rank-1 vector orthogonal to irrational sketch!
    torch.manual_seed(101)
    k_ln = 128
    y_ln = torch.zeros((520, k_ln), device=dev, dtype=torch.float64)
    q_ln, _ = torch.linalg.qr(torch.randn((k_ln, 5), device=dev, dtype=torch.float64))
    y_ln[:4] = torch.diag(torch.tensor([5.0, 4.0, 3.0, 2.0], device=dev, dtype=torch.float64)) @ q_ln[:, :4].T
    y_ln[4:] = (10.0 / math.sqrt(516.0)) * q_ln[:, 4:5].T  # dominant s=10.0 spread across 516 rows!
    v_ln, ok_ln = _device_top_r_right_directions(y_ln, 4)
    assert bool(ok_ln.item())
    # Must capture dominant s=10.0 + 5.0 + 4.0 + 3.0 -> energy = 100 + 25 + 16 + 9 = 150.0 (NOT 54.0!)
    assert abs(float((y_ln @ v_ln).square().sum().item()) - 150.0) < 1e-4

    # B04/R2-02: Unregularized (`adapter_solve_reg=0.0`) singular Fisher solve MUST be rejected
    # across BOTH `seed=0` AND `seed=246` (coordinate-independent `tr(A) * tr(A^{-1})` check)!
    for bad_seed in (0, 246):
        torch.manual_seed(bad_seed)
        xa_b4 = torch.randn((4, 2), device=dev, dtype=torch.float64)
        xb_b4 = torch.randn((4, 2), device=dev, dtype=torch.float64)
        xb_b4[1] = xb_b4[0]
        s_b4 = torch.zeros((4, 3), device=dev, dtype=torch.float64)
        t_b4 = s_b4.clone()
        t_b4[:2, :2] = torch.randn((2, 2), device=dev, dtype=torch.float64)
        cfg_b4 = RealCodePortConfigV73(
            k_shared_code_tokens=2, num_graft_layers=0, adapter_rank=2,
            adapter_solve_reg=0.0, adapter_lambda_grid=(0.0,), jacobi_sweeps=6, power_iters=4,
        )
        raw_b4 = fit_large_k_shared_code_adapter_v73(
            xa_b4, xb_b4, t_b4, s_b4, 2, xb_b4, t_b4, s_b4, 2, xb_b4, t_b4, s_b4, 2,
            torch.tensor([0, 1], device=dev), 8, cfg_b4,
        )
        m_b4 = export_large_k_adapter_metrics_v73(raw_b4, cfg_b4)
        assert (not m_b4["certificate_valid"]) and m_b4["accepted"] == 0.0 and m_b4["pareto_all_ok"] == 0.0

    # R2-08: Stage 1 upfront entry validation rejects bad prompt/PPL/event contracts BEFORE capture or 0-layer exit!
    mini_src_v = usp73.MiniHybridGatedDeltaSourceV73(vocab_size=64, hidden_size=20, num_layers=2, device=dev, dtype=torch.float32).eval()
    mini_tgt_v = usp73.MiniDenseAttentionTargetV73(vocab_size=64, hidden_size=16, num_layers=2, device=dev, dtype=torch.float32).eval()
    p_ok = [(torch.tensor([[1, 2, 3]], device=dev), None), (torch.tensor([[2, 3, 4]], device=dev), None)]
    ev_ok = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int64)
    z_ok = torch.zeros((2, 5), device=dev, dtype=torch.float64)
    cfg_v0 = RealCodePortConfigV73(k_shared_code_tokens=4, num_graft_layers=0, adapter_rank=2)
    for bad_s1 in (
        lambda: graft_multilayer_ffn_protected_v73(
            mini_src_v, mini_tgt_v,
            source_fit_prompts=[(torch.empty((0, 3), device=dev, dtype=torch.int64), None), p_ok[1]],
            target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok, source_val_event_logits=z_ok,
            n_skill_val=1, target_val_base_ppl_batches=[torch.tensor([[1, 2]], device=dev)],
            source_event_ids=ev_ok, target_event_ids=ev_ok, cfg=cfg_v0,
        ),
        lambda: graft_multilayer_ffn_protected_v73(
            mini_src_v, mini_tgt_v,
            source_fit_prompts=p_ok, target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok,
            source_val_event_logits=z_ok, n_skill_val=1,
            target_val_base_ppl_batches=[torch.tensor([[1]], device=dev)],
            source_event_ids=ev_ok, target_event_ids=ev_ok, cfg=cfg_v0,
        ),
        lambda: graft_multilayer_ffn_protected_v73(
            mini_src_v, mini_tgt_v,
            source_fit_prompts=p_ok, target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok,
            source_val_event_logits=torch.zeros((2, 4), device=dev, dtype=torch.float64), n_skill_val=1,
            target_val_base_ppl_batches=[torch.tensor([[1, 2]], device=dev)],
            source_event_ids=ev_ok, target_event_ids=ev_ok, cfg=cfg_v0,
        ),
        lambda: graft_multilayer_ffn_protected_v73(
            mini_src_v, mini_tgt_v,
            source_fit_prompts=p_ok, target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok,
            source_val_event_logits=z_ok, n_skill_val=1,
            target_val_base_ppl_batches=[torch.tensor([[1, 2]], device=dev)],
            source_event_ids=ev_ok[:3], target_event_ids=ev_ok, cfg=cfg_v0,
        ),
    ):
        try:
            bad_s1()
            raise AssertionError("Stage 1 entry validation must reject malformed inputs")
        except ValueError:
            pass
    # R3-01: Singular nullspace Fisher (`nullspace_ok == 0`) while `pareto_lam_1` succeeds MUST roll back to zero!
    torch.manual_seed(77)
    xa_r31 = torch.randn((4, 2), device=dev, dtype=torch.float64)
    xb_r31 = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], device=dev, dtype=torch.float64)
    s_r31 = torch.zeros((4, 3), device=dev, dtype=torch.float64)
    t_r31 = s_r31.clone()
    t_r31[:2, :2] = torch.tensor([[1.5, -1.5], [1.5, -1.5]], device=dev, dtype=torch.float64)
    cfg_r31 = RealCodePortConfigV73(
        k_shared_code_tokens=2, num_graft_layers=0, adapter_rank=2,
        adapter_solve_reg=0.0, adapter_lambda_grid=(1.0,), jacobi_sweeps=6, power_iters=4,
    )
    raw_r31 = fit_large_k_shared_code_adapter_v73(
        xa_r31, xb_r31, t_r31, s_r31, 2, xb_r31, t_r31, s_r31, 2, xb_r31, t_r31, s_r31, 2,
        torch.tensor([0, 1], device=dev), 8, cfg_r31,
    )
    m_r31 = export_large_k_adapter_metrics_v73(raw_r31, cfg_r31)
    assert (not m_r31["certificate_valid"]) and m_r31["accepted"] == 0.0
    assert float(raw_r31["adapter"].u_proj.abs().amax().item()) == 0.0
    assert float(raw_r31["adapter"].c_head.abs().amax().item()) == 0.0

    # R3-02: Provable norm upper bound on `[540, 600]` (> 512 in both dims) rejects hidden dominant direction!
    torch.manual_seed(102)
    q_540, _ = torch.linalg.qr(torch.randn((600, 5), device=dev, dtype=torch.float64))
    y_540 = torch.zeros((540, 600), device=dev, dtype=torch.float64)
    y_540[:4] = torch.diag(torch.tensor([5.0, 4.0, 3.0, 2.0], device=dev, dtype=torch.float64)) @ q_540[:, :4].T
    y_540[4:] = (12.0 / math.sqrt(536.0)) * q_540[:, 4:5].T
    v_540, ok_540 = _device_top_r_right_directions(y_540, 4)
    assert (not bool(ok_540.item())) or abs(float((y_540 @ v_540).square().sum().item()) - 194.0) < 1e-2

    # R2-08/R3-04: Duplicate all-zero event_ids MUST invalidate Stage 1 (`baseline_ok == False`, 0 layers accepted,
    # AND ZERO in-place mutations to `down_proj.weight._version` during sweep!)
    dp_ver_before = [get_ffn_down_proj_v73(lyr).weight._version for lyr in get_decoder_layers_v73(mini_tgt_v)]
    rep_bad_ev = graft_multilayer_ffn_protected_v73(
        mini_src_v, mini_tgt_v,
        source_fit_prompts=p_ok, target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok,
        source_val_event_logits=z_ok, n_skill_val=1,
        target_val_base_ppl_batches=[torch.tensor([[1, 2, 3]], device=dev)],
        source_event_ids=torch.zeros(4, device=dev, dtype=torch.int64),
        target_event_ids=torch.zeros(4, device=dev, dtype=torch.int64),
        cfg=RealCodePortConfigV73(k_shared_code_tokens=4, num_graft_layers=1, ffn_base_lambda_grid=(1.0,), ffn_alpha_grid=(0.5,), adapter_rank=2),
    )
    dp_ver_after = [get_ffn_down_proj_v73(lyr).weight._version for lyr in get_decoder_layers_v73(mini_tgt_v)]
    assert (not rep_bad_ev["baseline_ok"]) and rep_bad_ev["layers_accepted"] == 0
    assert dp_ver_before == dp_ver_after, f"down_proj.weight mutated during rejected sweep: {dp_ver_before} -> {dp_ver_after}"

    # 4. Large-K (`K=128, r=8`) adapter recovery + UR12 full-vocab parity + NaN rollback!
    torch.manual_seed(29)
    v_lk, d_a_lk, d_b_lk, k_lk, r_lk = 256, 36, 24, 128, 8
    w_head_lk = torch.randn((v_lk, d_b_lk), device=dev, dtype=torch.float64) * 0.2
    ev_lk = torch.arange(2, 2 + k_lk, device=dev, dtype=torch.int64)
    # Realistic code-vs-prose subspace separation (skill mostly in first 12 dims, base in last 12 dims)
    def _make_domain_x(n_s: int, n_b: int, d_dim: int) -> torch.Tensor:
        xs = torch.randn((n_s, d_dim), device=dev, dtype=torch.float64) * 0.15
        xs[:, : d_dim // 2] = torch.randn((n_s, d_dim // 2), device=dev, dtype=torch.float64)
        xb = torch.randn((n_b, d_dim), device=dev, dtype=torch.float64) * 0.15
        xb[:, d_dim // 2 :] = torch.randn((n_b, d_dim - d_dim // 2), device=dev, dtype=torch.float64)
        return torch.cat((xs, xb), dim=0)

    x_a_f = _make_domain_x(24, 24, d_a_lk)
    m_ab = torch.zeros((d_a_lk, d_b_lk), device=dev, dtype=torch.float64)
    m_ab[: d_a_lk // 2, : d_b_lk // 2] = torch.randn((d_a_lk // 2, d_b_lk // 2), device=dev, dtype=torch.float64) * 0.35
    m_ab[d_a_lk // 2 :, d_b_lk // 2 :] = torch.randn((d_a_lk - d_a_lk // 2, d_b_lk - d_b_lk // 2), device=dev, dtype=torch.float64) * 0.35
    x_b_f = x_a_f @ m_ab
    x_b_v = _make_domain_x(12, 12, d_a_lk) @ m_ab
    x_b_t = _make_domain_x(12, 12, d_a_lk) @ m_ab
    u_true = torch.zeros((d_b_lk, r_lk), device=dev, dtype=torch.float64)
    u_true[: d_b_lk // 2, :] = torch.randn((d_b_lk // 2, r_lk), device=dev, dtype=torch.float64) * 0.35
    c_true = torch.randn((r_lk, k_lk), device=dev, dtype=torch.float64) * 0.5
    s_f = usp73.extract_chunked_event_logits_v73(x_b_f, w_head_lk, ev_lk, vocab_chunk_size=64)
    s_v = usp73.extract_chunked_event_logits_v73(x_b_v, w_head_lk, ev_lk, vocab_chunk_size=64)
    s_t = usp73.extract_chunked_event_logits_v73(x_b_t, w_head_lk, ev_lk, vocab_chunk_size=64)
    t_f, t_v, t_t = s_f.clone(), s_v.clone(), s_t.clone()
    t_f[:24, :k_lk] += (x_b_f[:24] @ u_true) @ c_true
    t_v[:12, :k_lk] += (x_b_v[:12] @ u_true) @ c_true
    t_t[:12, :k_lk] += (x_b_t[:12] @ u_true) @ c_true
    cfg_lk = RealCodePortConfigV73(
        k_shared_code_tokens=k_lk, num_graft_layers=0, adapter_rank=r_lk,
        adapter_lambda_grid=(0.0, 0.1, 1.0, 10.0, 100.0), adapter_max_base_kl_budget=0.05,
        adapter_k_block_size=32, vocab_chunk_size=64, jacobi_sweeps=12, power_iters=8,
    )
    raw_lk = fit_large_k_shared_code_adapter_v73(
        x_a_f, x_b_f, t_f, s_f, 24, x_b_v, t_v, s_v, 12, x_b_t, t_t, s_t, 12, ev_lk, v_lk, cfg_lk
    )
    m_lk = export_large_k_adapter_metrics_v73(raw_lk, cfg_lk)
    assert m_lk["certificate_valid"] and m_lk["accepted"] == 1.0
    assert m_lk["test_skill_kl_post"] < 0.5 * m_lk["test_skill_kl_pre"]
    # UR12 full-vocab verification on K=128 adapter!
    ur12_lk = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
        x_b_t[12:], w_head_lk, x_b_t[12:], w_head_lk,
        event_token_ids=ev_lk, event_delta_logits=raw_lk["adapter"].delta_event_logits(x_b_t[12:]),
        vocab_chunk_size=64, context_chunk_size=6,
    )
    ur12_diff = abs(float(ur12_lk["kl"].item()) - m_lk["test_base_kl_post"])
    assert ur12_diff < 1e-12, f"UR12 K=128 diff too large: {ur12_diff}"
    # NaN rollback check
    t_f_nan = t_f.clone()
    t_f_nan[0, 0] = float("nan")
    raw_nan = fit_large_k_shared_code_adapter_v73(
        x_a_f, x_b_f, t_f_nan, s_f, 24, x_b_v, t_v, s_v, 12, x_b_t, t_t, s_t, 12, ev_lk, v_lk, cfg_lk
    )
    assert float(raw_nan["adapter"].u_proj.abs().amax().item()) == 0.0
    assert float(raw_nan["adapter"].c_head.abs().amax().item()) == 0.0

    # 5. 4-Dtype `#666`/`#786` FakeTensorMode(device="cuda:0") Purity Gate (`0` traps!)
    fk_traps: List[str] = []
    _FORBIDDEN = frozenset(
        {
            "aten::nonzero", "aten::nonzero_numpy", "aten::nonzero_static",
            "aten::_local_scalar_dense", "aten::_linalg_check_errors",
            "aten::equal", "aten::masked_select",
            "aten::linalg_svd", "aten::_linalg_svd",
            "aten::linalg_qr", "aten::geqrf", "aten::qr",
            "aten::linalg_eigh", "aten::_linalg_eigh", "aten::bincount",
        }
    )
    _VIEWS = frozenset(
        {
            "aten::view", "aten::_unsafe_view", "aten::reshape", "aten::expand",
            "aten::slice", "aten::select", "aten::t", "aten::transpose",
            "aten::permute", "aten::as_strided", "aten::detach", "aten::alias",
        }
    )

    class _CodePortFakeCudaSpy(TorchDispatchMode):
        def __init__(self, *, vocab_size: int, batch_tokens: int) -> None:
            self.vocab_size = vocab_size
            self.batch_tokens = batch_tokens

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            schema = func._schema.name
            kw = kwargs or {}
            if schema in _FORBIDDEN:
                fk_traps.append(schema)
            if schema == "aten::index" and len(args) >= 2:
                for it in args[1]:
                    if isinstance(it, torch.Tensor) and it.dtype == torch.bool:
                        fk_traps.append("bool_index")
            in_t = usp73._walk_tensors((args, kw))
            if any(t_in.device.type != "cuda" or str(t_in.device) != "cuda:0" for t_in in in_t):
                fk_traps.append(f"bad_in_dev:{schema}")
            out_r = func(*args, **kw)
            for t_out in usp73._walk_tensors(out_r):
                if str(t_out.device) != "cuda:0":
                    fk_traps.append(f"bad_out_dev:{schema}:{t_out.device}")
                if schema not in _VIEWS:
                    if t_out.ndim >= 2:
                        if int(t_out.shape[-1]) >= self.vocab_size and int(t_out.shape[-2]) >= 1:
                            fk_traps.append(f"big_MV:{schema}:{tuple(int(s) for s in t_out.shape)}")
                        if int(t_out.shape[-2]) >= self.vocab_size and int(t_out.shape[-1]) >= 1:
                            fk_traps.append(f"big_VM:{schema}:{tuple(int(s) for s in t_out.shape)}")
                    if int(t_out.numel()) >= self.batch_tokens * self.vocab_size:
                        fk_traps.append(f"numel_MV:{schema}:{tuple(int(s) for s in t_out.shape)}")
            return out_r

    with FakeTensorMode(allow_non_fake_inputs=False):
        fk_dev = torch.device("cuda:0")
        v_fk, k_fk = 509, 64
        # 5 spy positive controls (CPU factory, cuda:1 factory, [16, 509], [509, 16], linalg.eigh)
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((2,), device="cpu")
        assert any(t.startswith("bad_out_dev:") for t in fk_traps); fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((2,), device="cuda:1")
        assert any(t.startswith("bad_out_dev:") for t in fk_traps); fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((16, v_fk), device=fk_dev)
        assert any(t.startswith("big_MV:") for t in fk_traps); fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((v_fk, 16), device=fk_dev)
        assert any(t.startswith("big_VM:") for t in fk_traps); fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.linalg.eigh(torch.eye(2, device=fk_dev))
        assert any("eigh" in t for t in fk_traps); fk_traps.clear()

        fk_ev = torch.arange(1, 1 + k_fk, device=fk_dev, dtype=torch.int64)
        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            fk_src = usp73.MiniHybridGatedDeltaSourceV73(vocab_size=v_fk, hidden_size=20, num_layers=2, device=fk_dev, dtype=fk_dt)
            fk_tgt = usp73.MiniDenseAttentionTargetV73(vocab_size=v_fk, hidden_size=16, num_layers=2, device=fk_dev, dtype=fk_dt)
            fk_ad = usp73.SkillPortAdapterV73(16, 4, fk_ev, vocab_size=v_fk, device=fk_dev, dtype=fk_dt)
            fk_seq = torch.randint(0, v_fk, (2, 8), device=fk_dev, dtype=torch.int64)
            fk_prompts = [(fk_seq, torch.ones_like(fk_seq)), (fk_seq, torch.ones_like(fk_seq))]
            fk_xa = torch.randn((12, 20), device=fk_dev, dtype=fk_dt)
            fk_xb = torch.randn((12, 16), device=fk_dev, dtype=fk_dt)
            fk_z = torch.randn((12, k_fk + 1), device=fk_dev, dtype=torch.float64)
            fk_z_val = torch.randn((4, k_fk + 1), device=fk_dev, dtype=torch.float64)
            fk_cfg_s1 = RealCodePortConfigV73(
                k_shared_code_tokens=k_fk, num_graft_layers=2, ffn_base_lambda_grid=(1.0,), ffn_alpha_grid=(0.5,),
                adapter_rank=4, adapter_lambda_grid=(0.0, 1.0), adapter_k_block_size=32,
                vocab_chunk_size=128, context_chunk_size=8, jacobi_sweeps=6, power_iters=4,
            )
            with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
                _ = evaluate_full_vocab_ppl_v73(fk_tgt, [fk_seq], adapter=fk_ad, vocab_chunk_size=128, context_chunk_size=8)
                # B03: Pure-device batched greedy decode WITH `eos_token_id=1` (0 `.item()` traps!)
                _ = greedy_decode_chunked_v73(
                    fk_tgt, fk_seq[:, :4], max_new_tokens=3, adapter=fk_ad, eos_token_id=1, return_details=True, vocab_chunk_size=128
                )
                # B02: Actual multi-layer Stage 1 (`num_graft_layers=2, sync_report=False`) under strict FakeCUDA!
                fk_s1 = graft_multilayer_ffn_protected_v73(
                    fk_src, fk_tgt,
                    source_fit_prompts=fk_prompts, target_fit_prompts=fk_prompts, n_skill_fit=2,
                    target_val_prompts=fk_prompts, source_val_event_logits=fk_z_val, n_skill_val=2,
                    target_val_base_ppl_batches=[fk_seq],
                    source_event_ids=fk_ev, target_event_ids=fk_ev,
                    cfg=fk_cfg_s1, sync_report=False,
                )
                assert fk_s1["layer_summary"].device.type == "cuda"
                fk_raw = fit_large_k_shared_code_adapter_v73(
                    fk_xa, fk_xb, fk_z, fk_z, 6, fk_xb, fk_z, fk_z, 6, fk_xb, fk_z, fk_z, 6, fk_ev, v_fk, fk_cfg_s1
                )
                assert fk_raw["device_summary"].device.type == "cuda"
    assert len(fk_traps) == 0, f"#666/#786 FakeCUDA purity traps: {fk_traps}"

    return {
        "status": "PASS",
        "elapsed_sec": time.perf_counter() - t0,
        "bijection_shared_tokens": bij["n_shared_total"],
        "large_k_test_skill_pre": m_lk["test_skill_kl_pre"],
        "large_k_test_skill_post": m_lk["test_skill_kl_post"],
        "large_k_ur12_diff": ur12_diff,
        "sandbox_timeout_sec": r_to["elapsed_sec"],
        "fake_cuda_purity_traps": 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chord v7.3 Real Multi-Token Cross-Architecture Code Skill Porting (0 Gradient Steps)"
    )
    parser.add_argument("--self-test", action="store_true", help="Run exhaustive self-test + 4-dtype FakeCUDA purity gate")
    parser.add_argument("--smoke", action="store_true", help="Run miniature cross-architecture real-code porting smoke")
    parser.add_argument("--source-hf", type=str, default=None, help="Live HF source model (paired with --target-hf)")
    parser.add_argument("--target-hf", type=str, default=None, help="Live HF target model (paired with --source-hf)")
    parser.add_argument("--k-shared-tokens", type=int, default=None, help="Shared Python code event count K (default: 1024)")
    parser.add_argument("--num-graft-layers", type=int, default=None, help="Top-M target layers for FFN grafting (default: 4)")
    parser.add_argument("--adapter-rank", type=int, default=None, help="Low-rank shared-code adapter rank r (default: 32)")
    parser.add_argument("--max-base-kl", type=float, default=None, help="Adapter base prose KL budget (default: 0.01)")
    parser.add_argument("--n-fit", type=int, default=None, help="Fit code/prose prefixes per split (default: 128)")
    parser.add_argument("--n-val", type=int, default=None, help="Val code/prose prefixes per split (default: 64)")
    parser.add_argument("--n-test", type=int, default=None, help="Test code/prose prefixes per split (default: 64)")
    parser.add_argument("--n-mbpp", type=int, default=None, help="MBPP sanitized test problems to execute (default: 50)")
    parser.add_argument("--eval-ppl-tokens", type=int, default=None, help="Held-out tokens for Code/Prose PPL (default: 32768)")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max greedy decode tokens per MBPP problem (default: 256)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional strict RFC-8259 JSON output path")
    parser.add_argument("--seed", type=int, default=20260703, help="Deterministic RNG seed")
    args = parser.parse_args(argv)

    usp73._check_int(args.seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    if (args.source_hf is None) != (args.target_hf is None):
        parser.error("--source-hf and --target-hf must be supplied together")

    live_only_flags = [
        f
        for f, v in (
            ("--k-shared-tokens", args.k_shared_tokens),
            ("--num-graft-layers", args.num_graft_layers),
            ("--adapter-rank", args.adapter_rank),
            ("--max-base-kl", args.max_base_kl),
            ("--n-fit", args.n_fit),
            ("--n-val", args.n_val),
            ("--n-test", args.n_test),
            ("--n-mbpp", args.n_mbpp),
            ("--eval-ppl-tokens", args.eval_ppl_tokens),
            ("--max-new-tokens", args.max_new_tokens),
        )
        if v is not None
    ]
    is_live = args.source_hf is not None and args.target_hf is not None
    # B15/R2-10: Enforce strict 3-way mutual exclusion across `--self-test`, `--smoke`, and live HF mode!
    if int(args.self_test) + int(args.smoke) + int(is_live) > 1:
        parser.error("--self-test, --smoke, and --source-hf/--target-hf are mutually exclusive")
    if live_only_flags and not is_live:
        parser.error(
            f"Live-HF-only flags ({', '.join(live_only_flags)}) cannot be passed without --source-hf and --target-hf"
        )

    n_fit = 128 if args.n_fit is None else args.n_fit
    n_val = 64 if args.n_val is None else args.n_val
    n_test = 64 if args.n_test is None else args.n_test
    n_mbpp = 50 if args.n_mbpp is None else args.n_mbpp
    eval_ppl_tokens = 32768 if args.eval_ppl_tokens is None else args.eval_ppl_tokens
    usp73._check_int(n_fit, "n_fit", min_val=4, max_val=10000)
    usp73._check_int(n_val, "n_val", min_val=4, max_val=10000)
    usp73._check_int(n_test, "n_test", min_val=4, max_val=10000)
    usp73._check_int(n_mbpp, "n_mbpp", min_val=1, max_val=500)
    usp73._check_int(eval_ppl_tokens, "eval_ppl_tokens", min_val=512, max_val=1000000)

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=1024 if args.k_shared_tokens is None else args.k_shared_tokens,
        num_graft_layers=4 if args.num_graft_layers is None else args.num_graft_layers,
        adapter_rank=32 if args.adapter_rank is None else args.adapter_rank,
        adapter_max_base_kl_budget=0.01 if args.max_base_kl is None else args.max_base_kl,
        max_new_tokens=256 if args.max_new_tokens is None else args.max_new_tokens,
    )
    cfg.validate()
    if is_live:
        usp73._validate_model_locator(args.source_hf, "source_hf")
        usp73._validate_model_locator(args.target_hf, "target_hf")

    if not args.self_test and not args.smoke and not is_live:
        parser.print_help()
        return 0

    # B15/R2-10: Always emit ONE single valid strict RFC-8259 JSON document to stdout!
    if args.self_test:
        st_res = _run_self_test()
        print(ev73.dump_strict_json(st_res, indent=2))
        return 0
    if args.smoke:
        rep = _run_smoke(output_json=args.output_json, seed=args.seed)
        sm_summary = {
            "smoke_bijection_selected": rep["shared_vocab_bijection"]["n_selected"],
            "smoke_stage1_accepted": rep["stage1_multilayer_ffn_graft"]["layers_accepted"],
            "smoke_stage2_accepted": bool(rep["stage2_shared_code_adapter"]["accepted"] >= 0.5),
            "smoke_stage2_certificate_valid": rep["stage2_shared_code_adapter"]["certificate_valid"],
            "smoke_stage2_skill_pre": rep["stage2_shared_code_adapter"]["test_skill_kl_pre"],
            "smoke_stage2_skill_post": rep["stage2_shared_code_adapter"]["test_skill_kl_post"],
            "smoke_stage2_base_post": rep["stage2_shared_code_adapter"]["test_base_kl_post"],
            "smoke_code_ppl_pre": rep["heldout_full_vocab_ppl"]["base_code_ppl"],
            "smoke_code_ppl_post": rep["heldout_full_vocab_ppl"]["ported_code_ppl"],
            "smoke_sandbox_delta_pass_pct": rep["sandbox_flip_smoke"]["delta_pass_at_1_pct"],
        }
        print(ev73.dump_strict_json(sm_summary, indent=2))
        return 0
    if is_live:
        rep = _run_live_hf_real_code_port(
            args.source_hf,
            args.target_hf,
            cfg=cfg,
            n_fit=n_fit,
            n_val=n_val,
            n_test=n_test,
            n_mbpp_eval=n_mbpp,
            eval_ppl_tokens=eval_ppl_tokens,
            output_json=args.output_json,
            seed=args.seed,
        )
        print(
            ev73.dump_strict_json(
                {
                    "certificate_valid": rep["certificate_valid"],
                    "shared_vocab_bijection": rep["shared_vocab_bijection"],
                    "stage1_multilayer_ffn_graft": rep["stage1_multilayer_ffn_graft"],
                    "stage2_shared_code_adapter": rep["stage2_shared_code_adapter"],
                    "ur12_full_vocab_verification": rep["ur12_full_vocab_verification"],
                    "heldout_full_vocab_ppl": rep["heldout_full_vocab_ppl"],
                    "functional_mbpp_eval": rep["functional_mbpp_eval"],
                    "timings_sec": rep["timings_sec"],
                    "vram_bytes": rep["vram_bytes"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
