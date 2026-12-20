# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Configuration, dtype selection, UR12 tolerances, and v7.3 dependency helpers for skill porting."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from chord_v80.hub.hf_unwrap import select_runtime_dtype_v80

REAL_CODE_SKILL_PORT_SCHEMA_V73 = "chord.v7_3.real_code_skill_porting.v1"
FUNCTIONAL_SKILL_TRIAL_SCHEMA_V80 = "chord.v8_0.functional_skill_transfer.v1"
_MAX_VALID_SEED = (1 << 63) - 1

# Canonical Python code syntax/keyword/indentation/builtin strings used as tie-breakers
# when ranking shared BPE tokens alongside empirical Python corpus frequencies.
_PYTHON_PRIORITY_STRINGS: tuple[str, ...] = (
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

_V70_TRANSPORT_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "v7_0_transport"
_CACHED_V73_DEPS: tuple[Any, Any] | None = None


def load_v73_transport_deps() -> tuple[Any, Any]:
    """Import and cache cleared ``unified_skill_porting_v73`` and ``eval_suite_v73`` modules."""
    global _CACHED_V73_DEPS
    if _CACHED_V73_DEPS is None:
        v70_str = str(_V70_TRANSPORT_DIR)
        if v70_str not in sys.path:
            sys.path.insert(0, v70_str)
        import eval_suite_v73 as ev73
        import unified_skill_porting_v73 as usp73

        _CACHED_V73_DEPS = (usp73, ev73)
    return _CACHED_V73_DEPS


@dataclass(frozen=True)
class RealCodePortConfigV73:
    """Configuration for multi-layer FFN + large-K shared-code-vocab skill porting."""

    k_shared_code_tokens: int = 1024
    num_graft_layers: int = 4
    ffn_base_lambda_grid: tuple[float, ...] = (1.0, 10.0, 100.0)
    ffn_alpha_grid: tuple[float, ...] = (0.25, 0.5, 1.0)
    ffn_solve_reg: float = 1e-5
    ffn_ridge_rho: float = 1.0
    min_layer_kl_drop: float = 1e-4
    max_layer_base_kl: float = 0.01
    max_base_ppl_rel_increase: float = 0.02
    adapter_rank: int = 32
    adapter_ridge_rho: float = 1.0
    adapter_solve_reg: float = 1e-6
    adapter_nullspace_tol: float = 1e-10
    adapter_lambda_grid: tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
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
        source_vocab_size: int | None = None,
        target_vocab_size: int | None = None,
        target_hidden_size: int | None = None,
        target_num_layers: int | None = None,
    ) -> None:
        usp73, _ = load_v73_transport_deps()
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
        # R2-11: Cap adapter_rank <= 2048 so even a single [1, r, r] FP64 Fisher Gram stays <= 32 MiB!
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
                    f"k_shared_code_tokens ({self.k_shared_code_tokens}) must be <= source_vocab_size - 2 "
                    f"({source_vocab_size - 2})"
                )
        if target_vocab_size is not None:
            usp73._check_int(target_vocab_size, "target_vocab_size", min_val=3)
            if self.k_shared_code_tokens > target_vocab_size - 2:
                raise ValueError(
                    f"k_shared_code_tokens ({self.k_shared_code_tokens}) must be <= target_vocab_size - 2 "
                    f"({target_vocab_size - 2})"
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


@dataclass(frozen=True)
class NineArmTrialConfigV80:
    """Configuration for the preregistered 9-arm 200+-problem functional skill-transfer trial."""

    min_test_tasks: int = 200
    max_test_tasks: int | None = None
    n_random_seeds: int = 5
    recipient_eta: float = 0.25
    decode_batch_size: int = 32
    sync_check_interval: int = 16
    sandbox_workers: int = 8
    n_bootstrap: int = 10000
    max_syntax_regressions: int = 0
    max_combined_prose_kl: float = 0.01
    max_prose_ppl_ratio: float = 1.02
    max_code_ppl_ratio: float = 1.02
    control_match_tol: float = 0.05
    require_val_pass_gain: bool = True
    allow_unqualified_diagnostic_eval: bool = False
    use_cuda_graph: bool = True
    historical_eval_ids: tuple[int, ...] = (
        11, 12, 14, 16, 17, 18, 19, 20, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 67, 68,
        69, 70, 71, 72, 74, 75, 77, 79, 80, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
        93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
    )

    def validate(self) -> None:
        usp73, _ = load_v73_transport_deps()
        usp73._check_int(self.min_test_tasks, "min_test_tasks", min_val=1, max_val=2000)
        if self.max_test_tasks is not None:
            usp73._check_int(self.max_test_tasks, "max_test_tasks", min_val=self.min_test_tasks, max_val=2000)
        usp73._check_int(self.n_random_seeds, "n_random_seeds", min_val=1, max_val=32)
        usp73._check_float(self.recipient_eta, "recipient_eta", min_val=0.0, strict_min=True)
        if self.recipient_eta >= 1.0:
            raise ValueError(f"recipient_eta must be < 1.0, got {self.recipient_eta}")
        usp73._check_int(self.decode_batch_size, "decode_batch_size", min_val=1, max_val=256)
        usp73._check_int(self.sync_check_interval, "sync_check_interval", min_val=0, max_val=4096)
        usp73._check_int(self.sandbox_workers, "sandbox_workers", min_val=1, max_val=32)
        usp73._check_int(self.n_bootstrap, "n_bootstrap", min_val=100, max_val=200000)
        usp73._check_int(self.max_syntax_regressions, "max_syntax_regressions", min_val=0, max_val=1000)
        usp73._check_float(self.max_combined_prose_kl, "max_combined_prose_kl", min_val=0.0, strict_min=False)
        usp73._check_float(self.max_prose_ppl_ratio, "max_prose_ppl_ratio", min_val=1.0, strict_min=False)
        usp73._check_float(self.max_code_ppl_ratio, "max_code_ppl_ratio", min_val=1.0, strict_min=False)
        usp73._check_float(self.control_match_tol, "control_match_tol", min_val=1e-6, strict_min=True)


def _select_live_cuda_dtype(
    dev: torch.device,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> torch.dtype:
    """Select hardware-supported live deployment dtype (B16/R2-11):
    Native BF16 ONLY on sm_80+ (L4/A100/H100) with non-emulated BF16 support;
    FP16 on pre-Ampere Turing T4 (cc 7.5); FP32 on CPU."""
    if dev.type != "cuda":
        return select_runtime_dtype_v80(dev)
    if compute_capability is None:
        cap_fn = getattr(torch.cuda, "get_device_capability", None)
        if not callable(cap_fn):
            return torch.float16
        try:
            major, minor = cap_fn(dev)
            compute_capability = (int(major), int(minor))
        except Exception:
            return torch.float16
    if select_runtime_dtype_v80(dev, compute_capability=compute_capability) != torch.bfloat16:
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
    event_kl: float | None,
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
) -> list[Any]:
    """Construct schema-compliant ``DatasetProvenanceV73`` descriptors for live HF runs (R2-01)."""
    _, ev73 = load_v73_transport_deps()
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
