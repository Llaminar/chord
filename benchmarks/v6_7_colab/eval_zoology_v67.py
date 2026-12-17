# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Official HazyResearch Zoology Benchmark Adapter & T4 Harness for Chord v6.7.

Integrates directly with upstream `HazyResearch/zoology` (pinned reference commit
`1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb`) with ZERO fabricated datasets or scores:

  - **Fail-Closed Upstream Loading:** Requires a real `HazyResearch/zoology` package or
    checkout (`--zoology-repo` / `ZOOLOGY_REPO` / installed package). Fails closed with
    an actionable `ImportError` if `zoology` is unavailable.
  - **Zoology-Contract Wrappers:**
      1. `ChordV67ZoologyModel`: Full `ChordV67` LM matching Zoology's exact
         `(B, L) -> (B, L, V)` logits, `return_embeddings=True`, `backbone.embeddings`,
         and `state_size(sequence_length)` contract.
      2. `ChordV67SequenceMixer`: Drop-in Zoology `sequence_mixer` compatible with
         `zoology.config.ModuleConfig(name=..., kwargs=...).instantiate(d_model=..., layer_idx=...)`.
  - **Apples-to-Apples Runner:** Compares `ChordV67` (Guarded `ChordATGOptim` `O6`,
    `rms_floor=1e-4, guard_gamma=0.1, fast_mode=True`, Lean Part V.4 `norm_box_bound=4.0`,
    exact `4N` state bytes, optional fused CUDA Megakernel v6.7) vs Zoology's official Dense MHA
    baseline (`zoology.mixers.attention.MHA` + `AdamW` + `CosineAnnealingLR`) on
    bit-identical `zoology.data.utils.prepare_data` splits scored by official
    `zoology.train.compute_metrics`.
  - **Tasks & Suites:**
      - `t4_mqar`: Official upstream `MQARConfig` across `L in {64, 128, 256, 512}`.
      - `t4_recall_all`: Official upstream `MQARConfig`, `ForgettingMQARConfig`,
        `CompositionalMQARConfig` (`task_origin="upstream_zoology"`) plus Zoology-contract
        `DataSegmentConfig` extensions for `NoisyFuzzyRecallConfig` and
        `InductionHeadConfig` (`task_origin="zoology_extension_datasegment"`).
      - `--self-test`: Fast CPU end-to-end verification against real upstream Zoology.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import functools
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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

import models_chord_v66 as v66  # noqa: E402
import models_chord_v67 as v67  # noqa: E402
import optim_chord_v67 as opt67  # noqa: E402

UPSTREAM_ZOOLOGY_REPO = "https://github.com/HazyResearch/zoology.git"
UPSTREAM_ZOOLOGY_COMMIT = "1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb"


# ---------------------------------------------------------------------------
# Strict Utilities: JSON, Seeding, Memory, Provenance
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return 0.0


def amp_autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return contextlib.nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler | None:
    if enabled and device.type == "cuda":
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Nonstandard JSON constant {val!r} is forbidden in evidence files")


def _parse_finite_float(val: str) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite JSON float {val!r} is forbidden in evidence files")
    return x


def save_json_strict(path: Path, data: dict[str, Any]) -> None:
    """Atomic RFC-8259 JSON write rejecting NaN/Inf before touching disk."""
    payload = json.dumps(data, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp, path)


def load_json_strict(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_constant, parse_float=_parse_finite_float)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def _hash_dataloader_batches(dl) -> dict[str, Any]:
    """Compute exact 64-hex SHA-256 fingerprint over all (inputs, labels) tensors in a Zoology DataLoader."""
    h_in = hashlib.sha256()
    h_lb = hashlib.sha256()
    n_examples = 0
    n_batches = 0
    for inputs, labels, _slices in dl:
        h_in.update(inputs.detach().cpu().contiguous().numpy().tobytes())
        h_lb.update(labels.detach().cpu().contiguous().numpy().tobytes())
        n_examples += int(inputs.size(0))
        n_batches += 1
    return {
        "n_batches": n_batches,
        "n_examples": n_examples,
        "inputs_sha256": h_in.hexdigest(),
        "labels_sha256": h_lb.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Fail-Closed Upstream HazyResearch/zoology Loader & Provenance
# ---------------------------------------------------------------------------

def _git_output(repo_dir: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def import_upstream_zoology(zoology_repo: Path | None = None) -> dict[str, Any]:
    """Import real upstream HazyResearch/zoology modules; fail closed if unavailable."""
    repo_candidate = zoology_repo
    if repo_candidate is None and os.environ.get("ZOOLOGY_REPO"):
        repo_candidate = Path(os.environ["ZOOLOGY_REPO"])
    if repo_candidate is not None:
        repo_resolved = repo_candidate.expanduser().resolve()
        if not (repo_resolved / "zoology" / "data" / "multiquery_ar.py").is_file():
            raise ImportError(
                f"--zoology-repo {repo_resolved} does not contain upstream zoology/data/multiquery_ar.py. "
                f"Clone {UPSTREAM_ZOOLOGY_REPO} (pinned ref {UPSTREAM_ZOOLOGY_COMMIT})."
            )
        if str(repo_resolved) not in sys.path:
            sys.path.insert(0, str(repo_resolved))

    def _cleanup_wandb_tempdirs() -> None:
        for mod_name, mod in list(sys.modules.items()):
            if not mod_name.startswith("wandb") or mod is None:
                continue
            for val in list(vars(mod).values()):
                if isinstance(val, tempfile.TemporaryDirectory):
                    try:
                        val.cleanup()
                    except Exception:
                        pass

    try:
        with warnings.catch_warnings():
            # Upstream zoology/utils.py unconditionally imports wandb, whose opentelemetry
            # shim emits a third-party DeprecationWarning under Python -Werror.
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                module=r"^(wandb\.analytics\.opentelemetry|opentelemetry)(\.|$)",
            )
            z_pkg = importlib.import_module("zoology")
            z_cfg = importlib.import_module("zoology.config")
            z_data_utils = importlib.import_module("zoology.data.utils")
            z_mqar = importlib.import_module("zoology.data.multiquery_ar")
            z_forget = importlib.import_module("zoology.data.forgetting_mqar")
            z_comp = importlib.import_module("zoology.data.compositional_mqar")
            z_circuits = importlib.import_module("zoology.data.circuits")
            z_attn = importlib.import_module("zoology.mixers.attention")
            z_mlp = importlib.import_module("zoology.mixers.mlp")
    except Exception as exc:
        raise ImportError(
            "Official upstream HazyResearch/zoology is required (refusing to fabricate synthetic scores). "
            f"Install or clone {UPSTREAM_ZOOLOGY_REPO} @ {UPSTREAM_ZOOLOGY_COMMIT} and either pass "
            "--zoology-repo /path/to/zoology (or set ZOOLOGY_REPO) with `pydantic`, `einops`, `tqdm`, `pandas`, `wandb` "
            f"in your environment. Underlying import error: {exc}"
        ) from exc
    if "wandb" in sys.modules:
        atexit.register(_cleanup_wandb_tempdirs)

    # Optional upstream modules (zoology.train imports wandb via logger; zoology.model imports torchvision)
    z_train_mod = None
    try:
        z_train_mod = importlib.import_module("zoology.train")
    except Exception:
        z_train_mod = None

    z_model_mod = None
    try:
        z_model_mod = importlib.import_module("zoology.model")
    except Exception:
        z_model_mod = None

    return {
        "zoology": z_pkg,
        "config": z_cfg,
        "data_utils": z_data_utils,
        "multiquery_ar": z_mqar,
        "forgetting_mqar": z_forget,
        "compositional_mqar": z_comp,
        "circuits": z_circuits,
        "attention": z_attn,
        "mlp": z_mlp,
        "train": z_train_mod,
        "model": z_model_mod,
    }


def collect_zoology_provenance(zmods: dict[str, Any]) -> dict[str, Any]:
    """Collect exact upstream package path, distribution version, and git commit SHA."""
    z_file = Path(zmods["multiquery_ar"].__file__).resolve()
    pkg_dir = z_file.parents[1]
    repo_root = pkg_dir.parent
    git_commit = _git_output(repo_root, "rev-parse", "HEAD")
    git_remote = _git_output(repo_root, "remote", "get-url", "origin")
    git_status = _git_output(repo_root, "status", "--porcelain")
    try:
        dist_ver = importlib.metadata.version("zoology")
    except importlib.metadata.PackageNotFoundError:
        dist_ver = None
    return {
        "upstream_repo_reference": UPSTREAM_ZOOLOGY_REPO,
        "pinned_commit_reference": UPSTREAM_ZOOLOGY_COMMIT,
        "loaded_multiquery_ar_file": str(z_file),
        "package_root": str(pkg_dir),
        "dist_version": dist_ver,
        "git_commit": git_commit,
        "git_remote": git_remote,
        "git_dirty": bool(git_status) if git_status is not None else None,
        "upstream_train_module_loaded": zmods["train"] is not None,
        "upstream_model_module_loaded": zmods["model"] is not None,
    }


def score_zoology_batch(
    zmods: dict[str, Any],
    preds: torch.Tensor,
    targets: torch.Tensor,
    slices: list[dict[str, Any]],
    ignore_index: int = -100,
) -> list[dict[str, Any]]:
    """Score predictions using upstream `zoology.train.compute_metrics` when importable, else exact equivalent."""
    if zmods["train"] is not None and hasattr(zmods["train"], "compute_metrics"):
        return zmods["train"].compute_metrics(preds, targets, slices, ignore_index=ignore_index)
    # Exact upstream formula from zoology/train.py:210-224 (only needed if optional `wandb` blocks importing zoology.train)
    results: list[dict[str, Any]] = []
    for pred, target, slc in zip(preds, targets, slices):
        mask = target != ignore_index
        acc = float((pred == target)[mask].to(torch.float64).mean().item()) if bool(mask.any().item()) else 0.0
        results.append({"accuracy": acc, **slc})
    return results


# ---------------------------------------------------------------------------
# Zoology-Contract DataSegmentConfig Extensions (Transparently Labeled!)
# ---------------------------------------------------------------------------

def build_zoology_extension_configs(zmods: dict[str, Any]) -> tuple[type, type]:
    """Construct `NoisyFuzzyRecallConfig` and `InductionHeadConfig` subclassing real `zoology.config.DataSegmentConfig`."""
    DataSegmentConfig = zmods["config"].DataSegmentConfig
    DataSegment = zmods["data_utils"].DataSegment

    class NoisyFuzzyRecallConfig(DataSegmentConfig):
        """Zoology-contract DataSegmentConfig for noisy/fuzzy 2-token key recall with distractors.

        Each memory item binds a 2-token compound key `(k1, k2) -> val`. At query time, the
        model sees either the exact pair `(k1, k2)` OR a single-slot noise-perturbed pair
        `(k1, noise)` where `k1` uniquely identifies the target value amidst noisy distractors
        (controlled by `noise_prob`). Labels are `-100` everywhere except query target slots.
        """
        name: str = "noisy_fuzzy_recall"
        num_kv_pairs: int = 8
        noise_prob: float = 0.5
        include_slices: bool = True

        def build(self, seed: int):
            if self.input_seq_len % 2 != 0:
                raise ValueError(f"input_seq_len must be even, got {self.input_seq_len}")
            if self.num_kv_pairs * 6 > self.input_seq_len:
                raise ValueError(f"input_seq_len={self.input_seq_len} too short for {self.num_kv_pairs} pairs")
            if self.vocab_size < 64:
                raise ValueError(f"vocab_size={self.vocab_size} too small for disjoint 4-band fuzzy recall")
            rng = np.random.default_rng(seed)
            q_band = self.vocab_size // 4
            k1_lo, k1_hi = 1, q_band
            k2_lo, k2_hi = q_band, 2 * q_band
            v_lo, v_hi = 2 * q_band, 3 * q_band
            noise_lo, noise_hi = 3 * q_band, self.vocab_size
            if self.num_kv_pairs > (k1_hi - k1_lo):
                raise ValueError("num_kv_pairs exceeds key band size")

            context_len = self.num_kv_pairs * 3
            inputs = rng.integers(noise_lo, noise_hi, size=(self.num_examples, self.input_seq_len + 1), dtype=np.int64)
            labels = np.full((self.num_examples, self.input_seq_len + 1), -100, dtype=np.int64)
            space = (self.input_seq_len - context_len) // 3
            if space < self.num_kv_pairs:
                raise ValueError("Insufficient query span for NoisyFuzzyRecallConfig")

            for i in range(self.num_examples):
                k1 = rng.choice(np.arange(k1_lo, k1_hi), size=self.num_kv_pairs, replace=False)
                k2 = rng.choice(np.arange(k2_lo, k2_hi), size=self.num_kv_pairs, replace=False)
                vals = rng.choice(np.arange(v_lo, v_hi), size=self.num_kv_pairs, replace=False)
                inputs[i, 0:context_len:3] = k1
                inputs[i, 1:context_len:3] = k2
                inputs[i, 2:context_len:3] = vals

                q_slots = rng.choice(space, size=self.num_kv_pairs, replace=False)
                for j in range(self.num_kv_pairs):
                    pos = context_len + int(q_slots[j]) * 3
                    inputs[i, pos] = k1[j]
                    if rng.random() < self.noise_prob:
                        inputs[i, pos + 1] = int(rng.integers(noise_lo, noise_hi))
                    else:
                        inputs[i, pos + 1] = k2[j]
                    labels[i, pos + 2] = vals[j]

            x_t = torch.from_numpy(inputs[:, :-1].copy()).long()
            y_t = torch.from_numpy(labels[:, 1:].copy()).long()
            slc = (
                {
                    "num_kv_pairs": self.num_kv_pairs,
                    "input_seq_len": self.input_seq_len,
                    "noise_prob": self.noise_prob,
                }
                if self.include_slices
                else {}
            )
            return DataSegment(x_t, y_t, slices=slc)

    class InductionHeadConfig(DataSegmentConfig):
        """Zoology-contract DataSegmentConfig for multi-span induction heads (`[... a b ... a] -> b`).

        Embeds `num_inductions` unique trigger tokens `a_j` with distinct followers `b_j` in
        the prefix half and queries each trigger `a_j` later in the sequence amidst disjoint
        filler tokens so the optimal causal prediction at each repeated `a_j` is `b_j`.
        """
        name: str = "induction_heads"
        num_inductions: int = 8
        include_slices: bool = True

        def build(self, seed: int):
            if self.num_inductions * 4 + 4 > self.input_seq_len:
                raise ValueError(f"input_seq_len={self.input_seq_len} too short for {self.num_inductions} inductions")
            if self.vocab_size < 4 * self.num_inductions + 8:
                raise ValueError(f"vocab_size={self.vocab_size} too small for disjoint induction bands")
            rng = np.random.default_rng(seed)
            third = self.vocab_size // 3
            trig_lo, trig_hi = 1, third
            fol_lo, fol_hi = third, 2 * third
            fill_lo, fill_hi = 2 * third, self.vocab_size

            half = self.input_seq_len // 2
            inputs = rng.integers(fill_lo, fill_hi, size=(self.num_examples, self.input_seq_len + 1), dtype=np.int64)
            labels = np.full((self.num_examples, self.input_seq_len + 1), -100, dtype=np.int64)
            pre_slots = half // 2
            qry_slots = (self.input_seq_len - half) // 2
            if self.num_inductions > min(pre_slots, qry_slots):
                raise ValueError("num_inductions exceeds available prefix/query slots")

            for i in range(self.num_examples):
                trigs = rng.choice(np.arange(trig_lo, trig_hi), size=self.num_inductions, replace=False)
                fols = rng.choice(np.arange(fol_lo, fol_hi), size=self.num_inductions, replace=False)
                p_idx = rng.choice(pre_slots, size=self.num_inductions, replace=False)
                q_idx = rng.choice(qry_slots, size=self.num_inductions, replace=False)
                for j in range(self.num_inductions):
                    p_pos = int(p_idx[j]) * 2
                    inputs[i, p_pos] = trigs[j]
                    inputs[i, p_pos + 1] = fols[j]
                    q_pos = half + int(q_idx[j]) * 2
                    inputs[i, q_pos] = trigs[j]
                    labels[i, q_pos + 1] = fols[j]

            x_t = torch.from_numpy(inputs[:, :-1].copy()).long()
            y_t = torch.from_numpy(labels[:, 1:].copy()).long()
            slc = (
                {"num_inductions": self.num_inductions, "input_seq_len": self.input_seq_len}
                if self.include_slices
                else {}
            )
            return DataSegment(x_t, y_t, slices=slc)

    return NoisyFuzzyRecallConfig, InductionHeadConfig


# ---------------------------------------------------------------------------
# Zoology-Compatible Chord v6.7 Wrappers & Official MHA Baseline
# ---------------------------------------------------------------------------

class _ChordEmbeddingProxy(nn.Module):
    """Minimal proxy exposing `backbone.embeddings.word_embeddings` for Zoology Trainer compatibility."""

    def __init__(self, emb: nn.Embedding):
        super().__init__()
        self.word_embeddings = emb


class _ChordBackboneProxy(nn.Module):
    def __init__(self, emb: nn.Embedding):
        super().__init__()
        self.embeddings = _ChordEmbeddingProxy(emb)


class ChordV67ZoologyModel(nn.Module):
    """Zoology-compatible `ChordV67` Language Model (`(B, L) -> (B, L, V)` logits & `return_embeddings`)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int = 4,
        max_position_embeddings: int = 1024,
        window: int = 24,
        chunk_size: int = 32,
        enable_semantic_head: bool = True,
        semantic_k_reads: int = 4,
        semantic_d_mem: int = 64,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        if vocab_size <= 0 or vocab_size > v66.MAX_VOCAB:
            raise ValueError(
                f"ChordV67 vocab_size={vocab_size} must lie in [1, {v66.MAX_VOCAB}] (v6.6/v6.7 SuffixCopyPointer bound)"
            )
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.max_position_embeddings = int(max_position_embeddings)

        self.model = v67.ChordV67(
            vocab=vocab_size,
            dim=d_model,
            depth=n_layers,
            n_heads=n_heads,
            max_len=max(max_position_embeddings + 16, 64),
            tie_embeddings=tie_embeddings,
            window=window,
            chunk_size=chunk_size,
            n_protected_heads=1,
            enable_vision=False,
            enable_semantic_head=enable_semantic_head,
            semantic_k_reads=semantic_k_reads,
            semantic_d_mem=semantic_d_mem,
        )
        # Expose Zoology's expected `model.backbone.embeddings.word_embeddings` attribute without duplicating params
        self._backbone_proxy = _ChordBackboneProxy(self.model.emb)

    @property
    def backbone(self) -> nn.Module:
        return self._backbone_proxy

    @classmethod
    def from_zoology_config(
        cls,
        model_cfg: Any,
        *,
        n_heads: int = 4,
        window: int = 24,
        chunk_size: int = 32,
        enable_semantic_head: bool = True,
        semantic_k_reads: int = 4,
        semantic_d_mem: int = 64,
    ) -> "ChordV67ZoologyModel":
        return cls(
            vocab_size=int(model_cfg.vocab_size),
            d_model=int(model_cfg.d_model),
            n_layers=int(model_cfg.n_layers),
            n_heads=n_heads,
            max_position_embeddings=int(max(model_cfg.max_position_embeddings, 64)),
            window=window,
            chunk_size=chunk_size,
            enable_semantic_head=enable_semantic_head,
            semantic_k_reads=semantic_k_reads,
            semantic_d_mem=semantic_d_mem,
            tie_embeddings=bool(model_cfg.learnable_word_embeddings),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        state: Any = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        del position_ids, state
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, L], got shape {tuple(input_ids.shape)}")
        if input_ids.size(1) > self.model.max_len:
            raise ValueError(f"Sequence length {input_ids.size(1)} exceeds ChordV67 max_len={self.model.max_len}")
        if not return_embeddings:
            return self.model(input_ids)
        # Pre-lm_head hidden representation (exact match to ChordV67.read before self.head)
        st = self.model.states(input_ids)
        rail_avg = (st.u + st.v) * 0.5
        rail_bad = ~torch.isfinite(rail_avg).all(dim=-1)
        has_rail_bad = bool(rail_bad.any().item())
        rail_clean = (
            torch.where(rail_bad.unsqueeze(-1), torch.zeros_like(rail_avg), rail_avg)
            if has_rail_bad
            else rail_avg
        )
        h_full = self.model.norm_f(rail_clean)
        if self.model.semantic_head is not None:
            h_fused, _ = self.model.semantic_head(
                h_full,
                st.meta,
                positions=None,
                mode=self.model.semantic_mode,
                return_aux=False,
                rail_nonfin=(rail_bad if has_rail_bad else None),
            )
            return h_fused
        return h_full

    def state_size(self, sequence_length: int) -> int:
        """Theoretical FP32 recurrent state bytes (Delta + sliding window K & V + semantic KV).

        Applies the 4-byte FP32 factor ONCE at the model boundary (matching `zoology/model.py:289-295`),
        counting BOTH K and V tensors for sliding-window attention (matching `zoology/mixers/slide_attn.py`).
        """
        head_dim = self.d_model // self.model.n_heads
        delta_state_elems = self.n_layers * self.model.n_heads * head_dim * head_dim
        win_kv_elems = self.n_layers * 2 * min(int(sequence_length), int(self.model.window)) * self.d_model
        sem_kv_elems = (
            int(sequence_length) * 2 * int(self.model.semantic_head.k_reads * self.model.semantic_head.d_mem)
            if self.model.semantic_head is not None
            else 0
        )
        return int((delta_state_elems + win_kv_elems + sem_kv_elems) * 4)


class ChordV67SequenceMixer(nn.Module):
    """Drop-in Zoology `sequence_mixer` wrapping Chord v6.7's causal Delta+Window+Clos mixer (`(B,L,D)->(B,L,D)`)."""

    def __init__(
        self,
        d_model: int,
        layer_idx: int | None = None,
        n_heads: int = 4,
        max_len: int = 2048,
        window: int = 24,
        chunk_size: int = 32,
        n_protected_heads: int = 1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.layer_idx = layer_idx
        self.n_heads = int(n_heads)
        self.window = int(window)
        self.mixer = v66.MixerV66(
            dim=d_model,
            heads=n_heads,
            length=max_len,
            window=window,
            proj_mode=v67.ChordV67.proj_mode,
            pointer=False,
            chunk_size=chunk_size,
            delta_solver="triangular",
            target_sigma=0.065,
            value_residual=False,
            conjunctive_keys=True,
            delta_lag_keys=False,
            n_protected_heads=n_protected_heads,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D hidden states [B, L, D], got {tuple(x.shape)}")
        b, n, _ = x.shape
        dummy_ids = torch.zeros((b, n), dtype=torch.long, device=x.device)
        meta = v66.make_pure_text_meta(dummy_ids, compute_route=False, vocab=2)
        return self.mixer(x, meta, v0=None)

    def state_size(self, sequence_length: int = 2048) -> int:
        """Return per-layer recurrent state ELEMENT count (NOT bytes; `zoology.model` multiplies by 4!).

        Counts Delta state `H * d_h^2` plus BOTH sliding-window K & V tensors `2 * min(L, W) * D`
        matching upstream `zoology/mixers/attention.py:70-71` & `zoology/mixers/slide_attn.py:62-63`.
        """
        head_dim = self.d_model // self.n_heads
        delta_elems = self.n_heads * head_dim * head_dim
        win_kv_elems = 2 * min(int(sequence_length), self.window) * self.d_model
        return int(delta_elems + win_kv_elems)


class _ZoologyBlockCPUCompat(nn.Module):
    """Exact replica of `zoology.model.TransformerBlock` instantiating REAL `zoology.mixers.*` on CPU/GPU."""

    def __init__(self, model_cfg: Any, layer_idx: int):
        super().__init__()
        self.sequence_mixer = model_cfg.sequence_mixer.instantiate(
            d_model=int(model_cfg.d_model),
            layer_idx=layer_idx,
        )
        self.state_mixer = model_cfg.state_mixer.instantiate(
            d_model=int(model_cfg.d_model),
            layer_idx=layer_idx,
        )
        self.dropout1 = nn.Dropout(float(model_cfg.embed_dropout if layer_idx == 0 else model_cfg.resid_dropout))
        self.norm1 = nn.LayerNorm(int(model_cfg.d_model))
        self.dropout2 = nn.Dropout(float(model_cfg.resid_dropout))
        self.norm2 = nn.LayerNorm(int(model_cfg.d_model))

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None):
        dropped = self.dropout1(hidden_states)
        residual = (dropped + residual) if residual is not None else dropped
        hidden_states = self.norm1(residual.to(dtype=self.norm1.weight.dtype))
        hidden_states = self.sequence_mixer(hidden_states)
        dropped = self.dropout2(hidden_states)
        residual = (dropped + residual) if residual is not None else dropped
        hidden_states = self.norm2(residual.to(dtype=self.norm2.weight.dtype))
        hidden_states = self.state_mixer(hidden_states)
        return hidden_states, residual


class ZoologyOfficialMHABaseline(nn.Module):
    """CPU/CUDA-portable Zoology `LanguageModel` wrapping official `zoology.mixers.attention.MHA`."""

    def __init__(self, model_cfg: Any):
        super().__init__()
        vocab_size = int(model_cfg.vocab_size)
        d_model = int(model_cfg.d_model)
        max_pos = int(model_cfg.max_position_embeddings)
        n_layers = int(model_cfg.n_layers)
        self.word_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(max_pos, d_model) if max_pos > 0 else None
        self.layers = nn.ModuleList([_ZoologyBlockCPUCompat(model_cfg, i) for i in range(n_layers)])
        self.drop_f = nn.Dropout(float(model_cfg.resid_dropout))
        self.ln_f = nn.LayerNorm(d_model, eps=float(model_cfg.layer_norm_epsilon))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    nn.init.normal_(mod.weight, std=0.02)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif isinstance(mod, nn.Embedding):
                    nn.init.normal_(mod.weight, std=0.02)
            for name, p in self.named_parameters():
                if "out_proj.weight" in name or "fc2.weight" in name:
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))
        if bool(model_cfg.learnable_word_embeddings):
            self.lm_head.weight = self.word_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        state: Any = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        del state
        h = self.word_embeddings(input_ids)
        if self.position_embeddings is not None:
            if position_ids is None:
                position_ids = torch.arange(input_ids.size(1), dtype=torch.long, device=input_ids.device)
            h = h + self.position_embeddings(position_ids)
        residual = None
        for layer in self.layers:
            h, residual = layer(h, residual)
        dropped = self.drop_f(h)
        residual = (dropped + residual) if residual is not None else dropped
        out = self.ln_f(residual.to(dtype=self.ln_f.weight.dtype))
        if return_embeddings:
            return out
        return self.lm_head(out)

    def state_size(self, sequence_length: int) -> int:
        tot = 0
        for layer in self.layers:
            tot += int(layer.sequence_mixer.state_size(sequence_length=sequence_length))
        return int(tot * 4)


def build_official_zoology_mha_baseline(
    zmods: dict[str, Any],
    model_cfg: Any,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """Build Zoology's official Dense MHA baseline (upstream `LanguageModel` on CUDA when available, else portable exact wrapper)."""
    if device.type == "cuda" and zmods["model"] is not None:
        m = zmods["model"].LanguageModel(model_cfg.model_copy(deep=True)).to(device)
        return m, "zoology.model.LanguageModel"
    m = ZoologyOfficialMHABaseline(model_cfg.model_copy(deep=True)).to(device)
    return m, "ZoologyOfficialMHABaseline_official_MHA_mixer"


# ---------------------------------------------------------------------------
# Isolated Apples-to-Apples Training & Zoology Evaluation Runner
# ---------------------------------------------------------------------------

def _enable_v67_mk(model: nn.Module, optimizer: torch.optim.Optimizer, *, use_mk: bool, device: torch.device) -> tuple[bool, dict[str, Any]]:
    if (not use_mk) or device.type != "cuda":
        return False, {}
    if isinstance(model, ChordV67ZoologyModel) and isinstance(optimizer, opt67.ChordATGOptim):
        import cuda_chord_v67_megakernel as mk67
        attached = False
        try:
            counts = mk67.enable_chord_v67_megakernel(model.model, optimizer=optimizer, fast_train=True)
            attached = True
            if not bool(counts.get("atg_optim_fused", False)):
                raise RuntimeError(f"Megakernel v6.7 ATG fusion failed to attach: {counts}")
            counts["backend_dispatch_counts"] = {
                "atg_batched_cuda_steps": 0,
                "atg_hybrid_batched_cuda_steps": 0,
                "atg_batched_cuda_launches": 0,
            }
            return True, counts
        except Exception:
            if attached:
                try:
                    mk67.disable_chord_v67_megakernel(model.model, optimizer=optimizer)
                except Exception:
                    pass
            raise
    return False, {}


def _disable_v67_mk(model: nn.Module, optimizer: torch.optim.Optimizer, mk_on: bool) -> None:
    if not mk_on:
        return
    if isinstance(model, ChordV67ZoologyModel) and isinstance(optimizer, opt67.ChordATGOptim):
        import cuda_chord_v67_megakernel as mk67
        mk67.disable_chord_v67_megakernel(model.model, optimizer=optimizer)


def _aggregate_zoology_metrics(
    zmods: dict[str, Any],
    records: list[dict[str, Any]],
    slice_keys: list[str],
) -> dict[str, Any]:
    """Compute overall + per-slice accuracy (matching `zoology.train.Trainer.test`)."""
    if not records:
        return {"accuracy": 0.0, "by_slice": {}}
    overall = float(sum(r["accuracy"] for r in records) / len(records))
    by_slice: dict[str, dict[str, float]] = {}
    for sk in slice_keys:
        buckets: dict[str, list[float]] = {}
        for r in records:
            if sk in r:
                buckets.setdefault(str(r[sk]), []).append(float(r["accuracy"]))
        if buckets:
            by_slice[sk] = {
                k: round(sum(v) / len(v), 6)
                for k, v in sorted(buckets.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 0, kv[0]))
            }
    return {"accuracy": round(overall, 6), "n_eval_examples": len(records), "by_slice": by_slice}


class _StepCallCounter:
    """Cycle-free context manager counting actual `optimizer.step()` calls & batched SM 7.5 dispatches."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        dispatch_counts: dict[str, int] | None = None,
    ):
        self._opt_ref = weakref.ref(optimizer)
        self._dispatch_counts: dict[str, int] | None = dispatch_counts
        self._orig_in_dict = "step" in optimizer.__dict__
        self._orig_step = optimizer.__dict__.get("step") if self._orig_in_dict else None
        self.calls = 0

    def __enter__(self) -> "_StepCallCounter":
        opt = self._opt_ref()
        if opt is None:
            return self
        orig_callable = opt.step
        counter = self

        @functools.wraps(orig_callable)
        def _counted_step(*args, **kwargs):
            dc = counter._dispatch_counts
            opt_live = counter._opt_ref()
            prev_tel = getattr(opt_live, "_last_step_telemetry", None) if (dc is not None and opt_live is not None) else None
            counter.calls += 1
            out = orig_callable(*args, **kwargs)
            if dc is not None and opt_live is not None:
                cur_tel = getattr(opt_live, "_last_step_telemetry", None)
                if cur_tel is not prev_tel and isinstance(cur_tel, dict):
                    n_launch = int(cur_tel.get("cuda_launches", 0))
                    if n_launch > 0:
                        backend = str(cur_tel.get("backend", ""))
                        if backend == "cuda_batched":
                            dc["atg_batched_cuda_steps"] = dc.get("atg_batched_cuda_steps", 0) + 1
                        elif backend == "cuda_hybrid_batched":
                            dc["atg_hybrid_batched_cuda_steps"] = dc.get("atg_hybrid_batched_cuda_steps", 0) + 1
                        dc["atg_batched_cuda_launches"] = dc.get("atg_batched_cuda_launches", 0) + n_launch
            return out

        opt.step = _counted_step  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        opt = self._opt_ref()
        self._dispatch_counts = None
        if opt is None:
            return
        if self._orig_in_dict:
            opt.__dict__["step"] = self._orig_step
        else:
            opt.__dict__.pop("step", None)


def _non_rail_norm_gain_max_abs(model: nn.Module) -> float | None:
    """Return exact unrounded max |gain| across all non-rail RMSNorm/PerHeadRMSNorm layers (Lean Part V.4)."""
    core = model.model if isinstance(model, ChordV67ZoologyModel) else model
    vs = getattr(core, "vision_stem", None)
    rail_mod = getattr(vs, "rail_norm", None) if vs is not None else None
    norm_types: tuple[type, ...] = (opt67.md.RMSNorm, opt67.v63.PerHeadRMSNorm)
    if hasattr(nn, "RMSNorm"):
        norm_types = norm_types + (nn.RMSNorm,)
    max_val: float | None = None
    for mod in core.modules():
        if mod is rail_mod or (not isinstance(mod, norm_types)):
            continue
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.numel() > 0:
            v = float(w.detach().double().abs().max().item())
            max_val = v if (max_val is None or v > max_val) else max_val
    return max_val


def _train_and_eval_zoology_arm(
    *,
    arm_name: str,
    build_fn: Callable[[], tuple[nn.Module, torch.optim.Optimizer, str]],
    zmods: dict[str, Any],
    train_dl,
    test_dl,
    slice_keys: list[str],
    max_epochs: int,
    base_lr: float,
    weight_decay: float = 0.01,
    early_stop_acc: float | None,
    device: torch.device,
    use_mk: bool,
    seq_len_for_state: int,
    grad_scaler_override: torch.amp.GradScaler | None = None,
) -> tuple[dict[str, Any], weakref.ref[nn.Module], weakref.ref[torch.optim.Optimizer]]:
    """Run one isolated Zoology training+evaluation arm so all model/optim locals drop before VRAM reset."""
    model, optimizer, impl_label = build_fn()
    m_ref = weakref.ref(model)
    o_ref = weakref.ref(optimizer)
    use_amp = (device.type == "cuda")
    scaler = grad_scaler_override if grad_scaler_override is not None else make_grad_scaler(device, use_amp)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    total_steps = max(1, max_epochs * len(train_dl))
    warmup_steps = max(1, total_steps // 10)
    is_atg = isinstance(optimizer, opt67.ChordATGOptim)
    scheduler_desc = (
        f"per_step_warmup({warmup_steps})+cosine_min0.1x(T={total_steps})"
        if is_atg
        else f"CosineAnnealingLR(T_max={max(1, max_epochs)},eta_min=0.0)"
    )
    metric_impl = (
        "upstream_zoology.train.compute_metrics"
        if (zmods["train"] is not None and hasattr(zmods["train"], "compute_metrics"))
        else "local_equivalent_compute_metrics"
    )

    mk_on, mk_counts = False, {}
    attempted_steps = 0
    optimizer_step_calls = 0
    train_loss_fin_t = torch.tensor(True, device=device, dtype=torch.bool)
    last_loss_t: torch.Tensor | None = None
    all_eval_finite = True
    best_val_acc = -1.0
    best_val_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    final_val_metrics: dict[str, Any] = {}
    epoch_to_target_995: int | None = None
    epochs_run = 0

    scheduler = (
        None
        if is_atg
        else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs), eta_min=0.0)
    )
    try:
        mk_on, mk_counts = _enable_v67_mk(model, optimizer, use_mk=use_mk, device=device)
        sync_device(device)
        reset_peak_mem(device)
        t0 = time.perf_counter()

        with _StepCallCounter(optimizer, dispatch_counts=mk_counts.get("backend_dispatch_counts")) as step_ctr:
            for epoch in range(max_epochs):
                model.train()
                epochs_run = epoch + 1
                for inputs, targets, _slices in train_dl:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    if is_atg:
                        if attempted_steps < warmup_steps:
                            lr_cur = base_lr * float(attempted_steps + 1) / float(warmup_steps)
                        else:
                            prog = float(attempted_steps - warmup_steps) / float(max(1, total_steps - warmup_steps))
                            lr_cur = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                        opt67.update_atg_scheduled_lr_and_wd(optimizer, lr_cur)

                    optimizer.zero_grad(set_to_none=True)
                    with amp_autocast(device, use_amp):
                        logits = model(inputs, return_embeddings=False)
                        loss = loss_fn(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
                    last_loss_t = loss.detach()
                    train_loss_fin_t = (
                        train_loss_fin_t
                        & torch.isfinite(logits.detach()).all()
                        & torch.isfinite(last_loss_t)
                    )

                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    attempted_steps += 1

                if scheduler is not None:
                    scheduler.step()

                # Evaluate using official Zoology metrics + complete validation finiteness check (B9 / Adv B)
                model.eval()
                val_loss_sum = 0.0
                val_batches = 0
                epoch_eval_finite = True
                eval_records: list[dict[str, Any]] = []
                with torch.no_grad():
                    for inputs, targets, slices in test_dl:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        with amp_autocast(device, use_amp):
                            logits = model(inputs, return_embeddings=False)
                        vl_logits_fin = bool(torch.isfinite(logits).all().item())
                        vl = float(loss_fn(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
                        val_batches += 1
                        if (not vl_logits_fin) or (not math.isfinite(vl)):
                            epoch_eval_finite = False
                            all_eval_finite = False
                            continue
                        val_loss_sum += vl
                        preds = logits.argmax(dim=-1)
                        eval_records.extend(score_zoology_batch(zmods, preds.cpu(), targets.cpu(), slices))

                if val_batches == 0 or not eval_records or not epoch_eval_finite:
                    epoch_eval_finite = False
                    all_eval_finite = False
                    agg: dict[str, Any] = {
                        "accuracy": None,
                        "val_loss": None,
                        "by_slice": {},
                        "n_eval_examples": 0,
                        "eval_finite": False,
                    }
                else:
                    agg = _aggregate_zoology_metrics(zmods, eval_records, slice_keys)
                    agg["val_loss"] = round(val_loss_sum / float(val_batches), 6)
                    agg["eval_finite"] = True
                final_val_metrics = agg
                if epoch_eval_finite and agg["accuracy"] is not None and agg["accuracy"] >= best_val_acc:
                    best_val_acc = agg["accuracy"]
                    best_val_epoch = epochs_run
                    best_val_metrics = agg
                if epoch_eval_finite and epoch_to_target_995 is None and agg["accuracy"] is not None and agg["accuracy"] >= 0.995:
                    epoch_to_target_995 = epochs_run
                if early_stop_acc is not None and epoch_eval_finite and agg["accuracy"] is not None and agg["accuracy"] >= early_stop_acc:
                    break
            optimizer_step_calls = int(step_ctr.calls)

        sync_device(device)
        wall_sec = time.perf_counter() - t0
        vram_mb = peak_mem_mb(device)
    finally:
        scheduler = None
        _disable_v67_mk(model, optimizer, mk_on)

    # Exact optimizer persistent bytes + step accounting + finiteness audit (R2-B1)
    all_train_finite = bool(train_loss_fin_t.item())
    last_train_loss = float(last_loss_t.item()) if last_loss_t is not None else 0.0
    with torch.no_grad():
        params_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
        opt_state_finite = True
        for st_p in optimizer.state.values():
            for v in st_p.values():
                if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.is_complex()):
                    if not bool(torch.isfinite(v).all().item()):
                        opt_state_finite = False
                        break
            if not opt_state_finite:
                break

    if isinstance(optimizer, opt67.ChordATGOptim):
        st = optimizer.persistent_state_bytes()
        opt_bytes = int(st["total_persistent_bytes"])
        opt_alloc_params = int(st["allocated_params"])
        adamw_groups = int(st["adamw_groups"])
        # Exact ChordATGOptim property (`nonfinite_skips`, flushing any deferred CUDA step counters!)
        opt_nonfinite_skips = int(st["nonfinite_skips"])
        guard_checks = int(st.get("guard_checks", 0))
        guard_restarts = int(st.get("guard_restarts", 0))
        opt_rms_floor = float(optimizer.param_groups[0].get("rms_floor", 0.0)) if optimizer.param_groups else 0.0
        opt_guard_gamma = float(optimizer.param_groups[0].get("guard_gamma", 0.0)) if optimizer.param_groups else 0.0
        opt_guard_enabled = bool(opt_guard_gamma > 0.0 and opt_rms_floor > 0.0)
        opt_fast_mode = bool(optimizer.fast_mode)
        assert adamw_groups == 0, f"ChordV67 ATG O6 must have 0 AdamW groups, got {st}"
        assert opt_bytes == 4 * opt_alloc_params, f"Expected 4N bytes for O6, got {st}"
    else:
        opt_bytes = 0
        opt_alloc_params = 0
        opt_nonfinite_skips = 0
        guard_checks = 0
        guard_restarts = 0
        opt_rms_floor = 0.0
        opt_guard_gamma = 0.0
        opt_guard_enabled = False
        opt_fast_mode = False
        for p, st_p in optimizer.state.items():
            if isinstance(p, torch.Tensor) and st_p:
                opt_alloc_params += int(p.numel())
            for v in st_p.values():
                if isinstance(v, torch.Tensor):
                    opt_bytes += v.numel() * v.element_size()
        adamw_groups = len(optimizer.param_groups)

    step_vals: list[int] = []
    for st_p in optimizer.state.values():
        if "step" in st_p:
            sv = st_p["step"]
            step_vals.append(int(sv.item()) if isinstance(sv, torch.Tensor) else int(sv))
    committed_min = min(step_vals) if step_vals else 0
    committed_max = max(step_vals) if step_vals else 0

    amp_skipped_steps = int(attempted_steps) - int(optimizer_step_calls)
    committed_from_calls = int(optimizer_step_calls) - int(opt_nonfinite_skips)
    accounting_consistent = bool(
        amp_skipped_steps >= 0
        and committed_from_calls >= 0
        and 0 <= committed_min <= committed_max <= optimizer_step_calls <= attempted_steps
        and ((not is_atg) or (committed_max == committed_from_calls))
    )
    if not accounting_consistent:
        raise RuntimeError(
            f"Impossible optimizer step accounting in {arm_name}: attempted={attempted_steps}, "
            f"calls={optimizer_step_calls}, amp_skips={amp_skipped_steps}, "
            f"opt_nonfinite_skips={opt_nonfinite_skips}, state_step_min={committed_min}, state_step_max={committed_max}"
        )
    committed_steps = int(committed_min)
    if is_atg and opt_guard_gamma > 0.0 and committed_steps > 0:
        assert guard_checks > 0, f"Guarded ATG arm {arm_name} committed {committed_steps} steps with 0 guard_checks!"
    if is_atg and isinstance(model, ChordV67ZoologyModel):
        ng_max = _non_rail_norm_gain_max_abs(model)
        assert ng_max is not None and ng_max <= 4.0, f"Zoology norm_box_bound cap violated: {ng_max!r} > 4.0"
    # Require positive attempted + committed updates + allocated state (no attempted_steps==0 exemption!)
    training_updates_valid = bool(attempted_steps > 0 and committed_steps > 0 and opt_alloc_params > 0)
    no_optimizer_nonfinite_skips = bool(opt_nonfinite_skips == 0)

    # Group-level LR / WD provenance (Adv E + Lean Part V.4 box_bounds)
    opt_group_summary = [
        {
            "kind": str(g.get("kind", "default")),
            "num_params": int(sum(p.numel() for p in g["params"])),
            "lr_mult": float(g.get("lr_mult", 1.0)),
            "effective_initial_lr": round(float(base_lr) * float(g.get("lr_mult", 1.0)), 8),
            "weight_decay": round(float(g.get("weight_decay", 0.0)), 8),
            "box_bounds": list(g["box_bounds"]) if g.get("box_bounds") is not None else None,
        }
        for g in optimizer.param_groups
    ]

    total_params = int(sum(p.numel() for p in model.parameters()))
    best_vl_out = best_val_metrics.get("val_loss") if best_val_epoch > 0 else None
    final_vl_out = final_val_metrics.get("val_loss")
    best_acc_out = best_val_metrics.get("accuracy") if best_val_epoch > 0 else None
    final_acc_out = final_val_metrics.get("accuracy")
    last_train_json = round(last_train_loss, 6) if (attempted_steps > 0 and math.isfinite(last_train_loss)) else None
    best_vl_json = best_vl_out if (isinstance(best_vl_out, (int, float)) and math.isfinite(best_vl_out)) else None
    final_vl_json = final_vl_out if (isinstance(final_vl_out, (int, float)) and math.isfinite(final_vl_out)) else None

    all_finite_flag = bool(
        params_finite
        and opt_state_finite
        and all_train_finite
        and all_eval_finite
        and training_updates_valid
        and no_optimizer_nonfinite_skips
        and (last_train_json is not None)
    )
    res = {
        "arm_name": arm_name,
        "implementation": impl_label,
        "total_params": total_params,
        "optimizer_allocated_params": int(opt_alloc_params),
        "optimizer_type": type(optimizer).__name__,
        "optimizer_persistent_bytes": int(opt_bytes),
        "adamw_groups": int(adamw_groups),
        "guard_enabled": bool(opt_guard_enabled),
        "rms_floor": float(opt_rms_floor),
        "guard_gamma": float(opt_guard_gamma),
        "fast_mode": bool(opt_fast_mode),
        "guard_checks": int(guard_checks),
        "guard_restarts": int(guard_restarts),
        "learning_rate": float(base_lr),
        "weight_decay": float(weight_decay),
        "optimizer_group_summary": opt_group_summary,
        "scheduler": scheduler_desc,
        "amp_enabled": bool(scaler is not None),
        "early_stop_acc": early_stop_acc,
        "metric_implementation": metric_impl,
        "theoretical_recurrent_state_bytes_at_max_len": (
            int(model.state_size(seq_len_for_state)) if hasattr(model, "state_size") else None
        ),
        "megakernel_enabled": mk_on,
        "megakernel_patch_counts": mk_counts,
        "epochs_run": epochs_run,
        "attempted_steps": int(attempted_steps),
        "optimizer_step_calls": int(optimizer_step_calls),
        "amp_skipped_steps": int(amp_skipped_steps),
        "optimizer_nonfinite_skips": int(opt_nonfinite_skips),
        "committed_steps": int(committed_steps),
        "committed_steps_min": int(committed_min),
        "committed_steps_max": int(committed_max),
        "training_updates_valid": bool(training_updates_valid),
        "wall_sec": round(wall_sec, 3),
        "peak_vram_mb": round(vram_mb, 2),
        "final_train_loss": last_train_json,
        "final_val_accuracy": final_acc_out,
        "final_val_loss": final_vl_json,
        "final_val_by_slice": final_val_metrics.get("by_slice", {}),
        "best_val_accuracy": best_acc_out,
        "best_val_loss": best_vl_json,
        "best_val_epoch": int(best_val_epoch),
        "best_val_by_slice": best_val_metrics.get("by_slice", {}) if best_val_epoch > 0 else {},
        "epoch_to_target_995": epoch_to_target_995,
        "n_eval_examples": final_val_metrics.get("n_eval_examples", 0),
        "params_finite": params_finite,
        "opt_state_finite": opt_state_finite,
        "all_train_losses_finite": all_train_finite,
        "all_eval_finite": all_eval_finite,
        "no_optimizer_nonfinite_skips": no_optimizer_nonfinite_skips,
        "all_finite": all_finite_flag,
    }
    best_s = f"{best_acc_out:.4f}" if best_acc_out is not None else "None"
    final_s = f"{final_acc_out:.4f}" if final_acc_out is not None else "None"
    print(
        f"  [{arm_name:24s}] params={total_params:,} | opt_B={opt_bytes:,} | "
        f"steps={committed_steps}/{attempted_steps} (nf_skip={opt_nonfinite_skips}) | "
        f"best_acc={best_s} (ep {best_val_epoch}) | final_acc={final_s} | "
        f"wall={res['wall_sec']:.2f}s | VRAM={vram_mb:.1f}MB",
        flush=True,
    )
    return res, m_ref, o_ref


# ---------------------------------------------------------------------------
# Official Zoology Suite Definitions (T4 + Smoke/Self-Test)
# ---------------------------------------------------------------------------

@dataclass
class ZoologyTaskSpec:
    task_name: str
    task_origin: str  # "upstream_zoology" | "zoology_extension_datasegment"
    data_config: Any
    vocab_size: int
    max_seq_len: int
    slice_keys: list[str]
    max_epochs: int


def build_suite_tasks(
    zmods: dict[str, Any],
    suite: str,
    *,
    seed: int,
    smoke: bool = False,
) -> list[ZoologyTaskSpec]:
    """Construct official upstream Zoology DataConfig suites (T4 or CPU smoke)."""
    DataConfig = zmods["config"].DataConfig
    MQARConfig = zmods["multiquery_ar"].MQARConfig
    ForgettingMQARConfig = zmods["forgetting_mqar"].ForgettingMQARConfig
    CompositionalMQARConfig = zmods["compositional_mqar"].CompositionalMQARConfig
    NoisyFuzzyRecallConfig, InductionHeadConfig = build_zoology_extension_configs(zmods)

    if suite == "t4_mqar":
        if smoke:
            vocab = 256
            tr = [
                MQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=32, num_kv_pairs=4),
                MQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=32, num_kv_pairs=8),
            ]
            te = [
                MQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=16, num_kv_pairs=4),
                MQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=16, num_kv_pairs=8),
            ]
            bs = (8, 8)
            epochs = 2
            max_len = 128
        else:
            vocab = 8192
            tr = [
                MQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=20_000, num_kv_pairs=4),
                MQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=10_000, num_kv_pairs=8),
                MQARConfig(vocab_size=vocab, input_seq_len=256, num_examples=10_000, num_kv_pairs=16),
                MQARConfig(vocab_size=vocab, input_seq_len=512, num_examples=10_000, num_kv_pairs=32),
            ]
            te = [
                MQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=1_000, num_kv_pairs=4),
                MQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=1_000, num_kv_pairs=8),
                MQARConfig(vocab_size=vocab, input_seq_len=256, num_examples=1_000, num_kv_pairs=16),
                MQARConfig(vocab_size=vocab, input_seq_len=512, num_examples=1_000, num_kv_pairs=32),
            ]
            bs = (128, 64)
            epochs = 32
            max_len = 512
        return [
            ZoologyTaskSpec(
                task_name="mqar_official",
                task_origin="upstream_zoology",
                data_config=DataConfig(train_configs=tr, test_configs=te, batch_size=bs, seed=seed),
                vocab_size=vocab,
                max_seq_len=max_len,
                slice_keys=["input_seq_len", "num_kv_pairs"],
                max_epochs=epochs,
            )
        ]

    if suite == "t4_recall_all":
        tasks = build_suite_tasks(zmods, "t4_mqar", seed=seed, smoke=smoke)
        vocab = 256 if smoke else 4096
        n_tr = 32 if smoke else 10_000
        n_te = 16 if smoke else 1_000
        bs = (8, 8) if smoke else (128, 64)
        ep = 2 if smoke else 24

        tasks.append(
            ZoologyTaskSpec(
                task_name="forgetting_mqar_official",
                task_origin="upstream_zoology",
                data_config=DataConfig(
                    train_configs=[
                        ForgettingMQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_tr, num_kv_pairs=4, num_updates=2),
                        ForgettingMQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_tr, num_kv_pairs=8, num_updates=4),
                    ],
                    test_configs=[
                        ForgettingMQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_te, num_kv_pairs=4, num_updates=2),
                        ForgettingMQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_te, num_kv_pairs=8, num_updates=4),
                    ],
                    batch_size=bs,
                    seed=seed + 101,
                ),
                vocab_size=vocab,
                max_seq_len=128,
                slice_keys=["input_seq_len", "num_kv_pairs"],
                max_epochs=ep,
            )
        )
        tasks.append(
            ZoologyTaskSpec(
                task_name="compositional_mqar_official",
                task_origin="upstream_zoology",
                data_config=DataConfig(
                    train_configs=[
                        CompositionalMQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_tr, num_kv_pairs=4),
                        CompositionalMQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_tr, num_kv_pairs=9),
                    ],
                    test_configs=[
                        CompositionalMQARConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_te, num_kv_pairs=4),
                        CompositionalMQARConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_te, num_kv_pairs=9),
                    ],
                    batch_size=bs,
                    seed=seed + 202,
                ),
                vocab_size=vocab,
                max_seq_len=128,
                slice_keys=["input_seq_len", "num_kv_pairs"],
                max_epochs=ep,
            )
        )
        tasks.append(
            ZoologyTaskSpec(
                task_name="noisy_fuzzy_recall",
                task_origin="zoology_extension_datasegment",
                data_config=DataConfig(
                    train_configs=[
                        NoisyFuzzyRecallConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_tr, num_kv_pairs=4, noise_prob=0.5),
                        NoisyFuzzyRecallConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_tr, num_kv_pairs=8, noise_prob=0.5),
                    ],
                    test_configs=[
                        NoisyFuzzyRecallConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_te, num_kv_pairs=4, noise_prob=0.5),
                        NoisyFuzzyRecallConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_te, num_kv_pairs=8, noise_prob=0.5),
                    ],
                    batch_size=bs,
                    seed=seed + 303,
                ),
                vocab_size=vocab,
                max_seq_len=128,
                slice_keys=["input_seq_len", "num_kv_pairs"],
                max_epochs=ep,
            )
        )
        tasks.append(
            ZoologyTaskSpec(
                task_name="induction_heads",
                task_origin="zoology_extension_datasegment",
                data_config=DataConfig(
                    train_configs=[
                        InductionHeadConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_tr, num_inductions=4),
                        InductionHeadConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_tr, num_inductions=8),
                    ],
                    test_configs=[
                        InductionHeadConfig(vocab_size=vocab, input_seq_len=64, num_examples=n_te, num_inductions=4),
                        InductionHeadConfig(vocab_size=vocab, input_seq_len=128, num_examples=n_te, num_inductions=8),
                    ],
                    batch_size=bs,
                    seed=seed + 404,
                ),
                vocab_size=vocab,
                max_seq_len=128,
                slice_keys=["input_seq_len", "num_inductions"],
                max_epochs=ep,
            )
        )
        return tasks

    raise ValueError(f"Unknown Zoology suite {suite!r}; expected 't4_mqar' or 't4_recall_all'")


def run_zoology_suite(
    zmods: dict[str, Any],
    *,
    suite: str,
    device: torch.device,
    d_model: int,
    n_layers: int,
    n_heads: int,
    lr_chord: float,
    lr_mha: float,
    weight_decay: float,
    seed: int,
    use_mk: bool,
    smoke: bool,
    out_path: Path | None,
    early_stop_acc: float | None = None,
) -> dict[str, Any]:
    """Run apples-to-apples fixed-budget ChordV67 (ATG O6) vs Official Zoology Dense MHA across a suite."""
    ModelConfig = zmods["config"].ModelConfig
    ModuleConfig = zmods["config"].ModuleConfig
    prepare_data = zmods["data_utils"].prepare_data

    tasks = build_suite_tasks(zmods, suite, seed=seed, smoke=smoke)
    report: dict[str, Any] = {
        "meta": {
            "suite": suite,
            "smoke": bool(smoke),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "lr_chord": float(lr_chord),
            "lr_mha": float(lr_mha),
            "weight_decay": float(weight_decay),
            "chord_rms_floor": 1e-4,
            "chord_guard_gamma": 0.1,
            "chord_fast_mode": True,
            "early_stop_acc": early_stop_acc,
            "fixed_budget_head_to_head": bool(early_stop_acc is None),
            "seed": int(seed),
            "use_megakernel": bool(use_mk),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "zoology_provenance": collect_zoology_provenance(zmods),
        },
        "tasks": {},
    }

    for task in tasks:
        print(
            f"\n=== Zoology Task: {task.task_name} ({task.task_origin}, V={task.vocab_size}, max_L={task.max_seq_len}) ===",
            flush=True,
        )
        # Seed BOTH numpy and torch before upstream `prepare_data` (multiquery_ar uses torch.randint for random_non_queries!)
        seed_all(task.data_config.seed)
        train_dl, test_dl = prepare_data(task.data_config)
        train_fp = _hash_dataloader_batches(train_dl)
        test_fp = _hash_dataloader_batches(test_dl)

        mha_cfg = ModelConfig(
            d_model=d_model,
            n_layers=n_layers,
            max_position_embeddings=task.max_seq_len,
            vocab_size=task.vocab_size,
            sequence_mixer=ModuleConfig(name="zoology.mixers.attention.MHA", kwargs={"num_heads": n_heads}),
            state_mixer=ModuleConfig(name="zoology.mixers.mlp.MLP", kwargs={"hidden_mult": 4}),
            name="zoology_dense_mha",
        )

        def _build_chord():
            seed_all(seed + 77)
            m = ChordV67ZoologyModel.from_zoology_config(
                mha_cfg,
                n_heads=n_heads,
                window=min(24, task.max_seq_len),
                chunk_size=16 if smoke else 32,
                enable_semantic_head=True,
                semantic_k_reads=2 if smoke else 4,
                semantic_d_mem=max(16, d_model // (2 if smoke else 4)),
            ).to(device)
            grps = m.model.optimizer_param_groups(base_lr=lr_chord, base_wd=weight_decay, use_mup=True)
            o = opt67.ChordATGOptim(
                grps, lr=lr_chord, weight_decay=weight_decay, mode="O6",
                polar_lr_scale=1.0, rms_floor=1e-4, guard_gamma=0.1,
                fast_mode=True,
            )
            return m, o, "ChordV67ZoologyModel+ChordATGOptim_O6_Guarded"

        def _build_mha():
            seed_all(seed + 77)
            m, label = build_official_zoology_mha_baseline(zmods, mha_cfg, device)
            o = torch.optim.AdamW(m.parameters(), lr=lr_mha, weight_decay=weight_decay)
            return m, o, label

        chord_res, cm_ref, co_ref = _train_and_eval_zoology_arm(
            arm_name="ChordV67_ATG_O6",
            build_fn=_build_chord,
            zmods=zmods,
            train_dl=train_dl,
            test_dl=test_dl,
            slice_keys=task.slice_keys,
            max_epochs=task.max_epochs,
            base_lr=lr_chord,
            weight_decay=weight_decay,
            early_stop_acc=early_stop_acc,
            device=device,
            use_mk=use_mk,
            seq_len_for_state=task.max_seq_len,
        )
        reset_peak_mem(device)
        assert co_ref() is None and cm_ref() is None, f"ChordV67 arm leaked after {task.task_name}!"

        mha_res, mm_ref, mo_ref = _train_and_eval_zoology_arm(
            arm_name="Zoology_Dense_MHA",
            build_fn=_build_mha,
            zmods=zmods,
            train_dl=train_dl,
            test_dl=test_dl,
            slice_keys=task.slice_keys,
            max_epochs=task.max_epochs,
            base_lr=lr_mha,
            weight_decay=weight_decay,
            early_stop_acc=early_stop_acc,
            device=device,
            use_mk=False,
            seq_len_for_state=task.max_seq_len,
        )
        reset_peak_mem(device)
        assert mo_ref() is None and mm_ref() is None, f"Zoology MHA arm leaked after {task.task_name}!"
        if early_stop_acc is None:
            assert chord_res["epochs_run"] == mha_res["epochs_run"] == task.max_epochs, (
                f"Fixed-budget epoch mismatch: chord={chord_res['epochs_run']} vs mha={mha_res['epochs_run']}"
            )
            assert chord_res["attempted_steps"] == mha_res["attempted_steps"], (
                f"Fixed-budget step mismatch: chord={chord_res['attempted_steps']} vs mha={mha_res['attempted_steps']}"
            )

        report["tasks"][task.task_name] = {
            "task_origin": task.task_origin,
            "vocab_size": task.vocab_size,
            "max_seq_len": task.max_seq_len,
            "dataset_fingerprints": {"train": train_fp, "test": test_fp},
            "ChordV67_ATG_O6": chord_res,
            "Zoology_Dense_MHA": mha_res,
        }
        if out_path is not None:
            save_json_strict(out_path, report)

    return report


# ---------------------------------------------------------------------------
# Comprehensive CPU Self-Test Against Real Upstream HazyResearch/zoology
# ---------------------------------------------------------------------------

def run_self_test(zoology_repo: Path | None = None) -> dict[str, Any]:
    """End-to-end CPU self-test against real upstream HazyResearch/zoology."""
    torch.set_num_threads(1)
    device = torch.device("cpu")

    # 1. Fail-closed check on invalid --zoology-repo path
    try:
        import_upstream_zoology(Path("/tmp/nonexistent_zoology_repo_xyz"))
        raise AssertionError("import_upstream_zoology failed to reject missing repo path!")
    except ImportError:
        pass

    # 2. Import real upstream HazyResearch/zoology & capture provenance
    zmods = import_upstream_zoology(zoology_repo)
    prov = collect_zoology_provenance(zmods)
    assert prov["loaded_multiquery_ar_file"].endswith("zoology/data/multiquery_ar.py")

    # 3. Verify ChordV67ZoologyModel contract: (B, L)->(B, L, V), return_embeddings, state_size, strict causality, MAX_VOCAB guard
    try:
        ChordV67ZoologyModel(vocab_size=v66.MAX_VOCAB + 1, d_model=64, n_layers=2, n_heads=2)
        raise AssertionError("ChordV67ZoologyModel accepted vocab > MAX_VOCAB!")
    except ValueError:
        pass

    seed_all(2026)
    m_z = ChordV67ZoologyModel(
        vocab_size=256, d_model=64, n_layers=2, n_heads=2, max_position_embeddings=128,
        window=16, chunk_size=16, enable_semantic_head=True, semantic_k_reads=2, semantic_d_mem=32,
    ).eval()
    x1 = torch.randint(0, 256, (2, 32), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 7) % 256
    with torch.no_grad():
        lg1 = m_z(x1, return_embeddings=False)
        lg2 = m_z(x2, return_embeddings=False)
        emb1 = m_z(x1, return_embeddings=True)
    assert lg1.shape == (2, 32, 256), lg1.shape
    assert emb1.shape == (2, 32, 64), emb1.shape
    assert bool(torch.isfinite(lg1).all().item()) and bool(torch.isfinite(emb1).all().item())
    assert torch.equal(lg1[:, :16, :], lg2[:, :16, :]), "Causality violation in ChordV67ZoologyModel!"
    # Verify exact pre-head embedding parity when terminal_readout is applied on top of head(emb1)
    with torch.no_grad():
        st_chk = m_z.model.states(x1)
        lg_from_emb = m_z.model.head(emb1)
        if m_z.model.terminal_readout is not None and st_chk.meta.route is not None:
            h_chk = m_z.model.norm_f((st_chk.u + st_chk.v) * 0.5)
            lg_from_emb = m_z.model.terminal_readout(lg_from_emb, h_chk, st_chk.meta)
        assert torch.equal(lg1, lg_from_emb), "return_embeddings=True diverged from ChordV67.read()!"
    assert m_z.backbone.embeddings.word_embeddings is m_z.model.emb
    assert m_z.state_size(128) > 0

    # 4. Verify ChordV67SequenceMixer drop-in compatibility with Zoology's ModuleConfig.instantiate + causality
    ModuleConfig = zmods["config"].ModuleConfig
    mixer_cfg = ModuleConfig(
        name="eval_zoology_v67.ChordV67SequenceMixer",
        kwargs={"n_heads": 2, "max_len": 128, "window": 16, "chunk_size": 16},
    )
    mixer = mixer_cfg.instantiate(d_model=64, layer_idx=0).eval()
    h_in = torch.randn(2, 32, 64)
    h_in2 = h_in.clone()
    h_in2[:, 16:, :] += 2.5
    with torch.no_grad():
        h_out = mixer(h_in)
        h_out2 = mixer(h_in2)
    assert h_out.shape == (2, 32, 64) and bool(torch.isfinite(h_out).all().item())
    assert torch.equal(h_out[:, :16, :], h_out2[:, :16, :]), "Causality violation in ChordV67SequenceMixer!"
    # B8: Verify mixer returns ELEMENT count (not bytes -> no double-4x inside Zoology LanguageModel!)
    # and includes BOTH window K and V tensors: H*d_h^2 + 2*min(L,W)*D = 2*32^2 + 2*16*64 = 4096 elems -> 16384 B/layer!
    expected_mixer_elems = 2 * (32 * 32) + 2 * 16 * 64
    assert mixer.state_size(128) == expected_mixer_elems, (
        f"B8 regression: mixer.state_size returned {mixer.state_size(128)} != {expected_mixer_elems} elements"
    )
    # Full 2-layer model bytes = (2 layers * mixer_elems + 128 * 2 * 64 sem KV) * 4
    expected_model_bytes = (2 * expected_mixer_elems + 128 * 2 * 64) * 4
    assert m_z.state_size(128) == expected_model_bytes, (
        f"B8 regression: model.state_size returned {m_z.state_size(128)} != {expected_model_bytes} bytes"
    )

    # 5. Verify ALL 5 Zoology tasks (3 upstream + 2 extension DataSegments) build via official `prepare_data`
    all_specs = build_suite_tasks(zmods, "t4_recall_all", seed=2026, smoke=True)
    assert len(all_specs) == 5
    for sp in all_specs:
        seed_all(sp.data_config.seed)
        tr_dl, te_dl = zmods["data_utils"].prepare_data(sp.data_config)
        tr_fp = _hash_dataloader_batches(tr_dl)
        te_fp = _hash_dataloader_batches(te_dl)
        assert tr_fp["n_examples"] > 0 and te_fp["n_examples"] > 0
        assert tr_fp["inputs_sha256"] != te_fp["inputs_sha256"]

    # 6. Full end-to-end fixed-budget head-to-head training & official Zoology scoring on `t4_mqar` (smoke L=64, 128)
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "zoology_selftest.json"
        rep = run_zoology_suite(
            zmods,
            suite="t4_mqar",
            device=device,
            d_model=64,
            n_layers=2,
            n_heads=2,
            lr_chord=1.5e-3,
            lr_mha=1e-3,
            weight_decay=0.01,
            seed=2026,
            use_mk=False,
            smoke=True,
            out_path=out_p,
        )
        reloaded = load_json_strict(out_p)
        t_mq = reloaded["tasks"]["mqar_official"]
        assert t_mq["task_origin"] == "upstream_zoology"
        assert t_mq["ChordV67_ATG_O6"]["all_finite"] is True
        assert t_mq["ChordV67_ATG_O6"]["all_eval_finite"] is True
        assert t_mq["ChordV67_ATG_O6"]["training_updates_valid"] is True
        assert t_mq["ChordV67_ATG_O6"]["committed_steps"] == t_mq["ChordV67_ATG_O6"]["attempted_steps"] > 0
        assert t_mq["ChordV67_ATG_O6"]["adamw_groups"] == 0
        assert t_mq["ChordV67_ATG_O6"]["guard_enabled"] is True
        assert abs(t_mq["ChordV67_ATG_O6"]["rms_floor"] - 1e-4) <= 1e-12
        assert abs(t_mq["ChordV67_ATG_O6"]["guard_gamma"] - 0.1) <= 1e-12
        assert t_mq["ChordV67_ATG_O6"]["fast_mode"] is True
        assert t_mq["ChordV67_ATG_O6"]["guard_checks"] > 0
        assert any(
            g["kind"] == "scalar_softsign" and g.get("box_bounds") == [-4.0, 4.0]
            for g in t_mq["ChordV67_ATG_O6"]["optimizer_group_summary"]
        ), t_mq["ChordV67_ATG_O6"]["optimizer_group_summary"]
        assert t_mq["Zoology_Dense_MHA"]["all_finite"] is True
        assert t_mq["ChordV67_ATG_O6"]["epochs_run"] == t_mq["Zoology_Dense_MHA"]["epochs_run"]
        assert "64" in t_mq["ChordV67_ATG_O6"]["best_val_by_slice"]["input_seq_len"]
        assert "128" in t_mq["ChordV67_ATG_O6"]["best_val_by_slice"]["input_seq_len"]

    # 7. Regression tests for Round 1 Astra blockers B7 (fixed-budget epochs) & B9 (NaN eval + AMP skips)!
    tiny_x = torch.zeros((2, 8), dtype=torch.long)
    tiny_y = torch.zeros((2, 8), dtype=torch.long)
    tiny_slc = [{"input_seq_len": 8}, {"input_seq_len": 8}]
    tiny_dl = [(tiny_x, tiny_y, tiny_slc)]

    class _NaNEvalOnEpoch2(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros((1, 1, 4)))
            self.eval_calls = 0

        def forward(self, ids: torch.Tensor, return_embeddings: bool = False):
            del return_embeddings
            out = self.w.expand(ids.size(0), ids.size(1), 4).clone()
            out[..., 0] = out[..., 0] + 5.0  # 100% accuracy on target 0
            if not self.training:
                self.eval_calls += 1
                if self.eval_calls == 2:
                    out = torch.full_like(out, float("nan"))
            return out

    def _build_nan_eval():
        m = _NaNEvalOnEpoch2()
        return m, torch.optim.AdamW(m.parameters(), lr=1e-3), "test_nan_eval"

    nan_res, nm_ref, no_ref = _train_and_eval_zoology_arm(
        arm_name="test_nan_eval", build_fn=_build_nan_eval, zmods=zmods,
        train_dl=tiny_dl, test_dl=tiny_dl, slice_keys=["input_seq_len"],
        max_epochs=3, base_lr=1e-3, early_stop_acc=None, device=device, use_mk=False, seq_len_for_state=8,
    )
    del nm_ref, no_ref
    # B7: ran all 3 epochs despite 1.0 acc on epoch 1 (no silent early stopping!)
    assert nan_res["epochs_run"] == 3 and nan_res["epoch_to_target_995"] == 1
    # B9a: intermediate NaN validation epoch MUST poison all_eval_finite & all_finite!
    assert nan_res["all_eval_finite"] is False and nan_res["all_finite"] is False

    # B9b: Overflowing grads skipped by GradScaler MUST produce amp_skipped_steps==2, committed_steps==0, all_finite==False!
    class _OverflowGradModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones((1, 1, 4)))

        def forward(self, ids: torch.Tensor, return_embeddings: bool = False):
            del return_embeddings
            out = self.w.expand(ids.size(0), ids.size(1), 4)
            if self.training:
                out.register_hook(lambda g: torch.full_like(g, float("inf")))
            return out

    def _build_ovf():
        m = _OverflowGradModel()
        grps = opt67.build_atg_param_groups(m, base_lr=1e-3, base_wd=0.0, use_mup=False)
        return m, opt67.ChordATGOptim(grps, lr=1e-3, weight_decay=0.0, mode="O6"), "test_ovf"

    cpu_scaler = torch.amp.GradScaler("cpu", enabled=True)
    ovf_res, om_ref, oo_ref = _train_and_eval_zoology_arm(
        arm_name="test_ovf", build_fn=_build_ovf, zmods=zmods,
        train_dl=tiny_dl + tiny_dl, test_dl=tiny_dl, slice_keys=["input_seq_len"],
        max_epochs=1, base_lr=1e-3, early_stop_acc=None, device=device, use_mk=False, seq_len_for_state=8,
        grad_scaler_override=cpu_scaler,
    )
    del om_ref, oo_ref
    assert ovf_res["attempted_steps"] == 2 and ovf_res["amp_skipped_steps"] == 2
    assert ovf_res["committed_steps"] == 0 and ovf_res["training_updates_valid"] is False
    assert ovf_res["all_finite"] is False

    # R2-B1: Exact O6 optimizer `nonfinite_skips` (without GradScaler!) MUST be counted & reconciled!
    def _build_o6_step2_skip():
        m = ChordV67ZoologyModel(
            vocab_size=256, d_model=64, n_layers=2, n_heads=2, max_position_embeddings=64,
            window=16, chunk_size=16, enable_semantic_head=False,
        )
        calls = [0]
        def _inj(g):
            calls[0] += 1
            return torch.full_like(g, float("inf")) if calls[0] == 2 else g
        m.model.emb.weight.register_hook(_inj)
        grps = m.model.optimizer_param_groups(base_lr=1e-3, base_wd=0.01, use_mup=True)
        return m, opt67.ChordATGOptim(grps, lr=1e-3, weight_decay=0.01, mode="O6"), "test_o6_skip"

    o6_skip_res, sm_ref, so_ref = _train_and_eval_zoology_arm(
        arm_name="test_o6_skip", build_fn=_build_o6_step2_skip, zmods=zmods,
        train_dl=tiny_dl + tiny_dl, test_dl=tiny_dl, slice_keys=["input_seq_len"],
        max_epochs=1, base_lr=1e-3, early_stop_acc=None, device=device, use_mk=False, seq_len_for_state=8,
    )
    del sm_ref, so_ref
    assert o6_skip_res["attempted_steps"] == 2 and o6_skip_res["optimizer_step_calls"] == 2
    assert o6_skip_res["optimizer_nonfinite_skips"] == 1 and o6_skip_res["committed_steps"] == 1
    assert o6_skip_res["no_optimizer_nonfinite_skips"] is False and o6_skip_res["all_finite"] is False

    # Adv B: Final NaN validation epoch & empty validation loader MUST produce None accuracy & all_finite=False!
    class _AlwaysNaNEval(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros((1, 1, 4)))
        def forward(self, ids: torch.Tensor, return_embeddings: bool = False):
            del return_embeddings
            out = self.w.expand(ids.size(0), ids.size(1), 4).clone()
            return out if self.training else torch.full_like(out, float("nan"))

    def _build_nan_final():
        m = _AlwaysNaNEval()
        return m, torch.optim.AdamW(m.parameters(), lr=1e-3), "test_nan_final"

    nan_final_res, nf_m, nf_o = _train_and_eval_zoology_arm(
        arm_name="test_nan_final", build_fn=_build_nan_final,
        zmods=zmods, train_dl=tiny_dl, test_dl=tiny_dl, slice_keys=["input_seq_len"],
        max_epochs=1, base_lr=1e-3, early_stop_acc=None, device=device, use_mk=False, seq_len_for_state=8,
    )
    del nf_m, nf_o
    assert nan_final_res["final_val_accuracy"] is None and nan_final_res["best_val_accuracy"] is None
    assert nan_final_res["all_eval_finite"] is False and nan_final_res["all_finite"] is False

    empty_val_res, ev_m, ev_o = _train_and_eval_zoology_arm(
        arm_name="test_empty_val", build_fn=_build_nan_eval, zmods=zmods,
        train_dl=tiny_dl, test_dl=[], slice_keys=["input_seq_len"],
        max_epochs=1, base_lr=1e-3, early_stop_acc=None, device=device, use_mk=False, seq_len_for_state=8,
    )
    del ev_m, ev_o
    assert empty_val_res["final_val_accuracy"] is None and empty_val_res["all_eval_finite"] is False and empty_val_res["all_finite"] is False

    print(
        f"\n[PASS] eval_zoology_v67 --self-test PASSED "
        f"(zoology git={prov['git_commit']}, 5 tasks verified, B7/B8/B9/R2-B1/AdvB regressions + ChordV67 vs MHA L=64/128 green!)",
        flush=True,
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Official HazyResearch Zoology Adapter & Harness for Chord v6.7")
    ap.add_argument("--suite", type=str, default="t4_mqar", choices=("t4_mqar", "t4_recall_all"))
    ap.add_argument("--zoology-repo", type=str, default=None, help="Path to upstream HazyResearch/zoology checkout")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--lr-chord", type=float, default=1.5e-3)
    ap.add_argument("--lr-mha", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--early-stop-acc", type=float, default=None, help="Optional early-stop threshold (default: None for fixed-budget head-to-head)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--use-megakernel", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    z_repo = Path(args.zoology_repo) if args.zoology_repo else None
    if args.self_test:
        run_self_test(zoology_repo=z_repo)
        return

    zmods = import_upstream_zoology(z_repo)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke and device.type == "cpu":
        torch.set_num_threads(1)
    use_mk = (True if args.use_megakernel is None else bool(args.use_megakernel)) and (device.type == "cuda")
    out_path = Path(args.out) if args.out else (V67_DIR / f"zoology_{args.suite}_v67.json")

    run_zoology_suite(
        zmods,
        suite=args.suite,
        device=device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        lr_chord=args.lr_chord,
        lr_mha=args.lr_mha,
        weight_decay=args.weight_decay,
        seed=args.seed,
        use_mk=use_mk,
        smoke=args.smoke,
        out_path=out_path,
        early_stop_acc=args.early_stop_acc,
    )
    print(f"\n[DONE] Zoology suite {args.suite!r} saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
