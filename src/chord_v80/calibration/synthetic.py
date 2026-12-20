# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Deterministic miniature synthetic tokenizer, records, and smoke runner for offline verification."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from typing import Any

import benchmarks.v7_0_transport.eval_suite_v73 as ev73
import torch
from torch import Tensor

from chord_v80.calibration.builder import build_universal_calibration_v80
from chord_v80.calibration.catalogue import CalibrationAxisSpec, CalibrationRecordV80
from chord_v80.calibration.constants import _MAX_VALID_SEED, _check_int
from chord_v80.calibration.reporting import audit_calibration_coverage_v80, export_calibration_report_v80
from chord_v80.calibration.types import CalibrationTokenBatchV80, UniversalCalibrationConfigV80


class _TinyDeterministicTokenizerV80:
    """Minimal deterministic tokenizer for synthetic self-test / smoke verification (0 external I/O)."""

    def __init__(self, vocab_size: int = 48) -> None:
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=8)
        self.eos_token_id = 0
        self.all_special_ids = [0, 1]
        self.name_or_path = f"synthetic_tok_v{self.vocab_size}"
        base_toks = [
            "<eos>",
            "<bos>",
            "def",
            "return",
            "class",
            "import",
            "if",
            "else",
            "for",
            "while",
            "try",
            "except",
            "SELECT",
            "FROM",
            "WHERE",
            "{",
            "}",
            "[",
            "]",
            ":",
            "=",
            "+",
            "-",
            "0",
            "1",
            "2",
            "hello",
            "world",
            "proof",
            "lemma",
            "中文",
            "测试",
            "Привет",
            "мир",
            "مرحبا",
            "عربي",
            "नमस्ते",
            "हिन्दी",
            "αβ",
            "γδ",
            "<think>",
            "</think>",
            "```",
            "<tool_call>",
            "</tool_call>",
            "<0xFF>",
            "fn",
            "let",
        ]
        while len(base_toks) < self.vocab_size:
            base_toks.append(f"tok_{len(base_toks)}")
        self._id_to_str = base_toks[: self.vocab_size]
        self._str_to_id = {s: i for i, s in enumerate(self._id_to_str)}

    def __len__(self) -> int:
        return self.vocab_size

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id_to_str[int(tid) % self.vocab_size]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False, **_: Any) -> str:
        out = []
        for i in ids:
            ii = int(i) % self.vocab_size
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            out.append(self._id_to_str[ii])
        return " ".join(out)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok in self._str_to_id:
                ids.append(self._str_to_id[tok])
            else:
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                ids.append(2 + (h % (self.vocab_size - 2)))
        return ids


def _build_synthetic_records_v80(n_cells: int = 5, per_cell: int = 8) -> list[CalibrationRecordV80]:
    """Deterministic multi-domain synthetic corpus for self-test & smoke."""
    snippets = [
        (
            "code",
            "def fn_{i} ( x ) : return x + {i} # Python code {j}",
            ("prompt", "code_open", "code_body", "code_close", "answer"),
        ),
        ("math", "proof lemma {i} : 0 + 1 = 1 and {i} + 2 = {j}", ("prompt", "reasoning", "reasoning_close", "answer")),
        ("json", '{{ "id" : {i} , "val" : [ 0 , 1 , {j} ] }}', ("prompt", "json_object", "termination")),
        ("multilingual", "中文 测试 Привет мир مرحبا عربي नमस्ते हिन्दी αβ {i} {j}", ("prompt", "answer", "termination")),
        ("prose", "hello world summary sentence {i} with token {j}", ("prompt", "answer", "termination")),
    ]
    recs: list[CalibrationRecordV80] = []
    idx = 0
    for c in range(n_cells):
        src, tmpl, behs = snippets[c % len(snippets)]
        for k in range(per_cell):
            txt = tmpl.format(i=idx, j=idx + 17)
            recs.append(
                CalibrationRecordV80(
                    record_id=f"rec_{c}_{k}_{idx}",
                    text=txt,
                    cell_id=c,
                    source_id=f"synth_{src}",
                    repo_id=f"repo_{c}_{k}",
                    file_id=f"file_{c}_{k}.txt",
                    task_id=f"task_{c}_{k}",
                    prompt=txt,
                    behavior_labels=behs,
                )
            )
            idx += 1
    return recs


@torch.no_grad()
def _run_smoke(*, device: str | None = None, seed: int = 20261219, output_json: str | None = None) -> dict[str, Any]:
    """Fast end-to-end synthetic smoke exercising build -> val audit -> eval audit -> strict JSON export."""
    _check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = _TinyDeterministicTokenizerV80(48)
    recs = _build_synthetic_records_v80(n_cells=5, per_cell=10)
    axes5 = tuple(
        CalibrationAxisSpec(
            i, ["code", "math", "json", "multilingual", "prose"][i], "f", "m", "short", 2, 64, 0.2, 2, True
        )
        for i in range(5)
    )
    cfg = UniversalCalibrationConfigV80(
        hub_name="synthetic_smoke",
        hidden_size=6,
        vocab_size=48,
        ops_length=1,
        device=str(dev),
        seed=seed,
        vocab_chunk_size=12,
        context_chunk_size=8,
        candidate_chunk_size=16,
        min_rows_per_cell=2,
        max_selected_feature_rows=256,
        max_context_tokens=32,
        innovation_delta=0.10,
        jacobi_sweeps=8,
        hedge_rounds=8,
        self_test_only=True,
    )

    def _feat(sid: int, b: CalibrationTokenBatchV80) -> Tensor:
        ar = b.input_ids.to(device=dev, dtype=torch.float64).unsqueeze(-1) + 1.0
        basis = torch.tensor([0.11, 0.19, 0.29, 0.41, 0.53, 0.67], device=dev, dtype=torch.float64).reshape(1, 1, 6)
        return torch.sin(ar * basis + float(sid + 1)) * 0.25

    bundle = build_universal_calibration_v80(
        recs,
        tokenizer=tok,
        cfg=cfg,
        feature_provider=_feat,
        axes=axes5,
        explicit_splits={
            r.record_id: ("cal" if i % 5 < 3 else ("val" if i % 5 == 3 else "eval")) for i, r in enumerate(recs)
        },
    )
    eval_aud = audit_calibration_coverage_v80(bundle, feature_provider=_feat, phase="frozen_eval")
    rep = export_calibration_report_v80(bundle, audit=eval_aud, output_json=None)
    rep["mode"] = "synthetic_smoke"
    rep["synthetic_verification_only"] = True
    rep["elapsed_sec"] = time.perf_counter() - t0
    ev73.assert_strict_rfc8259_json(rep)
    if output_json is not None:
        ev73.save_json_atomic(output_json, rep)
    return rep
