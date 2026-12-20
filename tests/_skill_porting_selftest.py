# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Plain-torch self-test & smoke runners for ``chord_v80.skill_porting`` (ZERO pytest dependency)."""

from __future__ import annotations

import math
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.skill_porting import (
    _MAX_VALID_SEED,
    REAL_CODE_SKILL_PORT_SCHEMA_V73,
    RealCodePortConfigV73,
    _build_live_dataset_provenance,
    _device_top_r_right_directions,
    _format_mbpp_prompt,
    _normalize_mbpp_test_setup,
    _pack_token_batches,
    _should_stop_mbpp_generation,
    _tokenize_prompt_pair_aligned,
    _ur12_tolerance_for_dtype,
    build_shared_vocab_bijection_v73,
    capture_endpoint_layer_and_event_tensors_v73,
    chunked_greedy_next_token_v73,
    evaluate_full_vocab_ppl_v73,
    export_large_k_adapter_metrics_v73,
    extract_python_completion_v73,
    fit_large_k_shared_code_adapter_v73,
    get_decoder_layers_v73,
    get_ffn_down_proj_v73,
    graft_multilayer_ffn_protected_v73,
    greedy_decode_chunked_v73,
    load_v73_transport_deps,
    match_relative_layer_indices_v73,
    run_python_unittest_sandboxed_v73,
    summarize_problem_flips_v73,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _require(cond: bool, msg: str = "self-test check failed") -> None:
    if not cond:
        raise AssertionError(msg)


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
        pieces: list[str] = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            if 0 <= ii < len(self._id_to_tok):
                pieces.append(self._id_to_tok[ii])
        return "".join(pieces)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        pos = 0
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
    ) -> dict[str, torch.Tensor]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation:
            ids = ids[:max_length]
        if len(ids) == 0:
            ids = [1]
        t = torch.tensor([ids], dtype=torch.int64)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def _build_synthetic_pair_tokenizers() -> tuple[_SyntheticCodeTokenizer, _SyntheticCodeTokenizer]:
    """Build two synthetic tokenizers with DIFFERENT vocab sizes (``V_A=128``, ``V_B=96``),
    permuted shared Python tokens, and distinct non-shared tokens."""
    shared_code = [
        "def", " ", "return", "for", "in", "if", "else", "range", "len", "sum",
        "(", ")", "[", "]", ":", ",", ".", "=", "+", "-", "*", "/", "%", "\n",
        "    ", "a", "b", "x", "y", "n", "s", "r", "0", "1", "2", "3", "4", "5",
        "6", "7", "8", "9", "true", "false", "the", "and", "of", "to", "is",
        "with", "from", "data", "text", "word", "line", "code", "val", "res",
        "add", "mul", "sq", "inc", "abs", "min", "max", "list",
    ]
    vocab_a = ["<eos>"] + list(shared_code) + [f"<src_only_{i}>" for i in range(128 - 1 - len(shared_code))]
    vocab_b = ["<eos>"] + list(reversed(shared_code)) + [f"<tgt_only_{i}>" for i in range(96 - 1 - len(shared_code))]
    return _SyntheticCodeTokenizer(vocab_a, rev="syn-a-v1"), _SyntheticCodeTokenizer(vocab_b, rev="syn-b-v1")


def _run_smoke(output_json: str | None = None, seed: int = 20260703) -> dict[str, Any]:
    """Run fast end-to-end cross-architecture miniature real-code skill porting smoke."""
    usp73, ev73 = load_v73_transport_deps()
    usp73._check_int(seed, "seed", min_val=0, max_val=_MAX_VALID_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    src = usp73.MiniHybridGatedDeltaSourceV73(
        vocab_size=128, hidden_size=48, num_layers=3, device=dev, dtype=torch.float32
    ).eval()
    tgt = usp73.MiniDenseAttentionTargetV73(
        vocab_size=96, hidden_size=32, num_layers=3, device=dev, dtype=torch.float32
    ).eval()

    code_corpus = [
        "def add(a, b):\n    return a + b\n",
        "def mul(a, b):\n    return a * b\n",
        "def sq(x):\n    return x * x\n",
        "def inc(n):\n    return n + 1\n",
    ]
    bij = build_shared_vocab_bijection_v73(
        tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=48,
        code_corpus_texts=code_corpus, device=dev,
    )
    ev_a, ev_b = bij["source_event_ids"], bij["target_event_ids"]

    cfg = RealCodePortConfigV73(
        k_shared_code_tokens=48, num_graft_layers=2,
        ffn_base_lambda_grid=(1.0, 10.0), ffn_alpha_grid=(0.25, 0.5),
        adapter_rank=8, adapter_lambda_grid=(0.0, 0.1, 1.0, 10.0, 100.0),
        adapter_max_base_kl_budget=0.05, adapter_k_block_size=16,
        vocab_chunk_size=32, context_chunk_size=16, jacobi_sweeps=10, power_iters=6, max_new_tokens=16,
    )
    cfg.validate(source_vocab_size=128, target_vocab_size=96, target_hidden_size=32, target_num_layers=3)

    code_p = [f"def add(a, b):\n    x = a + {i}\n    y = b + {10 + i}\n    " for i in range(48)]
    base_p = [f"the data word {i} and text line {100 + i} from val {200 + i}" for i in range(48)]
    _require(len(set(code_p)) == 48 and len(set(base_p)) == 48, "smoke prompt uniqueness failed")

    def _tok_pair(
        ps: Sequence[str],
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor | None]], list[tuple[torch.Tensor, torch.Tensor | None]]]:
        sa, sb, _ = _tokenize_prompt_pair_aligned(tok_a, tok_b, ps)
        return sa, sb

    sf_t, tf_t = _tok_pair(code_p[:24] + base_p[:24])
    sv_t, tv_t = _tok_pair(code_p[24:36] + base_p[24:36])
    st_t, tt_t = _tok_pair(code_p[36:48] + base_p[36:48])

    val_prose_batches = [tok_b(p)["input_ids"] for p in base_p[24:32]]
    tst_code_batches = [tok_b(p)["input_ids"] for p in code_p[36:44]]
    tst_prose_batches = [tok_b(p)["input_ids"] for p in base_p[36:44]]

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

    g_sm = torch.Generator(device=dev).manual_seed(seed + 99)
    w_plant = torch.randn((32, 8), generator=g_sm, device=dev, dtype=torch.float32) * 0.35
    c_plant = torch.randn((8, 48), generator=g_sm, device=dev, dtype=torch.float32) * 0.6
    for src_c, tgt_c, ns in (
        (src_fit_cap, tgt_fit_cap, 24),
        (src_val_cap, tgt_val_cap, 12),
        (src_tst_cap, tgt_tst_cap, 12),
    ):
        z_new = tgt_c["event_logits"].clone()
        z_new[:ns, :48] = z_new[:ns, :48] + ((tgt_c["final_hidden"][:ns] @ w_plant) @ c_plant).to(torch.float64)
        src_c["event_logits"] = z_new

    raw_s2 = fit_large_k_shared_code_adapter_v73(
        src_fit_cap["final_hidden"],
        tgt_fit_cap["final_hidden"],
        src_fit_cap["event_logits"],
        tgt_fit_cap["event_logits"],
        24,
        tgt_val_cap["final_hidden"],
        src_val_cap["event_logits"],
        tgt_val_cap["event_logits"],
        12,
        tgt_tst_cap["final_hidden"],
        src_tst_cap["event_logits"],
        tgt_tst_cap["event_logits"],
        12,
        ev_b,
        96,
        cfg,
    )
    adapter = raw_s2["adapter"]
    s2_m = export_large_k_adapter_metrics_v73(raw_s2, cfg)

    ported_code_ppl = evaluate_full_vocab_ppl_v73(
        tgt, tst_code_batches, adapter=adapter, vocab_chunk_size=32, context_chunk_size=16
    )
    ported_prose_ppl = evaluate_full_vocab_ppl_v73(
        tgt, tst_prose_batches, adapter=adapter, vocab_chunk_size=32, context_chunk_size=16
    )

    gen_base = greedy_decode_chunked_v73(
        tgt, tok_b("def add(a, b):\n")["input_ids"], max_new_tokens=8, vocab_chunk_size=32
    )
    gen_port = greedy_decode_chunked_v73(
        tgt, tok_b("def add(a, b):\n")["input_ids"], max_new_tokens=8, adapter=adapter, vocab_chunk_size=32
    )

    c_bad = "def add(a, b):\n    return a - b\n"
    c_good = "def add(a, b):\n    return a + b\n"
    c_sq = "def sq(x):\n    return x * x\n"
    sb_base = [
        {"task_id": 1, "code": c_bad, **run_python_unittest_sandboxed_v73(c_bad, ["assert add(2, 3) == 5"])},
        {"task_id": 2, "code": c_sq, **run_python_unittest_sandboxed_v73(c_sq, ["assert sq(4) == 16"])},
    ]
    sb_port = [
        {"task_id": 1, "code": c_good, **run_python_unittest_sandboxed_v73(c_good, ["assert add(2, 3) == 5"])},
        {"task_id": 2, "code": c_sq, **run_python_unittest_sandboxed_v73(c_sq, ["assert sq(4) == 16"])},
    ]
    flip_smoke = summarize_problem_flips_v73(sb_base, sb_port)

    v70_dir = _REPO_ROOT / "benchmarks" / "v7_0_transport"
    provenance = ev73.build_provenance_metadata(
        device=dev,
        teacher_config={
            "arch": "MiniHybridGatedDeltaSourceV73",
            "V": 128,
            "d": 48,
            "bijection_sha256": bij["bijection_sha256"],
        },
        student_config={"arch": "MiniDenseAttentionTargetV73", "V": 96, "d": 32, "cfg": asdict(cfg)},
        seeds={"main": seed},
        student_path_label="smoke_real_code_porting",
        extra_dependency_files=(
            v70_dir / "real_code_skill_porting_v73.py",
            v70_dir / "unified_skill_porting_v73.py",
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
    serialized = dumps_strict_rfc8259(report, indent=2)
    if output_json is not None:
        atomic_write_text(Path(output_json), serialized + "\n")
    return report


def _run_self_test() -> dict[str, Any]:
    """Exhaustive verification suite covering bijection, config, sandboxed Python eval,
    chunked < V PPL/greedy parity, Stage 1 FFN graft, Stage 2 large-K adapter + UR12 + NaN rollback,
    and 4-dtype #666/#786 FakeTensorMode(device='cuda:0') purity with positive controls."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    usp73, ev73 = load_v73_transport_deps()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Exact 1-to-1 shared BPE bijection & fail-closed validation
    tok_a, tok_b = _build_synthetic_pair_tokenizers()
    bij = build_shared_vocab_bijection_v73(
        tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=60,
        code_corpus_texts=["def add(a, b):\n    return a + b\n"], device=dev,
    )
    _require(bij["bijection_verified_exact"] and bij["n_selected"] == 60 and bij["n_shared_total"] >= 60)
    for sid, tid in zip(bij["source_event_id_list"], bij["target_event_id_list"], strict=True):
        _require(tok_a.decode([sid]) == tok_b.decode([tid]))
    _require(match_relative_layer_indices_v73(28, 24, 4) == [(20, 23), (21, 25), (22, 26), (23, 27)])
    _require(match_relative_layer_indices_v73(24, 28, 4) == [(24, 20), (25, 21), (26, 22), (27, 23)])

    for bad_fn in (
        lambda: RealCodePortConfigV73(k_shared_code_tokens=0).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=10, adapter_rank=11).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=4096, adapter_rank=2049).validate(),
        lambda: RealCodePortConfigV73(k_shared_code_tokens=95).validate(source_vocab_size=128, target_vocab_size=96),
        lambda: RealCodePortConfigV73(num_graft_layers=5).validate(target_num_layers=4),
        lambda: build_shared_vocab_bijection_v73(
            tok_a, tok_b, source_vocab_size=128, target_vocab_size=96, k_events=95
        ),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected validation error")
        except ValueError:
            pass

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
    _require(len(ev_cfg_chk["datasets"]) == 2 and ev_cfg_chk["datasets"][0]["domain"] == "code")
    _require(ev_cfg_chk["datasets"][1]["domain"] == "prose" and ev_cfg_chk["total_declared_dataset_tokens"] == 65536)

    _require(_ur12_tolerance_for_dtype(torch.float64, 0.0, 0.0) == 1e-10)
    _require(_ur12_tolerance_for_dtype(torch.float32, 0.0, 0.0) == 1e-6)
    _require(_ur12_tolerance_for_dtype(torch.bfloat16, 0.0, 0.0) == 1e-5)
    _require(_ur12_tolerance_for_dtype(torch.float16, 2.0, 0.0) == 2e-5)
    _require(5e-7 > _ur12_tolerance_for_dtype(torch.float64, 0.0, 0.0))

    p_dup_1 = "def add(a, b):\n    return a + b\n" + ("x = 1\n" * 4)
    p_dup_2 = "def add(a, b):\n    return a + b\n" + ("x = 2\n" * 4)
    _, _, k_trunc_1 = _tokenize_prompt_pair_aligned(tok_a, tok_b, [p_dup_1, p_dup_2], max_len=8)
    _require(len(k_trunc_1) == 1)
    _, _, k_trunc_2 = _tokenize_prompt_pair_aligned(tok_a, tok_b, [p_dup_2], max_len=8, exclude_prompts=set(k_trunc_1))
    _require(len(k_trunc_2) == 0)

    class _NfcTokWrapper:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return self._inner.encode(unicodedata.normalize("NFC", text), add_special_tokens=add_special_tokens)

        def __call__(self, text: str, **kw: Any) -> dict[str, torch.Tensor]:
            return self._inner(unicodedata.normalize("NFC", text), **kw)

    nfc_a, nfc_b = _NfcTokWrapper(tok_a), _NfcTokWrapper(tok_b)
    sa_n1, sb_n1, kn_1 = _tokenize_prompt_pair_aligned(nfc_a, nfc_b, ["def add(a, b): # caf\u00e9\n"])
    _require(len(kn_1) == 1)
    s_id_set = {tuple(int(x) for x in sa_n1[0][0][0].tolist())}
    t_id_set = {tuple(int(x) for x in sb_n1[0][0][0].tolist())}
    _, _, kn_2 = _tokenize_prompt_pair_aligned(
        nfc_a, nfc_b, ["def add(a, b): # cafe\u0301\n"],
        exclude_prompts=set(kn_1), exclude_src_ids=s_id_set, exclude_tgt_ids=t_id_set,
    )
    _require(len(kn_2) == 0)

    # 2. Sandboxed subprocess Python evaluator (B08, B09, B10)
    r_pass = run_python_unittest_sandboxed_v73("def f(x):\n    return x * 2\n", ["assert f(21) == 42"], timeout_sec=1.0)
    _require(r_pass["syntax_valid"] and r_pass["passed"] and not r_pass["timed_out"])
    r_fail = run_python_unittest_sandboxed_v73("def f(x):\n    return x + 1\n", ["assert f(21) == 42"], timeout_sec=1.0)
    _require(r_fail["syntax_valid"] and not r_fail["passed"] and r_fail["error_type"] == "AssertionError")
    r_syn = run_python_unittest_sandboxed_v73("def f(x)\n    return x\n", ["assert f(1) == 1"], timeout_sec=1.0)
    _require(not r_syn["syntax_valid"] and not r_syn["passed"] and r_syn["error_type"] == "SyntaxError")
    r_ret = run_python_unittest_sandboxed_v73("return 1\n", ["assert True"], timeout_sec=1.0)
    _require(not r_ret["syntax_valid"] and not r_ret["passed"] and r_ret["error_type"] == "SyntaxError")
    r_exit = run_python_unittest_sandboxed_v73("import sys\nsys.exit(0)\n", ["assert False"], timeout_sec=1.0)
    _require(not r_exit["passed"] and r_exit["error_type"] == "EarlyExitWithoutSentinel")
    try:
        run_python_unittest_sandboxed_v73("def f():\n    return 1\n", [], timeout_sec=1.0)
        raise AssertionError("Empty assertions must raise ValueError")
    except ValueError:
        pass
    san_setup = _normalize_mbpp_test_setup({"test_imports": ["import math"], "test_setup_code": ""})
    r_san = run_python_unittest_sandboxed_v73(
        "def f(x):\n    return math.isqrt(x)\n", ["assert f(9) == 3"], test_setup_code=san_setup, timeout_sec=1.0
    )
    _require(r_san["passed"])
    r_nonl = run_python_unittest_sandboxed_v73(
        "def f(x):\n    print('result', end=' ')\n    return x + 1\n", ["assert f(4) == 5"], timeout_sec=1.0
    )
    _require(r_nonl["syntax_valid"] and r_nonl["passed"])
    ext_fenced = extract_python_completion_v73("def f(x):\n", "```python\n    return x + 1\n```\n")
    _require(run_python_unittest_sandboxed_v73(ext_fenced, ["assert f(4) == 5"], timeout_sec=1.0)["passed"])
    ext_1line_rep = extract_python_completion_v73("def f(x):\n", "```python\ndef f(x): return x + 1\n```\n")
    _require(run_python_unittest_sandboxed_v73(ext_1line_rep, ["assert f(4) == 5"], timeout_sec=1.0)["passed"])

    class _FenceTok:
        def decode(self, ids: Sequence[Any], skip_special_tokens: bool = False) -> str:
            return "".join(str(x) for x in ids)

    _ftok = _FenceTok()
    _require(not _should_stop_mbpp_generation(_ftok, ["\n", "```", "python", "\n", " ", " ", " ", " "]))  # type: ignore[arg-type]
    _require(
        _should_stop_mbpp_generation(_ftok, ["\n", "```", "python", "\n", "    return 1\n", "```", "\n", " "])  # type: ignore[arg-type]
    )
    _require(_should_stop_mbpp_generation(_ftok, ["    ", "return", " ", "x", "+", "1", "\n", "```"]))  # type: ignore[arg-type]
    _, sig_1line = _format_mbpp_prompt(
        {"prompt": "Add one", "code": "def f(x: int) -> int: return x + 1", "test_list": ["assert f(1) == 2"]}
    )
    _require("return" not in sig_1line and sig_1line == "def f(x: int) -> int:")
    r_to = run_python_unittest_sandboxed_v73("def f():\n    while True:\n        pass\n", ["f()"], timeout_sec=0.35)
    _require(r_to["syntax_valid"] and not r_to["passed"] and r_to["timed_out"] and r_to["elapsed_sec"] < 2.0)

    b_510 = _pack_token_batches(tok_b, [" ".join(["a"] * 257)], seq_len=256, target_tokens=510)
    _require(sum(int(b.shape[1]) - 1 for b in b_510) == 510)
    b_512 = _pack_token_batches(tok_b, ["a" * 515], seq_len=256, target_tokens=512)
    _require(sum(int(b.shape[1]) - 1 for b in b_512) == 512)

    # 3. Exact chunked < V PPL, greedy argmax, batched EOS, & NaN fail-closed
    torch.manual_seed(17)
    mini_tgt = usp73.MiniDenseAttentionTargetV73(
        vocab_size=64, hidden_size=24, num_layers=2, device=dev, dtype=torch.float64
    ).eval()
    ev_ids = torch.tensor([3, 7, 15, 31, 50], device=dev, dtype=torch.int64)
    ad = usp73.SkillPortAdapterV73(24, 4, ev_ids, vocab_size=64, device=dev, dtype=torch.float64)
    with torch.no_grad():
        ad.u_proj.copy_(torch.randn((24, 4), device=dev, dtype=torch.float64) * 0.4)
        ad.c_head.copy_(torch.randn((4, 5), device=dev, dtype=torch.float64) * 0.8)
    seq_test = torch.randint(1, 63, (2, 10), device=dev, dtype=torch.int64)
    ppl_chunked = evaluate_full_vocab_ppl_v73(
        mini_tgt, [seq_test], adapter=ad, vocab_chunk_size=13, context_chunk_size=5
    )
    with torch.no_grad():
        h_ref = mini_tgt.forward_hidden(seq_test[:, :-1]).reshape(-1, 24)
        z_ref = F.linear(h_ref, mini_tgt.lm_head.weight, getattr(mini_tgt.lm_head, "bias", None)).to(torch.float64)
        z_ref = z_ref - z_ref.amax(dim=-1, keepdim=True)
        z_ref[:, ev_ids] = z_ref[:, ev_ids] + ad.delta_event_logits(h_ref).to(torch.float64)
        nll_dense = float(F.cross_entropy(z_ref, seq_test[:, 1:].reshape(-1)).item())
    _require(abs(float(ppl_chunked["nll"].item()) - nll_dense) < 1e-12)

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
    ad_1e16 = usp73.SkillPortAdapterV73(
        1, 1, torch.tensor([1, 2], device=dev), vocab_size=7, device=dev, dtype=torch.float64
    )
    with torch.no_grad():
        ad_1e16.u_proj.fill_(1.0)
        ad_1e16.c_head.fill_(1e16)
    ppl_1e16 = evaluate_full_vocab_ppl_v73(
        zm, [torch.tensor([[0, 1]], device=dev)], adapter=ad_1e16, vocab_chunk_size=3
    )
    _require(bool(ppl_1e16["ok"].item()) and abs(float(ppl_1e16["ppl"].item()) - 2.0) < 1e-12)

    next_chunked, v_ok = chunked_greedy_next_token_v73(
        h_ref, mini_tgt.lm_head.weight, adapter=ad, vocab_chunk_size=11, return_valid=True
    )
    _require(bool(v_ok.all().item()) and torch.equal(next_chunked, z_ref.argmax(dim=-1)))
    ad_nan = usp73.SkillPortAdapterV73(
        1, 1, torch.tensor([1, 2], device=dev), vocab_size=7, device=dev, dtype=torch.float64
    )
    with torch.no_grad():
        ad_nan.u_proj.fill_(float("nan"))
        ad_nan.c_head.fill_(1.0)
    tok_nan, ok_nan = chunked_greedy_next_token_v73(
        torch.ones((1, 1), device=dev, dtype=torch.float64),
        zm.lm_head.weight,
        adapter=ad_nan,
        vocab_chunk_size=3,
        return_valid=True,
    )
    _require((not bool(ok_nan[0].item())) and int(tok_nan[0].item()) == -1)

    with torch.no_grad():
        zm.lm_head.weight[1, 0] = 5.0
    dec_b2 = greedy_decode_chunked_v73(
        zm,
        torch.zeros((2, 2), device=dev, dtype=torch.int64),
        max_new_tokens=3,
        eos_token_id=1,
        return_details=True,
        vocab_chunk_size=3,
    )
    _require(dec_b2["lengths"].tolist() == [1, 1] and dec_b2["tokens"][:, 1:].tolist() == [[-1, -1], [-1, -1]])
    dec_b2_sync = greedy_decode_chunked_v73(
        zm,
        torch.zeros((2, 2), device=dev, dtype=torch.int64),
        max_new_tokens=3,
        eos_token_id=1,
        sync_early_stop=True,
        vocab_chunk_size=3,
    )
    _require(tuple(dec_b2_sync.shape) == (2, 1))

    # Subspace B05 / R2-03 / R3-02 checks
    y_b05 = torch.zeros((2, 1024), device=dev, dtype=torch.float64)
    y_b05[0, 0] = 1.0
    y_b05[1, 1:33] = 0.99
    y_b05[1, -33:-1] = 0.99
    v_b05, ok_b05 = _device_top_r_right_directions(y_b05, 1)
    _require(bool(ok_b05.item()) and abs(float((y_b05 @ v_b05).square().sum().item()) - 62.7264) < 1e-8)
    y_r2 = torch.randn((8, 2), device=dev, dtype=torch.float64) @ torch.randn((2, 16), device=dev, dtype=torch.float64)
    _, ok_r4 = _device_top_r_right_directions(y_r2, 4)
    _require(not bool(ok_r4.item()))
    torch.manual_seed(101)
    k_ln = 128
    y_ln = torch.zeros((520, k_ln), device=dev, dtype=torch.float64)
    q_ln, _ = torch.linalg.qr(torch.randn((k_ln, 5), device=dev, dtype=torch.float64))
    y_ln[:4] = torch.diag(torch.tensor([5.0, 4.0, 3.0, 2.0], device=dev, dtype=torch.float64)) @ q_ln[:, :4].T
    y_ln[4:] = (10.0 / math.sqrt(516.0)) * q_ln[:, 4:5].T
    v_ln, ok_ln = _device_top_r_right_directions(y_ln, 4)
    _require(bool(ok_ln.item()) and abs(float((y_ln @ v_ln).square().sum().item()) - 150.0) < 1e-4)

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
        _require((not m_b4["certificate_valid"]) and m_b4["accepted"] == 0.0 and m_b4["pareto_all_ok"] == 0.0)

    mini_src_v = usp73.MiniHybridGatedDeltaSourceV73(
        vocab_size=64, hidden_size=20, num_layers=2, device=dev, dtype=torch.float32
    ).eval()
    mini_tgt_v = usp73.MiniDenseAttentionTargetV73(
        vocab_size=64, hidden_size=16, num_layers=2, device=dev, dtype=torch.float32
    ).eval()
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

    # R3-01: Singular nullspace Fisher rolls back to zero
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
    _require((not m_r31["certificate_valid"]) and m_r31["accepted"] == 0.0)
    _require(float(raw_r31["adapter"].u_proj.abs().amax().item()) == 0.0)
    _require(float(raw_r31["adapter"].c_head.abs().amax().item()) == 0.0)

    # R3-02: Provable norm upper bound on [540, 600]
    torch.manual_seed(102)
    q_540, _ = torch.linalg.qr(torch.randn((600, 5), device=dev, dtype=torch.float64))
    y_540 = torch.zeros((540, 600), device=dev, dtype=torch.float64)
    y_540[:4] = torch.diag(torch.tensor([5.0, 4.0, 3.0, 2.0], device=dev, dtype=torch.float64)) @ q_540[:, :4].T
    y_540[4:] = (12.0 / math.sqrt(536.0)) * q_540[:, 4:5].T
    v_540, ok_540 = _device_top_r_right_directions(y_540, 4)
    _require((not bool(ok_540.item())) or abs(float((y_540 @ v_540).square().sum().item()) - 194.0) < 1e-2)

    # R2-08/R3-04: Duplicate event IDs invalidate Stage 1 with ZERO weight mutations
    dp_ver_before = [get_ffn_down_proj_v73(lyr).weight._version for lyr in get_decoder_layers_v73(mini_tgt_v)]
    rep_bad_ev = graft_multilayer_ffn_protected_v73(
        mini_src_v, mini_tgt_v,
        source_fit_prompts=p_ok, target_fit_prompts=p_ok, n_skill_fit=1, target_val_prompts=p_ok,
        source_val_event_logits=z_ok, n_skill_val=1,
        target_val_base_ppl_batches=[torch.tensor([[1, 2, 3]], device=dev)],
        source_event_ids=torch.zeros(4, device=dev, dtype=torch.int64),
        target_event_ids=torch.zeros(4, device=dev, dtype=torch.int64),
        cfg=RealCodePortConfigV73(
            k_shared_code_tokens=4,
            num_graft_layers=1,
            ffn_base_lambda_grid=(1.0,),
            ffn_alpha_grid=(0.5,),
            adapter_rank=2,
        ),
    )
    dp_ver_after = [get_ffn_down_proj_v73(lyr).weight._version for lyr in get_decoder_layers_v73(mini_tgt_v)]
    _require((not rep_bad_ev["baseline_ok"]) and rep_bad_ev["layers_accepted"] == 0)
    _require(dp_ver_before == dp_ver_after, f"down_proj.weight mutated: {dp_ver_before} -> {dp_ver_after}")

    # 4. Large-K (K=128, r=8) adapter recovery + UR12 full-vocab parity + NaN rollback
    torch.manual_seed(29)
    v_lk, d_a_lk, d_b_lk, k_lk, r_lk = 256, 36, 24, 128, 8
    w_head_lk = torch.randn((v_lk, d_b_lk), device=dev, dtype=torch.float64) * 0.2
    ev_lk = torch.arange(2, 2 + k_lk, device=dev, dtype=torch.int64)

    def _make_domain_x(n_s: int, n_b: int, d_dim: int) -> torch.Tensor:
        xs = torch.randn((n_s, d_dim), device=dev, dtype=torch.float64) * 0.15
        xs[:, : d_dim // 2] = torch.randn((n_s, d_dim // 2), device=dev, dtype=torch.float64)
        xb = torch.randn((n_b, d_dim), device=dev, dtype=torch.float64) * 0.15
        xb[:, d_dim // 2 :] = torch.randn((n_b, d_dim - d_dim // 2), device=dev, dtype=torch.float64)
        return torch.cat((xs, xb), dim=0)

    x_a_f = _make_domain_x(24, 24, d_a_lk)
    m_ab = torch.zeros((d_a_lk, d_b_lk), device=dev, dtype=torch.float64)
    m_ab[: d_a_lk // 2, : d_b_lk // 2] = torch.randn((d_a_lk // 2, d_b_lk // 2), device=dev, dtype=torch.float64) * 0.35
    m_ab[d_a_lk // 2 :, d_b_lk // 2 :] = (
        torch.randn((d_a_lk - d_a_lk // 2, d_b_lk - d_b_lk // 2), device=dev, dtype=torch.float64) * 0.35
    )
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
    _require(m_lk["certificate_valid"] and m_lk["accepted"] == 1.0)
    _require(m_lk["test_skill_kl_post"] < 0.5 * m_lk["test_skill_kl_pre"])
    ur12_lk = usp73.streamed_full_vocab_kl_with_event_adapter_v73(
        x_b_t[12:], w_head_lk, x_b_t[12:], w_head_lk,
        event_token_ids=ev_lk, event_delta_logits=raw_lk["adapter"].delta_event_logits(x_b_t[12:]),
        vocab_chunk_size=64, context_chunk_size=6,
    )
    ur12_diff = abs(float(ur12_lk["kl"].item()) - m_lk["test_base_kl_post"])
    _require(ur12_diff < 1e-12, f"UR12 K=128 diff too large: {ur12_diff}")
    t_f_nan = t_f.clone()
    t_f_nan[0, 0] = float("nan")
    raw_nan = fit_large_k_shared_code_adapter_v73(
        x_a_f, x_b_f, t_f_nan, s_f, 24, x_b_v, t_v, s_v, 12, x_b_t, t_t, s_t, 12, ev_lk, v_lk, cfg_lk
    )
    _require(float(raw_nan["adapter"].u_proj.abs().amax().item()) == 0.0)
    _require(float(raw_nan["adapter"].c_head.abs().amax().item()) == 0.0)

    # 5. 4-Dtype #666/#786 FakeTensorMode(device="cuda:0") Purity Gate (0 traps!)
    # 5a. Shared chord_v80.numerics.purity_spy audit on pure Jacobi subspace + chunked PPL + greedy decode
    def _pure_kernels_fn(fk_d: torch.device, fk_dt: torch.dtype) -> None:
        v_p, k_p = 509, 64
        ev_p = torch.arange(1, 1 + k_p, device=fk_d, dtype=torch.int64)
        tgt_p = usp73.MiniDenseAttentionTargetV73(vocab_size=v_p, hidden_size=8, num_layers=2, device=fk_d, dtype=fk_dt)
        ad_p = usp73.SkillPortAdapterV73(8, 4, ev_p, vocab_size=v_p, device=fk_d, dtype=fk_dt)
        seq_p = torch.randint(0, v_p, (2, 8), device=fk_d, dtype=torch.int64)
        _ = evaluate_full_vocab_ppl_v73(tgt_p, [seq_p], adapter=ad_p, vocab_chunk_size=128, context_chunk_size=8)
        _ = greedy_decode_chunked_v73(
            tgt_p,
            seq_p[:, :4],
            max_new_tokens=3,
            adapter=ad_p,
            eos_token_id=1,
            return_details=True,
            vocab_chunk_size=128,
        )
        _ = _device_top_r_right_directions(torch.randn((8, k_p), device=fk_d, dtype=fk_dt), 4, jacobi_sweeps=6)

    shared_purity = run_fakecuda_purity_audit_v80(_pure_kernels_fn, mv_elem_cap=16 * 509)
    _require(shared_purity.passed, f"Shared purity spy failed: {shared_purity}")

    # 5b. Full pipeline 4-dtype spy (Stage 1 + Stage 2 + PPL + greedy decode + 5 positive controls)
    fk_traps: list[str] = []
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
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((2,), device="cpu")
        _require(any(t.startswith("bad_out_dev:") for t in fk_traps))
        fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((2,), device="cuda:1")
        _require(any(t.startswith("bad_out_dev:") for t in fk_traps))
        fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((16, v_fk), device=fk_dev)
        _require(any(t.startswith("big_MV:") for t in fk_traps))
        fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.zeros((v_fk, 16), device=fk_dev)
        _require(any(t.startswith("big_VM:") for t in fk_traps))
        fk_traps.clear()
        with _CodePortFakeCudaSpy(vocab_size=v_fk, batch_tokens=16):
            _ = torch.linalg.eigh(torch.eye(2, device=fk_dev))
        _require(any("eigh" in t for t in fk_traps))
        fk_traps.clear()

        fk_ev = torch.arange(1, 1 + k_fk, device=fk_dev, dtype=torch.int64)
        for fk_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            fk_src = usp73.MiniHybridGatedDeltaSourceV73(
                vocab_size=v_fk, hidden_size=20, num_layers=2, device=fk_dev, dtype=fk_dt
            )
            fk_tgt = usp73.MiniDenseAttentionTargetV73(
                vocab_size=v_fk, hidden_size=16, num_layers=2, device=fk_dev, dtype=fk_dt
            )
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
                _ = evaluate_full_vocab_ppl_v73(
                    fk_tgt, [fk_seq], adapter=fk_ad, vocab_chunk_size=128, context_chunk_size=8
                )
                _ = greedy_decode_chunked_v73(
                    fk_tgt,
                    fk_seq[:, :4],
                    max_new_tokens=3,
                    adapter=fk_ad,
                    eos_token_id=1,
                    return_details=True,
                    vocab_chunk_size=128,
                )
                fk_s1 = graft_multilayer_ffn_protected_v73(
                    fk_src, fk_tgt,
                    source_fit_prompts=fk_prompts, target_fit_prompts=fk_prompts, n_skill_fit=2,
                    target_val_prompts=fk_prompts, source_val_event_logits=fk_z_val, n_skill_val=2,
                    target_val_base_ppl_batches=[fk_seq],
                    source_event_ids=fk_ev, target_event_ids=fk_ev,
                    cfg=fk_cfg_s1, sync_report=False,
                )
                _require(fk_s1["layer_summary"].device.type == "cuda")
                fk_raw = fit_large_k_shared_code_adapter_v73(
                    fk_xa, fk_xb, fk_z, fk_z, 6, fk_xb, fk_z, fk_z, 6, fk_xb, fk_z, fk_z, 6, fk_ev, v_fk, fk_cfg_s1
                )
                _require(fk_raw["device_summary"].device.type == "cuda")
    _require(len(fk_traps) == 0, f"#666/#786 FakeCUDA purity traps: {fk_traps}")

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
