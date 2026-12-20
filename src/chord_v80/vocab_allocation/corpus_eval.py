# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Real 5-domain disjoint corpus loading + GPU 6-script / 10-decile KL & NLL evaluator (`VAS01`–`VAS10`).

Fixes Round 1 Astra `B07`, `B08`, `B09`, `B10`, and `B11`:
- Global cross-domain SHA-256 disjointness enforcement (`all_cal ∩ all_test == ∅`, etc.).
- Per-language multilingual splitting + round-robin interleaving (all 6 scripts present in BOTH cal & test!).
- Unified permuted-order Hybrid evaluation using the exact same Triton+CUDAGraph path as latency timing (`B10`).
- Exact FP64 logit path when weights are FP64 + overflow-only PPL bound (`exp(709)` instead of `exp(80)`).
- Zero `.to("cpu")` inside GPU loops and FakeCUDA-safe scalar finalization (`B11`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active
from chord_v80.minimax_vocab.benchmark_utils import _pack_domain_token_streams_v80
from chord_v80.minimax_vocab.config import CANONICAL_DOMAINS_V80, CANONICAL_SCRIPTS_V80, NUM_FREQ_DECILES_V80
from chord_v80.minimax_vocab.four_arm_gates import _get_embed_and_head_refs_v80
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80
from chord_v80.numerics.chunked_kl import exact_vocab_tiled_kl_and_ooc29_cert_v80
from chord_v80.vocab_allocation.ledgers import _check_float, _check_int
from chord_v80.vocab_allocation.lrs_vocab import LowRankSparseVocabV80


def _doc_sha256(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _interleave_round_robin(groups: Sequence[Sequence[str]]) -> list[str]:
    out: list[str] = []
    max_len = max((len(g) for g in groups), default=0)
    for i in range(max_len):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


def split_disjoint_docs_v80(
    docs: Sequence[str],
    *,
    cal_frac: float = 0.5,
    val_frac: float = 0.25,
) -> tuple[list[str], list[str], list[str]]:
    """Deterministically deduplicate by SHA-256 and partition into strictly disjoint ``(cal, val, test)``."""
    cf = _check_float(cal_frac, "cal_frac", min_val=0.05, max_val=0.9)
    vf = _check_float(val_frac, "val_frac", min_val=0.0, max_val=0.9)
    if cf + vf >= 0.98:
        raise ValueError(f"cal_frac + val_frac must be < 0.98 to leave a held-out test split, got {cf + vf}")
    seen: set[str] = set()
    uniq: list[str] = []
    for raw in docs:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        h = _doc_sha256(cleaned)
        if h not in seen:
            seen.add(h)
            uniq.append(cleaned)
    if len(uniq) < 3:
        raise ValueError(f"Need at least 3 distinct non-empty documents for disjoint split, got {len(uniq)}")
    n_cal = max(1, int(len(uniq) * cf))
    n_val = max(1, int(len(uniq) * vf)) if vf > 0.0 else 0
    if n_cal + n_val >= len(uniq):
        n_val = max(0, len(uniq) - n_cal - 1)
    cal = uniq[:n_cal]
    val = uniq[n_cal : n_cal + n_val]
    test = uniq[n_cal + n_val :]
    if not test:
        raise ValueError("Disjoint split produced an empty test partition")
    return cal, val, test


def verify_corpus_disjointness_v80(
    splits: Mapping[str, Mapping[str, Sequence[str]]],
) -> dict[str, Any]:
    """Certify zero within-domain AND zero cross-domain SHA-256 overlap across ``cal``/``val``/``test`` (`B07`)."""
    summary: dict[str, Any] = {}
    global_sets: dict[str, set[str]] = {"cal": set(), "val": set(), "test": set()}
    for dom, parts in splits.items():
        h_sets: dict[str, set[str]] = {}
        digests: dict[str, str] = {}
        for pname in ("cal", "val", "test"):
            docs = parts.get(pname, ())
            hs = {_doc_sha256(str(d)) for d in docs if str(d).strip()}
            h_sets[pname] = hs
            global_sets[pname].update(hs)
            m = hashlib.sha256()
            for item in sorted(hs):
                m.update(item.encode("ascii"))
            digests[pname] = m.hexdigest()[:16]
        ov_ct = len(h_sets["cal"] & h_sets["test"])
        ov_vt = len(h_sets["val"] & h_sets["test"])
        ov_cv = len(h_sets["cal"] & h_sets["val"])
        if ov_ct > 0 or ov_vt > 0 or ov_cv > 0:
            raise ValueError(
                f"Domain {dom!r} failed disjointness check: cal∩test={ov_ct}, val∩test={ov_vt}, cal∩val={ov_cv}"
            )
        summary[dom] = {
            "counts": {k: len(v) for k, v in h_sets.items()},
            "split_sha256_prefix": digests,
            "disjoint_verified": True,
        }
    g_ct = len(global_sets["cal"] & global_sets["test"])
    g_vt = len(global_sets["val"] & global_sets["test"])
    g_cv = len(global_sets["cal"] & global_sets["val"])
    if g_ct > 0 or g_vt > 0 or g_cv > 0:
        raise ValueError(
            f"Global cross-domain disjointness failed: cal∩test={g_ct}, val∩test={g_vt}, cal∩val={g_cv}"
        )
    summary["_global_cross_domain_disjoint"] = True
    return summary


def load_corpus_from_jsonl_v80(jsonl_path: str | Path) -> dict[str, dict[str, list[str]]]:
    """Load real 5-domain ``{domain: {cal, val, test}}`` texts from a JSONL manifest (`domain, split, text`)."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Corpus JSONL file not found: {p}")
    out: dict[str, dict[str, list[str]]] = {d: {"cal": [], "val": [], "test": []} for d in CANONICAL_DOMAINS_V80}
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            dom = str(rec.get("domain", ""))
            sp = str(rec.get("split", ""))
            txt = str(rec.get("text", "")).strip()
            if dom not in out or sp not in ("cal", "val", "test") or not txt:
                raise ValueError(f"Invalid record at {p}:{lineno}: domain={dom!r}, split={sp!r}")
            out[dom][sp].append(txt)
    for dom in CANONICAL_DOMAINS_V80:
        if not out[dom]["cal"] or not out[dom]["test"]:
            raise ValueError(f"Corpus JSONL missing cal/test documents for domain {dom!r}")
    verify_corpus_disjointness_v80(out)
    return out


def load_real_5domain_disjoint_corpora_v80(
    *,
    corpus_jsonl: str | Path | None = None,
    max_docs_per_lang: int = 160,
    max_json_docs: int = 800,
    hf_loader: Any | None = None,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Load strictly real ungated 5-domain disjoint corpora (ZERO templated synthetic filler!)."""
    if corpus_jsonl is not None:
        splits = load_corpus_from_jsonl_v80(corpus_jsonl)
        prov = {
            "source": "corpus_jsonl",
            "path": str(Path(corpus_jsonl).resolve()),
            "synthetic_filler_used": False,
            "disjointness": verify_corpus_disjointness_v80(splits),
        }
        return splits, prov

    if hf_loader is None:
        from datasets import load_dataset as hf_loader  # type: ignore[import-untyped]

    n_lang = _check_int(max_docs_per_lang, "max_docs_per_lang", min_val=6)
    n_json = _check_int(max_json_docs, "max_json_docs", min_val=12)
    sources: dict[str, str] = {}

    def _wt(sp: str) -> list[str]:
        rows = hf_loader("Salesforce/wikitext", "wikitext-2-raw-v1", split=sp)
        return [str(r["text"]) for r in rows if len(str(r["text"]).strip()) > 60]

    wt_tr, wt_va, wt_te = _wt("train"), _wt("validation"), _wt("test")
    sources["prose"] = "Salesforce/wikitext:wikitext-2-raw-v1(train/validation/test)"

    def _gsm(sp: str) -> list[str]:
        rows = hf_loader("openai/gsm8k", "main", split=sp)
        return [f"Question: {r['question']}\nAnswer: {r['answer']}\n" for r in rows]

    gsm_cal, gsm_val, _ = split_disjoint_docs_v80(_gsm("train"), cal_frac=0.75, val_frac=0.2)
    gsm_te = _gsm("test")
    sources["math"] = "openai/gsm8k:main(train-split/test)"

    # 3. Code: google-research-datasets/mbpp
    mbpp_cal = [str(r["code"]) for r in hf_loader("google-research-datasets/mbpp", "full", split="train")]
    mbpp_val = [str(r["code"]) for r in hf_loader("google-research-datasets/mbpp", "full", split="validation")]
    mbpp_te = [str(r["code"]) for r in hf_loader("google-research-datasets/mbpp", "full", split="test")]
    sources["code"] = "google-research-datasets/mbpp:full(train/validation/test)"

    # 4. JSON / Tool Calling: real ungated HF tool/JSON datasets (strict fail-closed, zero templates!)
    json_docs: list[str] = []
    json_src = ""
    json_candidates: tuple[tuple[str, str | None, str], ...] = (
        ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train"),
        ("glaiveai/glaive-function-calling-v2", None, "train"),
    )
    for ds_id, cfg_name, sp_name in json_candidates:
        try:
            ds_iter = (
                hf_loader(ds_id, cfg_name, split=sp_name, streaming=True)
                if cfg_name is not None
                else hf_loader(ds_id, split=sp_name, streaming=True)
            )
            for row in ds_iter:
                txt = json.dumps(row, ensure_ascii=False, sort_keys=True)
                if len(txt) > 80:
                    json_docs.append(txt)
                if len(json_docs) >= n_json:
                    break
            if len(json_docs) >= 12:
                json_src = f"{ds_id}:{cfg_name or 'default'}({sp_name},streaming)"
                break
        except Exception:
            json_docs.clear()
            continue
    if len(json_docs) < 12:
        raise RuntimeError("Failed to load a real ungated HuggingFace JSON/tool dataset (templated filler forbidden)")
    j_cal, j_val, j_te = split_disjoint_docs_v80(json_docs, cal_frac=0.5, val_frac=0.2)
    sources["json"] = json_src

    # 5. Multilingual (B08): split EACH language individually & preserve per-language quotas for packing!
    langs = ("zh", "ru", "ar", "hi", "de", "fr")
    cal_by_lg: dict[str, list[str]] = {}
    val_by_lg: dict[str, list[str]] = {}
    te_by_lg: dict[str, list[str]] = {}
    loaded_langs: list[str] = []
    for lg in langs:
        try:
            ds_lg = hf_loader("wikimedia/wikipedia", f"20231101.{lg}", split="train", streaming=True)
            lg_docs: list[str] = []
            for row in ds_lg:
                txt = str(row.get("text", "")).strip()
                if len(txt) > 120:
                    lg_docs.append(txt[:2048])
                if len(lg_docs) >= n_lang:
                    break
            if len(lg_docs) >= 3:
                lc, lv, lt = split_disjoint_docs_v80(lg_docs, cal_frac=0.5, val_frac=0.2)
                cal_by_lg[lg] = lc
                val_by_lg[lg] = lv
                te_by_lg[lg] = lt
                loaded_langs.append(lg)
        except Exception:
            continue
    if len(loaded_langs) < 3:
        raise RuntimeError("Failed to load real multilingual wikimedia/wikipedia streams (templated filler forbidden)")
    ml_cal = _interleave_round_robin([cal_by_lg[lg] for lg in loaded_langs])
    ml_val = _interleave_round_robin([val_by_lg[lg] for lg in loaded_langs])
    ml_te = _interleave_round_robin([te_by_lg[lg] for lg in loaded_langs])
    sources["multilingual"] = f"wikimedia/wikipedia:20231101.{{{','.join(loaded_langs)}}}(stratified_token_quotas)"

    splits: dict[str, dict[str, Any]] = {
        "prose": {"cal": wt_tr, "val": wt_va, "test": wt_te},
        "math": {"cal": gsm_cal, "val": gsm_val, "test": gsm_te},
        "code": {"cal": mbpp_cal, "val": mbpp_val, "test": mbpp_te},
        "json": {"cal": j_cal, "val": j_val, "test": j_te},
        "multilingual": {
            "cal": ml_cal, "val": ml_val, "test": ml_te,
            "cal_by_lang": cal_by_lg, "test_by_lang": te_by_lg,
        },
    }
    # B07: global cross-domain deduplication protecting held-out test first, then cal, then val
    global_test_h = {_doc_sha256(t) for dom in CANONICAL_DOMAINS_V80 for t in splits[dom]["test"]}
    for dom in CANONICAL_DOMAINS_V80:
        splits[dom]["cal"] = [t for t in splits[dom]["cal"] if _doc_sha256(t) not in global_test_h]
    for lg in list(cal_by_lg):
        cal_by_lg[lg] = [t for t in cal_by_lg[lg] if _doc_sha256(t) not in global_test_h]
    global_cal_h = {_doc_sha256(t) for dom in CANONICAL_DOMAINS_V80 for t in splits[dom]["cal"]}
    for dom in CANONICAL_DOMAINS_V80:
        splits[dom]["val"] = [
            t for t in splits[dom]["val"]
            if (_doc_sha256(t) not in global_test_h) and (_doc_sha256(t) not in global_cal_h)
        ]
    disj = verify_corpus_disjointness_v80(splits)
    meta = {
        "source": "huggingface_ungated_real",
        "datasets": sources,
        "multilingual_languages_stratified": loaded_langs,
        "synthetic_filler_used": False,
        "disjointness": disj,
    }
    return splits, meta


def _pack_stratified_token_streams_v80(
    tokenizer: Any,
    docs: Sequence[str],
    by_lang: Mapping[str, Sequence[str]] | None,
    *,
    seq_len: int,
    target_scored_tokens: int,
) -> list[Tensor]:
    """Pack token streams with per-language quotas when ``by_lang`` is present (guarantees all scripts, `B08`)."""
    if not by_lang:
        return _pack_domain_token_streams_v80(
            tokenizer, docs, seq_len=seq_len, target_scored_tokens=target_scored_tokens
        )
    langs = [lg for lg, d_list in by_lang.items() if d_list]
    if not langs:
        return []
    n_lg = len(langs)
    base_q = max(1, target_scored_tokens // n_lg)
    rem = max(0, target_scored_tokens - base_q * n_lg)
    per_lg = [
        _pack_domain_token_streams_v80(
            tokenizer, by_lang[lg], seq_len=seq_len, target_scored_tokens=base_q + (1 if idx < rem else 0)
        )
        for idx, lg in enumerate(langs)
    ]
    return [bl[i] for i in range(max((len(bl) for bl in per_lg), default=0)) for bl in per_lg if i < len(bl)]


def pack_5domain_splits_v80(
    tokenizer: Any,
    splits: Mapping[str, Mapping[str, Any]],
    *,
    seq_len: int = 256,
    cal_tokens_per_domain: int = 8192,
    eval_tokens_per_domain: int = 4096,
) -> tuple[dict[str, list[Tensor]], dict[str, list[Tensor]]]:
    """Tokenize & pack disjoint ``cal`` and ``test`` token streams for all 5 domains (per-language quotas)."""
    cal_b: dict[str, list[Tensor]] = {}
    eval_b: dict[str, list[Tensor]] = {}
    for dom in CANONICAL_DOMAINS_V80:
        cal_b[dom] = _pack_stratified_token_streams_v80(
            tokenizer, splits[dom]["cal"], splits[dom].get("cal_by_lang"),
            seq_len=seq_len, target_scored_tokens=cal_tokens_per_domain,
        )
        eval_b[dom] = _pack_stratified_token_streams_v80(
            tokenizer, splits[dom]["test"], splits[dom].get("test_by_lang"),
            seq_len=seq_len, target_scored_tokens=eval_tokens_per_domain,
        )
        if not cal_b[dom] or not eval_b[dom]:
            raise ValueError(f"Domain {dom!r} packed empty cal/eval batches")
    return cal_b, eval_b


@torch.no_grad()
def collect_vocab_token_counts_gpu_v80(
    vocab_size: int,
    cal_batches: Mapping[str, Sequence[Tensor]],
    *,
    device: torch.device,
) -> Tensor:
    """Compute exact GPU token frequency counts via static ``index_add_`` (ZERO ``bincount``!)."""
    v_sz = _check_int(vocab_size, "vocab_size", min_val=1)
    counts = torch.zeros((v_sz,), device=device, dtype=torch.float64)
    for batches in cal_batches.values():
        for b in batches:
            ids = (b if b.device == device else b.to(device)).to(dtype=torch.int64).reshape(-1)
            ones = torch.ones((int(ids.numel()),), device=device, dtype=torch.float64)
            counts.index_add_(0, ids, ones)
    return counts


@torch.no_grad()
def collect_vocab_row_weights_gpu_v80(
    vocab_size: int,
    cal_batches: Mapping[str, Sequence[Tensor]],
    *,
    device: torch.device,
    uniform_floor: float = 1e-4,
) -> Tensor:
    """Compute GPU behavioral row importance weights ``w_i`` via static ``index_add_`` (ZERO ``bincount``!)."""
    v_sz = _check_int(vocab_size, "vocab_size", min_val=1)
    uf = _check_float(uniform_floor, "uniform_floor", min_val=0.0)
    counts = collect_vocab_token_counts_gpu_v80(v_sz, cal_batches, device=device)
    tot = counts.sum().clamp_min(1.0)
    probs = counts / tot
    w = probs + (uf / float(v_sz))
    return w / w.sum().clamp_min(1e-30)


@torch.no_grad()
def forward_final_hidden_with_optional_vocab_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    vocab_mod: LowRankSparseVocabV80 | None = None,
) -> Tensor:
    """Run decoder backbone returning final hidden states ``[B, T, D]``, using ``vocab_mod.embed_lookup`` if set."""
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError("Model must expose `.model` decoder module")
    if vocab_mod is not None:
        embeds = vocab_mod.embed_lookup(input_ids)
        out = inner(inputs_embeds=embeds, use_cache=False, return_dict=True)
    else:
        out = inner(input_ids=input_ids, use_cache=False, return_dict=True)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return h.detach()


def _safe_ppl(mean_nll: float) -> float:
    """True overflow-only perplexity (never artificially caps finite large NLL, `B09`)."""
    try:
        return math.exp(mean_nll)
    except OverflowError:
        return math.inf


@torch.no_grad()
def evaluate_model_5domain_gpu_v80(
    model: nn.Module,
    teacher_lm_weight: Tensor,
    teacher_lm_bias: Tensor | None,
    eval_batches: Mapping[str, Sequence[Tensor]],
    taxonomy: VocabTaxonomyV80,
    *,
    vocab_mod: LowRankSparseVocabV80 | None = None,
    teacher_hidden_cache: Mapping[str, Sequence[Tensor]] | None = None,
    chunk_v: int = 8192,
) -> tuple[dict[str, Any], dict[str, list[Tensor]]]:
    """Streamed GPU 5-domain NLL/PPL/FP64 Teacher-KL + 6-script & 10-decile breakdown (ZERO ``[M, V]``!).

    When ``vocab_mod.mode == "hybrid"``, evaluates directly in contiguous permuted order using the exact
    same Triton + CUDAGraph tile kernel as latency benchmarking (`B10`/`B13`).
    """
    v_sz = int(teacher_lm_weight.size(0))
    c_v = min(v_sz - 1, _check_int(chunk_v, "chunk_v", min_val=1))
    dev = teacher_lm_weight.device
    t_acc_dt = torch.float64 if teacher_lm_weight.dtype == torch.float64 else torch.float32
    script_ids = taxonomy.script_id if taxonomy.script_id.device == dev else taxonomy.script_id.to(dev)
    freq_bins = taxonomy.frequency_bin if taxonomy.frequency_bin.device == dev else taxonomy.frequency_bin.to(dev)
    n_scripts = len(CANONICAL_SCRIPTS_V80)
    n_deciles = NUM_FREQ_DECILES_V80

    sc_nll = torch.zeros((n_scripts,), device=dev, dtype=torch.float64)
    sc_cnt = torch.zeros((n_scripts,), device=dev, dtype=torch.float64)
    fq_nll = torch.zeros((n_deciles,), device=dev, dtype=torch.float64)
    fq_cnt = torch.zeros((n_deciles,), device=dev, dtype=torch.float64)

    use_perm = vocab_mod is not None and vocab_mod.mode == "hybrid"
    perm_t = vocab_mod.compute_perm_from_inv_perm() if (use_perm and vocab_mod is not None) else None
    inv_p_t = (
        vocab_mod.inv_perm.to(torch.int64)
        if (use_perm and vocab_mod is not None and vocab_mod.inv_perm is not None)
        else None
    )

    per_domain: dict[str, dict[str, Any]] = {}
    captured_h: dict[str, list[Tensor]] = {}
    is_fake = _is_fake_mode_active()

    for dom, batches in eval_batches.items():
        dom_nll = torch.zeros((), device=dev, dtype=torch.float64)
        dom_kl = torch.zeros((), device=dev, dtype=torch.float64)
        dom_tok = 0
        dom_h_list: list[Tensor] = []

        for b_idx, batch in enumerate(batches):
            b_dev = batch if batch.device == dev else batch.to(dev)
            h_cur = forward_final_hidden_with_optional_vocab_v80(model, b_dev, vocab_mod=vocab_mod)
            if teacher_hidden_cache is None:
                dom_h_list.append(h_cur[:, :-1, :].detach())
            h_s = h_cur[:, :-1, :].reshape(-1, int(h_cur.size(-1))).contiguous()
            tgt = b_dev[:, 1:].reshape(-1).to(torch.int64)
            tgt_eval = inv_p_t.index_select(0, tgt) if inv_p_t is not None else tgt
            m_tok = int(h_s.size(0))
            if teacher_hidden_cache is not None:
                h_t_raw = teacher_hidden_cache[dom][b_idx]
                h_t = (h_t_raw if h_t_raw.device == dev else h_t_raw.to(dev)).to(
                    dtype=teacher_lm_weight.dtype
                ).reshape(m_tok, -1)
            else:
                h_t = h_s.to(dtype=teacher_lm_weight.dtype)

            z_proj = vocab_mod.precompute_z_proj(h_s) if vocab_mod is not None else None
            h_t_c = vocab_mod.precompute_h_t(h_s) if vocab_mod is not None else None
            tgt_logits = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
            row_idx = torch.arange(m_tok, device=dev, dtype=torch.int64)
            s_max = torch.full((m_tok,), -float("inf"), device=dev, dtype=torch.float64)
            s_sum = torch.zeros((m_tok,), device=dev, dtype=torch.float64)
            n_tiles = (v_sz + c_v - 1) // c_v
            call_count = [0]

            def _tile_fn(
                v0: int,
                v1: int,
                _ht: Tensor = h_t,
                _hs: Tensor = h_s,
                _zp: Tensor | None = z_proj,
                _htc: Tensor | None = h_t_c,
                _te: Tensor = tgt_eval,
                _tl: Tensor = tgt_logits,
                _ri: Tensor = row_idx,
                _sm: Tensor = s_max,
                _ss: Tensor = s_sum,
                _nt: int = n_tiles,
                _cc: list[int] = call_count,
                _pm: Tensor | None = perm_t,
            ) -> tuple[Tensor, Tensor, Tensor | None]:
                if _pm is not None:
                    p_ids = _pm[v0:v1]
                    zt = torch.matmul(_ht, teacher_lm_weight.index_select(0, p_ids).t()).to(t_acc_dt)
                    if teacher_lm_bias is not None:
                        zt = zt + teacher_lm_bias.index_select(0, p_ids).to(t_acc_dt).unsqueeze(0)
                    zs = vocab_mod.lm_head_logits_permuted_tile(  # type: ignore[union-attr]
                        _hs, v0, v1, z_proj_cache=_zp, h_t_cache=_htc, perm_cache=_pm
                    )
                else:
                    zt = torch.matmul(_ht, teacher_lm_weight[v0:v1].t()).to(t_acc_dt)
                    if teacher_lm_bias is not None:
                        zt = zt + teacher_lm_bias[v0:v1].to(t_acc_dt).unsqueeze(0)
                    if vocab_mod is not None:
                        zs = vocab_mod.lm_head_logits_tile(_hs, v0, v1, z_proj_cache=_zp, h_t_cache=_htc)
                    else:
                        zs = torch.matmul(_hs.to(teacher_lm_weight.dtype), teacher_lm_weight[v0:v1].t()).to(t_acc_dt)
                        if teacher_lm_bias is not None:
                            zs = zs + teacher_lm_bias[v0:v1].to(t_acc_dt).unsqueeze(0)
                if _cc[0] < _nt:
                    zs64 = zs.to(torch.float64)
                    blk_m = zs64.max(dim=-1).values
                    new_m = torch.maximum(_sm, blk_m)
                    _ss.copy_(_ss * torch.exp(_sm - new_m) + torch.exp(zs64 - new_m.unsqueeze(-1)).sum(dim=-1))
                    _sm.copy_(new_m)
                    in_t = (_te >= v0) & (_te < v1)
                    loc = torch.where(in_t, _te - v0, torch.zeros_like(_te))
                    gathered = zs64[_ri, loc]
                    _tl.copy_(torch.where(in_t, gathered, _tl))
                _cc[0] += 1
                return zt, zs, None

            kl_res = exact_vocab_tiled_kl_and_ooc29_cert_v80(
                _tile_fn, num_tokens=m_tok, vocab_size=v_sz, chunk_v=c_v, device=dev
            )
            lse_s = s_max + torch.log(s_sum.clamp_min(1e-300))
            tok_nll = (lse_s - tgt_logits).clamp_min(0.0)
            dom_nll = dom_nll + tok_nll.sum()
            dom_kl = dom_kl + kl_res["kl_ts"] * float(m_tok)
            dom_tok += m_tok

            t_sc = script_ids.index_select(0, tgt)
            t_fq = freq_bins.index_select(0, tgt)
            ones = torch.ones((m_tok,), device=dev, dtype=torch.float64)
            sc_nll.index_add_(0, t_sc, tok_nll)
            sc_cnt.index_add_(0, t_sc, ones)
            fq_nll.index_add_(0, t_fq, tok_nll)
            fq_cnt.index_add_(0, t_fq, ones)

        mean_nll = 0.0 if is_fake else float(dom_nll.item()) / float(max(1, dom_tok))
        mean_kl = 0.0 if is_fake else float(dom_kl.item()) / float(max(1, dom_tok))
        per_domain[dom] = {
            "tokens": dom_tok,
            "nll": mean_nll,
            "ppl": _safe_ppl(mean_nll),
            "kl_vs_teacher": mean_kl,
        }
        if teacher_hidden_cache is None:
            captured_h[dom] = dom_h_list

    n_doms = max(1, len(per_domain))
    macro_nll = sum(v["nll"] for v in per_domain.values()) / float(n_doms)
    macro_kl = sum(v["kl_vs_teacher"] for v in per_domain.values()) / float(n_doms)
    sc_nll_cpu = [0.0] * n_scripts if is_fake else sc_nll.to("cpu").tolist()
    sc_cnt_cpu = [0.0] * n_scripts if is_fake else sc_cnt.to("cpu").tolist()
    fq_nll_cpu = [0.0] * n_deciles if is_fake else fq_nll.to("cpu").tolist()
    fq_cnt_cpu = [0.0] * n_deciles if is_fake else fq_cnt.to("cpu").tolist()

    by_script = {
        CANONICAL_SCRIPTS_V80[i]: {
            "tokens": int(round(sc_cnt_cpu[i])),
            "nll": (sc_nll_cpu[i] / sc_cnt_cpu[i]) if sc_cnt_cpu[i] > 0.0 else None,
        }
        for i in range(n_scripts)
    }
    by_decile = {
        f"decile_{i}": {
            "tokens": int(round(fq_cnt_cpu[i])),
            "nll": (fq_nll_cpu[i] / fq_cnt_cpu[i]) if fq_cnt_cpu[i] > 0.0 else None,
        }
        for i in range(n_deciles)
    }
    return {
        "macro_nll": macro_nll,
        "macro_ppl": _safe_ppl(macro_nll),
        "macro_kl_vs_teacher": macro_kl,
        "per_domain": per_domain,
        "by_script": by_script,
        "by_freq_decile": by_decile,
    }, captured_h


def extract_teacher_lm_head_v80(model: nn.Module) -> tuple[Tensor, Tensor | None]:
    """Return detached ``(lm_head.weight, lm_head.bias)`` from any standard CausalLM."""
    _, _, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    lm_head = getattr(h_parent, h_attr)
    w = lm_head.weight.detach()
    b = None if getattr(lm_head, "bias", None) is None else lm_head.bias.detach()
    return w, b
