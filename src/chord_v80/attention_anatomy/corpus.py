# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Real 4-domain disjoint corpus loader (separated 2-hop + non-overlapping decoys) & synthetic GQA fixture (`#1396`)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from chord_v80.attention_anatomy.bridge_error import (
    compute_counterfactual_4way_output_gpu_v80,
    compute_tiled_attention_tv_shift_gpu_v80,
)
from chord_v80.attention_anatomy.operator_decomp import apply_rotary_half_v80, build_rope_cos_sin_v80
from chord_v80.attention_anatomy.triton_anatomy_kernels import attn_anatomy_4way_tiled_v80
from chord_v80.reasoning_anatomy.live_loader import resolve_immutable_model_revision_v80

ATTENTION_ANATOMY_SCHEMA_V80 = "chord.v8_0.attention_anatomy.v1"
CANONICAL_ANATOMY_DOMAINS_V80 = ("prose", "code", "math", "multi_decoy_retrieval")
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _resolve_hf_hub_commit_sha_v80(model_id: str) -> str:
    """Resolve immutable 40-hex HF commit SHA via `huggingface_hub` snapshot/API when `_commit_hash` is absent."""
    try:
        from huggingface_hub import HfApi, snapshot_download  # type: ignore[import-not-found]
    except Exception:
        return ""
    try:
        snap = Path(snapshot_download(model_id, local_files_only=True))
        if _HEX40_RE.match(snap.name):
            return snap.name.lower()
    except Exception:
        pass
    try:
        sha = str(getattr(HfApi().model_info(model_id), "sha", "") or "").strip()
        if _HEX40_RE.match(sha):
            return sha.lower()
    except Exception:
        pass
    return ""


def _resolve_preload_immutable_revision_v80(model_id: str, requested_rev: str | None) -> tuple[str, str | None]:
    """Resolve & strictly pin immutable 40-hex commit SHA BEFORE calling `from_pretrained` (`B13` / `#1456`).

    Returns `(resolved_revision_for_provenance, revision_arg_for_from_pretrained)`.
    Rejects explicit mutable revisions (e.g. `"main"`) AND fails closed if remote Hub SHA lookup fails!
    """
    if Path(model_id).is_dir():
        return resolve_immutable_model_revision_v80(model_id, {}), None
    if requested_rev is not None:
        req = str(requested_rev).strip()
        if not _HEX40_RE.match(req):
            raise RuntimeError(
                f"Mutable or non-40-hex HF revision {requested_rev!r} for {model_id!r} rejected BEFORE loading (`B13`)"
            )
        return req.lower(), req.lower()
    hub_sha = _resolve_hf_hub_commit_sha_v80(model_id)
    if _HEX40_RE.match(hub_sha):
        return hub_sha, hub_sha
    raise RuntimeError(
        f"Unable to resolve immutable 40-hex HF commit SHA for {model_id!r} BEFORE loading (`B13`)"
    )


def _resolve_strict_immutable_revision_v80(model_id: str, model: nn.Module, requested_rev: str | None) -> str:
    """Resolve immutable 40-hex commit SHA or local-dir hash; strictly rejects explicit mutable `'main'` (`B13`)."""
    cfg_hash = str(getattr(getattr(model, "config", None), "_commit_hash", None) or "").strip()
    if Path(model_id).is_dir():
        return resolve_immutable_model_revision_v80(model_id, {"hf_commit_hash": cfg_hash})
    if requested_rev is not None:
        req = str(requested_rev).strip()
        if not _HEX40_RE.match(req):
            raise RuntimeError(
                f"Mutable or missing HF revision for {model_id!r} (requested={requested_rev!r}); "
                "40-char immutable commit SHA required (`B13`)"
            )
        return req.lower()
    if _HEX40_RE.match(cfg_hash):
        return cfg_hash.lower()
    hub_sha = _resolve_hf_hub_commit_sha_v80(model_id)
    if _HEX40_RE.match(hub_sha):
        return hub_sha
    raise RuntimeError(
        f"Mutable or missing HF revision for {model_id!r} (requested={requested_rev!r}, "
        f"_commit_hash={cfg_hash!r}); 40-char immutable commit SHA required (`B13`)"
    )


def _mandatory_min_tokens_per_domain_v80(model: nn.Module, batch_size: int, seq_len: int) -> int:
    """Enforce Observatory Spec §2.2 aggregate token floor (`16,384` for >=5B, `32,768` for >=200M, `B12`)."""
    n_p = sum(int(p.numel()) for p in model.parameters())
    return 16_384 if n_p >= 5_000_000_000 else (32_768 if n_p >= 200_000_000 else int(batch_size) * int(seq_len))


class _MiniGqaAttnV80(nn.Module):
    """Minimal dense GQA attention block with standard half-split RoPE for synthetic self-tests."""

    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b_sz, t_len, _ = x.shape
        q = self.q_proj(x).reshape(b_sz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(b_sz, t_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = build_rope_cos_sin_v80(
            t_len, self.head_dim, device=x.device, dtype=q.dtype, rope_theta=self.rope_theta
        )
        q, k = apply_rotary_half_v80(q, cos, sin), apply_rotary_half_v80(k, cos, sin)
        g_rep = self.num_heads // self.num_key_value_heads
        k_e = k.repeat_interleave(g_rep, dim=1) if g_rep > 1 else k
        v_e = v.repeat_interleave(g_rep, dim=1) if g_rep > 1 else v
        out = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b_sz, t_len, self.num_heads * self.head_dim))


class _MiniDecoderLayerV80(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, inter: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = _MiniGqaAttnV80(d_model, num_heads, num_kv_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, inter, bias=False)
        self.fc2 = nn.Linear(inter, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.norm1(x))
        return x + self.fc2(F.silu(self.fc1(self.norm2(x))))


class MiniDenseGqaModelV80(nn.Module):
    """Tiny synthetic dense GQA causal LM strictly for `synthetic_verification_only` tests."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        num_heads: int = 2,
        num_kv_heads: int = 1,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.config = type(
            "MiniCfg",
            (),
            {
                "num_attention_heads": num_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": d_model // num_heads,
                "rope_theta": 10000.0,
            },
        )()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList(
            [_MiniDecoderLayerV80(d_model, num_heads, num_kv_heads, d_model * 2) for _ in range(n_layers)]
        )
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def _inner_fwd(input_ids: Tensor, use_cache: bool = False) -> tuple[Tensor]:
            _ = use_cache
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return (self.model.norm(h),)

        self.model.forward = _inner_fwd  # type: ignore[method-assign]

    def forward(self, input_ids: Tensor, use_cache: bool = False, output_hidden_states: bool = False) -> Any:
        h = self.model(input_ids=input_ids, use_cache=use_cache)[0]
        logits = self.lm_head(h)
        return type("MiniOut", (), {"logits": logits, "hidden_states": (h,) if output_hidden_states else None})()


def verify_global_16gram_disjointness_v80(domain_ids: Mapping[str, Tensor], *, ngram: int = 16) -> dict[str, Any]:
    """Fail closed if ANY `ngram`-gram overlaps across domains; row-delimited SHA-256 split hashing (`B13`)."""
    if isinstance(ngram, bool) or not isinstance(ngram, int) or ngram < 1:
        raise ValueError(f"ngram must be a positive int, got {ngram!r}")
    seen: dict[bytes, str] = {}
    split_hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    for dom in sorted(domain_ids.keys()):
        ids_t = domain_ids[dom]
        arr = ids_t.detach().to("cpu", dtype=torch.int64).tolist()
        if ids_t.ndim == 1:
            arr = [arr]
        h_dom = hashlib.sha256()
        h_dom.update(f"ROWS:{len(arr)}\n".encode())
        n_ng = 0
        for row in arr:
            h_dom.update((f"LEN:{len(row)}:" + ",".join(str(x) for x in row) + "\n").encode("utf-8"))
            for i in range(0, max(0, len(row) - ngram + 1)):
                dg = hashlib.sha256(",".join(str(x) for x in row[i : i + ngram]).encode("utf-8")).digest()
                prev = seen.get(dg)
                if prev is not None and prev != dom:
                    raise ValueError(f"Cross-domain {ngram}-gram overlap detected between {prev!r} and {dom!r}")
                seen[dg] = dom
                n_ng += 1
        split_hashes[dom] = h_dom.hexdigest()
        counts[dom] = n_ng
    return {"disjoint_ok": True, "ngram": ngram, "split_hashes": split_hashes, "ngram_counts": counts}


def _pack_texts_to_batch_v80(
    tokenizer: Any, texts: Sequence[str], *, seq_len: int, batch_size: int, device: torch.device
) -> Tensor:
    """Tokenize real texts into `[batch_size, seq_len]` token IDs on `device` (strictly non-empty)."""
    buf: list[int] = []
    need = int(batch_size) * int(seq_len)
    for txt in texts:
        if not txt or not txt.strip():
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        buf.extend(int(i) for i in ids)
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise ValueError(f"Insufficient real corpus tokens: got {len(buf)}, need {need}")
    return torch.tensor(buf[:need], dtype=torch.int64, device=device).reshape(batch_size, seq_len)


def _assert_non_overlapping_spans_v80(spans: Sequence[tuple[int, int]], seq_len: int) -> None:
    ordered = sorted(spans, key=lambda ab: ab[0])
    for idx, (s, e) in enumerate(ordered):
        if s < 0 or e <= s or e > seq_len:
            raise ValueError(f"Out-of-bounds span ({s}, {e}) for seq_len={seq_len}")
        if idx > 0 and s < ordered[idx - 1][1]:
            raise ValueError(f"Overlapping retrieval spans {ordered[idx - 1]} and {(s, e)} (`B12` fail-closed)")


def _build_multidecoy_sequence_v80(
    tokenizer: Any,
    haystack_texts: Sequence[str],
    *,
    seq_len: int,
    num_decoys: int,
    batch_size: int = 1,
    device: torch.device,
    probe_mode: str = "two_hop_associative",
) -> tuple[Tensor, dict[str, Any]]:
    """Embed template-matched needle + strictly non-overlapping `num_decoys` inside real disjoint haystack (`B12`).

    Supports separated `"competition"` (Sweep 4a: `KEY_ALPHA_00=VAL_...` vs `KEY_ALPHA_dd=VAL_...`) and
    `"two_hop_associative"` (Sweep 4b: `KEY_ALPHA_00=BRIDGE_...`, `BRIDGE_...=VAL_...` across distinct pages).
    """
    if probe_mode not in ("competition", "two_hop_associative"):
        raise ValueError(f"Unsupported probe_mode={probe_mode!r}")
    need_tot = int(batch_size) * int(seq_len)
    hay_ids: list[int] = []
    for txt in haystack_texts:
        if txt and txt.strip():
            hay_ids.extend(int(i) for i in tokenizer.encode(txt, add_special_tokens=False))
        if len(hay_ids) >= need_tot:
            break
    if len(hay_ids) < need_tot:
        raise ValueError(f"Insufficient real haystack tokens: got {len(hay_ids)}, need {need_tot}")

    # B12: Template-matched distractors sharing exact prefix `" K_"` with the true needle!
    template_prefix = " K_"
    query_toks = [int(i) for i in tokenizer.encode(" V for K_00:", add_special_tokens=False)]
    if probe_mode == "competition":
        hop1_toks = [int(i) for i in tokenizer.encode(" K_00=V_9482.", add_special_tokens=False)]
        hop2_toks: list[int] = []
        decoy_toks_list = [
            [int(i) for i in tokenizer.encode(f" K_{d_i + 1:02d}=V_{1000 + d_i}.", add_special_tokens=False)]
            for d_i in range(int(num_decoys))
        ]
    else:
        hop1_toks = [int(i) for i in tokenizer.encode(" K_00=M_7391.", add_special_tokens=False)]
        hop2_toks = [int(i) for i in tokenizer.encode(" M_7391=V_9482.", add_special_tokens=False)]
        decoy_toks_list = [
            [int(i) for i in tokenizer.encode(f" K_{d_i + 1:02d}=M_{1000 + d_i}.", add_special_tokens=False)]
            for d_i in range(int(num_decoys))
        ]

    if len(hop1_toks) + len(hop2_toks) + len(query_toks) + 16 > seq_len:
        raise ValueError(f"seq_len={seq_len} too small for {probe_mode} needle + query")

    q_start = seq_len - len(query_toks)
    hop1_pos = max(6, seq_len // 8)
    hop2_pos: int | None = None
    if hop2_toks:
        hop2_pos = max(hop1_pos + len(hop1_toks) + 4, (3 * seq_len) // 5)
        if hop2_pos + len(hop2_toks) + 2 > q_start:
            hop2_pos = q_start - len(hop2_toks) - 2

    decoy_spans: list[tuple[int, int]] = []
    decoy_starts: list[int] = []

    def _place_in_zone(d_slice: list[list[int]], lo: int, hi: int) -> None:
        if not d_slice:
            return
        need_len = sum(len(t) for t in d_slice)
        avail = hi - lo
        if avail < need_len:
            raise ValueError(
                f"Insufficient zone space ({avail} < {need_len}) for {len(d_slice)} non-overlapping decoys"
            )
        gap = (avail - need_len) // len(d_slice)
        cur = lo
        for dt in d_slice:
            decoy_starts.append(cur)
            decoy_spans.append((cur, cur + len(dt)))
            cur += len(dt) + gap

    if hop2_pos is not None:
        z1_lo, z1_hi = hop1_pos + len(hop1_toks) + 1, hop2_pos
        z2_lo, z2_hi = hop2_pos + len(hop2_toks) + 1, q_start
        a1, a2 = max(0, z1_hi - z1_lo), max(0, z2_hi - z2_lo)
        n1 = int(round(int(num_decoys) * (a1 / max(1.0, float(a1 + a2)))))
        _place_in_zone(decoy_toks_list[:n1], z1_lo, z1_hi)
        _place_in_zone(decoy_toks_list[n1:], z2_lo, z2_hi)
        fixed_spans = [
            (hop1_pos, hop1_pos + len(hop1_toks)),
            (hop2_pos, hop2_pos + len(hop2_toks)),
            (q_start, seq_len),
        ]
    else:
        _place_in_zone(decoy_toks_list, hop1_pos + len(hop1_toks) + 1, q_start)
        fixed_spans = [(hop1_pos, hop1_pos + len(hop1_toks)), (q_start, seq_len)]

    _assert_non_overlapping_spans_v80([*fixed_spans, *decoy_spans], seq_len)

    rows: list[list[int]] = []
    for b_i in range(int(batch_size)):
        seq = list(hay_ids[b_i * seq_len : (b_i + 1) * seq_len])
        seq[hop1_pos : hop1_pos + len(hop1_toks)] = hop1_toks
        if hop2_pos is not None:
            seq[hop2_pos : hop2_pos + len(hop2_toks)] = hop2_toks
        for pos, dt in zip(decoy_starts, decoy_toks_list, strict=True):
            seq[pos : pos + len(dt)] = dt
        seq[q_start:seq_len] = query_toks
        rows.append(seq)

    # B12 FIX: Sample distinguishing end-of-record token position (causally past shared prefix `K_`!)
    needle_end_pos = hop1_pos + len(hop1_toks) - 1
    hop2_end_pos = (hop2_pos + len(hop2_toks) - 1) if hop2_pos is not None else None
    decoy_end_positions = [e - 1 for _, e in decoy_spans]

    t_out = torch.tensor(rows, dtype=torch.int64, device=device)
    d_pos_t = torch.tensor(decoy_end_positions, dtype=torch.int64, device=device)
    meta = {
        "probe_mode": probe_mode,
        "template_prefix": template_prefix,
        "query_pos": seq_len - 1,
        "needle_pos": needle_end_pos,
        "needle_start_pos": hop1_pos,
        "needle_span": [hop1_pos, hop1_pos + len(hop1_toks)],
        "hop2_pos": hop2_end_pos,
        "hop2_start_pos": hop2_pos,
        "hops_separated": (hop2_pos is not None and hop2_pos >= hop1_pos + len(hop1_toks)),
        "decoy_positions": decoy_end_positions,
        "decoy_start_positions": decoy_starts,
        "decoy_spans": [[s, e] for s, e in decoy_spans],
        "decoy_positions_tensor": d_pos_t,
        "num_decoys": len(decoy_end_positions),
        "all_spans_non_overlapping": True,
    }
    return t_out, meta


def build_multidecoy_sweep_batches_v80(
    tokenizer: Any,
    haystack_texts: Sequence[str],
    *,
    seq_len: int,
    decoy_counts: Sequence[int] = (0, 4, 8, 16, 32),
    batch_size: int = 1,
    device: torch.device,
) -> dict[str, Any]:
    """Build separated Sweep 4a (template-matched competition `D in decoy_counts`) + Sweep 4b (2-hop bridge, `B12`)."""
    comp_batches: dict[int, tuple[Tensor, dict[str, Any]]] = {}
    for dc in decoy_counts:
        comp_batches[int(dc)] = _build_multidecoy_sequence_v80(
            tokenizer, haystack_texts, seq_len=seq_len, num_decoys=int(dc),
            batch_size=batch_size, device=device, probe_mode="competition",
        )
    two_hop_t, two_hop_meta = _build_multidecoy_sequence_v80(
        tokenizer, haystack_texts, seq_len=seq_len, num_decoys=0,
        batch_size=batch_size, device=device, probe_mode="two_hop_associative",
    )
    return {
        "competition_sweeps": comp_batches,
        "two_hop_associative": (two_hop_t, two_hop_meta),
    }


def load_real_4domain_corpus_v80(
    tokenizer: Any,
    *,
    seq_len: int = 1024,
    batch_size: int = 1,
    num_microbatches: int = 1,
    num_decoys: int = 32,
    decoy_sweep_counts: Sequence[int] | None = None,
    min_tokens_per_domain: int | None = None,
    device: torch.device,
    corpus_jsonl: str | Path | None = None,
) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, Any]]:
    """Load real ungated 4-domain disjoint corpus supporting sequential `B=1` microbatches (`B12`)."""
    n_mb = int(num_microbatches)
    if n_mb < 1:
        raise ValueError(f"num_microbatches must be >= 1, got {n_mb}")
    total_rows = n_mb * int(batch_size)
    eval_tokens_per_domain = total_rows * int(seq_len)
    if min_tokens_per_domain is not None and eval_tokens_per_domain < int(min_tokens_per_domain):
        raise ValueError(
            f"Aggregate tokens per domain ({eval_tokens_per_domain} = MB={n_mb}*B={batch_size}*T={seq_len}) "
            f"< required min_tokens_per_domain={int(min_tokens_per_domain)} (`B12` fail-closed)"
        )
    domain_texts: dict[str, list[str]] = {d: [] for d in CANONICAL_ANATOMY_DOMAINS_V80}
    if corpus_jsonl is not None:
        for line in Path(corpus_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            dom = str(rec.get("domain", ""))
            if dom in domain_texts:
                domain_texts[dom].append(str(rec.get("text", "")))
    else:
        from datasets import load_dataset  # type: ignore[import-not-found]

        wt_raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_test = [str(r["text"]) for r in wt_raw if str(r.get("text", "")).strip()]
        mid = max(1, len(wt_test) // 2)
        domain_texts["prose"] = wt_test[:mid]
        domain_texts["multi_decoy_retrieval"] = wt_test[mid:]
        mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
        domain_texts["code"] = [f"{r.get('text', r.get('prompt', ''))}\n{r.get('code', '')}" for r in mbpp]
        gsm = load_dataset("openai/gsm8k", "main", split="test")
        domain_texts["math"] = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm]

    full_batches: dict[str, Tensor] = {
        d: _pack_texts_to_batch_v80(
            tokenizer, domain_texts[d], seq_len=seq_len, batch_size=total_rows, device=device
        )
        for d in ("prose", "code", "math")
    }
    ret_t, ret_meta = _build_multidecoy_sequence_v80(
        tokenizer, domain_texts["multi_decoy_retrieval"],
        seq_len=seq_len, num_decoys=num_decoys, batch_size=total_rows, device=device,
        probe_mode="competition",
    )
    full_batches["multi_decoy_retrieval"] = ret_t
    disj = verify_global_16gram_disjointness_v80(full_batches, ngram=16)

    bs = int(batch_size)
    microbatches = [
        {d: full_batches[d][m * bs : (m + 1) * bs] for d in CANONICAL_ANATOMY_DOMAINS_V80}
        for m in range(n_mb)
    ]
    if decoy_sweep_counts is not None:
        sweeps = build_multidecoy_sweep_batches_v80(
            tokenizer, domain_texts["multi_decoy_retrieval"],
            seq_len=seq_len, decoy_counts=decoy_sweep_counts, batch_size=bs, device=device,
        )
        ret_meta["competition_sweeps"] = sweeps["competition_sweeps"]
        ret_meta["two_hop_associative"] = sweeps["two_hop_associative"]
    ret_meta["tokens_per_domain"] = eval_tokens_per_domain
    ret_meta["num_microbatches"] = n_mb
    ret_meta["microbatches"] = microbatches
    return microbatches[0], ret_meta, disj


@torch.no_grad()
def run_self_test_v80(device: str = "cpu") -> dict[str, Any]:
    """Deterministic synthetic verification of 4-way conservation, causal Design-D, `DHI05`, TV & disjointness."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(42)
    q = torch.randn((1, 2, 48, 64), generator=g, dtype=torch.float64).to(dev)
    k = torch.randn((1, 1, 48, 64), generator=g, dtype=torch.float64).to(dev)
    v = torch.randn((1, 1, 48, 64), generator=g, dtype=torch.float64).to(dev)

    an = attn_anatomy_4way_tiled_v80(q, k, v, sink_len=4, local_window=8, tau_peak=0.05)
    mass_err = float((an["m_sink"] + an["m_loc"] + an["m_peak"] + an["m_smooth"] - 1.0).abs().max().item())
    o_sum = an["o_sink"] + an["o_loc"] + an["o_peak"] + an["o_smooth"]
    k_e, v_e = k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
    out_err = float((o_sum - F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)).abs().max().item())

    # Causality check (`B05`): modifying queries at t >= 30 produces IDENTICALLY 0.0 change for t < 30!
    q_pert = q.clone()
    q_pert[:, :, 30:, :] += 2.5
    _, o_dp_ref = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="smooth_dp_exact_z", sink_len=4, local_window=8, rank_p=2
    )
    _, o_dp_prt = compute_counterfactual_4way_output_gpu_v80(
        q_pert, k, v, mode="smooth_dp_exact_z", sink_len=4, local_window=8, rank_p=2
    )
    causal_leak = float((o_dp_prt[:, :, :30, :] - o_dp_ref[:, :, :30, :]).abs().max().item())

    _, o_anc = compute_counterfactual_4way_output_gpu_v80(
        q, k, v, mode="z_dense_exact_anchor", sink_len=4, local_window=8
    )
    zd_err = float((o_anc - o_sum).abs().max().item())

    q2 = q + 0.05 * torch.randn((1, 2, 48, 64), generator=g, dtype=torch.float64).to(dev)
    tv_tiled = float(compute_tiled_attention_tv_shift_gpu_v80(q, k, q2, k)["tv_mean"].item())
    mask = torch.tril(torch.ones((48, 48), device=dev, dtype=torch.bool))
    p1 = torch.softmax(torch.matmul(q, k_e.transpose(-1, -2)) / 8.0 + (~mask) * (-1e30), dim=-1)
    p2 = torch.softmax(torch.matmul(q2, k_e.transpose(-1, -2)) / 8.0 + (~mask) * (-1e30), dim=-1)
    tv_err = abs(tv_tiled - float((0.5 * (p2 - p1).abs().sum(dim=-1)).mean().item()))

    disj_rejected = False
    try:
        shared = torch.arange(32, dtype=torch.int64).unsqueeze(0)
        verify_global_16gram_disjointness_v80({"a": shared, "b": shared})
    except ValueError:
        disj_rejected = True

    passed = (
        (mass_err < 1e-12) and (out_err < 1e-12) and (causal_leak == 0.0)
        and (zd_err < 1e-12) and (tv_err < 1e-12) and disj_rejected
    )
    return {
        "schema_version": ATTENTION_ANATOMY_SCHEMA_V80, "synthetic_verification_only": True,
        "self_test_passed": passed, "mass_conservation_err": mass_err, "output_additivity_err": out_err,
        "causal_design_d_future_leak": causal_leak, "z_dense_anchor_err": zd_err,
        "tiled_tv_parity_err": tv_err, "disjoint_overlap_rejected": disj_rejected,
    }
