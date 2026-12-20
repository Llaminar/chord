# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Deterministic prefix slicing, MBPP prompt formatting, aligned tokenization, and batch packing."""

from __future__ import annotations

import ast
import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from chord_v80.skill_porting.config import load_v73_transport_deps


def _slice_code_prefixes(
    code_texts: Sequence[str],
    max_prefixes: int,
    seed: int,
    *,
    exclude_prefixes: set[str] | None = None,
) -> list[str]:
    """Deterministically slice real Python code documents (seeded order!) at statement/line
    boundaries into unique prefix strings strictly disjoint from ``exclude_prefixes`` (B11)."""
    indices = list(range(len(code_texts)))
    random.Random(int(seed)).shuffle(indices)
    prefixes: list[str] = []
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
    exclude_prefixes: set[str] | None = None,
) -> list[str]:
    """Deterministically slice real English prose paragraphs into unique prefix strings strictly
    disjoint from ``exclude_prefixes`` (B11)."""
    indices = list(range(len(prose_texts)))
    random.Random(int(seed)).shuffle(indices)
    prefixes: list[str] = []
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
    """Extract ONLY the ``def name(args):`` signature header without leaking any inline one-line
    implementation body (B09: ``def f(x): return x + 1`` -> ``def f(x):``)!"""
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
            in_q: str | None = None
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
    """Normalize BOTH full MBPP (``test_setup_code``) AND sanitized MBPP (``test_imports``) into
    a single setup-code string (B08)."""
    parts: list[str] = []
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


def _format_mbpp_prompt(task: Mapping[str, Any]) -> tuple[str, str]:
    """Build a deterministic zero-shot Python completion prompt + leak-free function signature
    header from an MBPP problem row (works identically across ``sanitized`` and ``full`` schemas, B09)."""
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
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    out: list[tuple[torch.Tensor, torch.Tensor | None]] = []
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
    exclude_prompts: set[str] | None = None,
    exclude_src_ids: set[tuple[int, ...]] | None = None,
    exclude_tgt_ids: set[tuple[int, ...]] | None = None,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor | None]],
    list[tuple[torch.Tensor, torch.Tensor | None]],
    list[str],
]:
    """Tokenize ``prompts`` jointly for BOTH ``tok_source`` and ``tok_target``, trimming any over-long
    prompt on the shared text string BEFORE tokenizing so BOTH tokenizers ALWAYS end at the EXACT
    same textual endpoint without independent token-length desynchronization (B11/R2-04/R3-03),
    AND enforcing post-truncation + post-normalization uniqueness across strings AND token-ID tuples!"""
    src_out: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    tgt_out: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    kept_prompts: list[str] = []
    seen = set(exclude_prompts) if exclude_prompts is not None else set()
    seen_src = set(exclude_src_ids) if exclude_src_ids is not None else set()
    seen_tgt = set(exclude_tgt_ids) if exclude_tgt_ids is not None else set()

    for p in prompts:
        if not p:
            continue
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
) -> list[torch.Tensor]:
    """Pack real token streams into ``[1, seq_len]`` batches plus an optional final partial tail
    batch (``>= 2`` tokens) so usable next-token predictions reach ``target_tokens`` whenever the
    corpus supplies ``n_full * seq_len + (rem_preds + 1 if rem_preds > 0 else 0)`` tokens (B12/R2-07)."""
    usp73, _ = load_v73_transport_deps()
    usp73._check_int(seq_len, "seq_len", min_val=2)
    usp73._check_int(target_tokens, "target_tokens", min_val=1)
    n_full = target_tokens // (seq_len - 1)
    rem_preds = target_tokens % (seq_len - 1)
    raw_tokens_needed = n_full * seq_len + ((rem_preds + 1) if rem_preds > 0 else 0)

    buf: list[int] = []
    for txt in texts:
        if not txt or not txt.strip():
            continue
        buf.extend(int(t) for t in tokenizer.encode(txt, add_special_tokens=False))
        if len(buf) >= raw_tokens_needed:
            break

    batches: list[torch.Tensor] = []
    emitted_preds = 0
    pos = 0
    while pos + seq_len <= len(buf) and emitted_preds + (seq_len - 1) <= target_tokens:
        batches.append(torch.tensor([buf[pos : pos + seq_len]], dtype=torch.int64))
        pos += seq_len
        emitted_preds += seq_len - 1
    if emitted_preds < target_tokens and (len(buf) - pos) >= 2:
        need_toks = min(len(buf) - pos, seq_len, (target_tokens - emitted_preds) + 1)
        batches.append(torch.tensor([buf[pos : pos + need_toks]], dtype=torch.int64))
    return batches
