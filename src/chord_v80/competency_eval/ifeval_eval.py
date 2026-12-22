# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Pillar 4: Deterministic zero-dependency pure-Python IFEval verifiers (all 25 official IDs).

Note (#444): Intentionally avoids ``langdetect``/``nltk`` so Gate 5 offline/zero-optional-dependency
environments run deterministically; language checks use Unicode script + stopword/orthography cues.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from chord_v80.competency_eval.backend import (
    assert_generation_identity_v80,
    decode_generated_until_eos_v80,
    extract_finite_timing_ms_v80,
    left_pad_token_batches_v80,
    resolve_eos_token_ids_v80,
)

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
_HYPHEN_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]*\]")
_BULLET_STAR_RE = re.compile(r"^\s*\*[^*].*$")
_BULLET_DASH_RE = re.compile(r"^\s*-.*$")
_HIGHLIGHT_RE = re.compile(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*")
_TITLE_RE = re.compile(r"<<[^\n<>]*\S[^\n<>]*>>")
_FENCE_LANG_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_+-]*\r?\n")
_CONSTRAINED_OPTS: tuple[str, ...] = (
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
)

_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "zh": ((0x4E00, 0x9FFF),),
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),
    "ru": ((0x0400, 0x04FF),),
    "uk": ((0x0400, 0x04FF),),
    "bg": ((0x0400, 0x04FF),),
    "el": ((0x0370, 0x03FF),),
    "ar": ((0x0600, 0x06FF),),
    "fa": ((0x0600, 0x06FF),),
    "ur": ((0x0600, 0x06FF),),
    "he": ((0x0590, 0x05FF),),
    "hi": ((0x0900, 0x097F),),
    "mr": ((0x0900, 0x097F),),
    "ne": ((0x0900, 0x097F),),
    "bn": ((0x0980, 0x09FF),),
    "pa": ((0x0A00, 0x0A7F),),
    "gu": ((0x0A80, 0x0AFF),),
    "ta": ((0x0B80, 0x0BFF),),
    "te": ((0x0C00, 0x0C7F),),
    "kn": ((0x0C80, 0x0CFF),),
    "ml": ((0x0D00, 0x0D7F),),
    "th": ((0x0E00, 0x0E7F),),
}
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "is", "in", "to", "of", "that", "for", "with", "you", "this", "are", "hello", "world",
    }),
    "es": frozenset({
        "el", "la", "de", "que", "y", "en", "los", "las", "por", "con", "para", "una",
        "hola", "mundo", "gracias", "buenos", "dias", "adios",
    }),
    "fr": frozenset({
        "le", "la", "les", "de", "des", "et", "est", "dans", "pour", "avec", "une", "que",
        "bonjour", "monde", "merci", "oui", "salut",
    }),
    "de": frozenset({
        "der", "die", "das", "und", "ist", "in", "den", "mit", "für", "nicht", "ein", "eine",
        "hallo", "welt", "guten", "danke", "bitte",
    }),
    "it": frozenset({
        "il", "la", "di", "che", "e", "in", "per", "con", "una", "non", "sono", "gli",
        "ciao", "mondo", "grazie", "buongiorno",
    }),
    "pt": frozenset({
        "o", "a", "os", "as", "de", "que", "e", "em", "para", "com", "uma", "não",
        "ola", "mundo", "obrigado", "bom",
    }),
    "nl": frozenset({"de", "het", "een", "van", "en", "in", "op", "voor", "met", "niet", "zijn", "dat"}),
    "pl": frozenset({"i", "w", "na", "z", "do", "nie", "się", "jest", "to", "że", "od", "dla"}),
    "ro": frozenset({"și", "în", "de", "la", "cu", "pe", "din", "care", "este", "pentru", "nu", "un"}),
    "sv": frozenset({"och", "att", "det", "som", "en", "på", "är", "för", "med", "till", "inte", "av"}),
    "tr": frozenset({"ve", "bir", "bu", "da", "de", "için", "ile", "olarak", "daha", "çok", "en", "olan"}),
    "id": frozenset({"yang", "dan", "di", "ini", "untuk", "dengan", "dari", "pada", "adalah", "tidak"}),
    "vi": frozenset({"và", "của", "là", "trong", "cho", "với", "một", "các", "không", "được", "này"}),
    "sw": frozenset({"na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "au", "kama", "lakini"}),
}
_CYRILLIC_STOPWORDS: dict[str, frozenset[str]] = {
    "ru": frozenset({"и", "в", "не", "на", "что", "это", "как", "для", "привет", "мир", "ответ", "языке"}),
    "uk": frozenset({"і", "в", "не", "на", "що", "це", "як", "для", "привіт", "світ", "відповідь", "мовою"}),
    "bg": frozenset({"и", "в", "на", "за", "от", "да", "се", "че", "е", "здравей", "свят"}),
}
_RU_ONLY_CHARS: frozenset[str] = frozenset({"ы", "э", "ё", "ъ"})
_UK_ONLY_CHARS: frozenset[str] = frozenset({"і", "ї", "є", "ґ"})


@dataclass(frozen=True)
class IFEvalPromptV80:
    """Single IFEval prompt with one or more official deterministic constraint specifications."""

    key: str
    prompt: str
    instruction_id_list: tuple[str, ...]
    kwargs_list: tuple[dict[str, Any], ...]


def _opt_int_v80(kw: Mapping[str, Any], key: str, default: int) -> int:
    """Read optional integer threshold preserving explicit ``0`` (never overwriting ``0`` via ``or``)."""
    raw = kw.get(key)
    return int(default) if raw is None else int(raw)


def _check_relation_v80(actual: int, target: int, relation: str | None) -> bool:
    rel = str(relation if relation is not None else "at least").strip().lower()
    return (actual < target) if rel == "less than" else (actual >= target)


def _count_sentences_v80(text: str) -> int:
    cleaned = _DECIMAL_RE.sub("_", _ABBREV_RE.sub("ABBR", str(text).strip()))
    if not cleaned:
        return 0
    return len([p.strip() for p in _SENT_SPLIT_RE.split(cleaned) if p.strip()])


def _safe_regex_pattern_v80(raw_pat: str) -> str:
    try:
        re.compile(raw_pat)
        return raw_pat
    except re.error:
        return re.escape(raw_pat)


def _check_language_v80(response: str, lang_code: str) -> bool:
    code = str(lang_code or "").strip().lower().split("-")[0]
    if not code or not response.strip():
        return False
    if code in _SCRIPT_RANGES:
        ranges = _SCRIPT_RANGES[code]
        alpha_chars = [ch for ch in response if ch.isalpha()]
        if not alpha_chars:
            return False
        hits = sum(1 for ch in alpha_chars if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        if code == "ja":
            has_kana = any(0x3040 <= ord(ch) <= 0x30FF for ch in alpha_chars)
            return has_kana and (float(hits) / float(len(alpha_chars)) >= 0.4)
        if (float(hits) / float(len(alpha_chars))) < 0.5:
            return False
        if code in _CYRILLIC_STOPWORDS:
            low_chars = {ch.lower() for ch in alpha_chars}
            has_ru_c = bool(low_chars & _RU_ONLY_CHARS)
            has_uk_c = bool(low_chars & _UK_ONLY_CHARS)
            if code == "uk" and has_ru_c and not has_uk_c:
                return False
            if code == "ru" and has_uk_c and not has_ru_c:
                return False
            words_c = [w.lower() for w in _WORD_RE.findall(response)]
            c_scores = {lang: sum(1 for w in words_c if w in sw) for lang, sw in _CYRILLIC_STOPWORDS.items()}
            best_c = max(c_scores.values())
            if best_c > 0 and c_scores[code] < best_c:
                return False
        return True
    if code in _LATIN_STOPWORDS:
        words = [w.lower() for w in _WORD_RE.findall(response)]
        if not words:
            return False
        scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _LATIN_STOPWORDS.items()}
        best_score = max(scores.values())
        return scores[code] > 0 and scores[code] == best_score
    return False


def _is_english_text_v80(response: str) -> bool:
    """Verify ASCII-Latin English text for official English case checkers (`P1.6`)."""
    alpha = [ch for ch in response if ch.isalpha()]
    if not alpha or any(ord(ch) > 127 for ch in alpha):
        return False
    words = [w.lower() for w in _WORD_RE.findall(response)]
    if not words:
        return False
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _LATIN_STOPWORDS.items()}
    best_non_en = max((v for k, v in scores.items() if k != "en"), default=0)
    if best_non_en > 0 and scores["en"] <= best_non_en:
        return False
    if len(words) >= 6:
        return scores["en"] > 0 and scores["en"] >= best_non_en
    return True


def _v_keywords_existence(resp: str, kw: Mapping[str, Any]) -> bool:
    kws = [str(k) for k in (kw.get("keywords") or []) if str(k).strip()]
    return bool(kws) and all(re.search(_safe_regex_pattern_v80(k), resp, flags=re.IGNORECASE) is not None for k in kws)


def _v_keywords_frequency(resp: str, kw: Mapping[str, Any]) -> bool:
    word = str(kw.get("keyword") or "").strip()
    freq = _opt_int_v80(kw, "frequency", 1)
    if not word:
        return False
    cnt = len(re.findall(_safe_regex_pattern_v80(word), resp, flags=re.IGNORECASE))
    return _check_relation_v80(cnt, freq, kw.get("relation"))


def _v_keywords_forbidden(resp: str, kw: Mapping[str, Any]) -> bool:
    bad = [str(k) for k in (kw.get("forbidden_words") or []) if str(k).strip()]
    return all(re.search(rf"\b{_safe_regex_pattern_v80(w)}\b", resp, flags=re.IGNORECASE) is None for w in bad)


def _v_keywords_letter_freq(resp: str, kw: Mapping[str, Any]) -> bool:
    letter = str(kw.get("letter") or "").strip().lower()
    freq = _opt_int_v80(kw, "let_frequency", 1)
    if len(letter) != 1:
        return False
    return _check_relation_v80(resp.lower().count(letter), freq, kw.get("let_relation"))


def _v_language_response(resp: str, kw: Mapping[str, Any]) -> bool:
    return _check_language_v80(resp, str(kw.get("language") or ""))


def _v_len_words(resp: str, kw: Mapping[str, Any]) -> bool:
    return _check_relation_v80(len(_WORD_RE.findall(resp)), _opt_int_v80(kw, "num_words", 1), kw.get("relation"))


def _v_len_sentences(resp: str, kw: Mapping[str, Any]) -> bool:
    return _check_relation_v80(_count_sentences_v80(resp), _opt_int_v80(kw, "num_sentences", 1), kw.get("relation"))


def _v_len_paragraphs(resp: str, kw: Mapping[str, Any]) -> bool:
    """Match official ParagraphChecker: split on ``***`` and reject interior empty segments."""
    target = _opt_int_v80(kw, "num_paragraphs", 1)
    parts = re.split(r"\s?\*\*\*\s?", resp)
    num_p = len(parts)
    for idx, p in enumerate(parts):
        if not p.strip():
            if idx == 0 or idx == len(parts) - 1:
                num_p -= 1
            else:
                return False
    return num_p == target


def _v_len_nth_para_first_word(resp: str, kw: Mapping[str, Any]) -> bool:
    num_p = _opt_int_v80(kw, "num_paragraphs", 1)
    nth = _opt_int_v80(kw, "nth_paragraph", 1)
    first_w = str(kw.get("first_word") or "").strip().lower()
    paras = [p.strip() for p in re.split(r"\n\s*\n", resp.strip()) if p.strip()]
    if len(paras) != num_p or not (1 <= nth <= len(paras)) or not first_w:
        return False
    words = _WORD_RE.findall(paras[nth - 1])
    return bool(words) and words[0].lower() == first_w


def _v_content_placeholders(resp: str, kw: Mapping[str, Any]) -> bool:
    return len(_PLACEHOLDER_RE.findall(resp)) >= _opt_int_v80(kw, "num_placeholders", 1)


def _v_content_postscript(resp: str, kw: Mapping[str, Any]) -> bool:
    raw = kw.get("postscript_marker")
    marker = ("P.S." if raw is None else str(raw)).strip()
    if not marker:
        return False
    if marker.upper() == "P.P.S":
        pat = r"\s*p\.\s?p\.\s?s\.?"
    else:
        pat = r"\s*" + re.escape(marker).replace(r"\.", r"\.\s*")
    return re.search(pat, resp, re.IGNORECASE) is not None


def _v_fmt_bullets(resp: str, kw: Mapping[str, Any]) -> bool:
    target = _opt_int_v80(kw, "num_bullets", 1)
    cnt = sum(1 for ln in resp.splitlines() if _BULLET_STAR_RE.match(ln) or _BULLET_DASH_RE.match(ln))
    return cnt == target


def _v_fmt_constrained_response(resp: str, _kw: Mapping[str, Any]) -> bool:
    stripped = resp.strip()
    return any(opt in stripped for opt in _CONSTRAINED_OPTS)


def _v_fmt_highlights(resp: str, kw: Mapping[str, Any]) -> bool:
    target = _opt_int_v80(kw, "num_highlights", 1)
    valid = [m for m in _HIGHLIGHT_RE.findall(resp) if m.strip("*").strip()]
    return len(valid) >= target


def _v_fmt_sections(resp: str, kw: Mapping[str, Any]) -> bool:
    raw = kw.get("section_spliter")
    splitter = ("Section" if raw is None else str(raw)).strip()
    target = _opt_int_v80(kw, "num_sections", 1)
    if not splitter:
        return False
    splits = re.split(rf"\s?{re.escape(splitter)}\s?\d+\s?", resp)
    return (len(splits) - 1) >= target


def _v_fmt_json(resp: str, _kw: Mapping[str, Any]) -> bool:
    """Match official JsonFormat: accept plain JSON or ````json`` / ```` ```` fenced JSON only."""
    s = resp.strip()
    if s.startswith("```"):
        if not s.endswith("```"):
            return False
        for prefix in ("```json", "```Json", "```JSON", "```"):
            if s.startswith(prefix):
                rest = s[len(prefix) : -3]
                if prefix == "```" and _FENCE_LANG_LINE_RE.match(rest) is not None:
                    return False
                s = rest.strip()
                break
    if not s:
        return False
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def _v_fmt_title(resp: str, _kw: Mapping[str, Any]) -> bool:
    return _TITLE_RE.search(resp) is not None


def _v_combo_two_responses(resp: str, _kw: Mapping[str, Any]) -> bool:
    """Match official TwoResponsesChecker: exact 2 distinct non-empty parts split by ``******``."""
    parts = resp.split("******")
    valid: list[str] = []
    for idx, p in enumerate(parts):
        if not p.strip():
            if idx == 0 or idx == len(parts) - 1:
                continue
            return False
        valid.append(p.strip())
    return len(valid) == 2 and valid[0] != valid[1]


def _v_combo_repeat_prompt(resp: str, kw: Mapping[str, Any]) -> bool:
    target = str(kw.get("prompt_to_repeat") or "").strip().lower()
    return bool(target) and resp.strip().lower().startswith(target)


def _v_startend_end_checker(resp: str, kw: Mapping[str, Any]) -> bool:
    phrase = str(kw.get("end_phrase") or "").strip().strip('"').lower()
    cleaned = resp.strip().strip('"').lower()
    return bool(phrase) and cleaned.endswith(phrase)


def _v_startend_quotation(resp: str, _kw: Mapping[str, Any]) -> bool:
    s = resp.strip()
    return len(s) >= 2 and s[0] == '"' and s[-1] == '"'


def _v_case_all_capital(resp: str, _kw: Mapping[str, Any]) -> bool:
    return resp.isupper() and _is_english_text_v80(resp)


def _v_case_all_lower(resp: str, _kw: Mapping[str, Any]) -> bool:
    return resp.islower() and _is_english_text_v80(resp)


def _v_case_capital_word_freq(resp: str, kw: Mapping[str, Any]) -> bool:
    target = _opt_int_v80(kw, "capital_frequency", 1)
    cap_words = [w for w in _HYPHEN_WORD_RE.findall(resp) if w.isupper()]
    return _check_relation_v80(len(cap_words), target, kw.get("capital_relation"))


def _v_punct_no_comma(resp: str, _kw: Mapping[str, Any]) -> bool:
    return "," not in resp


IFEVAL_VERIFIER_REGISTRY_V80: dict[str, Callable[[str, Mapping[str, Any]], bool]] = {
    "keywords:existence": _v_keywords_existence,
    "keywords:frequency": _v_keywords_frequency,
    "keywords:forbidden_words": _v_keywords_forbidden,
    "keywords:letter_frequency": _v_keywords_letter_freq,
    "language:response_language": _v_language_response,
    "length_constraints:number_words": _v_len_words,
    "length_constraints:number_sentences": _v_len_sentences,
    "length_constraints:number_paragraphs": _v_len_paragraphs,
    "length_constraints:nth_paragraph_first_word": _v_len_nth_para_first_word,
    "detectable_content:number_placeholders": _v_content_placeholders,
    "detectable_content:postscript": _v_content_postscript,
    "detectable_format:number_bullet_lists": _v_fmt_bullets,
    "detectable_format:constrained_response": _v_fmt_constrained_response,
    "detectable_format:number_highlighted_sections": _v_fmt_highlights,
    "detectable_format:multiple_sections": _v_fmt_sections,
    "detectable_format:json_format": _v_fmt_json,
    "detectable_format:title": _v_fmt_title,
    "combination:two_responses": _v_combo_two_responses,
    "combination:repeat_prompt": _v_combo_repeat_prompt,
    "startend:end_checker": _v_startend_end_checker,
    "startend:quotation": _v_startend_quotation,
    "change_case:english_capital": _v_case_all_capital,
    "change_case:english_lowercase": _v_case_all_lower,
    "change_case:capital_word_frequency": _v_case_capital_word_freq,
    "punctuation:no_comma": _v_punct_no_comma,
}


def verify_ifeval_instruction_v80(
    instruction_id: str,
    response: str,
    kwargs: Mapping[str, Any] | None = None,
) -> tuple[bool, bool]:
    """Verify a single IFEval instruction ID (official strict rule: empty response -> False)."""
    fn = IFEVAL_VERIFIER_REGISTRY_V80.get(str(instruction_id))
    if fn is None:
        return False, False
    resp_str = str(response)
    if not resp_str.strip():
        return False, True
    return bool(fn(resp_str, kwargs or {})), True


def verify_ifeval_response_v80(prompt_item: IFEvalPromptV80, response: str) -> dict[str, Any]:
    """Verify all deterministic instructions attached to a single IFEval prompt."""
    if len(prompt_item.instruction_id_list) != len(prompt_item.kwargs_list):
        raise ValueError(f"IFEval prompt {prompt_item.key!r} has mismatched instruction_id_list and kwargs_list")
    if not prompt_item.instruction_id_list:
        raise ValueError(f"IFEval prompt {prompt_item.key!r} has zero instructions")
    inst_results: list[bool] = []
    unsupported: list[str] = []
    for inst_id, kw in zip(prompt_item.instruction_id_list, prompt_item.kwargs_list, strict=True):
        passed, supported = verify_ifeval_instruction_v80(inst_id, response, kw)
        if not supported:
            unsupported.append(str(inst_id))
        inst_results.append(passed)
    return {
        "key": prompt_item.key,
        "prompt_passed": all(inst_results),
        "instruction_results": inst_results,
        "unsupported_ids": unsupported,
    }


def evaluate_ifeval_v80(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[IFEvalPromptV80],
    *,
    generate_fn: Callable[..., dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 512,
    device: str | torch.device = "cpu",
    pad_token_id: int = 0,
    eos_token_id: int | Sequence[int] | None = None,
    vocab_chunk_size: int = 4096,
    expect_transpiled: bool | None = None,
    fail_on_unsupported: bool = True,
) -> dict[str, Any]:
    """Evaluate IFEval strict prompt-level AND instruction-level deterministic accuracy."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    keys_seen = [p.key for p in prompts]
    if len(set(keys_seen)) != len(keys_seen):
        raise ValueError("Duplicate key detected in IFEval prompts")

    t0 = time.perf_counter()
    dev = torch.device(device)
    eos_ids = resolve_eos_token_ids_v80(model, tokenizer, eos_token_id)
    prompt_outcomes: list[bool] = []
    instruction_outcomes: list[bool] = []
    unsupported_ids: set[str] = set()
    by_family: dict[str, dict[str, int]] = {}
    total_prefill_ms = 0.0
    total_decode_ms = 0.0

    for start in range(0, len(prompts), int(batch_size)):
        batch = list(prompts[start : start + int(batch_size)])
        tok_seqs = [tokenizer.encode(p.prompt) for p in batch]
        input_ids, attn_mask = left_pad_token_batches_v80(tok_seqs, pad_token_id=pad_token_id, device=dev)
        gen_out = generate_fn(
            model,
            input_ids,
            attn_mask,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=int(pad_token_id),
            vocab_chunk_size=int(vocab_chunk_size),
        )
        assert_generation_identity_v80(gen_out, expect_transpiled=expect_transpiled)
        total_prefill_ms += extract_finite_timing_ms_v80(gen_out, "prefill_ms")
        total_decode_ms += extract_finite_timing_ms_v80(gen_out, "decode_ms")
        gen_ids = gen_out["generated_ids"].detach().to("cpu").tolist()
        gen_lens = gen_out["gen_lengths"].detach().to("cpu").tolist()

        for item, raw_ids, g_len in zip(batch, gen_ids, gen_lens, strict=True):
            resp = decode_generated_until_eos_v80(tokenizer, raw_ids[: int(g_len)], eos_token_ids=eos_ids)
            verdict = verify_ifeval_response_v80(item, resp)
            prompt_outcomes.append(bool(verdict["prompt_passed"]))
            instruction_outcomes.extend(bool(x) for x in verdict["instruction_results"])
            unsupported_ids.update(verdict["unsupported_ids"])
            for inst_id, ok in zip(item.instruction_id_list, verdict["instruction_results"], strict=True):
                fam = str(inst_id).split(":", 1)[0]
                slot = by_family.setdefault(fam, {"passed": 0, "total": 0})
                slot["total"] += 1
                slot["passed"] += int(ok)

    if fail_on_unsupported and unsupported_ids:
        raise ValueError(f"Unsupported IFEval instruction IDs encountered: {sorted(unsupported_ids)}")

    n_prompts = len(prompt_outcomes)
    n_insts = len(instruction_outcomes)
    n_p_pass = sum(prompt_outcomes)
    n_i_pass = sum(instruction_outcomes)
    return {
        "benchmark": "ifeval",
        "num_prompts": n_prompts,
        "num_prompts_passed": int(n_p_pass),
        "prompt_level_strict_acc": float(n_p_pass) / float(n_prompts),
        "num_instructions": n_insts,
        "num_instructions_passed": int(n_i_pass),
        "instruction_level_strict_acc": float(n_i_pass) / float(max(1, n_insts)),
        "unsupported_instruction_ids": sorted(unsupported_ids),
        "by_family": {
            fam: {**vals, "accuracy": float(vals["passed"]) / float(vals["total"])}
            for fam, vals in sorted(by_family.items())
        },
        "outcomes": prompt_outcomes,
        "instruction_outcomes": instruction_outcomes,
        "prefill_ms_total": total_prefill_ms,
        "decode_ms_total": total_decode_ms,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def make_smoke_ifeval_prompts_v80() -> list[IFEvalPromptV80]:
    """Deterministic offline IFEval prompts for synthetic ``--smoke`` verification."""
    return [
        IFEvalPromptV80(
            key="SmokeIFEval/0",
            prompt="Respond with a JSON object containing key status and no commas inside prose.",
            instruction_id_list=("detectable_format:json_format", "punctuation:no_comma"),
            kwargs_list=({}, {}),
        ),
        IFEvalPromptV80(
            key="SmokeIFEval/1",
            prompt="Write a short response in ALL CAPS mentioning CHORD and ending with DONE.",
            instruction_id_list=(
                "change_case:english_capital",
                "keywords:existence",
                "startend:end_checker",
            ),
            kwargs_list=({}, {"keywords": ["chord"]}, {"end_phrase": "DONE"}),
        ),
    ]
