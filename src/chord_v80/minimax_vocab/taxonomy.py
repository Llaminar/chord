# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Deterministic host-once Unicode 16.0.0 script & architecture cluster taxonomy classifier."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from chord_v80.minimax_vocab.config import (
    _INT_DTYPES,
    CANONICAL_CLUSTERS_V80,
    CANONICAL_SCRIPTS_V80,
    NUM_FREQ_DECILES_V80,
    _check_int,
)

_CODE_STRUCTURAL_CHARS = frozenset("{}[]()<>=+-*/%&|^~:;,.!?@#$\\_`\"'")
_CODE_KEYWORDS = frozenset(
    {
        "def", "return", "class", "import", "from", "lambda", "yield", "async", "await",
        "elif", "except", "finally", "while", "for", "break", "continue", "pass", "raise",
        "assert", "None", "True", "False", "null", "true", "false", "const", "let", "var",
        "function", "struct", "impl", "pub", "fn", "int", "float", "str", "bool", "dict",
        "list", "tuple", "set", "len", "range", "sum", "min", "max", "abs", "print",
        "self", "cls", "init", "main", "json", "http", "https", "utf", "sql", "select",
    }
)

PINNED_UNICODE_SCRIPT_TABLE_VERSION_V80 = "Unicode-16.0.0-Scripts+ScriptExtensions-disjoint-exact"

# Exact, strictly disjoint, sorted intervals generated directly from official Unicode 16.0.0
# `Scripts.txt` + `ScriptExtensions.txt` (zero overlaps across all 1,114,112 code points).
# Bucket codes: 0=latin_ascii, 1=latin_ext, 2=greek, 3=cyrillic, 4=arabic, 5=hebrew, 6=devanagari, 7=indic_other, 8=cjk.
_UNICODE16_BUCKET_NAMES_V80: tuple[str, ...] = (
    "latin_ascii", "latin_ext", "greek", "cyrillic", "arabic", "hebrew", "devanagari", "indic_other", "cjk",
)
_UNICODE16_SCRIPT_INTERVALS_V80: tuple[tuple[int, int, int], ...] = (
    (0x0041, 0x005A, 0), (0x0061, 0x007A, 0), (0x00AA, 0x00AA, 1), (0x00BA, 0x00BA, 1), (0x00C0, 0x00D6, 1),
    (0x00D8, 0x00F6, 1), (0x00F8, 0x02B8, 1), (0x02E0, 0x02E4, 1), (0x02EA, 0x02EB, 8), (0x0342, 0x0342, 2),
    (0x0345, 0x0345, 2), (0x0363, 0x036F, 1), (0x0370, 0x0373, 2), (0x0375, 0x0377, 2), (0x037A, 0x037D, 2),
    (0x037F, 0x037F, 2), (0x0384, 0x0384, 2), (0x0386, 0x0386, 2), (0x0388, 0x038A, 2), (0x038C, 0x038C, 2),
    (0x038E, 0x03A1, 2), (0x03A3, 0x03E1, 2), (0x03F0, 0x03FF, 2), (0x0400, 0x0484, 3), (0x0487, 0x052F, 3),
    (0x0591, 0x05C7, 5), (0x05D0, 0x05EA, 5), (0x05EF, 0x05F4, 5), (0x0600, 0x0604, 4), (0x0606, 0x060B, 4),
    (0x060D, 0x061A, 4), (0x061C, 0x061E, 4), (0x0620, 0x063F, 4), (0x0641, 0x064A, 4), (0x0656, 0x066F, 4),
    (0x0671, 0x06DC, 4), (0x06DE, 0x06FF, 4), (0x0750, 0x077F, 4), (0x0870, 0x088E, 4), (0x0890, 0x0891, 4),
    (0x0897, 0x08E1, 4), (0x08E3, 0x08FF, 4), (0x0900, 0x0950, 6), (0x0955, 0x0963, 6), (0x0966, 0x097F, 6),
    (0x0980, 0x0983, 7), (0x0985, 0x098C, 7), (0x098F, 0x0990, 7), (0x0993, 0x09A8, 7), (0x09AA, 0x09B0, 7),
    (0x09B2, 0x09B2, 7), (0x09B6, 0x09B9, 7), (0x09BC, 0x09C4, 7), (0x09C7, 0x09C8, 7), (0x09CB, 0x09CE, 7),
    (0x09D7, 0x09D7, 7), (0x09DC, 0x09DD, 7), (0x09DF, 0x09E3, 7), (0x09E6, 0x09FE, 7), (0x0A01, 0x0A03, 7),
    (0x0A05, 0x0A0A, 7), (0x0A0F, 0x0A10, 7), (0x0A13, 0x0A28, 7), (0x0A2A, 0x0A30, 7), (0x0A32, 0x0A33, 7),
    (0x0A35, 0x0A36, 7), (0x0A38, 0x0A39, 7), (0x0A3C, 0x0A3C, 7), (0x0A3E, 0x0A42, 7), (0x0A47, 0x0A48, 7),
    (0x0A4B, 0x0A4D, 7), (0x0A51, 0x0A51, 7), (0x0A59, 0x0A5C, 7), (0x0A5E, 0x0A5E, 7), (0x0A66, 0x0A76, 7),
    (0x0A81, 0x0A83, 7), (0x0A85, 0x0A8D, 7), (0x0A8F, 0x0A91, 7), (0x0A93, 0x0AA8, 7), (0x0AAA, 0x0AB0, 7),
    (0x0AB2, 0x0AB3, 7), (0x0AB5, 0x0AB9, 7), (0x0ABC, 0x0AC5, 7), (0x0AC7, 0x0AC9, 7), (0x0ACB, 0x0ACD, 7),
    (0x0AD0, 0x0AD0, 7), (0x0AE0, 0x0AE3, 7), (0x0AE6, 0x0AF1, 7), (0x0AF9, 0x0AFF, 7), (0x0B01, 0x0B03, 7),
    (0x0B05, 0x0B0C, 7), (0x0B0F, 0x0B10, 7), (0x0B13, 0x0B28, 7), (0x0B2A, 0x0B30, 7), (0x0B32, 0x0B33, 7),
    (0x0B35, 0x0B39, 7), (0x0B3C, 0x0B44, 7), (0x0B47, 0x0B48, 7), (0x0B4B, 0x0B4D, 7), (0x0B55, 0x0B57, 7),
    (0x0B5C, 0x0B5D, 7), (0x0B5F, 0x0B63, 7), (0x0B66, 0x0B77, 7), (0x0B82, 0x0B83, 7), (0x0B85, 0x0B8A, 7),
    (0x0B8E, 0x0B90, 7), (0x0B92, 0x0B95, 7), (0x0B99, 0x0B9A, 7), (0x0B9C, 0x0B9C, 7), (0x0B9E, 0x0B9F, 7),
    (0x0BA3, 0x0BA4, 7), (0x0BA8, 0x0BAA, 7), (0x0BAE, 0x0BB9, 7), (0x0BBE, 0x0BC2, 7), (0x0BC6, 0x0BC8, 7),
    (0x0BCA, 0x0BCD, 7), (0x0BD0, 0x0BD0, 7), (0x0BD7, 0x0BD7, 7), (0x0BE6, 0x0BFA, 7), (0x0C00, 0x0C0C, 7),
    (0x0C0E, 0x0C10, 7), (0x0C12, 0x0C28, 7), (0x0C2A, 0x0C39, 7), (0x0C3C, 0x0C44, 7), (0x0C46, 0x0C48, 7),
    (0x0C4A, 0x0C4D, 7), (0x0C55, 0x0C56, 7), (0x0C58, 0x0C5A, 7), (0x0C5D, 0x0C5D, 7), (0x0C60, 0x0C63, 7),
    (0x0C66, 0x0C6F, 7), (0x0C77, 0x0C8C, 7), (0x0C8E, 0x0C90, 7), (0x0C92, 0x0CA8, 7), (0x0CAA, 0x0CB3, 7),
    (0x0CB5, 0x0CB9, 7), (0x0CBC, 0x0CC4, 7), (0x0CC6, 0x0CC8, 7), (0x0CCA, 0x0CCD, 7), (0x0CD5, 0x0CD6, 7),
    (0x0CDD, 0x0CDE, 7), (0x0CE0, 0x0CE3, 7), (0x0CE6, 0x0CEF, 7), (0x0CF1, 0x0CF3, 7), (0x0D00, 0x0D0C, 7),
    (0x0D0E, 0x0D10, 7), (0x0D12, 0x0D44, 7), (0x0D46, 0x0D48, 7), (0x0D4A, 0x0D4F, 7), (0x0D54, 0x0D63, 7),
    (0x0D66, 0x0D7F, 7), (0x0D81, 0x0D83, 7), (0x0D85, 0x0D96, 7), (0x0D9A, 0x0DB1, 7), (0x0DB3, 0x0DBB, 7),
    (0x0DBD, 0x0DBD, 7), (0x0DC0, 0x0DC6, 7), (0x0DCA, 0x0DCA, 7), (0x0DCF, 0x0DD4, 7), (0x0DD6, 0x0DD6, 7),
    (0x0DD8, 0x0DDF, 7), (0x0DE6, 0x0DEF, 7), (0x0DF2, 0x0DF4, 7), (0x1100, 0x11FF, 8), (0x1C80, 0x1C8A, 3),
    (0x1CD1, 0x1CD1, 6), (0x1CD4, 0x1CD4, 6), (0x1CDB, 0x1CDB, 6), (0x1CDE, 0x1CDF, 6), (0x1CE2, 0x1CE8, 6),
    (0x1CEB, 0x1CEC, 6), (0x1CEE, 0x1CF1, 6), (0x1CF7, 0x1CF7, 7), (0x1D00, 0x1D25, 1), (0x1D26, 0x1D2A, 2),
    (0x1D2B, 0x1D2B, 3), (0x1D2C, 0x1D5C, 1), (0x1D5D, 0x1D61, 2), (0x1D62, 0x1D65, 1), (0x1D66, 0x1D6A, 2),
    (0x1D6B, 0x1D77, 1), (0x1D78, 0x1D78, 3), (0x1D79, 0x1DBE, 1), (0x1DBF, 0x1DC1, 2), (0x1E00, 0x1EFF, 1),
    (0x1F00, 0x1F15, 2), (0x1F18, 0x1F1D, 2), (0x1F20, 0x1F45, 2), (0x1F48, 0x1F4D, 2), (0x1F50, 0x1F57, 2),
    (0x1F59, 0x1F59, 2), (0x1F5B, 0x1F5B, 2), (0x1F5D, 0x1F5D, 2), (0x1F5F, 0x1F7D, 2), (0x1F80, 0x1FB4, 2),
    (0x1FB6, 0x1FC4, 2), (0x1FC6, 0x1FD3, 2), (0x1FD6, 0x1FDB, 2), (0x1FDD, 0x1FEF, 2), (0x1FF2, 0x1FF4, 2),
    (0x1FF6, 0x1FFE, 2), (0x2071, 0x2071, 1), (0x207F, 0x207F, 1), (0x2090, 0x209C, 1), (0x2126, 0x2126, 2),
    (0x212A, 0x212B, 1), (0x2132, 0x2132, 1), (0x214E, 0x214E, 1), (0x2160, 0x2188, 1), (0x2C60, 0x2C7F, 1),
    (0x2DE0, 0x2DFF, 3), (0x2E80, 0x2E99, 8), (0x2E9B, 0x2EF3, 8), (0x2F00, 0x2FD5, 8), (0x3003, 0x3003, 8),
    (0x3005, 0x3007, 8), (0x3013, 0x3013, 8), (0x301C, 0x301F, 8), (0x3021, 0x3035, 8), (0x3037, 0x303F, 8),
    (0x3041, 0x3096, 8), (0x3099, 0x30FA, 8), (0x30FC, 0x30FF, 8), (0x3105, 0x312F, 8), (0x3131, 0x318E, 8),
    (0x3190, 0x31E5, 8), (0x31F0, 0x321E, 8), (0x3220, 0x3247, 8), (0x3260, 0x327E, 8), (0x3280, 0x32B0, 8),
    (0x32C0, 0x32CB, 8), (0x32D0, 0x3370, 8), (0x337B, 0x337F, 8), (0x33E0, 0x33FE, 8), (0x3400, 0x4DBF, 8),
    (0x4E00, 0x9FFF, 8), (0xA640, 0xA69F, 3), (0xA722, 0xA787, 1), (0xA78B, 0xA7CD, 1), (0xA7D0, 0xA7D1, 1),
    (0xA7D3, 0xA7D3, 1), (0xA7D5, 0xA7DC, 1), (0xA7F2, 0xA7FF, 1), (0xA8E0, 0xA8FF, 6), (0xA960, 0xA97C, 8),
    (0xAB30, 0xAB5A, 1), (0xAB5C, 0xAB64, 1), (0xAB65, 0xAB65, 2), (0xAB66, 0xAB69, 1), (0xAC00, 0xD7A3, 8),
    (0xD7B0, 0xD7C6, 8), (0xD7CB, 0xD7FB, 8), (0xF900, 0xFA6D, 8), (0xFA70, 0xFAD9, 8), (0xFB00, 0xFB06, 1),
    (0xFB1D, 0xFB36, 5), (0xFB38, 0xFB3C, 5), (0xFB3E, 0xFB3E, 5), (0xFB40, 0xFB41, 5), (0xFB43, 0xFB44, 5),
    (0xFB46, 0xFB4F, 5), (0xFB50, 0xFBC2, 4), (0xFBD3, 0xFD3D, 4), (0xFD40, 0xFD8F, 4), (0xFD92, 0xFDC7, 4),
    (0xFDCF, 0xFDCF, 4), (0xFDF0, 0xFDFF, 4), (0xFE2E, 0xFE2F, 3), (0xFE45, 0xFE46, 8), (0xFE70, 0xFE74, 4),
    (0xFE76, 0xFEFC, 4), (0xFF21, 0xFF3A, 1), (0xFF41, 0xFF5A, 1), (0xFF66, 0xFFBE, 8), (0xFFC2, 0xFFC7, 8),
    (0xFFCA, 0xFFCF, 8), (0xFFD2, 0xFFD7, 8), (0xFFDA, 0xFFDC, 8), (0x10140, 0x1018E, 2), (0x101A0, 0x101A0, 2),
    (0x10780, 0x10785, 1), (0x10787, 0x107B0, 1), (0x107B2, 0x107BA, 1), (0x10E60, 0x10E7E, 4),
    (0x10EC2, 0x10EC4, 4), (0x10EFC, 0x10EFF, 4), (0x111E1, 0x111F4, 7), (0x11B00, 0x11B09, 6),
    (0x11FC0, 0x11FF1, 7), (0x11FFF, 0x11FFF, 7), (0x16FE2, 0x16FE3, 8), (0x16FF0, 0x16FF1, 8),
    (0x1AFF0, 0x1AFF3, 8), (0x1AFF5, 0x1AFFB, 8), (0x1AFFD, 0x1AFFE, 8), (0x1B000, 0x1B122, 8),
    (0x1B132, 0x1B132, 8), (0x1B150, 0x1B152, 8), (0x1B155, 0x1B155, 8), (0x1B164, 0x1B167, 8),
    (0x1D200, 0x1D245, 2), (0x1D360, 0x1D371, 8), (0x1DF00, 0x1DF1E, 1), (0x1DF25, 0x1DF2A, 1),
    (0x1E030, 0x1E06D, 3), (0x1E08F, 0x1E08F, 3), (0x1EE00, 0x1EE03, 4), (0x1EE05, 0x1EE1F, 4),
    (0x1EE21, 0x1EE22, 4), (0x1EE24, 0x1EE24, 4), (0x1EE27, 0x1EE27, 4), (0x1EE29, 0x1EE32, 4),
    (0x1EE34, 0x1EE37, 4), (0x1EE39, 0x1EE39, 4), (0x1EE3B, 0x1EE3B, 4), (0x1EE42, 0x1EE42, 4),
    (0x1EE47, 0x1EE47, 4), (0x1EE49, 0x1EE49, 4), (0x1EE4B, 0x1EE4B, 4), (0x1EE4D, 0x1EE4F, 4),
    (0x1EE51, 0x1EE52, 4), (0x1EE54, 0x1EE54, 4), (0x1EE57, 0x1EE57, 4), (0x1EE59, 0x1EE59, 4),
    (0x1EE5B, 0x1EE5B, 4), (0x1EE5D, 0x1EE5D, 4), (0x1EE5F, 0x1EE5F, 4), (0x1EE61, 0x1EE62, 4),
    (0x1EE64, 0x1EE64, 4), (0x1EE67, 0x1EE6A, 4), (0x1EE6C, 0x1EE72, 4), (0x1EE74, 0x1EE77, 4),
    (0x1EE79, 0x1EE7C, 4), (0x1EE7E, 0x1EE7E, 4), (0x1EE80, 0x1EE89, 4), (0x1EE8B, 0x1EE9B, 4),
    (0x1EEA1, 0x1EEA3, 4), (0x1EEA5, 0x1EEA9, 4), (0x1EEAB, 0x1EEBB, 4), (0x1EEF0, 0x1EEF1, 4),
    (0x1F200, 0x1F200, 8), (0x1F250, 0x1F251, 8), (0x20000, 0x2A6DF, 8), (0x2A700, 0x2B739, 8),
    (0x2B740, 0x2B81D, 8), (0x2B820, 0x2CEA1, 8), (0x2CEB0, 0x2EBE0, 8), (0x2EBF0, 0x2EE5D, 8),
    (0x2F800, 0x2FA1D, 8), (0x30000, 0x3134A, 8), (0x31350, 0x323AF, 8),
)
_UNICODE16_INTERVAL_STARTS_V80: tuple[int, ...] = tuple(iv[0] for iv in _UNICODE16_SCRIPT_INTERVALS_V80)


def _classify_codepoint_script_v80(cp: int) -> str:
    """Exact O(log N) binary-search lookup against pinned disjoint Unicode 16.0.0 intervals."""
    idx = bisect_right(_UNICODE16_INTERVAL_STARTS_V80, cp) - 1
    if idx >= 0:
        lo, hi, b_code = _UNICODE16_SCRIPT_INTERVALS_V80[idx]
        if lo <= cp <= hi:
            return _UNICODE16_BUCKET_NAMES_V80[b_code]
    return "neutral"


def _is_code_math_json_token_v80(text: str) -> bool:
    """Documented deterministic ASCII structural rule separating code/math/JSON tokens."""
    if not text:
        return False
    stripped = text.strip()
    if not stripped:
        return ("\n" in text) or ("\t" in text) or (len(text) >= 2 and set(text) == {" "})
    if not stripped.isascii():
        return False
    if stripped in _CODE_KEYWORDS:
        return True
    if any(ch in _CODE_STRUCTURAL_CHARS for ch in stripped):
        return True
    if stripped.isdigit():
        return True
    if "_" in stripped:
        return True
    if any(c.islower() for c in stripped) and any(c.isupper() for c in stripped[1:]):
        return True
    return False


def classify_token_string_v80(
    text: str,
    *,
    is_special: bool = False,
    is_byte_fallback: bool = False,
) -> tuple[int, int, bool]:
    """Deterministically map one decoded token string to ``(arch_cluster_id, reporting_script_id, is_mixed)``."""
    if is_special or is_byte_fallback or ("\ufffd" in text):
        return 5, 5, False

    counts: dict[str, int] = {}
    for ch in text:
        sc = _classify_codepoint_script_v80(ord(ch))
        if sc != "neutral":
            counts[sc] = counts.get(sc, 0) + 1

    rep_counts: dict[int, int] = {}
    for sc, cnt in counts.items():
        if sc in ("latin_ascii", "latin_ext"):
            rep_counts[0] = rep_counts.get(0, 0) + cnt
        elif sc == "cjk":
            rep_counts[1] = rep_counts.get(1, 0) + cnt
        elif sc == "cyrillic":
            rep_counts[2] = rep_counts.get(2, 0) + cnt
        elif sc == "arabic":
            rep_counts[3] = rep_counts.get(3, 0) + cnt
        elif sc == "devanagari":
            rep_counts[4] = rep_counts.get(4, 0) + cnt
        else:
            rep_counts[5] = rep_counts.get(5, 0) + cnt

    is_mixed = len(rep_counts) > 1
    if len(rep_counts) == 0:
        if _is_code_math_json_token_v80(text):
            return 1, 5, False
        return 5, 5, False

    best_rep = sorted(rep_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    best_fine = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    if best_fine == "cjk":
        arch_c = 2
    elif best_fine in ("cyrillic", "greek", "latin_ext"):
        arch_c = 3
    elif best_fine in ("arabic", "hebrew", "devanagari", "indic_other"):
        arch_c = 4
    else:
        arch_c = 1 if _is_code_math_json_token_v80(text) else 0
    return arch_c, best_rep, is_mixed


@dataclass
class VocabTaxonomyV80:
    """Host-built once, GPU-resident integer routing & multi-axis evaluation metadata."""

    vocab_size: int
    n_clusters: int
    cluster_names: tuple[str, ...]
    script_names: tuple[str, ...]
    cluster_sizes: tuple[int, ...]
    cluster_id: torch.Tensor
    script_id: torch.Tensor
    frequency_bin: torch.Tensor
    joint_group_id: torch.Tensor
    is_special: torch.Tensor
    is_byte_fallback: torch.Tensor
    is_mixed_script: torch.Tensor
    cluster_token_ids: tuple[torch.Tensor, ...]
    taxonomy_sha256: str

    def validate_dtypes(self) -> None:
        """Enforce strict integer routing and boolean flag dtypes (zero fractional truncation)."""
        for name, t in (
            ("cluster_id", self.cluster_id),
            ("script_id", self.script_id),
            ("frequency_bin", self.frequency_bin),
            ("joint_group_id", self.joint_group_id),
        ):
            if t.dtype not in _INT_DTYPES:
                raise ValueError(f"taxonomy.{name} must have integer dtype, got {t.dtype}")
        for name, t in (
            ("is_special", self.is_special),
            ("is_byte_fallback", self.is_byte_fallback),
            ("is_mixed_script", self.is_mixed_script),
        ):
            if t.dtype != torch.bool:
                raise ValueError(f"taxonomy.{name} must have torch.bool dtype, got {t.dtype}")
        for c_i, c_ids in enumerate(self.cluster_token_ids):
            if c_ids.dtype not in _INT_DTYPES:
                raise ValueError(f"taxonomy.cluster_token_ids[{c_i}] must have integer dtype, got {c_ids.dtype}")

    def to(self, device: torch.device | str) -> VocabTaxonomyV80:
        dev = torch.device(device)
        return VocabTaxonomyV80(
            vocab_size=self.vocab_size,
            n_clusters=self.n_clusters,
            cluster_names=self.cluster_names,
            script_names=self.script_names,
            cluster_sizes=self.cluster_sizes,
            cluster_id=self.cluster_id.to(dev),
            script_id=self.script_id.to(dev),
            frequency_bin=self.frequency_bin.to(dev),
            joint_group_id=self.joint_group_id.to(dev),
            is_special=self.is_special.to(dev),
            is_byte_fallback=self.is_byte_fallback.to(dev),
            is_mixed_script=self.is_mixed_script.to(dev),
            cluster_token_ids=tuple(t.to(dev) for t in self.cluster_token_ids),
            taxonomy_sha256=self.taxonomy_sha256,
        )


def _compute_taxonomy_sha256_v80(
    vocab_size: int,
    cluster_names: Sequence[str],
    cluster_token_ids: Sequence[torch.Tensor],
    *,
    base_digest: str = "",
) -> str:
    """Compute a genuine 64-character SHA-256 hex digest over effective cluster routing metadata."""
    h = hashlib.sha256()
    h.update(f"v80_tax:{PINNED_UNICODE_SCRIPT_TABLE_VERSION_V80}:{vocab_size}:{base_digest}:".encode())
    for name, ids in zip(cluster_names, cluster_token_ids, strict=True):
        h.update(f"|{name}:".encode())
        h.update(",".join(str(int(x)) for x in ids.detach().to("cpu").tolist()).encode())
    return h.hexdigest()


def build_vocab_taxonomy_v80(
    vocab_size: int,
    *,
    tokenizer: Any | None = None,
    token_strings: Sequence[str] | None = None,
    special_ids: Iterable[int] | None = None,
    reference_counts: Sequence[float] | None = None,
    device: torch.device | str = "cpu",
) -> VocabTaxonomyV80:
    """Build deterministic one-time host vocabulary taxonomy and upload integer metadata once to ``device``."""
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    if (tokenizer is None) == (token_strings is None):
        raise ValueError("Provide exactly one of `tokenizer` or `token_strings`")
    if token_strings is not None and len(token_strings) != v_size:
        raise ValueError(f"len(token_strings)={len(token_strings)} != vocab_size={v_size}")

    spec_set = (
        {_check_int(x, "special_ids element", min_val=0) for x in special_ids}
        if special_ids is not None
        else set()
    )
    if tokenizer is not None:
        raw_spec = getattr(tokenizer, "all_special_ids", ())
        for sid in raw_spec:
            if isinstance(sid, int) and 0 <= sid < v_size:
                spec_set.add(int(sid))

    c_ids = [0] * v_size
    s_ids = [0] * v_size
    sp_flags = [False] * v_size
    bf_flags = [False] * v_size
    mx_flags = [False] * v_size

    def _is_byte_marker(s: str) -> bool:
        if len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            hx = s[3:5]
            return all(ch in "0123456789abcdefABCDEF" for ch in hx)
        return False

    for vid in range(v_size):
        is_sp = vid in spec_set
        if token_strings is not None:
            txt = str(token_strings[vid])
            is_bf = ("\ufffd" in txt) or _is_byte_marker(txt)
        else:
            try:
                txt = str(tokenizer.decode([vid], skip_special_tokens=False, clean_up_tokenization_spaces=False))
            except TypeError:
                txt = str(tokenizer.decode([vid], skip_special_tokens=False))
            except Exception:
                txt = ""
            is_bf = ("\ufffd" in txt) or _is_byte_marker(txt) or (len(txt) == 0 and not is_sp)
        arch_c, rep_s, is_mx = classify_token_string_v80(txt, is_special=is_sp, is_byte_fallback=is_bf)
        c_ids[vid] = arch_c
        s_ids[vid] = rep_s
        sp_flags[vid] = is_sp
        bf_flags[vid] = is_bf
        mx_flags[vid] = is_mx

    if reference_counts is not None:
        if len(reference_counts) != v_size:
            raise ValueError(f"len(reference_counts)={len(reference_counts)} != vocab_size={v_size}")
        ref_vals = [float(x) for x in reference_counts]
        if any(not math.isfinite(x) or x < 0.0 for x in ref_vals):
            raise ValueError("reference_counts must be finite and >= 0")
    else:
        ref_vals = [float(v_size - vid) for vid in range(v_size)]

    rank_order = sorted(range(v_size), key=lambda vid: (-ref_vals[vid], vid))
    freq_bins = [0] * v_size
    for rank_pos, vid in enumerate(rank_order):
        freq_bins[vid] = min(NUM_FREQ_DECILES_V80 - 1, (rank_pos * NUM_FREQ_DECILES_V80) // v_size)

    joint_ids = [NUM_FREQ_DECILES_V80 * s_ids[vid] + freq_bins[vid] for vid in range(v_size)]

    n_clusters = len(CANONICAL_CLUSTERS_V80)
    per_cluster_lists: list[list[int]] = [[] for _ in range(n_clusters)]
    for vid in rank_order:
        per_cluster_lists[c_ids[vid]].append(vid)
    cluster_sizes = tuple(len(lst) for lst in per_cluster_lists)

    h = hashlib.sha256()
    h.update(f"V={v_size}|C={n_clusters}|".encode())
    h.update(bytes(c_ids))
    h.update(bytes(s_ids))
    h.update(bytes(freq_bins))
    h.update(bytes(int(x) for x in sp_flags))
    h.update(bytes(int(x) for x in bf_flags))
    h.update(bytes(int(x) for x in mx_flags))
    h.update(b"|order|")
    for vid in rank_order:
        h.update(int(vid).to_bytes(4, "little", signed=False))
    tax_sha = h.hexdigest()

    dev = torch.device(device)
    return VocabTaxonomyV80(
        vocab_size=v_size,
        n_clusters=n_clusters,
        cluster_names=CANONICAL_CLUSTERS_V80,
        script_names=CANONICAL_SCRIPTS_V80,
        cluster_sizes=cluster_sizes,
        cluster_id=torch.tensor(c_ids, device=dev, dtype=torch.int64),
        script_id=torch.tensor(s_ids, device=dev, dtype=torch.int64),
        frequency_bin=torch.tensor(freq_bins, device=dev, dtype=torch.int64),
        joint_group_id=torch.tensor(joint_ids, device=dev, dtype=torch.int64),
        is_special=torch.tensor(sp_flags, device=dev, dtype=torch.bool),
        is_byte_fallback=torch.tensor(bf_flags, device=dev, dtype=torch.bool),
        is_mixed_script=torch.tensor(mx_flags, device=dev, dtype=torch.bool),
        cluster_token_ids=tuple(torch.tensor(lst, device=dev, dtype=torch.int64) for lst in per_cluster_lists),
        taxonomy_sha256=tax_sha,
    )
