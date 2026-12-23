# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact-rational numeric normalizer and strict O(N) Markdown/LaTeX delimiter & ``\\frac`` preprocessor."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_MAX_NUMERIC_DIGITS_V80, _MAX_SCI_EXP_V80 = 1000, 300
_LINE_BREAKS_V80: frozenset[str] = frozenset("\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029")
_OPEN_TO_CLOSE_V80, _END_OP_V80 = {"(": ")", "[": "]", "{": "}"}, _LINE_BREAKS_V80 | {","}
_CLOSE_DELIMS_V80, _BIN_SYM_V80 = frozenset(")]}"), frozenset("*×÷^")
_CLOSE_PUNCT_V80, _OPEN_PREFIX_V80 = frozenset(".,;:!?)]}"), frozenset("+-([{=")
_FRAC_CMDS_V80, _SCI_EXP_RE = (r"\dfrac", r"\tfrac", r"\frac"), re.compile(r"[eE]([-+]?\d+)$", re.ASCII)
_SEG_AFFIX_RE = re.compile(r"^(?P<c1>[$€£])?(?P<sign>[-+])?(?P<c2>[$€£])?(?P<body>.+?)(?P<pct>%)?$")
_COMMA_NUM_RE = re.compile(r"^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][-+]?\d+)?$", re.ASCII)
_EXACT_RAT_RE = re.compile(
    r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?:/[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)?", re.ASCII
)


def _is_horiz_space_v80(ch: str) -> bool:
    return ch.isspace() and ch not in _LINE_BREAKS_V80


def _parse_decimal_part_v80(part: str) -> Fraction | None:
    """Safely convert a validated decimal/scientific token to ``Fraction`` without huge-int DoS."""
    if (m_exp := _SCI_EXP_RE.search(part)) is not None and (
        len((es := m_exp.group(1)).lstrip("+-")) > 6 or abs(int(es)) > _MAX_SCI_EXP_V80
    ):
        return None
    try:
        return Fraction(Decimal(part))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _strip_seg_affixes_v80(seg: str) -> str | None:
    """Strip currency only at leading prefix and ``%`` only at trailing suffix."""
    m = _SEG_AFFIX_RE.fullmatch(seg.strip())
    return None if (m is None or (m.group("c1") and m.group("c2"))) else f"{m.group('sign') or ''}{m.group('body')}"


def _normalize_plain_rat_v80(s: str) -> str | None:
    """Validate and canonicalize a plain (post-``\\frac``) numeric string to exact rational form."""
    s = s[:-1].strip() if s.endswith(".") else s
    s = "/".join(p.strip() for p in s.split("/")) if "/" in s else s
    segs = s.split("/")
    if not s or s.endswith("/") or s.startswith("/") or len(segs) > 2:
        return None
    clean_segs: list[str] = []
    for seg in segs:
        if (cs := _strip_seg_affixes_v80(seg)) is None or ("," in cs and _COMMA_NUM_RE.fullmatch(cs) is None):
            return None
        clean_segs.append(cs.replace(",", ""))
    s = "/".join(clean_segs)
    if sum(ch.isdigit() for ch in s) > _MAX_NUMERIC_DIGITS_V80 or _EXACT_RAT_RE.fullmatch(s) is None:
        return None
    try:
        if "/" in s:
            f_num, f_den = (_parse_decimal_part_v80(p) for p in s.split("/", 1))
            if f_num is None or f_den is None or f_den == 0:
                return None
            frac = f_num / f_den
        elif (frac := _parse_decimal_part_v80(s)) is None:
            return None
        if frac.numerator.bit_length() > 4000 or frac.denominator.bit_length() > 4000:
            return None
        return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
    except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
        return None


def _read_brace_group_v80(
    text: str, start: int, brace_match: dict[int, int], unmatched_end: dict[int, int],
) -> tuple[str, int, bool]:
    """O(1) balanced ``{...}`` lookup using precomputed match and unmatched-recovery tables."""
    n, j = len(text), start
    while j < n and _is_horiz_space_v80(text[j]):
        j += 1
    if j >= n or text[j] != "{":
        return "", start, False
    return (text[j + 1 : cl], cl + 1, True) if (cl := brace_match.get(j)) is not None else ("", unmatched_end[j], False)


def _strip_latex_math_delims_v80(text: str) -> str:
    """Strip paired same-line Markdown emphasis & LaTeX ``$...$`` / ``$$...$$`` delimiters; unescape ``\\$``."""
    if "*" in text:
        cs, n, i, ops = list(text), len(text), 0, {1: -1, 2: -1, 3: -1}
        while i < n:
            if cs[i] in _LINE_BREAKS_V80:
                ops[1] = ops[2] = ops[3] = -1
            elif cs[i] == "*":
                j = i
                while j < n and cs[j] == "*":
                    j += 1
                if (run := j - i) <= 3:
                    pr, nx, op_s = (cs[i - 1] if i > 0 else ""), (cs[j] if j < n else ""), ops[run]
                    if op_s >= 0 and not pr.isspace() and not nx.isalnum() and nx not in _OPEN_TO_CLOSE_V80:
                        cs[op_s : op_s + run] = ["" if (op_s > 0 and cs[op_s - 1] in "+-") else " "] * run
                        cs[i:j] = [" "] * run
                        ops[run] = -1
                    elif not pr.isalnum() and pr not in _CLOSE_DELIMS_V80 and pr != "%" and not nx.isspace():
                        ops[run] = i
                i = j
                continue
            i += 1
        text = "".join(cs)
    if "$" not in text:
        return text
    chars, n, i, last_nw, toks_d, esc_bs = list(text), len(text), 0, -1, [], []
    while i < n:
        ch = chars[i]
        if ch in _LINE_BREAKS_V80:
            toks_d.append((-1, 0, -1))
        elif ch == "$":
            if i > 0 and chars[i - 1] == "\\":
                j_d = i + 1 + int(i + 1 < n and chars[i + 1] in "+-")
                j_d += int(j_d < n and chars[j_d] == ".")
                if j_d < n and chars[j_d].isdigit():
                    esc_bs.append(i - 1)
                i += 1
                continue
            step = 2 if (i + 1 < n and chars[i + 1] == "$") else 1
            toks_d.append((i, step, last_nw))
            i += step
            continue
        elif not ch.isspace():
            last_nw = i
        i += 1
    need_after, n1, n2 = [0] * len(toks_d), 0, 0
    for ti in range(len(toks_d) - 1, -1, -1):
        pos_t, step_t, _ = toks_d[ti]
        if pos_t < 0:
            n1 = n2 = 0
            continue
        cur_n = n2 if step_t == 2 else n1
        need_after[ti] = cur_n
        pr_t = chars[pos_t - 1] if pos_t > 0 else ""
        nx_t = chars[pos_t + step_t] if pos_t + step_t < n else ""
        if cur_n > 0 and not pr_t.isalnum() and pr_t != "$" and nx_t != "$":
            cur_n -= 1
        elif not nx_t.isdigit() and nx_t != "$":
            cur_n += 1
        n1, n2 = (n1, cur_n) if step_t == 2 else (cur_n, n2)
    op1 = op2 = -1
    for ti, (pos_t, step_t, lnw) in enumerate(toks_d):
        if pos_t < 0:
            op1 = op2 = -1
            continue
        prev, nxt = (chars[pos_t - 1] if pos_t > 0 else ""), (chars[pos_t + step_t] if pos_t + step_t < n else "")
        op_cur = op2 if step_t == 2 else op1
        if op_cur >= 0 and lnw >= op_cur + step_t and nxt != "$" and (
            (not nxt.isdigit() and nxt != "\\")
            if (not prev.isspace() and prev not in _OPEN_PREFIX_V80)
            else (not nxt or nxt in _CLOSE_PUNCT_V80 or (nxt.isspace() and need_after[ti] == 0))
        ):
            if op_cur > 0 and chars[op_cur - 1] in "+-":
                chars[op_cur : op_cur + step_t] = [""] * step_t
                k_sp = op_cur + step_t
                while k_sp < pos_t and _is_horiz_space_v80(chars[k_sp]):
                    chars[k_sp], k_sp = "", k_sp + 1
            else:
                chars[op_cur : op_cur + step_t] = [" "] * step_t
            chars[pos_t : pos_t + step_t] = [" "] * step_t
            op1, op2 = -1, (-1 if step_t == 2 else op2)
        elif not prev.isalnum() and prev != "$" and nxt != "$":
            op1, op2 = (-1, pos_t) if step_t == 2 else (pos_t, op2)
    for j_bs in esc_bs:
        chars[j_bs] = ""
    return "".join(chars)


def _replace_bounded_fracs_v80(text: str) -> str:
    """Single-pass O(N) balanced-brace ``\\frac{a}{b}`` -> ``a/b`` normalizer; poisons nested/invalid spans."""
    text = _strip_latex_math_delims_v80(text)
    if "frac" not in text:
        return text
    n, brace_match, brace_open, b_stack = len(text), {}, {}, []
    for k, ch in enumerate(text):
        if ch in _LINE_BREAKS_V80:
            b_stack.clear()
        elif ch == "{":
            b_stack.append(k)
        elif ch == "}" and b_stack:
            op = b_stack.pop()
            brace_match[op], brace_open[k] = k, op
    unmatched_end, cur_eol, cur_sep, k = {}, n, -1, n - 1
    while k >= 0:
        ch = text[k]
        if ch in _LINE_BREAKS_V80:
            cur_eol, cur_sep, k = k, -1, k - 1
        elif ch == "}" and k in brace_open:
            k = brace_open[k] - 1
        elif ch == "{" and k not in brace_match:
            unmatched_end[k], cur_sep, k = (cur_sep if cur_sep >= 0 else cur_eol), -1, k - 1
        else:
            cur_sep = k if (ch == "," and k + 1 < n and _is_horiz_space_v80(text[k + 1])) else cur_sep
            k -= 1
    i, out, b_dep = 0, [], 0
    while i < n:
        ch_i = text[i]
        if ch_i == "\\" and (matched_cmd := next((c for c in _FRAC_CMDS_V80 if text.startswith(c, i)), None)):
            if (after_cmd := i + len(matched_cmd)) >= n or not text[after_cmd].isalpha():
                g1, j1, ok1 = _read_brace_group_v80(text, after_cmd, brace_match, unmatched_end)
                g2, j2, ok2 = _read_brace_group_v80(text, j1, brace_match, unmatched_end) if ok1 else ("", j1, False)
                e_i, extra_bad = (j2 if ok1 else j1), False
                while e_i < n:
                    sp_e = e_i
                    while sp_e < n and _is_horiz_space_v80(text[sp_e]):
                        sp_e += 1
                    if sp_e < n and text[sp_e] == "{":
                        _, e_i, extra_bad = (*_read_brace_group_v80(text, sp_e, brace_match, unmatched_end)[:2], True)
                    elif sp_e < n and text[sp_e] == "}" and b_dep == 0:
                        e_i, extra_bad = sp_e + 1, True
                    else:
                        break
                prev, nxt = (text[i - 1] if i > 0 else ""), (text[e_i] if e_i < n else "")
                left_bad = bool(prev) and (prev.isalnum() or prev in ".,_%}/")
                nxt_dot = nxt in ".," and e_i + 1 < n and (text[e_i + 1].isalnum() or text[e_i + 1] in ".,")
                right_bad = extra_bad or (bool(nxt) and (nxt.isalnum() or nxt in "_$€£/\\" or nxt_dot))
                a, b = g1.strip(), g2.strip()
                valid_ab = ok1 and ok2 and not left_bad and not right_bad and bool(a) and bool(b) and all(
                    _normalize_plain_rat_v80(x) is not None for x in (a, b, f"{a}/{b}")
                )
                out.append(f"{a}/{b}" if valid_ab else "FRACBAD")
                i = e_i
                continue
        if ch_i in _LINE_BREAKS_V80 or ch_i in "{}":
            b_dep = 0 if ch_i in _LINE_BREAKS_V80 else (b_dep + 1 if ch_i == "{" else max(0, b_dep - 1))
        out.append(ch_i)
        i += 1
    return "".join(out)


def normalize_numeric_answer_v80(raw: str | None) -> str | None:
    """Canonical exact-rational numeric normalizer (strict ASCII digits, comma grouping, bounded ``\\frac``)."""
    return None if raw is None else _normalize_plain_rat_v80(_replace_bounded_fracs_v80(str(raw).strip()).strip())
