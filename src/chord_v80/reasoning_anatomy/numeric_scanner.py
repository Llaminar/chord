# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact-rational numeric normalizer and strict O(N) fallback arithmetic-expression scanner."""

from __future__ import annotations

import re
from itertools import accumulate
from typing import Any

from chord_v80.reasoning_anatomy.numeric_norm import (
    _BIN_SYM_V80,
    _CLOSE_DELIMS_V80,
    _END_OP_V80,
    _LINE_BREAKS_V80,
    _OPEN_TO_CLOSE_V80,
    _is_horiz_space_v80,
    _normalize_plain_rat_v80,
    _replace_bounded_fracs_v80,
    _strip_latex_math_delims_v80,
    normalize_numeric_answer_v80,
)

__all__ = [
    "_extract_fallback_numbers_v80",
    "_is_horiz_space_v80",
    "_needs_rhs_consume_v80",
    "_normalize_plain_rat_v80",
    "_replace_bounded_fracs_v80",
    "_strip_latex_math_delims_v80",
    "normalize_numeric_answer_v80",
]

_CLOSE_BIT_V80, _CLOSE_IDX_V80 = {")": 1, "]": 2, "}": 4}, {")": 0, "]": 1, "}": 2}
_UNICODE_NUM_SEPS_V80 = frozenset("\uff0c\uff0e\u066b\u066c\u3001\u3002\uff61\u060c\u201a\u2396\u2024\ufe50\ufe52")
_INFIX_PM_RE = re.compile(r"(?<=\d)[-+](?![+-])", re.ASCII)


def _scan_slash_tokens_v80(text: str) -> list[tuple[int, str, bool, int, str]]:
    n, i, prev_ns, out = len(text), 0, "", []
    while i < n:
        ch = text[i]
        if (ch == "/" and prev_ns in _CLOSE_DELIMS_V80) or not (ch.isalnum() or ch in "_.$€£%+-/"):
            prev_ns, i = (prev_ns if _is_horiz_space_v80(ch) else ch), i + 1
            continue
        start = tok_end = next_i = i
        while i < n:
            c = text[i]
            if c.isalnum() or c in "_.$€£%,+-" or c in _UNICODE_NUM_SEPS_V80:
                i = tok_end = next_i = i + 1
            elif c == "/" or _is_horiz_space_v80(c):
                j = i
                while j < n and _is_horiz_space_v80(text[j]):
                    j += 1
                if j >= n or text[j] != "/":
                    next_i = j
                    break
                i = tok_end = j + 1
                while i < n and _is_horiz_space_v80(text[i]):
                    i += 1
                next_i = i
            else:
                next_i = i
                break
        out.append((start, text[start:tok_end], next_i > tok_end, next_i, text[next_i] if next_i < n else ""))
        prev_ns, i = text[tok_end - 1], next_i
    return out


def _needs_rhs_consume_v80(tok: str) -> bool:
    return bool(tok) and (
        tok[-1] in "+-/" or (all(c in "+-$€£%." for c in tok) and tok != "...")
        or ("/" in tok and bool(tail := tok.rsplit("/", 1)[-1].strip()) and all(c in "+-$€£%." for c in tail))
    )


def _consume_malformed_operand_v80(
    norm_txt: str, tokens: list[tuple[int, str, bool, int, str]], idx: int, cur_pos: int,
    rem_bad_close: dict[str, list[int]], pos_to_tok: list[int], span_end: dict[int, int],
    inner_span: dict[int, tuple[int, int]], skip_cm: list[dict[int, tuple[int, int, int]]],
    eof_span: dict[int, tuple[int, int]], unterm_cache: dict[int, int],
    nxt_sig: dict[str, list[int]], nxt_any: list[int], nxt_com: list[int], *, chain: bool = False,
) -> int:
    n_toks, n_txt = len(tokens), len(norm_txt)
    while idx < n_toks:
        while cur_pos < n_txt and _is_horiz_space_v80(norm_txt[cur_pos]):
            cur_pos += 1
        if cur_pos < n_txt and norm_txt[cur_pos] in _OPEN_TO_CLOSE_V80:
            if (u_end := unterm_cache.get(cur_pos)) is not None:
                return max(idx, pos_to_tok[min(u_end, n_txt)])
            closed_ok = False
            if (s_ent := span_end.get(cur_pos)) is not None:
                cur_pos, closed_ok = s_ent, True
            else:
                start_pos, want, cnt = cur_pos, _OPEN_TO_CLOSE_V80[norm_txt[cur_pos]], {")": 0, "]": 0, "}": 0}
                stack, cnt[want], cur_pos, hit_len1 = [[cur_pos, want, -1, 0]], 1, cur_pos + 1, False
                while cur_pos < n_txt and stack:
                    top_w = str(stack[-1][1])
                    jp = nxt_sig[top_w][cur_pos] if rem_bad_close[top_w][cur_pos] > 0 else nxt_any[cur_pos]
                    cur_pos = nxt_com[cur_pos] if (stack[-1][2] < 0 and nxt_com[cur_pos] < jp) else jp
                    if cur_pos >= n_txt or (gc := norm_txt[cur_pos]) in _LINE_BREAKS_V80:
                        break
                    if (
                        gc == "," and stack[-1][2] < 0 and cur_pos + 1 < n_txt
                        and _is_horiz_space_v80(norm_txt[cur_pos + 1])
                    ):
                        stack[-1][2] = cur_pos
                    if gc in _OPEN_TO_CLOSE_V80:
                        cm = (1 if cnt[")"] else 0) | (2 if cnt["]"] else 0) | (4 if cnt["}"] else 0)
                        if (ef := eof_span.get(cur_pos)) is not None and (cm & ef[1]) == 0:
                            stack[-1][3], cur_pos = stack[-1][3] | ef[1], ef[0]
                            break
                        sk_d = skip_cm[(_CLOSE_IDX_V80[top_w] << 3) | cm]
                        if cur_pos in sk_d or ((ie0 := inner_span.get(cur_pos)) is not None and (cm & ie0[1]) == 0):
                            chain, p_c, esc_acc, com_acc = [], cur_pos, 0, n_txt
                            while p_c < n_txt:
                                if (se_c := sk_d.get(p_c)) is not None:
                                    p_end, e_c, c_c = se_c
                                elif (ie_c := inner_span.get(p_c)) is not None and (cm & ie_c[1]) == 0:
                                    p_end, e_c, c_c = ie_c[0], ie_c[1], n_txt
                                else:
                                    break
                                p_nxt = nxt_sig[top_w][p_end] if rem_bad_close[top_w][p_end] > 0 else nxt_any[p_end]
                                c_edge = c_mid if ((c_mid := nxt_com[p_end]) < p_nxt and c_mid < c_c) else c_c
                                chain.append((p_c, e_c, c_edge))
                                esc_acc, com_acc, p_c = esc_acc | e_c, min(com_acc, c_edge), p_nxt
                            s_esc, s_com = 0, n_txt
                            for p_node, e_c, c_edge in reversed(chain):
                                s_esc, s_com = s_esc | e_c, min(s_com, c_edge)
                                sk_d[p_node] = (p_c, s_esc, s_com)
                            if stack[-1][2] < 0 and com_acc < n_txt:
                                stack[-1][2] = com_acc
                            stack[-1][3], cur_pos = stack[-1][3] | esc_acc, p_c
                            continue
                        cnt[(nw := _OPEN_TO_CLOSE_V80[gc])] += 1
                        stack.append([cur_pos, nw, -1, 0])
                    elif gc in _CLOSE_DELIMS_V80:
                        if gc == top_w or (rem_bad_close[top_w][cur_pos] == 0 and cnt[gc] > 0):
                            esc_u = 0
                            while stack[-1][1] != gc:
                                _, w_p, _, e_p = stack.pop()
                                cnt[str(w_p)], esc_u = cnt[str(w_p)] - 1, esc_u | int(e_p)
                            op_p, w_p, _, e_p = stack.pop()
                            cnt[str(w_p)], esc_tot = cnt[str(w_p)] - 1, int(e_p) | esc_u
                            span_end[int(op_p)], inner_span[int(op_p)] = cur_pos + 1, (cur_pos + 1, esc_tot)
                            if stack:
                                stack[-1][3] |= esc_tot
                        elif rem_bad_close[top_w][cur_pos] == 0:
                            if len(stack) == 1:
                                cur_pos, hit_len1 = cur_pos + 1, True
                                break
                            op_p, w_p, sep_p, e_p = stack.pop()
                            cnt[str(w_p)], esc_tot = cnt[str(w_p)] - 1, int(e_p) | _CLOSE_BIT_V80[gc]
                            unterm_cache[int(op_p)] = int(sep_p) if int(sep_p) >= 0 else cur_pos + 1
                            inner_span[int(op_p)], stack[-1][3] = (cur_pos + 1, esc_tot), stack[-1][3] | esc_tot
                    cur_pos += 1
                if stack:
                    suf_esc = 0
                    for op_p, _, sep_p, e_p in reversed(stack):
                        if not hit_len1:
                            suf_esc |= int(e_p)
                            eof_span[int(op_p)] = (cur_pos, suf_esc)
                        unterm_cache[int(op_p)] = int(sep_p) if int(sep_p) >= 0 else cur_pos
                    cur_pos = unterm_cache[start_pos]
                else:
                    closed_ok = True
            idx = max(idx, pos_to_tok[min(cur_pos, n_txt)])
            can_cont, is_grp = closed_ok, True
        else:
            if tokens[idx][0] != cur_pos:
                break
            _, sk_tok, _, cur_pos, _ = tokens[idx]
            idx += 1
            if _needs_rhs_consume_v80(sk_tok):
                continue
            can_cont, is_grp = not sk_tok.endswith((",", ".")), False
        if can_cont:
            while cur_pos < n_txt and _is_horiz_space_v80(norm_txt[cur_pos]):
                cur_pos += 1
            if cur_pos < n_txt and idx < n_toks:
                if (is_grp and norm_txt[cur_pos] == "{") or (
                    chain and norm_txt[cur_pos] in "+-" and tokens[idx][0] == cur_pos
                ):
                    continue
                if chain and (norm_txt[cur_pos] in _BIN_SYM_V80 or norm_txt[cur_pos] == "/"):
                    cur_pos += 1
                    continue
        break
    return idx


def _parse_atomic_num_v80(tok: str) -> list[str] | None:
    if tok.endswith("...") and not tok.endswith("...."):
        tok = tok[:-3]
    elif tok.endswith((",", ".")) and not tok.endswith((",,", "..", ".,", ",.")):
        tok = tok[:-1]
    if (val := _normalize_plain_rat_v80(tok)) is not None:
        return [val]
    if len(parts := _INFIX_PM_RE.split(tok)) > 1:
        parsed = [_normalize_plain_rat_v80(p) for p in parts]
        return [pv for pv in parsed if pv is not None] if all(pv is not None for pv in parsed) else None
    return None


def _is_malformed_rhs_start_v80(tok: str) -> bool:
    return bool(tok) and (
        "FRACBAD" in tok or (all(c in "+-$€£%." for c in tok) and tok != "...")
        or (not tok[0].isalpha() and any(c.isdigit() or c.isnumeric() for c in tok))
    )


def _build_delim_tables_v80(norm_txt: str, tokens: list[tuple[int, str, bool, int, str]]) -> tuple[Any, ...]:
    """Single O(N) pass: delimiter map, bad-char flags & prefix sum, next event tables, rem bad closes."""
    n_txt, n_toks = len(norm_txt), len(tokens)
    pos_to_tok, t_idx = [0] * (n_txt + 1), 0
    for pos in range(n_txt + 1):
        while t_idx < n_toks and tokens[t_idx][0] < pos:
            t_idx += 1
        pos_to_tok[pos] = t_idx
    match_close, bad_at, stack, bad_brace_ops = {}, [0] * n_txt, [], []
    prev_ns, prev_ns_i, last_closed_op = "", -1, -1
    def _flush_bad(idx_b: int) -> None:
        for op_i, _ in stack:
            bad_at[op_i] = 1
        stack.clear()
        bad_at[idx_b] = 1
    for i, ch in enumerate(norm_txt):
        if ch in _OPEN_TO_CLOSE_V80:
            if ch == "{" and (prev_ns == "}" or last_closed_op >= 0):
                bad_at[i] = 1
                if last_closed_op >= 0:
                    bad_at[last_closed_op] = 1
                    bad_brace_ops.append(last_closed_op)
                bad_brace_ops.append(i)
            stack.append((i, _OPEN_TO_CLOSE_V80[ch]))
        elif ch in _CLOSE_DELIMS_V80:
            if prev_ns in _BIN_SYM_V80 or prev_ns in "+-/":
                bad_at[prev_ns_i] = 1
            if stack and stack[-1][1] == ch:
                op_i, _ = stack.pop()
                match_close[op_i], last_closed_op = i, op_i
                bad_at[op_i] = 1 if pos_to_tok[op_i + 1] == pos_to_tok[i] else bad_at[op_i]
            else:
                if ch == "}" and prev_ns in _CLOSE_DELIMS_V80 and last_closed_op >= 0:
                    bad_at[last_closed_op] = 1
                    bad_brace_ops.append(last_closed_op)
                _flush_bad(i)
                last_closed_op = -1
        elif ch in _LINE_BREAKS_V80:
            _flush_bad(i)
        elif ch in _BIN_SYM_V80:
            bad_at[i] = int(not (prev_ns.isalnum() or prev_ns in _CLOSE_DELIMS_V80 or prev_ns == "%"))
        elif ch == ",":
            ok_c = 0 < i < n_txt - 1 and norm_txt[i - 1].isascii() and norm_txt[i - 1].isdigit()
            bad_at[i] = int(not (ok_c and norm_txt[i + 1].isascii() and norm_txt[i + 1].isdigit()))
        elif not (ch.isalnum() or ch in "_.$€£%+-/" or _is_horiz_space_v80(ch)):
            bad_at[i] = 1
        if not _is_horiz_space_v80(ch):
            last_closed_op, prev_ns, prev_ns_i = (last_closed_op if ch in _CLOSE_DELIMS_V80 else -1), ch, i
    for op_i, _ in stack:
        bad_at[op_i] = 1
    pref_bad = [0, *accumulate(bad_at)]
    next_ns_idx, nxt_i, cur_any, cur_com = [n_txt] * n_txt, n_txt, n_txt, n_txt
    rem_bad_close, rem_cnt = {c: [0] * (n_txt + 1) for c in _CLOSE_DELIMS_V80}, {c: 0 for c in _CLOSE_DELIMS_V80}
    nxt_sig, cur_sig = {c: [n_txt] * (n_txt + 1) for c in _CLOSE_DELIMS_V80}, {c: n_txt for c in _CLOSE_DELIMS_V80}
    nxt_any, nxt_com = [n_txt] * (n_txt + 1), [n_txt] * (n_txt + 1)
    for i in range(n_txt - 1, -1, -1):
        ch_r = norm_txt[i]
        next_ns_idx[i], nxt_i = nxt_i, (nxt_i if _is_horiz_space_v80(ch_r) else i)
        if ch_r in _LINE_BREAKS_V80 or ch_r in _OPEN_TO_CLOSE_V80:
            if ch_r in _LINE_BREAKS_V80:
                rem_cnt[")"] = rem_cnt["]"] = rem_cnt["}"] = 0
            cur_sig[")"] = cur_sig["]"] = cur_sig["}"] = cur_any = i
        elif ch_r in _CLOSE_DELIMS_V80:
            cur_sig[ch_r] = cur_any = i
        cur_com = i if (ch_r == "," and i + 1 < n_txt and _is_horiz_space_v80(norm_txt[i + 1])) else cur_com
        for c in _CLOSE_DELIMS_V80:
            rem_bad_close[c][i], nxt_sig[c][i] = rem_cnt[c], cur_sig[c]
        nxt_any[i], nxt_com[i] = cur_any, cur_com
        if bad_at[i] and ch_r in _CLOSE_DELIMS_V80:
            rem_cnt[ch_r] += 1
    tok_prev_ns, last_ns, pos = [], "", 0
    for t_start, _, _, _, _ in tokens:
        while pos < t_start:
            last_ns, pos = (last_ns if _is_horiz_space_v80(norm_txt[pos]) else norm_txt[pos]), pos + 1
        tok_prev_ns.append(last_ns)
    return (match_close, bad_at, pref_bad, next_ns_idx, pos_to_tok, tok_prev_ns,
            rem_bad_close, nxt_sig, nxt_any, nxt_com, bad_brace_ops)


def _extract_fallback_numbers_v80(text: str) -> list[tuple[int, str]]:
    """Linear-time O(N) atomic numeric-expression scanner (rejects malformed spans without substring leakage)."""
    tokens = _scan_slash_tokens_v80(norm_txt := _replace_bounded_fracs_v80(text))
    n_toks, n_txt = len(tokens), len(norm_txt)
    (match_close, bad_at, pref_bad, next_ns_idx, pos_to_tok, tok_prev_ns,
     rem_bad_close, nxt_sig, nxt_any, nxt_com, bad_brace_ops) = _build_delim_tables_v80(norm_txt, tokens)
    parsed_all: list[list[str] | None] = [None] * n_toks
    valid_rhs, bad_jump, suf_bad, suf_mal = (
        [False] * n_toks, [None] * n_toks, [0] * (n_toks + 1), [0] * (n_toks + 1),  # type: ignore[var-annotated]
    )
    group_bad_jump: dict[int, tuple[int, int]] = {}
    def _group_ok(op: int) -> bool:
        if op in group_bad_jump or (cl := match_close.get(op)) is None or pref_bad[cl] != pref_bad[op + 1]:
            return False
        aft, t_lo, t_hi = next_ns_idx[cl], pos_to_tok[op + 1], pos_to_tok[cl]
        return (
            not (aft < n_txt and (norm_txt[aft] == "{" or (norm_txt[aft] in _CLOSE_DELIMS_V80 and bad_at[aft])))
            and t_lo < t_hi and (suf_bad[t_lo] - suf_bad[t_hi]) == 0
            and (tokens[t_lo][1] not in ("+", "-") or valid_rhs[t_lo]) and tokens[t_hi - 1][1] not in ("+", "-")
        )
    def _is_zero_denom(pos: int) -> bool:
        wrapped = False
        while pos < n_txt:
            if norm_txt[pos] in "+-" and pos + 1 < n_txt and norm_txt[pos + 1] in _OPEN_TO_CLOSE_V80:
                pos += 1
            if norm_txt[pos] not in _OPEN_TO_CLOSE_V80:
                break
            if not _group_ok(pos):
                return False
            cl, in_p = match_close[pos], next_ns_idx[pos]
            in_g = in_p + int(norm_txt[in_p] in "+-" and in_p + 1 < cl and norm_txt[in_p + 1] in _OPEN_TO_CLOSE_V80)
            if norm_txt[in_g] in _OPEN_TO_CLOSE_V80:
                if next_ns_idx[match_close[in_g]] != cl:
                    return False
            elif pos_to_tok[cl] - pos_to_tok[pos + 1] != 1:
                return False
            pos, wrapped = in_g, True
        return (
            (tr := pos_to_tok[pos]) < n_toks and tokens[tr][0] == pos and bool(pv := parsed_all[tr])
            and (pv == ["0"] if wrapped else pv[0] == "0")
        )
    def _rhs_bj(pos: int, close_bad: bool = False, div: bool = False) -> tuple[int, int] | None:
        if pos >= n_txt or norm_txt[pos] in _END_OP_V80 or (close_bad and norm_txt[pos] in _CLOSE_DELIMS_V80):
            return (pos_to_tok[pos], pos)
        if norm_txt[pos] in _OPEN_TO_CLOSE_V80:
            return group_bad_jump[pos] if pos in group_bad_jump else (
                (pos_to_tok[pos + 1], pos) if (not _group_ok(pos) or (div and _is_zero_denom(pos))) else None
            )
        if norm_txt[pos] in _BIN_SYM_V80:
            return (pos_to_tok[pos + 1], next_ns_idx[pos])
        if (tr := pos_to_tok[pos]) < n_toks and tokens[tr][0] == pos:
            rt = tokens[tr][1]
            if (not valid_rhs[tr] and (_is_malformed_rhs_start_v80(rt) or _needs_rhs_consume_v80(rt))) or (
                div and _is_zero_denom(pos)
            ):
                return bad_jump[tr] if bad_jump[tr] is not None else (tr, pos)
        return None
    def _op_tok_bj(t_op: int, op_pos: int) -> tuple[int, int] | None:
        _, op_t, op_sp, op_ni, op_ch = tokens[t_op]
        if op_t in ("+", "-", "+,", "-,"):
            return _rhs_bj(op_ni) if len(op_t) == 1 else (t_op + 1, op_pos)
        if len(op_t) >= 2 and op_t[0] in "+-":
            if op_t[1] in "+-":
                if all(c in "+-" for c in op_t):
                    if op_ch in _OPEN_TO_CLOSE_V80 or (
                        op_sp and t_op + 1 < n_toks and tokens[t_op + 1][0] == op_ni
                        and (valid_rhs[t_op + 1] or _is_malformed_rhs_start_v80(tokens[t_op + 1][1]))
                    ):
                        return (pos_to_tok[op_ni + 1] if op_ch in _OPEN_TO_CLOSE_V80 else t_op + 1, op_ni)
                elif _is_malformed_rhs_start_v80(op_t):
                    return (t_op, op_pos)
            elif bad_jump[t_op] is not None:
                return bad_jump[t_op]
            elif not valid_rhs[t_op] and (_is_malformed_rhs_start_v80(op_t) or _needs_rhs_consume_v80(op_t)):
                return (t_op, op_pos)
        return None
    def _check_group_rhs(op: int) -> None:
        if (aft_cl := next_ns_idx[match_close[op]]) >= n_txt:
            return
        ch_a = norm_txt[aft_cl]
        is_op_a = ch_a in _BIN_SYM_V80 or ch_a == "/"
        is_pm_a = ch_a in "+-" and (t_op := pos_to_tok[aft_cl]) < n_toks and tokens[t_op][0] == aft_cl
        bj = (
            _rhs_bj(next_ns_idx[aft_cl], True, ch_a in "/÷") if is_op_a
            else _op_tok_bj(t_op, aft_cl) if is_pm_a
            else (group_bad_jump.get(aft_cl) if ch_a == "{" else None)
        )
        t_lo, t_hi = pos_to_tok[op + 1], pos_to_tok[match_close[op]]
        if bj is None and (is_op_a or is_pm_a) and t_lo < t_hi and (
            (suf_mal[t_lo] - suf_mal[t_hi]) > 0 or tokens[t_hi - 1][1] in ("+", "-")
        ):
            bj = (t_lo, op)
        if bj is not None:
            group_bad_jump[op] = bj
            if t_lo < t_hi:
                parsed_all[t_lo], valid_rhs[t_lo], bad_jump[t_lo] = None, False, bj
    matched_ops_desc, g_idx = [p for p in range(n_txt - 1, -1, -1) if p in match_close], 0
    for k in range(n_toks - 1, -1, -1):
        while g_idx < len(matched_ops_desc) and matched_ops_desc[g_idx] > tokens[k][0]:
            _check_group_rhs(matched_ops_desc[g_idx])
            g_idx += 1
        _, raw_k, had_sp_k, next_i_k, nxt_ch_k = tokens[k]
        in_grp_ok = False
        if len(raw_k) == 1 and raw_k in "+-":
            if not had_sp_k and nxt_ch_k in _OPEN_TO_CLOSE_V80:
                if _group_ok(next_i_k):
                    valid_rhs[k] = in_grp_ok = True
                else:
                    bad_jump[k] = group_bad_jump.get(next_i_k, (pos_to_tok[next_i_k + 1], next_i_k))
            else:
                nxt_bin = k + 1 < n_toks and tokens[k + 1][1] in ("+", "-") and not valid_rhs[k + 1]
                in_grp_ok = (
                    tok_prev_ns[k] not in _OPEN_TO_CLOSE_V80 and tok_prev_ns[k] not in _BIN_SYM_V80
                    and nxt_ch_k not in _CLOSE_DELIMS_V80 and not nxt_bin
                    and (nxt_ch_k not in _OPEN_TO_CLOSE_V80 or _group_ok(next_i_k))
                )
        elif any(ch.isascii() and ch.isdigit() for ch in raw_k) or "FRACBAD" in raw_k:
            tok_k = raw_k
            if len(raw_k) >= 2 and raw_k[-1] in "+-" and raw_k[-2].isascii() and raw_k[-2].isdigit() and bool(nxt_ch_k):
                has_adj = had_sp_k and k + 1 < n_toks and tokens[k + 1][0] == next_i_k
                if (nxt_ch_k in _OPEN_TO_CLOSE_V80 and _group_ok(next_i_k)) or (has_adj and valid_rhs[k + 1]):
                    tok_k = raw_k[:-1]
                elif nxt_ch_k in _OPEN_TO_CLOSE_V80 and next_i_k in group_bad_jump:
                    bad_jump[k] = group_bad_jump[next_i_k]
                elif has_adj and bad_jump[k + 1] is not None:
                    bad_jump[k] = bad_jump[k + 1]
            if (p_vals := _parse_atomic_num_v80(tok_k)) is None:
                if bad_jump[k] is None:
                    if _needs_rhs_consume_v80(raw_k):
                        bad_jump[k] = (k + 1, next_i_k)
                    elif (not raw_k[0].isalpha() or "FRACBAD" in raw_k) and not raw_k.endswith((",", ".")):
                        if nxt_ch_k in _BIN_SYM_V80:
                            bad_jump[k] = (k + 1, next_ns_idx[next_i_k])
                        elif nxt_ch_k in "+-" and had_sp_k and k + 1 < n_toks and tokens[k + 1][0] == next_i_k:
                            bad_jump[k] = (k + 1, next_i_k)
            else:
                plain_k = tok_k == raw_k and not raw_k.endswith((",", "."))
                bj_sep = (
                    _op_tok_bj(k + 1, next_i_k)
                    if (plain_k and had_sp_k and k + 1 < n_toks and tokens[k + 1][0] == next_i_k)
                    else (
                        _rhs_bj(next_ns_idx[next_i_k], True, nxt_ch_k == "÷")
                        if plain_k and nxt_ch_k in _BIN_SYM_V80 else None
                    )
                )
                if bj_sep is not None:
                    bad_jump[k] = bj_sep
                else:
                    parsed_all[k], valid_rhs[k], p_ns = p_vals, True, tok_prev_ns[k]
                    in_grp_ok = (not raw_k.endswith((",", "."))) and (
                        p_ns in _OPEN_TO_CLOSE_V80 or p_ns in "+-/" or p_ns in _BIN_SYM_V80
                        or (raw_k[0] in "+-" and (p_ns.isdigit() or p_ns in _CLOSE_DELIMS_V80 or p_ns == "%"))
                    )
        elif any(ch.isdigit() or ch.isnumeric() for ch in raw_k) and _needs_rhs_consume_v80(raw_k):
            bad_jump[k] = (k + 1, next_i_k)
        suf_bad[k] = suf_bad[k + 1] + int(not in_grp_ok)
        is_mal_k = bad_jump[k] is not None or (
            not (len(raw_k) == 1 and raw_k in "+-") and not valid_rhs[k] and _is_malformed_rhs_start_v80(raw_k)
        )
        suf_mal[k] = suf_mal[k + 1] + int(is_mal_k)
    for op_rem in matched_ops_desc[g_idx:]:
        _check_group_rhs(op_rem)

    for op_b in bad_brace_ops:
        t_lo, cl_b = pos_to_tok[op_b + 1], match_close.get(op_b)
        if (t_lo < pos_to_tok[cl_b]) if cl_b is not None else (
            t_lo < n_toks and pref_bad[tokens[t_lo][0]] == pref_bad[op_b + 1]
        ):
            parsed_all[t_lo] = None
            bad_jump[t_lo] = (t_lo, op_b) if (bad_jump[t_lo] is None or bad_jump[t_lo][1] < op_b) else bad_jump[t_lo]
    out, span_end = [], {op: cl + 1 for op, cl in match_close.items()}
    inner_span = {op: (cl + 1, 0) for op, cl in match_close.items()}
    skip_cm, eof_span, unterm_cache, idx = [{} for _ in range(24)], {}, {}, 0  # type: ignore[var-annotated]
    while idx < n_toks:
        if (pv_list := parsed_all[idx]) is not None:
            out.extend((tokens[idx][0], pv) for pv in pv_list)
            idx += 1
        elif (bj := bad_jump[idx]) is not None:
            idx = _consume_malformed_operand_v80(
                norm_txt, tokens, bj[0], bj[1], rem_bad_close, pos_to_tok, span_end, inner_span,
                skip_cm, eof_span, unterm_cache, nxt_sig, nxt_any, nxt_com, chain=True,
            )
        else:
            idx += 1
    return out
