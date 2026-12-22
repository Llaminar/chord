# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Canonical LaTeX normalization, exact rational parsing, safe AST & symbolic math equivalence."""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections.abc import Callable, Sequence
from fractions import Fraction

_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf|operatorname|mbox)\{([^{}]*)\}")
_LATEX_SPACE_RE = re.compile(r"\\(?:,|;|!|:|quad|qquad|left|right)\b|\\[,;!:]")
_SHORTHAND_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])")
_SHORTHAND_SQRT_RE = re.compile(r"\\sqrt\s*([0-9a-zA-Z])")
_MIXED_LATEX_FRAC_RE = re.compile(r"(?<![A-Za-z0-9_])([-+]?)(\d+)\s*\\frac\{(\d+)\}\{(\d+)\}")
_MIXED_ASCII_FRAC_RE = re.compile(r"(?<![A-Za-z0-9_./])([-+]?)(\d+)\s+(\d+)/(\d+)(?![A-Za-z0-9_./])")
_FORBIDDEN_MATH_WORDS: frozenset[str] = frozenset({"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"})
_SAFE_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "ln": math.log,
}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}
_MAX_DIGIT_RUN = 1000
_SCI_RATIONAL_RE = re.compile(r"([-+]?(?:\d+(?:\.\d+)?|\.\d+))[eE]([-+]?\d+)")


def read_brace_group_v80(text: str, pos: int) -> tuple[str | None, int]:
    """Read a balanced ``{...}`` group starting at ``pos`` (ignoring escaped braces)."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n or text[pos] != "{":
        return None, pos
    depth = 0
    start = pos + 1
    idx = pos
    while idx < n:
        ch = text[idx]
        if ch == "\\" and idx + 1 < n:
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx], idx + 1
        idx += 1
    return None, pos


def _check_balanced_slice_v80(s: str, start: int, end: int) -> bool:
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    idx = start
    while idx < end:
        ch = s[idx]
        if ch == "\\" and idx + 1 < end:
            idx += 2
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        idx += 1
    return not stack


def _is_delimited_interval_or_tuple_v80(s: str) -> bool:
    """True for unbroken ``(a, b)`` / ``[a, b)`` / ``(a, b]`` / ``[a, b]`` with >=2 top-level comma items."""
    return (
        len(s) >= 3
        and s[0] in "(["
        and s[-1] in ")]"
        and _check_balanced_slice_v80(s, 1, len(s) - 1)
        and len(_split_top_level_commas_v80(s[1:-1])) >= 2
    )


def _is_delimited_set_v80(s: str) -> bool:
    return len(s) >= 3 and s[0] == "{" and s[-1] == "}" and _check_balanced_slice_v80(s, 1, len(s) - 1)


def _has_balanced_delims_v80(s: str) -> bool:
    """Reject unbalanced ``()``/``{}`` (allowing valid half-open intervals ``[a, b)`` / ``(a, b]``)."""
    return _is_delimited_interval_or_tuple_v80(s) or _check_balanced_slice_v80(s, 0, len(s))


def _replace_latex_binary_v80(expr: str, cmds: Sequence[str], fmt: Callable[[str, str], str]) -> str:
    cur = expr
    for _ in range(16):
        changed = False
        for cmd in cmds:
            pos = cur.find(cmd)
            while pos != -1:
                after = pos + len(cmd)
                if after < len(cur) and cur[after].isalpha():
                    pos = cur.find(cmd, after)
                    continue
                arg1, p1 = read_brace_group_v80(cur, after)
                arg2, p2 = read_brace_group_v80(cur, p1) if arg1 is not None else (None, p1)
                if arg1 is not None and arg2 is not None:
                    cur = cur[:pos] + fmt(arg1, arg2) + cur[p2:]
                    changed = True
                    break
                pos = cur.find(cmd, after)
            if changed:
                break
        if not changed:
            break
    return cur


def _replace_latex_sqrt_v80(expr: str) -> str:
    cur = expr
    for _ in range(16):
        pos = cur.find("\\sqrt")
        if pos == -1:
            break
        after = pos + 5
        if after < len(cur) and cur[after].isalpha():
            break
        n_root: str | None = None
        scan = after
        while scan < len(cur) and cur[scan].isspace():
            scan += 1
        if scan < len(cur) and cur[scan] == "[":
            rb = cur.find("]", scan + 1)
            if rb != -1:
                n_root = cur[scan + 1 : rb].strip()
                scan = rb + 1
        arg, p_end = read_brace_group_v80(cur, scan)
        if arg is None:
            break
        rep = f"(({arg})**(1/({n_root})))" if n_root else f"sqrt({arg})"
        cur = cur[:pos] + rep + cur[p_end:]
    return cur


def _split_top_level_commas_v80(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return parts


def _expand_mixed_numbers_v80(s: str) -> str:
    """Convert mixed fractions ``2\\frac{1}{2}`` & ``2 1/2`` to explicit sums BEFORE space removal."""

    def _fmt_mix(m: re.Match[str]) -> str:
        sign, whole, num, den = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"({sign}({whole}+({num})/({den})))"

    out = _MIXED_LATEX_FRAC_RE.sub(_fmt_mix, s)
    return _MIXED_ASCII_FRAC_RE.sub(_fmt_mix, out)


def normalize_math_expr_v80(expr: str) -> str:
    """Canonicalize LaTeX/numeric math answer string (preserving intervals, sets, & tuples)."""
    s = str(expr).strip()
    s = s.replace("\\[", "").replace("\\]", "").replace("\\(", "").replace("\\)", "")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = s.replace("$", "").replace("\\%", "%").replace("\\$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("\\div", "/")
    s = _LATEX_SPACE_RE.sub("", s)
    for _ in range(4):
        nxt = _TEXT_WRAP_RE.sub(r"\1", s)
        if nxt == s:
            break
        s = nxt
    s = _SHORTHAND_FRAC_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_SQRT_RE.sub(r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.endswith("."):
        s = s[:-1].strip()
    # Strip thousands commas ONLY outside bracketed tuples/intervals/sets like `(1,234)`
    if not (_is_delimited_interval_or_tuple_v80(s) or _is_delimited_set_v80(s)):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")" and _check_balanced_slice_v80(s, 1, len(s) - 1):
        inner = s[1:-1].strip()
        if len(_split_top_level_commas_v80(inner)) > 1:
            break
        s = inner
    return s


def try_parse_exact_rational_v80(expr: str) -> Fraction | None:
    """Parse canonical integer, decimal, sci-notation, mixed fraction, or fraction into ``Fraction``."""
    s = normalize_math_expr_v80(expr)
    if not s or not _has_balanced_delims_v80(s) or s.lower() in _FORBIDDEN_MATH_WORDS:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    for pat in (_MIXED_LATEX_FRAC_RE, _MIXED_ASCII_FRAC_RE):
        m_mix = pat.fullmatch(s)
        if m_mix is not None:
            if any(len(m_mix.group(i)) > _MAX_DIGIT_RUN for i in (2, 3, 4)):
                return None
            try:
                den = int(m_mix.group(4))
                val = None if den == 0 else Fraction(int(m_mix.group(2))) + Fraction(int(m_mix.group(3)), den)
            except (ValueError, ZeroDivisionError):
                return None
            return None if val is None else (-val if m_mix.group(1) == "-" else val)
    compact = _replace_latex_binary_v80(s.replace(" ", ""), ("\\frac",), lambda a, b: f"{a}/{b}")
    if len(compact) > _MAX_DIGIT_RUN:
        return None
    m_sci = _SCI_RATIONAL_RE.fullmatch(compact)
    if m_sci is not None:
        try:
            return Fraction(compact) if abs(int(m_sci.group(2))) <= 100 else None
        except ValueError:
            return None
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", compact):
        try:
            return Fraction(compact)
        except ValueError:
            return None
    m_frac = re.fullmatch(r"([-+]?(?:\d+(?:\.\d+)?|\.\d+))/([-+]?(?:\d+(?:\.\d+)?|\.\d+))", compact)
    if m_frac is not None:
        try:
            denom = Fraction(m_frac.group(2))
            return None if denom == 0 else Fraction(m_frac.group(1)) / denom
        except ValueError:
            return None
    return None


def _safe_pow_real_v80(left: float, right: float) -> float:
    """Real-valued exponentiation rejecting overflow, NaN, and complex results (`P1.7`)."""
    if abs(right) > 64.0:
        raise ValueError("Exponent cap exceeded")
    if left < 0.0:
        # Support exact real odd integer roots like (-8)**(1/3) = -2.0
        inv = 1.0 / right if abs(right) > 1.0e-12 else 0.0
        inv_round = round(inv)
        if abs(right - round(right)) < 1.0e-12:
            res = left ** int(round(right))
        elif inv_round != 0 and (inv_round % 2 == 1) and abs(inv - inv_round) < 1.0e-9:
            res = -((-left) ** (1.0 / float(inv_round)))
        else:
            raise ValueError("Negative base with non-real fractional exponent")
    else:
        res = left**right
    if isinstance(res, complex) or not math.isfinite(float(res)):
        raise ValueError("Non-finite or complex power result")
    return float(res)


def _eval_safe_ast_v80(node: ast.AST, env: dict[str, float], depth: int = 0) -> float:
    if depth > 24:
        raise ValueError("Expression nesting too deep")
    if isinstance(node, ast.Expression):
        return _eval_safe_ast_v80(node.body, env, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and type(node.value) is not bool:
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("Non-finite numeric literal")
        return val
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_safe_ast_v80(node.operand, env, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_safe_ast_v80(node.left, env, depth + 1)
        right = _eval_safe_ast_v80(node.right, env, depth + 1)
        if isinstance(node.op, ast.Add):
            out = left + right
        elif isinstance(node.op, ast.Sub):
            out = left - right
        elif isinstance(node.op, ast.Mult):
            out = left * right
        elif isinstance(node.op, ast.Div):
            if abs(right) < 1.0e-15:
                raise ValueError("Division by zero")
            out = left / right
        elif isinstance(node.op, ast.Pow):
            out = _safe_pow_real_v80(left, right)
        else:
            raise ValueError("Unsupported binary operator")
        if not math.isfinite(out):
            raise ValueError("Non-finite arithmetic result")
        return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Safe math function requires 1 positional arg")
        arg_v = _eval_safe_ast_v80(node.args[0], env, depth + 1)
        out = float(_SAFE_FUNCS[node.func.id](arg_v))
        if not math.isfinite(out):
            raise ValueError("Non-finite function result")
        return out
    raise ValueError("Unsupported AST node")


def _latex_to_ast_str_v80(expr: str) -> str | None:
    s = normalize_math_expr_v80(expr)
    if not s or not _has_balanced_delims_v80(s) or s.lower() in _FORBIDDEN_MATH_WORDS:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    s = _expand_mixed_numbers_v80(s)
    s = _replace_latex_binary_v80(s, ("\\frac",), lambda a, b: f"(({a})/({b}))")
    s = _replace_latex_sqrt_v80(s)
    s = s.replace("\\pi", "pi").replace("\\sin", "sin").replace("\\cos", "cos").replace("\\tan", "tan")
    s = s.replace("\\ln", "ln").replace("\\log", "log")
    s = s.replace("{", "(").replace("}", ")").replace("^", "**").replace(" ", "")
    # Implicit multiplication (preserving scientific notation like `1e-3`, `2.5E+4`!)
    s = re.sub(r"(\d)(?![eE][+-]?\d)(pi|sqrt|sin|cos|tan|log|ln|[A-Za-z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d|pi|sqrt|[A-Za-z]|\()", r"\1*\2", s)
    s = re.sub(r"(pi)(\d|\()", r"\1*\2", s)
    return None if (not s or "\\" in s) else s


def try_eval_math_float_v80(expr: str) -> float | None:
    """Safely evaluate normalized LaTeX/arithmetic expression to a finite float (ZERO ``eval``)."""
    s = _latex_to_ast_str_v80(expr)
    if s is None:
        return None
    try:
        tree = ast.parse(s, mode="eval")
        val = _eval_safe_ast_v80(tree, dict(_SAFE_CONSTS))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return val if math.isfinite(val) else None


def _poly_trim_v80(coeffs: list[Fraction]) -> list[Fraction]:
    while len(coeffs) > 1 and coeffs[-1] == 0:
        coeffs.pop()
    return coeffs


def _poly_mul_v80(lp: list[Fraction], rp: list[Fraction]) -> list[Fraction] | None:
    if (len(lp) - 1) + (len(rp) - 1) > 24:
        return None
    out = [Fraction(0)] * (len(lp) + len(rp) - 1)
    for i, ci in enumerate(lp):
        for j, cj in enumerate(rp):
            out[i + j] += ci * cj
    return _poly_trim_v80(out)


def _eval_poly_ast_v80(node: ast.AST, var: str, depth: int = 0) -> list[Fraction] | None:
    """Exact rational polynomial expansion in ``var`` (sound algebraic equality, degree <= 24)."""
    if depth > 24:
        return None
    if isinstance(node, ast.Expression):
        return _eval_poly_ast_v80(node.body, var, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and type(node.value) is not bool:
        if isinstance(node.value, float) and not (math.isfinite(node.value) and abs(node.value) <= 1.0e15):
            return None
        return [Fraction(str(node.value))]
    if isinstance(node, ast.Name) and node.id == var:
        return [Fraction(0), Fraction(1)]
    if isinstance(node, ast.UnaryOp):
        sub = _eval_poly_ast_v80(node.operand, var, depth + 1)
        if sub is None:
            return None
        return sub if isinstance(node.op, ast.UAdd) else ([-c for c in sub] if isinstance(node.op, ast.USub) else None)
    if isinstance(node, ast.BinOp):
        lp, rp = _eval_poly_ast_v80(node.left, var, depth + 1), _eval_poly_ast_v80(node.right, var, depth + 1)
        if lp is None or rp is None:
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sgn = 1 if isinstance(node.op, ast.Add) else -1
            out = [
                (lp[i] if i < len(lp) else Fraction(0)) + sgn * (rp[i] if i < len(rp) else Fraction(0))
                for i in range(max(len(lp), len(rp)))
            ]
            return _poly_trim_v80(out)
        if isinstance(node.op, ast.Mult):
            return _poly_mul_v80(lp, rp)
        if isinstance(node.op, ast.Div) and len(rp) == 1 and rp[0] != 0:
            return _poly_trim_v80([c / rp[0] for c in lp])
        if isinstance(node.op, ast.Pow) and len(rp) == 1 and rp[0].denominator == 1 and 0 <= int(rp[0].numerator) <= 12:
            res: list[Fraction] | None = [Fraction(1)]
            for _ in range(int(rp[0].numerator)):
                res = _poly_mul_v80(res, lp) if res is not None else None
            return res
    return None


def _is_constant_ast_v80(norm_expr: str) -> bool:
    s = _latex_to_ast_str_v80(norm_expr)
    if s is None:
        return False
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError):
        return False
    reserved = set(_SAFE_CONSTS) | set(_SAFE_FUNCS)
    return not any(isinstance(n, ast.Name) and n.id not in reserved for n in ast.walk(tree))


def _try_symbolic_univariate_equal_v80(p_expr: str, g_expr: str, *, rel_tol: float, abs_tol: float) -> bool:
    """Exact rational polynomial equality + expression-seeded sampling for non-polynomial univariate expressions."""
    ps, gs = _latex_to_ast_str_v80(p_expr), _latex_to_ast_str_v80(g_expr)
    if ps is None or gs is None:
        return False
    try:
        pt, gt = ast.parse(ps, mode="eval"), ast.parse(gs, mode="eval")
    except (SyntaxError, ValueError):
        return False
    reserved = set(_SAFE_CONSTS) | set(_SAFE_FUNCS)
    p_vars = {n.id for n in ast.walk(pt) if isinstance(n, ast.Name) and n.id not in reserved}
    g_vars = {n.id for n in ast.walk(gt) if isinstance(n, ast.Name) and n.id not in reserved}
    if len(p_vars) != 1 or p_vars != g_vars:
        return False
    var = next(iter(p_vars))
    p_poly, g_poly = _eval_poly_ast_v80(pt, var), _eval_poly_ast_v80(gt, var)
    if p_poly is not None and g_poly is not None:
        return p_poly == g_poly
    digest = hashlib.sha256(f"{ps}|{gs}".encode()).digest()
    test_pts = [
        ((-1.0 if (digest[i] & 1) else 1.0) * (0.23 + float(int.from_bytes(digest[i : i + 2], "big")) / 9000.0))
        for i in range(0, 24, 2)
    ]
    matched = 0
    for x_val in test_pts:
        env = {**_SAFE_CONSTS, var: x_val}
        try:
            pv = _eval_safe_ast_v80(pt, env)
            gv = _eval_safe_ast_v80(gt, env)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            continue
        if not math.isclose(pv, gv, rel_tol=rel_tol, abs_tol=abs_tol):
            return False
        matched += 1
    return matched >= 8


def _is_undefined_or_malformed_v80(norm_expr: str) -> bool:
    low = norm_expr.replace(" ", "").lower()
    if not low or low in _FORBIDDEN_MATH_WORDS or not _has_balanced_delims_v80(norm_expr):
        return True
    # Explicitly reject division-by-zero forms like `1/0` or `\frac{1}{0}`
    if re.search(r"/\s*0+(?:\.0+)?(?![0-9.])|\\frac\{[^{}]*\}\{\s*0+(?:\.0+)?\s*\}", norm_expr):
        return True
    return False


def gsm8k_answers_equal_v80(
    pred: str | None,
    gold: str | None,
    *,
    rel_tol: float = 1.0e-6,
    abs_tol: float = 1.0e-6,
) -> bool:
    """Return True iff predicted and gold GSM8K numeric answers are mathematically equal."""
    if pred is None or gold is None:
        return False
    p_frac = try_parse_exact_rational_v80(pred)
    g_frac = try_parse_exact_rational_v80(gold)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac
    p_flt = try_eval_math_float_v80(pred)
    g_flt = try_eval_math_float_v80(gold)
    if p_flt is not None and g_flt is not None:
        return math.isclose(p_flt, g_flt, rel_tol=rel_tol, abs_tol=abs_tol)
    return False


def math500_answers_equal_v80(
    pred: str | None,
    gold: str | None,
    *,
    rel_tol: float = 1.0e-6,
    abs_tol: float = 1.0e-6,
) -> bool:
    """Return True iff predicted and gold MATH-500 expressions match canonically or algebraically."""
    if pred is None or gold is None:
        return False
    p_norm = normalize_math_expr_v80(pred)
    g_norm = normalize_math_expr_v80(gold)
    if _is_undefined_or_malformed_v80(p_norm) or _is_undefined_or_malformed_v80(g_norm):
        return False

    # Sets `{a, b}`: order-insensitive element matching (only unbroken `{...}`)
    if _is_delimited_set_v80(p_norm) and _is_delimited_set_v80(g_norm):
        p_el = _split_top_level_commas_v80(p_norm[1:-1])
        g_el = _split_top_level_commas_v80(g_norm[1:-1])
        if len(p_el) != len(g_el):
            return False
        used = [False] * len(g_el)
        for pe in p_el:
            found = False
            for j, ge in enumerate(g_el):
                if (not used[j]) and math500_answers_equal_v80(pe, ge, rel_tol=rel_tol, abs_tol=abs_tol):
                    used[j] = True
                    found = True
                    break
            if not found:
                return False
        return True

    # Bracketed intervals / tuples `[a, b)`, `(a, b)`: require unbroken outer enclosure & top-level comma!
    p_int = _is_delimited_interval_or_tuple_v80(p_norm)
    g_int = _is_delimited_interval_or_tuple_v80(g_norm)
    if p_int or g_int:
        if p_int and g_int:
            if p_norm[0] != g_norm[0] or p_norm[-1] != g_norm[-1]:
                return False
            p_el = _split_top_level_commas_v80(p_norm[1:-1])
            g_el = _split_top_level_commas_v80(g_norm[1:-1])
            return len(p_el) == len(g_el) and all(
                math500_answers_equal_v80(pe, ge, rel_tol=rel_tol, abs_tol=abs_tol)
                for pe, ge in zip(p_el, g_el, strict=True)
            )
        # Allow `(a, b)` == `a, b` ONLY when the bare side also has >1 comma-separated elements
        bare = g_norm if p_int else p_norm
        delim = p_norm if p_int else g_norm
        if delim[0] == "(" and delim[-1] == ")":
            d_el = _split_top_level_commas_v80(delim[1:-1])
            b_el = _split_top_level_commas_v80(bare)
            if len(b_el) > 1 and len(d_el) == len(b_el):
                return all(
                    math500_answers_equal_v80(pe, ge, rel_tol=rel_tol, abs_tol=abs_tol)
                    for pe, ge in zip(d_el, b_el, strict=True)
                )
        return False

    # Bare comma-separated lists (e.g. `1/2, 3/2` vs `0.5, 1.5`)
    p_parts = _split_top_level_commas_v80(p_norm)
    g_parts = _split_top_level_commas_v80(g_norm)
    if len(p_parts) > 1 and len(p_parts) == len(g_parts):
        return all(
            math500_answers_equal_v80(pp, gp, rel_tol=rel_tol, abs_tol=abs_tol)
            for pp, gp in zip(p_parts, g_parts, strict=True)
        )

    p_frac = try_parse_exact_rational_v80(p_norm)
    g_frac = try_parse_exact_rational_v80(g_norm)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac

    p_flt = try_eval_math_float_v80(p_norm)
    g_flt = try_eval_math_float_v80(g_norm)
    if p_flt is not None and g_flt is not None:
        return math.isclose(p_flt, g_flt, rel_tol=rel_tol, abs_tol=abs_tol)
    # Reject undefined/domain-error constant expressions (e.g. `1/(1-1)`, `sqrt(-1)`) BEFORE string fallback!
    if (p_flt is None and _is_constant_ast_v80(p_norm)) or (g_flt is None and _is_constant_ast_v80(g_norm)):
        return False

    p_c = _expand_mixed_numbers_v80(p_norm).replace(" ", "")
    g_c = _expand_mixed_numbers_v80(g_norm).replace(" ", "")
    if p_c == g_c:
        return True
    # Case-insensitive equality ONLY for multi-letter alphabetic English words (keeps `X != x`)
    if len(p_c) >= 2 and p_c.isalpha() and g_c.isalpha() and p_c.lower() == g_c.lower():
        return True

    return _try_symbolic_univariate_equal_v80(p_norm, g_norm, rel_tol=rel_tol, abs_tol=abs_tol)
