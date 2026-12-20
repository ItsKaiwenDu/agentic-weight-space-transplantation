"""Deterministic, zero-eval symbolic math answer extractor and equivalence grader."""

from __future__ import annotations

import ast
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import sympy
from sympy import (
    Abs,
    E,
    I,
    Integer,
    Rational,
    Symbol,
    acos,
    asin,
    atan,
    binomial,
    ceiling,
    cos,
    cot,
    csc,
    exp,
    factorial,
    floor,
    gcd,
    log,
    oo,
    pi,
    sec,
    sin,
    sqrt,
    tan,
)

from src.evaluation.parser import _FINAL_RE, _HASH_RE, _NUM_RE


_MAX_EXPR_LEN = 300
_MAX_AST_NODES = 250
_MAX_EXPONENT = 2000
_MAX_FACTORIAL = 500

_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": sqrt,
    "sin": sin,
    "cos": cos,
    "tan": tan,
    "cot": cot,
    "sec": sec,
    "csc": csc,
    "asin": asin,
    "acos": acos,
    "atan": atan,
    "log": log,
    "ln": log,
    "exp": exp,
    "Abs": Abs,
    "abs": Abs,
    "floor": floor,
    "ceiling": ceiling,
    "ceil": ceiling,
    "factorial": factorial,
    "binomial": binomial,
    "gcd": gcd,
}

_SAFE_CONSTS: dict[str, Any] = {
    "pi": pi,
    "oo": oo,
    "E": E,
    "e": E,
    "I": I,
    "i": I,
}

_KNOWN_IDENTIFIERS: set[str] = set(_SAFE_FUNCS.keys()) | set(_SAFE_CONSTS.keys())

_UNIT_WORDS = (
    "dollars", "dollar", "cents", "cent",
    "degrees", "degree", "deg", "radians", "radian", "rad",
    "square units", "sq units", "cubic units", "units", "unit",
    "square feet", "sq ft", "square meters", "sq m", "square inches", "sq in",
    "square centimeters", "sq cm", "square miles", "sq mi",
    "kilometers", "kilometer", "km", "meters", "meter", "centimeters", "centimeter", "cm",
    "millimeters", "millimeter", "mm", "inches", "inch", "feet", "foot", "ft",
    "yards", "yard", "yd", "miles", "mile", "mi",
    "kilograms", "kilogram", "kg", "grams", "gram", "pounds", "pound", "lbs", "lb",
    "ounces", "ounce", "oz", "liters", "liter", "gallons", "gallon",
    "seconds", "second", "sec", "minutes", "minute", "min", "hours", "hour", "hrs", "hr",
    "days", "day", "weeks", "week", "months", "month", "years", "year",
    "mph",
)

_TRAILING_UNIT_RE = re.compile(
    r"(?:\s+|(?<=\d)|(?<=\}))(?:" + "|".join(re.escape(w) for w in sorted(_UNIT_WORDS, key=len, reverse=True)) + r")(?:\^\{?\d+\}?)?\.?$",
    re.IGNORECASE,
)

_STYLE_COMMANDS_RE = re.compile(
    r"\\(?:left|right)\.|\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|limits|nolimits|"
    r"left|right|biggl|biggr|Biggl|Biggr|Bigl|Bigr|bigl|bigr|Bigg|bigg|Big|big)(?![a-zA-Z])"
)

_SPACE_COMMANDS_RE = re.compile(r"\\(?:quad|qquad|,|;|:|!|\s)")


def _is_escaped(text: str, pos: int) -> bool:
    """Return True if the character at pos is preceded by an odd number of backslashes."""
    backslashes = 0
    idx = pos - 1
    while idx >= 0 and text[idx] == "\\":
        backslashes += 1
        idx -= 1
    return (backslashes % 2) == 1


def _read_balanced_group(text: str, start: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str | None, int]:
    """Read a balanced open_ch...close_ch group starting at start. Returns (inner, next_pos)."""
    if start >= len(text) or text[start] != open_ch:
        return None, start
    depth = 1
    pos = start + 1
    out: list[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == open_ch and not _is_escaped(text, pos):
            depth += 1
            out.append(ch)
        elif ch == close_ch and not _is_escaped(text, pos):
            depth -= 1
            if depth == 0:
                return "".join(out), pos + 1
            out.append(ch)
        else:
            out.append(ch)
        pos += 1
    return None, start


def _find_all_boxed(text: str, command: str = "boxed") -> list[str]:
    """Find all balanced \\command{...} (or single-token \\command X) spans in text."""
    results: list[str] = []
    pattern = re.compile(r"\\" + re.escape(command) + r"(?![a-zA-Z])")
    pos = 0
    while True:
        m = pattern.search(text, pos)
        if not m:
            break
        cur = m.end()
        while cur < len(text) and text[cur].isspace():
            cur += 1
        if cur < len(text) and text[cur] == "{":
            inner, nxt = _read_balanced_group(text, cur, "{", "}")
            if inner is not None:
                results.append(inner)
                pos = nxt
                continue
            pos = cur + 1
        elif cur < len(text):
            # Single-token shorthand like \boxed 5
            tok_m = re.match(r"([-+]?\d+(?:\.\d+)?|[A-Za-z])", text[cur:])
            if tok_m:
                results.append(tok_m.group(1))
                pos = cur + len(tok_m.group(1))
                continue
            pos = cur + 1
        else:
            break
    return results


def extract_last_boxed(text: str) -> str | None:
    """Extract the last non-empty balanced \\boxed{...} (or \\fbox{...}) span."""
    for cmd in ("boxed", "fbox"):
        matches = _find_all_boxed(text, command=cmd)
        for cand in reversed(matches):
            if cand.strip():
                return cand.strip()
    return None


def _strip_outer_math_delimiters(s: str) -> str:
    """Strip surrounding $, $$, \\(...\\), \\[...\\] and trailing sentence punctuation."""
    s = s.strip()
    changed = True
    while changed and s:
        changed = False
        for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
                s = s[len(left) : -len(right)].strip()
                changed = True
        if s.endswith(".") and not re.search(r"\d\.$", s):
            s = s[:-1].strip()
            changed = True
    return s


def _clean_phrase_candidate(raw: str) -> str | None:
    """Clean a candidate captured after 'Final answer:' or '####'."""
    s = raw.strip()
    if not s:
        return None
    boxed = extract_last_boxed(s)
    if boxed is not None:
        return _strip_outer_math_delimiters(boxed)
    # If there is an inline math span $...$, prefer it
    dollar_spans = re.findall(r"\$([^$]+)\$", s)
    if dollar_spans:
        cand = dollar_spans[-1].strip()
        if cand:
            return _strip_outer_math_delimiters(cand)
    # Trim trailing sentence punctuation
    s = _strip_outer_math_delimiters(s)
    s = s.rstrip(".,;: ")
    return s or None


def _looks_like_raw_math_expression(text: str) -> bool:
    """Heuristic: True if a short single-line string is a raw math answer rather than prose."""
    if not text or "\n" in text or len(text) > 120:
        return False
    # Unclosed boxed command is malformed, not a raw expression
    if "\\boxed{" in text or "\\fbox{" in text:
        return False
    cleaned = _strip_outer_math_delimiters(text)
    if not cleaned:
        return False
    # Strip LaTeX commands before checking for English prose words
    no_cmds = re.sub(r"\\[a-zA-Z]+", " ", cleaned)
    # Two consecutive multi-letter words indicates English prose
    if re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", no_cmds):
        return False
    # Must contain at least a digit, LaTeX command, or math delimiter/symbol
    if re.search(r"[\d\\+\-*/^=()\[\],%]", cleaned):
        return True
    return False


def extract_math_answer(text: str) -> tuple[str | None, str, bool]:
    """Extract a predicted math answer (symbolic or numeric) from model generation.

    Returns (extracted_answer, parse_method, is_valid).
    """
    if not text or not text.strip():
        return None, "empty", False

    # Prioritize text after </think> when present
    if "</think>" in text:
        after_think = text.split("</think>")[-1].strip()
        if after_think:
            val, method, ok = extract_math_answer(after_think)
            if ok:
                return val, f"post_think_{method}", True

    boxed = extract_last_boxed(text)
    if boxed is not None:
        cleaned = _strip_outer_math_delimiters(boxed)
        if cleaned:
            return cleaned, "boxed", True

    hash_matches = _HASH_RE.findall(text)
    if hash_matches:
        cand = _clean_phrase_candidate(hash_matches[-1])
        if cand:
            return cand, "gsm8k_hash", True

    final_matches = _FINAL_RE.findall(text)
    if final_matches:
        cand = _clean_phrase_candidate(final_matches[-1])
        if cand:
            return cand, "final_answer_phrase", True

    stripped = text.strip()
    if _looks_like_raw_math_expression(stripped):
        return _strip_outer_math_delimiters(stripped), "raw_expression", True

    # If the output has a broken/unclosed \boxed{ with nothing valid inside, don't grab random earlier numbers if no complete answer
    nums = _NUM_RE.findall(text)
    if nums and "\\boxed{" not in text:
        return nums[-1].replace(",", ""), "last_number", True

    return None, "unparsed", False


def _replace_text_wrappers(s: str) -> str:
    """Unwrap \\text{...}, \\mathrm{...}, \\mathbf{...}, \\textbf{...}, \\mbox{...}, \\operatorname{...}."""
    cmd_re = re.compile(r"\\(?:text|textrm|textbf|textit|mathrm|mathbf|mathit|mbox|hbox|operatorname|rm)\b")
    while True:
        m = cmd_re.search(s)
        if not m:
            break
        cur = m.end()
        while cur < len(s) and s[cur].isspace():
            cur += 1
        if cur < len(s) and s[cur] == "{":
            inner, nxt = _read_balanced_group(s, cur, "{", "}")
            if inner is not None:
                s = s[: m.start()] + " " + inner.strip() + " " + s[nxt:]
                continue
        s = s[: m.start()] + s[m.end() :]
    return s


def _preprocess_common(raw: str) -> str:
    """Common LaTeX cleaning before tuple splitting or symbolic parsing."""
    s = _strip_outer_math_delimiters(raw)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\dbinom", "\\binom").replace("\\tbinom", "\\binom")
    s = _STYLE_COMMANDS_RE.sub("", s)
    s = _SPACE_COMMANDS_RE.sub(" ", s)
    s = _replace_text_wrappers(s)
    # Normalize unicode minus / multiplication / division / pi / degree
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u00d7", " * ").replace("\u00f7", " / ")
    s = s.replace("\u03c0", " \\pi ").replace("\u00b0", "")
    # Remove degree notation
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ\b", "", s)
    s = re.sub(r"\\degree\b", "", s)
    # Remove escaped currency \$ and bare $ before numbers
    s = re.sub(r"\\\$", "", s)
    s = s.replace("$", "")
    # Normalize \% and trailing 'percent'/'pct' to %
    s = s.replace("\\%", "%")
    s = re.sub(r"(?:(?<=\d)|(?<=\})|\s+)(?:percent|pct)\b\.?$", "%", s, flags=re.IGNORECASE)
    # Strip trailing unit words (loop once or twice for e.g. "square units")
    for _ in range(2):
        new_s = _TRAILING_UNIT_RE.sub("", s).strip()
        if new_s == s:
            break
        s = new_s
    # Strip trailing period again
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].strip()
    return " ".join(s.split())


def _read_latex_arg(s: str, pos: int) -> tuple[str | None, int]:
    """Read one LaTeX argument starting at pos: either {balanced}, \\command, or single char."""
    while pos < len(s) and s[pos].isspace():
        pos += 1
    if pos >= len(s):
        return None, pos
    if s[pos] == "{":
        return _read_balanced_group(s, pos, "{", "}")
    if s[pos] == "\\":
        m = re.match(r"\\[a-zA-Z]+", s[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
        return s[pos : pos + 2], pos + 2
    return s[pos], pos + 1


def _convert_mixed_numbers(s: str) -> str:
    """Convert integer mixed numbers like '3\\frac{1}{2}' or '-3 \\frac{1}{2}' into '((3)+\\frac{1}{2})'."""
    pattern = re.compile(r"(?<![A-Za-z0-9_.}\)])([-+]?)(\d+)\s*\\frac\s*\{(\d+)\}\s*\{(\d+)\}")

    def repl(m: re.Match[str]) -> str:
        sign, whole, num, den = m.group(1), m.group(2), m.group(3), m.group(4)
        # Treat as mixed number (standard in MATH)
        if sign == "-":
            return f"(-(({whole}) + ({num})/({den})))"
        return f"(({whole}) + ({num})/({den}))"

    return pattern.sub(repl, s)


def _replace_frac_commands(s: str) -> str:
    """Iteratively replace \\frac{A}{B} (and shorthand \\frac12) with ((A)/(B))."""
    for _ in range(20):
        m = re.search(r"\\frac(?![a-zA-Z])", s)
        if not m:
            break
        arg1, pos1 = _read_latex_arg(s, m.end())
        if arg1 is None:
            break
        arg2, pos2 = _read_latex_arg(s, pos1)
        if arg2 is None:
            break
        s = s[: m.start()] + f"(({arg1})/({arg2}))" + s[pos2:]
    return s


def _replace_binom_commands(s: str) -> str:
    """Iteratively replace \\binom{A}{B} with binomial((A),(B))."""
    for _ in range(10):
        m = re.search(r"\\binom(?![a-zA-Z])", s)
        if not m:
            break
        arg1, pos1 = _read_latex_arg(s, m.end())
        if arg1 is None:
            break
        arg2, pos2 = _read_latex_arg(s, pos1)
        if arg2 is None:
            break
        s = s[: m.start()] + f"binomial(({arg1}), ({arg2}))" + s[pos2:]
    return s


def _replace_sqrt_commands(s: str) -> str:
    """Iteratively replace \\sqrt[n]{A} and \\sqrt{A} (and \\sqrt2)."""
    for _ in range(20):
        m = re.search(r"\\sqrt(?![a-zA-Z])", s)
        if not m:
            break
        cur = m.end()
        while cur < len(s) and s[cur].isspace():
            cur += 1
        root_n: str | None = None
        if cur < len(s) and s[cur] == "[":
            root_n, cur = _read_balanced_group(s, cur, "[", "]")
            if root_n is None:
                break
        arg, nxt = _read_latex_arg(s, cur)
        if arg is None:
            break
        if root_n is not None:
            rep = f"(({arg})**(1/({root_n})))"
        else:
            rep = f"sqrt({arg})"
        s = s[: m.start()] + rep + s[nxt:]
    return s


def _replace_exponents(s: str) -> str:
    """Convert LaTeX ^ exponents (braced ^{...} or single-token ^2, ^x) to **(...)."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "^":
            cur = i + 1
            while cur < n and s[cur].isspace():
                cur += 1
            if cur < n and s[cur] == "{":
                inner, nxt = _read_balanced_group(s, cur, "{", "}")
                if inner is not None:
                    out.append(f"**({_replace_exponents(inner)})")
                    i = nxt
                    continue
            elif cur < n:
                # Match optional sign + single number/identifier/parenthesized group
                if s[cur] == "(":
                    inner, nxt = _read_balanced_group(s, cur, "(", ")")
                    if inner is not None:
                        out.append(f"**({_replace_exponents(inner)})")
                        i = nxt
                        continue
                m = re.match(r"[-+]?(?:\d+(?:\.\d+)?|[A-Za-z])", s[cur:])
                if m:
                    out.append(f"**({m.group(0)})")
                    i = cur + len(m.group(0))
                    continue
            out.append("**")
            i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_abs_bars(s: str) -> str:
    """Replace balanced |expr| or \\lvert expr \\rvert with Abs(expr)."""
    s = s.replace("\\lvert", "|").replace("\\rvert", "|").replace("\\mid", "|")
    # Iteratively replace innermost |...| pairs without nested |
    for _ in range(10):
        m = re.search(r"\|([^|]+)\|", s)
        if not m:
            break
        s = s[: m.start()] + f"Abs({m.group(1)})" + s[m.end() :]
    return s


def _replace_floor_ceil(s: str) -> str:
    """Replace \\lfloor...\\rfloor and \\lceil...\\rceil."""
    s = re.sub(r"\\lfloor\s*(.*?)\s*\\rfloor", r"floor(\1)", s)
    s = re.sub(r"\\lceil\s*(.*?)\s*\\rceil", r"ceiling(\1)", s)
    return s


def _replace_factorials(s: str) -> str:
    """Replace postfix factorial (5! or (n+1)!) with factorial(...)."""
    for _ in range(10):
        idx = s.find("!")
        if idx == -1:
            break
        if idx == 0:
            break
        left = idx - 1
        while left >= 0 and s[left].isspace():
            left -= 1
        if left < 0:
            break
        if s[left] == ")":
            # Scan backwards for matching '('
            depth = 1
            j = left - 1
            while j >= 0 and depth > 0:
                if s[j] == ")":
                    depth += 1
                elif s[j] == "(":
                    depth -= 1
                j -= 1
            if depth != 0:
                break
            start = j + 1
            arg = s[start : left + 1]
            s = s[:start] + f"factorial{arg}" + s[idx + 1 :]
        else:
            m = re.search(r"(\d+|[A-Za-z])$", s[: left + 1])
            if not m:
                break
            start = m.start()
            s = s[:start] + f"factorial({m.group(1)})" + s[idx + 1 :]
    return s


def _replace_percent_postfix(s: str) -> str:
    """Replace postfix % (e.g., 25%, 12.5%, (1/2)%) with ((...)/100)."""
    for _ in range(10):
        idx = s.find("%")
        if idx == -1:
            break
        left = idx - 1
        while left >= 0 and s[left].isspace():
            left -= 1
        if left < 0:
            break
        if s[left] == ")":
            depth = 1
            j = left - 1
            while j >= 0 and depth > 0:
                if s[j] == ")":
                    depth += 1
                elif s[j] == "(":
                    depth -= 1
                j -= 1
            if depth != 0:
                break
            start = j + 1
            arg = s[start : left + 1]
            s = s[:start] + f"({arg}/100)" + s[idx + 1 :]
        else:
            m = re.search(r"(\d+(?:\.\d+)?|[A-Za-z]+)$", s[: left + 1])
            if not m:
                break
            start = m.start()
            s = s[:start] + f"(({m.group(1)})/100)" + s[idx + 1 :]
    return s


def _insert_implicit_multiplication(s: str) -> str:
    """Tokenize arithmetic string and insert explicit '*' for implicit multiplication."""
    token_re = re.compile(r"\*\*|\d+(?:\.\d+)?|[A-Za-z]+|[+\-*/(),]")
    raw_tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = token_re.match(s, pos)
        if not m:
            raise ValueError(f"Unsupported token at position {pos}: {s[pos:pos+10]!r}")
        tok = m.group(0)
        if tok[0].isdigit():
            raw_tokens.append(("NUM", tok))
        elif tok[0].isalpha():
            if tok in _KNOWN_IDENTIFIERS or len(tok) == 1:
                raw_tokens.append(("IDENT", tok))
            else:
                # Split unknown multi-letter identifiers into single-letter symbols (e.g. xy -> x, y)
                # First check if it ends with a known constant like 'pi' (e.g. 'xpi')
                if tok.endswith("pi") and len(tok) > 2:
                    for ch in tok[:-2]:
                        raw_tokens.append(("IDENT", ch))
                    raw_tokens.append(("IDENT", "pi"))
                else:
                    for ch in tok:
                        raw_tokens.append(("IDENT", ch))
        elif tok == "(":
            raw_tokens.append(("LPAREN", tok))
        elif tok == ")":
            raw_tokens.append(("RPAREN", tok))
        elif tok == ",":
            raw_tokens.append(("COMMA", tok))
        else:
            raw_tokens.append(("OP", tok))
        pos = m.end()

    # Handle bare function calls without parens: e.g. 'sin', 'pi' -> 'sin', '(', 'pi', ')'
    expanded: list[tuple[str, str]] = []
    i = 0
    while i < len(raw_tokens):
        kind, val = raw_tokens[i]
        if kind == "IDENT" and val in _SAFE_FUNCS:
            if i + 1 < len(raw_tokens) and raw_tokens[i + 1][0] != "LPAREN":
                # Grab next single primary token (or sign + primary)
                expanded.append((kind, val))
                expanded.append(("LPAREN", "("))
                if raw_tokens[i + 1][1] in ("+", "-") and i + 2 < len(raw_tokens):
                    expanded.append(raw_tokens[i + 1])
                    expanded.append(raw_tokens[i + 2])
                    i += 3
                else:
                    expanded.append(raw_tokens[i + 1])
                    i += 2
                expanded.append(("RPAREN", ")"))
                continue
        expanded.append((kind, val))
        i += 1

    out: list[str] = []
    for idx, (kind, val) in enumerate(expanded):
        if idx > 0:
            prev_kind, prev_val = expanded[idx - 1]
            prev_is_func = prev_kind == "IDENT" and prev_val in _SAFE_FUNCS
            need_mul = False
            if prev_kind == "NUM" and kind in ("IDENT", "LPAREN"):
                need_mul = True
            elif prev_kind == "RPAREN" and kind in ("NUM", "IDENT", "LPAREN"):
                need_mul = True
            elif prev_kind == "IDENT" and not prev_is_func and kind in ("NUM", "IDENT", "LPAREN"):
                need_mul = True
            if need_mul:
                out.append("*")
        out.append(val)
    return " ".join(out)


def _latex_to_infix(expr: str) -> str:
    """Convert a cleaned single LaTeX math expression into safe infix syntax."""
    s = _preprocess_common(expr)
    if not s or len(s) > _MAX_EXPR_LEN:
        raise ValueError("Expression empty or exceeds length cap")

    # Strip thousands commas (safe because tuple splitting happens before this call)
    s = re.sub(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)", lambda m: m.group(1).replace(",", ""), s)

    s = _convert_mixed_numbers(s)
    s = _replace_frac_commands(s)
    s = _replace_binom_commands(s)
    s = _replace_sqrt_commands(s)
    s = _replace_floor_ceil(s)
    s = _replace_abs_bars(s)

    # Replace trig powers like \sin^2(x) -> (sin(x))^2
    s = re.sub(
        r"\\(sin|cos|tan|cot|sec|csc)\s*\^\s*\{?(\d+)\}?\s*(\([^)]+\)|\\[a-zA-Z]+|[A-Za-z0-9]+)",
        r"(\1(\3))^\2",
        s,
    )

    # Replace LaTeX math commands/operators
    replacements = [
        ("\\arcsin", " asin "),
        ("\\arccos", " acos "),
        ("\\arctan", " atan "),
        ("\\sin", " sin "),
        ("\\cos", " cos "),
        ("\\tan", " tan "),
        ("\\cot", " cot "),
        ("\\sec", " sec "),
        ("\\csc", " csc "),
        ("\\ln", " ln "),
        ("\\log", " log "),
        ("\\exp", " exp "),
        ("\\gcd", " gcd "),
        ("\\pi", " pi "),
        ("\\infty", " oo "),
        ("\\cdot", " * "),
        ("\\times", " * "),
        ("\\ast", " * "),
        ("\\div", " / "),
    ]
    for src, dst in replacements:
        s = re.sub(re.escape(src) + r"(?![a-zA-Z])", dst, s)

    s = _replace_exponents(s)

    # Reject any remaining unknown backslash commands
    if "\\" in s:
        raise ValueError(f"Unconverted LaTeX command in: {s!r}")

    # Convert LaTeX grouping braces to parentheses
    s = s.replace("{", "(").replace("}", ")")
    s = _replace_percent_postfix(s)
    s = _replace_factorials(s)

    return _insert_implicit_multiplication(s)


def _eval_ast_node(node: ast.AST, counter: list[int]) -> sympy.Expr:
    """Recursively build a SymPy expression from a validated Python AST without eval()."""
    counter[0] += 1
    if counter[0] > _MAX_AST_NODES:
        raise ValueError("AST node cap exceeded")

    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, counter)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Booleans are not valid math constants")
        if isinstance(node.value, int):
            return Integer(node.value)
        if isinstance(node.value, float):
            try:
                return Rational(str(Decimal(str(node.value))))
            except (InvalidOperation, ValueError) as exc:
                raise ValueError("Invalid float constant") from exc
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if len(node.id) == 1 and node.id.isalpha():
            return Symbol(node.id)
        raise ValueError(f"Disallowed identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, counter)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, counter)
        right = _eval_ast_node(node.right, counter)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.is_number and right.is_real:
                try:
                    if abs(float(right.evalf())) > _MAX_EXPONENT:
                        raise ValueError("Exponent magnitude cap exceeded")
                except (TypeError, ValueError) as exc:
                    if "cap" in str(exc):
                        raise
            return left**right
        raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Unsupported call syntax")
        fn_name = node.func.id
        if fn_name not in _SAFE_FUNCS:
            raise ValueError(f"Disallowed function: {fn_name}")
        args = [_eval_ast_node(a, counter) for a in node.args]
        if fn_name == "factorial":
            if len(args) != 1:
                raise ValueError("factorial expects 1 arg")
            if args[0].is_number and args[0].is_real:
                try:
                    if abs(float(args[0].evalf())) > _MAX_FACTORIAL:
                        raise ValueError("Factorial magnitude cap exceeded")
                except (TypeError, ValueError) as exc:
                    if "cap" in str(exc):
                        raise
        return _SAFE_FUNCS[fn_name](*args)

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def parse_to_sympy(expr_str: str) -> sympy.Expr | None:
    """Safely parse a single LaTeX/math expression string to a SymPy Expr without eval()."""
    try:
        infix = _latex_to_infix(expr_str)
        tree = ast.parse(infix, mode="eval")
        counter = [0]
        return _eval_ast_node(tree, counter)
    except Exception:
        return None


def _sympy_exprs_equal(e1: sympy.Expr, e2: sympy.Expr) -> bool:
    """Check mathematical equivalence of two SymPy expressions deterministically."""
    try:
        if e1 == e2:
            return True
        if e1.has(sympy.zoo, sympy.nan) or e2.has(sympy.zoo, sympy.nan):
            return False

        diff = e1 - e2
        if diff == 0:
            return True

        # Fast expansion check
        try:
            if sympy.expand(diff) == 0:
                return True
        except Exception:
            pass

        # Numeric comparison for constant expressions (handles nested radicals, trig constants, etc.)
        if not e1.free_symbols and not e2.free_symbols:
            try:
                v1 = complex(e1.evalf(30))
                v2 = complex(e2.evalf(30))
                if (
                    math.isfinite(v1.real)
                    and math.isfinite(v1.imag)
                    and math.isfinite(v2.real)
                    and math.isfinite(v2.imag)
                ):
                    scale = max(1.0, abs(v1), abs(v2))
                    delta = abs(v1 - v2)
                    if math.isfinite(scale) and math.isfinite(delta):
                        if delta <= 1e-9 * scale:
                            return True
                        # If clearly numerically different, avoid expensive simplify
                        if delta > 1e-4 * scale:
                            return False
                else:
                    # Guard against float64 overflow (e.g., 2**1989 vs -1/2 -> inf <= inf)
                    f1 = e1.evalf(50)
                    f2 = e2.evalf(50)
                    if f1.is_number and f2.is_number:
                        d_sym = sympy.Abs(f1 - f2).evalf(50)
                        s_sym = sympy.Max(sympy.Integer(1), sympy.Abs(f1), sympy.Abs(f2)).evalf(50)
                        if d_sym <= sympy.Float("1e-9") * s_sym:
                            return True
                        if d_sym > sympy.Float("1e-4") * s_sym:
                            return False
            except Exception:
                pass

        # Symbolic simplify fallback for small/moderate expressions
        if len(str(diff)) <= 400:
            try:
                if sympy.simplify(diff) == 0:
                    return True
            except Exception:
                pass
            try:
                if sympy.trigsimp(diff) == 0:
                    return True
            except Exception:
                pass
    except Exception:
        return False
    return False


def normalize_latex_fallback(raw: str) -> str:
    """Deterministic normalized LaTeX string for fallback equality when symbolic parsing fails."""
    s = _preprocess_common(raw)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _split_top_level_commas(s: str) -> list[str]:
    """Split s on commas at delimiter depth 0 (ignoring commas inside (), [], {})."""
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = 0
    depth_brack = 0
    depth_brace = 0
    for i, ch in enumerate(s):
        escaped = _is_escaped(s, i)
        if not escaped:
            if ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(0, depth_paren - 1)
            elif ch == "[":
                depth_brack += 1
            elif ch == "]":
                depth_brack = max(0, depth_brack - 1)
            elif ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace = max(0, depth_brace - 1)
            elif ch == "," and depth_paren == 0 and depth_brack == 0 and depth_brace == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    parts.append("".join(buf).strip())
    return parts


def _unwrap_collection(s: str) -> tuple[str, str, list[str]] | None:
    """If s is an outer tuple/interval/set like (a, b), [a, b], \\{a, b\\}, return (left, right, elems)."""
    s = s.strip()
    pairs = [
        ("\\{", "\\}"),
        ("(", ")"),
        ("[", "]"),
        ("(", "]"),
        ("[", ")"),
    ]
    for left, right in pairs:
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            inner = s[len(left) : -len(right)]
            # Verify the opening delimiter matches the final closing delimiter (not e.g. "(1+2)+(3+4)")
            open_ch = left[-1]
            close_ch = right[-1]
            if open_ch in ("(", "[") and close_ch in (")", "]"):
                depth = 0
                closed_early = False
                for idx, ch in enumerate(inner):
                    if ch in ("(", "["):
                        depth += 1
                    elif ch in (")", "]"):
                        depth -= 1
                        if depth < 0:
                            closed_early = True
                            break
                if closed_early or depth != 0:
                    continue
            elems = _split_top_level_commas(inner)
            if len(elems) >= 2:
                return left, right, elems
    return None


def _strip_leading_assignment(s: str) -> str:
    """Strip a simple leading variable assignment like 'x = 5' -> '5' when RHS has no '='."""
    m = re.match(r"^[A-Za-z](?:_[A-Za-z0-9]+)?\s*=\s*(.+)$", s)
    if m and "=" not in m.group(1):
        return m.group(1).strip()
    return s


def _single_expressions_equivalent(a: str, b: str) -> bool:
    """Compare two single math expressions symbolically, falling back to normalized LaTeX."""
    ca = _preprocess_common(a)
    cb = _preprocess_common(b)
    if not ca or not cb:
        return False

    # Strip leading 'x = ' when only one side includes it
    if ("=" in ca) != ("=" in cb):
        ca = _strip_leading_assignment(ca)
        cb = _strip_leading_assignment(cb)

    # Fast exact string match after common preprocessing
    if normalize_latex_fallback(ca) == normalize_latex_fallback(cb):
        return True

    # Equation comparison: LHS = RHS
    if "=" in ca and "=" in cb:
        pa = ca.split("=")
        pb = cb.split("=")
        if len(pa) == 2 and len(pb) == 2:
            la, ra = parse_to_sympy(pa[0]), parse_to_sympy(pa[1])
            lb, rb = parse_to_sympy(pb[0]), parse_to_sympy(pb[1])
            if None not in (la, ra, lb, rb):
                da = sympy.simplify(la - ra)
                db = sympy.simplify(lb - rb)
                if da == 0 and db == 0:
                    return True
                if da != 0 and db != 0:
                    try:
                        ratio = sympy.simplify(da / db)
                        if ratio.is_number and ratio != 0:
                            return True
                    except Exception:
                        pass

    ea = parse_to_sympy(ca)
    eb = parse_to_sympy(cb)
    if ea is not None and eb is not None:
        return _sympy_exprs_equal(ea, eb)

    return False


def _unordered_match(list_a: list[str], list_b: list[str]) -> bool:
    """Check if two lists of math expressions match up to permutation."""
    if len(list_a) != len(list_b):
        return False
    used = [False] * len(list_b)
    for item_a in list_a:
        matched = False
        for j, item_b in enumerate(list_b):
            if not used[j] and _expressions_equivalent(item_a, item_b):
                used[j] = True
                matched = True
                break
        if not matched:
            return False
    return True


def _is_single_thousands_number(s: str) -> bool:
    """Return True if s is a single number using thousands commas like '1,234' or '-12,345.67'."""
    return bool(re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?", s.strip()))


def _expand_pm(s: str) -> list[str] | None:
    """Expand a single top-level \\pm (or ±) into two additive branches [a+b, a-b]."""
    norm = s.replace("\u00b1", "\\pm")
    if norm.count("\\pm") != 1:
        return None
    lhs, rhs = norm.split("\\pm", 1)
    lhs = lhs.strip()
    rhs = rhs.strip()
    if not rhs:
        return None
    if not lhs:
        return [f"+({rhs})", f"-({rhs})"]
    return [f"({lhs}) + ({rhs})", f"({lhs}) - ({rhs})"]


def _expressions_equivalent(pred_raw: str, gold_raw: str) -> bool:
    """Compare two extracted math answers (scalars, tuples, intervals, sets, lists)."""
    pa = _preprocess_common(pred_raw)
    pb = _preprocess_common(gold_raw)
    if not pa or not pb:
        return False

    # Check structured collections: tuples (a, b), intervals [a, b), sets \{a, b\}
    col_a = _unwrap_collection(pa)
    col_b = _unwrap_collection(pb)
    if col_a is not None or col_b is not None:
        if col_a is None or col_b is None:
            return False
        la, ra, elems_a = col_a
        lb, rb, elems_b = col_b
        if la != lb or ra != rb or len(elems_a) != len(elems_b):
            return False
        if la == "\\{":
            return _unordered_match(elems_a, elems_b)
        return all(_expressions_equivalent(x, y) for x, y in zip(elems_a, elems_b))

    # Check \pm expansion (e.g., 1 \pm \sqrt{2} vs 1+\sqrt{2}, 1-\sqrt{2})
    pm_a = _expand_pm(pa)
    pm_b = _expand_pm(pb)
    if pm_a is not None or pm_b is not None:
        list_a = pm_a if pm_a is not None else _split_top_level_commas(pa)
        list_b = pm_b if pm_b is not None else _split_top_level_commas(pb)
        if len(list_a) == len(list_b) and len(list_a) > 1:
            return _unordered_match(list_a, list_b)

    # Check bare comma-separated lists (not thousands-formatted single numbers)
    if not _is_single_thousands_number(pa) and not _is_single_thousands_number(pb):
        parts_a = _split_top_level_commas(pa)
        parts_b = _split_top_level_commas(pb)
        if len(parts_a) > 1 or len(parts_b) > 1:
            if len(parts_a) != len(parts_b):
                return False
            return _unordered_match(parts_a, parts_b)

    return _single_expressions_equivalent(pa, pb)


def math_answers_match(pred_text: str, gold_answer: str) -> tuple[bool, str | None, str]:
    """Extract predicted math answer and check symbolic/normalized equivalence with gold_answer.

    Returns (is_correct, extracted_pred, parse_method).
    """
    pred_extracted, method, ok = extract_math_answer(pred_text)
    if not ok or pred_extracted is None or not str(gold_answer).strip():
        return False, pred_extracted, method
    is_match = _expressions_equivalent(pred_extracted, str(gold_answer))
    return bool(is_match), pred_extracted, method
