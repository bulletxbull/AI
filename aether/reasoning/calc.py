"""Exact arithmetic for the reasoning engine. A small language model cannot compute reliably; this can.

Safe by construction: expressions are parsed into a Python AST and only numbers, + - * / // % ** and
parentheses are evaluated (no names, calls or attributes). Exponents and magnitudes are bounded.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from fractions import Fraction

WORDS = [  # Polish (and English) operator words → symbols; longer phrases first
    (r"podzielone przez|podzielić przez|dzielone przez|przez|divided by", "/"),
    (r"pomnożone przez|pomnożyć przez|razy|times|x(?=\s*\d)", "*"),
    (r"do potęgi|to the power of", "**"),
    (r"plus|dodać", "+"),
    (r"minus|odjąć", "-"),
    (r"modulo|mod", "%"),
]
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
EXPR = re.compile(r"[\d(][\d\s.,()+\-*/%^]*[\d)]")


class CalcError(ValueError):
    pass


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(node.value) if isinstance(node.value, int) else Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > 1000 or abs(a) > 10**6:
                raise CalcError("potęga poza zakresem")
            return a ** int(b)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise CalcError("dzielenie przez zero")
        r = OPS[type(node.op)](a, b)
        if abs(r) > 10**300:
            raise CalcError("wynik poza zakresem")
        return Fraction(r)
    raise CalcError("niedozwolone wyrażenie")


def evaluate(expr: str) -> Fraction:
    src = expr.replace("^", "**").replace(",", ".").strip()
    if len(src) > 200:
        raise CalcError("wyrażenie za długie")
    try:
        return _eval(ast.parse(src, mode="eval"))
    except (SyntaxError, TypeError, ZeroDivisionError, OverflowError) as e:
        raise CalcError(str(e)) from e


def fmt(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    f = float(v)
    s = f"{f:.10g}"
    return f"{s} (= {v.numerator}/{v.denominator})" if v.denominator < 1000 else s


def find_calculations(text: str) -> list[tuple[str, str]]:
    """Find arithmetic in free text and compute it. Returns [(expression, result)]."""
    t = text.lower()
    for pattern, sym in WORDS:
        t = re.sub(rf"(?<=[\d)\s])(?:{pattern})(?=[\s(\d-])", f" {sym} ", t)
    out = []
    for m in EXPR.finditer(t):
        e = " ".join(m.group(0).split())
        if not re.search(r"\d\s*(\*\*|[-+*/%^])\s*[\d(-]", e):
            continue  # a lone number or a date like 1918-1939 is fine… unless it has an operator between numbers
        if re.fullmatch(r"\d{3,4}-\d{3,4}", e):
            continue  # year ranges such as 1918-1939 (written without spaces; "1000 - 357" is a subtraction)
        try:
            out.append((e, fmt(evaluate(e))))
        except CalcError:
            continue
    return out


def is_pure_calculation(text: str) -> bool:
    """True when the question is essentially just arithmetic ("ile to 17*23?")."""
    t = re.sub(r"\b(ile|to|jest|wynosi|policz|oblicz|wynik|równa się|=|\?|what is|calculate)\b", " ", text.lower())
    t = re.sub(r"[?!.=]", " ", t)
    calcs = find_calculations(text)
    if not calcs:
        return False
    leftover = t
    for pattern, _ in WORDS:
        leftover = re.sub(pattern, " ", leftover)
    leftover = re.sub(r"[\d\s.,()+\-*/%^x]", "", leftover)
    return len(leftover) <= 3
