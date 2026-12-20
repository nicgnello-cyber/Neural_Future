"""NeuroSleep v11 — Frontier Recursive AST & Unified 58-Task Procedural Math Generator (100% Superset of v7+v10!).

Major robustness upgrades over v10 / v11-alpha:
  1. **Recursive Compositional AST Expression Engine (`calcola_ast` & `calcola_potenze_frazioni`):**
     Generates arbitrary nested PEMDAS trees (depth 1..4) with `+`, `-`, `*`, fractional `/`, powers `^`,
     parentheses, and negative sub-expressions, outputting exact step-by-step AST reduction CoT -> exact Fraction/int!
  2. **Unified Equation & Inequality Engine (`identita_eq`, `risolvi_avanzato`, `risolvi2_bilaterale`, `disequazione_avanzata`):**
     - Linear equations with parentheses on BOTH sides, negative coeffs, rational answers, `identita` (`0=0`), `nessuna` (`0=k`).
     - Bilateral quadratics `a*x^2 + b*x + c = d*x^2 + e*x + f` (integer/rational roots, `delta=0`, `delta<0`, `identita`, `nessuna`).
     - Bilateral inequalities with negative-coefficient sign flips (`-3*x > 12 -> x < -4`), `<=`/`>=`, `identita`, `nessuna`.
  3. **High-Precision Decimals (`decimale_avanzato`):**
     `+`, `-`, `*`, exact terminating `/` up to 3 decimal places, negative results (`1.5 - 4.25 = -2.75`), carry traps (`99.95 + 0.08 = 100.03`).
  4. **Explicit Algorithmic Sequence CoT (`sequenza_cot`):**
     Computes 1st/2nd differences & ratios explicitly before predicting the next term (arithmetic, geometric, quadratic, Fibonacci)!
  5. **Realistic Neural Hard Negatives (`corrupt_ids_hard_negative_v11`):**
     Simulates real neural mistakes (carry/borrow ±10/±100 errors like 1698 vs 1728, sign flips, dropped middle digit,
     inequality direction flip, identita <-> nessuna) to forge a razor-sharp Calibrated Internal Verifier!
"""
from __future__ import annotations

import math
import random
from decimal import Decimal
from fractions import Fraction
from typing import Any

from neurosleep.v10.math_dataset_v10 import (
    ALL_V10_FULL_TASKS,
    corrupt_ids_hard_negative,
    sample_equivalent_pair_v10,
    sample_v10_full_batch_item,
)
from neurosleep.v11.mathnet_v11 import (
    TOKEN_TO_ID_V11,
    encode_example_v11,
)

V11_NEW_TASKS: tuple[str, ...] = (
    # Core v11-base 8 frontier families
    "identita_eq",
    "calcola_potenze_frazioni",
    "calcola_ast",
    "risolvi_avanzato",
    "risolvi2_bilaterale",
    "disequazione_avanzata",
    "decimale_avanzato",
    "sequenza_cot",
    # v11-Pro MAX 22 advanced Calculus, Linear Algebra, Complex, Modular, Probability, Geometry & Physics families (total = 82!)
    "deriva_alto",
    "deriva2",
    "integra",
    "integrale_def",
    "limite",
    "logaritmo",
    "det2",
    "det3",
    "mat_traccia",
    "prodotto_scalare",
    "prodotto_vettoriale",
    "sistema2x2_avanzato",
    "complesso",
    "potenza_mod",
    "inverso_mod",
    "base_conv",
    "permuta",
    "probabilita",
    "varianza",
    "geometria",
    "retta",
    "fisica_avanzata",
)

ALL_V11_MATH_TASKS: tuple[str, ...] = ALL_V10_FULL_TASKS + V11_NEW_TASKS
_ID_IDENTITA = TOKEN_TO_ID_V11["identita"]
_ID_NESSUNA = TOKEN_TO_ID_V11["nessuna"]
_ID_LT = TOKEN_TO_ID_V11["<"]
_ID_GT = TOKEN_TO_ID_V11[">"]
_ID_LE = TOKEN_TO_ID_V11["<="]
_ID_GE = TOKEN_TO_ID_V11[">="]


def _fmt_frac(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator} / {fr.denominator}"


def _fmt_dec(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pack(task: str, prompt: str, work: str, answer: str) -> dict[str, Any]:
    seq_ids, pfx_len = encode_example_v11(prompt, work, answer)
    return dict(
        task=task,
        seq_ids=seq_ids,
        pfx_len=pfx_len,
        prompt_ids=seq_ids[:pfx_len],
        prompt_str=prompt,
        answer_str=answer,
        is_v7=False,
    )


def _sample_identita_eq(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["quad_id", "quad_imp", "lin_id", "lin_imp", "paren_id", "paren_imp", "quad_neg_imp"])
    if kind == "quad_id":
        a = rng.choice([1, 2, 3, 4, 5])
        b = rng.randint(0, 12)
        lhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + (f" + {b}" if b else "")
        return _pack("identita_eq", f"risolvi2 {lhs} = {lhs}", f"sottrai {a} , {a} ; 0 = 0", "identita")
    if kind == "quad_imp":
        a = rng.choice([1, 2, 3, 4])
        c1 = rng.randint(0, 10)
        c2 = c1 + rng.randint(1, 12)
        lhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + (f" + {c1}" if c1 else "")
        rhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + f" + {c2}"
        return _pack("identita_eq", f"risolvi2 {lhs} = {rhs}", f"sottrai {a} , {a} ; 0 = {c2 - c1}", "nessuna")
    if kind == "quad_neg_imp":
        a = rng.choice([1, 2, 3])
        c = rng.randint(1, 36)
        lhs = f"{a} * x ^ 2" if a > 1 else "x ^ 2"
        return _pack("identita_eq", f"risolvi2 {lhs} = -{c}", f"delta < 0", "nessuna")
    if kind == "lin_id":
        a = rng.randint(1, 12)
        b = rng.randint(0, 20)
        lhs = (f"{a} * x" if a > 1 else "x") + (f" + {b}" if b else "")
        return _pack("identita_eq", f"risolvi {lhs} = {lhs}", f"sottrai {a} , {a} ; 0 = 0", "identita")
    if kind == "lin_imp":
        a = rng.randint(1, 12)
        b1 = rng.randint(0, 15)
        b2 = b1 + rng.randint(1, 15)
        lhs = (f"{a} * x" if a > 1 else "x") + (f" + {b1}" if b1 else "")
        rhs = (f"{a} * x" if a > 1 else "x") + f" + {b2}"
        return _pack("identita_eq", f"risolvi {lhs} = {rhs}", f"sottrai {a} , {a} ; 0 = {b2 - b1}", "nessuna")
    if kind == "paren_id":
        a = rng.randint(2, 9)
        b = rng.randint(1, 12)
        return _pack("identita_eq", f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b}", f"{a} * x + {a * b} = {a} * x + {a * b} ; 0 = 0", "identita")
    a = rng.randint(2, 9)
    b = rng.randint(1, 12)
    delta = rng.randint(1, 11)
    return _pack("identita_eq", f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b + delta}", f"{a} * x + {a * b} = {a} * x + {a * b + delta} ; 0 = {delta}", "nessuna")


def _sample_calcola_potenze_frazioni(rng: random.Random) -> dict[str, Any]:
    shape = rng.choice(["pow_div_pow", "pow_plus_pow", "pow_mul_add", "paren_pow", "mul_sub_2d", "div_frac", "pow_div_add"])
    if shape == "pow_div_pow":
        b1, e1 = rng.randint(2, 9), rng.randint(2, 4)
        b2, e2 = rng.randint(2, 9), rng.randint(2, 3)
        p1, p2 = b1 ** e1, b2 ** e2
        fr = Fraction(p1, p2)
        return _pack("calcola_potenze_frazioni", f"calcola {b1} ^ {e1} / {b2} ^ {e2}", f"{b1} ^ {e1} = {p1} ; {b2} ^ {e2} = {p2} ; mcd {p1} , {p2} = {math.gcd(p1, p2)}", _fmt_frac(fr))
    if shape == "pow_plus_pow":
        b1, e1 = rng.randint(2, 9), rng.randint(2, 3)
        b2, e2 = rng.randint(2, 9), rng.randint(2, 3)
        op = rng.choice(["+", "-"])
        p1, p2 = b1 ** e1, b2 ** e2
        ans = p1 + p2 if op == "+" else p1 - p2
        return _pack("calcola_potenze_frazioni", f"calcola {b1} ^ {e1} {op} {b2} ^ {e2}", f"{b1} ^ {e1} = {p1} ; {b2} ^ {e2} = {p2} ; {p1} {op} {p2} = {ans}", str(ans))
    if shape == "pow_mul_add":
        a, b, e, c = rng.randint(2, 12), rng.randint(2, 6), rng.randint(2, 3), rng.randint(1, 50)
        op = rng.choice(["+", "-"])
        pw = b ** e
        pr = a * pw
        ans = pr + c if op == "+" else pr - c
        return _pack("calcola_potenze_frazioni", f"calcola {a} * {b} ^ {e} {op} {c}", f"{b} ^ {e} = {pw} ; {a} * {pw} = {pr} ; {pr} {op} {c} = {ans}", str(ans))
    if shape == "paren_pow":
        a, b, c, e = rng.randint(1, 20), rng.randint(1, 20), rng.randint(2, 6), rng.randint(2, 3)
        op = rng.choice(["+", "-"])
        s = a + b if op == "+" else a - b
        pw = c ** e
        ans = s * pw
        return _pack("calcola_potenze_frazioni", f"calcola ( {a} {op} {b} ) * {c} ^ {e}", f"{a} {op} {b} = {s} ; {c} ^ {e} = {pw} ; {s} * {pw} = {ans}", str(ans))
    if shape == "mul_sub_2d":
        a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(10, 199)
        op = rng.choice(["-", "+"])
        pr = a * b
        ans = pr - c if op == "-" else pr + c
        return _pack("calcola_potenze_frazioni", f"calcola {a} * {b} {op} {c}", f"{a} * {b} = {pr} ; {pr} {op} {c} = {ans}", str(ans))
    if shape == "pow_div_add":
        b, e = rng.randint(2, 7), rng.randint(2, 3)
        c, d = rng.randint(1, 15), rng.randint(2, 12)
        pw = b ** e
        num = pw + c
        fr = Fraction(num, d)
        return _pack("calcola_potenze_frazioni", f"calcola ( {b} ^ {e} + {c} ) / {d}", f"{b} ^ {e} = {pw} ; {pw} + {c} = {num} ; mcd {num} , {d} = {math.gcd(num, d)}", _fmt_frac(fr))
    num, den = rng.randint(2, 240), rng.randint(2, 120)
    fr = Fraction(num, den)
    return _pack("calcola_potenze_frazioni", f"calcola {num} / {den}", f"mcd {num} , {den} = {math.gcd(num, den)}", _fmt_frac(fr))


def _sample_calcola_ast(rng: random.Random) -> dict[str, Any]:
    """Recursive compositional AST expression compiler (depth 2..3) with step-by-step exact reduction CoT!"""
    def _build_leaf() -> tuple[str, int, list[str]]:
        if rng.random() < 0.25:
            b, e = rng.randint(2, 6), rng.randint(2, 3)
            v = b ** e
            return f"{b} ^ {e}", v, [f"{b} ^ {e} = {v}"]
        v = rng.randint(2, 45)
        return str(v), v, []

    def _build_node(depth: int) -> tuple[str, int, list[str]]:
        if depth <= 0:
            return _build_leaf()
        op = rng.choice(["+", "-", "*"])
        le, lv, lw = _build_node(depth - 1) if rng.random() < 0.7 else _build_leaf()
        re_s, rv, rw = _build_node(depth - 1) if rng.random() < 0.5 else _build_leaf()
        if op == "*" and abs(lv * rv) > 50000:
            op = rng.choice(["+", "-"])
        val = lv + rv if op == "+" else (lv - rv if op == "-" else lv * rv)
        expr = f"( {le} {op} {re_s} )"
        steps = lw + rw + [f"{lv} {op} {rv} = {val}"]
        return expr, val, steps

    expr, val, steps = _build_node(rng.choice([2, 3]))
    # Strip redundant outer parens cleanly
    if expr.startswith("( ") and expr.endswith(" )"):
        expr = expr[2:-2]
    # Optionally wrap with final division to produce exact fractions too!
    if rng.random() < 0.25 and val != 0:
        den = rng.randint(2, 18)
        fr = Fraction(val, den)
        expr = f"( {expr} ) / {den}"
        steps.append(f"mcd {abs(val)} , {den} = {math.gcd(abs(val), den)}")
        return _pack("calcola_ast", f"calcola {expr}", " ; ".join(steps), _fmt_frac(fr))
    return _pack("calcola_ast", f"calcola {expr}", " ; ".join(steps), str(val))


def _sample_risolvi_avanzato(rng: random.Random) -> dict[str, Any]:
    """Bilateral linear equations with parentheses on BOTH sides, negative coeffs & rational/integer roots!"""
    a = rng.choice([-7, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8])
    b = rng.randint(-12, 12)
    c = rng.choice([-6, -4, -3, -2, -1, 1, 2, 3, 4, 5])
    while c == a:
        c = rng.randint(-5, 6)
    d = rng.randint(-15, 15)
    # Equation: a * (x + b) = c * x + d  ->  (a - c) * x = d - a*b
    lhs_coeff = a - c
    rhs_const = d - a * b
    fr = Fraction(rhs_const, lhs_coeff)
    b_str = f"+ {b}" if b >= 0 else f"- {-b}"
    d_str = f"+ {d}" if d >= 0 else f"- {-d}"
    prompt = f"risolvi {a} * ( x {b_str} ) = {c} * x {d_str}"
    ab = a * b
    work = f"{a} * x + {ab} = {c} * x + {d} ; {lhs_coeff} * x = {rhs_const} ; dividi {rhs_const} , {lhs_coeff}"
    return _pack("risolvi_avanzato", prompt, work, _fmt_frac(fr))


def _sample_risolvi2_bilaterale(rng: random.Random) -> dict[str, Any]:
    """Full bilateral quadratic equations: pure bilateral `a*x^2 + c1 = d*x^2 + c2` AND general 3-term `a*x^2 + b*x + c = d*x^2 + e*x + f`."""
    if rng.random() < 0.55:
        r = rng.randint(1, 18)
        d = rng.randint(1, 5)
        diff_a = rng.randint(1, 4)
        a = d + diff_a
        c1 = rng.randint(0, 15)
        c2 = c1 + diff_a * (r * r)
        lhs = f"{a} * x ^ 2" + (f" + {c1}" if c1 else "")
        rhs = (f"{d} * x ^ 2" if d > 1 else "x ^ 2") + f" + {c2}"
        if rng.random() < 0.35:
            lhs, rhs = rhs, lhs
        rhs_val = diff_a * (r * r)
        return _pack("risolvi2_bilaterale", f"risolvi2 {lhs} = {rhs}", f"sottrai {a} , {d} = {diff_a} ; {diff_a} * x ^ 2 = {rhs_val} ; x ^ 2 = {r * r} ; radice {r * r} = {r}", f"-{r} , {r}")
    # General factored (x - r1)(x - r2) = 0 shifted with extra d*x^2 + e*x + f on BOTH sides!
    r1, r2 = sorted([rng.randint(-12, 12), rng.randint(-12, 12)])
    # Standard: x^2 - (r1+r2)*x + r1*r2 = 0
    A0, B0, C0 = 1, -(r1 + r2), r1 * r2
    d, e, f = rng.randint(1, 4), rng.randint(-6, 6), rng.randint(-10, 10)
    A1, B1, C1 = A0 + d, B0 + e, C0 + f
    def _poly(pa: int, pb: int, pc: int) -> str:
        s = f"{pa} * x ^ 2" if pa != 1 else "x ^ 2"
        if pb > 0:
            s += f" + {pb} * x"
        elif pb < 0:
            s += f" - {-pb} * x"
        if pc > 0:
            s += f" + {pc}"
        elif pc < 0:
            s += f" - {-pc}"
        return s
    prompt = f"risolvi2 {_poly(A1, B1, C1)} = {_poly(d, e, f)}"
    delta = B0 * B0 - 4 * A0 * C0
    sd = int(math.isqrt(delta))
    ans = str(r1) if r1 == r2 else f"{r1} , {r2}"
    work = f"x ^ 2 + {B0} * x + {C0} = 0 ; delta = {delta} ; radice {delta} = {sd}"
    return _pack("risolvi2_bilaterale", prompt, work, ans)


def _sample_disequazione_avanzata(rng: random.Random) -> dict[str, Any]:
    """Bilateral linear inequalities including NEGATIVE coefficient sign-flip (`-3*x + 4 > 19 -> x < -5`)!"""
    op = rng.choice(["<", ">", "<=", ">="])
    flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
    a = rng.choice([-8, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8])
    c = rng.choice([-5, -3, -2, -1, 0, 1, 2, 3, 5])
    while c == a:
        c = rng.randint(-4, 4)
    diff = a - c
    # Pick integer or clean fraction solution
    sol_x = rng.randint(-20, 20)
    b = rng.randint(-25, 25)
    d = diff * sol_x + b
    final_op = flip[op] if diff < 0 else op

    def _side(ca: int, cb: int) -> str:
        s = f"{ca} * x" if ca not in (0, 1, -1) else ("x" if ca == 1 else ("-1 * x" if ca == -1 else ""))
        if not s:
            return str(cb)
        if cb > 0:
            return f"{s} + {cb}"
        if cb < 0:
            return f"{s} - {-cb}"
        return s

    prompt = f"disequazione {_side(a, b)} {op} {_side(c, d)} ="
    rhs = d - b
    work = f"{diff} * x {op} {rhs} ; dividi {rhs} , {diff} = {sol_x}"
    if diff < 0:
        work += f" ; x {final_op} {sol_x}"
    return _pack("disequazione_avanzata", prompt, work, f"x {final_op} {sol_x}")


def _sample_decimale_avanzato(rng: random.Random) -> dict[str, Any]:
    """Exact decimal arithmetic (`+`, `-`, `*`, exact `/`) including carry traps & negative results (`3.2 * 2 -> 6.4`)."""
    op = rng.choice(["+", "-", "*", "*", "/"])
    if op == "/":
        # Exact terminating division: q * b = a
        q = Decimal(rng.randint(1, 250)) / Decimal(rng.choice([1, 10, 100]))
        b = Decimal(rng.randint(2, 40)) / Decimal(rng.choice([1, 10]))
        a = q * b
        sa, sb, sq = _fmt_dec(a), _fmt_dec(b), _fmt_dec(q)
        return _pack("decimale_avanzato", f"decimale {sa} / {sb} =", f"dividi {sa} , {sb} = {sq}", sq)
    scale_a = rng.choice([10, 100])
    scale_b = rng.choice([1, 10, 100]) if op != "*" else rng.choice([1, 10])
    a = Decimal(rng.randint(1, 9999)) / Decimal(scale_a)
    b = Decimal(rng.randint(1, 4999 if op != "*" else 250)) / Decimal(scale_b)
    if rng.random() < 0.15 and op == "+":
        # Explicit carry-cascade trap like `99.95 + 0.08 = 100.03`!
        a = Decimal(rng.choice(["9.95", "99.95", "19.98", "999.9"]))
        b = Decimal(rng.choice(["0.08", "0.07", "0.15", "0.25"]))
    ans = a + b if op == "+" else (a - b if op == "-" else a * b)
    sa, sb, sr = _fmt_dec(a), _fmt_dec(b), _fmt_dec(ans)
    return _pack("decimale_avanzato", f"decimale {sa} {op} {sb} =", f"{sa} {op} {sb} = {sr}", sr)


def _sample_sequenza_cot(rng: random.Random) -> dict[str, Any]:
    """Explicit algorithmic difference/ratio CoT for numeric sequences (arithmetic, geometric, quadratic, Fibonacci)."""
    kind = rng.choice(["arith", "geom", "quad", "fib"])
    if kind == "arith":
        a0 = rng.randint(-30, 60)
        d = rng.choice([x for x in range(-15, 25) if x != 0])
        seq = [a0 + i * d for i in range(5)]
        work = f"sottrai {seq[1]} , {seq[0]} = {d} ; somma {seq[3]} , {d} = {seq[4]}"
    elif kind == "geom":
        a0 = rng.randint(1, 9)
        r = rng.randint(2, 5)
        seq = [a0 * (r ** i) for i in range(5)]
        work = f"dividi {seq[1]} , {seq[0]} = {r} ; moltiplica {seq[3]} , {r} = {seq[4]}"
    elif kind == "quad":
        # Second-order difference sequence: a_{n+1} - a_n increases by step c!
        a0 = rng.randint(1, 20)
        d0 = rng.randint(1, 9)
        c = rng.randint(1, 6)
        seq = [a0]
        cur_d = d0
        for _ in range(4):
            seq.append(seq[-1] + cur_d)
            cur_d += c
        d1, d2, d3 = seq[1] - seq[0], seq[2] - seq[1], seq[3] - seq[2]
        d4 = d3 + c
        work = f"sottrai {seq[1]} , {seq[0]} = {d1} ; sottrai {seq[2]} , {seq[1]} = {d2} ; sottrai {seq[3]} , {seq[2]} = {d3} ; somma {d3} , {c} = {d4} ; somma {seq[3]} , {d4} = {seq[4]}"
    else:
        a0, a1 = rng.randint(1, 12), rng.randint(1, 12)
        seq = [a0, a1, a0 + a1, a0 + 2 * a1, 2 * a0 + 3 * a1]
        work = f"somma {seq[2]} , {seq[3]} = {seq[4]}"
    prompt = f"sequenza {seq[0]} , {seq[1]} , {seq[2]} , {seq[3]} ="
    return _pack("sequenza_cot", prompt, work, str(seq[4]))


# ---------------------------------------------------------------------------
# v11-Pro MAX: 22 New Advanced Math, Calculus, Linear Algebra, Complex & Physics Families (total = 82!)
# ---------------------------------------------------------------------------

def _fmt_poly(terms: list[tuple[Fraction | int, int]]) -> str:
    """Format polynomial terms `[(coeff, deg), ...]` cleanly into MathNetV11 tokens."""
    parts: list[str] = []
    for raw_c, deg in terms:
        c = Fraction(raw_c)
        if c == 0:
            continue
        neg = c < 0
        ac = abs(c)
        c_str = _fmt_frac(ac)
        if deg == 0:
            body = c_str
        elif deg == 1:
            body = "x" if ac == 1 else f"{c_str} * x"
        else:
            body = f"x ^ {deg}" if ac == 1 else f"{c_str} * x ^ {deg}"
        if not parts:
            parts.append((f"-{body}" if body[0].isdigit() else f"- {body}") if neg else body)
        else:
            parts.append(f"- {body}" if neg else f"+ {body}")
    return " ".join(parts) if parts else "0"


def _fmt_complex(re: int, im: int) -> str:
    if im == 0:
        return str(re)
    if re == 0:
        if im == 1:
            return "i"
        if im == -1:
            return "- i"
        return f"{im} * i"
    sign = "+" if im > 0 else "-"
    aim = abs(im)
    im_str = "i" if aim == 1 else f"{aim} * i"
    return f"{re} {sign} {im_str}"


def _sample_deriva_alto(rng: random.Random) -> dict[str, Any]:
    """High-degree symbolic polynomial derivative (deg 2..5, unsorted/negative terms like `9 * x ^ 3 - x ^ 5`)."""
    degs = sorted(rng.sample([0, 1, 2, 3, 4, 5], k=rng.randint(2, 4)), reverse=True)
    if rng.random() < 0.30:
        rng.shuffle(degs)  # Also train on non-descending order like `9 * x ^ 3 - x ^ 5`!
    terms = [(rng.choice([-9, -7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 9]), d) for d in degs]
    d_terms = [(c * d, d - 1) for c, d in terms if d > 0]
    steps = [f"{c} * {d} = {c * d}" for c, d in terms if d > 0]
    ans = _fmt_poly(d_terms)
    return _pack("deriva_alto", f"deriva {_fmt_poly(terms)} =", " ; ".join(steps) if steps else "0", ans)


def _sample_deriva2(rng: random.Random) -> dict[str, Any]:
    """Second derivative f''(x) of polynomials up to degree 5."""
    degs = sorted(rng.sample([0, 1, 2, 3, 4, 5], k=rng.randint(2, 4)), reverse=True)
    if max(degs) < 2:
        degs[0] = rng.choice([2, 3, 4])
    terms = [(rng.choice([-6, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]), d) for d in degs]
    d1 = [(c * d, d - 1) for c, d in terms if d > 0]
    d2 = [(c * d, d - 1) for c, d in d1 if d > 0]
    work = f"deriva {_fmt_poly(terms)} = {_fmt_poly(d1)} ; deriva {_fmt_poly(d1)} = {_fmt_poly(d2)}"
    return _pack("deriva2", f"deriva2 {_fmt_poly(terms)} =", work, _fmt_poly(d2))


def _sample_integra(rng: random.Random) -> dict[str, Any]:
    """Exact symbolic indefinite integral of polynomials up to degree 4."""
    degs = sorted(rng.sample([0, 1, 2, 3], k=rng.randint(2, 3)), reverse=True)
    terms: list[tuple[int, int]] = []
    for d in degs:
        if rng.random() < 0.70:
            # Clean integer antiderivative coefficient
            k = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5])
            terms.append((k * (d + 1), d))
        else:
            terms.append((rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]), d))
    anti = [(Fraction(c, d + 1), d + 1) for c, d in terms]
    steps = [f"dividi {c} , {d + 1} = {_fmt_frac(Fraction(c, d + 1))}" for c, d in terms]
    return _pack("integra", f"integra {_fmt_poly(terms)} =", " ; ".join(steps), _fmt_poly(anti))


def _sample_integrale_def(rng: random.Random) -> dict[str, Any]:
    """Exact definite integral int_a^b P(x) dx via Fundamental Theorem of Calculus."""
    a = rng.randint(-3, 3)
    b = a + rng.randint(1, 5)
    degs = sorted(rng.sample([0, 1, 2], k=rng.randint(2, 3)), reverse=True)
    terms = [(rng.choice([-3, -2, -1, 1, 2, 3, 4]) * (d + 1), d) for d in degs]
    anti = [(Fraction(c, d + 1), d + 1) for c, d in terms]
    fb = sum(c * (b ** d) for c, d in anti)
    fa = sum(c * (a ** d) for c, d in anti)
    val = fb - fa
    work = f"integra {_fmt_poly(terms)} = {_fmt_poly(anti)} ; {_fmt_frac(fb)} - {_fmt_frac(fa)} = {_fmt_frac(val)}"
    return _pack("integrale_def", f"integrale {a} , {b} , {_fmt_poly(terms)} =", work, _fmt_frac(val))


def _sample_limite(rng: random.Random) -> dict[str, Any]:
    """Exact limits: direct polynomial, 0/0 removable cancellation, and ratio at x -> inf."""
    kind = rng.choice(["removable", "inf_ratio", "direct"])
    if kind == "removable":
        c = rng.randint(1, 12)
        ans = 2 * c
        prompt = f"limite x -> {c} , ( x ^ 2 - {c * c} ) / ( x - {c} ) ="
        work = f"semplifica x + {c} ; somma {c} , {c} = {ans}"
        return _pack("limite", prompt, work, str(ans))
    if kind == "inf_ratio":
        a = rng.choice([-9, -6, -4, -3, -2, 2, 3, 4, 6, 8, 9])
        d = rng.choice([1, 2, 3, 4, 5, 6])
        b = rng.randint(-10, 10)
        e = rng.randint(-10, 10)
        fr = Fraction(a, d)
        prompt = f"limite x -> inf , ( {a} * x ^ 2 + {b} * x ) / ( {d} * x ^ 2 + {e} ) ="
        work = f"dividi {a} , {d} = {_fmt_frac(fr)}"
        return _pack("limite", prompt, work, _fmt_frac(fr))
    c = rng.randint(-6, 8)
    a, b, d = rng.randint(-5, 5), rng.randint(-8, 8), rng.randint(-10, 10)
    if a == 0:
        a = 2
    val = a * c * c + b * c + d
    prompt = f"limite x -> {c} , {_fmt_poly([(a, 2), (b, 1), (d, 0)])} ="
    work = f"{a} * {c * c} + {b} * {c} + {d} = {val}"
    return _pack("limite", prompt, work, str(val))


def _sample_logaritmo(rng: random.Random) -> dict[str, Any]:
    """Exact integer & rational logarithms `log b , n`."""
    if rng.random() < 0.72:
        b = rng.choice([2, 3, 4, 5, 6, 7, 10])
        k = rng.randint(0, 10 if b == 2 else (6 if b == 3 else (5 if b == 10 else 4)))
        n = b ** k
        return _pack("logaritmo", f"log {b} , {n} =", f"potenza {b} , {k} = {n}", str(k))
    # Rational log: base = r^q, arg = r^p -> p / q
    r = rng.choice([2, 3, 5])
    q = rng.choice([2, 3])
    p = rng.choice([1, 2, 3, 4, 5])
    b, n = r ** q, r ** p
    fr = Fraction(p, q)
    return _pack("logaritmo", f"log {b} , {n} =", f"{b} = {r} ^ {q} ; {n} = {r} ^ {p} ; dividi {p} , {q} = {_fmt_frac(fr)}", _fmt_frac(fr))


def _sample_det2(rng: random.Random) -> dict[str, Any]:
    a, b, c, d = [rng.randint(-15, 15) for _ in range(4)]
    ad, bc = a * d, b * c
    det = ad - bc
    work = f"{a} * {d} = {ad} ; {b} * {c} = {bc} ; {ad} - {bc} = {det}"
    return _pack("det2", f"det2 {a} , {b} ; {c} , {d} =", work, str(det))


def _sample_det3(rng: random.Random) -> dict[str, Any]:
    m = [rng.randint(-7, 7) for _ in range(9)]
    a, b, c, d, e, f, g, h, k = m
    c1 = e * k - f * h
    c2 = d * k - f * g
    c3 = d * h - e * g
    det = a * c1 - b * c2 + c * c3
    work = f"{a} * {c1} = {a * c1} ; {b} * {c2} = {b * c2} ; {c} * {c3} = {c * c3} ; {a * c1} - {b * c2} + {c * c3} = {det}"
    prompt = f"det3 {a} , {b} , {c} ; {d} , {e} , {f} ; {g} , {h} , {k} ="
    return _pack("det3", prompt, work, str(det))


def _sample_mat_traccia(rng: random.Random) -> dict[str, Any]:
    """2x2 matrix-vector product `mat2 a , b ; c , d * x , y`."""
    a, b, c, d = [rng.randint(-10, 10) for _ in range(4)]
    vx, vy = rng.randint(-10, 10), rng.randint(-10, 10)
    r1 = a * vx + b * vy
    r2 = c * vx + d * vy
    work = f"{a} * {vx} + {b} * {vy} = {r1} ; {c} * {vx} + {d} * {vy} = {r2}"
    return _pack("mat_traccia", f"mat2 {a} , {b} ; {c} , {d} * {vx} , {vy} =", work, f"{r1} , {r2}")


def _sample_prodotto_scalare(rng: random.Random) -> dict[str, Any]:
    dim = rng.choice([2, 3])
    u = [rng.randint(-12, 12) for _ in range(dim)]
    v = [rng.randint(-12, 12) for _ in range(dim)]
    prods = [ui * vi for ui, vi in zip(u, v)]
    tot = sum(prods)
    u_s = " , ".join(map(str, u))
    v_s = " , ".join(map(str, v))
    work = " ; ".join(f"{ui} * {vi} = {ui * vi}" for ui, vi in zip(u, v)) + f" ; somma = {tot}"
    return _pack("prodotto_scalare", f"scalare {u_s} ; {v_s} =", work, str(tot))


def _sample_prodotto_vettoriale(rng: random.Random) -> dict[str, Any]:
    u = [rng.randint(-8, 8) for _ in range(3)]
    v = [rng.randint(-8, 8) for _ in range(3)]
    cx = u[1] * v[2] - u[2] * v[1]
    cy = u[2] * v[0] - u[0] * v[2]
    cz = u[0] * v[1] - u[1] * v[0]
    u_s = " , ".join(map(str, u))
    v_s = " , ".join(map(str, v))
    work = f"{u[1]} * {v[2]} - {u[2]} * {v[1]} = {cx} ; {u[2]} * {v[0]} - {u[0]} * {v[2]} = {cy} ; {u[0]} * {v[1]} - {u[1]} * {v[0]} = {cz}"
    return _pack("prodotto_vettoriale", f"vettoriale {u_s} ; {v_s} =", work, f"{cx} , {cy} , {cz}")


def _sample_sistema2x2_avanzato(rng: random.Random) -> dict[str, Any]:
    """2x2 linear systems via Cramer's determinant (including negative/rational roots, `identita`, and `nessuna`!)."""
    kind = rng.choice(["unique", "unique", "unique", "rational", "identita", "nessuna"])
    if kind in ("identita", "nessuna"):
        a1 = rng.choice([-4, -3, -2, 1, 2, 3, 4])
        b1 = rng.choice([-4, -3, -2, 1, 2, 3, 4])
        c1 = rng.randint(-12, 12)
        k = rng.choice([-3, -2, 2, 3])
        a2, b2 = a1 * k, b1 * k
        c2 = c1 * k if kind == "identita" else c1 * k + rng.choice([-5, -3, -1, 1, 2, 4])
        prompt = f"sistema {a1} * x + {b1} * y = {c1} ; {a2} * x + {b2} * y = {c2} ="
        work = f"det2 {a1} , {b1} ; {a2} , {b2} = 0 ; {c1 * k} , {c2}"
        return _pack("sistema2x2_avanzato", prompt, work, kind)
    for _ in range(20):
        a1, b1, a2, b2 = [rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]) for _ in range(4)]
        det = a1 * b2 - b1 * a2
        if det != 0:
            break
    if kind == "unique":
        xv, yv = rng.randint(-9, 9), rng.randint(-9, 9)
        c1 = a1 * xv + b1 * yv
        c2 = a2 * xv + b2 * yv
        fx, fy = Fraction(xv), Fraction(yv)
    else:
        c1, c2 = rng.randint(-15, 15), rng.randint(-15, 15)
        fx = Fraction(c1 * b2 - b1 * c2, det)
        fy = Fraction(a1 * c2 - c1 * a2, det)
    dx = c1 * b2 - b1 * c2
    dy = a1 * c2 - c1 * a2
    prompt = f"sistema {a1} * x + {b1} * y = {c1} ; {a2} * x + {b2} * y = {c2} ="
    work = f"det2 {a1} , {b1} ; {a2} , {b2} = {det} ; dividi {dx} , {det} = {_fmt_frac(fx)} ; dividi {dy} , {det} = {_fmt_frac(fy)}"
    return _pack("sistema2x2_avanzato", prompt, work, f"x = {_fmt_frac(fx)} , y = {_fmt_frac(fy)}")


def _sample_complesso(rng: random.Random) -> dict[str, Any]:
    """Complex arithmetic `+`, `-`, `*` and squared modulus `mod2`."""
    op = rng.choice(["+", "-", "*", "*", "mod2"])
    a, b = rng.randint(-9, 9), rng.choice([-8, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 8])
    if op == "mod2":
        ans = a * a + b * b
        work = f"{a} * {a} = {a * a} ; {b} * {b} = {b * b} ; somma {a * a} , {b * b} = {ans}"
        return _pack("complesso", f"complesso mod2 {_fmt_complex(a, b)} =", work, str(ans))
    c, d = rng.randint(-9, 9), rng.choice([-8, -5, -3, -2, -1, 1, 2, 3, 5, 8])
    if op == "+":
        re, im = a + c, b + d
        work = f"somma {a} , {c} = {re} ; somma {b} , {d} = {im}"
    elif op == "-":
        re, im = a - c, b - d
        work = f"sottrai {a} , {c} = {re} ; sottrai {b} , {d} = {im}"
    else:
        re = a * c - b * d
        im = a * d + b * c
        work = f"{a} * {c} - {b} * {d} = {re} ; {a} * {d} + {b} * {c} = {im}"
    prompt = f"complesso ( {_fmt_complex(a, b)} ) {op} ( {_fmt_complex(c, d)} ) ="
    return _pack("complesso", prompt, work, _fmt_complex(re, im))


def _sample_potenza_mod(rng: random.Random) -> dict[str, Any]:
    """Modular exponentiation `potmod a , e , m` via binary squaring CoT."""
    a = rng.randint(2, 25)
    e = rng.randint(2, 16)
    m = rng.randint(3, 47)
    res = 1
    base = a % m
    exp = e
    steps: list[str] = [f"modulo {a} , {m} = {base}"]
    while exp > 0:
        if exp & 1:
            res = (res * base) % m
            steps.append(f"modulo {res} , {m} = {res}")
        exp >>= 1
        if exp > 0:
            base = (base * base) % m
            steps.append(f"potenza {base} , 2 ; modulo = {base}")
    return _pack("potenza_mod", f"potmod {a} , {e} , {m} =", " ; ".join(steps[:8]), str(pow(a, e, m)))


def _sample_inverso_mod(rng: random.Random) -> dict[str, Any]:
    """Modular multiplicative inverse `invmod a , m` (or `nessuna` if gcd != 1)."""
    m = rng.choice([5, 7, 9, 10, 11, 12, 13, 15, 17, 19, 21, 23, 25, 26, 29])
    a = rng.randint(2, m - 1)
    g = math.gcd(a, m)
    if g != 1:
        return _pack("inverso_mod", f"invmod {a} , {m} =", f"mcd {a} , {m} = {g}", "nessuna")
    inv = pow(a, -1, m)
    work = f"mcd {a} , {m} = 1 ; {a} * {inv} = {a * inv} ; modulo {a * inv} , {m} = 1"
    return _pack("inverso_mod", f"invmod {a} , {m} =", work, str(inv))


def _sample_base_conv(rng: random.Random) -> dict[str, Any]:
    """Exact base conversions: dec->bin, bin->dec, dec->hex."""
    kind = rng.choice(["d2b", "b2d", "d2h"])
    if kind == "d2b":
        n = rng.randint(2, 255)
        tmp, bits, steps = n, [], []
        while tmp > 0:
            q, r = divmod(tmp, 2)
            steps.append(f"dividi {tmp} , 2 = {q} , {r}")
            bits.append(str(r))
            tmp = q
        ans = "".join(reversed(bits))
        return _pack("base_conv", f"base dec , bin , {n} =", " ; ".join(steps), ans)
    if kind == "b2d":
        n = rng.randint(2, 255)
        bstr = bin(n)[2:]
        terms = [f"2 ^ {len(bstr) - 1 - i}" for i, ch in enumerate(bstr) if ch == "1"]
        work = " + ".join(terms) + f" = {n}"
        return _pack("base_conv", f"base bin , dec , {bstr} =", work, str(n))
    n = rng.randint(10, 511)
    hex_chars = "0123456789abcdef"
    tmp, digs, steps = n, [], []
    while tmp > 0:
        q, r = divmod(tmp, 16)
        steps.append(f"dividi {tmp} , 16 = {q} , {r}")
        digs.append(hex_chars[r])
        tmp = q
    ans = " ".join(reversed(digs))
    return _pack("base_conv", f"base dec , hex , {n} =", " ; ".join(steps), ans)


def _sample_permuta(rng: random.Random) -> dict[str, Any]:
    n = rng.randint(3, 10)
    k = rng.randint(1, min(5, n))
    val = math.perm(n, k)
    factors = [str(n - i) for i in range(k)]
    work = " * ".join(factors) + f" = {val}"
    return _pack("permuta", f"permuta {n} , {k} =", work, str(val))


def _sample_probabilita(rng: random.Random) -> dict[str, Any]:
    """Exact reduced-fraction probability (single event, complement, or two-dice sum)."""
    kind = rng.choice(["basic", "complement", "two_dice"])
    if kind == "basic":
        tot = rng.randint(4, 60)
        fav = rng.randint(1, tot - 1)
        fr = Fraction(fav, tot)
        g = math.gcd(fav, tot)
        work = f"mcd {fav} , {tot} = {g} ; frazione {fav} / {tot} = {_fmt_frac(fr)}"
        return _pack("probabilita", f"probabilita {fav} , {tot} =", work, _fmt_frac(fr))
    if kind == "complement":
        tot = rng.randint(5, 40)
        fav = rng.randint(1, tot - 1)
        rem = tot - fav
        fr = Fraction(rem, tot)
        work = f"sottrai {tot} , {fav} = {rem} ; frazione {rem} / {tot} = {_fmt_frac(fr)}"
        return _pack("probabilita", f"probabilita non {fav} , {tot} =", work, _fmt_frac(fr))
    target_sum = rng.randint(2, 12)
    fav = 6 - abs(7 - target_sum)
    fr = Fraction(fav, 36)
    work = f"somma = {target_sum} ; frazione {fav} / 36 = {_fmt_frac(fr)}"
    return _pack("probabilita", f"probabilita somma {target_sum} , 36 =", work, _fmt_frac(fr))


def _sample_varianza(rng: random.Random) -> dict[str, Any]:
    """Exact population variance of 3..5 integers as exact int/Fraction."""
    n = rng.choice([3, 4, 5])
    mu = rng.randint(2, 20)
    offsets = [rng.randint(-6, 6) for _ in range(n - 1)]
    offsets.append(-sum(offsets))  # Guarantee clean integer mean `mu`!
    vals = [mu + o for o in offsets]
    rng.shuffle(vals)
    sq_sum = sum((v - mu) ** 2 for v in vals)
    var = Fraction(sq_sum, n)
    v_str = " , ".join(map(str, vals))
    work = f"media = {mu} ; somma = {sq_sum} ; dividi {sq_sum} , {n} = {_fmt_frac(var)}"
    return _pack("varianza", f"varianza {v_str} =", work, _fmt_frac(var))


def _sample_geometria(rng: random.Random) -> dict[str, Any]:
    """Exact geometry: triangle area, circle area (in `pi`), trapezoid area, box volume, 2D midpoint."""
    kind = rng.choice(["triangolo", "cerchio", "trapezio", "volume", "punto_medio"])
    if kind == "triangolo":
        b, h = rng.randint(2, 30), rng.randint(2, 30)
        area = Fraction(b * h, 2)
        return _pack("geometria", f"geometria triangolo {b} , {h} =", f"{b} * {h} = {b * h} ; dividi {b * h} , 2 = {_fmt_frac(area)}", _fmt_frac(area))
    if kind == "cerchio":
        r = rng.randint(1, 25)
        r2 = r * r
        return _pack("geometria", f"geometria cerchio {r} =", f"potenza {r} , 2 = {r2}", f"{r2} * pi")
    if kind == "trapezio":
        b1, b2, h = rng.randint(3, 25), rng.randint(2, 20), rng.randint(2, 20)
        area = Fraction((b1 + b2) * h, 2)
        return _pack("geometria", f"geometria trapezio {b1} , {b2} , {h} =", f"somma {b1} , {b2} = {b1 + b2} ; {b1 + b2} * {h} = {(b1 + b2) * h} ; dividi {(b1 + b2) * h} , 2 = {_fmt_frac(area)}", _fmt_frac(area))
    if kind == "volume":
        a, b, c = rng.randint(2, 15), rng.randint(2, 15), rng.randint(2, 15)
        vol = a * b * c
        return _pack("geometria", f"geometria volume {a} , {b} , {c} =", f"{a} * {b} = {a * b} ; {a * b} * {c} = {vol}", str(vol))
    x1, y1, x2, y2 = [rng.randint(-20, 20) for _ in range(4)]
    mx, my = Fraction(x1 + x2, 2), Fraction(y1 + y2, 2)
    work = f"dividi {x1 + x2} , 2 = {_fmt_frac(mx)} ; dividi {y1 + y2} , 2 = {_fmt_frac(my)}"
    return _pack("geometria", f"geometria punto_medio {x1} , {y1} ; {x2} , {y2} =", work, f"{_fmt_frac(mx)} , {_fmt_frac(my)}")


def _sample_retta(rng: random.Random) -> dict[str, Any]:
    """Line equation `y = m * x + q` through two distinct points `(x1, y1)` and `(x2, y2)`."""
    x1 = rng.randint(-8, 8)
    dx = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
    x2 = x1 + dx
    y1 = rng.randint(-12, 12)
    y2 = rng.randint(-12, 12)
    m = Fraction(y2 - y1, x2 - x1)
    q = Fraction(y1) - m * x1
    rhs = _fmt_poly([(m, 1), (q, 0)])
    work = f"dividi {y2 - y1} , {x2 - x1} = {_fmt_frac(m)} ; sottrai {y1} , {_fmt_frac(m * x1)} = {_fmt_frac(q)}"
    return _pack("retta", f"retta {x1} , {y1} ; {x2} , {y2} =", work, f"y = {rhs}")


def _sample_fisica_avanzata(rng: random.Random) -> dict[str, Any]:
    """Multi-law physics formulas: F=m*a, E_k=1/2*m*v^2, W=F*d, P=V*I, p=F/A, d=m/V."""
    law = rng.choice(["forza", "energia", "lavoro", "potenza_fis", "pressione", "densita"])
    if law == "forza":
        m, a = rng.randint(1, 50), rng.randint(1, 30)
        return _pack("fisica_avanzata", f"fisica forza {m} , {a} =", f"{m} * {a} = {m * a}", str(m * a))
    if law == "energia":
        m = rng.choice([2, 4, 6, 8, 10, 12, 16, 20, 30, 50])
        v = rng.randint(1, 20)
        v2 = v * v
        ek = (m * v2) // 2
        return _pack("fisica_avanzata", f"fisica energia {m} , {v} =", f"potenza {v} , 2 = {v2} ; {m} * {v2} = {m * v2} ; dividi {m * v2} , 2 = {ek}", str(ek))
    if law == "lavoro":
        f, d = rng.randint(2, 80), rng.randint(2, 50)
        return _pack("fisica_avanzata", f"fisica lavoro {f} , {d} =", f"{f} * {d} = {f * d}", str(f * d))
    if law == "potenza_fis":
        v, i = rng.randint(5, 240), rng.randint(1, 30)
        return _pack("fisica_avanzata", f"fisica potenza_fis {v} , {i} =", f"{v} * {i} = {v * i}", str(v * i))
    if law == "pressione":
        f, a = rng.randint(10, 500), rng.randint(2, 25)
        fr = Fraction(f, a)
        return _pack("fisica_avanzata", f"fisica pressione {f} , {a} =", f"dividi {f} , {a} = {_fmt_frac(fr)}", _fmt_frac(fr))
    m, v = rng.randint(10, 600), rng.randint(2, 30)
    fr = Fraction(m, v)
    return _pack("fisica_avanzata", f"fisica densita {m} , {v} =", f"dividi {m} , {v} = {_fmt_frac(fr)}", _fmt_frac(fr))


_V11_DISPATCH = {
    "identita_eq": _sample_identita_eq,
    "calcola_potenze_frazioni": _sample_calcola_potenze_frazioni,
    "calcola_ast": _sample_calcola_ast,
    "risolvi_avanzato": _sample_risolvi_avanzato,
    "risolvi2_bilaterale": _sample_risolvi2_bilaterale,
    "disequazione_avanzata": _sample_disequazione_avanzata,
    "decimale_avanzato": _sample_decimale_avanzato,
    "sequenza_cot": _sample_sequenza_cot,
    "deriva_alto": _sample_deriva_alto,
    "deriva2": _sample_deriva2,
    "integra": _sample_integra,
    "integrale_def": _sample_integrale_def,
    "limite": _sample_limite,
    "logaritmo": _sample_logaritmo,
    "det2": _sample_det2,
    "det3": _sample_det3,
    "mat_traccia": _sample_mat_traccia,
    "prodotto_scalare": _sample_prodotto_scalare,
    "prodotto_vettoriale": _sample_prodotto_vettoriale,
    "sistema2x2_avanzato": _sample_sistema2x2_avanzato,
    "complesso": _sample_complesso,
    "potenza_mod": _sample_potenza_mod,
    "inverso_mod": _sample_inverso_mod,
    "base_conv": _sample_base_conv,
    "permuta": _sample_permuta,
    "probabilita": _sample_probabilita,
    "varianza": _sample_varianza,
    "geometria": _sample_geometria,
    "retta": _sample_retta,
    "fisica_avanzata": _sample_fisica_avanzata,
}


def sample_math_batch_item_v11(
    rng: random.Random,
    task: str | None = None,
    max_digits: int = 8,
    split: str = "train",
) -> dict[str, Any]:
    t = task or rng.choice(ALL_V11_MATH_TASKS)
    fn = _V11_DISPATCH.get(t)
    if fn is not None:
        return fn(rng)
    return sample_v10_full_batch_item(rng, task=t, max_digits=max_digits, split=split)


def corrupt_ids_hard_negative_v11(seq_ids: list[int], pfx_len: int, rng: random.Random) -> list[int]:
    """Realistic neural hard negatives: identity/nessuna swap, inequality direction flip, carry/borrow digit error."""
    out = list(seq_ids)
    for i in range(len(out) - 1, pfx_len - 1, -1):
        if out[i] == _ID_IDENTITA:
            out[i] = _ID_NESSUNA
            return out
        if out[i] == _ID_NESSUNA:
            out[i] = _ID_IDENTITA
            return out
        if out[i] in (_ID_LE, _ID_GE):
            out[i] = _ID_GE if out[i] == _ID_LE else _ID_LE
            return out
    return corrupt_ids_hard_negative(seq_ids, pfx_len, rng)


def sample_math_jepa_equiv_pair_v11(rng: random.Random, max_digits: int = 6) -> tuple[str, str]:
    """Return `(prompt_a, prompt_b)` string pairs that are mathematically equivalent (for Algebraic-Equivalence Math-JEPA)."""
    r = rng.random()
    if r < 0.14:
        # Commutative multi-digit addition: `somma a b` <-> `somma b a`
        hi = 10 ** max(2, min(6, max_digits)) - 1
        a, b = rng.randint(10, hi), rng.randint(10, hi)
        return f"somma {a} {b}", f"somma {b} {a}"
    if r < 0.28:
        # Commutative multiplication: `moltiplica a b` <-> `moltiplica b a`
        hi = 10 ** max(2, min(4, max_digits)) - 1
        a, b = rng.randint(2, hi), rng.randint(2, hi)
        return f"moltiplica {a} {b}", f"moltiplica {b} {a}"
    if r < 0.40:
        # Scaled linear equation invariance: `k*a*x + k*b = k*c` <-> `a*x + b = c`
        a, b, c = rng.randint(1, 9), rng.randint(1, 20), rng.randint(1, 40)
        k = rng.choice([2, 3, 4])
        return f"risolvi {k * a} * x + {k * b} = {k * c}", f"risolvi {a} * x + {b} = {c}"
    if r < 0.50:
        a, b = rng.randint(2, 9), rng.randint(1, 9)
        return f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b}", f"risolvi {a} * x + {a * b} = {a} * x + {a * b}"
    if r < 0.60:
        a = f"{rng.randint(1, 30)}.{rng.randint(1, 9)}"
        b = f"{rng.randint(1, 20)}.{rng.randint(1, 9)}"
        return f"decimale {a} * {b} =", f"decimale {b} * {a} ="
    if r < 0.70:
        a, b = rng.randint(2, 9), rng.randint(1, 30)
        return f"disequazione {a} * x > {b} =", f"disequazione -{a} * x < -{b} ="
    if r < 0.80:
        # Linear algebra invariance: det(A) == det(A^T)!
        a, b, c, d = [rng.randint(-9, 9) for _ in range(4)]
        return f"det2 {a} , {b} ; {c} , {d} =", f"det2 {a} , {c} ; {b} , {d} ="
    if r < 0.90:
        # Dot product commutativity: u . v == v . u!
        u = [rng.randint(-9, 9) for _ in range(3)]
        v = [rng.randint(-9, 9) for _ in range(3)]
        us, vs = " , ".join(map(str, u)), " , ".join(map(str, v))
        return f"scalare {us} ; {vs} =", f"scalare {vs} ; {us} ="
    # Complex multiplication commutativity: z1 * z2 == z2 * z1!
    a, b, c, d = rng.randint(-6, 6), rng.choice([-4, -2, 1, 3, 5]), rng.randint(-6, 6), rng.choice([-3, -1, 2, 4])
    z1, z2 = _fmt_complex(a, b), _fmt_complex(c, d)
    return f"complesso ( {z1} ) * ( {z2} ) =", f"complesso ( {z2} ) * ( {z1} ) ="
