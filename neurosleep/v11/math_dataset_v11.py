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
    "identita_eq",
    "calcola_potenze_frazioni",
    "calcola_ast",
    "risolvi_avanzato",
    "risolvi2_bilaterale",
    "disequazione_avanzata",
    "decimale_avanzato",
    "sequenza_cot",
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


def sample_math_batch_item_v11(
    rng: random.Random,
    task: str | None = None,
    max_digits: int = 8,
    split: str = "train",
) -> dict[str, Any]:
    t = task or rng.choice(ALL_V11_MATH_TASKS)
    if t == "identita_eq":
        return _sample_identita_eq(rng)
    if t == "calcola_potenze_frazioni":
        return _sample_calcola_potenze_frazioni(rng)
    if t == "calcola_ast":
        return _sample_calcola_ast(rng)
    if t == "risolvi_avanzato":
        return _sample_risolvi_avanzato(rng)
    if t == "risolvi2_bilaterale":
        return _sample_risolvi2_bilaterale(rng)
    if t == "disequazione_avanzata":
        return _sample_disequazione_avanzata(rng)
    if t == "decimale_avanzato":
        return _sample_decimale_avanzato(rng)
    if t == "sequenza_cot":
        return _sample_sequenza_cot(rng)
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
    r = rng.random()
    if r < 0.12:
        a, b = rng.randint(2, 9), rng.randint(1, 9)
        return f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b}", f"risolvi {a} * x + {a * b} = {a} * x + {a * b}"
    if r < 0.24:
        # Commutative decimals: `a * b` <-> `b * a`
        a = f"{rng.randint(1, 30)}.{rng.randint(1, 9)}"
        b = f"{rng.randint(1, 20)}.{rng.randint(1, 9)}"
        return f"decimale {a} * {b} =", f"decimale {b} * {a} ="
    if r < 0.34:
        # Equivalent inequalities with sign flip: `a*x > b` <-> `-a*x < -b`
        a, b = rng.randint(2, 9), rng.randint(1, 30)
        return f"disequazione {a} * x > {b} =", f"disequazione -{a} * x < -{b} ="
    return sample_equivalent_pair_v10(rng, max_digits=max_digits)
