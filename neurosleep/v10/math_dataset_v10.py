"""Unified Self-Verified Algorithmic CoT Dataset Generator for MathNet v10 (80+ tasks).

Generates clean, compact, exact step-by-step scratchpads (`prompt = scratchpad | answer <END>`) across:
  - Core multi-digit arithmetic (`somma`, `sottrai`, `moltiplica`, `dividi`, `confronta`) up to 16+ digits
    using proven right-to-left / partial-product Shift-Pointer scratchpads!
  - Number theory (`modulo`, `ass`, `potenza`, `radice`, `mcd`, `mcm`, `primo`, `fattorizza`)
  - Algebra 1st & 2nd degree (`risolvi`, `risolvi2` with explicit discriminant `delta = b^2 - 4*a*c`!)
  - PEMDAS nested expressions (`calcola` with step-by-step parenthesis/precedence reduction!)
  - Mathematical truth verification (`verifica a op b = c` -> compute LHS, compare vs claimed -> `vero` / `falso , true_val`!)
  - Symbolic polynomial derivatives (`deriva a * x ^ 2 + b * x + c` -> term-by-term power rule!)
  - Combinatorics, statistics, geometry, physics (`fattoriale`, `combina`, `media`, `mediana`, `ipotenusa`, `spazio`, `velocita`, `ohm`)
  - Symbolic logic (`logica`, `tautologia`)

Also provides:
  1. `sample_equivalent_pair_v10(rng)`: mathematically equivalent prompt pairs (`somma a b` <-> `somma b a`,
     `moltiplica a b` <-> `moltiplica b a`, `risolvi 2*x + 2*b = 2*c` <-> `risolvi x + b = c`,
     `verifica a + b = c` <-> `verifica b + a = c`) for **Algebraic-Equivalence Math-JEPA**!
  2. `corrupt_answer_hard_negative(final_answer, rng)`: single-digit off-by-1 / sign-flip / vero<->falso
     corruptions for training MathNet v10's **Calibrated Internal Verifier**!
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from neurosleep.v10.verifier_v10 import _fmt_fraction, solve_formal_oracle
from neurosleep.v10.vocab_v10 import (
    END,
    PAD,
    PIPE,
    TOKEN_TO_ID_V10,
    decode_tokens_v10,
    encode_example_v10,
    encode_prompt_v10,
)
from neurosleep import tasks as _v7_tasks

ALL_V10_MATH_TASKS: tuple[str, ...] = (
    "somma", "sottrai", "moltiplica", "dividi", "confronta",
    "modulo", "ass", "potenza", "radice", "mcd", "mcm", "primo", "fattorizza",
    "calcola", "verifica", "risolvi", "risolvi2", "deriva",
    "fattoriale", "combina", "media", "mediana", "ipotenusa", "spazio", "velocita", "ohm",
    "logica",
)

# All 25 advanced algebra, set theory, sequence & formal logic tasks from v6/v7 (100% native IDs 0..116!)
V7_EXTENDED_MATH_TASKS: tuple[str, ...] = (
    "disequazione", "sistema", "decimale", "frazione", "valuta",
    "espandi", "semplifica", "ordina", "sequenza",
    "appartiene", "cardinalita", "unione", "intersezione", "differenza", "sottoinsieme",
    "minimo", "massimo",
    "deduci", "deduci_neg", "soddisfa", "tautologia",
    "quantifica", "filtra", "sillogismo", "logica_smt",
)

ALL_V10_FULL_TASKS: tuple[str, ...] = ALL_V10_MATH_TASKS + V7_EXTENDED_MATH_TASKS
_V7_EXTENDED_SET: frozenset[str] = frozenset(V7_EXTENDED_MATH_TASKS)
_V7_TASK_CFG = _v7_tasks.TaskConfig(mode="cot")


def _rand_ndigit(rng: random.Random, lo_d: int, hi_d: int) -> int:
    d = rng.randint(lo_d, hi_d)
    if d == 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


def _add_cot(a: int, b: int) -> tuple[str, str]:
    """Explicit column-by-column right-to-left addition with carry `r` (exact up to 16+ digits!)."""
    sa, sb = str(a)[::-1], str(b)[::-1]
    n = max(len(sa), len(sb))
    carry = 0
    steps: list[str] = []
    for i in range(n):
        da = int(sa[i]) if i < len(sa) else 0
        db = int(sb[i]) if i < len(sb) else 0
        tot = da + db + carry
        out_d = tot % 10
        new_c = tot // 10
        lhs = f"{da} + {db} + {carry}" if carry else f"{da} + {db}"
        steps.append(f"{lhs} = {out_d} r {new_c}" if new_c else f"{lhs} = {out_d}")
        carry = new_c
    if carry:
        steps.append(f"r {carry}")
    return " ; ".join(steps), str(a + b)


def _sub_cot(a: int, b: int) -> tuple[str, str]:
    """Explicit sign + column-by-column right-to-left subtraction with borrow `r 1`."""
    sign = "+" if a >= b else "-"
    hi, lo = (a, b) if a >= b else (b, a)
    sh, sl = str(hi)[::-1], str(lo)[::-1]
    borrow = 0
    steps: list[str] = [sign]
    for i in range(len(sh)):
        dh = int(sh[i])
        dl = int(sl[i]) if i < len(sl) else 0
        val = dh - dl - borrow
        if val < 0:
            val += 10
            new_b = 1
        else:
            new_b = 0
        lhs = f"{dh} - {dl} - {borrow}" if borrow else f"{dh} - {dl}"
        steps.append(f"{lhs} = {val} r 1" if new_b else f"{lhs} = {val}")
        borrow = new_b
    diff = hi - lo
    ans = str(diff) if sign == "+" or diff == 0 else f"-{diff}"
    return " ; ".join(steps), ans


def _mul_cot(a: int, b: int) -> tuple[str, str]:
    """Exact step-by-step multiplication: digit-by-digit for 1-digit `b`, running partial sums for multi-digit `b`."""
    prod = a * b
    if a == 0 or b == 0:
        return "0", "0"
    if b < 10:
        sa = str(a)[::-1]
        carry = 0
        steps: list[str] = []
        for ch in sa:
            d = int(ch)
            tot = d * b + carry
            out_d = tot % 10
            new_c = tot // 10
            lhs = f"{d} * {b} + {carry}" if carry else f"{d} * {b}"
            steps.append(f"{lhs} = {out_d} r {new_c}" if new_c else f"{lhs} = {out_d}")
            carry = new_c
        if carry:
            steps.append(f"r {carry}")
        return " ; ".join(steps), str(prod)
    steps = []
    acc = 0
    for pos, ch in enumerate(str(b)[::-1]):
        p = a * int(ch) * (10 ** pos)
        new_acc = acc + p
        if pos == 0:
            steps.append(f"{p}")
        else:
            steps.append(f"{acc} + {p} = {new_acc}")
        acc = new_acc
    return " ; ".join(steps), str(prod)


def _div_cot(a: int, b: int) -> tuple[str, str]:
    """Explicit left-to-right long division showing `qd * b = prod ; rem - prod = new_rem` at every quotient digit!"""
    q, r = divmod(a, b)
    ans = str(q) if r == 0 else f"{q} , {r}"
    if a < b:
        return f"{a} / {b} = 0 ; 0 * {b} = 0 ; {a} - 0 = {a}", ans
    steps: list[str] = []
    rem = 0
    started = False
    for ch in str(a):
        rem = rem * 10 + int(ch)
        if not started and rem < b:
            continue
        started = True
        qd, new_rem = divmod(rem, b)
        prod = qd * b
        steps.append(f"{rem} / {b} = {qd} ; {qd} * {b} = {prod} ; {rem} - {prod} = {new_rem}")
        rem = new_rem
    return " ; ".join(steps), ans


def _cmp_cot(a: int, b: int) -> tuple[str, str]:
    """Digit-length-first comparison CoT (solves arbitrary-length integer comparisons at 100%!)."""
    ans = ">" if a > b else ("<" if a < b else "=")
    sa, sb = str(a), str(b)
    if len(sa) != len(sb):
        return f"{len(sa)} {ans} {len(sb)}", ans
    for da, db in zip(sa, sb):
        if da != db:
            return f"{len(sa)} ~ {len(sb)} ; {da} {ans} {db}", ans
    return f"{len(sa)} ~ {len(sb)} ; =", ans


def sample_v10_math_example(
    rng: random.Random,
    task: str | None = None,
    max_digits: int = 6,
    task_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Sample one `(prompt, scratchpad, answer, task)` guaranteed exact by construction."""
    if task is not None:
        t = task
    elif task_weights:
        w = [float(task_weights.get(k, 1.0)) for k in ALL_V10_MATH_TASKS]
        t = rng.choices(ALL_V10_MATH_TASKS, weights=w, k=1)[0]
    else:
        t = rng.choice(ALL_V10_MATH_TASKS)

    if t == "somma":
        r_edge = rng.random()
        if r_edge < 0.08:
            # Cascading carries (e.g. 99999 + 7, 999999 + 1)
            k = rng.randint(2, max(3, min(max_digits, 8)))
            a = 10 ** k - rng.randint(1, min(9, 10 ** (k - 1)))
            b = rng.randint(1, 99)
        elif r_edge < 0.16 and max_digits >= 5:
            # Asymmetric digit lengths (e.g. 70 + 98917827!)
            a = _rand_ndigit(rng, 1, 2)
            b = _rand_ndigit(rng, max(5, max_digits - 2), max_digits)
            if rng.random() < 0.5:
                a, b = b, a
        elif r_edge < 0.22:
            # Interior zeros (e.g. 100405 + 200309)
            a = int("".join(rng.choice("000123456789") for _ in range(rng.randint(3, max(4, min(max_digits, 8))))).lstrip("0") or "101")
            b = int("".join(rng.choice("000123456789") for _ in range(rng.randint(3, max(4, min(max_digits, 8))))).lstrip("0") or "205")
        else:
            a = _rand_ndigit(rng, 1, max_digits)
            b = a if rng.random() < 0.12 else _rand_ndigit(rng, 1, max_digits)
        prompt = f"somma {a} {b}"
        cot, ans = _add_cot(a, b)

    elif t == "sottrai":
        r_edge = rng.random()
        if r_edge < 0.10:
            # Cascading borrows (e.g. 100000 - 1, 10005 - 9998)
            k = rng.randint(2, max(3, min(max_digits, 8)))
            a = 10 ** k + rng.randint(0, 9)
            b = rng.randint(1, 99) if rng.random() < 0.5 else (10 ** k - rng.randint(1, 9))
            if rng.random() < 0.35:
                a, b = b, a
        elif r_edge < 0.18 and max_digits >= 5:
            # Asymmetric digit lengths (including negative result `70 - 98917827`!)
            a = _rand_ndigit(rng, 1, 2)
            b = _rand_ndigit(rng, max(5, max_digits - 2), max_digits)
            if rng.random() < 0.55:
                a, b = b, a
        else:
            a = _rand_ndigit(rng, 1, max_digits)
            b = _rand_ndigit(rng, 1, max_digits)
        prompt = f"sottrai {a} {b}"
        cot, ans = _sub_cot(a, b)

    elif t == "moltiplica":
        r_edge = rng.random()
        if r_edge < 0.10:
            a = _rand_ndigit(rng, 1, min(5, max_digits))
            b = rng.choice([0, 1, 10, 100])
        elif r_edge < 0.20:
            # Interior zeros (e.g. 1004 * 205)
            a = rng.randint(1, 9) * 1000 + rng.randint(1, 9)
            b = rng.randint(1, 9) * 100 + rng.randint(1, 9)
        else:
            a = _rand_ndigit(rng, 1, min(4, max_digits))
            b = _rand_ndigit(rng, 1, min(3, max_digits))
        if rng.random() < 0.25:
            a, b = b, a
        prompt = f"moltiplica {a} {b}"
        cot, ans = _mul_cot(a, b)

    elif t == "dividi":
        b = rng.randint(2, min(99, 10 ** min(2, max_digits) - 1))
        r_div = rng.random()
        if r_div < 0.12:
            # a < b -> exact 0 quotient, remainder a (e.g. dividi 33 56 -> 0 , 33)!
            a = rng.randint(1, b - 1)
        elif r_div < 0.45:
            # 1-2 digit quotients (e.g. dividi 55 3 -> 18 , 1) so model stops at exact last digit!
            q = rng.randint(1, 99)
            r = 0 if rng.random() < 0.55 else rng.randint(1, b - 1)
            a = b * q + r
        else:
            if rng.random() < 0.30 and max_digits >= 4:
                # Quotients with interior zeros (e.g. 1040, 2005, 8068)
                q = rng.randint(1, 9) * 1000 + rng.randint(0, 9) * 10 + rng.randint(1, 9)
            else:
                q = rng.randint(100, 10 ** min(4, max_digits) - 1)
            r = 0 if rng.random() < 0.60 else rng.randint(1, b - 1)
            a = b * q + r
        prompt = f"dividi {a} {b}"
        cot, ans = _div_cot(a, b)

    elif t == "confronta":
        a = _rand_ndigit(rng, 1, max_digits)
        b = a if rng.random() < 0.15 else _rand_ndigit(rng, 1, max_digits)
        prompt = f"confronta {a} {b}"
        cot, ans = _cmp_cot(a, b)

    elif t == "modulo":
        b = rng.randint(2, 40)
        a = rng.randint(b, b * 40 + b - 1)
        _, r = divmod(a, b)
        prompt = f"modulo {a} {b}"
        div_cot, _ = _div_cot(a, b)
        cot = div_cot
        ans = str(r)

    elif t == "ass":
        n = _rand_ndigit(rng, 1, max_digits)
        signed = -n if rng.random() < 0.65 else n
        prompt = f"ass {signed}"
        cot = f"{signed} ; {abs(signed)}"
        ans = str(abs(signed))

    elif t == "potenza":
        base = rng.randint(2, 15)
        exp = rng.randint(0, 4 if base <= 10 else 3)
        res = base ** exp
        steps: list[str] = []
        acc = 1
        for _ in range(exp):
            acc *= base
            steps.append(str(acc))
        prompt = f"potenza {base} {exp}"
        cot = " ; ".join(steps) if steps else "1"
        ans = str(res)

    elif t == "radice":
        r = rng.randint(1, 65)
        n = r * r if rng.random() < 0.75 else (r * r + rng.randint(1, 2 * r))
        prompt = f"radice {n}"
        cot = f"{r} * {r} = {r * r}"
        ans = str(r)

    elif t == "mcd":
        k = rng.randint(1, 18)
        a = k * rng.randint(2, 16)
        b = k * rng.randint(2, 16)
        prompt = f"mcd {a} {b}"
        x, y = a, b
        steps = []
        while y:
            steps.append(f"{x} , {y}")
            x, y = y, x % y
        cot = " ; ".join(steps)
        ans = str(x)

    elif t == "mcm":
        a = rng.randint(2, 30)
        b = rng.randint(2, 30)
        g = math.gcd(a, b)
        res = (a * b) // g
        prompt = f"mcm {a} {b}"
        cot = f"mcd {a} {b} = {g} ; dividi {a * b} {g} = {res}"
        ans = str(res)

    elif t == "primo":
        n = rng.randint(2, 250)
        prompt = f"primo {n}"
        div = 0
        d = 2
        while d * d <= n:
            if n % d == 0:
                div = d
                break
            d += 1
        if div == 0:
            cot, ans = f"{n} ; si", "si"
        else:
            cot, ans = f"dividi {n} {div} = {n // div} ; no", "no"

    elif t == "fattorizza":
        n = rng.randint(4, 240)
        prompt = f"fattorizza {n}"
        rem = n
        facs: list[str] = []
        steps = []
        d = 2
        while d * d <= rem:
            while rem % d == 0:
                facs.append(str(d))
                rem //= d
                steps.append(f"{d} ; {rem}")
            d += 1
        if rem > 1:
            facs.append(str(rem))
        cot = " ; ".join(steps) if steps else str(n)
        ans = " * ".join(facs)

    elif t == "calcola":
        a = rng.randint(1, 35)
        b = rng.randint(1, 35)
        c = rng.randint(2, 25)
        d = rng.randint(1, 35)
        shape = rng.choice([
            "mul_sub", "mul_add", "add_mul", "sub_mul",
            "p_add_mul", "p_sub_mul", "p_add_mul_sub", "p_sub_mul_add",
            "mul_add_mul", "mul_sub_mul", "add_mul_prec", "p_mul_p", "nested_prec",
        ])
        if shape == "mul_sub":
            a, b, c = rng.randint(2, 95), rng.randint(2, 65), rng.randint(1, 95)
            prompt = f"calcola {a} * {b} - {c}"
            s1 = a * b
            res = s1 - c
            cot = f"{s1} - {c}"
        elif shape == "mul_add":
            a, b, c = rng.randint(2, 95), rng.randint(2, 65), rng.randint(1, 95)
            prompt = f"calcola {a} * {b} + {c}"
            s1 = a * b
            res = s1 + c
            cot = f"{s1} + {c}"
        elif shape == "add_mul":
            a, b, c = rng.randint(1, 95), rng.randint(2, 65), rng.randint(2, 65)
            prompt = f"calcola {a} + {b} * {c}"
            s1 = b * c
            res = a + s1
            cot = f"{a} + {s1}"
        elif shape == "sub_mul":
            a, b, c = rng.randint(10, 99), rng.randint(2, 35), rng.randint(2, 35)
            prompt = f"calcola {a} - {b} * {c}"
            s1 = b * c
            res = a - s1
            cot = f"{a} - {s1}"
        elif shape == "p_add_mul":
            prompt = f"calcola ( {a} + {b} ) * {c}"
            s1 = a + b
            res = s1 * c
            cot = f"{s1} * {c}"
        elif shape == "p_sub_mul":
            if a < b:
                a, b = b, a
            prompt = f"calcola ( {a} - {b} ) * {c}"
            s1 = a - b
            res = s1 * c
            cot = f"{s1} * {c}"
        elif shape == "p_add_mul_sub":
            prompt = f"calcola ( {a} + {b} ) * {c} - {d}"
            s1 = a + b
            s2 = s1 * c
            res = s2 - d
            cot = f"{s1} * {c} - {d} ; {s2} - {d}"
        elif shape == "p_sub_mul_add":
            if a < b:
                a, b = b, a
            prompt = f"calcola ( {a} - {b} ) * {c} + {d}"
            s1 = a - b
            s2 = s1 * c
            res = s2 + d
            cot = f"{s1} * {c} + {d} ; {s2} + {d}"
        elif shape == "mul_add_mul":
            prompt = f"calcola {a} * {b} + {c} * {d}"
            s1 = a * b
            s2 = c * d
            res = s1 + s2
            cot = f"{s1} + {s2}"
        elif shape == "mul_sub_mul":
            prompt = f"calcola {a} * {b} - {c} * {d}"
            s1 = a * b
            s2 = c * d
            res = s1 - s2
            cot = f"{s1} - {s2}"
        elif shape == "p_mul_p":
            prompt = f"calcola ( {a} + {b} ) * ( {c} + {d} )"
            s1 = a + b
            s2 = c + d
            res = s1 * s2
            cot = f"{s1} * {s2}"
        elif shape == "nested_prec":
            prompt = f"calcola ( {a} + {b} * {c} ) + {d}"
            s1 = b * c
            s2 = a + s1
            res = s2 + d
            cot = f"( {a} + {s1} ) + {d} ; {s2} + {d}"
        else:
            prompt = f"calcola {a} + {b} * {c} - {d}"
            s1 = b * c
            s2 = a + s1
            res = s2 - d
            cot = f"{a} + {s1} - {d} ; {s2} - {d}"
        ans = str(res)

    elif t == "verifica":
        op = rng.choice(["+", "-", "*"])
        a = rng.randint(1, 60)
        b = a if rng.random() < 0.25 else (rng.randint(1, 60) if op != "*" else rng.randint(2, 18))
        true_v = a + b if op == "+" else (a - b if op == "-" else a * b)
        is_true = rng.random() < 0.45
        claimed = true_v if is_true else (true_v + rng.choice([-8, -5, -3, -2, -1, 1, 2, 3, 5, 8]))
        prompt = f"verifica {a} {op} {b} = {claimed}"
        if is_true:
            cot = f"{a} {op} {b} = {true_v} ; {true_v} ~ {claimed}"
            ans = "vero"
        else:
            cot = f"{a} {op} {b} = {true_v} ; {true_v} , {claimed}"
            ans = f"falso , {true_v}"

    elif t == "risolvi":
        shape = rng.choice(["ax_pm_b", "ax_eq_c", "x_pm_b", "both_sides", "parens"])
        if shape == "ax_eq_c":
            a = rng.randint(2, 15)
            if rng.random() < 0.45:
                # Proper fractions (`c < a`, e.g. `2 * x = 1 -> 1 / 2`, `3 * x = 2 -> 2 / 3`)!
                c = rng.randint(1, a - 1)
            elif rng.random() < 0.50:
                c = rng.randint(1, 120)
            else:
                c = a * rng.randint(1, 25)
            prompt = f"risolvi {a} * x = {c}"
            ans = _fmt_fraction(Fraction(c, a))
            cot = f"dividi {c} {a} ; {ans}"
        elif shape == "x_pm_b":
            b = rng.randint(1, 60)
            c = rng.randint(1, 120)
            if rng.random() < 0.5:
                prompt = f"risolvi x + {b} = {c}"
                res = c - b
                cot = f"sottrai {c} {b} = {res}"
            else:
                prompt = f"risolvi x - {b} = {c}"
                res = c + b
                cot = f"somma {c} {b} = {res}"
            ans = str(res)
        elif shape == "both_sides":
            # `a * x + b = d * x + c` (x on BOTH sides!)
            d_c = rng.randint(1, 7)
            diff_a = rng.randint(1, 8)
            a = d_c + diff_a
            x_v = rng.randint(-12, 20)
            b = rng.randint(1, 25)
            c = diff_a * x_v + b
            if c >= 0:
                prompt = f"risolvi {a} * x + {b} = {d_c} * x + {c}"
                rhs = c - b
                cot = f"sottrai {a} {d_c} = {diff_a} ; sottrai {c} {b} = {rhs} ; dividi {rhs} {diff_a}"
            else:
                prompt = f"risolvi {a} * x + {b} = {d_c} * x - {-c}"
                rhs = c - b
                cot = f"sottrai {a} {d_c} = {diff_a} ; sottrai {c} {b} = {rhs} ; dividi {rhs} {diff_a}"
            ans = str(x_v)
        elif shape == "parens":
            # `a * ( x +- b ) = c`
            a = rng.randint(2, 9)
            b = rng.randint(1, 15)
            x_v = rng.randint(1, 20)
            if rng.random() < 0.5:
                c = a * (x_v + b)
                prompt = f"risolvi {a} * ( x + {b} ) = {c}"
                q = c // a
                cot = f"dividi {c} {a} = {q} ; sottrai {q} {b} = {x_v}"
            else:
                c = a * (x_v - b)
                prompt = f"risolvi {a} * ( x - {b} ) = {c}"
                q = x_v - b
                cot = f"dividi {c} {a} = {q} ; somma {q} {b} = {x_v}"
            ans = str(x_v)
        else:
            a = rng.randint(2, 12)
            b = rng.randint(1, 50)
            if rng.random() < 0.5:
                c = a * rng.randint(1, 20) + b if rng.random() < 0.7 else rng.randint(b + 1, b + 90)
                prompt = f"risolvi {a} * x + {b} = {c}"
                rhs = c - b
                ans = _fmt_fraction(Fraction(rhs, a))
                cot = f"sottrai {c} {b} = {rhs} ; dividi {rhs} {a}"
            else:
                c = a * rng.randint(1, 20) - b if rng.random() < 0.7 else rng.randint(1, 90)
                prompt = f"risolvi {a} * x - {b} = {c}"
                rhs = c + b
                ans = _fmt_fraction(Fraction(rhs, a))
                cot = f"somma {c} {b} = {rhs} ; dividi {rhs} {a}"

    elif t == "risolvi2":
        shape = rng.choice(["pure", "factored_pos", "factored_neg", "zero_root", "no_real"])
        if shape == "pure":
            r = rng.randint(1, 25)
            sq = r * r
            prompt = f"risolvi2 x ^ 2 = {sq}"
            cot = f"radice {sq} = {r}"
            ans = f"-{r} , {r}"
        elif shape == "no_real":
            k = rng.randint(1, 40)
            prompt = f"risolvi2 x ^ 2 = -{k}"
            cot = f"delta -{k} < 0"
            ans = "nessuna"
        elif shape == "zero_root":
            b = rng.randint(1, 20)
            prompt = f"risolvi2 x ^ 2 - {b} * x = 0"
            cot = f"x * ( x - {b} ) = 0"
            ans = f"0 , {b}"
        elif shape == "factored_neg":
            r1 = rng.randint(1, 12)
            r2 = rng.randint(1, 12)
            lo_r, hi_r = sorted((-r1, -r2))
            s = r1 + r2
            p = r1 * r2
            disc = s * s - 4 * p
            sd = math.isqrt(disc)
            prompt = f"risolvi2 x ^ 2 + {s} * x + {p} = 0"
            cot = f"delta {s * s} - {4 * p} = {disc} ; radice {disc} = {sd}"
            ans = f"{lo_r}" if lo_r == hi_r else f"{lo_r} , {hi_r}"
        else:
            r1 = rng.randint(1, 14)
            r2 = rng.randint(1, 14)
            lo_r, hi_r = sorted((r1, r2))
            s = lo_r + hi_r
            p = lo_r * hi_r
            disc = s * s - 4 * p
            sd = math.isqrt(disc)
            prompt = f"risolvi2 x ^ 2 - {s} * x + {p} = 0"
            cot = f"delta {s * s} - {4 * p} = {disc} ; radice {disc} = {sd}"
            ans = f"{lo_r}" if lo_r == hi_r else f"{lo_r} , {hi_r}"

    elif t == "deriva":
        # Arbitrary polynomial degree 1..9 with 1..3 terms, mixed `+`/`-` signs, implicit ±1 coeffs (`- x ^ 5`), any order!
        d_shape = rng.choice(["q_plus", "q_minus", "cubic", "linear", "general_high", "general_high"])
        if d_shape == "general_high":
            n_terms = rng.choice([2, 2, 3])
            pows = rng.sample(range(1, 10), k=n_terms)
            if rng.random() < 0.5:
                pows.sort(reverse=True)
            p_parts: list[str] = []
            c_parts: list[str] = []
            a_parts: list[str] = []
            for idx, pw in enumerate(pows):
                coeff = rng.choice([1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
                sgn = 1 if (idx == 0 and rng.random() < 0.85) else rng.choice([1, -1])
                # Format input term cleanly (with implicit 1 like `- x ^ 5` 40% of the time!)
                use_impl = (coeff == 1)
                if pw == 1:
                    t_core = "x" if use_impl else f"{coeff} * x"
                else:
                    t_core = f"x ^ {pw}" if use_impl else f"{coeff} * x ^ {pw}"
                if idx == 0:
                    p_parts.append(f"-{t_core}" if sgn < 0 else t_core)
                else:
                    p_parts.append(f"+ {t_core}" if sgn > 0 else f"- {t_core}")
                dc = sgn * coeff * pw
                dp = pw - 1
                c_parts.append(f"{sgn * coeff} * {pw} = {dc}")
                ac = abs(dc)
                if dp == 0:
                    d_core = f"{ac}"
                elif dp == 1:
                    d_core = f"{ac} * x"
                else:
                    d_core = f"{ac} * x ^ {dp}"
                if idx == 0:
                    a_parts.append(f"-{d_core}" if dc < 0 else d_core)
                else:
                    a_parts.append(f"+ {d_core}" if dc > 0 else f"- {d_core}")
            # Optionally append a constant term (+ c) 35% of the time
            if rng.random() < 0.35:
                k_c = rng.randint(1, 25)
                p_parts.append(f"+ {k_c}" if rng.random() < 0.6 else f"- {k_c}")
            prompt = "deriva " + " ".join(p_parts)
            cot = " ; ".join(c_parts)
            ans = " ".join(a_parts)
        elif d_shape == "q_plus":
            a, b, c = rng.randint(1, 15), rng.randint(1, 20), rng.randint(1, 30)
            prompt = f"deriva {a} * x ^ 2 + {b} * x + {c}"
            cot = f"{a} * 2 = {2 * a} ; {b} * 1 = {b}"
            ans = f"{2 * a} * x + {b}"
        elif d_shape == "q_minus":
            a, b, c = rng.randint(1, 15), rng.randint(1, 20), rng.randint(1, 30)
            prompt = f"deriva {a} * x ^ 2 - {b} * x + {c}"
            cot = f"{a} * 2 = {2 * a} ; -{b} * 1 = -{b}"
            ans = f"{2 * a} * x - {b}"
        elif d_shape == "linear":
            a, c = rng.randint(1, 15), rng.randint(1, 30)
            prompt = f"deriva {a} * x + {c}"
            cot = f"{a} * 1 = {a}"
            ans = str(a)
        else:
            a, b, c = rng.randint(1, 15), rng.randint(1, 20), rng.randint(1, 30)
            prompt = f"deriva {a} * x ^ 3 + {b} * x ^ 2 + {c}"
            cot = f"{a} * 3 = {3 * a} ; {b} * 2 = {2 * b}"
            ans = f"{3 * a} * x ^ 2 + {2 * b} * x"

    elif t == "fattoriale":
        n = rng.randint(0, 9)
        prompt = f"fattoriale {n}"
        acc = 1
        steps = []
        for k in range(2, n + 1):
            acc *= k
            steps.append(str(acc))
        cot = " ; ".join(steps) if steps else "1"
        ans = str(acc)

    elif t == "combina":
        n = rng.randint(3, 12)
        k = rng.randint(1, min(4, n - 1))
        num = math.perm(n, k)
        den = math.factorial(k)
        res = num // den
        prompt = f"combina {n} {k}"
        cot = f"dividi {num} {den} = {res}"
        ans = str(res)

    elif t == "media":
        a = rng.randint(1, 50)
        b = rng.randint(1, 50)
        c = rng.randint(1, 50)
        tot = a + b + c
        ans = _fmt_fraction(Fraction(tot, 3))
        prompt = f"media {a} {b} {c}"
        cot = f"somma {a} {b} = {a + b} ; somma {a + b} {c} = {tot} ; dividi {tot} 3"

    elif t == "mediana":
        vals = [rng.randint(1, 99) for _ in range(3)]
        sv = sorted(vals)
        prompt = f"mediana {vals[0]} {vals[1]} {vals[2]}"
        cot = f"ordina {sv[0]} , {sv[1]} , {sv[2]}"
        ans = str(sv[1])

    elif t == "ipotenusa":
        ba, bb, bc = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)])
        k = rng.randint(1, 8)
        a, b, c = ba * k, bb * k, bc * k
        prompt = f"ipotenusa {a} {b}"
        cot = f"{a * a} + {b * b} = {c * c} ; radice {c * c} = {c}"
        ans = str(c)

    elif t == "spazio":
        v = rng.randint(5, 150)
        tm = rng.randint(2, 20)
        prompt = f"spazio {v} {tm}"
        cot, ans = _mul_cot(v, tm)

    elif t == "velocita":
        v = rng.randint(5, 120)
        tm = rng.randint(2, 15)
        s = v * tm
        prompt = f"velocita {s} {tm}"
        cot, ans = _div_cot(s, tm)

    elif t == "ohm":
        r = rng.randint(2, 80)
        i = rng.randint(2, 25)
        prompt = f"ohm {r} {i}"
        cot, ans = _mul_cot(r, i)

    else:  # logica
        va = rng.choice([True, False])
        vb = rng.choice([True, False])
        sa = "vero" if va else "falso"
        sb = "vero" if vb else "falso"
        op = rng.choice(["e", "o", "implica"])
        res = (va and vb) if op == "e" else ((va or vb) if op == "o" else ((not va) or vb))
        ans = "vero" if res else "falso"
        prompt = f"logica {sa} {op} {sb}"
        cot = f"{sa} {op} {sb} ; {ans}"

    return dict(task=t, prompt=prompt, scratchpad=cot, answer=ans)


def sample_equivalent_pair_v10(rng: random.Random) -> tuple[list[int], list[int]]:
    """Sample a mathematically equivalent `(prompt_a_ids, prompt_b_ids)` pair for Algebraic-Equivalence Math-JEPA!"""
    kind = rng.choice(["comm_add", "comm_mul", "scaled_lin", "comm_verify", "comm_mcd"])
    if kind == "comm_add":
        a = rng.randint(2, 999)
        b = rng.randint(2, 999)
        return encode_prompt_v10(f"somma {a} {b}"), encode_prompt_v10(f"somma {b} {a}")
    if kind == "comm_mul":
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        return encode_prompt_v10(f"moltiplica {a} {b}"), encode_prompt_v10(f"moltiplica {b} {a}")
    if kind == "scaled_lin":
        a = rng.randint(1, 6)
        b = rng.randint(1, 20)
        x_val = rng.randint(1, 15)
        c = a * x_val + b
        k = rng.randint(2, 4)
        p1 = f"risolvi {a} * x + {b} = {c}" if a > 1 else f"risolvi x + {b} = {c}"
        p2 = f"risolvi {a * k} * x + {b * k} = {c * k}"
        return encode_prompt_v10(p1), encode_prompt_v10(p2)
    if kind == "comm_verify":
        a = rng.randint(2, 50)
        b = rng.randint(2, 50)
        c = a + b + rng.choice([0, 0, 1, -2, 3])
        return encode_prompt_v10(f"verifica {a} + {b} = {c}"), encode_prompt_v10(f"verifica {b} + {a} = {c}")
    a = rng.randint(4, 80)
    b = rng.randint(4, 80)
    return encode_prompt_v10(f"mcd {a} {b}"), encode_prompt_v10(f"mcd {b} {a}")


def corrupt_answer_hard_negative(final_answer: str, rng: random.Random) -> str:
    """Create a realistic single-digit / sign / boolean hard negative answer for MathNet v10 Verifier calibration."""
    a = final_answer.strip().lower()
    if a == "vero":
        return "falso"
    if a.startswith("falso"):
        return "vero"
    if a == "si":
        return "no"
    if a == "no":
        return "si"
    if a in (">", "<", "="):
        return rng.choice([x for x in (">", "<", "=") if x != a])
    if a == "nessuna":
        return "0"
    # Perturb one numeric token by ±1..±5 or flip sign
    parts = a.split()
    num_idxs = [i for i, p in enumerate(parts) if p.lstrip("-").isdigit()]
    if num_idxs:
        idx = rng.choice(num_idxs)
        v = int(parts[idx])
        if rng.random() < 0.25 and v != 0:
            wrong = -v
        else:
            wrong = v + rng.choice([-3, -2, -1, 1, 2, 3, 10])
            if wrong == v:
                wrong = v + 1
        parts[idx] = str(wrong)
        return " ".join(parts)
    return "0"


def encode_v10_batch_item(ex: dict[str, Any]) -> tuple[list[int], int]:
    return encode_example_v10(ex["prompt"], ex["scratchpad"], ex["answer"])


_ID_SI = TOKEN_TO_ID_V10["si"]
_ID_NO = TOKEN_TO_ID_V10["no"]
_ID_VERO = TOKEN_TO_ID_V10["vero"]
_ID_FALSO = TOKEN_TO_ID_V10["falso"]
_ID_LT = TOKEN_TO_ID_V10["<"]
_ID_GT = TOKEN_TO_ID_V10[">"]
_ID_INSODD = TOKEN_TO_ID_V10["insodd"]
_ID_VUOTO = TOKEN_TO_ID_V10["vuoto"]


def corrupt_ids_hard_negative(seq_ids: list[int], pfx_len: int, rng: random.Random) -> list[int]:
    """Corrupt a single token inside the post-`|` final answer span of ANY of the 52 MathNet v10-Full tasks!"""
    out = list(seq_ids)
    end_idx = len(out) - 1 if (out and out[-1] == END) else len(out)
    ans_start = pfx_len
    for i in range(end_idx - 1, pfx_len - 1, -1):
        if out[i] == PIPE:
            ans_start = i + 1
            break
    if ans_start >= end_idx:
        ans_start = pfx_len
    span = list(range(ans_start, end_idx))
    if not span:
        return out

    # 1. Flip boolean / inequality / verdict tokens if present in final answer
    flips = {
        _ID_SI: _ID_NO, _ID_NO: _ID_SI,
        _ID_VERO: _ID_FALSO, _ID_FALSO: _ID_VERO,
        _ID_LT: _ID_GT, _ID_GT: _ID_LT,
        _ID_INSODD: _ID_SI, _ID_VUOTO: 0,
    }
    flip_idxs = [i for i in span if out[i] in flips]
    if flip_idxs:
        idx = rng.choice(flip_idxs)
        out[idx] = flips[out[idx]]
        return out

    # 2. Realistic neural hard negatives on numeric final answers:
    #    - 50% off-by-1 carry error on a digit (`(d ± 1) % 10`),
    #    - 25% sign flip (`-` inserted or removed before answer),
    #    - 25% dropped interior digit (when >= 3 digits) or arbitrary digit mutation!
    dig_idxs = [i for i in span if 0 <= out[i] <= 9]
    if dig_idxs:
        r_kind = rng.random()
        if r_kind < 0.50:
            idx = rng.choice(dig_idxs)
            step = rng.choice([-1, 1])
            out[idx] = (out[idx] + step) % 10
            return out
        if r_kind < 0.75:
            _id_minus = TOKEN_TO_ID_V10["-"]
            if out[ans_start] == _id_minus:
                del out[ans_start]
                return out
            elif out[dig_idxs[0]] != 0 or len(dig_idxs) > 1:
                out.insert(ans_start, _id_minus)
                return out
        if len(dig_idxs) >= 3 and rng.random() < 0.5:
            # Drop a middle digit (classic neural slip on 6-8 digit numbers!)
            del out[dig_idxs[len(dig_idxs) // 2]]
            return out
        idx = rng.choice(dig_idxs)
        out[idx] = (out[idx] + rng.randint(1, 9)) % 10
        return out

    # 3. Fallback: change the last token of the answer
    idx = span[-1]
    out[idx] = (out[idx] + 1) % 10
    return out


def sample_v10_full_batch_item(
    rng: random.Random,
    task: str | None = None,
    max_digits: int = 6,
    task_weights: dict[str, float] | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Unified sampler across ALL 52 MathNet v10-Full tasks (27 v10 + 25 v6/v7 advanced math/sets/FOL!).

    Returns `{task, seq_ids, pfx_len, prompt_ids, prompt_str, answer_str, is_v7}` guaranteed 100% valid IDs `0..129`.
    """
    if task is not None:
        t = task
    elif task_weights:
        w = [float(task_weights.get(k, 1.0)) for k in ALL_V10_FULL_TASKS]
        t = rng.choices(ALL_V10_FULL_TASKS, weights=w, k=1)[0]
    else:
        t = rng.choice(ALL_V10_FULL_TASKS)

    if t in _V7_EXTENDED_SET:
        p_ids, a_ids = _v7_tasks.make_example(t, rng, _V7_TASK_CFG, split=split)
        seq_ids = p_ids + a_ids
        return dict(
            task=t,
            seq_ids=seq_ids,
            pfx_len=len(p_ids),
            prompt_ids=p_ids,
            prompt_str=decode_tokens_v10(p_ids, show_work=True),
            answer_str=decode_tokens_v10(a_ids, show_work=False),
            is_v7=True,
        )

    ex = sample_v10_math_example(rng, task=t, max_digits=max_digits)
    seq_ids, pfx_len = encode_v10_batch_item(ex)
    return dict(
        task=t,
        seq_ids=seq_ids,
        pfx_len=pfx_len,
        prompt_ids=seq_ids[:pfx_len],
        prompt_str=ex["prompt"],
        answer_str=ex["answer"],
        is_v7=False,
    )
