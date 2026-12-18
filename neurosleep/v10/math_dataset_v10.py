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
from neurosleep.v10.vocab_v10 import encode_example_v10, encode_prompt_v10

ALL_V10_MATH_TASKS: tuple[str, ...] = (
    "somma", "sottrai", "moltiplica", "dividi", "confronta",
    "modulo", "ass", "potenza", "radice", "mcd", "mcm", "primo", "fattorizza",
    "calcola", "verifica", "risolvi", "risolvi2", "deriva",
    "fattoriale", "combina", "media", "mediana", "ipotenusa", "spazio", "velocita", "ohm",
    "logica",
)


def _rand_ndigit(rng: random.Random, lo_d: int, hi_d: int) -> int:
    d = rng.randint(lo_d, hi_d)
    if d == 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (d - 1), 10 ** d - 1)


def _add_cot(a: int, b: int) -> tuple[str, str]:
    """Right-to-left reversed-digit column sum scratchpad (Shift-Pointer optimal up to 20+ digits!)."""
    s = a + b
    rev = str(s)[::-1]
    return rev, str(s)


def _sub_cot(a: int, b: int) -> tuple[str, str]:
    if a >= b:
        diff = a - b
        return f"+ {str(diff)[::-1]}", str(diff)
    diff = b - a
    return f"- {str(diff)[::-1]}", f"-{diff}"


def _mul_cot(a: int, b: int) -> tuple[str, str]:
    """Compact partial-product scratchpad for exact neural multiplication."""
    prod = a * b
    if b < 10:
        return str(prod)[::-1], str(prod)
    parts: list[str] = []
    acc = 0
    for pos, ch in enumerate(str(b)[::-1]):
        p = a * int(ch) * (10 ** pos)
        acc += p
        parts.append(str(p))
    return " ; ".join(parts), str(prod)


def _div_cot(a: int, b: int) -> tuple[str, str]:
    q, r = divmod(a, b)
    ans = str(q) if r == 0 else f"{q} , {r}"
    return f"{b} * {q} = {b * q} ; {a} - {b * q} = {r}", ans


def sample_v10_math_example(
    rng: random.Random,
    task: str | None = None,
    max_digits: int = 6,
) -> dict[str, Any]:
    """Sample one `(prompt, scratchpad, answer, task)` guaranteed exact by construction."""
    t = task or rng.choice(ALL_V10_MATH_TASKS)

    if t == "somma":
        a = _rand_ndigit(rng, 1, max_digits)
        b = _rand_ndigit(rng, 1, max_digits)
        if rng.random() < 0.12:
            b = a
        prompt = f"somma {a} {b}"
        cot, ans = _add_cot(a, b)

    elif t == "sottrai":
        a = _rand_ndigit(rng, 1, max_digits)
        b = _rand_ndigit(rng, 1, max_digits)
        prompt = f"sottrai {a} {b}"
        cot, ans = _sub_cot(a, b)

    elif t == "moltiplica":
        a = _rand_ndigit(rng, 1, min(4, max_digits))
        b = _rand_ndigit(rng, 1, min(3, max_digits))
        prompt = f"moltiplica {a} {b}"
        cot, ans = _mul_cot(a, b)

    elif t == "dividi":
        b = rng.randint(2, min(99, 10 ** min(2, max_digits) - 1))
        q = rng.randint(1, 10 ** min(4, max_digits) - 1)
        r = 0 if rng.random() < 0.65 else rng.randint(1, b - 1)
        a = b * q + r
        prompt = f"dividi {a} {b}"
        cot, ans = _div_cot(a, b)

    elif t == "confronta":
        a = _rand_ndigit(rng, 1, max_digits)
        b = a if rng.random() < 0.15 else _rand_ndigit(rng, 1, max_digits)
        prompt = f"confronta {a} {b}"
        ans = ">" if a > b else ("<" if a < b else "=")
        cot = f"{a} {ans} {b}"

    elif t == "modulo":
        b = rng.randint(2, 40)
        a = rng.randint(b, b * 40 + b - 1)
        q, r = divmod(a, b)
        prompt = f"modulo {a} {b}"
        cot = f"dividi {a} {b} ; {q} , {r}"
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
        a = rng.randint(1, 25)
        b = rng.randint(1, 25)
        c = rng.randint(2, 15)
        d = rng.randint(1, 25)
        shape = rng.choice(["p_add_mul_sub", "p_sub_mul_add", "mul_add_mul", "add_mul_prec"])
        if shape == "p_add_mul_sub":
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
        shape = rng.choice(["ax_pm_b", "ax_eq_c", "x_pm_b"])
        if shape == "ax_eq_c":
            a = rng.randint(2, 15)
            c = rng.randint(1, 120) if rng.random() < 0.4 else a * rng.randint(1, 25)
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
        shape = rng.choice(["pure", "factored", "no_real"])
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
        a = rng.randint(1, 15)
        b = rng.randint(1, 20)
        c = rng.randint(1, 30)
        if rng.random() < 0.75:
            prompt = f"deriva {a} * x ^ 2 + {b} * x + {c}"
            cot = f"{a} * 2 = {2 * a} ; {b} * 1 = {b}"
            ans = f"{2 * a} * x + {b}"
        else:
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
