"""NeuroSleep v11 — Unified 55-Task Procedural Math & Formal Logic Generator (100% Superset of v7+v10!).

Adds the 3 major frontier symbolic capabilities exposed during v10.2 red-teaming on top of ALL 52 v7+v10 tasks:
  - **#53 `identita_eq`:** Algebraic identities (`x^2 = x^2 -> identita`, `2*x + 5 = 2*x + 5 -> identita`,
    `3*(x + 2) = 3*x + 6 -> identita`) AND impossible equations (`x = x + 4 -> nessuna`, `x^2 = x^2 + 3 -> nessuna`).
  - **#54 `calcola_potenze_frazioni`:** Compound PEMDAS expressions with powers `^` AND non-integer divisions
    reduced to exact irreducible fractions (`2 ^ 4 / 9 ^ 2 -> 16 / 81`, `( 3 + 5 ) * 2 ^ 2 -> 32`, `55 * 32 - 32 -> 1728`).
  - **#55 `risolvi2_bilaterale`:** Quadratic equations with `x^2` on BOTH sides (`2 * x ^ 2 = x ^ 2 + 9 -> -3 , 3`).
"""
from __future__ import annotations

import math
import random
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
    decode_tokens_v11,
    encode_example_v11,
)

V11_NEW_TASKS: tuple[str, ...] = (
    "identita_eq",
    "calcola_potenze_frazioni",
    "risolvi2_bilaterale",
)

ALL_V11_MATH_TASKS: tuple[str, ...] = ALL_V10_FULL_TASKS + V11_NEW_TASKS
_ID_IDENTITA = TOKEN_TO_ID_V11["identita"]
_ID_NESSUNA = TOKEN_TO_ID_V11["nessuna"]


def _fmt_frac(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator} / {fr.denominator}"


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
    kind = rng.choice(["quad_id", "quad_imp", "lin_id", "lin_imp", "paren_id", "paren_imp"])
    if kind == "quad_id":
        a = rng.choice([1, 2, 3, 4, 5])
        b = rng.randint(0, 9)
        lhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + (f" + {b}" if b else "")
        return _pack("identita_eq", f"risolvi2 {lhs} = {lhs}", f"sottrai {a} , {a} ; 0 = 0", "identita")
    if kind == "quad_imp":
        a = rng.choice([1, 2, 3, 4])
        c1 = rng.randint(0, 8)
        c2 = c1 + rng.randint(1, 9)
        lhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + (f" + {c1}" if c1 else "")
        rhs = (f"{a} * x ^ 2" if a > 1 else "x ^ 2") + f" + {c2}"
        return _pack("identita_eq", f"risolvi2 {lhs} = {rhs}", f"sottrai {a} , {a} ; 0 = {c2 - c1}", "nessuna")
    if kind == "lin_id":
        a = rng.randint(1, 9)
        b = rng.randint(0, 15)
        lhs = (f"{a} * x" if a > 1 else "x") + (f" + {b}" if b else "")
        return _pack("identita_eq", f"risolvi {lhs} = {lhs}", f"sottrai {a} , {a} ; 0 = 0", "identita")
    if kind == "lin_imp":
        a = rng.randint(1, 9)
        b1 = rng.randint(0, 12)
        b2 = b1 + rng.randint(1, 12)
        lhs = (f"{a} * x" if a > 1 else "x") + (f" + {b1}" if b1 else "")
        rhs = (f"{a} * x" if a > 1 else "x") + f" + {b2}"
        return _pack("identita_eq", f"risolvi {lhs} = {rhs}", f"sottrai {a} , {a} ; 0 = {b2 - b1}", "nessuna")
    if kind == "paren_id":
        a = rng.randint(2, 7)
        b = rng.randint(1, 9)
        return _pack("identita_eq", f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b}", f"{a} * x + {a * b} = {a} * x + {a * b} ; 0 = 0", "identita")
    a = rng.randint(2, 7)
    b = rng.randint(1, 9)
    delta = rng.randint(1, 7)
    return _pack("identita_eq", f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b + delta}", f"{a} * x + {a * b} = {a} * x + {a * b + delta} ; 0 = {delta}", "nessuna")


def _sample_calcola_potenze_frazioni(rng: random.Random) -> dict[str, Any]:
    shape = rng.choice(["pow_div_pow", "pow_plus_pow", "pow_mul_add", "paren_pow", "mul_sub_2d", "div_frac"])
    if shape == "pow_div_pow":
        b1, e1 = rng.randint(2, 9), rng.randint(2, 4)
        b2, e2 = rng.randint(2, 9), rng.randint(2, 3)
        p1, p2 = b1 ** e1, b2 ** e2
        fr = Fraction(p1, p2)
        g = math.gcd(p1, p2)
        return _pack("calcola_potenze_frazioni", f"calcola {b1} ^ {e1} / {b2} ^ {e2}", f"{b1} ^ {e1} = {p1} ; {b2} ^ {e2} = {p2} ; mcd {p1} , {p2} = {g}", _fmt_frac(fr))
    if shape == "pow_plus_pow":
        b1, e1 = rng.randint(2, 8), rng.randint(2, 3)
        b2, e2 = rng.randint(2, 8), rng.randint(2, 3)
        op = rng.choice(["+", "-"])
        p1, p2 = b1 ** e1, b2 ** e2
        ans = p1 + p2 if op == "+" else p1 - p2
        return _pack("calcola_potenze_frazioni", f"calcola {b1} ^ {e1} {op} {b2} ^ {e2}", f"{b1} ^ {e1} = {p1} ; {b2} ^ {e2} = {p2} ; {p1} {op} {p2} = {ans}", str(ans))
    if shape == "pow_mul_add":
        a = rng.randint(2, 9)
        b, e = rng.randint(2, 6), rng.randint(2, 3)
        c = rng.randint(1, 30)
        op = rng.choice(["+", "-"])
        pw = b ** e
        pr = a * pw
        ans = pr + c if op == "+" else pr - c
        return _pack("calcola_potenze_frazioni", f"calcola {a} * {b} ^ {e} {op} {c}", f"{b} ^ {e} = {pw} ; {a} * {pw} = {pr} ; {pr} {op} {c} = {ans}", str(ans))
    if shape == "paren_pow":
        a, b = rng.randint(1, 12), rng.randint(1, 12)
        c, e = rng.randint(2, 5), rng.randint(2, 3)
        s, pw = a + b, c ** e
        ans = s * pw
        return _pack("calcola_potenze_frazioni", f"calcola ( {a} + {b} ) * {c} ^ {e}", f"{a} + {b} = {s} ; {c} ^ {e} = {pw} ; {s} * {pw} = {ans}", str(ans))
    if shape == "mul_sub_2d":
        a, b = rng.randint(12, 95), rng.randint(12, 95)
        c = rng.randint(10, 95)
        op = rng.choice(["-", "+"])
        pr = a * b
        ans = pr - c if op == "-" else pr + c
        return _pack("calcola_potenze_frazioni", f"calcola {a} * {b} {op} {c}", f"{a} * {b} = {pr} ; {pr} {op} {c} = {ans}", str(ans))
    num, den = rng.randint(2, 120), rng.randint(2, 90)
    fr = Fraction(num, den)
    return _pack("calcola_potenze_frazioni", f"calcola {num} / {den}", f"mcd {num} , {den} = {math.gcd(num, den)}", _fmt_frac(fr))


def _sample_risolvi2_bilaterale(rng: random.Random) -> dict[str, Any]:
    r = rng.randint(1, 15)
    d = rng.randint(1, 5)
    diff_a = rng.randint(1, 4)
    a = d + diff_a
    c1 = rng.randint(0, 12)
    c2 = c1 + diff_a * (r * r)
    lhs = f"{a} * x ^ 2" + (f" + {c1}" if c1 else "")
    rhs = (f"{d} * x ^ 2" if d > 1 else "x ^ 2") + f" + {c2}"
    if rng.random() < 0.3:
        lhs, rhs = rhs, lhs
    rhs_val = diff_a * (r * r)
    return _pack("risolvi2_bilaterale", f"risolvi2 {lhs} = {rhs}", f"sottrai {a} , {d} = {diff_a} ; {diff_a} * x ^ 2 = {rhs_val} ; x ^ 2 = {r * r} ; radice {r * r} = {r}", f"-{r} , {r}")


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
    if t == "risolvi2_bilaterale":
        return _sample_risolvi2_bilaterale(rng)
    return sample_v10_full_batch_item(rng, task=t, max_digits=max_digits, split=split)


def corrupt_ids_hard_negative_v11(seq_ids: list[int], pfx_len: int, rng: random.Random) -> list[int]:
    out = list(seq_ids)
    for i in range(len(out) - 1, pfx_len - 1, -1):
        if out[i] == _ID_IDENTITA:
            out[i] = _ID_NESSUNA
            return out
        if out[i] == _ID_NESSUNA:
            out[i] = _ID_IDENTITA
            return out
    return corrupt_ids_hard_negative(seq_ids, pfx_len, rng)


def sample_math_jepa_equiv_pair_v11(rng: random.Random, max_digits: int = 6) -> tuple[str, str]:
    if rng.random() < 0.15:
        a = rng.randint(2, 9)
        b = rng.randint(1, 9)
        return f"risolvi {a} * ( x + {b} ) = {a} * x + {a * b}", f"risolvi {a} * x + {a * b} = {a} * x + {a * b}"
    return sample_equivalent_pair_v10(rng, max_digits=max_digits)
