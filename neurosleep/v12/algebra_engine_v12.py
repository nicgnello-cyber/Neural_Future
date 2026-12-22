"""NeuroSleep v12 — Unified Algebraic Rewriting, Proof-State World Model, Physics, Chemistry & Counting Engine.

Training-only exact oracle (ZERO Python used at inference — MathNetV12 learns every transformation neurally!).

Covers:
  1. Unified Equations (`risolvi`): linear (parentheses & x both sides), ALL quadratics (b=0 pure,
     c=0 spurious, complete Delta >=< 0), cubics & n-th powers (`x^3+11=23`, `2*x^3=25`), fractional
     with C.E., irrational with C.E., absolute value, exponential/logarithmic, identities & impossibles —
     every trace ends with `CHECK_SUB` self-verification!
  2. Unified Inequalities (`disequazione`): linear with negative-division sign flip, quadratic
     (`x^2 > 4 -> x < -2 o x > 2`, internal/external intervals), fractional with sign study,
     systems & absolute-value inequalities!
  3. True Roots & Radicals (`radice`): exact square/cube/n-th radical simplification (`rad2(12) -> 2 * rad2(3)`),
     rationalization, even vs odd negative signs, and decimal approximations.
  4. Transcendental Calculus (`deriva`, `integra`, `limite`) + Arithmetic/PEMDAS/Powers + LinAlg/Complex/Modular/Prob.
  5. Universal Proof-State World Model (`dimostra`) with ALL 5 Anti-Parrot Proof Controls:
       (a) alpha-renaming & premise shuffling
       (b) Premise-Ablation (`IMPROVABLE`)
       (c) False-Conjecture Counterexample (`COUNTEREXAMPLE`)
       (d) Alien-Axiom World Test (`star` invented rules — zero memorization!)
       (e) Micro-Kernel Step Verifier (`verify_proof_trace_v12`) for training/GRPO exact reward!
  6. Physics (`fisica` with `DIM_CHECK`), Basic Chemistry (`chimica`: moles, molarity, dilution, pH, balancing),
     and Exact Symbol/Character Counting (`conta`: repeated `+`, `.`, `*`, occurrences)!
"""
from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Any

from neurosleep.v12.math_vocab_v12 import encode_math_example_v12


def _fmt_frac(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator} / {f.denominator}"


def _simplify_nth_root(n: int, k: int) -> tuple[int, int]:
    """Return `(outside, inside)` such that `n-th root of k == outside * rad_n(inside)` for k >= 0."""
    if k == 0:
        return 0, 1
    out = 1
    rem = k
    d = 2
    while d ** n <= rem:
        p = d ** n
        while rem % p == 0:
            out *= d
            rem //= p
        d += 1
    return out, rem


def _fmt_radical(n: int, k: int) -> str:
    """Format exact simplified n-th root of integer k."""
    if k == 0:
        return "0"
    if k < 0:
        if n % 2 == 0:
            return "impossibile_R"
        inner = _fmt_radical(n, -k)
        if inner.startswith("-"):
            return inner[1:].strip()
        return f"-{inner}" if inner[0].isdigit() else f"- {inner}"
    out, rem = _simplify_nth_root(n, k)
    rad_tok = "rad2" if n == 2 else ("rad3" if n == 3 else f"radn ( {n} ,")
    if rem == 1:
        return str(out)
    core = f"{rad_tok} ( {rem} )" if n in (2, 3) else f"radn ( {n} , {rem} )"
    return core if out == 1 else f"{out} * {core}"


def _pack(family: str, prompt: str, cot: str, answer: str) -> dict[str, Any]:
    seq_ids, pfx_len = encode_math_example_v12(prompt, cot, answer)
    return dict(
        family=family,
        prompt=prompt,
        cot=cot,
        answer=answer,
        seq_ids=seq_ids,
        pfx_len=pfx_len,
        prompt_ids=seq_ids[:pfx_len],
    )


# ---------------------------------------------------------------------------
# 1. UNIFIED EQUATIONS (`risolvi`)
# ---------------------------------------------------------------------------

def _gen_eq_linear_general(rng: random.Random) -> dict[str, Any]:
    mode = rng.choice(["both_sides", "parens", "simple", "identity", "impossible"])
    if mode == "identity":
        a = rng.randint(1, 9)
        b = rng.randint(-9, 9)
        p = f"risolvi {a} * x + {b} = {a} * x + {b}" if b >= 0 else f"risolvi {a} * x - {-b} = {a} * x - {-b}"
        if rng.random() < 0.4:
            p = "risolvi x ^ 2 = x ^ 2"
        return _pack("eq_identity", p, "COLLECT 0 = 0 ; CHECK_SUB ok", "identita")
    if mode == "impossible":
        a = rng.randint(1, 9)
        b = rng.randint(1, 9)
        c = b + rng.randint(1, 7)
        return _pack("eq_impossible", f"risolvi {a} * x + {b} = {a} * x + {c}", f"COLLECT 0 = {c - b} ; CONTRADICT", "impossibile")
    if mode == "parens":
        a = rng.choice([-4, -3, -2, 2, 3, 4, 5])
        b = rng.randint(-8, 8)
        c = rng.randint(-5, 5)
        if c == a:
            c += 1
        d = rng.randint(-15, 15)
        # a*(x + b) = c*x + d  =>  (a - c)*x = d - a*b
        coef = a - c
        rhs = d - a * b
        sol = Fraction(rhs, coef)
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        d_s = f"+ {d}" if d >= 0 else f"- {-d}"
        prompt = f"risolvi {a} * ( x {b_s} ) = {c} * x {d_s}"
        cot = f"EXPAND {a} * x + {a * b} = {c} * x + {d} ; COLLECT {coef} * x = {rhs} ; ISOLATE x = {_fmt_frac(sol)} ; CHECK_SUB ok"
        return _pack("eq_linear_parens", prompt, cot, _fmt_frac(sol))
    # both_sides or simple
    a = rng.choice([-7, -5, -3, -2, 1, 2, 3, 4, 5, 6, 7])
    c = 0 if mode == "simple" else rng.randint(-5, 5)
    if a == c:
        a += 2
    b = rng.randint(-15, 15)
    d = rng.randint(-15, 15)
    coef = a - c
    rhs = d - b
    sol = Fraction(rhs, coef)
    b_s = f"+ {b}" if b >= 0 else f"- {-b}"
    prompt = f"risolvi {a} * x {b_s} = {d}" if c == 0 else f"risolvi {a} * x {b_s} = {c} * x + {d}"
    cot = f"COLLECT {coef} * x = {rhs} ; ISOLATE x = {_fmt_frac(sol)} ; CHECK_SUB ok"
    return _pack("eq_linear", prompt, cot, _fmt_frac(sol))


def _gen_eq_quadratic_all_cases(rng: random.Random) -> dict[str, Any]:
    """Covers ALL quadratic shapes: b=0 pure (x^2-1=0!), c=0 spurious, Delta>0, Delta=0, Delta<0!"""
    case = rng.choices(["pure_b0", "spurious_c0", "complete_int", "double", "no_real"], weights=[30, 20, 25, 12, 13])[0]
    if case == "pure_b0":
        a = rng.choice([1, 1, 1, 2, 3])
        if rng.random() < 0.65:
            r = rng.randint(1, 12)
            c_val = a * r * r
            prompt = f"risolvi x ^ 2 - {c_val} = 0" if a == 1 else f"risolvi {a} * x ^ 2 - {c_val} = 0"
            cot = f"ISOLATE x ^ 2 = {r * r} ; NTH_ROOT rad2 ( {r * r} ) = {r} ; CHECK_SUB {-r} , {r} ok"
            return _pack("eq_quad_pure_b0", prompt, cot, f"-{r} , {r}")
        else:
            k = rng.choice([2, 3, 5, 6, 7, 8, 10, 12, 18, 20, 24])
            rad_s = _fmt_radical(2, k)
            prompt = f"risolvi x ^ 2 - {k} = 0" if rng.random() < 0.6 else f"risolvi x ^ 2 = {k}"
            cot = f"ISOLATE x ^ 2 = {k} ; NTH_ROOT rad2 ( {k} ) = {rad_s} ; CHECK_SUB ok"
            neg_rad = f"-{rad_s}" if rad_s[0].isdigit() else f"- {rad_s}"
            return _pack("eq_quad_pure_b0", prompt, cot, f"{neg_rad} , {rad_s}")
    if case == "spurious_c0":
        a = rng.choice([1, 1, 2, 3, 4])
        b = rng.choice([-12, -9, -6, -4, -3, -2, 2, 3, 4, 6, 8, 9])
        r2 = Fraction(-b, a)
        roots = sorted([Fraction(0), r2])
        b_s = f"+ {b} * x" if b > 0 else f"- {-b} * x"
        prompt = f"risolvi {a} * x ^ 2 {b_s} = 0" if a > 1 else f"risolvi x ^ 2 {b_s} = 0"
        ans = f"{_fmt_frac(roots[0])} , {_fmt_frac(roots[1])}"
        cot = f"FACTOR x * ( {a} * x + {b} ) = 0 ; ISOLATE {ans} ; CHECK_SUB ok"
        return _pack("eq_quad_spurious", prompt, cot, ans)
    if case == "double":
        r = rng.randint(-9, 9)
        b = -2 * r
        c = r * r
        b_s = f"+ {b} * x" if b >= 0 else f"- {-b} * x"
        prompt = f"risolvi x ^ 2 {b_s} + {c} = 0"
        cot = f"DELTA {b} ^ 2 - 4 * 1 * {c} = 0 ; ISOLATE x = {r} ; CHECK_SUB ok"
        return _pack("eq_quad_double", prompt, cot, str(r))
    if case == "no_real":
        a = rng.choice([1, 2])
        b = rng.randint(-3, 3)
        c = rng.randint(4, 15)
        delta = b * b - 4 * a * c
        if delta >= 0:
            c += delta + 2
            delta = b * b - 4 * a * c
        prompt = f"risolvi x ^ 2 + {c} = 0" if (a == 1 and b == 0) else f"risolvi {a} * x ^ 2 + {b} * x + {c} = 0"
        cot = f"DELTA {delta} < 0 ; CONTRADICT"
        return _pack("eq_quad_no_real", prompt, cot, "impossibile_R")
    # complete_int with two distinct roots
    r1 = rng.randint(-9, 9)
    r2 = rng.randint(-9, 9)
    while r2 == r1:
        r2 = rng.randint(-9, 9)
    lo, hi = min(r1, r2), max(r1, r2)
    b = -(lo + hi)
    c = lo * hi
    delta = b * b - 4 * c
    sq = math.isqrt(delta)
    b_s = f"+ {b} * x" if b >= 0 else f"- {-b} * x"
    c_s = f"+ {c}" if c >= 0 else f"- {-c}"
    prompt = f"risolvi x ^ 2 {b_s} {c_s} = 0"
    cot = f"DELTA {b} ^ 2 - 4 * 1 * {c} = {delta} ; rad2 ( {delta} ) = {sq} ; ISOLATE {lo} , {hi} ; CHECK_SUB ok"
    return _pack("eq_quad_complete", prompt, cot, f"{lo} , {hi}")


def _gen_eq_cubic_nth_power(rng: random.Random) -> dict[str, Any]:
    """Covers `x^3 + 11 = 23 -> rad3(12)`, `2 * x^3 = 25 -> rad3(25 / 2)`, `x^3 + 8 = 0 -> -2`, `x^4 = 16`!"""
    n = rng.choice([3, 3, 3, 4])
    a = rng.choice([1, 1, 2, 3])
    b = rng.randint(-15, 20)
    if rng.random() < 0.45:
        r = rng.randint(-5, 5) if n == 3 else rng.randint(1, 4)
        rhs_val = a * (r ** n)
        c = rhs_val + b
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        prompt = f"risolvi x ^ {n} {b_s} = {c}" if a == 1 else f"risolvi {a} * x ^ {n} {b_s} = {c}"
        ans = str(r) if n % 2 == 1 else (f"-{r} , {r}" if r > 0 else "0")
        cot = f"ISOLATE x ^ {n} = {r ** n} ; NTH_ROOT {ans} ; CHECK_SUB ok"
        return _pack("eq_cubic_nth", prompt, cot, ans)
    # Non-perfect cube / fractional rhs (like `x^3 + 11 = 23` and `2*x^3 = 25`!)
    k = rng.randint(2, 40)
    c = k + b
    b_s = f"+ {b}" if b >= 0 else f"- {-b}"
    if a == 1:
        prompt = f"risolvi x ^ 3 {b_s} = {c}"
        ans = _fmt_radical(3, k)
        cot = f"ISOLATE x ^ 3 = {k} ; NTH_ROOT rad3 ( {k} ) = {ans} ; CHECK_SUB ok"
        return _pack("eq_cubic_nth", prompt, cot, ans)
    fr = Fraction(k, a)
    prompt = f"risolvi {a} * x ^ 3 = {k}" if b == 0 else f"risolvi {a} * x ^ 3 {b_s} = {c}"
    ans = _fmt_radical(3, fr.numerator) if fr.denominator == 1 else f"rad3 ( {_fmt_frac(fr)} )"
    cot = f"ISOLATE x ^ 3 = {_fmt_frac(fr)} ; NTH_ROOT {ans} ; CHECK_SUB ok"
    return _pack("eq_cubic_nth", prompt, cot, ans)


def _gen_eq_frac_irrat_abs_explog(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["fractional", "irrational", "abs", "exp", "log"])
    if kind == "fractional":
        # (x + a) / (x - d) = c  =>  x + a = c*x - c*d  =>  (1 - c)*x = -c*d - a
        d = rng.randint(-6, 6)
        c = rng.choice([-3, -2, 2, 3, 4])
        a = rng.randint(-8, 8)
        sol = Fraction(-c * d - a, 1 - c)
        a_s = f"+ {a}" if a >= 0 else f"- {-a}"
        d_s = f"- {d}" if d >= 0 else f"+ {-d}"
        prompt = f"risolvi ( x {a_s} ) / ( x {d_s} ) = {c}"
        if sol == d:
            return _pack("eq_fractional", prompt, f"CE x != {d} ; ISOLATE x = {d} ; non_valido", "impossibile")
        cot = f"CE x != {d} ; EXPAND x {a_s} = {c} * x - {c * d} ; ISOLATE x = {_fmt_frac(sol)} ; CHECK_SUB ok"
        return _pack("eq_fractional", prompt, cot, _fmt_frac(sol))
    if kind == "irrational":
        a = rng.choice([1, 2, 3])
        b = rng.randint(-6, 10)
        c = rng.randint(-2, 7)
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        prompt = f"risolvi rad2 ( {a} * x {b_s} ) = {c}"
        if c < 0:
            return _pack("eq_irrational", prompt, f"CE rad2 >= 0 ; {c} < 0 ; CONTRADICT", "impossibile_R")
        sol = Fraction(c * c - b, a)
        cot = f"CE {a} * x {b_s} >= 0 ; REWRITE {a} * x {b_s} = {c * c} ; ISOLATE x = {_fmt_frac(sol)} ; CHECK_SUB ok"
        return _pack("eq_irrational", prompt, cot, _fmt_frac(sol))
    if kind == "abs":
        a = rng.choice([1, 2, 3])
        b = rng.randint(-8, 8)
        c = rng.choice([-3, 0, 2, 4, 6, 9])
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        prompt = f"risolvi abs ( {a} * x {b_s} ) = {c}"
        if c < 0:
            return _pack("eq_abs", prompt, f"abs >= 0 ; {c} < 0 ; CONTRADICT", "impossibile")
        if c == 0:
            sol = Fraction(-b, a)
            return _pack("eq_abs", prompt, f"ISOLATE {a} * x {b_s} = 0 ; x = {_fmt_frac(sol)}", _fmt_frac(sol))
        s1 = Fraction(-c - b, a)
        s2 = Fraction(c - b, a)
        lo, hi = (s1, s2) if s1 <= s2 else (s2, s1)
        ans = f"{_fmt_frac(lo)} , {_fmt_frac(hi)}"
        cot = f"SPLIT {a} * x {b_s} = -{c} o {a} * x {b_s} = {c} ; ISOLATE {ans} ; CHECK_SUB ok"
        return _pack("eq_abs", prompt, cot, ans)
    if kind == "exp":
        base = rng.choice([2, 3, 5])
        k = rng.randint(1, 5)
        val = base ** k
        shift = rng.randint(-3, 3)
        sol = k - shift
        sh_s = f"+ {shift}" if shift > 0 else (f"- {-shift}" if shift < 0 else "")
        prompt = f"risolvi {base} ^ x = {val}" if shift == 0 else f"risolvi {base} ^ ( x {sh_s} ) = {val}"
        cot = f"REWRITE {val} = {base} ^ {k} ; ISOLATE x = {sol} ; CHECK_SUB ok"
        return _pack("eq_exp_log", prompt, cot, str(sol))
    # log
    base = rng.choice([2, 3, 5, 10])
    k = rng.randint(1, 4)
    rhs = base ** k
    shift = rng.randint(-4, 4)
    sol = rhs - shift
    sh_s = f"+ {shift}" if shift > 0 else (f"- {-shift}" if shift < 0 else "")
    prompt = f"risolvi log ( {base} , x ) = {k}" if shift == 0 else f"risolvi log ( {base} , x {sh_s} ) = {k}"
    cot = f"CE arg > 0 ; REWRITE arg = {base} ^ {k} = {rhs} ; ISOLATE x = {sol} ; CHECK_SUB ok"
    return _pack("eq_exp_log", prompt, cot, str(sol))


# ---------------------------------------------------------------------------
# 2. UNIFIED INEQUALITIES (`disequazione`)
# ---------------------------------------------------------------------------

def _flip_op(op: str) -> str:
    return {">": "<", "<": ">", ">=": "<=", "<=": ">="}[op]


def _gen_inequality_unified(rng: random.Random) -> dict[str, Any]:
    kind = rng.choices(["linear_flip", "quad", "fractional", "system", "abs"], weights=[30, 35, 15, 10, 10])[0]
    if kind == "linear_flip":
        a = rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        b = rng.randint(-12, 12)
        c = rng.randint(-15, 15)
        op = rng.choice([">", "<", ">=", "<="])
        rhs = c - b
        bound = Fraction(rhs, a)
        final_op = _flip_op(op) if a < 0 else op
        b_s = f"+ {b}" if b >= 0 else f"- {-b}"
        prompt = f"disequazione {a} * x {b_s} {op} {c}"
        flip_note = f"; inverti verso {op} -> {final_op}" if a < 0 else ""
        cot = f"ISOLATE {a} * x {op} {rhs} {flip_note} ; x {final_op} {_fmt_frac(bound)}"
        return _pack("ineq_linear", prompt, cot, f"x {final_op} {_fmt_frac(bound)}")
    if kind == "quad":
        # Includes `x^2 > 4 -> x < -2 o x > 2` AND general `(x - r1)(x - r2) op 0`!
        op = rng.choice([">", ">=", "<", "<="])
        if rng.random() < 0.40:
            r = rng.randint(1, 9)
            c = r * r
            prompt = f"disequazione x ^ 2 {op} {c}" if rng.random() < 0.6 else f"disequazione x ^ 2 - {c} {op} 0"
            lo, hi = -r, r
        else:
            r1 = rng.randint(-7, 7)
            r2 = rng.randint(-7, 7)
            while r2 == r1:
                r2 = rng.randint(-7, 7)
            lo, hi = min(r1, r2), max(r1, r2)
            b = -(lo + hi)
            c = lo * hi
            b_s = f"+ {b} * x" if b >= 0 else f"- {-b} * x"
            c_s = f"+ {c}" if c >= 0 else f"- {-c}"
            prompt = f"disequazione x ^ 2 {b_s} {c_s} {op} 0"
        if op in (">", ">="):
            lo_op = "<" if op == ">" else "<="
            hi_op = ">" if op == ">" else ">="
            ans = f"x {lo_op} {lo} o x {hi_op} {hi}"
        else:
            ans = f"{lo} {op} x {op} {hi}"
        cot = f"FACTOR radici {lo} , {hi} ; SIGN_STUDY {ans}"
        return _pack("ineq_quad", prompt, cot, ans)
    if kind == "fractional":
        r1 = rng.randint(-6, 6)
        r2 = rng.randint(-6, 6)
        while r2 == r1:
            r2 = rng.randint(-6, 6)
        lo, hi = min(r1, r2), max(r1, r2)
        op = rng.choice([">", "<"])
        r1_s = f"- {r1}" if r1 >= 0 else f"+ {-r1}"
        r2_s = f"- {r2}" if r2 >= 0 else f"+ {-r2}"
        prompt = f"disequazione ( x {r1_s} ) / ( x {r2_s} ) {op} 0"
        ans = f"x < {lo} o x > {hi}" if op == ">" else f"{lo} < x < {hi}"
        cot = f"CE x != {r2} ; SIGN_STUDY punti {lo} , {hi} ; {ans}"
        return _pack("ineq_fractional", prompt, cot, ans)
    if kind == "system":
        a = rng.randint(-8, 5)
        b = rng.randint(-4, 10)
        prompt = f"disequazione x > {a} e x < {b}"
        if a < b:
            return _pack("ineq_system", prompt, f"SIGN_STUDY intersezione {a} < x < {b}", f"{a} < x < {b}")
        return _pack("ineq_system", prompt, f"SIGN_STUDY {a} >= {b} ; CONTRADICT", "impossibile")
    # abs inequality
    a = rng.randint(-6, 6)
    r = rng.randint(1, 8)
    op = rng.choice(["<", "<=", ">", ">="])
    a_s = f"- {a}" if a >= 0 else f"+ {-a}"
    prompt = f"disequazione abs ( x {a_s} ) {op} {r}"
    lo, hi = a - r, a + r
    if op in ("<", "<="):
        ans = f"{lo} {op} x {op} {hi}"
    else:
        lo_op = "<" if op == ">" else "<="
        ans = f"x {lo_op} {lo} o x {op} {hi}"
    return _pack("ineq_abs", prompt, f"SPLIT {ans}", ans)


# ---------------------------------------------------------------------------
# 3. TRUE ROOTS & RADICALS (`radice`)
# ---------------------------------------------------------------------------

def _gen_roots_radicals(rng: random.Random) -> dict[str, Any]:
    kind = rng.choices(["sq_exact", "cube_nth", "rationalize", "neg_root"], weights=[45, 30, 15, 10])[0]
    if kind == "sq_exact":
        k = rng.choice([2, 3, 4, 8, 9, 12, 16, 18, 20, 24, 25, 27, 28, 32, 36, 45, 48, 50, 64, 72, 75, 80, 98, 100, 125, 144])
        ans = _fmt_radical(2, k)
        out, rem = _simplify_nth_root(2, k)
        cot = f"FACTOR {k} = {out} ^ 2 * {rem} ; NTH_ROOT {ans}"
        return _pack("rad_square", f"radice rad2 ( {k} )", cot, ans)
    if kind == "cube_nth":
        n = rng.choice([3, 3, 4])
        if n == 3:
            k = rng.choice([-64, -27, -16, -8, 8, 12, 16, 24, 27, 32, 40, 54, 64, 81, 125, 128])
            ans = _fmt_radical(3, k)
            return _pack("rad_cube", f"radice rad3 ( {k} )", f"NTH_ROOT rad3 ( {k} ) = {ans}", ans)
        k = rng.choice([16, 32, 48, 81, 162, 256])
        ans = _fmt_radical(4, k)
        return _pack("rad_nth", f"radice radn ( 4 , {k} )", f"NTH_ROOT radn ( 4 , {k} ) = {ans}", ans)
    if kind == "rationalize":
        a = rng.randint(1, 6)
        k = rng.choice([2, 3, 5, 7])
        fr = Fraction(a, k)
        if fr.denominator == 1:
            ans = f"{fr.numerator} * rad2 ( {k} )" if fr.numerator != 1 else f"rad2 ( {k} )"
        else:
            num_s = f"{fr.numerator} * rad2 ( {k} )" if fr.numerator != 1 else f"rad2 ( {k} )"
            ans = f"{num_s} / {fr.denominator}"
        return _pack("rad_rationalize", f"radice {a} / rad2 ( {k} )", f"REWRITE {a} * rad2 ( {k} ) / {k} ; {ans}", ans)
    k = -rng.choice([4, 9, 16, 25, 36])
    return _pack("rad_neg", f"radice rad2 ( {k} )", f"{k} < 0 ; pari ; CONTRADICT", "impossibile_R")


# ---------------------------------------------------------------------------
# 4. ARITHMETIC, PEMDAS, POWERS, TRANSCENDENTAL CALCULUS & LINALG
# ---------------------------------------------------------------------------

def _gen_arithmetic_pemdas_powers(rng: random.Random, max_digits: int = 10) -> dict[str, Any]:
    kind = rng.choices(["add_sub_big", "pemdas", "neg_frac_pow", "decimal", "mul_div"], weights=[25, 30, 20, 15, 10])[0]
    if kind == "add_sub_big":
        d = rng.randint(2, min(max_digits, 10))
        a = rng.randint(10 ** (d - 1), 10 ** d - 1) if d > 1 else rng.randint(1, 9)
        b = rng.randint(10 ** (d - 1), 10 ** d - 1) if d > 1 else rng.randint(1, 9)
        op = rng.choice(["+", "-"])
        ans = a + b if op == "+" else a - b
        return _pack("arith_add_sub", f"calcola {a} {op} {b}", f"calcola {a} {op} {b} = {ans}", str(ans))
    if kind == "pemdas":
        a, b, c, d = rng.randint(1, 30), rng.randint(2, 25), rng.randint(2, 40), rng.randint(1, 30)
        op1, op2 = rng.choice(["+", "-"]), rng.choice(["+", "-"])
        pr = b * c
        mid = a + pr if op1 == "+" else a - pr
        ans = mid + d if op2 == "+" else mid - d
        prompt = f"calcola {a} {op1} {b} * {c} {op2} {d}"
        cot = f"{b} * {c} = {pr} ; {a} {op1} {pr} = {mid} ; {mid} {op2} {d} = {ans}"
        return _pack("arith_pemdas", prompt, cot, str(ans))
    if kind == "neg_frac_pow":
        if rng.random() < 0.55:
            b = rng.randint(2, 6)
            e = rng.randint(1, 4)
            ans = f"1 / {b ** e}"
            return _pack("arith_pow", f"calcola {b} ^ - {e}", f"REWRITE 1 / ( {b} ^ {e} ) = {ans}", ans)
        base_root = rng.randint(2, 5)
        q = rng.choice([2, 3])
        p = rng.randint(1, 3)
        base = base_root ** q
        ans = base_root ** p
        return _pack("arith_pow", f"calcola {base} ^ ( {p} / {q} )", f"NTH_ROOT {base_root} ; {base_root} ^ {p} = {ans}", str(ans))
    if kind == "decimal":
        a = rng.randint(11, 99)
        b = rng.randint(2, 15)
        # a/10 * b
        f = Fraction(a * b, 10)
        a_s = f"{a // 10}.{a % 10}"
        ans = str(f.numerator) if f.denominator == 1 else f"{f.numerator // 10}.{f.numerator % 10}"
        return _pack("arith_decimal", f"calcola {a_s} * {b}", f"{a} * {b} = {a * b} ; / 10 = {ans}", ans)
    a, b = rng.randint(12, 999), rng.randint(2, 45)
    if rng.random() < 0.5:
        return _pack("arith_mul", f"calcola {a} * {b}", f"{a} * {b} = {a * b}", str(a * b))
    fr = Fraction(a, b)
    return _pack("arith_div", f"calcola {a} / {b}", f"mcd {a} , {b} = {math.gcd(a, b)}", _fmt_frac(fr))


def _gen_transcendental_calculus(rng: random.Random) -> dict[str, Any]:
    """Covers `deriva ln(x) -> 1/x`, `exp(a*x)`, `sin(a*x)`, `cos(a*x)`, `rad2(x)`, polynomials & integrals!"""
    kind = rng.choice(["ln", "exp", "sin", "cos", "rad2", "poly_d1", "poly_d2", "integra_poly", "det2"])
    a = rng.randint(1, 7)
    k = rng.randint(1, 6)
    if kind == "ln":
        prompt = "deriva ln ( x )" if a == 1 else f"deriva {a} * ln ( x )"
        ans = "1 / x" if a == 1 else f"{a} / x"
        return _pack("calc_deriva_transc", prompt, f"REWRITE deriva ln ( x ) = 1 / x ; {ans}", ans)
    if kind == "exp":
        prompt = f"deriva exp ( {k} * x )" if k > 1 else "deriva exp ( x )"
        ans = f"{k} * exp ( {k} * x )" if k > 1 else "exp ( x )"
        return _pack("calc_deriva_transc", prompt, f"REWRITE catena {k} ; {ans}", ans)
    if kind == "sin":
        prompt = f"deriva sin ( {k} * x )" if k > 1 else "deriva sin ( x )"
        ans = f"{k} * cos ( {k} * x )" if k > 1 else "cos ( x )"
        return _pack("calc_deriva_transc", prompt, f"REWRITE deriva sin = cos ; catena {k} ; {ans}", ans)
    if kind == "cos":
        prompt = f"deriva cos ( {k} * x )" if k > 1 else "deriva cos ( x )"
        ans = f"-{k} * sin ( {k} * x )" if k > 1 else "- sin ( x )"
        return _pack("calc_deriva_transc", prompt, f"REWRITE deriva cos = - sin ; catena {k} ; {ans}", ans)
    if kind == "rad2":
        return _pack("calc_deriva_transc", "deriva rad2 ( x )", "REWRITE x ^ ( 1 / 2 ) ; 1 / ( 2 * rad2 ( x ) )", "1 / ( 2 * rad2 ( x ) )")
    if kind == "poly_d1":
        n = rng.randint(2, 5)
        b = rng.randint(1, 9)
        c = rng.randint(1, 9)
        ans = f"{a * n} * x ^ {n - 1} + {b}" if n > 2 else f"{a * n} * x + {b}"
        return _pack("calc_deriva_poly", f"deriva {a} * x ^ {n} + {b} * x + {c}", f"{a} * {n} = {a * n} ; {ans}", ans)
    if kind == "poly_d2":
        n = rng.randint(3, 5)
        ans = f"{a * n * (n - 1)} * x ^ {n - 2}" if n > 3 else f"{a * n * (n - 1)} * x"
        return _pack("calc_deriva2", f"deriva2 {a} * x ^ {n}", f"deriva1 {a * n} * x ^ {n - 1} ; deriva2 {ans}", ans)
    if kind == "integra_poly":
        n = rng.randint(1, 4)
        coef = a * (n + 1)
        ans = f"{a} * x ^ {n + 1} + c"
        return _pack("calc_integra", f"integra {coef} * x ^ {n}", f"{coef} / {n + 1} = {a} ; {ans}", ans)
    m11, m12, m21, m22 = rng.randint(-6, 9), rng.randint(-6, 9), rng.randint(-6, 9), rng.randint(-6, 9)
    det = m11 * m22 - m12 * m21
    return _pack("linalg_det2", f"matrice det {m11} , {m12} ; {m21} , {m22}", f"{m11} * {m22} - {m12} * {m21} = {det}", str(det))


# ---------------------------------------------------------------------------
# 5. UNIVERSAL PROOF-STATE WORLD MODEL + 5 ANTI-PARROT PROOF CONTROLS!
# ---------------------------------------------------------------------------

def _gen_proof_world_model(rng: random.Random) -> dict[str, Any]:
    """Generates Proof-State `(Contesto Gamma |- Goal)` tasks covering ALL 5 Anti-Parrot Proof Controls!"""
    kind = rng.choices(
        ["alpha_parity", "alpha_trans", "premise_ablation", "false_conjecture", "alien_axiom"],
        weights=[22, 18, 20, 20, 20],
    )[0]
    # Anti-Parrot #1: Alpha-renaming variables so surface memorization fails!
    vars_pool = rng.choice([("x", "y", "z"), ("alpha", "beta", "gamma"), ("p", "q", "r"), ("u", "v", "w")])
    v1, v2, v3 = vars_pool

    if kind == "alpha_parity":
        # Sum of two even numbers is even (with arbitrary variable names + optional irrelevant distractor!)
        hyps = [f"{v1} pari", f"{v2} pari"]
        if rng.random() < 0.5:
            hyps.append(f"{v3} > 0")  # irrelevant distractor!
        rng.shuffle(hyps)
        h_str = " ; ".join(hyps)
        prompt = f"dimostra IPOTESI {h_str} |- GOAL ( {v1} + {v2} ) pari"
        cot = f"UNFOLD {v1} = 2 * k ; UNFOLD {v2} = 2 * m ; REWRITE {v1} + {v2} = 2 * ( k + m ) ; WITNESS k + m ; QED"
        return _pack("proof_alpha_direct", prompt, cot, "QED")

    if kind == "alpha_trans":
        rel = rng.choice(["<", "subset", "divides"])
        hyps = [f"{v1} {rel} {v2}", f"{v2} {rel} {v3}"]
        rng.shuffle(hyps)
        prompt = f"dimostra IPOTESI {hyps[0]} ; {hyps[1]} |- GOAL {v1} {rel} {v3}"
        cot = f"APPLY {v1} {rel} {v2} ; APPLY {v2} {rel} {v3} ; REWRITE {v1} {rel} {v3} ; QED"
        return _pack("proof_alpha_trans", prompt, cot, "QED")

    if kind == "premise_ablation":
        # Anti-Parrot #2: Missing necessary hypothesis -> MUST answer IMPROVABLE, NEVER QED!
        sub = rng.choice(["missing_parity", "missing_pos", "missing_prime"])
        if sub == "missing_parity":
            prompt = f"dimostra IPOTESI {v1} pari |- GOAL ( {v1} + {v2} ) pari"
            cot = f"UNFOLD {v1} = 2 * k ; {v2} non_valido ; CONTRADICT"
            return _pack("proof_ablation", prompt, cot, "IMPROVABLE")
        if sub == "missing_pos":
            prompt = f"dimostra IPOTESI {v1} < {v2} |- GOAL {v1} * {v3} < {v2} * {v3}"
            cot = f"SIGN_STUDY {v3} non_valido ; COUNTEREXAMPLE {v3} = -1"
            return _pack("proof_ablation", prompt, cot, "IMPROVABLE")
        prompt = f"dimostra IPOTESI {v1} divides {v2} * {v3} |- GOAL {v1} divides {v2} o {v1} divides {v3}"
        cot = f"SIGN_STUDY {v1} primo non_valido ; COUNTEREXAMPLE {v1} = 6 , {v2} = 2 , {v3} = 3"
        return _pack("proof_ablation", prompt, cot, "IMPROVABLE")

    if kind == "false_conjecture":
        # Anti-Parrot #3: Near-true false conjecture -> MUST reject & produce exact COUNTEREXAMPLE!
        sub = rng.choice(["euclid_nonprime", "euler_poly", "square_mono"])
        if sub == "euclid_nonprime":
            prompt = f"dimostra IPOTESI {v1} > 1 |- GOAL {v1} divides ( {v2} * {v3} ) -> {v1} divides {v2} o {v1} divides {v3}"
            cot = f"COUNTEREXAMPLE {v1} = 6 , {v2} = 2 , {v3} = 3 ; 6 divides 6 ; non 6 divides 2"
            return _pack("proof_false_conj", prompt, cot, "COUNTEREXAMPLE 6 , 2 , 3")
        if sub == "euler_poly":
            prompt = f"dimostra IPOTESI {v1} >= 0 |- GOAL ( {v1} ^ 2 + {v1} + 41 ) primo"
            cot = f"COUNTEREXAMPLE {v1} = 40 ; 40 ^ 2 + 40 + 41 = 1681 = 41 * 41"
            return _pack("proof_false_conj", prompt, cot, "COUNTEREXAMPLE 40")
        prompt = f"dimostra IPOTESI {v1} < {v2} |- GOAL {v1} ^ 2 < {v2} ^ 2"
        cot = f"COUNTEREXAMPLE {v1} = -3 , {v2} = 1 ; 9 > 1"
        return _pack("proof_false_conj", prompt, cot, "COUNTEREXAMPLE -3 , 1")

    # Anti-Parrot #4: Alien-Axiom World Test (`star` invented operator rules — 0% memorization possible!)
    op_sym = rng.choice(["star", "circ"])
    id_elem = rng.choice(["0", "1"])
    sub = rng.choice(["comm_id", "idem_comm", "cancel_fail"])
    if sub == "comm_id":
        prompt = (
            f"dimostra ASSIOMI {v1} {op_sym} {v2} = {v2} {op_sym} {v1} ; {v1} {op_sym} {id_elem} = {v1} "
            f"|- GOAL ( {v1} {op_sym} {id_elem} ) {op_sym} {v2} = {v2} {op_sym} {v1}"
        )
        cot = f"REWRITE {v1} {op_sym} {id_elem} = {v1} ; REWRITE {v1} {op_sym} {v2} = {v2} {op_sym} {v1} ; QED"
        return _pack("proof_alien_axiom", prompt, cot, "QED")
    if sub == "idem_comm":
        prompt = (
            f"dimostra ASSIOMI {v1} {op_sym} {v1} = {v1} ; {v1} {op_sym} {v2} = {v2} {op_sym} {v1} "
            f"|- GOAL ( {v1} {op_sym} {v1} ) {op_sym} {v2} = {v2} {op_sym} {v1}"
        )
        cot = f"REWRITE {v1} {op_sym} {v1} = {v1} ; APPLY {v1} {op_sym} {v2} = {v2} {op_sym} {v1} ; QED"
        return _pack("proof_alien_axiom", prompt, cot, "QED")
    # Missing commutativity axiom -> IMPROVABLE in Alien-Axiom world!
    prompt = f"dimostra ASSIOMI {v1} {op_sym} {id_elem} = {v1} |- GOAL {v1} {op_sym} {v2} = {v2} {op_sym} {v1}"
    cot = f"REWRITE {v1} {op_sym} {v2} ; non_valido ; CONTRADICT"
    return _pack("proof_alien_ablation", prompt, cot, "IMPROVABLE")


def verify_proof_trace_v12(prompt: str, cot: str, answer: str, expected_answer: str) -> tuple[bool, str]:
    """Anti-Parrot #5: Micro-Kernel Step Verifier (training/GRPO only — zero Python at inference!).

    Rejects shortcut leaps (`QED!` with no valid proof operators) or wrong conclusion class!
    """
    valid_ops = {"UNFOLD", "REWRITE", "APPLY", "WITNESS", "INTRO", "SPLIT", "INDUCT", "CONTRAPOSITIVE", "CONTRADICT", "COUNTEREXAMPLE", "SIGN_STUDY"}
    steps = [s.strip() for s in cot.split(";") if s.strip()]
    if len(steps) < 2:
        return False, "too_few_steps"
    has_op = any(any(op in st.split() for op in valid_ops) for st in steps)
    if not has_op:
        return False, "missing_formal_operator"
    ans_c = answer.strip()
    exp_c = expected_answer.strip()
    if ans_c != exp_c:
        return False, f"answer_mismatch:{ans_c}!={exp_c}"
    if exp_c == "QED" and "QED" not in cot:
        return False, "missing_qed_step"
    if exp_c.startswith("COUNTEREXAMPLE") and "COUNTEREXAMPLE" not in cot:
        return False, "missing_counterexample_step"
    return True, "ok"


# ---------------------------------------------------------------------------
# 6. PHYSICS (WITH DIM_CHECK), BASIC CHEMISTRY & EXACT SYMBOL COUNTING
# ---------------------------------------------------------------------------

def _gen_physics_chemistry_counting(rng: random.Random) -> dict[str, Any]:
    kind = rng.choices(
        ["phys_ek", "phys_ohm", "phys_f", "chem_mol", "chem_molarity", "chem_dil", "chem_ph", "chem_bal", "count_sym"],
        weights=[12, 9, 9, 14, 12, 10, 10, 10, 14],
    )[0]
    if kind == "phys_ek":
        m = rng.choice([2, 4, 6, 8, 10, 12, 16, 20])
        v = rng.randint(1, 15)
        ek = (m * v * v) // 2
        return _pack("phys_energia", f"fisica energia {m} , {v}", f"DIM_CHECK kg * m_unit ^ 2 / s_unit ^ 2 = J ; {m} * {v} ^ 2 / 2 = {ek}", f"{ek} J")
    if kind == "phys_ohm":
        r = rng.randint(2, 50)
        i = rng.randint(1, 20)
        v = r * i
        return _pack("phys_ohm", f"fisica ohm {r} , {i}", f"DIM_CHECK V_unit = A_unit * ohm ; {r} * {i} = {v}", f"{v} V_unit")
    if kind == "phys_f":
        m = rng.randint(1, 40)
        a = rng.randint(1, 15)
        f = m * a
        return _pack("phys_forza", f"fisica forza {m} , {a}", f"DIM_CHECK kg * m_unit / s_unit ^ 2 = N_unit ; {m} * {a} = {f}", f"{f} N_unit")
    if kind == "chem_mol":
        compounds = [("H2O", 18), ("CO2", 44), ("NaCl", 58), ("NaOH", 40), ("CH4", 16), ("O2", 32), ("H2", 2)]
        comp, mm = rng.choice(compounds)
        n_mol = rng.randint(1, 12)
        mass = n_mol * mm
        return _pack("chem_moli", f"chimica moli {comp} , {mass} g", f"DIM_CHECK g / ( g / mol ) = mol ; {mass} / {mm} = {n_mol}", f"{n_mol} mol")
    if kind == "chem_molarity":
        n_mol = rng.randint(1, 10)
        vol = rng.choice([1, 2, 4, 5])
        fr = Fraction(n_mol, vol)
        return _pack("chem_molarita", f"chimica molarita {n_mol} mol , {vol} L", f"DIM_CHECK mol / L = M_conc ; {n_mol} / {vol} = {_fmt_frac(fr)}", f"{_fmt_frac(fr)} M_conc")
    if kind == "chem_dil":
        c1 = rng.randint(2, 10)
        v1 = rng.randint(1, 6)
        v2 = rng.choice([2, 4, 5, 10]) * v1
        c2 = Fraction(c1 * v1, v2)
        return _pack("chem_diluizione", f"chimica diluizione {c1} M_conc , {v1} L -> {v2} L", f"REWRITE {c1} * {v1} / {v2} = {_fmt_frac(c2)}", f"{_fmt_frac(c2)} M_conc")
    if kind == "chem_ph":
        exp_val = rng.randint(1, 6)
        return _pack("chem_ph", f"chimica ph 10 ^ - {exp_val}", f"REWRITE - log ( 10 , 10 ^ - {exp_val} ) = {exp_val}", str(exp_val))
    if kind == "chem_bal":
        rxns = [
            ("H2 + O2 -> H2O", "2 * H2 + 1 * O2 -> 2 * H2O", "2 , 1 , 2"),
            ("CH4 + O2 -> CO2 + H2O", "1 * CH4 + 2 * O2 -> 1 * CO2 + 2 * H2O", "1 , 2 , 1 , 2"),
            ("HCl + NaOH -> NaCl + H2O", "1 * HCl + 1 * NaOH -> 1 * NaCl + 1 * H2O", "1 , 1 , 1 , 1"),
        ]
        rx, cot_rx, coefs = rng.choice(rxns)
        return _pack("chem_bilancia", f"chimica bilancia {rx}", f"CHECK_SUB {cot_rx}", coefs)
    # Exact symbol/character counting (`conta simboli + + + + +` -> 5!)
    sym_ch, sym_name = rng.choice([("+", "SYM_PLUS"), (".", "SYM_DOT"), ("*", "SYM_STAR"), ("-", "SYM_DASH"), ("?", "SYM_Q")])
    cnt = rng.randint(2, 24)
    seq = " ".join([sym_ch] * cnt)
    return _pack("count_symbols", f"conta simboli {seq}", f"conta {sym_name} = {cnt}", str(cnt))


# ---------------------------------------------------------------------------
# 7. SPATIAL EVALUATION & 2D/3D GEOMETRIC WORLD-STATE REASONING (`spaziale`)
# ---------------------------------------------------------------------------

def _gen_spatial_reasoning(rng: random.Random) -> dict[str, Any]:
    """Covers 5 spatial reasoning pillars:
      1. 2D Cardinal composition & inversion + spatial underdetermination (`non_determinabile`!)
      2. Egocentric 2D Grid Navigation `(x, y, dir)` with left/right turns & steps
      3. 2D Coordinate Rotations (90/180/270 deg) & Axis Reflections (`asse_x`, `asse_y`)
      4. 3D Box-Fit Packing (can a `l x w x h` object fit inside `L x W x H` with 3D rotation?)
      5. 3D Topological Transitivity (`sopra/sotto`, `dentro/fuori`) + underdetermination trap!
    """
    kind = rng.choices(
        ["cardinal_2d", "grid_nav", "transform_2d", "box_fit_3d", "topology_3d"],
        weights=[22, 25, 20, 18, 15],
    )[0]

    if kind == "cardinal_2d":
        if rng.random() < 0.30:
            # Spatial underdetermination anti-parrot trap: A north of B, C north of B -> A vs C is `non_determinabile`!
            d = rng.choice(["nord", "sud", "est", "ovest"])
            prompt = f"spaziale a {d} b ; c {d} b |- GOAL a ? c"
            cot = f"REWRITE a {d} b ; c {d} b ; non_valido"
            return _pack("spatial_underdet", prompt, cot, "non_determinabile")
        pair = rng.choice([
            ("nord", "est", "nord_est", "sud_ovest"),
            ("nord", "ovest", "nord_ovest", "sud_est"),
            ("sud", "est", "sud_est", "nord_ovest"),
            ("sud", "ovest", "sud_ovest", "nord_est"),
        ])
        d1, d2, comp, inv_comp = pair
        if rng.random() < 0.5:
            prompt = f"spaziale a {d1} b ; b {d2} c |- GOAL a ? c"
            cot = f"APPLY {d1} + {d2} = {comp}"
            return _pack("spatial_cardinal", prompt, cot, comp)
        prompt = f"spaziale a {d1} b ; b {d2} c |- GOAL c ? a"
        cot = f"APPLY a {comp} c ; inverti = {inv_comp}"
        return _pack("spatial_cardinal", prompt, cot, inv_comp)

    if kind == "grid_nav":
        dirs = ["nord", "est", "sud", "ovest"]
        deltas = {"nord": (0, 1), "est": (1, 0), "sud": (0, -1), "ovest": (-1, 0)}
        x, y = rng.randint(-4, 4), rng.randint(-4, 4)
        d_idx = rng.randint(0, 3)
        start_x, start_y, start_dir = x, y, dirs[d_idx]
        moves: list[str] = []
        trace: list[str] = [f"pos ( {x} , {y} ) dir {start_dir}"]
        for _ in range(rng.randint(2, 4)):
            if rng.random() < 0.5:
                step = rng.randint(1, 6)
                dx, dy = deltas[dirs[d_idx]]
                x += dx * step
                y += dy * step
                moves.append(f"avanti {step}")
                trace.append(f"pos ( {x} , {y} )")
            else:
                turn = rng.choice(["destra", "sinistra"])
                d_idx = (d_idx + (1 if turn == "destra" else -1)) % 4
                moves.append(turn)
                trace.append(f"dir {dirs[d_idx]}")
        dist = abs(x - start_x) + abs(y - start_y)
        prompt = f"spaziale griglia pos ( {start_x} , {start_y} ) dir {start_dir} ; {' ; '.join(moves)}"
        ans = f"( {x} , {y} ) , {dirs[d_idx]} , {dist}"
        cot = " ; ".join(trace) + f" ; distanza {dist}"
        return _pack("spatial_grid_nav", prompt, cot, ans)

    if kind == "transform_2d":
        x, y = rng.randint(-9, 9), rng.randint(-9, 9)
        op = rng.choice(["rot90_cw", "rot90_ccw", "rot180", "ref_x", "ref_y"])
        if op == "rot90_cw":
            nx, ny = y, -x
            prompt = f"spaziale ruota ( {x} , {y} ) , 90 , orario"
            cot = f"REWRITE ( y , - x ) = ( {nx} , {ny} )"
        elif op == "rot90_ccw":
            nx, ny = -y, x
            prompt = f"spaziale ruota ( {x} , {y} ) , 90 , antiorario"
            cot = f"REWRITE ( - y , x ) = ( {nx} , {ny} )"
        elif op == "rot180":
            nx, ny = -x, -y
            prompt = f"spaziale ruota ( {x} , {y} ) , 180 , orario"
            cot = f"REWRITE ( - x , - y ) = ( {nx} , {ny} )"
        elif op == "ref_x":
            nx, ny = x, -y
            prompt = f"spaziale rifletti ( {x} , {y} ) , asse_x"
            cot = f"REWRITE ( x , - y ) = ( {nx} , {ny} )"
        else:
            nx, ny = -x, y
            prompt = f"spaziale rifletti ( {x} , {y} ) , asse_y"
            cot = f"REWRITE ( - x , y ) = ( {nx} , {ny} )"
        return _pack("spatial_transform", prompt, cot, f"( {nx} , {ny} )")

    if kind == "box_fit_3d":
        obj = [rng.randint(2, 20) for _ in range(3)]
        box = [rng.randint(3, 22) for _ in range(3)]
        so, sb = sorted(obj), sorted(box)
        fits = all(o <= b for o, b in zip(so, sb))
        ans = "entra" if fits else "non_entra"
        prompt = f"spaziale scatola ( {obj[0]} , {obj[1]} , {obj[2]} ) in ( {box[0]} , {box[1]} , {box[2]} )"
        cot = f"REWRITE ( {so[0]} , {so[1]} , {so[2]} ) <= ( {sb[0]} , {sb[1]} , {sb[2]} ) ; {ans}"
        return _pack("spatial_box_fit", prompt, cot, ans)

    # 3D topology (`sopra/sotto`, `dentro/fuori`) + underdetermination trap
    rel, inv_rel = rng.choice([("sopra", "sotto"), ("dentro", "fuori")])
    if rng.random() < 0.30:
        prompt = f"spaziale a {rel} b ; c {rel} b |- GOAL a ? c"
        return _pack("spatial_topology_underdet", prompt, f"APPLY {rel} ; non_valido", "non_determinabile")
    if rng.random() < 0.5:
        prompt = f"spaziale a {rel} b ; b {rel} c |- GOAL a ? c"
        return _pack("spatial_topology", prompt, f"APPLY transitivo {rel} ; a {rel} c", rel)
    prompt = f"spaziale a {rel} b ; b {rel} c |- GOAL c ? a"
    return _pack("spatial_topology", prompt, f"APPLY a {rel} c ; inverti = {inv_rel}", inv_rel)


# ---------------------------------------------------------------------------
# UNIFIED SAMPLER & EQUIVALENCE PAIRS FOR MATH-JEPA v12
# ---------------------------------------------------------------------------

ALL_V12_GENERATORS: tuple[tuple[str, Any], ...] = (
    ("eq_linear", _gen_eq_linear_general),
    ("eq_quad", _gen_eq_quadratic_all_cases),
    ("eq_cubic_nth", _gen_eq_cubic_nth_power),
    ("eq_frac_irrat_abs_explog", _gen_eq_frac_irrat_abs_explog),
    ("inequality", _gen_inequality_unified),
    ("roots_radicals", _gen_roots_radicals),
    ("arith_pemdas_pow", _gen_arithmetic_pemdas_powers),
    ("calculus_linalg", _gen_transcendental_calculus),
    ("proof_world_model", _gen_proof_world_model),
    ("physics_chem_count", _gen_physics_chemistry_counting),
    ("spatial_reasoning", _gen_spatial_reasoning),
)


def sample_v12_math_item(rng: random.Random, group: str | None = None, max_digits: int = 10) -> dict[str, Any]:
    if group is not None:
        gmap = dict(ALL_V12_GENERATORS)
        fn = gmap[group]
    else:
        _, fn = rng.choice(ALL_V12_GENERATORS)
    if fn is _gen_arithmetic_pemdas_powers:
        return fn(rng, max_digits=max_digits)
    return fn(rng)


def sample_v12_jepa_equiv_pair(rng: random.Random) -> tuple[str, str]:
    """Structural-equivalence pairs for Math-JEPA v12 (commutativity, alpha-renaming, algebraic rewrites!)."""
    kind = rng.choice(["comm_add", "eq_rearrange", "alpha_proof", "ineq_mirror"])
    if kind == "comm_add":
        a, b = rng.randint(2, 999), rng.randint(2, 999)
        return f"calcola {a} + {b}", f"calcola {b} + {a}"
    if kind == "eq_rearrange":
        r = rng.randint(1, 10)
        return f"risolvi x ^ 2 - {r * r} = 0", f"risolvi x ^ 2 = {r * r}"
    if kind == "alpha_proof":
        return (
            "dimostra IPOTESI x pari ; y pari |- GOAL ( x + y ) pari",
            "dimostra IPOTESI alpha pari ; beta pari |- GOAL ( alpha + beta ) pari",
        )
    a, b = rng.randint(2, 12), rng.randint(1, 20)
    return f"disequazione {a} * x > {b}", f"disequazione - {a} * x < - {b}"


def corrupt_v12_hard_negative(seq_ids: list[int], pfx_len: int, rng: random.Random) -> list[int]:
    """Create a plausible wrong-answer hard negative for the post-'|' Verifier head."""
    from neurosleep.v12.math_vocab_v12 import END, PIPE, TOK2ID_V12

    out = list(seq_ids)
    digit_ids = [TOK2ID_V12[str(d)] for d in range(10)]
    pipe_idx = next((i for i in range(len(out) - 1, pfx_len - 1, -1) if out[i] == PIPE), pfx_len)
    ans_positions = [i for i in range(pipe_idx + 1, len(out)) if out[i] != END]
    if not ans_positions:
        return out
    pos = rng.choice(ans_positions)
    if out[pos] in digit_ids:
        alt = [d for d in digit_ids if d != out[pos]]
        out[pos] = rng.choice(alt)
    elif out[pos] == TOK2ID_V12["QED"]:
        out[pos] = TOK2ID_V12["IMPROVABLE"]
    elif out[pos] == TOK2ID_V12["IMPROVABLE"]:
        out[pos] = TOK2ID_V12["QED"]
    elif out[pos] == TOK2ID_V12["<"]:
        out[pos] = TOK2ID_V12[">"]
    elif out[pos] == TOK2ID_V12[">"]:
        out[pos] = TOK2ID_V12["<"]
    else:
        out[pos] = rng.choice(digit_ids)
    return out
