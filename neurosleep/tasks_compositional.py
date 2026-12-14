"""Gradino 15: Cross-Domain Compositional Tasks (Anti-Shortcut, Zero-Leakage, 100% Causal LSB Traces).

Connects existing skills across domains so the network composes its own learned subroutines:
  1. Symbolic Algebra Manipulation: `espandi` (distribution) & `semplifica` (collect like terms)
  2. Arithmetic-Boolean SMT Logic:  `logica_smt` (sensitivity-1 Boolean trees over arithmetic predicates)
  3. Set Aggregations & Statistics: `minimo`, `massimo`, `mediana` (via `ordina`), `media` (via `somma`+`card`+`dividi`/`frazione`)
  4. Compositional Number Theory:   `mcm` (via `mcd`+`dividi`+`moltiplica`), `primo` (trial division + hard odd semiprimes),
                                    `fattorizza` (iterative prime factorization via `dividi`)

Strict OOD Boundaries (audited by unit tests in `tests/test_core.py` -> ZERO train/OOD leakage):
  - `espandi`:     train k in 2..9, a in 1..9, b in 1..30 (1-2 groups); OOD k in 10..15 / b in 31..99
  - `semplifica`:  train 3..4 terms; OOD 5..6 terms
  - `logica_smt`:  train 2..3 arithmetic atoms; OOD 4..5 atoms (100% sensitivity-1 flip tests!)
  - `minimo/massimo/mediana/media`: train 3..6 elems (2..6 for media) from 0..99; OOD 7..9 elems
  - `mcm`:         train a, b in 2..40; OOD 41..99
  - `primo`/`fattorizza`: train n in 2..149 (4..149 for fattorizza); OOD 150..350 (with hard odd semiprimes!)
"""
from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction

from neurosleep.tasks_advanced import _gcd_euclid_work, _mul_partial_work, fraction_tokens
from neurosleep.vocab import (
    AND, CARD, DIV, EMPTY, END, EQ, EXPAND_CMD, FACTOR_CMD, FALSE, FRAC_CMD, GCD_CMD, GT,
    IMPLIES, LCM_CMD, LOGIC, LPAREN, LT, MAX_CMD, MEAN_CMD, MEDIAN_CMD, MIN_CMD, MINUS, MUL, NO,
    NOT, OR, PIPE, PLUS, POW_OP, PRIME_CMD, RPAREN, SAME, SEMI, SEP, SEQ_CMD, SIMPLIFY_CMD, SLASH,
    SORT_CMD, STAR, SUB, SUM, TRUE, VAR_X, YES, decode_tokens, digits_of, encode_set, parse_digits,
    parse_set, parse_signed_digits, signed_digits_of,
)

STEP15_TASKS: tuple[str, ...] = (
    "espandi",
    "semplifica",
    "logica_smt",
    "minimo",
    "massimo",
    "mediana",
    "media",
    "mcm",
    "primo",
    "fattorizza",
    "sequenza",
)

# Strictly enforced training ceilings so OOD benchmarks have 0.0% overlap!
TRAIN_MAX_PRIME_N = 149
TRAIN_MAX_LCM_VAL = 40
TRAIN_MAX_STAT_SIZE = 6
TRAIN_MAX_SIMPLIFY_TERMS = 4
TRAIN_MAX_SMT_ATOMS = 3
TRAIN_MAX_BINOM_B = 12
TRAIN_MAX_SEQ_LEN = 4

SMALL_PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)


def _hash_split(key: str) -> str:
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") % 100
    if h < 82:
        return "train"
    if h < 91:
        return "dev"
    return "test"


def _signed_frac_tokens(num: int, den: int) -> list[int]:
    if den < 0:
        num, den = -num, -den
    g = math.gcd(abs(num), den)
    n, d = num // g, den // g
    if d == 1:
        return signed_digits_of(n)
    return ([MINUS] if n < 0 else []) + digits_of(abs(n)) + [SLASH] + digits_of(d)


def format_linear_tokens(ax: int, c: int) -> list[int]:
    """Canonical linear expression `ax*x + c` / `ax*x - |c|` / `x + c` / `c`."""
    out: list[int] = []
    if ax != 0:
        if ax == -1:
            out.extend([MINUS, VAR_X])
        elif ax == 1:
            out.append(VAR_X)
        elif ax < 0:
            out.extend([MINUS] + digits_of(-ax) + [STAR, VAR_X])
        else:
            out.extend(digits_of(ax) + [STAR, VAR_X])
        if c > 0:
            out.extend([PLUS] + digits_of(c))
        elif c < 0:
            out.extend([MINUS] + digits_of(-c))
        return out
    return signed_digits_of(c)


def format_quadratic_tokens(a2: int, a1: int, a0: int) -> list[int]:
    """Canonical quadratic/linear expression `a2*x^2 +/- a1*x +/- a0` (drops zero terms cleanly)."""
    if a2 == 0:
        return format_linear_tokens(a1, a0)
    out: list[int] = []
    if a2 == 1:
        out.extend([VAR_X, POW_OP, 2])
    elif a2 == -1:
        out.extend([MINUS, VAR_X, POW_OP, 2])
    elif a2 < 0:
        out.extend([MINUS] + digits_of(-a2) + [STAR, VAR_X, POW_OP, 2])
    else:
        out.extend(digits_of(a2) + [STAR, VAR_X, POW_OP, 2])
    if a1 != 0:
        if a1 == 1:
            out.extend([PLUS, VAR_X])
        elif a1 == -1:
            out.extend([MINUS, VAR_X])
        elif a1 > 0:
            out.extend([PLUS] + digits_of(a1) + [STAR, VAR_X])
        else:
            out.extend([MINUS] + digits_of(-a1) + [STAR, VAR_X])
    if a0 > 0:
        out.extend([PLUS] + digits_of(a0))
    elif a0 < 0:
        out.extend([MINUS] + digits_of(-a0))
    return out


def espandi_binom_prompt(a: int, op1: str, b: int, c: int, op2: str, d: int) -> list[int]:
    """Encode binomial product `( a*x +/- b ) * ( c*x +/- d )`."""
    return (
        [EXPAND_CMD, LPAREN] + _encode_linear_inner(a, op1, b) + [RPAREN, STAR, LPAREN]
        + _encode_linear_inner(c, op2, d) + [RPAREN, EQ]
    )


def espandi_binom_answer(a: int, op1: str, b: int, c: int, op2: str, d: int, mode: str = "lsb") -> list[int]:
    """100% LSB-causal FOIL expansion `(a*x +/- b)*(c*x +/- d) -> A*x^2 +/- B*x +/- C`."""
    sb = 1 if op1 == "+" else -1
    sd = 1 if op2 == "+" else -1
    A = a * c
    t1 = sd * (a * d)
    t2 = sb * (b * c)
    B = t1 + t2
    C = sb * sd * (b * d)
    final_toks = format_quadratic_tokens(A, B, C)
    if mode == "direct":
        return final_toks + [END]

    work: list[int] = []
    # 1. A = a * c
    if a > 1 and c > 1:
        work.extend([MUL] + digits_of(a) + [SEP] + digits_of(c) + [SEMI]
                    + _mul_partial_work(a, c) + [SEP] + digits_of(A))
    else:
        work.extend(digits_of(A))
    # 2. Outer a*d and inner b*c
    ad_mag, bc_mag = a * d, b * c
    if a > 1:
        work.extend([SEMI, MUL] + digits_of(a) + [SEP] + digits_of(d) + [SEMI]
                    + _mul_partial_work(a, d) + [SEP] + digits_of(ad_mag))
    else:
        work.extend([SEMI] + digits_of(ad_mag))
    if c > 1:
        work.extend([SEMI, MUL] + digits_of(b) + [SEP] + digits_of(c) + [SEMI]
                    + _mul_partial_work(b, c) + [SEP] + digits_of(bc_mag))
    else:
        work.extend([SEMI] + digits_of(bc_mag))
    # 3. B = t1 + t2 (explicit LSB signed combination)
    rev_b = ([MINUS] if B < 0 else []) + list(reversed(digits_of(abs(B))))
    if t1 >= 0 and t2 >= 0:
        work.extend([SEMI, SUM] + digits_of(t1) + [SEP] + digits_of(t2) + [SEMI] + rev_b + [SEP] + signed_digits_of(B))
    elif t1 < 0 and t2 < 0:
        work.extend([SEMI, SUM] + digits_of(-t1) + [SEP] + digits_of(-t2) + [SEMI] + rev_b + [SEP] + signed_digits_of(B))
    elif t1 >= 0 and t2 < 0:
        work.extend([SEMI, SUB] + digits_of(t1) + [SEP] + digits_of(-t2) + [SEMI] + rev_b + [SEP] + signed_digits_of(B))
    else:
        work.extend([SEMI, SUB] + digits_of(t2) + [SEP] + digits_of(-t1) + [SEMI] + rev_b + [SEP] + signed_digits_of(B))
    # 4. C = (sb * sd) * (b * d)
    bd_mag = b * d
    work.extend([SEMI, MUL] + digits_of(b) + [SEP] + digits_of(d) + [SEMI]
                + _mul_partial_work(b, d) + [SEP] + signed_digits_of(C))
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# 1. Symbolic Distribution (`espandi`) & Like-Term Collection (`semplifica`)
# ---------------------------------------------------------------------------

def _encode_linear_inner(a: int, op: str, b: int, order: str = "ax") -> list[int]:
    ax = (digits_of(a) + [STAR, VAR_X]) if a != 1 else [VAR_X]
    if order == "bx" and op == "+":
        return digits_of(b) + [PLUS] + ax
    return ax + ([PLUS] if op == "+" else [MINUS]) + digits_of(b)


def espandi_prompt(groups: list[tuple[int, int, str, int, bool, str]]) -> list[int]:
    """Encode 1 or 2 distributive groups: `k * ( a*x +/- b )` or `( a*x +/- b ) * k`.
    Each tuple is `(k, a, op, b, rhs_k, order)` where `rhs_k=True` puts `* k` on the right.
    """
    out: list[int] = [EXPAND_CMD]
    for i, (k, a, op, b, rhs_k, order) in enumerate(groups):
        if i > 0:
            out.append(PLUS)
        inner = [LPAREN] + _encode_linear_inner(a, op, b, order=order) + [RPAREN]
        if rhs_k:
            out.extend(inner + [STAR] + digits_of(k))
        else:
            out.extend(digits_of(k) + [STAR] + inner)
    out.append(EQ)
    return out


def espandi_answer(groups: list[tuple[int, int, str, int, bool, str]], mode: str = "lsb") -> list[int]:
    """100% LSB-causal expansion trace using explicit `moltiplica` per term + `somma`/`sottrai` if 2 groups."""
    tot_x = 0
    tot_c = 0
    for k, a, op, b, _, _ in groups:
        tot_x += k * a
        tot_c += (k * b) if op == "+" else -(k * b)
    final_toks = format_linear_tokens(tot_x, tot_c)
    if mode == "direct":
        return final_toks + [END]

    work: list[int] = []
    expanded_parts: list[tuple[int, int]] = []
    for gi, (k, a, op, b, _, _) in enumerate(groups):
        if gi > 0:
            work.append(SEMI)
        ka = k * a
        kb = k * b
        if a > 1:
            work.extend([MUL] + digits_of(a) + [SEP] + digits_of(k) + [SEMI]
                        + _mul_partial_work(a, k) + [SEP] + digits_of(ka) + [SEMI])
        else:
            work.extend(digits_of(ka) + [SEMI])
        work.extend([MUL] + digits_of(b) + [SEP] + digits_of(k) + [SEMI]
                    + _mul_partial_work(b, k) + [SEP] + digits_of(kb))
        sc = kb if op == "+" else -kb
        expanded_parts.append((ka, sc))
        if len(groups) > 1:
            work.extend([SEMI] + format_linear_tokens(ka, sc))

    if len(expanded_parts) > 1:
        # Combine x-coeffs and constants explicitly via LSB
        x1, c1 = expanded_parts[0]
        x2, c2 = expanded_parts[1]
        work.extend([SEMI, SUM] + digits_of(x1) + [SEP] + digits_of(x2) + [SEMI]
                    + list(reversed(digits_of(tot_x))) + [SEP] + digits_of(tot_x))
        mag_c = abs(tot_c)
        rev_c = ([MINUS] if tot_c < 0 else []) + list(reversed(digits_of(mag_c)))
        if c1 >= 0 and c2 >= 0:
            work.extend([SEMI, SUM] + digits_of(c1) + [SEP] + digits_of(c2) + [SEMI] + rev_c + [SEP] + signed_digits_of(tot_c))
        elif c1 < 0 and c2 < 0:
            work.extend([SEMI, SUM] + digits_of(-c1) + [SEP] + digits_of(-c2) + [SEMI] + rev_c + [SEP] + signed_digits_of(tot_c))
        elif c1 >= 0 and c2 < 0:
            work.extend([SEMI, SUB] + digits_of(c1) + [SEP] + digits_of(-c2) + [SEMI] + rev_c + [SEP] + signed_digits_of(tot_c))
        else:
            work.extend([SEMI, SUB] + digits_of(c2) + [SEP] + digits_of(-c1) + [SEMI] + rev_c + [SEP] + signed_digits_of(tot_c))

    return work + [PIPE] + final_toks + [END]


def semplifica_prompt(terms: list[tuple[int, bool]]) -> list[int]:
    """Encode arbitrary sequence of signed linear terms `[(coeff, is_x), ...]` (first term positive)."""
    out: list[int] = [SIMPLIFY_CMD]
    for i, (val, is_x) in enumerate(terms):
        if i > 0:
            out.append(PLUS if val >= 0 else MINUS)
        elif val < 0:
            out.append(MINUS)
        mag = abs(val)
        if is_x:
            out.extend((digits_of(mag) + [STAR, VAR_X]) if mag != 1 else [VAR_X])
        else:
            out.extend(digits_of(mag))
    out.append(EQ)
    return out


def semplifica_answer(terms: list[tuple[int, bool]], mode: str = "lsb") -> list[int]:
    """Step-by-step collection of x-terms and constant terms with explicit LSB accumulation."""
    xs = [v for v, is_x in terms if is_x]
    cs = [v for v, is_x in terms if not is_x]
    tot_x = sum(xs)
    tot_c = sum(cs)
    final_toks = format_linear_tokens(tot_x, tot_c)
    if mode == "direct":
        return final_toks + [END]

    def _acc_trace(vals: list[int], tag_x: bool) -> list[int]:
        if not vals:
            return []
        acc = vals[0]
        tr: list[int] = signed_digits_of(acc)
        for v in vals[1:]:
            op_t = PLUS if v >= 0 else MINUS
            nxt = acc + v
            mag = abs(nxt)
            rev = ([MINUS] if nxt < 0 else []) + list(reversed(digits_of(mag)))
            tr.extend([op_t] + digits_of(abs(v)) + [SEP] + rev + [SEP] + signed_digits_of(nxt))
            acc = nxt
        if tag_x:
            tr.append(VAR_X)
        return tr

    work: list[int] = []
    tx = _acc_trace(xs, tag_x=True)
    tc = _acc_trace(cs, tag_x=False)
    if tx:
        work.extend(tx)
    if tc:
        if work:
            work.append(SEMI)
        work.extend(tc)
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# 2. Arithmetic-Boolean SMT Logic (`logica_smt`) — Anti-Shortcut Sensitivity-1
# ---------------------------------------------------------------------------

def _eval_smt_atom(atom: tuple[int, str, int, str, int]) -> tuple[int, bool]:
    """Evaluate `(a, op, b, rel, rhs)` -> `(lhs_val, truth)`."""
    a, op, b, rel, rhs = atom
    val = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
    if rel == "<":
        return val, (val < rhs)
    if rel == ">":
        return val, (val > rhs)
    return val, (val == rhs)


def _encode_smt_atom(atom: tuple[int, str, int, str, int]) -> list[int]:
    a, op, b, rel, rhs = atom
    op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
    rel_id = {"<": LT, ">": GT, "~": SAME}[rel]
    return [LPAREN] + digits_of(a) + [op_id] + digits_of(b) + [rel_id] + digits_of(rhs) + [RPAREN]


def _make_smt_atom(rng: random.Random, want_true: bool, max_val: int = 20) -> tuple[int, str, int, str, int]:
    """Generate a non-trivial near-miss arithmetic predicate with EXACT desired truth value."""
    op = rng.choice(("+", "-", "*"))
    if op == "*":
        a = rng.randint(2, min(12, max_val))
        b = rng.randint(2, min(12, max_val))
        val = a * b
    elif op == "+":
        a = rng.randint(2, max_val)
        b = rng.randint(2, max_val)
        val = a + b
    else:
        a = rng.randint(5, max_val + 10)
        b = rng.randint(1, a - 1)
        val = a - b

    rel = rng.choice(("<", ">", "~"))
    delta = rng.randint(1, 5)
    if rel == "~":
        rhs = val if want_true else max(0, val + rng.choice((-delta, delta)))
        if not want_true and rhs == val:
            rhs = val + 1
    elif rel == ">":
        rhs = max(0, val - delta) if want_true else (val + rng.randint(0, delta))
        if want_true and not (val > rhs):
            rel, rhs = "<", val + delta
    else:  # "<"
        rhs = (val + delta) if want_true else max(0, val - rng.randint(0, delta))
        if not want_true and (val < rhs):
            rhs = val
    return (a, op, b, rel, rhs)


def make_smt_tree(rng: random.Random, n_atoms: int, sensitive: bool = True, max_val: int = 20):
    """Build a Boolean tree over `n_atoms` arithmetic predicates.
    When `sensitive=True`, EVERY SINGLE LEAF is critical (flipping ANY atom flips the root verdict -> anti-parrot!).
    """
    if n_atoms == 1:
        want = rng.random() < 0.5
        atom = _make_smt_atom(rng, want, max_val=max_val)
        if rng.random() < 0.30:
            return ("not", atom)
        return atom

    def _build_sens(k: int, target: bool):
        if k == 1:
            if rng.random() < 0.25:
                return ("not", _make_smt_atom(rng, not target, max_val=max_val))
            return _make_smt_atom(rng, target, max_val=max_val)
        lk = rng.randint(1, k - 1)
        rk = k - lk
        if target:
            op = rng.choice(("e", "o", "implica"))
            if op == "e":
                return ("e", _build_sens(lk, True), _build_sens(rk, True))
            if op == "o":
                # Exactly ONE side True -> flipping the True side flips root! (Wait: both sides critical only for AND-True / OR-False / IMP-False)
                # To make ALL leaves sensitivity-1 when target=True, wrap a sensitivity-1 False tree in NOT!
                if rng.random() < 0.5:
                    return ("not", _build_sens(k, False))
                return ("e", _build_sens(lk, True), _build_sens(rk, True))
            return ("not", _build_sens(k, False))
        # target == False: OR(F, F) or IMP(T, F) -> EVERY leaf is 100% critical!
        op = rng.choice(("o", "implica"))
        if op == "o":
            return ("o", _build_sens(lk, False), _build_sens(rk, False))
        return ("implica", _build_sens(lk, True), _build_sens(rk, False))

    if sensitive:
        return _build_sens(n_atoms, rng.random() < 0.5)
    lk = rng.randint(1, n_atoms - 1)
    op = rng.choice(("e", "o", "implica"))
    return (op, make_smt_tree(rng, lk, False, max_val), make_smt_tree(rng, n_atoms - lk, False, max_val))


def _smt_tree_to_tokens(node, is_root: bool = True) -> list[int]:
    if len(node) == 5:
        return _encode_smt_atom(node)
    if node[0] == "not":
        inner = [NOT] + _smt_tree_to_tokens(node[1], False)
        return inner if is_root else ([LPAREN] + inner + [RPAREN])
    op, left, right = node
    op_id = {"e": AND, "o": OR, "implica": IMPLIES}[op]
    inner = _smt_tree_to_tokens(left, False) + [op_id] + _smt_tree_to_tokens(right, False)
    return inner if is_root else ([LPAREN] + inner + [RPAREN])


def _smt_collect_atoms(node, acc: list) -> None:
    if len(node) == 5:
        acc.append(node)
    elif node[0] == "not":
        _smt_collect_atoms(node[1], acc)
    else:
        _smt_collect_atoms(node[1], acc)
        _smt_collect_atoms(node[2], acc)


def _smt_to_bool_tokens(node, is_root: bool = True) -> list[int]:
    if len(node) == 5:
        _, tv = _eval_smt_atom(node)
        return [TRUE if tv else FALSE]
    if node[0] == "not":
        inner = [NOT] + _smt_to_bool_tokens(node[1], False)
        return inner if is_root else ([LPAREN] + inner + [RPAREN])
    op, left, right = node
    op_id = {"e": AND, "o": OR, "implica": IMPLIES}[op]
    inner = _smt_to_bool_tokens(left, False) + [op_id] + _smt_to_bool_tokens(right, False)
    return inner if is_root else ([LPAREN] + inner + [RPAREN])


def eval_smt_tree(node) -> bool:
    if len(node) == 5:
        return _eval_smt_atom(node)[1]
    if node[0] == "not":
        return not eval_smt_tree(node[1])
    op, left, right = node
    lv, rv = eval_smt_tree(left), eval_smt_tree(right)
    if op == "e":
        return lv and rv
    if op == "o":
        return lv or rv
    return (not lv) or rv


def _reduce_bool_step(toks: list[int]) -> list[int]:
    """One parallel O(N) Boolean reduction pass (mirrors Step 7 `logic_answer`)."""
    out: list[int] = []
    i, n = 0, len(toks)
    while i < n:
        if i + 2 < n and toks[i] == LPAREN and toks[i + 1] in (TRUE, FALSE) and toks[i + 2] == RPAREN:
            out.append(toks[i + 1])
            i += 3
        elif i + 1 < n and toks[i] == NOT and toks[i + 1] in (TRUE, FALSE):
            out.append(FALSE if toks[i + 1] == TRUE else TRUE)
            i += 2
        elif (i + 2 < n and toks[i] in (TRUE, FALSE) and toks[i + 1] in (AND, OR, IMPLIES)
              and toks[i + 2] in (TRUE, FALSE)):
            a, op, b = (toks[i] == TRUE), toks[i + 1], (toks[i + 2] == TRUE)
            res = (a and b) if op == AND else ((a or b) if op == OR else ((not a) or b))
            out.append(TRUE if res else FALSE)
            i += 3
        else:
            out.append(toks[i])
            i += 1
    return out


def logica_smt_prompt(tree) -> list[int]:
    return [LOGIC] + _smt_tree_to_tokens(tree, True) + [EQ]


def logica_smt_answer(tree, mode: str = "lsb") -> list[int]:
    """Cross-domain SMT trace: evaluates each arithmetic atom via LSB + `<`/`~`/`>`, then runs Boolean O(N) reduction!"""
    verdict = TRUE if eval_smt_tree(tree) else FALSE
    if mode == "direct":
        return [verdict, END]
    atoms: list[tuple[int, str, int, str, int]] = []
    _smt_collect_atoms(tree, atoms)
    work: list[int] = []
    for i, atom in enumerate(atoms):
        if i > 0:
            work.append(SEMI)
        a, op, b, rel, rhs = atom
        val, tv = _eval_smt_atom(atom)
        op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
        rel_id = {"<": LT, ">": GT, "~": SAME}[rel]
        d_val = digits_of(val)
        work.extend(digits_of(a) + [op_id] + digits_of(b) + [SEP]
                    + list(reversed(d_val)) + [SEP] + d_val + [rel_id] + digits_of(rhs)
                    + [SEP, TRUE if tv else FALSE])
    cur = _smt_to_bool_tokens(tree, True)
    work.extend([SEMI] + cur)
    for _ in range(12):
        if len(cur) == 1 and cur[0] in (TRUE, FALSE):
            break
        nxt = _reduce_bool_step(cur)
        if nxt == cur:
            break
        cur = nxt
        if len(cur) > 1:
            work.extend([SEMI] + cur)
    return work + [PIPE, verdict, END]


# ---------------------------------------------------------------------------
# 3. Set Aggregations & Statistics (`minimo`, `massimo`, `mediana`, `media`)
# ---------------------------------------------------------------------------

def minimo_prompt(elems: list[int]) -> list[int]:
    return [MIN_CMD] + encode_set(elems) + [EQ]


def minimo_answer(elems: list[int], mode: str = "lsb") -> list[int]:
    m = min(elems)
    if mode == "direct":
        return digits_of(m) + [END]
    # Clean explicit scan: `e rel prev , new_best`
    cur = elems[0]
    work: list[int] = digits_of(cur)
    for e in elems[1:]:
        rel = LT if e < cur else (SAME if e == cur else GT)
        nxt = e if e < cur else cur
        work.extend([SEMI] + digits_of(e) + [rel] + digits_of(cur) + [SEP] + digits_of(nxt))
        cur = nxt
    return work + [PIPE] + digits_of(m) + [END]


def massimo_prompt(elems: list[int]) -> list[int]:
    return [MAX_CMD] + encode_set(elems) + [EQ]


def massimo_answer(elems: list[int], mode: str = "lsb") -> list[int]:
    m = max(elems)
    if mode == "direct":
        return digits_of(m) + [END]
    cur = elems[0]
    work: list[int] = digits_of(cur)
    for e in elems[1:]:
        rel = GT if e > cur else (SAME if e == cur else LT)
        nxt = e if e > cur else cur
        work.extend([SEMI] + digits_of(e) + [rel] + digits_of(cur) + [SEP] + digits_of(nxt))
        cur = nxt
    return work + [PIPE] + digits_of(m) + [END]


def mediana_prompt(elems: list[int]) -> list[int]:
    return [MEDIAN_CMD] + encode_set(elems) + [EQ]


def mediana_answer(elems: list[int], mode: str = "lsb") -> list[int]:
    """Compositional median: explicitly invokes `ordina` selection sort, then extracts middle (or mean of 2 middles)."""
    s_el = sorted(elems)
    n = len(s_el)
    if n % 2 == 1:
        final_toks = digits_of(s_el[n // 2])
    else:
        final_toks = _signed_frac_tokens(s_el[n // 2 - 1] + s_el[n // 2], 2)
    if mode == "direct":
        return final_toks + [END]

    # Step 1: explicit `ordina` min-extraction pass -> sorted list `{ ... }`
    rem = list(elems)
    work: list[int] = [SORT_CMD]
    step_i = 0
    while rem:
        mn = min(rem)
        rem.remove(mn)
        if step_i > 0:
            work.append(SEMI)
        work.extend(digits_of(mn))
        if rem:
            work.extend([SEP] + encode_set(rem))
        step_i += 1
    work.extend([SEMI] + encode_set(s_el) + [SEMI] + digits_of(n))

    if n % 2 == 1:
        work.extend([SEMI] + digits_of(s_el[n // 2]))
    else:
        a, b = s_el[n // 2 - 1], s_el[n // 2]
        tot = a + b
        q, r = divmod(tot, 2)
        work.extend([SEMI, SUM] + digits_of(a) + [SEP] + digits_of(b) + [SEMI]
                    + list(reversed(digits_of(tot))) + [SEP] + digits_of(tot) + [SEMI]
                    + [DIV] + digits_of(tot) + [SEP, 2, SEMI] + digits_of(q) + [SEP] + digits_of(r))
        if r != 0:
            work.extend([SEMI, FRAC_CMD] + digits_of(tot) + [SLASH, 2])
    return work + [PIPE] + final_toks + [END]


def media_prompt(elems: list[int]) -> list[int]:
    return [MEAN_CMD] + encode_set(elems) + [EQ]


def media_answer(elems: list[int], mode: str = "lsb") -> list[int]:
    """Compositional mean: cumulative LSB `somma` + `cardinalita` + `dividi` -> `frazione` if remainder != 0."""
    tot = sum(elems)
    n = len(elems)
    final_toks = _signed_frac_tokens(tot, n)
    if mode == "direct":
        return final_toks + [END]

    acc = elems[0]
    work: list[int] = digits_of(acc)
    for e in elems[1:]:
        nxt = acc + e
        work.extend([SEMI, SUM] + digits_of(acc) + [SEP] + digits_of(e) + [SEMI]
                    + list(reversed(digits_of(nxt))) + [SEP] + digits_of(nxt))
        acc = nxt
    q, r = divmod(tot, n)
    work.extend([SEMI, CARD] + digits_of(n) + [SEMI, DIV] + digits_of(tot) + [SEP] + digits_of(n)
                + [SEMI] + digits_of(q) + [SEP] + digits_of(r))
    if r != 0:
        g = math.gcd(tot, n)
        work.extend([SEMI, FRAC_CMD] + digits_of(tot) + [SLASH] + digits_of(n) + [SEMI]
                    + [GCD_CMD] + digits_of(tot) + [SEP] + digits_of(n) + [SEMI]
                    + _gcd_euclid_work(tot, n) + [SEMI] + digits_of(g))
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# 4. Compositional Number Theory (`mcm`, `primo`, `fattorizza`)
# ---------------------------------------------------------------------------

def mcm_prompt(a: int, b: int) -> list[int]:
    return [LCM_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ]


def mcm_answer(a: int, b: int, mode: str = "lsb") -> list[int]:
    """Compositional LCM: `mcd(a, b) -> g ; dividi(a, g) -> q ; moltiplica(q, b) -> lcm` (zero mental mul/gcd!)."""
    g = math.gcd(a, b)
    q = a // g
    res = q * b
    if mode == "direct":
        return digits_of(res) + [END]
    work = ([GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [SEMI]
            + _gcd_euclid_work(a, b) + [SEMI] + digits_of(g) + [SEMI]
            + [DIV] + digits_of(a) + [SEP] + digits_of(g) + [SEMI] + digits_of(q) + [SEMI]
            + [MUL] + digits_of(q) + [SEP] + digits_of(b) + [SEMI]
            + _mul_partial_work(q, b) + [SEP] + digits_of(res))
    return work + [PIPE] + digits_of(res) + [END]


def is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def prime_factors(n: int) -> list[int]:
    out: list[int] = []
    cur = n
    d = 2
    while d * d <= cur:
        while cur % d == 0:
            out.append(d)
            cur //= d
        d = 3 if d == 2 else d + 2
    if cur > 1:
        out.append(cur)
    return out


def primo_prompt(n: int) -> list[int]:
    return [PRIME_CMD] + digits_of(n) + [EQ]


def primo_answer(n: int, mode: str = "lsb") -> list[int]:
    """Explicit trial-division primality trace over prime divisors d <= isqrt(n) using `dividi`!"""
    verdict = YES if is_prime_int(n) else NO
    if mode == "direct":
        return [verdict, END]
    if n < 2:
        return [EMPTY, PIPE, NO, END]
    work: list[int] = []
    lim = math.isqrt(n)
    step_i = 0
    for d in SMALL_PRIMES:
        if d > lim:
            break
        q, r = divmod(n, d)
        if step_i > 0:
            work.append(SEMI)
        work.extend([DIV] + digits_of(n) + [SEP] + digits_of(d) + [SEMI] + digits_of(q) + [SEP] + digits_of(r))
        step_i += 1
        if r == 0:
            return work + [PIPE, NO, END]
    if not work:
        work = [EMPTY]
    return work + [PIPE, YES, END]


def fattorizza_prompt(n: int) -> list[int]:
    return [FACTOR_CMD] + digits_of(n) + [EQ]


def _encode_factor_list(fs: list[int]) -> list[int]:
    out: list[int] = []
    for i, f in enumerate(fs):
        if i > 0:
            out.append(STAR)
        out.extend(digits_of(f))
    return out


def fattorizza_answer(n: int, mode: str = "lsb") -> list[int]:
    """Explicit iterative prime factorization trace via `dividi cur , d ; q , r`."""
    fs = prime_factors(n)
    final_toks = _encode_factor_list(fs)
    if mode == "direct":
        return final_toks + [END]
    cur = n
    work: list[int] = []
    step_i = 0
    for d in SMALL_PRIMES:
        if d * d > cur:
            break
        while cur % d == 0:
            q = cur // d
            if step_i > 0:
                work.append(SEMI)
            work.extend([DIV] + digits_of(cur) + [SEP] + digits_of(d) + [SEMI] + digits_of(q) + [SEP, 0])
            cur = q
            step_i += 1
            if cur == 1:
                break
        if cur == 1:
            break
    if not work:
        work = digits_of(n)
    elif cur > 1:
        work.extend([SEMI] + digits_of(cur))
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Unified Anti-Shortcut Sampler & Exact Post-Hoc Verifier for Step 15
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 5. Inductive Pattern Discovery (`sequenza`) — Arithmetic, Quadratic, Geometric, Fibonacci
# ---------------------------------------------------------------------------

def detect_sequence_next(seq: list[int]) -> tuple[str, int]:
    """Deterministic, unambiguous inductive rule detector across 4 mathematical sequence families."""
    if len(seq) < 3:
        raise ValueError(f"Sequenza troppo corta: {seq}")
    d = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    if len(set(d)) == 1:
        return "arith", seq[-1] + d[-1]
    dd = [d[i + 1] - d[i] for i in range(len(d) - 1)]
    if len(dd) >= 2 and len(set(dd)) == 1:
        return "quad", seq[-1] + d[-1] + dd[-1]
    if all(x > 0 for x in seq) and seq[1] % seq[0] == 0:
        r = seq[1] // seq[0]
        if r >= 2 and all(seq[i + 1] == seq[i] * r for i in range(len(seq) - 1)):
            return "geom", seq[-1] * r
    if len(seq) >= 4 and all(seq[i] == seq[i - 1] + seq[i - 2] for i in range(2, len(seq))):
        return "fib", seq[-1] + seq[-2]
    raise ValueError(f"Regola non riconosciuta per sequenza: {seq}")


def sequenza_prompt(seq: list[int]) -> list[int]:
    out: list[int] = [SEQ_CMD]
    for i, v in enumerate(seq):
        if i > 0:
            out.append(SEP)
        out.extend(signed_digits_of(v))
    out.append(EQ)
    return out


def _append_signed_diff_step(work: list[int], u: int, v: int) -> None:
    d = u - v
    rev_d = ([MINUS] if d < 0 else []) + list(reversed(digits_of(abs(d))))
    work.extend([SUB] + signed_digits_of(u) + [SEP] + signed_digits_of(v)
                + [SEMI] + rev_d + [SEP] + signed_digits_of(d))


def _append_signed_add_step(work: list[int], u: int, v: int) -> None:
    s = u + v
    rev_s = ([MINUS] if s < 0 else []) + list(reversed(digits_of(abs(s))))
    if v >= 0:
        work.extend([SUM] + signed_digits_of(u) + [SEP] + digits_of(v)
                    + [SEMI] + rev_s + [SEP] + signed_digits_of(s))
    else:
        work.extend([SUB] + signed_digits_of(u) + [SEP] + digits_of(-v)
                    + [SEMI] + rev_s + [SEP] + signed_digits_of(s))


def sequenza_answer(seq: list[int], mode: str = "lsb") -> list[int]:
    """100% causal inductive discovery trace:
    1st diffs -> (if constant: apply!) -> 2nd diffs -> (if constant: apply!) -> ratios (geom) / additive sum (fib).
    """
    kind, nxt = detect_sequence_next(seq)
    final_toks = signed_digits_of(nxt)
    if mode == "direct":
        return final_toks + [END]

    work: list[int] = []
    d = [seq[i + 1] - seq[i] for i in range(len(seq) - 1)]
    for i in range(len(seq) - 1):
        if work:
            work.append(SEMI)
        _append_signed_diff_step(work, seq[i + 1], seq[i])

    if kind == "arith":
        work.append(SEMI)
        _append_signed_add_step(work, seq[-1], d[-1])
        return work + [PIPE] + final_toks + [END]

    # Not 1st-order arithmetic -> compute 2nd differences
    dd = [d[i + 1] - d[i] for i in range(len(d) - 1)]
    for i in range(len(d) - 1):
        work.append(SEMI)
        _append_signed_diff_step(work, d[i + 1], d[i])

    if kind == "quad":
        d_next = d[-1] + dd[-1]
        work.append(SEMI)
        _append_signed_add_step(work, d[-1], dd[-1])
        work.append(SEMI)
        _append_signed_add_step(work, seq[-1], d_next)
        return work + [PIPE] + final_toks + [END]

    if kind == "geom":
        r = seq[1] // seq[0]
        for i in range(len(seq) - 1):
            work.extend([SEMI, DIV] + digits_of(seq[i + 1]) + [SEP] + digits_of(seq[i])
                        + [SEMI] + digits_of(r) + [SEP, 0])
        work.extend([SEMI, MUL] + digits_of(seq[-1]) + [SEP] + digits_of(r) + [SEMI]
                    + _mul_partial_work(seq[-1], r) + [SEP] + digits_of(nxt))
        return work + [PIPE] + final_toks + [END]

    # Fibonacci-like additive recurrence: confirm a[i-2] + a[i-1] = a[i], then extrapolate!
    for i in range(2, len(seq)):
        work.append(SEMI)
        _append_signed_add_step(work, seq[i - 2], seq[i - 1])
    work.append(SEMI)
    _append_signed_add_step(work, seq[-2], seq[-1])
    return work + [PIPE] + final_toks + [END]


def make_sequence_instance(rng: random.Random, family: str, length: int = 4, ood: bool = False) -> list[int]:
    """Generate an unambiguous sequence of `length` terms for `family` in ('arith','quad','geom','fib')."""
    for _ in range(128):
        if family == "arith":
            if ood:
                a0 = rng.randint(45, 180)
                d = rng.choice((-1, 1)) * rng.randint(16, 32)
            else:
                a0 = rng.randint(1, 40)
                d = rng.choice((-1, 1)) * rng.randint(1, 15)
                if d < 0:
                    a0 = max(a0, abs(d) * length + rng.randint(0, 15))
            seq = [a0 + i * d for i in range(length)]
        elif family == "quad":
            if ood:
                c2 = rng.randint(4, 6)
                c1 = rng.randint(-3, 5)
                c0 = rng.randint(10, 60)
            else:
                c2 = rng.randint(1, 3)
                c1 = rng.randint(-2, 4)
                c0 = rng.randint(0, 15)
            seq = [c2 * i * i + c1 * i + c0 for i in range(1, length + 1)]
        elif family == "geom":
            if ood:
                r = rng.choice((2, 3, 4))
                a0 = rng.randint(2, 6) if r <= 3 else rng.randint(1, 3)
            else:
                r = rng.choice((2, 3))
                a0 = rng.randint(1, 7)
            seq = [a0 * (r ** i) for i in range(length)]
        elif family == "fib":
            if ood:
                a0, a1 = rng.randint(16, 55), rng.randint(16, 55)
            else:
                a0, a1 = rng.randint(1, 15), rng.randint(1, 15)
            if 3 * a0 == 2 * a1:
                continue  # Prevent 4-term quadratic/Fibonacci ambiguity!
            seq = [a0, a1]
            for _ in range(length - 2):
                seq.append(seq[-1] + seq[-2])
        else:
            raise ValueError(f"Unknown sequence family: {family}")
        try:
            k_det, _ = detect_sequence_next(seq)
            if k_det == family:
                return seq
        except ValueError:
            continue
    raise RuntimeError(f"Could not sample unambiguous sequence for {family}, len={length}, ood={ood}")


_TRAIN_PRIMES = tuple(n for n in range(2, TRAIN_MAX_PRIME_N + 1) if is_prime_int(n))
_TRAIN_ODD_COMPOSITES = tuple(n for n in range(9, TRAIN_MAX_PRIME_N + 1, 2) if not is_prime_int(n))
_TRAIN_EVEN_COMPOSITES = tuple(n for n in range(4, TRAIN_MAX_PRIME_N + 1, 2))


def make_compositional_example(task: str, rng: random.Random, mode: str = "lsb",
                               split: str | None = "train") -> tuple[list[int], list[int]]:
    if task == "espandi":
        for _ in range(512):
            if rng.random() < 0.35:
                # Binomial product (a*x +/- b)*(c*x +/- d) -> quadratic A*x^2 +/- B*x +/- C!
                # Strictly bounded b, d <= TRAIN_MAX_BINOM_B (12) so OOD (13..25) has 0.0% leakage!
                a = rng.choice((1, 1, 2, 3, 4))
                c = rng.choice((1, 1, 2, 3, 4))
                op1 = rng.choice(("+", "-"))
                op2 = rng.choice(("+", "-"))
                b = rng.randint(1, TRAIN_MAX_BINOM_B)
                d = rng.randint(1, TRAIN_MAX_BINOM_B)
                key = f"exp2:{a}:{op1}:{b}:{c}:{op2}:{d}"
                if split is None or _hash_split(key) == split:
                    return espandi_binom_prompt(a, op1, b, c, op2, d), espandi_binom_answer(a, op1, b, c, op2, d, mode=mode)
                continue
            n_grp = 2 if rng.random() < 0.30 else 1
            groups = []
            for _ in range(n_grp):
                k = rng.randint(2, 9)
                a = rng.randint(1, 9)
                op = rng.choice(("+", "-"))
                b = rng.randint(1, 30)
                rhs_k = (n_grp == 1 and rng.random() < 0.30)
                order = "bx" if (op == "+" and rng.random() < 0.25) else "ax"
                groups.append((k, a, op, b, rhs_k, order))
            key = "exp:" + str([(g[0], g[1], g[2], g[3]) for g in groups])
            if split is None or _hash_split(key) == split:
                return espandi_prompt(groups), espandi_answer(groups, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} espandi")

    if task == "semplifica":
        for _ in range(512):
            n_terms = rng.choice((3, 4))
            n_x = rng.randint(1, n_terms - 1)
            n_c = n_terms - n_x
            xs: list[int] = [rng.randint(1, 9)]
            for _ in range(n_x - 1):
                if rng.random() < 0.35 and sum(xs) > 2:
                    xs.append(-rng.randint(1, sum(xs) - 1))
                else:
                    xs.append(rng.randint(1, 9))
            cs: list[int] = []
            for _ in range(n_c):
                v = rng.randint(1, 25)
                cs.append(-v if rng.random() < 0.40 else v)
            terms = [(v, True) for v in xs] + [(v, False) for v in cs]
            rng.shuffle(terms)
            # Ensure first term is positive for clean natural surface syntax
            pos_idx = next((i for i, (v, _) in enumerate(terms) if v > 0), -1)
            if pos_idx == -1:
                continue
            if pos_idx != 0:
                terms[0], terms[pos_idx] = terms[pos_idx], terms[0]
            key = "simp:" + str(sorted(terms))
            if split is None or _hash_split(key) == split:
                return semplifica_prompt(terms), semplifica_answer(terms, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} semplifica")

    if task == "logica_smt":
        for _ in range(512):
            n_atoms = rng.choice((2, 2, 3))
            sens = rng.random() < 0.55
            tree = make_smt_tree(rng, n_atoms, sensitive=sens, max_val=20)
            toks = _smt_tree_to_tokens(tree, True)
            key = "smt:" + ",".join(map(str, toks))
            if split is None or _hash_split(key) == split:
                return logica_smt_prompt(tree), logica_smt_answer(tree, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} logica_smt")

    if task in ("minimo", "massimo", "mediana", "media"):
        for _ in range(512):
            lo_sz = 2 if task == "media" else 3
            sz = rng.randint(lo_sz, TRAIN_MAX_STAT_SIZE)
            elems = rng.sample(range(0, 100), sz)
            if task == "media" and rng.random() < 0.50:
                # Guarantee ~50% exact-integer means alongside ~50% reduced fractional means!
                rem = sum(elems) % sz
                if rem != 0:
                    adj = elems[-1] + (sz - rem)
                    if adj < 100 and adj not in elems:
                        elems[-1] = adj
            rng.shuffle(elems)
            key = f"stat:{task}:" + ",".join(map(str, sorted(elems)))
            if split is None or _hash_split(key) == split:
                if task == "minimo":
                    return minimo_prompt(elems), minimo_answer(elems, mode=mode)
                if task == "massimo":
                    return massimo_prompt(elems), massimo_answer(elems, mode=mode)
                if task == "mediana":
                    return mediana_prompt(elems), mediana_answer(elems, mode=mode)
                return media_prompt(elems), media_answer(elems, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} {task}")

    if task == "mcm":
        for _ in range(512):
            if rng.random() < 0.50:
                g = rng.randint(2, 8)
                u = rng.randint(1, TRAIN_MAX_LCM_VAL // g)
                v = rng.randint(1, TRAIN_MAX_LCM_VAL // g)
                a, b = g * u, g * v
            else:
                a = rng.randint(2, TRAIN_MAX_LCM_VAL)
                b = rng.randint(2, TRAIN_MAX_LCM_VAL)
            if a < 2 or b < 2 or a > TRAIN_MAX_LCM_VAL or b > TRAIN_MAX_LCM_VAL:
                continue
            key = f"lcm:{min(a, b)}:{max(a, b)}"
            if split is None or _hash_split(key) == split:
                return mcm_prompt(a, b), mcm_answer(a, b, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} mcm")

    if task == "primo":
        for _ in range(512):
            r = rng.random()
            if r < 0.50:
                n = rng.choice(_TRAIN_PRIMES)
            elif r < 0.85:
                # 35% HARD ODD COMPOSITES / SEMIPRIMES (49, 77, 91, 119, 121, 143...) -> impossible to cheat via parity!
                n = rng.choice(_TRAIN_ODD_COMPOSITES)
            else:
                n = rng.choice(_TRAIN_EVEN_COMPOSITES)
            key = f"prime:{n}"
            if split is None or _hash_split(key) == split:
                return primo_prompt(n), primo_answer(n, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} primo")

    if task == "fattorizza":
        for _ in range(512):
            r = rng.random()
            if r < 0.15:
                n = rng.choice(_TRAIN_PRIMES)
                if n < 4:
                    continue
            elif r < 0.55:
                n = rng.choice(_TRAIN_ODD_COMPOSITES)
            else:
                n = rng.randint(4, TRAIN_MAX_PRIME_N)
            key = f"fact:{n}"
            if split is None or _hash_split(key) == split:
                return fattorizza_prompt(n), fattorizza_answer(n, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} fattorizza")

    if task == "sequenza":
        for _ in range(512):
            fam = rng.choice(("arith", "quad", "geom", "fib"))
            seq = make_sequence_instance(rng, fam, length=TRAIN_MAX_SEQ_LEN, ood=False)
            key = f"seq:{fam}:" + ",".join(map(str, seq))
            if split is None or _hash_split(key) == split:
                return sequenza_prompt(seq), sequenza_answer(seq, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} sequenza")

    raise ValueError(f"Unknown compositional task: {task}")


def _eval_poly_str(expr: str) -> tuple[int, int, int]:
    """Exact post-hoc polynomial evaluator for linear or quadratic expressions over `x` -> `(a2, a1, a0)`."""
    import re
    s = re.sub(r"(\d)\s*x\b", r"\1 * x", expr)
    s = re.sub(r"(\d)\s*\(", r"\1 * (", s)
    s = re.sub(r"\)\s*\(", r") * (", s)
    s = s.replace("^", "**")
    allowed = set("0123456789+-*()x ")
    if not set(s).issubset(allowed):
        raise ValueError(f"Espressione algebrica non valida: {expr!r}")
    p0 = int(eval(s, {"__builtins__": None}, {"x": 0}))
    p1 = int(eval(s, {"__builtins__": None}, {"x": 1}))
    pm1 = int(eval(s, {"__builtins__": None}, {"x": -1}))
    p2 = int(eval(s, {"__builtins__": None}, {"x": 2}))
    a2 = (p1 + pm1 - 2 * p0) // 2
    a1 = (p1 - pm1) // 2
    a0 = p0
    if a2 * 4 + a1 * 2 + a0 != p2:
        raise ValueError(f"Espressione di grado > 2 non supportata: {expr!r}")
    return a2, a1, a0


def _eval_linear_poly_str(expr: str) -> tuple[int, int]:
    """Exact post-hoc polynomial evaluator for linear expressions over `x` (including parentheses)."""
    a2, a1, a0 = _eval_poly_str(expr)
    if a2 != 0:
        raise ValueError(f"Attesa espressione lineare, trovato grado 2: {expr!r}")
    return a1, a0


def verify_smt_logic_tokens(expr_toks: list[int]) -> str:
    """Exact post-hoc evaluator for SMT logic expressions containing arithmetic relations `<`, `>`, `~`."""
    # Replace every parenthesized arithmetic comparison `( ... <|>|~ ... )` with TRUE/FALSE, then evaluate Boolean expr!
    def _eval_arith_slice(ts: list[int]) -> int:
        s = decode_tokens(ts + [END], show_work=False)
        return int(eval(s, {"__builtins__": None}, {}))

    reduced: list[int] = []
    i, n = 0, len(expr_toks)
    while i < n:
        if expr_toks[i] == LPAREN:
            # Find matching RPAREN with no nested LPAREN containing a comparison
            depth = 0
            j = i
            has_rel = False
            nested_paren = False
            while j < n:
                if expr_toks[j] == LPAREN:
                    depth += 1
                    if j > i:
                        nested_paren = True
                elif expr_toks[j] == RPAREN:
                    depth -= 1
                    if depth == 0:
                        break
                elif expr_toks[j] in (LT, GT, SAME):
                    has_rel = True
                j += 1
            if has_rel and not nested_paren and j < n:
                inner = expr_toks[i + 1:j]
                ri = next(k for k, t in enumerate(inner) if t in (LT, GT, SAME))
                lv = _eval_arith_slice(inner[:ri])
                rv = _eval_arith_slice(inner[ri + 1:])
                rel = inner[ri]
                tv = (lv < rv) if rel == LT else ((lv > rv) if rel == GT else (lv == rv))
                reduced.append(TRUE if tv else FALSE)
                i = j + 1
                continue
        reduced.append(expr_toks[i])
        i += 1
    # Now evaluate pure Boolean tokens
    cur = reduced
    for _ in range(32):
        if len(cur) == 1 and cur[0] in (TRUE, FALSE):
            return "vero" if cur[0] == TRUE else "falso"
        nxt = _reduce_bool_step(cur)
        if nxt == cur:
            break
        cur = nxt
    raise ValueError(f"Formula SMT non riducibile: {expr_toks}")


def verify_compositional_prompt(cmd: str, args: list[str]) -> str | None:
    """Exact ground-truth reference verifier for Gradino 15 commands (returns None if not handled)."""
    raw = " ".join(args)
    if cmd in ("espandi", "semplifica"):
        a2, a1, a0 = _eval_poly_str(raw)
        return decode_tokens(format_quadratic_tokens(a2, a1, a0) + [END], show_work=False)

    if cmd in ("minimo", "massimo", "mediana", "media"):
        from neurosleep.vocab import encode_prompt
        q = encode_prompt(f"{cmd} {raw}")
        elems = parse_set(q[1:-1])
        if not elems:
            raise ValueError(f"Insieme non valido in {cmd}: {raw!r}")
        if cmd == "minimo":
            return str(min(elems))
        if cmd == "massimo":
            return str(max(elems))
        if cmd == "mediana":
            s_el = sorted(elems)
            n = len(s_el)
            if n % 2 == 1:
                return str(s_el[n // 2])
            f = Fraction(s_el[n // 2 - 1] + s_el[n // 2], 2)
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator} / {f.denominator}"
        f = Fraction(sum(elems), len(elems))
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator} / {f.denominator}"

    if cmd == "mcm":
        a, b = int(args[0]), int(args[1])
        return str(math.lcm(a, b))

    if cmd == "primo":
        return "si" if is_prime_int(int(args[0])) else "no"

    if cmd == "fattorizza":
        return " * ".join(str(p) for p in prime_factors(int(args[0])))

    if cmd == "sequenza":
        from neurosleep.vocab import encode_prompt
        q = encode_prompt(f"sequenza {raw}")
        body = q[1:-1]
        seq: list[int] = []
        cur: list[int] = []
        for t in body:
            if t == SEP:
                v = parse_signed_digits(cur)
                if v is None:
                    raise ValueError(f"Numero non valido in sequenza: {raw!r}")
                seq.append(v)
                cur = []
            else:
                cur.append(t)
        v = parse_signed_digits(cur)
        if v is None:
            raise ValueError(f"Numero non valido in sequenza: {raw!r}")
        seq.append(v)
        _, nxt = detect_sequence_next(seq)
        return str(nxt)

    return None
