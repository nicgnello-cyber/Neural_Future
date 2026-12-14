"""Gradini 11, 12, and 13 algorithmic tasks, compositional traces, zero-leakage SHA-256 splits,
and exact post-hoc verifiers for NeuroSleep.

  - Gradino 11 (Extended Math): `decimale`, `frazione`, `potenza`, `radice`, `modulo`
  - Gradino 12 (Advanced Algebra & Precedence): `calcola` (O(N) parallel), `disequazione`, `sistema` (2x2)
  - Gradino 13 (Deep Logical Thinking): `deduci_neg` (Modus Tollens + Contradiction),
                                        `soddisfa` (Mini-SAT / DPLL with explicit backtracking),
                                        `tautologia` (with counterexample witness)
"""
from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction

from neurosleep.vocab import (
    AND, CALC_CMD, CARRY, CONTRA, DEC_CMD, DEDUCE_CMD, DEDUCE_SYM_IDS, DIV, DOT, EMPTY, END, EQ,
    FALSE, FRAC_CMD, GCD_CMD, GT, IMPLIES, INEQ_CMD, LPAREN, LT, MINUS, MOD_CMD, MUL, NO,
    NOT, OR, PIPE, PLUS, POW_CMD, POW_OP, QMARK, RPAREN, SAME, SAT_CMD, SAT_VAR_IDS,
    SAT_VAR_NAMES, SEMI, SEP, SLASH, SQRT_CMD, STAR, SUB, SUM, SYS_CMD, TAUT_CMD, TOKEN_TO_ID,
    TRUE, UNSAT, VAR_X, VAR_Y, YES, decode_tokens, digits_of, parse_digits, signed_digits_of,
)

STEP11_TASKS: tuple[str, ...] = ("decimale", "frazione", "potenza", "radice", "modulo")
STEP12_TASKS: tuple[str, ...] = ("calcola", "disequazione", "sistema")
STEP13_TASKS: tuple[str, ...] = ("deduci_neg", "soddisfa", "tautologia")


def _hash_split(key: str) -> str:
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") % 100
    if h < 82:
        return "train"
    if h < 91:
        return "dev"
    return "test"


# ---------------------------------------------------------------------------
# Gradino 11: Decimals, Fractions, Powers, Integer Square Root, Modulo
# ---------------------------------------------------------------------------

def decimal_tokens(int_val: int, scale: int) -> list[int]:
    """Encode signed fixed-point number `int_val / 10^scale` cleanly (stripping trailing frac zeros)."""
    neg = int_val < 0
    v = -int_val if neg else int_val
    s = scale
    while s > 0 and v % 10 == 0:
        v //= 10
        s -= 1
    out: list[int] = [MINUS] if (neg and v > 0) else []
    if s == 0:
        out.extend(digits_of(v))
        return out
    d_str = str(v).zfill(s + 1)
    ip, fp = d_str[:-s], d_str[-s:]
    out.extend(ord(c) - 48 for c in ip)
    out.append(DOT)
    out.extend(ord(c) - 48 for c in fp)
    return out


def decimale_prompt(a_int: int, sa: int, op: str, b_int: int, sb: int) -> list[int]:
    op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
    return [DEC_CMD] + decimal_tokens(a_int, sa) + [op_id] + decimal_tokens(b_int, sb) + [EQ]


def _mul_partial_work(a: int, b: int) -> list[int]:
    """Exact LSB partial-product scratchpad matching Step 5 `multiplication_answer` (no PIPE/final)."""
    if a == 0 or b == 0:
        return [0]
    b_lsb = list(reversed(digits_of(b)))
    if len(b_lsb) == 1:
        return list(reversed(digits_of(a * b)))
    work: list[int] = []
    acc = a * b_lsb[0]
    work.extend(list(reversed(digits_of(acc))))
    for j in range(1, len(b_lsb)):
        pj = a * b_lsb[j]
        pj_lsb = ([0] * j + list(reversed(digits_of(pj)))) if pj > 0 else [0] * (j + 1)
        acc += pj * (10 ** j)
        work.append(SEMI)
        work.extend(pj_lsb)
        work.append(PLUS)
        work.extend(list(reversed(digits_of(acc))))
    return work


def _gcd_euclid_work(a: int, b: int) -> list[int]:
    """Exact Hybrid Subtractive-Euclidean trace matching Step 9 `gcd_answer` (no PIPE/final)."""
    x, y = (a, b) if a >= b else (b, a)
    if y == 0:
        return digits_of(x)
    work: list[int] = []
    step_idx = 0
    while y > 0:
        if step_idx > 0:
            work.append(SEMI)
        if y >= 10:
            diff = x - y
            work.extend(digits_of(x) + [MINUS] + digits_of(y) + [SEP]
                        + list(reversed(digits_of(diff))) + [SEP] + digits_of(diff))
            x, y = (y, diff) if y >= diff else (diff, y)
        else:
            r = x % y
            work.extend([DIV] + digits_of(x) + [SEP] + digits_of(y) + [CARRY] + digits_of(r))
            x, y = y, r
        step_idx += 1
        if step_idx > 24:
            break
    return work


def decimale_answer(a_int: int, sa: int, op: str, b_int: int, sb: int, mode: str = "lsb") -> list[int]:
    """Compositional algorithmic trace: aligns scales, invokes integer somma/sottrai/moltiplica
    (with full Step 5 partial-product scratchpad for '*'), then places '.'."""
    if op in ("+", "-"):
        s = max(sa, sb)
        aa = a_int * (10 ** (s - sa))
        bb = b_int * (10 ** (s - sb))
        res = aa + bb if op == "+" else aa - bb
        final_toks = decimal_tokens(res, s)
        if mode == "direct":
            return final_toks + [END]
        cmd = SUM if op == "+" else SUB
        res_abs = abs(res)
        work = [cmd] + digits_of(aa) + [SEP] + digits_of(bb) + [SEMI]
        if res < 0:
            # Explicit operand swap `bb - aa ; rev(mag) , -mag` matching Step 4 `sottrai` (zero reverse borrow!)
            work.extend(digits_of(bb) + [MINUS] + digits_of(aa) + [SEMI])
        work.extend(list(reversed(digits_of(res_abs))) + [SEP] + signed_digits_of(res) + [SEMI] + digits_of(s))
        return work + [PIPE] + final_toks + [END]
    # Multiplication: align-free integer product with exact Step 5 partial-product scratchpad, scale = sa + sb
    s = sa + sb
    res = a_int * b_int
    final_toks = decimal_tokens(res, s)
    if mode == "direct":
        return final_toks + [END]
    work = ([MUL] + digits_of(a_int) + [SEP] + digits_of(b_int) + [SEMI]
            + _mul_partial_work(a_int, b_int) + [SEP] + digits_of(res) + [SEMI] + digits_of(s))
    return work + [PIPE] + final_toks + [END]


def fraction_tokens(num: int, den: int) -> list[int]:
    """Encode reduced rational `num / den` (as integer if den == 1)."""
    g = math.gcd(abs(num), den)
    n, d = num // g, den // g
    if d == 1:
        return digits_of(n)
    return digits_of(n) + [SLASH] + digits_of(d)


def frazione_simplify_prompt(num: int, den: int) -> list[int]:
    return [FRAC_CMD] + digits_of(num) + [SLASH] + digits_of(den) + [EQ]


def frazione_simplify_answer(num: int, den: int, mode: str = "lsb") -> list[int]:
    g = math.gcd(num, den)
    final_toks = fraction_tokens(num, den)
    if mode == "direct":
        return final_toks + [END]
    work = ([GCD_CMD] + digits_of(num) + [SEP] + digits_of(den) + [SEMI]
            + _gcd_euclid_work(num, den) + [SEMI] + digits_of(g))
    return work + [PIPE] + final_toks + [END]


def frazione_op_prompt(a: int, b: int, op: str, c: int, d: int) -> list[int]:
    if op == "/":
        # Division `( a / b ) / ( c / d )` using existing parens & slash (zero new tokens!)
        return ([FRAC_CMD, LPAREN] + digits_of(a) + [SLASH] + digits_of(b) + [RPAREN, SLASH, LPAREN]
                + digits_of(c) + [SLASH] + digits_of(d) + [RPAREN, EQ])
    op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
    return [FRAC_CMD] + digits_of(a) + [SLASH] + digits_of(b) + [op_id] + digits_of(c) + [SLASH] + digits_of(d) + [EQ]


def frazione_op_answer(a: int, b: int, op: str, c: int, d: int, mode: str = "lsb") -> list[int]:
    if op == "/":
        # Flip second fraction: (a/b) / (c/d) -> a/b * d/c
        num, den = a * d, b * c
        g = math.gcd(num, den)
        final_toks = fraction_tokens(num, den)
        if mode == "direct":
            return final_toks + [END]
        work = (digits_of(a) + [SLASH] + digits_of(b) + [STAR] + digits_of(d) + [SLASH] + digits_of(c) + [SEMI]
                + digits_of(num) + [SLASH] + digits_of(den) + [SEMI]
                + [GCD_CMD] + digits_of(num) + [SEP] + digits_of(den) + [SEMI]
                + _gcd_euclid_work(num, den) + [SEMI] + digits_of(g))
        return work + [PIPE] + final_toks + [END]
    if op == "*":
        num, den = a * c, b * d
        g = math.gcd(num, den)
        final_toks = fraction_tokens(num, den)
        if mode == "direct":
            return final_toks + [END]
        work = (digits_of(num) + [SLASH] + digits_of(den) + [SEMI]
                + [GCD_CMD] + digits_of(num) + [SEP] + digits_of(den) + [SEMI]
                + _gcd_euclid_work(num, den) + [SEMI] + digits_of(g))
        return work + [PIPE] + final_toks + [END]
    if op == "-":
        # Subtraction a/b - c/d = (a*d - c*b) / (b*d) for a*d >= c*b
        ad, cb = a * d, c * b
        num, den = ad - cb, b * d
        if num == 0:
            if mode == "direct":
                return [0, END]
            work = digits_of(ad) + [MINUS] + digits_of(cb) + [SEMI, 0]
            return work + [PIPE, 0, END]
        g = math.gcd(abs(num), den)
        final_toks = ([MINUS] if num < 0 else []) + fraction_tokens(abs(num), den)
        if mode == "direct":
            return final_toks + [END]
        mag = abs(num)
        rev_s = ([MINUS] if num < 0 else []) + list(reversed(digits_of(mag)))
        work = (digits_of(ad) + [MINUS] + digits_of(cb) + [SEMI]
                + rev_s + [SEP] + signed_digits_of(num) + [SLASH] + digits_of(den) + [SEMI]
                + [GCD_CMD] + digits_of(mag) + [SEP] + digits_of(den) + [SEMI]
                + _gcd_euclid_work(mag, den) + [SEMI] + digits_of(g))
        return work + [PIPE] + final_toks + [END]
    # Addition a/b + c/d = (a*d + c*b) / (b*d) with explicit LSB sum + Euclidean GCD trace
    ad, cb = a * d, c * b
    num, den = ad + cb, b * d
    g = math.gcd(num, den)
    final_toks = fraction_tokens(num, den)
    if mode == "direct":
        return final_toks + [END]
    work = (digits_of(ad) + [PLUS] + digits_of(cb) + [SEMI]
            + list(reversed(digits_of(num))) + [SEP] + digits_of(num) + [SLASH] + digits_of(den) + [SEMI]
            + [GCD_CMD] + digits_of(num) + [SEP] + digits_of(den) + [SEMI]
            + _gcd_euclid_work(num, den) + [SEMI] + digits_of(g))
    return work + [PIPE] + final_toks + [END]


def potenza_prompt(base_v: int, exp_v: int) -> list[int]:
    return [POW_CMD] + digits_of(base_v) + [POW_OP] + digits_of(exp_v) + [EQ]


def potenza_answer(base_v: int, exp_v: int, mode: str = "lsb") -> list[int]:
    """Explicit countdown LSB-multiplied power trace:
    `e , b ; (e-1) , rev(b^2) , b^2 ; ... ; 1 , rev(b^e) , b^e | b^e`
    Reads `exp` ONCE at step 1, decrements locally by 1 each step, and ALWAYS halts at `1`!
    """
    res = base_v ** exp_v
    final_toks = digits_of(res)
    if mode == "direct":
        return final_toks + [END]
    if exp_v == 0:
        return [0, SEP, 1, PIPE, 1, END]
    if exp_v == 1:
        return [1, SEP] + final_toks + [PIPE] + final_toks + [END]
    cur = base_v
    rem = exp_v
    work: list[int] = digits_of(rem) + [SEP] + digits_of(cur)
    while rem > 1:
        rem -= 1
        prev = cur
        cur *= base_v
        d_cur = digits_of(cur)
        mul_w = _mul_partial_work(prev, base_v) if base_v >= 10 else list(reversed(d_cur))
        work.extend([SEMI] + digits_of(rem) + [SEP] + mul_w + [SEP] + d_cur)
    return work + [PIPE] + final_toks + [END]


def radice_prompt(n: int) -> list[int]:
    return [SQRT_CMD] + digits_of(n) + [EQ]


def radice_answer(n: int, mode: str = "lsb") -> list[int]:
    """Algorithmic coarse-to-fine integer square root:
      - n < 100 (1-digit root): direct check `r * r ~ r2 ; (r+1) * (r+1) ~ rp1_2 | r`
      - n >= 100 (2-digit root): tens digit `t = isqrt(n // 100)` (`t * t ~ t2`), followed by
        binary search on `[t*10, t*10+9]` using exact Step 5 partial-product squaring + `<`/`>`/`~`!
    """
    r = math.isqrt(n)
    final_toks = digits_of(r)
    if mode == "direct":
        return final_toks + [END]
    if n < 100:
        r2 = r * r
        rp1 = r + 1
        rp1_2 = rp1 * rp1
        work = (digits_of(r) + [STAR] + digits_of(r) + [SAME] + digits_of(r2) + [SEMI]
                + digits_of(rp1) + [STAR] + digits_of(rp1) + [SAME] + digits_of(rp1_2))
        return work + [PIPE] + final_toks + [END]
    # Explicit compositional subroutine call `radice <lead> =` matching standalone `radice(0..99)` verbatim
    # so tens digits 0..9 transfer directly from trained 0..99 into unseen 2500..9999 OOD without leakage!
    lead = n // 100
    t = math.isqrt(lead)
    tp1 = t + 1
    work = ([SQRT_CMD] + digits_of(lead) + [EQ]
            + digits_of(t) + [STAR] + digits_of(t) + [SAME] + digits_of(t * t) + [SEMI]
            + digits_of(tp1) + [STAR] + digits_of(tp1) + [SAME] + digits_of(tp1 * tp1) + [SEMI]
            + digits_of(t))
    lo, hi = t * 10, t * 10 + 9
    while lo < hi:
        mid = (lo + hi + 1) // 2
        m2 = mid * mid
        rel = SAME if m2 == n else (LT if m2 < n else GT)
        work.extend([SEMI] + digits_of(mid) + [STAR] + digits_of(mid) + [SEP]
                    + _mul_partial_work(mid, mid) + [SAME] + digits_of(m2) + [rel])
        if m2 == n:
            lo = hi = mid
            break
        if m2 < n:
            lo = mid
        else:
            hi = mid - 1
    return work + [PIPE] + final_toks + [END]


def modulo_prompt(a: int, b: int) -> list[int]:
    return [MOD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ]


def modulo_answer(a: int, b: int, mode: str = "lsb") -> list[int]:
    q, r = divmod(a, b)
    final_toks = digits_of(r)
    if mode == "direct":
        return final_toks + [END]
    work = [DIV] + digits_of(a) + [SEP] + digits_of(b) + [SEMI] + digits_of(q) + [SEP] + digits_of(r)
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Gradino 12: Nested Arithmetic Expressions O(N), Linear Inequalities, 2x2 Systems
# ---------------------------------------------------------------------------

def _eval_calc_node(node) -> int:
    if isinstance(node, int):
        return node
    op, left, right = node
    lv, rv = _eval_calc_node(left), _eval_calc_node(right)
    if op == "+":
        return lv + rv
    if op == "-":
        return lv - rv
    return lv * rv


def _calc_node_to_tokens(node, is_root: bool = True, minimal_parens: bool = False) -> list[int]:
    if isinstance(node, int):
        return digits_of(node)
    op, left, right = node
    op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
    if minimal_parens:
        l_toks = _calc_node_to_tokens(left, True, True)
        if isinstance(left, tuple) and op == "*" and left[0] in ("+", "-"):
            l_toks = [LPAREN] + l_toks + [RPAREN]
        r_toks = _calc_node_to_tokens(right, True, True)
        if isinstance(right, tuple) and (
            (op == "*" and right[0] in ("+", "-"))
            or (op == "-" and right[0] in ("+", "-"))
        ):
            r_toks = [LPAREN] + r_toks + [RPAREN]
        return l_toks + [op_id] + r_toks
    inner = _calc_node_to_tokens(left, False, False) + [op_id] + _calc_node_to_tokens(right, False, False)
    return inner if is_root else ([LPAREN] + inner + [RPAREN])


def _parse_calc_tokens(toks: list[int]):
    """Parse arithmetic token stream with standard left-associative PEMDAS precedence (`*` > `+`/`-`)."""
    pos = 0
    n = len(toks)

    def _parse_expr():
        nonlocal pos
        node = _parse_term()
        while pos < n and toks[pos] in (PLUS, MINUS):
            op = "+" if toks[pos] == PLUS else "-"
            pos += 1
            rhs = _parse_term()
            node = (op, node, rhs)
        return node

    def _parse_term():
        nonlocal pos
        node = _parse_factor()
        while pos < n and toks[pos] == STAR:
            pos += 1
            rhs = _parse_factor()
            node = ("*", node, rhs)
        return node

    def _parse_factor():
        nonlocal pos
        if toks[pos] == LPAREN:
            pos += 1
            node = _parse_expr()
            pos += 1  # RPAREN
            return node
        val = 0
        while pos < n and 0 <= toks[pos] <= 9:
            val = val * 10 + toks[pos]
            pos += 1
        return val

    return _parse_expr()


def _all_subresults_valid(node) -> bool:
    if isinstance(node, int):
        return 0 <= node <= 9999
    op, left, right = node
    if not (_all_subresults_valid(left) and _all_subresults_valid(right)):
        return False
    v = _eval_calc_node(node)
    return 0 <= v <= 9999


def _reduce_calc_layer(node):
    """Parallel O(N) innermost-layer reduction for arithmetic expression trees (mirrors O(N) logic!)."""
    if isinstance(node, int):
        return node, False
    op, left, right = node
    if isinstance(left, int) and isinstance(right, int):
        return _eval_calc_node(node), True
    nl, cl = _reduce_calc_layer(left)
    nr, cr = _reduce_calc_layer(right)
    return (op, nl, nr), (cl or cr)


def make_calc_tree(rng: random.Random, n_ops: int, max_leaf: int = 12):
    """Generate a parenthesized arithmetic tree with `n_ops` ops where every sub-result is >= 0 and <= 999."""
    if n_ops == 0:
        return rng.randint(1, max_leaf)
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = n_ops - 1 - left_ops
    left = make_calc_tree(rng, left_ops, max_leaf)
    right = make_calc_tree(rng, right_ops, max_leaf)
    lv, rv = _eval_calc_node(left), _eval_calc_node(right)
    choices = ["+"]
    if lv >= rv:
        choices.append("-")
    if lv * rv <= 999 and (lv <= 25 and rv <= 25):
        choices.append("*")
    op = rng.choice(choices)
    if op == "-" and lv < rv:
        left, right = right, left
    return (op, left, right)


def calcola_prompt(tree, minimal_parens: bool = False) -> list[int]:
    return [CALC_CMD] + _calc_node_to_tokens(tree, True, minimal_parens=minimal_parens) + [EQ]


def _reduce_calc_one(node, prefer_mul: bool = False):
    """Leftmost-innermost single-redex reduction returning `(new_node, redex_tuple_or_None)`.
    When `prefer_mul=True` (implicit precedence mode), evaluates `*` redexes before `+`/`-` at the same level
    so every surface expression without parentheses has a 100% unique canonical PEMDAS trace!
    """
    if isinstance(node, int):
        return node, None
    op, left, right = node
    if isinstance(left, int) and isinstance(right, int):
        val = _eval_calc_node(node)
        return val, (op, left, right, val)
    if prefer_mul:
        # First search for a ready `*` redex anywhere in the tree (left-to-right)
        def _reduce_mul_only(nd):
            if isinstance(nd, int):
                return nd, None
            o, l, r = nd
            if o == "*" and isinstance(l, int) and isinstance(r, int):
                v = _eval_calc_node(nd)
                return v, (o, l, r, v)
            nl_m, rl_m = _reduce_mul_only(l)
            if rl_m is not None:
                return (o, nl_m, r), rl_m
            nr_m, rr_m = _reduce_mul_only(r)
            return (o, l, nr_m), rr_m
        nm, rm = _reduce_mul_only(node)
        if rm is not None:
            return nm, rm
    nl, r_l = _reduce_calc_one(left, prefer_mul=False)
    if r_l is not None:
        return (op, nl, right), r_l
    nr, r_r = _reduce_calc_one(right, prefer_mul=False)
    return (op, left, nr), r_r


def calcola_answer(tree, mode: str = "lsb", minimal_parens: bool = False) -> list[int]:
    if minimal_parens:
        # Canonicalize AST by re-parsing the minimal-paren token stream so the trace is 100% surface-deterministic!
        tree = _parse_calc_tokens(_calc_node_to_tokens(tree, True, minimal_parens=True))
    val = _eval_calc_node(tree)
    final_toks = digits_of(val)
    if mode == "direct":
        return final_toks + [END]
    cur = tree
    work: list[int] = []
    step_idx = 0
    for _ in range(24):
        nxt, redex = _reduce_calc_one(cur, prefer_mul=minimal_parens)
        if redex is None:
            break
        op, lv, rv, res = redex
        op_id = {"+": PLUS, "-": MINUS, "*": STAR}[op]
        if step_idx > 0:
            work.append(SEMI)
        d_res = digits_of(res)
        # Explicit atomic LSB computation for this single redex
        work.extend(digits_of(lv) + [op_id] + digits_of(rv) + [SEP] + list(reversed(d_res)) + [SEP] + d_res)
        if isinstance(nxt, int):
            break
        work.append(SEMI)
        work.extend(_calc_node_to_tokens(nxt, True, minimal_parens=minimal_parens))
        cur = nxt
        step_idx += 1
    return work + [PIPE] + final_toks + [END]


def _encode_ineq_side(a: int, op: str | None, b: int, order: str = "ax") -> list[int]:
    ax = (digits_of(a) + [STAR, VAR_X]) if a != 1 else [VAR_X]
    if op is None:
        return ax
    if order == "bx" and op == "+":
        return digits_of(b) + [PLUS] + ax
    return ax + ([PLUS] if op == "+" else [MINUS]) + digits_of(b)


def disequazione_prompt(a: int, op: str | None, b: int, rel: str, c: int,
                        swap: bool = False, order: str = "ax") -> list[int]:
    lhs = _encode_ineq_side(a, op, b, order=order)
    rhs = digits_of(c)
    if swap:
        # Swapped surface prompt `c < a*x +/- b` (opposite relation to canonical `a*x +/- b > c`)!
        rel_id = LT if rel == ">" else GT
        return [INEQ_CMD] + rhs + [rel_id] + lhs + [EQ]
    rel_id = GT if rel == ">" else LT
    return [INEQ_CMD] + lhs + [rel_id] + rhs + [EQ]


def disequazione_answer(a: int, op: str | None, b: int, rel: str, c: int, mode: str = "lsb",
                        swap: bool = False, order: str = "ax") -> list[int]:
    """Solve `a*x +/- b > c` (or `<`), plus swapped `c < lhs` & reordered `b + a*x > c`, with LSB-causal +/-."""
    rhs = (c - b) if op == "+" else ((c + b) if op == "-" else c)
    k = rhs // a
    rel_id = GT if rel == ">" else LT
    final_toks = [VAR_X, rel_id] + signed_digits_of(k)
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    if swap or (order == "bx" and op == "+"):
        work.extend(_encode_ineq_side(a, op, b, order="ax") + [rel_id] + digits_of(c) + [SEMI])
    mag = abs(rhs)
    rev_s = ([MINUS] if rhs < 0 else []) + list(reversed(digits_of(mag)))
    if op == "+":
        work.extend([SUB] + digits_of(c) + [SEP] + digits_of(b) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    elif op == "-":
        work.extend([SUM] + digits_of(c) + [SEP] + digits_of(b) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    if a > 1:
        if work:
            work.append(SEMI)
        work.extend([DIV] + digits_of(mag) + [SEP] + digits_of(a) + [SEMI] + signed_digits_of(k))
    return work + [PIPE] + final_toks + [END]


def disequazione2_prompt(a: int, op_l: str | None, b: int, rel: str,
                         c_x: int, op_r: str | None, d: int,
                         order_l: str = "ax", order_r: str = "ax") -> list[int]:
    """Encode 2-sided linear inequality `a*x +/- b > c_x*x +/- d` (or `<`), supporting `a < c_x` & `b + a*x`."""
    rel_id = GT if rel == ">" else LT
    return ([INEQ_CMD] + _encode_ineq_side(a, op_l, b, order=order_l)
            + [rel_id] + _encode_ineq_side(c_x, op_r, d, order=order_r) + [EQ])


def disequazione2_answer(a: int, op_l: str | None, b: int, rel: str,
                         c_x: int, op_r: str | None, d: int, mode: str = "lsb",
                         order_l: str = "ax", order_r: str = "ax") -> list[int]:
    """Solve 2-sided linear inequality with explicit side/sign-flip canonicalization when `a < c_x`."""
    needs_norm = (a < c_x) or (order_l == "bx" and op_l == "+") or (order_r == "bx" and op_r == "+")
    if a < c_x:
        a, op_l, b, c_x, op_r, d = c_x, op_r, d, a, op_l, b
        rel = "<" if rel == ">" else ">"
    da = a - c_x
    lhs_const = b if op_l == "+" else (-b if op_l == "-" else 0)
    rhs_const = d if op_r == "+" else (-d if op_r == "-" else 0)
    rhs = rhs_const - lhs_const
    k = rhs // da
    rel_id = GT if rel == ">" else LT
    final_toks = [VAR_X, rel_id] + signed_digits_of(k)
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    if needs_norm:
        work.extend(_encode_ineq_side(a, op_l, b, order="ax") + [rel_id]
                    + _encode_ineq_side(c_x, op_r, d, order="ax") + [SEMI])
    work.extend([SUB] + digits_of(a) + [SEP] + digits_of(c_x) + [SEMI] + digits_of(da) + [SEMI])
    mag = abs(rhs)
    rev_s = ([MINUS] if rhs < 0 else []) + list(reversed(digits_of(mag)))
    if op_l == "+" and op_r == "+":
        work.extend([SUB] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    elif op_l == "-" and op_r == "+":
        work.extend([SUM] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    elif op_l == "-" and op_r == "-":
        work.extend([SUB] + digits_of(b) + [SEP] + digits_of(d) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    elif op_l == "+" and op_r == "-":
        work.extend([SUM] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_s + [SEP] + signed_digits_of(rhs))
    else:
        work.extend(signed_digits_of(rhs))
    if da > 1:
        work.extend([SEMI, DIV] + digits_of(mag) + [SEP] + digits_of(da) + [SEMI] + signed_digits_of(k))
    return work + [PIPE] + final_toks + [END]


def _encode_sys_eq(a: int, op: str, b: int, c: int, order: str = "xy") -> list[int]:
    ax = (digits_of(a) + [STAR, VAR_X]) if a != 1 else [VAR_X]
    by = (digits_of(b) + [STAR, VAR_Y]) if b != 1 else [VAR_Y]
    if order == "yx" and op == "+":
        return by + [PLUS] + ax + [SAME] + digits_of(c)
    return ax + ([PLUS] if op == "+" else [MINUS]) + by + [SAME] + digits_of(c)


def sistema_prompt(a1: int, op1: str, b1: int, c1: int, a2: int, op2: str, b2: int, c2: int,
                   order1: str = "xy", order2: str = "xy") -> list[int]:
    return ([SYS_CMD] + _encode_sys_eq(a1, op1, b1, c1, order=order1)
            + [SEMI] + _encode_sys_eq(a2, op2, b2, c2, order=order2) + [EQ])


def sistema_answer(a1: int, op1: str, b1: int, c1: int, a2: int, op2: str, b2: int, c2: int,
                   mode: str = "lsb", order1: str = "xy", order2: str = "xy") -> list[int]:
    """General elimination trace for 2x2 systems supporting BOTH `b1 == b2` and `b1 != b2`
    (via explicit LCM equation scaling), arbitrary `op1`/`op2`, and reordered `y + a*x`!
    """
    work: list[int] = []
    # Normalize `y + a*x` ordering or `op1 == "-", op2 == "+"`
    needs_norm = (order1 == "yx" and op1 == "+") or (order2 == "yx" and op2 == "+") or (op1 == "-" and op2 == "+")
    if op1 == "-" and op2 == "+":
        a1, op1, b1, c1, a2, op2, b2, c2 = a2, op2, b2, c2, a1, op1, b1, c1
    # Align y-coefficients when b1 != b2 via explicit LSB-multiplied LCM scaling (zero mental mul!)
    lcm_b = math.lcm(b1, b2)
    m1, m2 = lcm_b // b1, lcm_b // b2
    if m1 != 1 or m2 != 1:
        if mode != "direct":
            if m1 > 1:
                nc1 = c1 * m1
                work.extend([MUL] + digits_of(c1) + [SEP] + digits_of(m1) + [SEMI]
                            + list(reversed(digits_of(nc1))) + [SEP] + digits_of(nc1) + [SEMI])
            if m2 > 1:
                nc2 = c2 * m2
                work.extend([MUL] + digits_of(c2) + [SEP] + digits_of(m2) + [SEMI]
                            + list(reversed(digits_of(nc2))) + [SEP] + digits_of(nc2) + [SEMI])
        a1, b1, c1 = a1 * m1, lcm_b, c1 * m1
        a2, b2, c2 = a2 * m2, lcm_b, c2 * m2
        needs_norm = True
    if op1 == op2 and a1 < a2:
        a1, b1, c1, a2, b2, c2 = a2, b2, c2, a1, b1, c1
        needs_norm = True
    if needs_norm and mode != "direct":
        work.extend(_encode_sys_eq(a1, op1, b1, c1) + [SEMI] + _encode_sys_eq(a2, op2, b2, c2) + [SEMI])

    if op1 == "+" and op2 == "-":
        # Add equations: (a1 + a2)*x = c1 + c2
        ax = a1 + a2
        cx = c1 + c2
        xv = cx // ax
        ax1 = a1 * xv
        by = c1 - ax1
        yv = by // b1
        final_toks = [VAR_X, SAME] + digits_of(xv) + [SEP, VAR_Y, SAME] + digits_of(yv)
        if mode == "direct":
            return final_toks + [END]
        work.extend([SUM] + digits_of(c1) + [SEP] + digits_of(c2) + [SEMI]
                    + list(reversed(digits_of(cx))) + [SEP] + digits_of(cx) + [SEMI]
                    + [DIV] + digits_of(cx) + [SEP] + digits_of(ax) + [SEMI] + digits_of(xv) + [SEMI])
        if a1 > 1:
            work.extend([MUL] + digits_of(xv) + [SEP] + digits_of(a1) + [SEMI]
                        + list(reversed(digits_of(ax1))) + [SEP] + digits_of(ax1) + [SEMI])
        work.extend([SUB] + digits_of(c1) + [SEP] + digits_of(ax1) + [SEMI]
                    + list(reversed(digits_of(by))) + [SEP] + digits_of(by))
        if b1 > 1:
            work.extend([SEMI, DIV] + digits_of(by) + [SEP] + digits_of(b1) + [SEMI] + digits_of(yv))
        return work + [PIPE] + final_toks + [END]

    # Same sign (op1 == op2, a1 > a2): Subtract equations (a1 - a2)*x = c1 - c2
    ax = a1 - a2
    cx = c1 - c2
    xv = cx // ax
    ax2 = a2 * xv
    by = (c2 - ax2) if op2 == "+" else (ax2 - c2)
    yv = by // b1
    final_toks = [VAR_X, SAME] + digits_of(xv) + [SEP, VAR_Y, SAME] + digits_of(yv)
    if mode == "direct":
        return final_toks + [END]
    work.extend([SUB] + digits_of(c1) + [SEP] + digits_of(c2) + [SEMI]
                + list(reversed(digits_of(cx))) + [SEP] + digits_of(cx) + [SEMI])
    if ax > 1:
        work.extend([DIV] + digits_of(cx) + [SEP] + digits_of(ax) + [SEMI] + digits_of(xv) + [SEMI])
    if a2 > 1:
        work.extend([MUL] + digits_of(xv) + [SEP] + digits_of(a2) + [SEMI]
                    + list(reversed(digits_of(ax2))) + [SEP] + digits_of(ax2) + [SEMI])
    if op2 == "+":
        work.extend([SUB] + digits_of(c2) + [SEP] + digits_of(ax2) + [SEMI]
                    + list(reversed(digits_of(by))) + [SEP] + digits_of(by))
    else:
        work.extend([SUB] + digits_of(ax2) + [SEP] + digits_of(c2) + [SEMI]
                    + list(reversed(digits_of(by))) + [SEP] + digits_of(by))
    if b1 > 1:
        work.extend([SEMI, DIV] + digits_of(by) + [SEP] + digits_of(b1) + [SEMI] + digits_of(yv))
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Gradino 13: Modus Tollens + Contradiction, Mini-SAT (DPLL), Tautology
# ---------------------------------------------------------------------------

def _enc_lit(lit: tuple[int, bool]) -> list[int]:
    sym, pos = lit
    return [sym] if pos else [NOT, sym]


def deduci_neg_prompt(rules: list[tuple[int, int]], facts: list[tuple[int, bool]],
                      target: tuple[int, bool] | None) -> list[int]:
    """Encode `deduci r1 ; ... ; f1 , f2 ? [non] tgt =` (or `? contraddizione =` if target is None)."""
    out: list[int] = [DEDUCE_CMD]
    for i, (u, v) in enumerate(rules):
        if i > 0:
            out.append(SEMI)
        out.extend([u, IMPLIES, v])
    out.append(SEMI)
    for i, f in enumerate(facts):
        if i > 0:
            out.append(SEP)
        out.extend(_enc_lit(f))
    out.append(QMARK)
    if target is None:
        out.append(CONTRA)
    else:
        out.extend(_enc_lit(target))
    out.append(EQ)
    return out


def deduci_neg_answer(rules: list[tuple[int, int]], facts: list[tuple[int, bool]],
                      target: tuple[int, bool] | None, mode: str = "lsb") -> list[int]:
    """Modus Ponens + Modus Tollens + Contradiction closure trace."""
    known: set[tuple[int, bool]] = set(facts)
    steps: list[list[int]] = []
    contradiction = False
    for sym, pos in list(known):
        if (sym, not pos) in known:
            contradiction = True
            break
    for _ in range(2 * len(rules) + 2):
        if contradiction:
            break
        if target is not None and target in known:
            break
        progressed = False
        for u, v in rules:
            # Modus Ponens: u & (u -> v) => v
            if (u, True) in known and (v, True) not in known:
                known.add((v, True))
                steps.append([u, IMPLIES, v])
                progressed = True
                if (v, False) in known:
                    contradiction = True
                break
            # Modus Tollens: (not v) & (u -> v) => not u
            if (v, False) in known and (u, False) not in known:
                known.add((u, False))
                steps.append([NOT, v, IMPLIES, NOT, u])
                progressed = True
                if (u, True) in known:
                    contradiction = True
                break
        if not progressed:
            break

    if target is None:
        verdict = [CONTRA] if contradiction else [NO]
    elif contradiction:
        verdict = [CONTRA]
    else:
        verdict = [YES] if target in known else [NO]

    if mode == "direct":
        return verdict + [END]
    work: list[int] = []
    if not steps:
        work = [CONTRA] if contradiction else [EMPTY]
    else:
        for i, st in enumerate(steps):
            if i > 0:
                work.append(SEMI)
            work.extend(st)
        if contradiction:
            work.extend([SEMI, CONTRA])
    return work + [PIPE] + verdict + [END]


def make_deduci_neg_instance(rng: random.Random, n_hops: int, kind: str = "mt"):
    """Generate Modus Tollens (`mt_pos`, `mt_neg`), or Contradiction (`contra`, `consistent`) instances."""
    syms = list(DEDUCE_SYM_IDS)
    rng.shuffle(syms)
    chain = syms[:min(n_hops + 1, len(syms))]
    extra = syms[len(chain):]
    rules = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
    if len(extra) >= 2:
        rules.append((extra[0], extra[1]))

    if kind == "mt_pos":
        facts = [(chain[-1], False)]
        target = (chain[0], False)
    elif kind == "mt_neg":
        # Trap: given `non chain[0]`, asking `non chain[-1]` is FALSE (denying the antecedent fallacy!)
        facts = [(chain[0], False)]
        target = (chain[-1], False)
    elif kind == "contra":
        # Both chain[0] AND non chain[-1] are asserted -> contradiction!
        facts = [(chain[0], True), (chain[-1], False)]
        target = None if rng.random() < 0.6 else (chain[1], True)
    else:  # consistent
        facts = [(chain[-1], True)]
        target = None
    rng.shuffle(rules)
    return rules, facts, target


# --- Mini-SAT / DPLL with Explicit Unit Propagation & Backtracking ---

def encode_cnf_clause(clause: tuple[tuple[int, bool], ...]) -> list[int]:
    out: list[int] = [LPAREN]
    for i, lit in enumerate(clause):
        if i > 0:
            out.append(OR)
        out.extend(_enc_lit(lit))
    out.append(RPAREN)
    return out


def encode_cnf(clauses: list[tuple[tuple[int, bool], ...]]) -> list[int]:
    out: list[int] = []
    for i, cl in enumerate(clauses):
        if i > 0:
            out.append(AND)
        out.extend(encode_cnf_clause(cl))
    return out


def eval_cnf(clauses: list[tuple[tuple[int, bool], ...]], assign: dict[int, bool]) -> bool:
    for cl in clauses:
        if not any((assign[v] == pos) for v, pos in cl):
            return False
    return True


def _dpll_solve(clauses: list[tuple[tuple[int, bool], ...]], var_order: list[int],
                assign: dict[int, bool], trace: list[list[int]]) -> dict[int, bool] | None:
    """Deterministic DPLL with unit propagation + explicit branch & backtrack trace."""
    cur = dict(assign)
    # Unit propagation loop
    while True:
        unit_found = False
        for cl in clauses:
            sat = False
            unset: list[tuple[int, bool]] = []
            for v, pos in cl:
                if v in cur:
                    if cur[v] == pos:
                        sat = True
                        break
                else:
                    unset.append((v, pos))
            if sat:
                continue
            if not unset:
                trace.append([CONTRA])
                return None
            if len(unset) == 1:
                uv, upos = unset[0]
                cur[uv] = upos
                trace.append([uv, SAME, TRUE if upos else FALSE])
                unit_found = True
                break
        if not unit_found:
            break

    # Check if all clauses satisfied
    unassigned = [v for v in var_order if v not in cur]
    if not unassigned:
        return cur if eval_cnf(clauses, cur) else None
    if all(any(v in cur and cur[v] == pos for v, pos in cl) for cl in clauses):
        # Assign remaining vars deterministically to False
        for v in unassigned:
            cur[v] = False
        return cur

    # Branch on first unassigned variable in canonical order
    bv = unassigned[0]
    for val in (True, False):
        trace.append([bv, SAME, TRUE if val else FALSE])
        nxt = dict(cur)
        nxt[bv] = val
        sol = _dpll_solve(clauses, var_order, nxt, trace)
        if sol is not None:
            return sol
    return None


def soddisfa_prompt(clauses: list[tuple[tuple[int, bool], ...]]) -> list[int]:
    return [SAT_CMD] + encode_cnf(clauses) + [EQ]


def soddisfa_answer(clauses: list[tuple[tuple[int, bool], ...]], mode: str = "lsb") -> list[int]:
    used_set = {v for cl in clauses for v, _ in cl}
    var_order = [v for v in SAT_VAR_IDS if v in used_set]
    trace: list[list[int]] = []
    sol = _dpll_solve(clauses, var_order, {}, trace)
    if sol is None:
        final_toks = [UNSAT]
    else:
        final_toks = []
        for i, v in enumerate(var_order):
            if i > 0:
                final_toks.append(SEP)
            final_toks.extend([v, SAME, TRUE if sol[v] else FALSE])
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    for i, st in enumerate(trace[:18]):
        if i > 0:
            work.append(SEMI)
        work.extend(st)
    if not work:
        work = [EMPTY]
    return work + [PIPE] + final_toks + [END]


def make_cnf_instance(rng: random.Random, n_vars: int, n_clauses: int, want_sat: bool | None = None,
                      var_pool: tuple[int, ...] | None = None):
    """Generate a non-trivial 2-SAT / 3-SAT CNF instance over `n_vars` variables."""
    if var_pool is not None and len(var_pool) >= n_vars:
        vars_used = sorted(rng.sample(list(var_pool), n_vars), key=lambda x: SAT_VAR_IDS.index(x))
    else:
        vars_used = list(SAT_VAR_IDS[:n_vars])
    for _ in range(256):
        clauses: list[tuple[tuple[int, bool], ...]] = []
        seen = set()
        for _ in range(n_clauses):
            if n_clauses >= 3 and rng.random() < 0.14:
                k = 1
            else:
                k = 2 if (n_vars == 2 or rng.random() < 0.72) else 3
            vs = sorted(rng.sample(vars_used, k), key=lambda x: SAT_VAR_IDS.index(x))
            cl = tuple((v, rng.random() < 0.5) for v in vs)
            if cl not in seen:
                seen.add(cl)
                clauses.append(cl)
        # Ensure all chosen vars appear
        if len({v for cl in clauses for v, _ in cl}) < n_vars:
            continue
        sol = _dpll_solve(clauses, vars_used, {}, [])
        is_sat = sol is not None
        if want_sat is None or is_sat == want_sat:
            return clauses
    # Fallback guaranteed SAT/UNSAT
    v0, v1 = vars_used[0], vars_used[1]
    if want_sat is False:
        return [((v0, True), (v1, True)), ((v0, True), (v1, False)), ((v0, False), (v1, True)), ((v0, False), (v1, False))]
    return [((v0, True), (v1, True)), ((v0, False), (v1, True))]


def parse_sat_assignment(tokens: list[int]) -> dict[int, bool] | None:
    """Parse `p ~ vero , q ~ falso` into `{var_id: bool}` or None if malformed."""
    if not tokens:
        return None
    out: dict[int, bool] = {}
    i = 0
    while i < len(tokens):
        if i + 2 >= len(tokens):
            return None
        v, eq_t, val_t = tokens[i], tokens[i + 1], tokens[i + 2]
        if v not in SAT_VAR_IDS or eq_t != SAME or val_t not in (TRUE, FALSE):
            return None
        out[v] = (val_t == TRUE)
        i += 3
        if i < len(tokens):
            if tokens[i] != SEP:
                return None
            i += 1
    return out


# --- Tautology & Counterexample Witness ---

def _eval_var_formula(toks: list[int], assign: dict[int, bool]) -> bool:
    """Evaluate Boolean formula containing SAT_VAR_IDS + TRUE/FALSE + NOT/AND/OR/IMPLIES + parens."""
    pos = 0

    def _parse_imp() -> bool:
        nonlocal pos
        lhs = _parse_or()
        while pos < len(toks) and toks[pos] == IMPLIES:
            pos += 1
            rhs = _parse_or()
            lhs = (not lhs) or rhs
        return lhs

    def _parse_or() -> bool:
        nonlocal pos
        lhs = _parse_and()
        while pos < len(toks) and toks[pos] == OR:
            pos += 1
            rhs = _parse_and()
            lhs = lhs or rhs
        return lhs

    def _parse_and() -> bool:
        nonlocal pos
        lhs = _parse_atom()
        while pos < len(toks) and toks[pos] == AND:
            pos += 1
            rhs = _parse_atom()
            lhs = lhs and rhs
        return lhs

    def _parse_atom() -> bool:
        nonlocal pos
        t = toks[pos]
        if t == NOT:
            pos += 1
            return not _parse_atom()
        if t == LPAREN:
            pos += 1
            val = _parse_imp()
            pos += 1  # RPAREN
            return val
        pos += 1
        if t == TRUE:
            return True
        if t == FALSE:
            return False
        return assign[t]

    return _parse_imp()


def find_counterexample(formula_toks: list[int]) -> dict[int, bool] | None:
    """Return lexicographically first falsifying assignment, or None if `formula_toks` is a tautology."""
    used = [v for v in SAT_VAR_IDS if v in formula_toks]
    n = len(used)
    for mask in range(1 << n):
        # Try True-first to match DPLL ordering
        assign = {used[i]: bool((mask >> (n - 1 - i)) & 1) for i in range(n)}
        if not _eval_var_formula(formula_toks, assign):
            return assign
    return None


def tautologia_prompt(formula_toks: list[int]) -> list[int]:
    return [TAUT_CMD] + formula_toks + [EQ]


def tautologia_answer(formula_toks: list[int], mode: str = "lsb") -> list[int]:
    """Explicit canonical truth-table evaluation (True-first) with early-exit falsifying witness!
    - Evaluates each row `v1 ~ val1 , v2 ~ val2 , <row_truth>` until either a row is `falso` (`| no`)
      or all 2^n rows evaluate to `vero` (`| si`).
    """
    used = [v for v in SAT_VAR_IDS if v in formula_toks]
    n = len(used)
    ce = find_counterexample(formula_toks)
    if mode == "direct":
        return [YES if ce is None else NO, END]
    work: list[int] = []
    verdict = YES
    for row_idx, mask in enumerate(range((1 << n) - 1, -1, -1)):
        assign = {used[i]: bool((mask >> (n - 1 - i)) & 1) for i in range(n)}
        val = _eval_var_formula(formula_toks, assign)
        if row_idx > 0:
            work.append(SEMI)
        for i, v in enumerate(used):
            if i > 0:
                work.append(SEP)
            work.extend([v, SAME, TRUE if assign[v] else FALSE])
        work.extend([SEP, TRUE if val else FALSE])
        if not val:
            verdict = NO
            break
    return work + [PIPE, verdict, END]


def make_tautologia_formula(rng: random.Random, n_vars: int = 2, want_taut: bool = True,
                            var_pool: tuple[int, ...] | None = None) -> list[int]:
    """Generate genuine tautologies (classical laws & compositions) vs near-tautology traps."""
    if var_pool is not None and len(var_pool) >= n_vars:
        vs = rng.sample(list(var_pool), n_vars)
    else:
        vs = list(SAT_VAR_IDS[:n_vars])
        rng.shuffle(vs)
    p = vs[0]
    q = vs[1] if n_vars >= 2 else vs[0]
    a = vs[2] if n_vars >= 3 else q

    if want_taut:
        templates_2v = [
            [p, OR, NOT, p],
            [NOT, LPAREN, p, AND, NOT, p, RPAREN],
            [p, IMPLIES, LPAREN, q, IMPLIES, p, RPAREN],
            [LPAREN, p, AND, q, RPAREN, IMPLIES, p],
            [LPAREN, p, AND, q, RPAREN, IMPLIES, q],
            [p, IMPLIES, LPAREN, p, OR, q, RPAREN],
            [q, IMPLIES, LPAREN, p, OR, q, RPAREN],
            [LPAREN, p, IMPLIES, q, RPAREN, IMPLIES, LPAREN, NOT, q, IMPLIES, NOT, p, RPAREN],
            [LPAREN, p, AND, LPAREN, p, IMPLIES, q, RPAREN, RPAREN, IMPLIES, q],
            [NOT, LPAREN, p, AND, q, RPAREN, IMPLIES, LPAREN, NOT, p, OR, NOT, q, RPAREN],
            [NOT, LPAREN, p, OR, q, RPAREN, IMPLIES, LPAREN, NOT, p, AND, NOT, q, RPAREN],
            [LPAREN, LPAREN, p, OR, q, RPAREN, AND, NOT, p, RPAREN, IMPLIES, q],
            [LPAREN, NOT, NOT, p, RPAREN, IMPLIES, p],
            [LPAREN, p, IMPLIES, q, RPAREN, OR, LPAREN, q, IMPLIES, p, RPAREN],
        ]
        templates_3v = templates_2v + [
            [LPAREN, LPAREN, p, IMPLIES, q, RPAREN, AND, LPAREN, q, IMPLIES, a, RPAREN, RPAREN, IMPLIES, LPAREN, p, IMPLIES, a, RPAREN],
            [LPAREN, p, IMPLIES, LPAREN, q, IMPLIES, a, RPAREN, RPAREN, IMPLIES, LPAREN, LPAREN, p, AND, q, RPAREN, IMPLIES, a, RPAREN],
        ]
        f = list(rng.choice(templates_3v if n_vars >= 3 else templates_2v))
        if find_counterexample(f) is None:
            return f
        return [p, OR, NOT, p]

    # Near-tautology traps (true on most assignments, false on >=1!)
    traps_2v = [
        [LPAREN, p, IMPLIES, q, RPAREN, IMPLIES, LPAREN, q, IMPLIES, p, RPAREN],
        [LPAREN, p, OR, q, RPAREN, IMPLIES, LPAREN, p, AND, q, RPAREN],
        [LPAREN, p, IMPLIES, q, RPAREN, IMPLIES, LPAREN, NOT, p, IMPLIES, NOT, q, RPAREN],
        [LPAREN, q, AND, LPAREN, p, IMPLIES, q, RPAREN, RPAREN, IMPLIES, p],
        [LPAREN, p, OR, q, RPAREN, IMPLIES, p],
        [LPAREN, p, OR, q, RPAREN, IMPLIES, q],
        [p, IMPLIES, LPAREN, p, AND, q, RPAREN],
        [NOT, LPAREN, p, AND, q, RPAREN, IMPLIES, LPAREN, NOT, p, AND, NOT, q, RPAREN],
        [LPAREN, NOT, p, IMPLIES, q, RPAREN, IMPLIES, p],
        [LPAREN, p, IMPLIES, q, RPAREN, IMPLIES, q],
    ]
    traps_3v = traps_2v + [
        [LPAREN, p, IMPLIES, q, RPAREN, OR, LPAREN, p, IMPLIES, a, RPAREN],
        [LPAREN, LPAREN, p, OR, q, RPAREN, AND, a, RPAREN, IMPLIES, p],
        [LPAREN, p, IMPLIES, LPAREN, q, IMPLIES, a, RPAREN, RPAREN, IMPLIES, a],
    ]
    pool = traps_3v if n_vars >= 3 else traps_2v
    for _ in range(16):
        f = list(rng.choice(pool))
        if find_counterexample(f) is not None:
            return f
    return [LPAREN, p, OR, q, RPAREN, IMPLIES, p]


# ---------------------------------------------------------------------------
# Unified Example Sampler & Exact Post-Hoc Verifier for Steps 11-13
# ---------------------------------------------------------------------------

def make_advanced_example(task: str, rng: random.Random, mode: str = "lsb",
                          split: str | None = "train") -> tuple[list[int], list[int]]:
    if task == "decimale":
        for _ in range(512):
            op = rng.choice(("+", "-", "*"))
            if op in ("+", "-"):
                sa = rng.randint(1, 3) if rng.random() < 0.35 else rng.randint(1, 2)
                sb = rng.randint(1, 3) if rng.random() < 0.35 else rng.randint(1, 2)
                # 1..4 integer digits (5..6 integer digits kept strictly OOD for decimale_5_6d_ood!)
                a_int = rng.randint(1, 10 ** (rng.randint(1, 4) + sa) - 1)
                b_int = rng.randint(1, 10 ** (rng.randint(1, 4) + sb) - 1)
                # Allow ~40% negative subtraction results (a < b) so decimal subtraction generalizes!
                if op == "-" and a_int * (10 ** (max(sa, sb) - sa)) < b_int * (10 ** (max(sa, sb) - sb)):
                    if rng.random() < 0.60:
                        a_int, sa, b_int, sb = b_int, sb, a_int, sa
            else:
                sa, sb = rng.randint(1, 2), 1
                a_int = rng.randint(1, 999)
                b_int = rng.randint(1, 99)
            key = f"dec:{a_int}:{sa}:{op}:{b_int}:{sb}"
            if split is None or _hash_split(key) == split:
                return decimale_prompt(a_int, sa, op, b_int, sb), decimale_answer(a_int, sa, op, b_int, sb, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} decimale")

    if task == "frazione":
        for _ in range(512):
            kind = rng.choice(("simp", "add", "sub", "mul", "div"))
            if kind == "simp":
                g = rng.randint(2, 12)
                u = rng.randint(1, 15)
                v = rng.randint(2, 15)
                if max(u, v) > 6 * min(u, v):
                    continue
                num, den = g * u, g * v
                key = f"fsimp:{num}/{den}"
                if split is None or _hash_split(key) == split:
                    return frazione_simplify_prompt(num, den), frazione_simplify_answer(num, den, mode=mode)
            else:
                op = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[kind]
                a, b = rng.randint(1, 9), rng.randint(2, 12)
                c, d = rng.randint(1, 9), rng.randint(2, 12)
                if op == "-" and a * d < c * b:
                    a, b, c, d = c, d, a, b
                key = f"fop:{a}/{b}{op}{c}/{d}"
                if split is None or _hash_split(key) == split:
                    return frazione_op_prompt(a, b, op, c, d), frazione_op_answer(a, b, op, c, d, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} frazione")

    if task == "potenza":
        for _ in range(512):
            if rng.random() < 0.65:
                b = rng.randint(2, 9)
                e = rng.randint(0, 6 if b <= 5 else (5 if b <= 7 else 4))
            else:
                b = rng.randint(10, 15)
                e = rng.randint(0, 3)
            key = f"pow:{b}^{e}"
            if split is None or _hash_split(key) == split:
                return potenza_prompt(b, e), potenza_answer(b, e, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} potenza")

    if task == "radice":
        for _ in range(512):
            # 35% on 0..99 (grounds ALL tens digits 0..9 cleanly for zero-leakage subroutine transfer to 2500..9999!),
            # 65% on 100..2025 (strictly <= 2025 so 2500..9999 stays 100% OOD!).
            if rng.random() < 0.35:
                n = rng.randint(0, 99)
            elif rng.random() < 0.50:
                r = rng.randint(10, 45)
                n = r * r
            else:
                n = rng.randint(100, 2025)
            key = f"sqrt:{n}"
            if split is None or _hash_split(key) == split:
                return radice_prompt(n), radice_answer(n, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} radice")

    if task == "modulo":
        for _ in range(512):
            b = rng.randint(2, 9) if rng.random() < 0.7 else rng.randint(10, 25)
            a = rng.randint(1, 10 ** rng.randint(2, 5) - 1)
            key = f"mod:{a}%{b}"
            if split is None or _hash_split(key) == split:
                return modulo_prompt(a, b), modulo_answer(a, b, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} modulo")

    if task == "calcola":
        for _ in range(512):
            # Bias 40% to 4-op deep nested trees while keeping 5-7 ops strictly OOD!
            # Mix 50% full-parenthesized + 50% minimal-parens (implicit PEMDAS precedence: `3 + 4 * 2`)!
            n_ops = rng.choice((2, 3, 3, 4, 4))
            minimal = rng.random() < 0.50
            tree = make_calc_tree(rng, n_ops, max_leaf=12)
            toks_full = _calc_node_to_tokens(tree, True, minimal_parens=False)
            if minimal:
                toks_min = _calc_node_to_tokens(tree, True, minimal_parens=True)
                parsed = _parse_calc_tokens(toks_min)
                if not _all_subresults_valid(parsed) or _eval_calc_node(parsed) != _eval_calc_node(tree):
                    continue
                tree_use = parsed
            else:
                tree_use = tree
            key = "calc:" + ",".join(map(str, toks_full))
            if split is None or _hash_split(key) == split:
                return calcola_prompt(tree_use, minimal_parens=minimal), calcola_answer(tree_use, mode=mode, minimal_parens=minimal)
        raise RuntimeError(f"Could not sample split={split!r} calcola")

    if task == "disequazione":
        for _ in range(512):
            if rng.random() < 0.35:
                # General 2-sided linear inequality (both a > c_x and swapped a < c_x, plus b + a*x!)
                c_x = rng.randint(1, 5)
                da = rng.randint(1, 9 - c_x)
                a_hi = c_x + da
                rel_can = rng.choice((">", "<"))
                k = rng.randint(1, 499)
                rhs = da * k
                kind2 = rng.choice(("++", "-+", "--"))
                if kind2 == "++":
                    b = rng.randint(1, 499)
                    d_v = b + rhs
                    op_l, op_r = "+", "+"
                elif kind2 == "-+":
                    b = rng.randint(1, max(1, rhs))
                    d_v = max(0, rhs - b)
                    if b + d_v != rhs:
                        b, d_v = rhs, 0
                    op_l, op_r = "-", "+"
                else:
                    d_v = rng.randint(1, 499)
                    b = d_v + rhs
                    op_l, op_r = "-", "-"
                key = f"ineq2:{a_hi}:{c_x}:{kind2}:{b}:{d_v}:{rel_can}"
                if split is not None and _hash_split(key) != split:
                    continue
                if rng.random() < 0.35:
                    a_p, opl_p, b_p, cx_p, opr_p, d_p = c_x, op_r, d_v, a_hi, op_l, b
                    rel_p = "<" if rel_can == ">" else ">"
                else:
                    a_p, opl_p, b_p, cx_p, opr_p, d_p = a_hi, op_l, b, c_x, op_r, d_v
                    rel_p = rel_can
                ord_l = "bx" if (opl_p == "+" and rng.random() < 0.25) else "ax"
                ord_r = "bx" if (opr_p == "+" and rng.random() < 0.25) else "ax"
                return (
                    disequazione2_prompt(a_p, opl_p, b_p, rel_p, cx_p, opr_p, d_p, order_l=ord_l, order_r=ord_r),
                    disequazione2_answer(a_p, opl_p, b_p, rel_p, cx_p, opr_p, d_p, mode=mode, order_l=ord_l, order_r=ord_r),
                )
            # General 1-sided inequality (canonical, swapped `c < lhs`, reordered `b + a*x > c`)
            a = rng.randint(1, 9)
            op = rng.choice(("+", "-", None))
            rel = rng.choice((">", "<"))
            k = rng.randint(1, 999)
            b = 0 if op is None else rng.randint(1, 999)
            if op == "-" and a * k < b:
                b = rng.randint(1, max(1, a * k))
            c = a * k + b if op == "+" else (a * k - b if op == "-" else a * k)
            key = f"ineq:{a}:{op}:{b}:{rel}:{c}"
            if split is None or _hash_split(key) == split:
                swap = rng.random() < 0.30
                order = "bx" if (op == "+" and rng.random() < 0.30) else "ax"
                return (
                    disequazione_prompt(a, op, b, rel, c, swap=swap, order=order),
                    disequazione_answer(a, op, b, rel, c, mode=mode, swap=swap, order=order),
                )
        raise RuntimeError(f"Could not sample split={split!r} disequazione")

    if task == "sistema":
        for _ in range(512):
            xv = rng.randint(1, 60)
            yv = rng.randint(1, 60)
            # 50% matching b1 == b2, 50% general b1 != b2 (requiring explicit LCM scaling!)
            if rng.random() < 0.50:
                b1 = b2 = rng.randint(1, 4)
            else:
                b1 = rng.randint(1, 4)
                b2 = rng.choice([v for v in (1, 2, 3, 4) if v != b1])
            op1 = "+"
            op2 = "-" if rng.random() < 0.50 else "+"
            if op2 == "-":
                a1 = rng.randint(1, 4)
                a2 = rng.randint(1, 4)
                c1 = a1 * xv + b1 * yv
                c2 = a2 * xv - b2 * yv
                if c2 < 0:
                    xv = max(xv, (b2 * yv) // max(a2, 1) + 1)
                    if xv > 60:
                        continue
                    c1 = a1 * xv + b1 * yv
                    c2 = a2 * xv - b2 * yv
            else:
                a1 = rng.randint(1, 5)
                a2 = rng.randint(1, 5)
                lcm_b = math.lcm(b1, b2)
                if a1 * (lcm_b // b1) == a2 * (lcm_b // b2):
                    continue
                c1 = a1 * xv + b1 * yv
                c2 = a2 * xv + b2 * yv
            # Key by canonical solution & coeffs so reordered forms never leak across splits
            key = f"sys:{xv}:{yv}:{a1}:{b1}:{a2}:{b2}:{op2}"
            if split is None or _hash_split(key) == split:
                # 20% swap Eq1/Eq2 order, 18% reorder `b*y + a*x` on '+' equations
                if rng.random() < 0.20:
                    a1, op1, b1, c1, a2, op2, b2, c2 = a2, op2, b2, c2, a1, op1, b1, c1
                ord1 = "yx" if (op1 == "+" and rng.random() < 0.18) else "xy"
                ord2 = "yx" if (op2 == "+" and rng.random() < 0.18) else "xy"
                return (
                    sistema_prompt(a1, op1, b1, c1, a2, op2, b2, c2, order1=ord1, order2=ord2),
                    sistema_answer(a1, op1, b1, c1, a2, op2, b2, c2, mode=mode, order1=ord1, order2=ord2),
                )
        raise RuntimeError(f"Could not sample split={split!r} sistema")

    if task == "deduci_neg":
        for _ in range(512):
            n_hops = rng.randint(2, 5)
            kind = rng.choice(("mt_pos", "mt_neg", "contra", "consistent"))
            rules, facts, target = make_deduci_neg_instance(rng, n_hops, kind=kind)
            key = f"dneg:{sorted(rules)}:{sorted(facts)}:{target}"
            if split is None or _hash_split(key) == split:
                return deduci_neg_prompt(rules, facts, target), deduci_neg_answer(rules, facts, target, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} deduci_neg")

    if task == "soddisfa":
        for _ in range(512):
            # Strictly 2-3 vars in training (4 vars + 5-7 clauses kept strictly OOD for soddisfa_4v_ood!)
            # Sample from all 4 SAT_VAR_IDS so every variable symbol is grounded without ever training on 4-var CNF.
            n_vars = rng.choice((2, 3, 3))
            n_clauses = rng.randint(n_vars, n_vars + 2)
            want_sat = rng.random() < 0.60
            clauses = make_cnf_instance(rng, n_vars, n_clauses, want_sat=want_sat, var_pool=SAT_VAR_IDS[:4])
            key = "sat:" + str(sorted(clauses))
            if split is None or _hash_split(key) == split:
                return soddisfa_prompt(clauses), soddisfa_answer(clauses, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} soddisfa")

    if task == "tautologia":
        for _ in range(512):
            # Strictly 2 distinct vars in training (3 distinct vars kept strictly OOD for tautologia_3v_ood!)
            want_taut = rng.random() < 0.50
            f = make_tautologia_formula(rng, n_vars=2, want_taut=want_taut, var_pool=SAT_VAR_IDS[:3])
            key = "taut:" + ",".join(map(str, f))
            if split is None or _hash_split(key) == split:
                return tautologia_prompt(f), tautologia_answer(f, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} tautologia")

    raise ValueError(f"Unknown advanced task: {task}")


def verify_advanced_prompt(cmd: str, args: list[str]) -> str | None:
    """Exact ground-truth reference verifier for Gradini 11-13 commands (returns None if not handled)."""
    raw = " ".join(args)
    if cmd == "decimale":
        s = raw
        for ch in ("+", "-", "*"):
            s = s.replace(ch, f" {ch} ")
        a_s, op, b_s = s.split()
        def _parse_dec(x: str) -> tuple[int, int]:
            if "." in x:
                ip, fp = x.split(".", 1)
                return int(ip + fp), len(fp)
            return int(x), 0
        ai, sa = _parse_dec(a_s)
        bi, sb = _parse_dec(b_s)
        ans = decimale_answer(ai, sa, op, bi, sb, mode="direct")
        return decode_tokens(ans, show_work=False)

    if cmd == "frazione":
        s = raw
        for ch in ("(", ")", "/", "+", "-", "*"):
            s = s.replace(ch, f" {ch} ")
        toks = s.split()
        if len(toks) == 3 and toks[1] == "/":
            f = Fraction(int(toks[0]), int(toks[2]))
        elif len(toks) == 7 and toks[1] == "/" and toks[5] == "/":
            f1, f2 = Fraction(int(toks[0]), int(toks[2])), Fraction(int(toks[4]), int(toks[6]))
            if toks[3] == "+":
                f = f1 + f2
            elif toks[3] == "-":
                f = f1 - f2
            else:
                f = f1 * f2
        elif (len(toks) == 11 and toks[0] == "(" and toks[2] == "/" and toks[4] == ")"
              and toks[5] == "/" and toks[6] == "(" and toks[8] == "/" and toks[10] == ")"):
            f1, f2 = Fraction(int(toks[1]), int(toks[3])), Fraction(int(toks[7]), int(toks[9]))
            f = f1 / f2
        else:
            raise ValueError(f"Frazione non valida: {raw!r}")
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator} / {f.denominator}"

    if cmd == "potenza":
        toks = raw.replace("^", " ^ ").split()
        b, e = (int(toks[0]), int(toks[2])) if len(toks) == 3 else (int(toks[0]), int(toks[1]))
        return str(b ** e)

    if cmd == "radice":
        return str(math.isqrt(int(args[0])))

    if cmd == "modulo":
        return str(int(args[0]) % int(args[1]))

    if cmd == "calcola":
        # Safe recursive arithmetic evaluator (digits, +, -, *, parens only)
        allowed_ch = set("0123456789+-*() ")
        if not set(raw).issubset(allowed_ch):
            raise ValueError(f"Espressione non valida: {raw!r}")
        return str(int(eval(raw, {"__builtins__": None}, {})))

    def _parse_lin_xy(tk: list[str]) -> tuple[int, int, int]:
        """Parse any linear expression over x, y (`a*x + b*y + c`, `b*y + a*x`, `c`, etc.) -> `(cx, cy, const)`."""
        cx = cy = const = 0
        idx = 0
        n_t = len(tk)
        while idx < n_t:
            sign = 1
            if tk[idx] == "+":
                idx += 1
            elif tk[idx] == "-":
                sign = -1
                idx += 1
            start = idx
            while idx < n_t and tk[idx] not in ("+", "-"):
                idx += 1
            term = tk[start:idx]
            if not term:
                raise ValueError(f"Termine non valido in: {raw!r}")
            if "x" in term:
                xi = term.index("x")
                c_v = 1 if xi == 0 else int(term[0])
                cx += sign * c_v
            elif "y" in term:
                yi = term.index("y")
                c_v = 1 if yi == 0 else int(term[0])
                cy += sign * c_v
            else:
                const += sign * int(term[0])
        return cx, cy, const

    if cmd == "disequazione":
        import re
        s = re.sub(r"(\d)\s*([xy])\b", r"\1 * \2", raw)
        for ch in ("+", "-", "*", "<", ">"):
            s = s.replace(ch, f" {ch} ")
        toks = s.split()
        ri = next(i for i, tk in enumerate(toks) if tk in ("<", ">"))
        rel = toks[ri]
        al, _, bl = _parse_lin_xy(toks[:ri])
        ar, _, br = _parse_lin_xy(toks[ri + 1:])
        da = al - ar
        rhs = br - bl
        if da < 0:
            da, rhs = -da, -rhs
            rel = "<" if rel == ">" else ">"
        return f"x {rel} {rhs // da}"

    if cmd == "sistema":
        import re
        s = re.sub(r"(\d)\s*([xy])\b", r"\1 * \2", raw)
        for ch in ("+", "-", "*", ";", "=", "~"):
            s = s.replace(ch, f" {ch} ")
        eq1, eq2 = [p.strip().split() for p in s.split(";")]
        def _parse_sys_eq(tk: list[str]) -> tuple[int, int, int]:
            ei = next(i for i, t in enumerate(tk) if t in ("=", "~"))
            al, bl, cl = _parse_lin_xy(tk[:ei])
            ar, br, cr = _parse_lin_xy(tk[ei + 1:])
            return al - ar, bl - br, cr - cl
        a1, b1, c1 = _parse_sys_eq(eq1)
        a2, b2, c2 = _parse_sys_eq(eq2)
        det = a1 * b2 - a2 * b1
        xv = (c1 * b2 - c2 * b1) // det
        yv = (a1 * c2 - a2 * c1) // det
        return f"x ~ {xv} , y ~ {yv}"

    if cmd == "soddisfa":
        from neurosleep.vocab import encode_prompt
        q = encode_prompt("soddisfa " + raw)
        body = q[1:-1]
        # Parse CNF clauses from body
        clauses: list[tuple[tuple[int, bool], ...]] = []
        i = 0
        while i < len(body):
            if body[i] == LPAREN:
                i += 1
                lits = []
                while body[i] != RPAREN:
                    if body[i] == OR:
                        i += 1
                    elif body[i] == NOT:
                        lits.append((body[i + 1], False))
                        i += 2
                    else:
                        lits.append((body[i], True))
                        i += 1
                clauses.append(tuple(lits))
            i += 1
        return decode_tokens(soddisfa_answer(clauses, mode="direct"), show_work=False)

    if cmd == "tautologia":
        from neurosleep.vocab import encode_prompt
        q = encode_prompt("tautologia " + raw)
        ce = find_counterexample(q[1:-1])
        return "si" if ce is None else "no"

    return None
