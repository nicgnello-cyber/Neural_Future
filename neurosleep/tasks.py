"""Unified mathematical curriculum (Steps 1-3 + Base-8 transfer) and split generators.

Design principles:
1. Strict deterministic SHA-256 splits for operands and unordered pairs (zero train/test leakage).
2. Cross-modal grounding: comparison, matching, successor, and small addition accept BOTH object rows
   and written digits directly without aloud crutches, forcing one shared internal number concept.
3. Three clean, comparable plain-text answer formats:
   - "direct": direct MSB->LSB final answer (baseline)
   - "lsb":    compact LSB->MSB digits followed by '|' and canonical MSB->LSB answer
   - "cot":    explicit digit-by-digit LSB->MSB carry steps in plain text followed by '|' and final answer
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from fractions import Fraction

from neurosleep.vocab import (
    ADD_PLACE, AND, BASE8, CARD, CARRY, CMP, COMPOSE, COUNT, DEDUCE_CMD, DEDUCE_SYM_IDS,
    DIGIT, DIV, EMPTY, END, EQ, EVAL_CMD, FALSE, FRAC_CMD, GCD_CMD, GT, IMPLIES, INTERSECT,
    LBRACE, LOGIC, LPAREN, LT, MATCH, MEMBER, MINUS, MUL, NEXT, NO, NOT, OBJ, OR, PAD, PIPE,
    PLUS, POW_OP, PREV, QMARK, RBRACE, ROLE_IDS, ROLES, RPAREN, SAME, SEMI, SEP, SETDIFF, SHOW,
    SLASH, SOLVE_CMD, SORT_CMD, SQRT_CMD, STAR, SUB, SUBSET, SUM, TRUE, UNION, UNSAT, VALUE,
    VAR_X, YES, digits_of, encode_set, signed_digits_of,
)

STEP1_TASKS = (
    "count",
    "count_on",
    "show",
    "show_on",
    "next",
    "prev",
    "next_objects",
    "cmp_objects",
    "cmp_digits",
    "cmp_mixed",
    "match",
)

STEP2_TASKS = (
    "cifra",
    "valore",
    "componi",
    "componi_scambio",
    "aggiungi",
)

STEP3_TASKS = (
    "somma",
    "somma_mista",
)

STEP4_TASKS = (
    "sottrai",
    "sottrai_mista",
    "cmp_signed",
)

STEP5_TASKS = (
    "moltiplica",
    "moltiplica_mista",
)

STEP6_TASKS = (
    "dividi",
    "dividi_mista",
)

STEP7_TASKS = (
    "logica",
    "appartiene",
    "cardinalita",
    "unione",
    "intersezione",
    "differenza",
    "sottoinsieme",
)

STEP8_TASKS = (
    "valuta",
    "risolvi",
    "deduci",
)

STEP9_TASKS = (
    "ordina",
    "mcd",
)

from neurosleep.tasks_advanced import (
    STEP11_TASKS, STEP12_TASKS, STEP13_TASKS, _gcd_euclid_work, _mul_partial_work,
    deduci_neg_answer, fraction_tokens, make_advanced_example, verify_advanced_prompt,
)
from neurosleep.tasks_compositional import (
    STEP15_TASKS, _eval_linear_poly_str, make_compositional_example,
    verify_compositional_prompt, verify_smt_logic_tokens,
)
from neurosleep.tasks_fol import STEP14_TASKS, make_fol_example, verify_fol_prompt

ALL_TASKS = STEP1_TASKS + STEP2_TASKS + STEP3_TASKS
ALL_TASKS_STEP4 = ALL_TASKS + STEP4_TASKS
ALL_TASKS_STEP5 = ALL_TASKS_STEP4 + STEP5_TASKS
ALL_TASKS_STEP6 = ALL_TASKS_STEP5 + STEP6_TASKS
ALL_TASKS_STEP7 = ALL_TASKS_STEP6 + STEP7_TASKS
ALL_TASKS_STEP8 = ALL_TASKS_STEP7 + STEP8_TASKS
ALL_TASKS_STEP9 = ALL_TASKS_STEP8 + STEP9_TASKS
ALL_TASKS_STEP11 = ALL_TASKS_STEP9 + STEP11_TASKS
ALL_TASKS_STEP12 = ALL_TASKS_STEP11 + STEP12_TASKS
ALL_TASKS_STEP13 = ALL_TASKS_STEP12 + STEP13_TASKS
ALL_TASKS_STEP14 = ALL_TASKS_STEP13 + STEP14_TASKS
ALL_TASKS_STEP15 = ALL_TASKS_STEP14 + STEP15_TASKS


@dataclass(frozen=True)
class TaskConfig:
    mode: str = "cot"                 # "direct" | "lsb" | "cot" | "tape"
    max_count: int = 20               # max object row length in training
    max_digits: int = 5               # max written operand digits in training (OOD tested up to 20!)
    place_digits: int = 6             # max digits for place-value (OOD tested up to 20!)
    aloud_count: bool = True          # touch-and-say for count/count_on/show/show_on
    include_step4: bool = False       # enable Step 4 (sottrai, sottrai_mista, cmp_signed)
    cmp_scratchpad: bool = False      # emit plain-text LSB comparison trace before '|' in cmp_digits/cmp_signed
    include_step5: bool = False       # enable Step 5 (moltiplica, moltiplica_mista)
    include_step6: bool = False       # enable Step 6 (dividi, dividi_mista)
    cmp_mixed_scratchpad: bool = False # emit aloud count before '|' in cmp_mixed/cmp_objects for OOD cross-modal
    include_step7: bool = False       # enable Step 7 (Boolean logic + Set theory)
    max_set_size: int = 6             # max binary set size in training (OOD tested up to 8-12!)
    max_logic_ops: int = 4            # max Boolean operators in training (OOD tested up to 7-9!)
    include_step8: bool = False       # enable Step 8 (Variables, Linear Algebra & Multi-Hop Deduction)
    max_alg_digits: int = 5           # max operand digits in valuta/risolvi training (OOD tested 6-8d!)
    max_deduce_hops: int = 5          # max forward-chaining hops in deduci training (OOD tested 6-10!)
    include_step9: bool = False       # enable Step 9 (Sorting `ordina` & Recursive Euclidean GCD `mcd`)
    max_sort_size: int = 6            # max unsorted list length in training (OOD tested 7-10!)
    include_step11: bool = False      # enable Step 11 (decimale, frazione, potenza, radice, modulo)
    include_step12: bool = False      # enable Step 12 (calcola O(N), disequazione, sistema 2x2)
    include_step13: bool = False      # enable Step 13 (deduci_neg Modus Tollens/Contra, soddisfa Mini-SAT, tautologia)
    include_step14: bool = False      # enable Step 14 (FOL quantifica, filtra set comprehension, sillogismo)
    include_step15: bool = False      # enable Step 15 (cross-domain compositional: espandi, semplifica, logica_smt, stat, mcm/primo/fattorizza)


def active_tasks(cfg: TaskConfig) -> tuple[str, ...]:
    """Return the active task suite for `cfg` (18..61 tasks across Steps 1-15)."""
    s15 = cfg.include_step15
    s14 = cfg.include_step14 or s15
    s13 = cfg.include_step13 or s14
    s12 = cfg.include_step12 or s13
    s11 = cfg.include_step11 or s12
    s9 = cfg.include_step9 or s11
    s8 = cfg.include_step8 or s9
    s7 = cfg.include_step7 or s8
    s6 = cfg.include_step6 or s7
    s5 = cfg.include_step5 or s6
    s4 = cfg.include_step4 or s5
    tasks = list(ALL_TASKS)
    if s4:
        tasks.extend(STEP4_TASKS)
    if s5:
        tasks.extend(STEP5_TASKS)
    if s6:
        tasks.extend(STEP6_TASKS)
    if s7:
        tasks.extend(STEP7_TASKS)
    if s8:
        tasks.extend(STEP8_TASKS)
    if s9:
        tasks.extend(STEP9_TASKS)
    if s11:
        tasks.extend(STEP11_TASKS)
    if s12:
        tasks.extend(STEP12_TASKS)
    if s13:
        tasks.extend(STEP13_TASKS)
    if s14:
        tasks.extend(STEP14_TASKS)
    if s15:
        tasks.extend(STEP15_TASKS)
    return tuple(tasks)


# ---------------------------------------------------------------------------
# Deterministic train / dev / test partitions (zero leakage)
# ---------------------------------------------------------------------------

def number_split(n: int) -> str:
    """Deterministic partition for multi-digit numbers (0..9 stay available in all splits)."""
    if n < 10:
        return "train"
    byte = hashlib.sha256(f"num:{n}".encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def pair_split(a: int, b: int) -> str:
    """Order-invariant deterministic partition for unordered pairs {a, b}."""
    lo, hi = (a, b) if a <= b else (b, a)
    byte = hashlib.sha256(f"pair:{lo}/{hi}".encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def sample_number(rng: random.Random, min_digits: int, max_digits: int,
                  split: str | None = "train", base: int = 10) -> int:
    """Sample an integer with digit count in [min_digits, max_digits] in the requested split."""
    for _ in range(256):
        k = rng.randint(min_digits, max_digits)
        lo = base ** (k - 1) if k > 1 else 0
        hi = base ** k
        n = rng.randrange(lo, hi)
        if split is None or k == 1 or number_split(n) == split:
            return n
    # Fallback for tiny ranges where all single-width numbers might miss split
    k = rng.randint(min_digits, max_digits)
    lo = base ** (k - 1) if k > 1 else 0
    return rng.randrange(lo, base ** k)


def inject_carry_nines(rng: random.Random, n: int, place: int = 0, base: int = 10) -> int:
    """Turn a random suffix starting at `place` into (base-1) digits to exercise multi-step carries."""
    digs = digits_of(n, base)
    width = len(digs)
    if place >= width:
        return n
    max_len = width - place
    span = rng.randint(1, max_len)
    for j in range(place, place + span):
        digs[-1 - j] = base - 1
    val = 0
    for d in digs:
        val = val * base + d
    return val


# ---------------------------------------------------------------------------
# Plain-text scratchpad builders (purely symbolic text, zero Python shortcuts at exam)
# ---------------------------------------------------------------------------

def touch_and_say(n: int, start: int = 0) -> list[int]:
    """● s+1 ● s+2 ... ● s+n; for n=0 returns digits(start)."""
    if n == 0:
        return digits_of(start)
    out: list[int] = []
    for k in range(start + 1, start + n + 1):
        out.append(OBJ)
        out.extend(digits_of(k))
    return out


def addition_answer(a: int, b: int, mode: str = "cot", base: int = 10) -> list[int]:
    """Build target answer token sequence for a + b in `mode` and `base`."""
    total_msb = digits_of(a + b, base)
    if mode == "direct":
        return total_msb + [END]

    da = list(reversed(digits_of(a, base)))
    db = list(reversed(digits_of(b, base)))
    steps = max(len(da), len(db))

    if mode == "lsb":
        return list(reversed(total_msb)) + [PIPE] + total_msb + [END]

    if mode == "cot":
        work: list[int] = []
        carry = 0
        for i in range(steps):
            x = da[i] if i < len(da) else 0
            y = db[i] if i < len(db) else 0
            s = x + y + carry
            digit_out = s % base
            new_carry = s // base
            if work:
                work.append(SEMI)
            work.extend([x, PLUS, y])
            if carry:
                work.extend([PLUS, carry])
            work.extend([EQ, digit_out, CARRY, new_carry])
            carry = new_carry
        if carry:
            work.extend([SEMI, carry])
        return work + [PIPE] + total_msb + [END]

    if mode == "tape":
        # Pure-text blackboard reduction: peel rightmost digits, compute 1-digit sum + carry,
        # rewrite remaining prefixes, and prepend output digit into canonical MSB-first accumulator.
        rem_a = digits_of(a, base)
        rem_b = digits_of(b, base)
        acc: list[int] = []
        work: list[int] = []
        carry = 0
        while rem_a or rem_b:
            x = rem_a.pop() if rem_a else 0
            y = rem_b.pop() if rem_b else 0
            s = x + y + carry
            digit_out = s % base
            new_carry = s // base
            acc.insert(0, digit_out)
            if work:
                work.append(SEMI)
            work.extend([x, PLUS, y])
            if carry:
                work.extend([PLUS, carry])
            work.extend([EQ, digit_out, CARRY, new_carry, SEMI])
            work.extend(rem_a)
            work.append(SEP)
            work.extend(rem_b)
            work.append(PIPE)
            work.extend(acc)
            carry = new_carry
        if carry:
            acc.insert(0, carry)
            work.extend([SEMI, PIPE])
            work.extend(acc)
        return work + [END]

    raise ValueError(f"Unknown mode: {mode}")


def increment_answer(n: int, delta_place: int, mode: str = "cot", base: int = 10) -> list[int]:
    """Build target answer for n + base**delta_place (successor is delta_place=0)."""
    res = n + (base ** delta_place)
    msb = digits_of(res, base)
    if mode == "direct":
        return msb + [END]
    if mode == "lsb":
        return list(reversed(msb)) + [PIPE] + msb + [END]
    if mode == "cot":
        return addition_answer(n, base ** delta_place, mode="cot", base=base)
    if mode == "tape":
        if delta_place == 0:
            # Compact single-operand peel for successor (+1)
            rem = digits_of(n, base)
            acc: list[int] = []
            work: list[int] = []
            carry = 1
            while rem:
                x = rem.pop()
                s = x + carry
                d = s % base
                new_carry = s // base
                acc.insert(0, d)
                if work:
                    work.append(SEMI)
                work.extend([x, PLUS, carry, EQ, d, CARRY, new_carry, SEMI])
                work.extend(rem)
                work.append(PIPE)
                work.extend(acc)
                carry = new_carry
            if carry:
                acc.insert(0, carry)
                work.extend([SEMI, PIPE])
                work.extend(acc)
            return work + [END]
        # Place-value addition explicitly connects place name -> power of base -> unified addition tape!
        delta_digs = digits_of(base ** delta_place, base)
        header = digits_of(n, base) + [SEP] + delta_digs + [SEMI]
        return header + addition_answer(n, base ** delta_place, mode="tape", base=base)
    raise ValueError(f"Unknown mode: {mode}")


def decrement_answer(n: int, mode: str = "cot", base: int = 10) -> list[int]:
    """Build target answer for n - 1 (n >= 1)."""
    res = n - 1
    msb = digits_of(res, base)
    if mode == "direct":
        return msb + [END]
    if mode in ("lsb", "cot"):
        return list(reversed(msb)) + [PIPE] + msb + [END]
    if mode == "tape":
        rem = digits_of(n, base)
        acc: list[int] = []
        work: list[int] = []
        borrow = 1
        while rem:
            x = rem.pop()
            diff = x - borrow
            if diff < 0:
                d = diff + base
                new_borrow = 1
            else:
                d = diff
                new_borrow = 0
            if not (not rem and d == 0 and acc):
                acc.insert(0, d)
            if work:
                work.append(SEMI)
            work.extend([x, MINUS, borrow, EQ, d, CARRY, new_borrow, SEMI])
            work.extend(rem)
            work.append(PIPE)
            work.extend(acc if acc else [0])
            borrow = new_borrow
        return work + [END]
    raise ValueError(f"Unknown mode: {mode}")


def compare_trace_lsb(a: int, b: int, base: int = 10) -> tuple[list[int], int]:
    """Plain-text right-to-left (LSB->MSB) comparison scan for non-negative integers a, b.

    At each column i from units to MSB, updates running verdict v:
      x < y -> '<', x > y -> '>', x == y -> keep previous v (starting from '~').
    100% strictly causal and aligned by the exact same Shift-Attention pointers as addition!
    """
    da = list(reversed(digits_of(a, base)))
    db = list(reversed(digits_of(b, base)))
    steps = max(len(da), len(db))
    v = SAME
    trace: list[int] = []
    for i in range(steps):
        x = da[i] if i < len(da) else 0
        y = db[i] if i < len(db) else 0
        if x < y:
            v = LT
        elif x > y:
            v = GT
        trace.append(v)
    return trace, v


def compare_answer(a: int, b: int, scratchpad: bool = False, base: int = 10) -> list[int]:
    """Build target answer for comparing any two integers a and b (including negatives!)."""
    verdict = LT if a < b else (SAME if a == b else GT)
    if not scratchpad:
        return [verdict, END]
    if a < 0 and b >= 0:
        return [LT, PIPE, LT, END]
    if a >= 0 and b < 0:
        return [GT, PIPE, GT, END]
    # Same sign (both >= 0 or both < 0): scan magnitudes right-to-left, invert final verdict if both negative
    trace, _ = compare_trace_lsb(abs(a), abs(b), base=base)
    return trace + [PIPE, verdict, END]


def subtraction_answer(a: int, b: int, mode: str = "lsb", base: int = 10) -> list[int]:
    """Build target answer for a - b (handles BOTH a >= b and negative results a < b!).

    In scratchpad modes, uses a strictly causal 2-phase plain-text trace:
      Phase 1: LSB->MSB comparison scan of a vs b (ends with '<', '~', or '>'), followed by ';'
      Sign:    explicit '+' (if a >= b) or '-' (if a < b) global anchor token
      Phase 2: LSB->MSB magnitude difference |a - b| (full column width, zero lookahead), followed by '|'
      Final:   canonical signed MSB answer ('-' prepended iff a < b, leading zeros stripped) + <END>.
    """
    final_toks = signed_digits_of(a - b, base)
    if mode == "direct":
        return final_toks + [END]
    trace, _ = compare_trace_lsb(a, b, base=base)
    sign_tok = MINUS if a < b else PLUS
    da = list(reversed(digits_of(a, base)))
    db = list(reversed(digits_of(b, base)))
    steps = max(len(da), len(db))
    mag = abs(a - b)
    mag_lsb = list(reversed(digits_of(mag, base)))
    if len(mag_lsb) < steps:
        mag_lsb.extend([0] * (steps - len(mag_lsb)))
    return trace + [SEMI, sign_tok] + mag_lsb + [PIPE] + final_toks + [END]


def multiplication_answer(a: int, b: int, mode: str = "lsb", base: int = 10) -> list[int]:
    """Build target answer for a * b (non-negative integers a, b) in strictly causal plain text.

    - mode == "direct": MSB final product + <END>.
    - Scratchpad modes ("lsb" / "cot" / "tape"):
      * If a == 0 or b == 0: 0 | 0 <END>.
      * If b is a single digit (len(b) == 1): rev(a * b) | final <END> (1-pass LSB scan, scales to 20d x 1d!).
      * If b has k >= 2 digits b_0..b_{k-1} (LSB->MSB):
          p_0_lsb ; p_1_lsb + acc_1_lsb ; ... ; p_{k-1}_lsb + acc_{k-1}_lsb | final <END>
        where p_j = a * b_j * base^j is emitted LSB-first (j leading zeros + rev(a * b_j)), and each
        '+ acc_j_lsb' sums the previous LSB accumulator and p_j_lsb via aligned RIGHT(+1) pointers.
    """
    final_toks = digits_of(a * b, base)
    if mode == "direct":
        return final_toks + [END]
    if a == 0 or b == 0:
        return [0, PIPE, 0, END]
    b_lsb = list(reversed(digits_of(b, base)))
    if len(b_lsb) == 1:
        return list(reversed(final_toks)) + [PIPE] + final_toks + [END]
    work: list[int] = []
    acc = a * b_lsb[0]
    work.extend(list(reversed(digits_of(acc, base))))
    for j in range(1, len(b_lsb)):
        pj = a * b_lsb[j]
        pj_lsb = ([0] * j + list(reversed(digits_of(pj, base)))) if pj > 0 else [0] * (j + 1)
        acc += pj * (base ** j)
        acc_lsb = list(reversed(digits_of(acc, base)))
        work.append(SEMI)
        work.extend(pj_lsb)
        work.append(PLUS)
        work.extend(acc_lsb)
    return work + [PIPE] + final_toks + [END]


def division_answer(a: int, b: int, mode: str = "lsb", base: int = 10) -> list[int]:
    """Build target answer for Euclidean division a // b, a % b (a >= 0, b >= 1) in strictly causal plain text.

    Final canonical answer (after '|' when multi-digit): digits(q) , digits(r) <END>.
    - mode == "direct": q , r <END>.
    - 1-digit divisor (1 <= b < base): direct MSB->LSB streaming `q , r <END>`
      (RIGHT(+1) pointer on a + STAY(0) pointer on b + scalar rem in LSTM -> zero redundant 20d copy, scales to 20d/1d!).
    - Multi-digit divisor (b >= base): step-by-step MSB->LSB with explicit causal LSB subtraction:
      `0 r rem` when q_i == 0, and `q_i , cur - prod , rev(rem) r rem` when q_i > 0, ending with `| q , r <END>`
      (eliminates impossible MSB->LSB multi-digit borrow lookahead by reusing LSB subtraction + reversal!).
    """
    if b <= 0:
        raise ValueError("Division by zero is undefined.")
    q, r = divmod(a, b)
    final_toks = digits_of(q, base) + [SEP] + digits_of(r, base)
    if mode == "direct" or b < base:
        return final_toks + [END]
    da = digits_of(a, base)
    rem = 0
    work: list[int] = []
    for idx, d in enumerate(da):
        cur = rem * base + d
        qi, rem = divmod(cur, b)
        if idx > 0:
            work.append(SEMI)
        work.append(qi)
        if qi > 0:
            prod = qi * b
            work.append(SEP)
            work.extend(list(reversed(digits_of(prod, base))))
            work.append(SEP)
            work.extend(digits_of(cur, base))
            work.append(MINUS)
            work.extend(digits_of(prod, base))
            work.append(SEP)
            work.extend(list(reversed(digits_of(rem, base))))
        work.append(CARRY)
        work.extend(digits_of(rem, base))
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Step 7: Boolean Logic & Set Theory helpers (zero-leakage & OOD-scalable)
# ---------------------------------------------------------------------------

def logic_split(expr_toks: list[int]) -> str:
    """Deterministic SHA-256 partition for Boolean formulas (formulas with <=1 op stay in all splits)."""
    op_cnt = sum(1 for t in expr_toks if t in (NOT, AND, OR, IMPLIES))
    if op_cnt <= 1:
        return "train"
    key = "logic:" + ",".join(str(t) for t in expr_toks)
    byte = hashlib.sha256(key.encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def set_pair_split(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> str:
    """Order-invariant deterministic SHA-256 partition for unordered pairs of sets {A, B}."""
    sa, sb = tuple(sorted(set(a))), tuple(sorted(set(b)))
    if len(sa) + len(sb) <= 2:
        return "train"
    lo, hi = (sa, sb) if sa <= sb else (sb, sa)
    byte = hashlib.sha256(f"setpair:{lo}:{hi}".encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def _apply_bin_logic(op: int, lhs: int, rhs: int) -> int:
    a, b = (lhs == TRUE), (rhs == TRUE)
    if op == AND:
        return TRUE if (a and b) else FALSE
    if op == OR:
        return TRUE if (a or b) else FALSE
    if op == IMPLIES:
        return TRUE if ((not a) or b) else FALSE
    raise ValueError(f"Unknown binary logic op: {op}")


def make_logic_expr(rng: random.Random, n_ops: int) -> list[int]:
    """Generate a well-parenthesized random Boolean formula with exactly `n_ops` operators."""
    if n_ops <= 0:
        return [TRUE if rng.random() < 0.5 else FALSE]
    if n_ops == 1:
        if rng.random() < 0.25:
            return [NOT, TRUE if rng.random() < 0.5 else FALSE]
        a = TRUE if rng.random() < 0.5 else FALSE
        b = TRUE if rng.random() < 0.5 else FALSE
        op = rng.choice((AND, OR, IMPLIES))
        return [a, op, b]
    if rng.random() < 0.28:
        sub = make_logic_expr(rng, n_ops - 1)
        return [NOT, LPAREN] + sub + [RPAREN]
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = (n_ops - 1) - left_ops
    left = make_logic_expr(rng, left_ops)
    right = make_logic_expr(rng, right_ops)
    if len(left) > 1:
        left = [LPAREN] + left + [RPAREN]
    if len(right) > 1:
        right = [LPAREN] + right + [RPAREN]
    op = rng.choice((AND, OR, IMPLIES))
    return left + [op] + right


def make_sensitive_logic_expr(rng: random.Random, n_ops: int, target: bool | None = None) -> list[int]:
    """Generate a sensitivity-1 adversarial Boolean formula with `n_ops` operators where flipping ANY
    single leaf flips the root truth value (ZERO short-circuiting possible!).

    Construction invariants:
      - target == True:  AND(True, True) or NOT(False)
      - target == False: OR(False, False), IMPLIES(True, False), or NOT(True)
    """
    if target is None:
        target = rng.random() < 0.5
    if n_ops <= 0:
        return [TRUE if target else FALSE]
    if n_ops == 1:
        if rng.random() < 0.25:
            return [NOT, FALSE if target else TRUE]
        if target:
            return [TRUE, AND, TRUE]
        if rng.random() < 0.5:
            return [FALSE, OR, FALSE]
        return [TRUE, IMPLIES, FALSE]
    if rng.random() < 0.22:
        sub = make_sensitive_logic_expr(rng, n_ops - 1, target=(not target))
        return [NOT, LPAREN] + sub + [RPAREN]
    # Keep trees reasonably balanced so depth stays O(log n_ops)
    lo_l = max(0, (n_ops - 1) // 3)
    hi_l = max(lo_l, (n_ops - 1) - lo_l)
    left_ops = rng.randint(lo_l, hi_l)
    right_ops = (n_ops - 1) - left_ops
    if target:
        op, t_l, t_r = AND, True, True
    elif rng.random() < 0.5:
        op, t_l, t_r = OR, False, False
    else:
        op, t_l, t_r = IMPLIES, True, False
    left = make_sensitive_logic_expr(rng, left_ops, target=t_l)
    right = make_sensitive_logic_expr(rng, right_ops, target=t_r)
    if len(left) > 1:
        left = [LPAREN] + left + [RPAREN]
    if len(right) > 1:
        right = [LPAREN] + right + [RPAREN]
    return left + [op] + right


def logic_answer(expr_toks: list[int], mode: str = "lsb") -> list[int]:
    """Evaluate a Boolean formula via O(N) parallel innermost-layer plain-text reduction.

    In each left-to-right scan, reduces EVERY atomic redex simultaneously (`( non X )`, `non X`,
    `( X op Y )`, redundant `( X )`, or top-level `X op Y`), shrinking tree depth by 1 per pass
    (O(log N) passes -> O(N) total trace length instead of O(N^2)!).
    """
    cur = list(expr_toks)
    steps: list[list[int]] = []
    for _ in range(64):
        if len(cur) == 1 and cur[0] in (TRUE, FALSE):
            break
        nxt: list[int] = []
        i, n = 0, len(cur)
        changed = False
        while i < n:
            if (i + 3 < n and cur[i] == LPAREN and cur[i + 1] == NOT
                    and cur[i + 2] in (TRUE, FALSE) and cur[i + 3] == RPAREN):
                nxt.append(FALSE if cur[i + 2] == TRUE else TRUE)
                i += 4
                changed = True
            elif i + 1 < n and cur[i] == NOT and cur[i + 1] in (TRUE, FALSE):
                nxt.append(FALSE if cur[i + 1] == TRUE else TRUE)
                i += 2
                changed = True
            elif (i + 4 < n and cur[i] == LPAREN and cur[i + 1] in (TRUE, FALSE)
                    and cur[i + 2] in (AND, OR, IMPLIES)
                    and cur[i + 3] in (TRUE, FALSE) and cur[i + 4] == RPAREN):
                nxt.append(_apply_bin_logic(cur[i + 2], cur[i + 1], cur[i + 3]))
                i += 5
                changed = True
            elif i + 2 < n and cur[i] == LPAREN and cur[i + 1] in (TRUE, FALSE) and cur[i + 2] == RPAREN:
                nxt.append(cur[i + 1])
                i += 3
                changed = True
            else:
                nxt.append(cur[i])
                i += 1
        if not changed and len(cur) == 3 and cur[0] in (TRUE, FALSE) and cur[1] in (AND, OR, IMPLIES) and cur[2] in (TRUE, FALSE):
            nxt = [_apply_bin_logic(cur[1], cur[0], cur[2])]
            changed = True
        if not changed:
            raise ValueError(f"Cannot reduce Boolean formula: {expr_toks}")
        cur = nxt
        if len(cur) > 1:
            steps.append(list(cur))
    if len(cur) != 1 or cur[0] not in (TRUE, FALSE):
        raise ValueError(f"Malformed Boolean formula: {expr_toks}")
    final_val = cur[0]
    if mode == "direct":
        return [final_val, END]
    work: list[int] = []
    for idx, st in enumerate(steps):
        if idx > 0:
            work.append(SEMI)
        work.extend(st)
    return work + [PIPE, final_val, END]


def _sample_set_elems(rng: random.Random, lo_sz: int, hi_sz: int, universe: int = 30,
                      sorted_out: bool = True) -> list[int]:
    sz = rng.randint(lo_sz, min(hi_sz, universe))
    elems = rng.sample(range(universe), sz)
    if sorted_out:
        elems.sort()
    return elems


# ---------------------------------------------------------------------------
# Step 8: Symbolic Variables, Linear Algebra & Multi-Hop Deduction (zero-leakage)
# ---------------------------------------------------------------------------

def algebra_split(kind: str, a: int, op: str, b: int, v_or_c: int) -> str:
    """Deterministic SHA-256 partition for Step 8 algebraic expressions & linear equations."""
    key = f"alg:{kind}:{a}:{op}:{b}:{v_or_c}"
    byte = hashlib.sha256(key.encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def _norm_rule(rule: tuple) -> tuple[tuple[int, ...], int]:
    """Normalize either `(u, v)` or `((u, w), v)` into `(premises_tuple, conclusion)`."""
    prems, concl = rule
    if isinstance(prems, int):
        return (prems,), concl
    return tuple(prems), concl


def deduci_split(rules: list[tuple], facts: list[int], target: int) -> str:
    """Deterministic SHA-256 partition for Step 8/10 deduction & Horn graphs (order-invariant on rules)."""
    if len(rules) <= 1:
        return "train"
    canon_rules = tuple(sorted((tuple(sorted(p)), v) for p, v in (_norm_rule(r) for r in rules)))
    canon = (canon_rules, tuple(sorted(facts)), target)
    byte = hashlib.sha256(f"deduci:{canon}".encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def _encode_affine_x(a: int, op: str | None, b: int, order: str = "ax") -> list[int]:
    """Encode linear side `a*x +/- b` or `b + a*x` (`order='bx'` only when `op == '+'`)."""
    ax = (digits_of(a) + [STAR, VAR_X]) if a != 1 else [VAR_X]
    if op is None:
        return ax
    if order == "bx" and op == "+":
        return digits_of(b) + [PLUS] + ax
    return ax + ([PLUS] if op == "+" else [MINUS]) + digits_of(b)


def _signed_fraction_tokens(num: int, den: int) -> list[int]:
    """Encode reduced signed rational `num / den` (`-p / q` or `-k` or `k` or `p / q`)."""
    if den < 0:
        num, den = -num, -den
    g = math.gcd(abs(num), den)
    n, d = num // g, den // g
    if d == 1:
        return signed_digits_of(n)
    prefix = [MINUS] if n < 0 else []
    return prefix + digits_of(abs(n)) + [SLASH] + digits_of(d)


def valuta_prompt(a: int, op: str | None, b: int, v: int, order: str = "ax") -> list[int]:
    """Encode `valuta [a *] x [+/- b] ; x ~ v =` or `valuta b + [a *] x ; x ~ v =`."""
    expr = _encode_affine_x(a, op, b, order=order)
    return [EVAL_CMD] + expr + [SEMI, VAR_X, SAME] + digits_of(v) + [EQ]


def valuta_answer(a: int, op: str | None, b: int, v: int, mode: str = "lsb", order: str = "ax") -> list[int]:
    """Subroutine-compositional plain-text substitution + primitive command calls for `valuta`.

    When `order == 'bx'` (`b + a*x`), emits an explicit canonical normalization step `a*x + b ;`
    before invoking the exact same arithmetic subroutines (`moltiplica`, `somma`, `sottrai`).
    """
    p = a * v
    res = p + b if op == "+" else (p - b if op == "-" else p)
    final_toks = signed_digits_of(res)
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    if order == "bx" and op == "+":
        work.extend(_encode_affine_x(a, "+", b, order="ax") + [SEMI])
    # Step 1: if coefficient a != 1, invoke `moltiplica v , a` (multi-digit v FIRST -> matches 20x1=81% circuit!)
    if a != 1:
        p_lsb = list(reversed(digits_of(p)))
        work.extend([MUL] + digits_of(v) + [SEP] + digits_of(a) + [SEMI] + p_lsb)
        if op is None:
            return work + [PIPE] + final_toks + [END]
        work.extend([SEP] + digits_of(p) + [SEMI])
    # Step 2: invoke primitive `somma` or `sottrai` with exact LSB scratchpad
    if op == "+":
        work.extend([SUM] + digits_of(p) + [SEP] + digits_of(b) + [SEMI] + list(reversed(digits_of(res))))
        return work + [PIPE] + final_toks + [END]
    if op == "-":
        work.extend([SUB] + digits_of(p) + [SEP] + digits_of(b) + [SEMI])
        return work + subtraction_answer(p, b, mode=mode)
    return work + [PIPE] + final_toks + [END]


def risolvi_prompt(a: int, op: str | None, b: int, c: int,
                   swap: bool = False, order: str = "ax") -> list[int]:
    """Encode 1-sided linear equation in canonical, swapped (`c ~ lhs`), or reordered (`b + a*x ~ c`) form."""
    lhs = _encode_affine_x(a, op, b, order=order)
    rhs = digits_of(c)
    if swap:
        return [SOLVE_CMD] + rhs + [SAME] + lhs + [EQ]
    return [SOLVE_CMD] + lhs + [SAME] + rhs + [EQ]


def _append_div_or_frac_work(work: list[int], rhs: int, a: int) -> None:
    """Always run `dividi |rhs| , a ; q , r` FIRST so the network NEVER guesses divisibility mentally!
    Only when `r != 0` is visible on the tape does it invoke `frazione |rhs| / a ; mcd ...`."""
    mag = abs(rhs)
    q, r = divmod(mag, a)
    work.extend([DIV] + digits_of(mag) + [SEP] + digits_of(a) + [SEMI] + digits_of(q) + [SEP] + digits_of(r))
    if r != 0:
        g = math.gcd(mag, a)
        work.extend(
            [SEMI, FRAC_CMD] + digits_of(mag) + [SLASH] + digits_of(a) + [SEMI]
            + [GCD_CMD] + digits_of(mag) + [SEP] + digits_of(a) + [SEMI]
            + _gcd_euclid_work(mag, a) + [SEMI] + digits_of(g)
        )


def risolvi_answer(a: int, op: str | None, b: int, c: int, mode: str = "lsb",
                   swap: bool = False, order: str = "ax") -> list[int]:
    """General subroutine-compositional trace for 1-sided linear equations `[a *] x [+/- b] ~ c`
    (also supporting swapped `c ~ lhs`, reordered `b + a*x`, negative roots for any `a >= 1`,
    and reduced rational roots `p / q` via `frazione`).
    """
    rhs = c - b if op == "+" else (c + b if op == "-" else c)
    if a <= 0:
        raise ValueError(f"Invalid coefficient a={a}")
    final_toks = _signed_fraction_tokens(rhs, a)
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    if swap or (order == "bx" and op == "+"):
        work.extend(_encode_affine_x(a, op, b, order="ax") + [SAME] + digits_of(c) + [SEMI])
    if op == "+":
        work.extend([SUB] + digits_of(c) + [SEP] + digits_of(b) + [SEMI])
        if a == 1:
            return work + subtraction_answer(c, b, mode=mode)
        mag = abs(rhs)
        if rhs < 0:
            work.append(MINUS)
        work.extend(list(reversed(digits_of(mag))) + [SEP] + signed_digits_of(rhs) + [SEMI])
    elif op == "-":
        work.extend([SUM] + digits_of(c) + [SEP] + digits_of(b) + [SEMI])
        if a == 1:
            return work + list(reversed(digits_of(rhs))) + [PIPE] + final_toks + [END]
        work.extend(list(reversed(digits_of(rhs))) + [SEP] + digits_of(rhs) + [SEMI])
    elif a == 1:
        return work + digits_of(rhs) + [PIPE] + final_toks + [END]
    _append_div_or_frac_work(work, rhs, a)
    return work + [PIPE] + final_toks + [END]


def risolvi2_prompt(a: int, op_l: str | None, b: int, c_x: int, op_r: str | None, d: int,
                    order_l: str = "ax", order_r: str = "ax") -> list[int]:
    """Encode 2-sided linear equation supporting both `a > c_x` and `a < c_x`, optional missing constants,
    and reordered `b + a*x` terms on either side."""
    lhs = _encode_affine_x(a, op_l, b, order=order_l)
    rhs = _encode_affine_x(c_x, op_r, d, order=order_r)
    return [SOLVE_CMD] + lhs + [SAME] + rhs + [EQ]


def risolvi2_answer(a: int, op_l: str | None, b: int, c_x: int, op_r: str | None, d: int,
                    mode: str = "lsb", order_l: str = "ax", order_r: str = "ax") -> list[int]:
    """General subroutine-compositional trace for 2-sided linear equations `a*x +/- b ~ c_x*x +/- d`.
    Supports `a < c_x` (explicit side-swap canonicalization), `b + a*x` term reordering,
    missing constants on either side, negative roots, and reduced rational roots.
    """
    if a == c_x:
        raise ValueError(f"Degenerate 2-sided equation with a == c_x == {a}")
    needs_norm = (a < c_x) or (order_l == "bx" and op_l == "+") or (order_r == "bx" and op_r == "+")
    if a < c_x:
        a, op_l, b, c_x, op_r, d = c_x, op_r, d, a, op_l, b
    da = a - c_x
    lhs_const = b if op_l == "+" else (-b if op_l == "-" else 0)
    rhs_const = d if op_r == "+" else (-d if op_r == "-" else 0)
    rhs = rhs_const - lhs_const
    final_toks = _signed_fraction_tokens(rhs, da)
    if mode == "direct":
        return final_toks + [END]
    work: list[int] = []
    if needs_norm:
        work.extend(_encode_affine_x(a, op_l, b, order="ax") + [SAME] + _encode_affine_x(c_x, op_r, d, order="ax") + [SEMI])
    # Step 1: combine x coefficients via `sottrai a , c_x`
    work.extend([SUB] + digits_of(a) + [SEP] + digits_of(c_x) + [SEMI] + digits_of(da) + [SEMI])
    # Step 2: combine constants using exact LSB primitive `sottrai` / `somma`
    mag = abs(rhs)
    rev_signed = ([MINUS] if rhs < 0 else []) + list(reversed(digits_of(mag)))
    if op_l == "+" and op_r == "+":
        work.extend([SUB] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_signed + [SEP] + signed_digits_of(rhs) + [SEMI])
    elif op_l == "+" and op_r == "-":
        work.extend([SUM] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_signed + [SEP] + signed_digits_of(rhs) + [SEMI])
    elif op_l == "-" and op_r == "+":
        work.extend([SUM] + digits_of(d) + [SEP] + digits_of(b) + [SEMI] + rev_signed + [SEP] + signed_digits_of(rhs) + [SEMI])
    elif op_l == "-" and op_r == "-":
        work.extend([SUB] + digits_of(b) + [SEP] + digits_of(d) + [SEMI] + rev_signed + [SEP] + signed_digits_of(rhs) + [SEMI])
    else:
        # At least one side has no constant: rhs = rhs_const - lhs_const directly!
        work.extend(signed_digits_of(rhs) + [SEMI])
    # Step 3: divide or reduce fraction if da > 1
    if da > 1:
        _append_div_or_frac_work(work, rhs, da)
    return work + [PIPE] + final_toks + [END]


def risolvi_parens_prompt(k: int, a: int, op_in: str, b: int,
                          op_out: str | None, d: int, c: int,
                          swap: bool = False) -> list[int]:
    """Encode parenthesized linear equation `risolvi k * ( [a *] x +/- b ) [+/- d] ~ c =` (or swapped)."""
    inner = _encode_affine_x(a, op_in, b, order="ax")
    lhs = digits_of(k) + [STAR, LPAREN] + inner + [RPAREN]
    if op_out == "+":
        lhs.extend([PLUS] + digits_of(d))
    elif op_out == "-":
        lhs.extend([MINUS] + digits_of(d))
    rhs = digits_of(c)
    return ([SOLVE_CMD] + rhs + [SAME] + lhs + [EQ]) if swap else ([SOLVE_CMD] + lhs + [SAME] + rhs + [EQ])


def risolvi_parens_answer(k: int, a: int, op_in: str, b: int,
                          op_out: str | None, d: int, c: int,
                          mode: str = "lsb", swap: bool = False) -> list[int]:
    """Cross-domain compositional trace: explicitly expands `k * (a*x +/- b)` via LSB `moltiplica`,
    combines `+/- d` via LSB `somma`/`sottrai`, emits canonical linear equation, then delegates to `risolvi_answer`!
    """
    ka = k * a
    kb_signed = (k * b) if op_in == "+" else -(k * b)
    d_signed = d if op_out == "+" else (-d if op_out == "-" else 0)
    b_tot = kb_signed + d_signed
    op_tot = "+" if b_tot > 0 else ("-" if b_tot < 0 else None)
    b_mag = abs(b_tot)
    if mode == "direct":
        return risolvi_answer(ka, op_tot, b_mag, c, mode="direct")

    work: list[int] = []
    if a > 1:
        work.extend([MUL] + digits_of(a) + [SEP] + digits_of(k) + [SEMI]
                    + _mul_partial_work(a, k) + [SEP] + digits_of(ka) + [SEMI])
    work.extend([MUL] + digits_of(b) + [SEP] + digits_of(k) + [SEMI]
                + _mul_partial_work(b, k) + [SEP] + digits_of(k * b) + [SEMI])
    if op_out is not None:
        mag_bt = abs(b_tot)
        rev_bt = ([MINUS] if b_tot < 0 else []) + list(reversed(digits_of(mag_bt)))
        if (kb_signed >= 0 and d_signed >= 0) or (kb_signed < 0 and d_signed < 0):
            work.extend([SUM] + digits_of(abs(kb_signed)) + [SEP] + digits_of(abs(d_signed)) + [SEMI]
                        + rev_bt + [SEP] + signed_digits_of(b_tot) + [SEMI])
        elif kb_signed >= 0 and d_signed < 0:
            work.extend([SUB] + digits_of(kb_signed) + [SEP] + digits_of(d) + [SEMI]
                        + rev_bt + [SEP] + signed_digits_of(b_tot) + [SEMI])
        else:
            work.extend([SUB] + digits_of(d) + [SEP] + digits_of(abs(kb_signed)) + [SEMI]
                        + rev_bt + [SEP] + signed_digits_of(b_tot) + [SEMI])
    # Emit normalized linear equation, then delegate directly to canonical `risolvi_answer`!
    work.extend(_encode_affine_x(ka, op_tot, b_mag, order="ax") + [SAME] + digits_of(c) + [SEMI])
    return work + risolvi_answer(ka, op_tot, b_mag, c, mode=mode)


TRAIN_MAX_QUAD_ROOT = 12


def risolvi_quad_prompt(a: int, b: int, c: int, rhs: int = 0, swap: bool = False) -> list[int]:
    """Encode quadratic equation `a*x^2 +/- b*x +/- c ~ rhs` (or swapped `rhs ~ ...`)."""
    from neurosleep.tasks_compositional import format_quadratic_tokens
    lhs = format_quadratic_tokens(a, b, c)
    rhs_t = signed_digits_of(rhs)
    return ([SOLVE_CMD] + rhs_t + [SAME] + lhs + [EQ]) if swap else ([SOLVE_CMD] + lhs + [SAME] + rhs_t + [EQ])


def risolvi_quad_answer(a: int, b: int, c: int, rhs: int = 0,
                        mode: str = "lsb", swap: bool = False) -> list[int]:
    """100% LSB-causal quadratic equation trace via discriminant `Delta = B^2 - 4*A*C`, `radice Delta`,
    and `_append_div_or_frac_work` -> ascending roots `r1 , r2`, single root `r` (Delta==0), or `insodd` (Delta<0).
    """
    from neurosleep.tasks_advanced import _mul_partial_work
    A = a
    B = b
    C = c - rhs
    if A < 0:
        A, B, C = -A, -B, -C
    delta = B * B - 4 * A * C
    if delta < 0:
        final_toks = [UNSAT]
    elif delta == 0:
        final_toks = _signed_fraction_tokens(-B, 2 * A)
    else:
        s = math.isqrt(delta)
        if s * s != delta:
            raise ValueError(f"Non-square discriminant {delta} in quadratic ({A}, {B}, {C})")
        final_toks = _signed_fraction_tokens(-B - s, 2 * A) + [SEP] + _signed_fraction_tokens(-B + s, 2 * A)
    if mode == "direct":
        return final_toks + [END]

    work: list[int] = []
    if rhs != 0:
        rev_c = ([MINUS] if C < 0 else []) + list(reversed(digits_of(abs(C))))
        work.extend([SUB] + signed_digits_of(c) + [SEP] + signed_digits_of(rhs)
                    + [SEMI] + rev_c + [SEP] + signed_digits_of(C) + [SEMI])
    b_abs = abs(B)
    b2 = B * B
    if b_abs > 1:
        work.extend([MUL] + digits_of(b_abs) + [SEP] + digits_of(b_abs) + [SEMI]
                    + _mul_partial_work(b_abs, b_abs) + [SEP] + digits_of(b2) + [SEMI])
    else:
        work.extend(digits_of(b2) + [SEMI])
    ac_abs = A * abs(C)
    four_ac_abs = 4 * ac_abs
    four_ac = 4 * A * C
    if A > 1 and abs(C) > 1:
        work.extend([MUL] + digits_of(A) + [SEP] + digits_of(abs(C)) + [SEMI]
                    + _mul_partial_work(A, abs(C)) + [SEP] + digits_of(ac_abs) + [SEMI])
    if ac_abs > 0:
        work.extend([MUL] + digits_of(4) + [SEP] + digits_of(ac_abs) + [SEMI]
                    + _mul_partial_work(4, ac_abs) + [SEP] + signed_digits_of(four_ac) + [SEMI])
    else:
        work.extend([0, SEMI])
    rev_d = ([MINUS] if delta < 0 else []) + list(reversed(digits_of(abs(delta))))
    if four_ac >= 0:
        work.extend([SUB] + digits_of(b2) + [SEP] + digits_of(four_ac_abs) + [SEMI]
                    + rev_d + [SEP] + signed_digits_of(delta))
    else:
        work.extend([SUM] + digits_of(b2) + [SEP] + digits_of(four_ac_abs) + [SEMI]
                    + rev_d + [SEP] + signed_digits_of(delta))
    if delta < 0:
        return work + [PIPE] + final_toks + [END]

    s = math.isqrt(delta)
    two_a = 2 * A
    work.extend([SEMI, SQRT_CMD] + digits_of(delta) + [SEMI] + digits_of(s) + [SEMI] + digits_of(two_a))
    if s == 0:
        work.append(SEMI)
        _append_div_or_frac_work(work, -B, two_a)
        return work + [PIPE] + final_toks + [END]

    num1 = -B - s
    num2 = -B + s
    rev_n1 = ([MINUS] if num1 < 0 else []) + list(reversed(digits_of(abs(num1))))
    rev_n2 = ([MINUS] if num2 < 0 else []) + list(reversed(digits_of(abs(num2))))
    work.extend([SEMI, SUB] + signed_digits_of(-B) + [SEP] + digits_of(s) + [SEMI]
                + rev_n1 + [SEP] + signed_digits_of(num1) + [SEMI])
    _append_div_or_frac_work(work, num1, two_a)
    work.extend([SEMI, SUM] + signed_digits_of(-B) + [SEP] + digits_of(s) + [SEMI]
                + rev_n2 + [SEP] + signed_digits_of(num2) + [SEMI])
    _append_div_or_frac_work(work, num2, two_a)
    return work + [PIPE] + final_toks + [END]


def _encode_rule(rule: tuple) -> list[int]:
    prems, concl = _norm_rule(rule)
    out: list[int] = []
    for idx, p in enumerate(prems):
        if idx > 0:
            out.append(AND)
        out.append(p)
    out.extend([IMPLIES, concl])
    return out


def deduci_prompt(rules: list[tuple], facts: list[int], target: int) -> list[int]:
    """Encode `deduci r1 ; ... ; f1 [, f2] ? target =` supporting 1-premise & 2-premise Horn rules (`a e b implica c`)."""
    out: list[int] = [DEDUCE_CMD]
    for idx, r in enumerate(rules):
        if idx > 0:
            out.append(SEMI)
        out.extend(_encode_rule(r))
    out.append(SEMI)
    for idx, f in enumerate(facts):
        if idx > 0:
            out.append(SEP)
        out.append(f)
    out.extend([QMARK, target, EQ])
    return out


def deduci_answer(rules: list[tuple], facts: list[int], target: int, mode: str = "lsb") -> list[int]:
    """Deterministic forward-chaining Modus Ponens / Horn-clause trace over `rules` starting from `facts`."""
    norm_rules = [_norm_rule(r) for r in rules]
    known = set(facts)
    fired: list[tuple[tuple[int, ...], int]] = []
    for _ in range(len(norm_rules) + 2):
        if target in known:
            break
        progressed = False
        for prems, concl in norm_rules:
            if all(p in known for p in prems) and concl not in known:
                known.add(concl)
                fired.append((prems, concl))
                progressed = True
                break
        if not progressed:
            break
    verdict = YES if target in known else NO
    if mode == "direct":
        return [verdict, END]
    if not fired:
        return [EMPTY, PIPE, verdict, END]
    work: list[int] = []
    for idx, r in enumerate(fired):
        if idx > 0:
            work.append(SEMI)
        work.extend(_encode_rule(r))
    return work + [PIPE, verdict, END]


def make_horn_deduci_instance(rng: random.Random, n_steps: int, n_distractors: int = 1,
                              reachable: bool = True) -> tuple[list[tuple[tuple[int, ...], int]], list[int], int]:
    """Build a shuffled Horn-clause DAG mixing 1-premise (`a implica b`) and 2-premise (`a e b implica c`) rules.

    When `reachable=False`, builds an adversarial negative DAG where `target` STILL appears as a rule
    conclusion, but ONE required premise of an active Horn rule is missing (impossible to shortcut!).
    """
    syms = list(DEDUCE_SYM_IDS)
    rng.shuffle(syms)
    n_nodes = min(n_steps + 2, len(syms))
    nodes = syms[:n_nodes]
    extra = syms[n_nodes:]
    facts = [nodes[0], nodes[1]]
    derived = list(facts)
    rules: list[tuple[tuple[int, ...], int]] = []
    for idx in range(2, n_nodes):
        nxt = nodes[idx]
        if idx == 2 or rng.random() < 0.65:
            # 2-premise Horn rule requiring the latest derived symbol + another known symbol
            p1 = derived[-1]
            p2 = rng.choice(derived[:-1])
            if rng.random() < 0.5:
                p1, p2 = p2, p1
            rules.append(((p1, p2), nxt))
        else:
            rules.append(((derived[-1],), nxt))
        derived.append(nxt)
    target = derived[-1]

    if not reachable:
        # Adversarial break: replace one premise of a middle/late Horn rule with an underivable symbol!
        horn_idxs = [i for i, (ps, _) in enumerate(rules) if len(ps) == 2]
        if extra and horn_idxs:
            bi = rng.choice(horn_idxs)
            ps, concl = rules[bi]
            missing = extra[0]
            rules[bi] = ((ps[0], missing), concl) if rng.random() < 0.5 else ((missing, ps[1]), concl)
            # Optionally add a dead-end rule into `missing` so even `missing` has in-degree > 0!
            if len(extra) >= 2:
                rules.append(((extra[1],), missing))
        else:
            # Fallback: drop one initial fact
            facts = [nodes[0]]

    # Add distractor rules that never accidentally derive `target`
    for _ in range(n_distractors):
        if len(extra) >= 2:
            u, v = rng.sample(extra, 2)
            if v != target and ((u,), v) not in rules:
                rules.append(((u,), v))
    rng.shuffle(rules)
    return rules, facts, target


def make_deduci_instance(rng: random.Random, n_hops: int, n_distractors: int = 1,
                         reachable: bool = True) -> tuple[list[tuple[int, int]], list[int], int]:
    """Build a shuffled Modus Ponens deduction graph with `n_hops` chain length and optional distractors."""
    syms = list(DEDUCE_SYM_IDS)
    rng.shuffle(syms)
    chain_len = min(n_hops + 1, len(syms))
    chain = syms[:chain_len]
    extra = syms[chain_len:]
    rules: list[tuple[int, int]] = [(chain[i], chain[i + 1]) for i in range(chain_len - 1)]
    facts = [chain[0]]
    if reachable:
        target = chain[-1]
    else:
        # Either ask for an unreachable extra symbol OR reverse direction (trap: implication is NOT symmetric!)
        if extra and rng.random() < 0.65:
            target = extra[0]
            if len(extra) >= 2 and rng.random() < 0.5:
                rules.append((extra[1], extra[0]))  # dead-end component
        else:
            # Reverse query: start from end of chain (or mid-chain) and ask for chain[0]
            facts = [chain[-1]]
            target = chain[0]
    # Add non-conflicting distractor rules that never break reachability of `target`
    for _ in range(n_distractors):
        if len(extra) >= 2:
            u, v = rng.sample(extra, 2)
            if v != target and (u, v) not in rules:
                rules.append((u, v))
        elif extra and chain_len >= 2:
            u = extra[0]
            v = rng.choice(chain[:-1])
            if (u, v) not in rules and u != target:
                rules.append((u, v))
    rng.shuffle(rules)
    return rules, facts, target


# ---------------------------------------------------------------------------
# Step 9: List/Set Sorting (`ordina`) & Recursive Euclidean GCD (`mcd`)
# ---------------------------------------------------------------------------

def sort_split(elems: list[int]) -> str:
    """Deterministic SHA-256 partition for unsorted lists (invariant to permutation of same multiset)."""
    if len(elems) <= 1:
        return "train"
    key = "sort:" + ",".join(str(x) for x in sorted(elems))
    byte = hashlib.sha256(key.encode("ascii")).digest()[0]
    if byte < 38:
        return "test"
    if byte < 58:
        return "dev"
    return "train"


def sort_answer(elems: list[int], mode: str = "lsb") -> list[int]:
    """Iterative min-extraction selection sort in plain text:
    each step extracts the minimum element `m` and writes the remaining unsorted set `{ ... }`,
    ending with `| { sorted } <END>` (or `| vuoto <END>` for empty input).
    """
    sorted_el = sorted(elems)
    final_toks = encode_set(sorted_el)
    if mode == "direct":
        return final_toks + [END]
    if not elems:
        return [EMPTY, PIPE, EMPTY, END]
    if len(elems) == 1:
        return digits_of(elems[0]) + [PIPE] + final_toks + [END]
    rem = list(elems)
    work: list[int] = []
    step_idx = 0
    while rem:
        m = min(rem)
        rem.remove(m)
        if step_idx > 0:
            work.append(SEMI)
        work.extend(digits_of(m))
        if rem:
            work.append(SEP)
            work.extend(encode_set(rem))
        step_idx += 1
    return work + [PIPE] + final_toks + [END]


def gcd_answer(a: int, b: int, mode: str = "lsb") -> list[int]:
    """Hybrid Subtractive-Euclidean GCD algorithm in plain text (zero 2-digit modulo guessing!):
    - While y >= 10: explicit elementary LSB subtraction `x - y , rev(x-y) , (x-y)` (reuses `sottrai`!)
      then swaps (x, y) so x >= y.
    - Once y < 10 (1-digit!): single 1-digit Euclidean drop `dividi x , y r rem` (reuses `dividi 7/1 = 93.8%`!).
    """
    g = math.gcd(a, b)
    final_toks = digits_of(g)
    if mode == "direct":
        return final_toks + [END]
    x, y = (a, b) if a >= b else (b, a)
    if y == 0:
        return digits_of(x) + [PIPE] + final_toks + [END]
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
        if step_idx > 48:
            break
    return work + [PIPE] + final_toks + [END]


def _sample_operand_widths(rng: random.Random, d_lo: int, d_hi: int, explicit_range: bool) -> tuple[int, int]:
    """Focus training budget on long and strongly asymmetric pairs (while keeping full 1..d_hi coverage)."""
    if explicit_range or d_hi < 5:
        return rng.randint(d_lo, d_hi), rng.randint(d_lo, d_hi)
    r = rng.random()
    if r < 0.25:
        return rng.randint(d_lo, d_hi), rng.randint(d_lo, d_hi)
    if r < 0.72:
        lo_long = max(d_lo, d_hi - 3)
        return rng.randint(lo_long, d_hi), rng.randint(lo_long, d_hi)
    # 28% strongly asymmetric pairs (e.g. 1..2d vs 5..7d in both orders) -> teaches clean delimiter halting!
    short_w = rng.randint(d_lo, min(2, d_hi))
    long_w = rng.randint(max(d_lo, d_hi - 2), d_hi)
    return (short_w, long_w) if rng.random() < 0.5 else (long_w, short_w)


# ---------------------------------------------------------------------------
# Example constructors
# ---------------------------------------------------------------------------

def make_example(task: str, rng: random.Random, cfg: TaskConfig,
                 split: str | None = "train",
                 count_range: tuple[int, int] | None = None,
                 digit_range: tuple[int, int] | None = None,
                 base: int = 10) -> tuple[list[int], list[int]]:
    """Generate one (question, answer) pair for `task`."""
    c_lo, c_hi = count_range if count_range is not None else (0, cfg.max_count)
    d_lo, d_hi = digit_range if digit_range is not None else (1, cfg.max_digits)
    pfx = [BASE8] if base == 8 else []

    if task == "count":
        a = rng.randint(c_lo, c_hi)
        q = pfx + [COUNT] + [OBJ] * a + [EQ]
        if cfg.aloud_count:
            a_toks = touch_and_say(a) + [PIPE] + digits_of(a) + [END]
        else:
            a_toks = digits_of(a) + [END]
        return q, a_toks

    if task == "count_on":
        # Focus start on 1-3 digits (70% 1-2d, 30% 3d) unless an explicit digit_range is requested:
        # gives rich multi-decade counting transitions (20..999) without 180-token padding bloat!
        if digit_range is None:
            s_hi = min(2, d_hi) if rng.random() < 0.70 else min(3, d_hi)
            start = sample_number(rng, d_lo, s_hi, split=split)
        else:
            start = sample_number(rng, d_lo, d_hi, split=split)
        step = rng.randint(c_lo, c_hi)
        q = pfx + [COUNT] + digits_of(start) + [SEP] + [OBJ] * step + [EQ]
        if cfg.aloud_count:
            a_toks = touch_and_say(step, start) + [PIPE] + digits_of(start + step) + [END]
        else:
            a_toks = digits_of(start + step) + [END]
        return q, a_toks

    if task == "show":
        a = rng.randint(c_lo, c_hi)
        q = pfx + [SHOW] + digits_of(a) + [EQ]
        if cfg.aloud_count and a > 0:
            a_toks = touch_and_say(a) + [END]
        else:
            a_toks = ([OBJ] * a if a > 0 else [0]) + [END]
        return q, a_toks

    if task == "show_on":
        if digit_range is None:
            s_hi = min(2, d_hi) if rng.random() < 0.70 else min(3, d_hi)
            start = sample_number(rng, d_lo, s_hi, split=split)
        else:
            start = sample_number(rng, d_lo, d_hi, split=split)
        # 45% multi-decade steps (>=10) so the network cannot cheat by stopping on matching units digit alone!
        if digit_range is None and c_hi >= 12 and rng.random() < 0.45:
            step = rng.randint(10, c_hi)
        else:
            step = rng.randint(c_lo, c_hi)
        target = start + step
        q = pfx + [SHOW] + digits_of(start) + [SEP] + digits_of(target) + [EQ]
        if cfg.aloud_count and step > 0:
            a_toks = touch_and_say(step, start) + [END]
        else:
            a_toks = ([OBJ] * step if step > 0 else digits_of(start)) + [END]
        return q, a_toks

    if task == "next":
        for _ in range(128):
            n = sample_number(rng, d_lo, d_hi, split=split, base=base)
            if rng.random() < 0.35:
                cand = inject_carry_nines(rng, n, 0, base=base)
                if split is None or len(digits_of(cand, base)) == 1 or number_split(cand) == split:
                    n = cand
            if split is None or (n + 1) < 10 or number_split(n + 1) == split:
                break
        q = pfx + [NEXT] + digits_of(n, base) + [EQ]
        return q, increment_answer(n, 0, cfg.mode, base=base)

    if task == "prev":
        for _ in range(128):
            n = sample_number(rng, d_lo, d_hi, split=split, base=base)
            if rng.random() < 0.35:
                cand = inject_carry_nines(rng, n, 0, base=base) + 1
                if len(digits_of(cand, base)) <= d_hi + 1:
                    if split is None or number_split(cand) == split:
                        n = cand
            if n == 0:
                n = 1
            if split is None or (n - 1) < 10 or number_split(n - 1) == split:
                break
        q = pfx + [PREV] + digits_of(n, base) + [EQ]
        return q, decrement_answer(n, cfg.mode, base=base)

    if task == "next_objects":
        a = rng.randint(c_lo, c_hi)
        q = pfx + [NEXT] + [OBJ] * a + [EQ]
        # Direct answer forces mapping objects -> number concept at '='
        return q, digits_of(a + 1) + [END]

    if task == "cmp_objects":
        a = rng.randint(c_lo, c_hi)
        b = a if rng.random() < 0.3 else rng.randint(c_lo, c_hi)
        v = LT if a < b else (SAME if a == b else GT)
        if cfg.cmp_mixed_scratchpad and cfg.aloud_count:
            ca = touch_and_say(a) if a > 0 else [0]
            cb = touch_and_say(b) if b > 0 else [0]
            ans = ca + [SEMI] + cb + [PIPE, v, END]
        else:
            ans = [v, END]
        return pfx + [CMP] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ], ans

    if task == "cmp_digits":
        # 40% overlap with physical object range [0..max_count] (respecting split for >=10!)
        def _ok(val: int) -> bool:
            return split is None or val < 10 or number_split(val) == split

        if base == 10 and rng.random() < 0.25:
            small_pool = [v for v in range(c_lo, c_hi + 1) if _ok(v)] or list(range(c_lo, c_hi + 1))
            a = rng.choice(small_pool)
            r = rng.random()
            if r < 0.25:
                b = a
            elif r < 0.65:
                alts = [a + d for d in (-2, -1, 1, 2) if c_lo <= a + d <= c_hi and _ok(a + d)]
                b = rng.choice(alts) if alts else rng.choice(small_pool)
            else:
                b = rng.choice(small_pool)
        else:
            wa, wb = _sample_operand_widths(rng, d_lo, d_hi, digit_range is not None)
            a = sample_number(rng, wa, wa, split=split, base=base)
            r = rng.random()
            if r < 0.25:
                b = a
            elif r < 0.70:
                b = a
                for _ in range(32):
                    digs = digits_of(a, base)
                    pos = rng.randrange(len(digs))
                    delta = rng.choice((-1, 1))
                    digs[pos] = max(0, min(base - 1, digs[pos] + delta))
                    cand = 0
                    for d in digs:
                        cand = cand * base + d
                    if _ok(cand):
                        b = cand
                        break
            else:
                b = sample_number(rng, wb, wb, split=split, base=base)
        return (
            pfx + [CMP] + digits_of(a, base) + [SEP] + digits_of(b, base) + [EQ],
            compare_answer(a, b, scratchpad=cfg.cmp_scratchpad, base=base),
        )

    if task == "cmp_mixed":
        a = rng.randint(c_lo, c_hi)
        r = rng.random()
        if r < 0.3:
            b = a
        elif r < 0.65:
            alts = [a + d for d in (-2, -1, 1, 2) if c_lo <= a + d <= c_hi]
            b = rng.choice(alts) if alts else rng.randint(c_lo, c_hi)
        else:
            b = rng.randint(c_lo, c_hi)
        row_first = rng.random() < 0.5
        left = [OBJ] * a if row_first else digits_of(a)
        right = digits_of(b) if row_first else [OBJ] * b
        v = LT if a < b else (SAME if a == b else GT)
        if cfg.cmp_mixed_scratchpad and cfg.aloud_count:
            obj_n = a if row_first else b
            cnt = touch_and_say(obj_n) if obj_n > 0 else [0]
            ans = cnt + [PIPE, v, END]
        else:
            ans = [v, END]
        return pfx + [CMP] + left + [SEP] + right + [EQ], ans

    if task == "match":
        a = rng.randint(c_lo, c_hi)
        if rng.random() < 0.5:
            b = a
        else:
            alts = [a + d for d in (-2, -1, 1, 2) if c_lo <= a + d <= c_hi]
            b = rng.choice(alts) if alts else a
        return pfx + [MATCH] + digits_of(a) + [SEP] + [OBJ] * b + [EQ], [YES if a == b else NO, END]

    if task in ("cifra", "valore", "aggiungi"):
        p_hi = digit_range[1] if digit_range is not None else cfg.place_digits
        p_lo = digit_range[0] if digit_range is not None else 1
        n = sample_number(rng, p_lo, p_hi, split=split, base=base)
        width = len(digits_of(n, base))
        max_pos = min(width, len(ROLES))
        pos = rng.randrange(max_pos) if rng.random() < 0.9 else rng.randrange(len(ROLES))
        if task == "aggiungi" and pos < width and rng.random() < 0.35:
            cand = inject_carry_nines(rng, n, pos, base=base)
            if split is None or number_split(cand) == split:
                n = cand
        cmd_id = {"cifra": DIGIT, "valore": VALUE, "aggiungi": ADD_PLACE}[task]
        q = pfx + [cmd_id, ROLE_IDS[pos]] + digits_of(n, base) + [EQ]
        mult = base ** pos
        if task == "cifra":
            ans = digits_of((n // mult) % base, base) + [END]
        elif task == "valore":
            ans = digits_of(((n // mult) % base) * mult, base) + [END]
        else:
            ans = increment_answer(n, pos, cfg.mode, base=base)
        return q, ans

    if task in ("componi", "componi_scambio"):
        p_hi = min(len(ROLES), digit_range[1] if digit_range is not None else cfg.place_digits)
        p_lo = max(1, digit_range[0] if digit_range is not None else 1)
        n = sample_number(rng, p_lo, p_hi, split=split, base=base)
        counts = list(reversed(digits_of(n, base)))
        if task == "componi_scambio":
            avail = [i for i in range(1, len(counts)) if counts[i] > 0]
            if avail:
                idx = rng.choice(avail)
                counts[idx] -= 1
                counts[idx - 1] += base
        groups = list(zip(counts, ROLE_IDS))
        if task == "componi_scambio" and rng.random() < 0.5:
            non_zero = [g for g in groups if g[0] > 0]
            if non_zero:
                groups = non_zero
        rng.shuffle(groups)
        q = pfx + [COMPOSE]
        for cnt, rid in groups:
            q.extend(digits_of(cnt, base))
            q.append(rid)
        q.append(EQ)
        return q, digits_of(n, base) + [END]

    if task == "somma":
        for _ in range(256):
            wa, wb = _sample_operand_widths(rng, d_lo, d_hi, digit_range is not None)
            a = sample_number(rng, wa, wa, split=split, base=base)
            b = sample_number(rng, wb, wb, split=split, base=base)
            # 30% carry-heavy pairs (including both operands ending in 9s) to stress long carry chains
            if rng.random() < 0.30:
                a_cand = inject_carry_nines(rng, a, 0, base=base)
                if split is None or wa == 1 or number_split(a_cand) == split:
                    a = a_cand
                if rng.random() < 0.35:
                    b_cand = inject_carry_nines(rng, b, 0, base=base)
                    if split is None or wb == 1 or number_split(b_cand) == split:
                        b = b_cand
            tot = a + b
            if split is None or (pair_split(a, b) == split and (tot < 10 or number_split(tot) == split)):
                q = pfx + [SUM] + digits_of(a, base) + [SEP] + digits_of(b, base) + [EQ]
                return q, addition_answer(a, b, cfg.mode, base=base)
        raise RuntimeError(f"Could not sample split={split!r} addition in range [{d_lo}, {d_hi}]")

    if task == "somma_mista":
        # Grounding addition in physical objects: ●●● + ●●●●, ●●● + 4, 3 + ●●●● (and small 0..10 sums)
        a = rng.randint(0, min(10, c_hi // 2))
        b = rng.randint(0, min(10, c_hi // 2))
        form = rng.randrange(3)
        left = [OBJ] * a if form in (0, 1) else digits_of(a)
        right = [OBJ] * b if form in (0, 2) else digits_of(b)
        q = pfx + [SUM] + left + [SEP] + right + [EQ]
        # Direct answer on small grounded sums ties physical combining to written sum
        return q, digits_of(a + b) + [END]

    if task == "sottrai":
        for _ in range(256):
            wa, wb = _sample_operand_widths(rng, d_lo, d_hi, digit_range is not None)
            a = sample_number(rng, wa, wa, split=split, base=base)
            b = sample_number(rng, wb, wb, split=split, base=base)
            r = rng.random()
            if r < 0.10:
                # Equal operands -> teaches exact cancellation a - a = 0
                b = a
            elif r < 0.32 and wa >= 2:
                # Borrow-heavy pairs (e.g. ...000 - k) -> stresses multi-digit borrow cascades!
                cand = inject_carry_nines(rng, a, 0, base=base) + 1
                if len(digits_of(cand, base)) <= d_hi and (split is None or number_split(cand) == split):
                    a = cand
                    if rng.random() < 0.45:
                        a, b = b, a  # also exercise borrow cascades when result is negative!
            mag = abs(a - b)
            if split is None or (pair_split(a, b) == split and (mag < 10 or number_split(mag) == split)):
                q = pfx + [SUB] + digits_of(a, base) + [SEP] + digits_of(b, base) + [EQ]
                return q, subtraction_answer(a, b, cfg.mode, base=base)
        raise RuntimeError(f"Could not sample split={split!r} subtraction in range [{d_lo}, {d_hi}]")

    if task == "sottrai_mista":
        # Grounding subtraction & negative results in physical objects (0..10)
        a = rng.randint(0, min(10, c_hi // 2))
        b = rng.randint(0, min(10, c_hi // 2))
        form = rng.randrange(3)
        left = [OBJ] * a if form in (0, 1) else digits_of(a)
        right = [OBJ] * b if form in (0, 2) else digits_of(b)
        q = pfx + [SUB] + left + [SEP] + right + [EQ]
        return q, signed_digits_of(a - b, base) + [END]

    if task == "cmp_signed":
        # Number line below zero: negative vs negative (near-misses & equal) and mixed-sign pairs
        def _ok(val: int) -> bool:
            return split is None or abs(val) < 10 or number_split(abs(val)) == split

        r = rng.random()
        if r < 0.30:
            # Opposite signs: -a vs +b or +a vs -b
            a = max(1, sample_number(rng, d_lo, d_hi, split=split, base=base))
            b = sample_number(rng, d_lo, d_hi, split=split, base=base)
            if rng.random() < 0.5:
                a = -a
            else:
                b = -max(1, b)
        else:
            # Both negative (teaches inverted order on the negative number line: -12 < -7!)
            a_mag = max(1, sample_number(rng, d_lo, d_hi, split=split, base=base))
            r2 = rng.random()
            if r2 < 0.25:
                b_mag = a_mag
            elif r2 < 0.65:
                b_mag = a_mag
                for _ in range(32):
                    digs = digits_of(a_mag, base)
                    pos = rng.randrange(len(digs))
                    digs[pos] = max(0, min(base - 1, digs[pos] + rng.choice((-1, 1))))
                    cand = 0
                    for dg in digs:
                        cand = cand * base + dg
                    if cand > 0 and _ok(cand):
                        b_mag = cand
                        break
            else:
                b_mag = max(1, sample_number(rng, d_lo, d_hi, split=split, base=base))
            a, b = -a_mag, -b_mag
        return (
            pfx + [CMP] + signed_digits_of(a, base) + [SEP] + signed_digits_of(b, base) + [EQ],
            compare_answer(a, b, scratchpad=cfg.cmp_scratchpad, base=base),
        )

    if task == "moltiplica":
        # Balanced curriculum: ~45% N-digit x 1-digit (up to max_digits x 1 for 20d x 1d OOD!),
        # ~10% 1-digit x N-digit (commutativity), ~45% multi-digit (2..4d x 2..3d, zero leakage).
        for _ in range(1024):
            if digit_range is not None:
                wa = rng.randint(d_lo, d_hi)
                wb = rng.randint(d_lo, min(d_hi, 3))
            else:
                r = rng.random()
                if r < 0.38:
                    wa = rng.randint(max(1, d_hi - 5), d_hi) if rng.random() < 0.75 else rng.randint(1, d_hi)
                    wb = 1
                elif r < 0.46:
                    wa = 1
                    wb = rng.randint(2, min(5, d_hi))
                elif r < 0.68:
                    wa = rng.randint(2, min(5, d_hi))
                    wb = 2
                elif r < 0.82:
                    wa = rng.randint(2, min(4, d_hi))
                    wb = min(3, d_hi)
                else:
                    # 18% 2..3d x 4d so the 4th partial-product carry pointer groks cleanly while keeping 4x4 strictly OOD!
                    wa = rng.randint(2, min(3, d_hi))
                    wb = min(4, d_hi)
            a = sample_number(rng, wa, wa, split=split, base=base)
            b = sample_number(rng, wb, wb, split=split, base=base)
            # 15% internal-zero or carry-heavy multipliers/multiplicands
            if rng.random() < 0.15 and wa >= 3:
                a_cand = inject_carry_nines(rng, a, 0, base=base)
                if split is None or number_split(a_cand) == split:
                    a = a_cand
            prod = a * b
            if split is None or (pair_split(a, b) == split and (prod < 10 or number_split(prod) == split)):
                q = pfx + [MUL] + digits_of(a, base) + [SEP] + digits_of(b, base) + [EQ]
                return q, multiplication_answer(a, b, cfg.mode, base=base)
        raise RuntimeError(f"Could not sample split={split!r} multiplication in range [{d_lo}, {d_hi}]")

    if task == "moltiplica_mista":
        # Grounding multiplication in physical object rows: ●●● x ●●●●, ●●● x 4, 3 x ●●●● (0..6 x 0..6)
        a = rng.randint(0, 6)
        b = rng.randint(0, 6)
        form = rng.randrange(3)
        left = [OBJ] * a if form in (0, 1) else digits_of(a)
        right = [OBJ] * b if form in (0, 2) else digits_of(b)
        q = pfx + [MUL] + left + [SEP] + right + [EQ]
        return q, digits_of(a * b) + [END]

    if task == "dividi":
        # Balanced Euclidean division: 55% 1..7d / 1d (scales to 20d / 1d OOD!), 45% 2..5d / 2d (scales to 6-8d / 2d!)
        for _ in range(1024):
            if digit_range is not None:
                wa = rng.randint(d_lo, d_hi)
                wb = rng.randint(d_lo, min(d_hi, 2))
            else:
                if rng.random() < 0.55:
                    wa = rng.randint(max(1, d_hi - 4), d_hi) if rng.random() < 0.75 else rng.randint(1, d_hi)
                    wb = 1
                else:
                    wa = rng.randint(2, min(5, d_hi))
                    wb = 2
            b = sample_number(rng, wb, wb, split=split, base=base)
            if b == 0:
                b = rng.randint(1, base - 1)
            # 20% exact-divisible pairs (r == 0) to reinforce inverse of multiplication
            if rng.random() < 0.20 and wa >= wb:
                q_cand = sample_number(rng, max(1, wa - wb), max(1, wa - wb + 1), split=split, base=base)
                a = q_cand * b
                if len(digits_of(a, base)) > d_hi:
                    a = sample_number(rng, wa, wa, split=split, base=base)
            else:
                a = sample_number(rng, wa, wa, split=split, base=base)
            q_val, r_val = divmod(a, b)
            if split is None or (
                (a < 10 or number_split(a) == split)
                and pair_split(a, b) == split
                and (q_val < 10 or number_split(q_val) == split)
                and (r_val < 10 or number_split(r_val) == split)
            ):
                q_toks = pfx + [DIV] + digits_of(a, base) + [SEP] + digits_of(b, base) + [EQ]
                return q_toks, division_answer(a, b, cfg.mode, base=base)
        raise RuntimeError(f"Could not sample split={split!r} division in range [{d_lo}, {d_hi}]")

    if task == "dividi_mista":
        # Grounding Euclidean division in physical object rows: fair sharing of 0..20 objects into 1..6 groups
        a = rng.randint(0, c_hi)
        b = rng.randint(1, 6)
        form = rng.randrange(3)
        left = [OBJ] * a if form in (0, 1) else digits_of(a)
        right = [OBJ] * b if form in (0, 2) else digits_of(b)
        q_val, r_val = divmod(a, b)
        q_toks = pfx + [DIV] + left + [SEP] + right + [EQ]
        return q_toks, digits_of(q_val) + [SEP] + digits_of(r_val) + [END]

    if task == "logica":
        op_hi = max(cfg.max_logic_ops, 5)
        for _ in range(512):
            n_ops = rng.randint(1, op_hi) if rng.random() < 0.30 else rng.randint(max(2, op_hi - 2), op_hi)
            # 40% sensitivity-1 anti-shortcut trees so the model MUST evaluate every leaf & operator!
            expr = make_sensitive_logic_expr(rng, n_ops) if rng.random() < 0.40 else make_logic_expr(rng, n_ops)
            if split is None or n_ops <= 1 or logic_split(expr) == split:
                return pfx + [LOGIC] + expr + [EQ], logic_answer(expr, cfg.mode)
        raise RuntimeError(f"Could not sample split={split!r} logic formula")

    if task == "appartiene":
        s_hi = max(11, cfg.max_set_size)
        for _ in range(256):
            sz = rng.randint(6, s_hi) if rng.random() < 0.55 else rng.randint(0, s_hi)
            elems = rng.sample(range(100), sz)
            if elems and rng.random() < 0.50:
                x = rng.choice(elems)
            else:
                outside = [v for v in range(100) if v not in elems]
                if elems and rng.random() < 0.55:
                    # Include +/-1 AND +/-10 (same units digit!) near-miss traps across 0..99!
                    near = [e + d for e in elems for d in (-10, -1, 1, 10) if 0 <= e + d < 100 and (e + d) not in elems]
                    x = rng.choice(near) if near else rng.choice(outside)
                else:
                    x = rng.choice(outside)
            if split is None or set_pair_split([x], elems) == split:
                q_toks = pfx + [MEMBER] + digits_of(x) + [SEMI] + encode_set(elems) + [EQ]
                verdict = YES if x in elems else NO
                if cfg.mode == "direct":
                    return q_toks, [verdict, END]
                if not elems:
                    return q_toks, [EMPTY, PIPE, NO, END]
                # Reuse exact < / ~ / > comparator (100%-mastered in confronta!) for every inspected element
                trace: list[int] = []
                for idx, e in enumerate(elems):
                    if idx > 0:
                        trace.append(SEP)
                    rel = LT if e < x else (SAME if e == x else GT)
                    trace.extend(digits_of(e) + [rel] + digits_of(x) + [YES if e == x else NO])
                return q_toks, trace + [PIPE, verdict, END]
        raise RuntimeError(f"Could not sample split={split!r} appartiene")

    if task == "cardinalita":
        # Train on 0..20 over full 0..99 element universe so BOTH 9->10 and 19->20 rollovers generalize to OOD 21..32!
        s_hi = max(20, cfg.max_set_size)
        for _ in range(256):
            sz = rng.randint(10, s_hi) if rng.random() < 0.55 else rng.randint(0, s_hi)
            elems = rng.sample(range(100), sz)
            if split is None or set_pair_split(elems, elems) == split:
                q_toks = pfx + [CARD] + encode_set(elems) + [EQ]
                n = len(elems)
                if cfg.mode == "direct":
                    return q_toks, digits_of(n) + [END]
                if n == 0:
                    return q_toks, [0, PIPE, 0, END]
                trace: list[int] = []
                for k, e in enumerate(elems, start=1):
                    if k > 1:
                        trace.append(SEMI)
                    trace.extend(digits_of(e))
                    trace.append(SEP)
                    trace.extend(digits_of(k))
                return q_toks, trace + [PIPE] + digits_of(n) + [END]
        raise RuntimeError(f"Could not sample split={split!r} cardinalita")

    if task in ("unione", "intersezione", "differenza", "sottoinsieme"):
        s_hi = cfg.max_set_size
        lo_hi = max(1, s_hi - 2)
        for _ in range(512):
            r = rng.random()
            if task == "sottoinsieme" and r < 0.50:
                b_sz = rng.randint(lo_hi, s_hi) if rng.random() < 0.60 else rng.randint(0, s_hi)
                b_el = sorted(rng.sample(range(30), b_sz))
                sub_sz = rng.randint(0, len(b_el))
                a_el = sorted(rng.sample(b_el, sub_sz))
            elif task == "sottoinsieme" and r < 0.80:
                # Near-miss non-subset (only 1 element of A missing from B -> forces checking every element!)
                b_sz = rng.randint(lo_hi, s_hi) if rng.random() < 0.60 else rng.randint(1, s_hi)
                b_el = sorted(rng.sample(range(30), b_sz))
                outside = [v for v in range(30) if v not in b_el]
                sub_sz = rng.randint(0, min(len(b_el), max(0, s_hi - 1)))
                a_el = sorted(rng.sample(b_el, sub_sz) + [rng.choice(outside)])
            elif r < 0.10:
                # Empty set edge case
                a_el = []
                b_el = _sample_set_elems(rng, 0, s_hi, universe=30, sorted_out=True)
                if rng.random() < 0.5:
                    a_el, b_el = b_el, a_el
            elif r < 0.68:
                # Shared-pool overlap so intersections & differences are rich and non-trivial
                pool_sz = rng.randint(max(3, s_hi), min(12, 30))
                pool = rng.sample(range(30), pool_sz)
                a_sz = rng.randint(lo_hi, min(s_hi, pool_sz)) if rng.random() < 0.60 else rng.randint(1, min(s_hi, pool_sz))
                b_sz = rng.randint(lo_hi, min(s_hi, pool_sz)) if rng.random() < 0.60 else rng.randint(1, min(s_hi, pool_sz))
                a_el = sorted(rng.sample(pool, a_sz))
                b_el = sorted(rng.sample(pool, b_sz))
            else:
                a_sz = rng.randint(lo_hi, s_hi) if rng.random() < 0.60 else rng.randint(1, s_hi)
                b_sz = rng.randint(lo_hi, s_hi) if rng.random() < 0.60 else rng.randint(1, s_hi)
                a_el = sorted(rng.sample(range(30), a_sz))
                b_el = sorted(rng.sample(range(30), b_sz))
            if split is None or set_pair_split(a_el, b_el) == split:
                cmd_id = {"unione": UNION, "intersezione": INTERSECT, "differenza": SETDIFF, "sottoinsieme": SUBSET}[task]
                q_toks = pfx + [cmd_id] + encode_set(a_el) + [SEMI] + encode_set(b_el) + [EQ]
                sa, sb = set(a_el), set(b_el)
                if task == "unione":
                    return q_toks, encode_set(sorted(sa | sb)) + [END]
                if cfg.mode == "direct":
                    if task == "intersezione":
                        return q_toks, encode_set(sorted(sa & sb)) + [END]
                    if task == "differenza":
                        return q_toks, encode_set(sorted(sa - sb)) + [END]
                    return q_toks, [YES if sa.issubset(sb) else NO, END]

                # Universal linear 2-pointer sorted merge trace (zero silent skips -> Shift-Attention friendly!)
                # Kept elements in intersezione & differenza are explicitly tagged `+ <elem>` so post-'|' copy is unified!
                i, j = 0, 0
                steps_t: list[list[int]] = []
                if task == "intersezione":
                    if not a_el or not b_el:
                        return q_toks, [EMPTY, PIPE, EMPTY, END]
                    while i < len(a_el) and j < len(b_el):
                        va, vb = a_el[i], b_el[j]
                        if va < vb:
                            steps_t.append(digits_of(va) + [LT] + digits_of(vb))
                            i += 1
                        elif va > vb:
                            steps_t.append(digits_of(va) + [GT] + digits_of(vb))
                            j += 1
                        else:
                            steps_t.append(digits_of(va) + [SAME] + digits_of(vb) + [PLUS] + digits_of(va))
                            i += 1
                            j += 1
                    final_toks = encode_set(sorted(sa & sb))
                elif task == "differenza":
                    if not a_el:
                        return q_toks, [EMPTY, PIPE, EMPTY, END]
                    while i < len(a_el) and j < len(b_el):
                        va, vb = a_el[i], b_el[j]
                        if va < vb:
                            steps_t.append(digits_of(va) + [LT] + digits_of(vb) + [PLUS] + digits_of(va))
                            i += 1
                        elif va > vb:
                            steps_t.append(digits_of(va) + [GT] + digits_of(vb))
                            j += 1
                        else:
                            steps_t.append(digits_of(va) + [SAME] + digits_of(vb))
                            i += 1
                            j += 1
                    while i < len(a_el):
                        steps_t.append([PLUS] + digits_of(a_el[i]))
                        i += 1
                    final_toks = encode_set(sorted(sa - sb))
                else:  # sottoinsieme
                    if not a_el:
                        return q_toks, [EMPTY, PIPE, YES, END]
                    while i < len(a_el) and j < len(b_el):
                        va, vb = a_el[i], b_el[j]
                        if va < vb:
                            steps_t.append(digits_of(va) + [LT] + digits_of(vb) + [NO])
                            i += 1
                        elif va > vb:
                            steps_t.append(digits_of(va) + [GT] + digits_of(vb))
                            j += 1
                        else:
                            steps_t.append(digits_of(va) + [SAME] + digits_of(vb) + [YES])
                            i += 1
                            j += 1
                    while i < len(a_el):
                        steps_t.append(digits_of(a_el[i]) + [NO])
                        i += 1
                    final_toks = [YES if sa.issubset(sb) else NO]

                work: list[int] = []
                for idx, st in enumerate(steps_t):
                    if idx > 0:
                        work.append(SEMI)
                    work.extend(st)
                return q_toks, work + [PIPE] + final_toks + [END]
        raise RuntimeError(f"Could not sample split={split!r} {task}")

    if task == "valuta":
        alg_hi = cfg.max_alg_digits
        for _ in range(512):
            form = rng.choice(("x+b", "x-b", "ax", "ax+b", "ax-b"))
            a = 1 if form in ("x+b", "x-b") else rng.randint(2, 9)
            op = "+" if "+" in form else ("-" if "-" in form else None)
            order = "bx" if (op == "+" and rng.random() < 0.30) else "ax"
            wv = rng.randint(max(1, alg_hi - 2), alg_hi) if rng.random() < 0.65 else rng.randint(1, alg_hi)
            wb = rng.randint(max(1, alg_hi - 2), alg_hi) if rng.random() < 0.65 else rng.randint(1, alg_hi)
            v = sample_number(rng, wv, wv, split=None)
            b = 0 if op is None else sample_number(rng, wb, wb, split=None)
            if split is None or algebra_split("valuta", a, op or "", b, v) == split:
                return pfx + valuta_prompt(a, op, b, v, order=order), valuta_answer(a, op, b, v, mode=cfg.mode, order=order)
        raise RuntimeError(f"Could not sample split={split!r} valuta")

    if task == "risolvi":
        alg_hi = cfg.max_alg_digits
        for _ in range(512):
            r_s15 = rng.random() if cfg.include_step15 else 1.0
            if r_s15 < 0.18:
                # Cross-domain quadratic equation `A*x^2 +/- B*x +/- C ~ rhs` (composes `moltiplica`, `radice`, `dividi`/`frazione`!)
                # Strictly bounded train roots |r| <= TRAIN_MAX_QUAD_ROOT (12) so OOD (13..22) has 0.0% leakage!
                q_mode = rng.random()
                if q_mode < 0.16:
                    # Unsatisfiable (Delta < 0 -> `insodd`): forces genuine discriminant calculation!
                    A = rng.choice((1, 1, 2))
                    B = rng.randint(-8, 8)
                    c_min = (B * B) // (4 * A) + 1
                    C = rng.randint(c_min, c_min + 14)
                    rhs_v = 0 if rng.random() < 0.75 else rng.randint(-8, 8)
                    c_prompt = C + rhs_v
                elif q_mode < 0.32:
                    # Double root (Delta == 0)
                    A = rng.choice((1, 1, 2))
                    r1 = rng.randint(-TRAIN_MAX_QUAD_ROOT, TRAIN_MAX_QUAD_ROOT)
                    if r1 == 0:
                        r1 = rng.choice((-3, 3, 5))
                    B = -2 * A * r1
                    C = A * r1 * r1
                    rhs_v = 0 if rng.random() < 0.75 else rng.randint(-12, 12)
                    c_prompt = C + rhs_v
                elif q_mode < 0.48:
                    # Rational root (A*x - p)*(x - r2) = 0 with A in {2, 3}
                    A = rng.choice((2, 3))
                    p_num = rng.randint(-TRAIN_MAX_QUAD_ROOT, TRAIN_MAX_QUAD_ROOT)
                    if p_num % A == 0:
                        p_num += 1
                    r2 = rng.randint(-TRAIN_MAX_QUAD_ROOT, TRAIN_MAX_QUAD_ROOT)
                    B = -(p_num + A * r2)
                    C = p_num * r2
                    rhs_v = 0 if rng.random() < 0.75 else rng.randint(-12, 12)
                    c_prompt = C + rhs_v
                else:
                    # Two distinct integer roots (monic or A=2)
                    A = rng.choice((1, 1, 1, 2))
                    r1 = rng.randint(-TRAIN_MAX_QUAD_ROOT, TRAIN_MAX_QUAD_ROOT)
                    r2 = rng.randint(-TRAIN_MAX_QUAD_ROOT, TRAIN_MAX_QUAD_ROOT)
                    if r1 == r2:
                        continue
                    B = -A * (r1 + r2)
                    C = A * r1 * r2
                    rhs_v = 0 if rng.random() < 0.75 else rng.randint(-15, 15)
                    c_prompt = C + rhs_v
                if split is None or algebra_split("risolvi_q", A, "q", B + 1000, C + 10000) == split:
                    sw = (rhs_v == 0 and rng.random() < 0.20)
                    return (
                        pfx + risolvi_quad_prompt(A, B, c_prompt, rhs=rhs_v, swap=sw),
                        risolvi_quad_answer(A, B, c_prompt, rhs=rhs_v, mode=cfg.mode, swap=sw),
                    )
                continue
            if r_s15 < 0.36:
                # Cross-domain parenthesized equation `k * ( a*x +/- b ) [+/- d] ~ c` (composes `espandi` + `risolvi`!)
                k = rng.randint(2, 6)
                a_in = rng.randint(1, 3)
                ka = k * a_in
                op_in = rng.choice(("+", "-"))
                b_in = rng.randint(1, 15)
                op_out = rng.choice(("+", "-", None))
                d_out = 0 if op_out is None else rng.randint(1, 20)
                kb_s = (k * b_in) if op_in == "+" else -(k * b_in)
                d_s = d_out if op_out == "+" else (-d_out if op_out == "-" else 0)
                b_tot = kb_s + d_s
                if rng.random() < 0.18:
                    # Rational root
                    rhs_v = rng.randint(1, 60)
                    while rhs_v % ka == 0:
                        rhs_v += 1
                    c_v = rhs_v + b_tot
                else:
                    xv = rng.randint(-12, 35)
                    c_v = ka * xv + b_tot
                if c_v < 0:
                    continue
                if split is None or algebra_split("risolvi_p", k * 10 + a_in, f"{op_in}{op_out or ''}", b_in * 100 + d_out, c_v) == split:
                    sw = rng.random() < 0.30
                    return (
                        pfx + risolvi_parens_prompt(k, a_in, op_in, b_in, op_out, d_out, c_v, swap=sw),
                        risolvi_parens_answer(k, a_in, op_in, b_in, op_out, d_out, c_v, mode=cfg.mode, swap=sw),
                    )
                continue
            if rng.random() < 0.45:
                # General 2-sided linear equation (canonical, a < c_x swapped, reordered b + a*x,
                # missing constants on either side, negative roots, and reduced fractional roots!)
                c_x = rng.randint(1, 5)
                da = rng.randint(1, 9 - c_x)
                a_hi = c_x + da
                kind2 = rng.choice(("++", "++", "-+", "-+", "--", "--", "+-", "+0", "-0", "0+"))
                r_sol = rng.random()
                if r_sol < 0.14 and da >= 2 and kind2 in ("++", "-+", "--"):
                    # Reduced fractional root (small rhs so Euclidean GCD stays crisp)
                    rhs_mag = rng.randint(1, 75)
                    while rhs_mag % da == 0:
                        rhs_mag += 1
                    rhs = -rhs_mag if (kind2 == "++" and rng.random() < 0.30) else rhs_mag
                elif r_sol < 0.34 and kind2 in ("++", "--", "+-", "+0"):
                    # Negative integer root
                    x_mag = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                    if x_mag == 0:
                        x_mag = rng.randint(1, 20)
                    rhs = -da * x_mag
                else:
                    wx = rng.randint(max(1, alg_hi - 2), alg_hi) if rng.random() < 0.65 else rng.randint(1, alg_hi)
                    x_val = sample_number(rng, wx, wx, split=None)
                    rhs = da * x_val
                    if kind2 in ("+-", "+0"):
                        rhs = -max(da, rhs)

                if kind2 == "++":
                    if rhs >= 0:
                        b = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                        d_v = b + rhs
                    else:
                        d_v = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                        b = d_v + abs(rhs)
                    op_l, op_r = "+", "+"
                elif kind2 == "-+":
                    rhs = abs(rhs)
                    b = rng.randint(1, max(1, rhs)) if rhs > 0 else 0
                    d_v = max(0, rhs - b)
                    if b + d_v != rhs:
                        b, d_v = rhs, 0
                    op_l, op_r = "-", "+"
                elif kind2 == "--":
                    if rhs >= 0:
                        d_v = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                        b = d_v + rhs
                    else:
                        b = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                        d_v = b + abs(rhs)
                    op_l, op_r = "-", "-"
                elif kind2 == "+-":
                    rhs_abs = max(da, abs(rhs))
                    b = rng.randint(1, max(1, rhs_abs - 1)) if rhs_abs > 1 else 1
                    d_v = max(0, rhs_abs - b)
                    op_l, op_r = "+", "-"
                elif kind2 == "+0":
                    b, d_v = max(da, abs(rhs)), 0
                    op_l, op_r = "+", None
                elif kind2 == "-0":
                    b, d_v = abs(rhs), 0
                    op_l, op_r = "-", None
                else:  # "0+"
                    b, d_v = 0, abs(rhs)
                    op_l, op_r = None, "+"

                # Key split by canonical (a_hi > c_x) so swapped/reordered forms NEVER leak across splits!
                if split is not None and algebra_split("risolvi2", a_hi * 10 + c_x, kind2, b, d_v) != split:
                    continue
                swap_lr = rng.random() < 0.35
                if swap_lr:
                    a_p, opl_p, b_p, cx_p, opr_p, d_p = c_x, op_r, d_v, a_hi, op_l, b
                else:
                    a_p, opl_p, b_p, cx_p, opr_p, d_p = a_hi, op_l, b, c_x, op_r, d_v
                ord_l = "bx" if (opl_p == "+" and rng.random() < 0.25) else "ax"
                ord_r = "bx" if (opr_p == "+" and rng.random() < 0.25) else "ax"
                return (
                    pfx + risolvi2_prompt(a_p, opl_p, b_p, cx_p, opr_p, d_p, order_l=ord_l, order_r=ord_r),
                    risolvi2_answer(a_p, opl_p, b_p, cx_p, opr_p, d_p, mode=cfg.mode, order_l=ord_l, order_r=ord_r),
                )

            # General 1-sided linear equation (canonical, swapped c ~ lhs, reordered b + a*x,
            # negative roots for any a >= 1, and reduced fractional roots!)
            form = rng.choice(("x+b", "x-b", "ax", "ax+b", "ax-b"))
            a = 1 if form in ("x+b", "x-b") else rng.randint(2, 9)
            op = "+" if "+" in form else ("-" if "-" in form else None)
            wx = rng.randint(max(1, alg_hi - 2), alg_hi) if rng.random() < 0.65 else rng.randint(1, alg_hi)
            wb = rng.randint(max(1, alg_hi - 2), alg_hi) if rng.random() < 0.65 else rng.randint(1, alg_hi)
            r_kind = rng.random()
            if op == "+" and r_kind < 0.25:
                # Negative integer root (for BOTH a == 1 and a >= 2!)
                x_mag = sample_number(rng, 1, max(1, alg_hi - 1), split=None)
                if x_mag == 0:
                    x_mag = rng.randint(1, 25)
                c = sample_number(rng, 1, max(1, wb - 1), split=None)
                b = c + a * x_mag
            elif a >= 2 and r_kind < 0.40:
                # Reduced fractional root p / q (via `frazione` subroutine!)
                rhs_mag = rng.randint(1, 80)
                while rhs_mag % a == 0:
                    rhs_mag += 1
                if op == "+":
                    if rng.random() < 0.25:
                        c = rng.randint(1, 40)
                        b = c + rhs_mag
                    else:
                        b = rng.randint(1, 60)
                        c = b + rhs_mag
                elif op == "-":
                    b = rng.randint(1, max(1, rhs_mag)) if rhs_mag > 1 else 0
                    c = max(0, rhs_mag - b)
                    if c + b != rhs_mag:
                        b, c = 0, rhs_mag
                else:
                    b, c = 0, rhs_mag
            else:
                x_val = sample_number(rng, wx, wx, split=None)
                b = 0 if op is None else sample_number(rng, wb, wb, split=None)
                if op == "-":
                    if a * x_val < b:
                        b = rng.randint(0, a * x_val)
                    c = a * x_val - b
                elif op == "+":
                    c = a * x_val + b
                else:
                    c = a * x_val
            if split is None or algebra_split("risolvi", a, op or "", b, c) == split:
                swap = rng.random() < 0.30
                order = "bx" if (op == "+" and rng.random() < 0.30) else "ax"
                return (
                    pfx + risolvi_prompt(a, op, b, c, swap=swap, order=order),
                    risolvi_answer(a, op, b, c, mode=cfg.mode, swap=swap, order=order),
                )
        raise RuntimeError(f"Could not sample split={split!r} risolvi")

    if task == "deduci":
        hop_hi = cfg.max_deduce_hops
        for _ in range(512):
            n_dist = rng.randint(1, 3)
            reachable = (rng.random() < 0.50)
            if rng.random() < 0.45:
                # Horn-clause DAGs with 2-premise rules `a e b implica c`!
                n_steps = rng.randint(2, hop_hi)
                rules, facts, target = make_horn_deduci_instance(rng, n_steps, n_distractors=n_dist, reachable=reachable)
            else:
                n_hops = rng.randint(max(3, hop_hi - 2), hop_hi) if rng.random() < 0.65 else rng.randint(1, hop_hi)
                rules, facts, target = make_deduci_instance(rng, n_hops, n_distractors=n_dist, reachable=reachable)
            if split is None or deduci_split(rules, facts, target) == split:
                return pfx + deduci_prompt(rules, facts, target), deduci_answer(rules, facts, target, mode=cfg.mode)
        raise RuntimeError(f"Could not sample split={split!r} deduci")

    if task == "ordina":
        s_hi = cfg.max_sort_size
        for _ in range(512):
            sz = rng.randint(max(3, s_hi - 2), s_hi) if rng.random() < 0.65 else rng.randint(0, s_hi)
            elems = rng.sample(range(100), sz)
            if split is None or sort_split(elems) == split:
                return pfx + [SORT_CMD] + encode_set(elems) + [EQ], sort_answer(elems, mode=cfg.mode)
        raise RuntimeError(f"Could not sample split={split!r} ordina")

    if task == "mcd":
        for _ in range(512):
            r = rng.random()
            if r < 0.45:
                # Non-trivial common factor g >= 2 (rich multi-step Euclidean divisions!)
                g = rng.randint(2, 15)
                u = rng.randint(1, max(2, 99 // g))
                v = rng.randint(1, max(2, 99 // g))
                a, b = g * u, g * v
            elif r < 0.85:
                # Arbitrary 2-digit pairs (10..99) including coprime & Fibonacci-like multi-step pairs
                a = rng.randint(10, 99)
                b = rng.randint(10, 99)
            else:
                # Edge cases: small numbers, equal numbers, or one multiple of the other
                a = rng.randint(1, 99)
                b = a if rng.random() < 0.3 else rng.randint(1, 20)
            if split is None or pair_split(a, b) == split:
                return pfx + [GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ], gcd_answer(a, b, mode=cfg.mode)
        raise RuntimeError(f"Could not sample split={split!r} mcd")

    if task in STEP11_TASKS or task in STEP12_TASKS or task in STEP13_TASKS:
        q_adv, a_adv = make_advanced_example(task, rng, mode=cfg.mode, split=split)
        return pfx + q_adv, a_adv

    if task in STEP14_TASKS:
        q_fol, a_fol = make_fol_example(task, rng, mode=cfg.mode, split=split, allow_alg=cfg.include_step15)
        return pfx + q_fol, a_fol

    if task in STEP15_TASKS:
        q_comp, a_comp = make_compositional_example(task, rng, mode=cfg.mode, split=split)
        return pfx + q_comp, a_comp

    raise ValueError(f"Unknown task: {task}")


def sample_batch(rng: random.Random, batch_size: int, tasks: tuple[str, ...],
                 cfg: TaskConfig, split: str = "train",
                 weights: dict[str, float] | None = None,
                 base: int = 10) -> list[tuple[list[int], list[int]]]:
    """Sample a batch of (question, answer) pairs, optionally weighted by task."""
    if weights:
        w = [weights.get(t, 1.0) for t in tasks]
        chosen = rng.choices(tasks, weights=w, k=batch_size)
    else:
        chosen = rng.choices(tasks, k=batch_size)
    return [make_example(t, rng, cfg, split=split, base=base) for t in chosen]


def verify_prompt(text: str) -> str:
    """Reference ground-truth calculator (used ONLY by teacher / post-hoc exam verifier)."""
    cleaned = text.strip().lower().replace("à", "a")
    parts = cleaned.split()
    base = 10
    if parts and parts[0] == "base8":
        base = 8
        parts = parts[1:]
    cmd, args = parts[0], parts[1:]

    def val(raw: str) -> int:
        if raw.isascii() and raw.isdecimal():
            return int(raw, base)
        if raw.startswith("-") and len(raw) > 1 and raw[1:].isascii() and raw[1:].isdecimal():
            return -int(raw[1:], base)
        return len(raw.replace('"', ""))

    def fmt(n: int) -> str:
        if n < 0:
            return "-" + "".join(str(d) for d in digits_of(-n, base))
        return "".join(str(d) for d in digits_of(n, base))

    if cmd == "conta":
        return fmt(val(args[0])) if len(args) == 1 else fmt(val(args[0]) + val(args[1]))
    if cmd == "conta_da":
        return fmt(val(args[0]) + val(args[1]))
    if cmd == "mostra":
        n = val(args[0]) if len(args) == 1 else val(args[1]) - val(args[0])
        return "●" * n if n > 0 else "0"
    if cmd == "mostra_da":
        n = val(args[1]) - val(args[0])
        return "●" * n if n > 0 else fmt(val(args[0]))
    if cmd == "successivo":
        return fmt(val(args[0]) + 1)
    if cmd == "precedente":
        return fmt(val(args[0]) - 1)
    if cmd == "confronta":
        a, b = val(args[0]), val(args[1])
        return "<" if a < b else ("~" if a == b else ">")
    if cmd == "corrisponde":
        return "si" if val(args[0]) == val(args[1]) else "no"
    if cmd in ("cifra", "valore", "aggiungi"):
        pos = ROLES.index(args[0])
        n = val(args[1])
        mult = base ** pos
        if cmd == "cifra":
            return fmt((n // mult) % base)
        if cmd == "valore":
            return fmt(((n // mult) % base) * mult)
        return fmt(n + mult)
    if cmd == "componi":
        total = 0
        for d_raw, role in zip(args[0::2], args[1::2]):
            total += int(d_raw, base) * (base ** ROLES.index(role))
        return fmt(total)
    if cmd == "somma":
        return fmt(val(args[0]) + val(args[1]))
    if cmd == "sottrai":
        return fmt(val(args[0]) - val(args[1]))
    if cmd == "moltiplica":
        return fmt(val(args[0]) * val(args[1]))
    if cmd == "dividi":
        a_v, b_v = val(args[0]), val(args[1])
        if b_v <= 0:
            raise ValueError("Il divisore deve essere >= 1.")
        q_v, r_v = divmod(a_v, b_v)
        return f"{fmt(q_v)} , {fmt(r_v)}"
    if cmd == "logica":
        from neurosleep.vocab import decode_tokens, encode_prompt
        q_toks = encode_prompt(text)
        expr = q_toks[1:-1] if q_toks[0] == LOGIC else q_toks[2:-1]
        if any(t in expr for t in (LT, GT, SAME)):
            return verify_smt_logic_tokens(expr)
        return decode_tokens(logic_answer(expr, mode="direct"), show_work=False)
    if cmd in ("cardinalita", "appartiene", "unione", "intersezione", "differenza", "sottoinsieme"):
        from neurosleep.vocab import decode_tokens, encode_prompt, parse_digits, parse_set
        q_toks = encode_prompt(text)
        body = q_toks[1:-1]
        if cmd == "cardinalita":
            elems = parse_set(body)
            if elems is None:
                raise ValueError(f"Insieme non valido in: {text}")
            return fmt(len(set(elems)))
        si = body.index(SEMI)
        left_t, right_t = body[:si], body[si + 1:]
        if cmd == "appartiene":
            x = parse_digits(left_t)
            elems = parse_set(right_t)
            if x is None or elems is None:
                raise ValueError(f"Argomenti non validi in: {text}")
            return "si" if x in elems else "no"
        sa = parse_set(left_t)
        sb = parse_set(right_t)
        if sa is None or sb is None:
            raise ValueError(f"Insiemi non validi in: {text}")
        if cmd == "unione":
            return decode_tokens(encode_set(sorted(set(sa) | set(sb))) + [END], show_work=False)
        if cmd == "intersezione":
            return decode_tokens(encode_set(sorted(set(sa) & set(sb))) + [END], show_work=False)
        if cmd == "differenza":
            return decode_tokens(encode_set(sorted(set(sa) - set(sb))) + [END], show_work=False)
        return "si" if set(sa).issubset(set(sb)) else "no"
    if cmd in ("valuta", "risolvi"):
        from neurosleep.vocab import decode_tokens, encode_prompt, parse_digits, parse_signed_digits
        q_toks = encode_prompt(text)
        body = q_toks[1:-1]

        def _parse_linear_x(toks_e: list[int]) -> tuple[int, int]:
            """Parse ANY linear expression over x (`a*x +/- b`, `b + a*x`, `c`, `-c`, etc.) into `(coeff_x, const)`."""
            coeff_x = 0
            const = 0
            idx = 0
            n_t = len(toks_e)
            if n_t == 0:
                raise ValueError(f"Lato vuoto in: {text}")
            while idx < n_t:
                sign = 1
                if toks_e[idx] == PLUS:
                    idx += 1
                elif toks_e[idx] == MINUS:
                    sign = -1
                    idx += 1
                start = idx
                while idx < n_t and toks_e[idx] not in (PLUS, MINUS):
                    idx += 1
                term = toks_e[start:idx]
                if not term:
                    raise ValueError(f"Termine non valido in: {text}")
                if VAR_X in term:
                    xi = term.index(VAR_X)
                    if xi == 0 and len(term) == 1:
                        c_val = 1
                    elif xi >= 2 and term[xi - 1] == STAR and xi == len(term) - 1:
                        c_val = parse_digits(term[:xi - 1])
                        if c_val is None:
                            raise ValueError(f"Coefficiente non valido in: {text}")
                    else:
                        raise ValueError(f"Termine con x non valido in: {text}")
                    coeff_x += sign * c_val
                else:
                    v_num = parse_digits(term)
                    if v_num is None:
                        raise ValueError(f"Costante non valida in: {text}")
                    const += sign * v_num
            return coeff_x, const

        if cmd == "valuta":
            si = body.index(SEMI)
            expr_t, assign_t = body[:si], body[si + 1:]
            a_v, b_v = _parse_linear_x(expr_t)
            v_val = parse_signed_digits(assign_t[2:])
            if v_val is None:
                raise ValueError(f"Valore di x non valido in: {text}")
            return decode_tokens(signed_digits_of(a_v * v_val + b_v) + [END], show_work=False)
        si = body.index(SAME)
        lhs_t, rhs_t = body[:si], body[si + 1:]
        if POW_OP in body or LPAREN in lhs_t or LPAREN in rhs_t:
            from neurosleep.tasks_compositional import _eval_poly_str
            raw_eq = " ".join(args).replace("~", "=")
            lhs_str, rhs_str = raw_eq.split("=", 1)
            a2l, a1l, a0l = _eval_poly_str(lhs_str)
            a2r, a1r, a0r = _eval_poly_str(rhs_str)
            A_q, B_q, C_q = a2l - a2r, a1l - a1r, a0l - a0r
            if A_q != 0:
                if A_q < 0:
                    A_q, B_q, C_q = -A_q, -B_q, -C_q
                delta = B_q * B_q - 4 * A_q * C_q
                if delta < 0:
                    return "insodd"
                s = math.isqrt(delta)
                if s * s != delta:
                    raise ValueError(f"Discriminante non quadrato perfetto ({delta}) in: {text}")
                if s == 0:
                    return decode_tokens(_signed_fraction_tokens(-B_q, 2 * A_q) + [END], show_work=False)
                return decode_tokens(
                    _signed_fraction_tokens(-B_q - s, 2 * A_q) + [SEP]
                    + _signed_fraction_tokens(-B_q + s, 2 * A_q) + [END],
                    show_work=False,
                )
            al, bl, ar, br = a1l, a0l, a1r, a0r
        else:
            al, bl = _parse_linear_x(lhs_t)
            ar, br = _parse_linear_x(rhs_t)
        da = al - ar
        rhs_val = br - bl
        if da == 0:
            raise ValueError(f"Equazione degenere (coefficiente x nullo): {text}")
        return decode_tokens(_signed_fraction_tokens(rhs_val, da) + [END], show_work=False)
    if cmd == "deduci":
        from neurosleep.vocab import CONTRA, decode_tokens, encode_prompt
        q_toks = encode_prompt(text)
        body = q_toks[1:-1]
        qi = body.index(QMARK)
        if NOT in body or CONTRA in body:
            # Modus Tollens + Contradiction verifier
            rhs_t = body[qi + 1:]
            tgt_neg = None if rhs_t == [CONTRA] else ((rhs_t[1], False) if rhs_t[0] == NOT else (rhs_t[0], True))
            left = body[:qi]
            segs: list[list[int]] = []
            cur_seg: list[int] = []
            for t in left:
                if t == SEMI:
                    segs.append(cur_seg)
                    cur_seg = []
                else:
                    cur_seg.append(t)
            if cur_seg:
                segs.append(cur_seg)
            rules_n: list[tuple[int, int]] = []
            facts_n: list[tuple[int, bool]] = []
            for seg in segs:
                if IMPLIES in seg:
                    imp_i = seg.index(IMPLIES)
                    rules_n.append((seg[imp_i - 1], seg[imp_i + 1]))
                else:
                    j = 0
                    while j < len(seg):
                        if seg[j] == SEP:
                            j += 1
                        elif seg[j] == NOT:
                            facts_n.append((seg[j + 1], False))
                            j += 2
                        else:
                            facts_n.append((seg[j], True))
                            j += 1
            return decode_tokens(deduci_neg_answer(rules_n, facts_n, tgt_neg, mode="direct"), show_work=False)
        target = body[qi + 1]
        left = body[:qi]
        segs = []
        cur_seg = []
        for t in left:
            if t == SEMI:
                segs.append(cur_seg)
                cur_seg = []
            else:
                cur_seg.append(t)
        if cur_seg:
            segs.append(cur_seg)
        rules_d: list[tuple[tuple[int, ...], int]] = []
        facts_d: list[int] = []
        for seg in segs:
            if IMPLIES in seg:
                imp_i = seg.index(IMPLIES)
                prems = tuple(t for t in seg[:imp_i] if t != AND)
                concl = seg[imp_i + 1]
                rules_d.append((prems, concl))
            else:
                facts_d.extend(t for t in seg if t != SEP)
        return decode_tokens(deduci_answer(rules_d, facts_d, target, mode="direct"), show_work=False)
    if cmd == "ordina":
        from neurosleep.vocab import decode_tokens, encode_prompt, parse_set
        q_toks = encode_prompt(text)
        elems = parse_set(q_toks[1:-1])
        if elems is None:
            raise ValueError(f"Lista/insieme non valido in: {text}")
        return decode_tokens(encode_set(sorted(elems)) + [END], show_work=False)
    if cmd == "mcd":
        return fmt(math.gcd(val(args[0]), val(args[1])))
    adv_res = verify_advanced_prompt(cmd, args)
    if adv_res is not None:
        return adv_res
    fol_res = verify_fol_prompt(cmd, args)
    if fol_res is not None:
        return fol_res
    comp_res = verify_compositional_prompt(cmd, args)
    if comp_res is not None:
        return comp_res
    raise ValueError(f"Unknown command: {cmd}")
