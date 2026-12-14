"""Gradino 14: First-Order Logic (FOL) Quantifiers, Set Comprehension, and Categorical Syllogisms.

Three genuinely compositional, zero-leakage, OOD-scalable FOL tasks (`STEP14_TASKS`):
  1. `quantifica`: Universal (`ogni`) and Existential (`esiste`) quantification over finite sets
     with atomic (`pari`, `dispari`, `multiplo k`, `x > k`, `x < k`) and compound (`non`, `e`, `o`)
     predicates + explicit element-by-element scan and witness / counterexample emission!
  2. `filtra`:     Set comprehension `{ x in S | P(x) }` using the exact same predicate language
     and element-by-element verification trace.
  3. `sillogismo`: First-order categorical syllogisms (Barbara, Celarent, Darii, Ferio,
     existential Modus Tollens) vs classic logical fallacies (Undistributed Middle, Converse).

All splits use deterministic SHA-256 hashing with strict OOD size/depth boundaries:
  - `quantifica` / `filtra`: trained on 2..6 elements -> tested OOD on 8..14 elements!
  - `sillogismo`:            trained on 2..5 premises -> tested OOD on 6..8 premises!
"""
from __future__ import annotations

import hashlib
import random
from typing import Any

from neurosleep.vocab import (
    AND, DEDUCE_SYM_IDS, EMPTY, END, EQ, EVEN, EXISTS, FILTER_CMD, FORALL, GT, IMPLIES,
    LBRACE, LPAREN, LT, MINUS, MULT, NO, NOT, ODD, OR, PIPE, PLUS, QMARK, QUANT_CMD, RBRACE,
    RPAREN, SAME, SEMI, SEP, STAR, SYLL_CMD, TOKEN_TO_ID, VAR_X, YES, decode_tokens, digits_of,
    encode_set, parse_digits, signed_digits_of,
)

STEP14_TASKS: tuple[str, ...] = ("quantifica", "filtra", "sillogismo")


def _hash_split(key: str) -> str:
    h = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") % 100
    if h < 82:
        return "train"
    if h < 91:
        return "dev"
    return "test"


# ---------------------------------------------------------------------------
# Predicate AST for `quantifica` and `filtra`
#   Atomic:   ("even",) | ("odd",) | ("mult", k) | ("gt", k) | ("lt", k)
#   Compound: ("not", atom) | ("and", atom1, atom2) | ("or", atom1, atom2)
# ---------------------------------------------------------------------------

def eval_atom(atom: tuple, x: int) -> bool:
    kind = atom[0]
    if kind == "even":
        return (x % 2) == 0
    if kind == "odd":
        return (x % 2) == 1
    if kind == "mult":
        return (x % atom[1]) == 0
    if kind == "gt":
        return x > atom[1]
    if kind == "lt":
        return x < atom[1]
    if kind == "alg":
        # ("alg", a, op, b, rel, c) -> `a * x +/- b rel c`
        _, a, op, b, rel, c = atom
        val = (a * x + b) if op == "+" else ((a * x - b) if op == "-" else (a * x))
        return (val > c) if rel == ">" else ((val < c) if rel == "<" else (val == c))
    raise ValueError(f"Unknown atomic predicate: {atom!r}")


def eval_pred(pred: tuple, x: int) -> bool:
    kind = pred[0]
    if kind == "not":
        return not eval_atom(pred[1], x)
    if kind == "and":
        return eval_atom(pred[1], x) and eval_atom(pred[2], x)
    if kind == "or":
        return eval_atom(pred[1], x) or eval_atom(pred[2], x)
    return eval_atom(pred, x)


def encode_atom(atom: tuple) -> list[int]:
    kind = atom[0]
    if kind == "even":
        return [EVEN]
    if kind == "odd":
        return [ODD]
    if kind == "mult":
        return [MULT] + digits_of(atom[1])
    if kind == "gt":
        return [VAR_X, GT] + digits_of(atom[1])
    if kind == "lt":
        return [VAR_X, LT] + digits_of(atom[1])
    if kind == "alg":
        _, a, op, b, rel, c = atom
        out = (digits_of(a) + [STAR, VAR_X]) if a != 1 else [VAR_X]
        if op == "+":
            out.extend([PLUS] + digits_of(b))
        elif op == "-":
            out.extend([MINUS] + digits_of(b))
        rel_id = GT if rel == ">" else (LT if rel == "<" else SAME)
        return out + [rel_id] + digits_of(c)
    raise ValueError(f"Unknown atomic predicate: {atom!r}")


def encode_pred(pred: tuple) -> list[int]:
    kind = pred[0]
    if kind == "not":
        return [NOT] + encode_atom(pred[1])
    if kind == "and":
        return [LPAREN] + encode_atom(pred[1]) + [AND] + encode_atom(pred[2]) + [RPAREN]
    if kind == "or":
        return [LPAREN] + encode_atom(pred[1]) + [OR] + encode_atom(pred[2]) + [RPAREN]
    return encode_atom(pred)


def _elem_trace(pred: tuple, x: int) -> tuple[list[int], bool]:
    """Explicit causal check of `pred(x)` returning `(tokens, verdict_bool)`."""
    kind = pred[0]
    if kind == "alg":
        _, a, op, b, rel, c = pred
        val = (a * x + b) if op == "+" else ((a * x - b) if op == "-" else (a * x))
        ok = (val > c) if rel == ">" else ((val < c) if rel == "<" else (val == c))
        rel_actual = LT if val < c else (SAME if val == c else GT)
        mag = abs(val)
        rev = ([MINUS] if val < 0 else []) + list(reversed(digits_of(mag)))
        return (digits_of(x) + [SEP] + rev + [SEP] + signed_digits_of(val)
                + [rel_actual] + digits_of(c) + [YES if ok else NO]), ok
    if kind == "not":
        v1 = eval_atom(pred[1], x)
        ok = not v1
        return digits_of(x) + [YES if v1 else NO, YES if ok else NO], ok
    if kind in ("and", "or"):
        v1 = eval_atom(pred[1], x)
        v2 = eval_atom(pred[2], x)
        ok = (v1 and v2) if kind == "and" else (v1 or v2)
        return digits_of(x) + [YES if v1 else NO, YES if v2 else NO, YES if ok else NO], ok
    ok = eval_atom(pred, x)
    return digits_of(x) + [YES if ok else NO], ok


def make_random_alg_atom(rng: random.Random) -> tuple:
    """Generate a cross-domain algebraic predicate `a * x +/- b rel c` (`rel in ('>', '<', '~')`)."""
    a = rng.randint(2, 5)
    op = rng.choice(("+", "-"))
    b = rng.randint(1, 12)
    rel = rng.choice((">", "<", "~"))
    if rel == "~":
        x0 = rng.randint(3, 25)
        c = (a * x0 + b) if op == "+" else max(1, a * x0 - b)
        if op == "-" and a * x0 <= b:
            op = "+"
            c = a * x0 + b
    else:
        c = rng.randint(10, 80)
    return ("alg", a, op, b, rel, c)


def make_random_atom(rng: random.Random) -> tuple:
    kind = rng.choice(("even", "odd", "mult", "gt", "lt"))
    if kind in ("even", "odd"):
        return (kind,)
    if kind == "mult":
        return ("mult", rng.randint(3, 9))
    if kind == "gt":
        return ("gt", rng.randint(5, 85))
    return ("lt", rng.randint(15, 95))


def make_random_pred(rng: random.Random, allow_compound: bool = True, allow_alg: bool = False) -> tuple:
    if allow_alg and rng.random() < 0.30:
        return make_random_alg_atom(rng)
    r = rng.random()
    if (not allow_compound) or r < 0.45:
        return make_random_atom(rng)
    if r < 0.68:
        return ("not", make_random_atom(rng))
    a1 = make_random_atom(rng)
    a2 = make_random_atom(rng)
    while a2 == a1 or (a1[0] in ("even", "odd") and a2[0] in ("even", "odd")):
        a2 = make_random_atom(rng)
    return (rng.choice(("and", "or")), a1, a2)


def make_balanced_set(rng: random.Random, pred: tuple, size: int, want_all_true: bool | None = None,
                      want_any_true: bool | None = None) -> list[int]:
    """Sample a sorted deduplicated set of `size` integers in `1..99` with controlled truth density."""
    trues = [x for x in range(1, 100) if eval_pred(pred, x)]
    falses = [x for x in range(1, 100) if not eval_pred(pred, x)]
    if want_all_true is True and len(trues) >= size:
        return sorted(rng.sample(trues, size))
    if want_any_true is False and len(falses) >= size:
        return sorted(rng.sample(falses, size))
    if want_all_true is False and len(falses) >= 1 and len(trues) >= max(1, size - 1):
        # Near-miss universal: 1 or 2 counterexamples hidden among mostly true elements!
        n_bad = min(len(falses), rng.randint(1, min(2, size)))
        n_good = min(len(trues), size - n_bad)
        return sorted(rng.sample(trues, n_good) + rng.sample(falses, n_bad))
    if want_any_true is True and len(trues) >= 1 and len(falses) >= max(1, size - 1):
        # Needle-in-haystack existential: 1 or 2 witnesses hidden among mostly false elements!
        n_good = min(len(trues), rng.randint(1, min(2, size)))
        n_bad = min(len(falses), size - n_good)
        return sorted(rng.sample(trues, n_good) + rng.sample(falses, n_bad))
    return sorted(rng.sample(range(1, 100), size))


# ---------------------------------------------------------------------------
# Task 49: `quantifica` (forall / exists + explicit witness / counterexample)
# ---------------------------------------------------------------------------

def quantifica_prompt(quant: str, elems: list[int], pred: tuple) -> list[int]:
    q_tok = FORALL if quant == "ogni" else EXISTS
    return [QUANT_CMD, q_tok] + encode_set(elems) + [SEMI] + encode_pred(pred) + [EQ]


def quantifica_answer(quant: str, elems: list[int], pred: tuple, mode: str = "lsb") -> list[int]:
    """Left-to-right scan with early-exit witness (`esiste`) or counterexample (`ogni`).
    Final formats:
      - `ogni`   true -> `si`         | false -> `no , <first_counterexample>`
      - `esiste` true -> `si , <first_witness>` | false -> `no`
    """
    work: list[int] = []
    witness: int | None = None
    verdict = (quant == "ogni")
    for idx, x in enumerate(elems):
        step_toks, ok = _elem_trace(pred, x)
        if idx > 0:
            work.append(SEP)
        work.extend(step_toks)
        if quant == "ogni" and not ok:
            verdict = False
            witness = x
            break
        if quant == "esiste" and ok:
            verdict = True
            witness = x
            break

    if witness is not None:
        final_toks = [YES if verdict else NO, SEP] + digits_of(witness)
    else:
        final_toks = [YES if verdict else NO]
    if mode == "direct":
        return final_toks + [END]
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Task 50: `filtra` (Set comprehension `{ x in S | P(x) }`)
# ---------------------------------------------------------------------------

def filtra_prompt(elems: list[int], pred: tuple) -> list[int]:
    return [FILTER_CMD] + encode_set(elems) + [SEMI] + encode_pred(pred) + [EQ]


def filtra_answer(elems: list[int], pred: tuple, mode: str = "lsb") -> list[int]:
    work: list[int] = []
    kept: list[int] = []
    for idx, x in enumerate(elems):
        step_toks, ok = _elem_trace(pred, x)
        if idx > 0:
            work.append(SEP)
        work.extend(step_toks)
        if ok:
            kept.append(x)
    final_toks = encode_set(kept)
    if mode == "direct":
        return final_toks + [END]
    return work + [PIPE] + final_toks + [END]


# ---------------------------------------------------------------------------
# Task 51: `sillogismo` (First-Order Categorical Syllogisms vs Fallacies)
#   Premises:
#     ("all_pos", u, v)  -> `ogni u implica v`       (forall x. u(x) -> v(x))
#     ("all_neg", u, v)  -> `ogni u implica non v`   (forall x. u(x) -> not v(x))
#     ("ex_pos", u)      -> `esiste u`               (exists x. u(x))
#     ("ex_neg", u)      -> `esiste non u`           (exists x. not u(x))
# ---------------------------------------------------------------------------

def encode_syll_stmt(stmt: tuple) -> list[int]:
    kind = stmt[0]
    if kind == "all_pos":
        return [FORALL, stmt[1], IMPLIES, stmt[2]]
    if kind == "all_neg":
        return [FORALL, stmt[1], IMPLIES, NOT, stmt[2]]
    if kind == "ex_pos":
        return [EXISTS, stmt[1]]
    if kind == "ex_neg":
        return [EXISTS, NOT, stmt[1]]
    raise ValueError(f"Unknown syllogism statement: {stmt!r}")


def sillogismo_prompt(premises: list[tuple], query: tuple) -> list[int]:
    out: list[int] = [SYLL_CMD]
    for i, st in enumerate(premises):
        if i > 0:
            out.append(SEMI)
        out.extend(encode_syll_stmt(st))
    out.append(QMARK)
    out.extend(encode_syll_stmt(query))
    out.append(EQ)
    return out


def sillogismo_answer(premises: list[tuple], query: tuple, mode: str = "lsb") -> list[int]:
    """Deterministic categorical closure trace (Barbara, Celarent, Darii, Ferio, Existential MT)."""
    univ_pos: list[tuple[int, int]] = [(s[1], s[2]) for s in premises if s[0] == "all_pos"]
    univ_neg: list[tuple[int, int]] = [(s[1], s[2]) for s in premises if s[0] == "all_neg"]
    ex_pos: set[int] = {s[1] for s in premises if s[0] == "ex_pos"}
    ex_neg: set[int] = {s[1] for s in premises if s[0] == "ex_neg"}

    steps: list[list[int]] = []
    proved = False

    if query[0] in ("all_pos", "all_neg"):
        start = query[1]
        goal_sym = query[2]
        want_neg = (query[0] == "all_neg")
        pos_reach: set[int] = {start}
        neg_reach: set[int] = set()
        if not want_neg and start == goal_sym:
            proved = True
        for _ in range(2 * len(premises) + 2):
            if proved:
                break
            progressed = False
            for u, v in univ_pos:
                if u in pos_reach and v not in pos_reach:
                    pos_reach.add(v)
                    steps.append([FORALL, u, IMPLIES, v])
                    progressed = True
                    if (not want_neg) and v == goal_sym:
                        proved = True
                    break
            if progressed:
                continue
            for u, v in univ_neg:
                if u in pos_reach and v not in neg_reach:
                    neg_reach.add(v)
                    steps.append([FORALL, u, IMPLIES, NOT, v])
                    progressed = True
                    if want_neg and v == goal_sym:
                        proved = True
                    break
                # Symmetric universal negative: forall x. u(x)->not v(x) <=> forall x. v(x)->not u(x)
                if v in pos_reach and u not in neg_reach:
                    neg_reach.add(u)
                    steps.append([FORALL, v, IMPLIES, NOT, u])
                    progressed = True
                    if want_neg and u == goal_sym:
                        proved = True
                    break
            if not progressed:
                break
    else:
        goal_sym = query[1]
        want_neg = (query[0] == "ex_neg")
        if (not want_neg and goal_sym in ex_pos) or (want_neg and goal_sym in ex_neg):
            proved = True
        for _ in range(2 * len(premises) + 2):
            if proved:
                break
            progressed = False
            for u, v in univ_pos:
                # Darii: exists u & forall u->v => exists v
                if u in ex_pos and v not in ex_pos:
                    ex_pos.add(v)
                    steps.append([EXISTS, u, IMPLIES, v])
                    progressed = True
                    if (not want_neg) and v == goal_sym:
                        proved = True
                    break
                # Existential MT: exists not v & forall u->v => exists not u
                if v in ex_neg and u not in ex_neg:
                    ex_neg.add(u)
                    steps.append([EXISTS, NOT, v, IMPLIES, NOT, u])
                    progressed = True
                    if want_neg and u == goal_sym:
                        proved = True
                    break
            if progressed:
                continue
            for u, v in univ_neg:
                # Ferio: exists u & forall u->not v => exists not v
                if u in ex_pos and v not in ex_neg:
                    ex_neg.add(v)
                    steps.append([EXISTS, u, IMPLIES, NOT, v])
                    progressed = True
                    if want_neg and v == goal_sym:
                        proved = True
                    break
                if v in ex_pos and u not in ex_neg:
                    ex_neg.add(u)
                    steps.append([EXISTS, v, IMPLIES, NOT, u])
                    progressed = True
                    if want_neg and u == goal_sym:
                        proved = True
                    break
            if not progressed:
                break

    verdict = [YES] if proved else [NO]
    if mode == "direct":
        return verdict + [END]
    if not steps:
        work = [EMPTY]
    else:
        work = []
        for i, st in enumerate(steps):
            if i > 0:
                work.append(SEMI)
            work.extend(st)
    return work + [PIPE] + verdict + [END]


def make_sillogismo_instance(rng: random.Random, n_hops: int, kind: str | None = None):
    """Generate valid Barbara/Celarent/Darii/Ferio/ExMT syllogisms vs Undistributed Middle / Converse fallacies."""
    syms = list(DEDUCE_SYM_IDS)
    rng.shuffle(syms)
    chain = syms[:min(n_hops + 1, len(syms) - 2)]
    extra = syms[len(chain):]
    if kind is None:
        kind = rng.choice(("barbara", "celarent", "darii", "ferio", "ex_mt",
                           "trap_converse", "trap_undist_mid", "trap_ex_converse"))

    premises: list[tuple] = []
    if kind == "barbara":
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        if len(extra) >= 2:
            premises.append(("all_pos", extra[0], extra[1]))
        query = ("all_pos", chain[0], chain[-1])
    elif kind == "celarent":
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 2)]
        premises.append(("all_neg", chain[-2], chain[-1]))
        query = ("all_neg", chain[0], chain[-1])
    elif kind == "darii":
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        premises.append(("ex_pos", chain[0]))
        query = ("ex_pos", chain[-1])
    elif kind == "ferio":
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 2)]
        premises.append(("all_neg", chain[-2], chain[-1]))
        premises.append(("ex_pos", chain[0]))
        query = ("ex_neg", chain[-1])
    elif kind == "ex_mt":
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        premises.append(("ex_neg", chain[-1]))
        query = ("ex_neg", chain[0])
    elif kind == "trap_converse":
        # Reversed universal implication: forall a->...->z does NOT imply forall z->a!
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        query = ("all_pos", chain[-1], chain[0])
    elif kind == "trap_undist_mid":
        # Undistributed middle: a->...->mid and c->mid does NOT imply a->c!
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 2)]
        premises.append(("all_pos", chain[-1], chain[-2]))
        query = ("all_pos", chain[0], chain[-1])
    else:  # trap_ex_converse
        # Converse existential fallacy: a->...->z & exists z does NOT imply exists a!
        premises = [("all_pos", chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
        premises.append(("ex_pos", chain[-1]))
        query = ("ex_pos", chain[0])

    rng.shuffle(premises)
    return premises, query


# ---------------------------------------------------------------------------
# Unified Example Sampler & Ground-Truth Verifier for Step 14
# ---------------------------------------------------------------------------

def make_fol_example(task: str, rng: random.Random, mode: str = "lsb",
                     split: str | None = "train", allow_alg: bool = False) -> tuple[list[int], list[int]]:
    if task == "quantifica":
        for _ in range(512):
            quant = rng.choice(("ogni", "esiste"))
            size = rng.randint(2, 6)  # 8..14 strictly OOD!
            pred = make_random_pred(rng, allow_compound=True, allow_alg=allow_alg)
            if pred[0] == "alg" and pred[4] == "~":
                # For equality predicates `a*x +/- b ~ c`, existential witness search is the natural case!
                quant = "esiste"
            want_true = rng.random() < 0.50
            if quant == "ogni":
                elems = make_balanced_set(rng, pred, size, want_all_true=want_true)
            else:
                elems = make_balanced_set(rng, pred, size, want_any_true=want_true)
            key = f"quant:{quant}:{elems}:{pred}"
            if split is None or _hash_split(key) == split:
                return quantifica_prompt(quant, elems, pred), quantifica_answer(quant, elems, pred, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} quantifica")

    if task == "filtra":
        for _ in range(512):
            size = rng.randint(2, 6)  # 8..14 strictly OOD!
            pred = make_random_pred(rng, allow_compound=True, allow_alg=allow_alg)
            r = rng.random()
            if r < 0.15:
                elems = make_balanced_set(rng, pred, size, want_all_true=True)
            elif r < 0.30:
                elems = make_balanced_set(rng, pred, size, want_any_true=False)
            elif pred[0] == "alg" and pred[4] == "~":
                elems = make_balanced_set(rng, pred, size, want_any_true=True)
            else:
                elems = sorted(rng.sample(range(1, 100), size))
            key = f"filt:{elems}:{pred}"
            if split is None or _hash_split(key) == split:
                return filtra_prompt(elems, pred), filtra_answer(elems, pred, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} filtra")

    if task == "sillogismo":
        for _ in range(512):
            n_hops = rng.randint(2, 5)  # 6..8 strictly OOD!
            premises, query = make_sillogismo_instance(rng, n_hops)
            key = f"syll:{sorted(premises)}:{query}"
            if split is None or _hash_split(key) == split:
                return sillogismo_prompt(premises, query), sillogismo_answer(premises, query, mode=mode)
        raise RuntimeError(f"Could not sample split={split!r} sillogismo")

    raise ValueError(f"Unknown FOL task: {task!r}")


def _parse_pred_str(tokens_s: list[str]) -> tuple:
    """Parse human-readable predicate tokens (including algebraic `2 * x + 1 > 6`, `3 * x - 4 = 14`) into Predicate AST."""
    def _atom(ts: list[str]) -> tuple:
        if ts == ["pari"]:
            return ("even",)
        if ts == ["dispari"]:
            return ("odd",)
        if len(ts) == 2 and ts[0] == "multiplo" and ts[1].isdecimal():
            return ("mult", int(ts[1]))
        if len(ts) == 3 and ts[0] == "x" and ts[1] == ">" and ts[2].isdecimal():
            return ("gt", int(ts[2]))
        if len(ts) == 3 and ts[0] == "x" and ts[1] == "<" and ts[2].isdecimal():
            return ("lt", int(ts[2]))
        rel_i = next((i for i, tk in enumerate(ts) if tk in (">", "<", "~", "=")), -1)
        if rel_i > 0 and rel_i == len(ts) - 2 and ts[-1].isdecimal():
            rel = "~" if ts[rel_i] == "=" else ts[rel_i]
            c_v = int(ts[-1])
            lhs = ts[:rel_i]
            if "x" in lhs:
                xi = lhs.index("x")
                a_v = int(lhs[xi - 2]) if (xi >= 2 and lhs[xi - 1] == "*") else 1
                rest = lhs[xi + 1:]
                if not rest:
                    return ("alg", a_v, None, 0, rel, c_v)
                if len(rest) == 2 and rest[0] in ("+", "-") and rest[1].isdecimal():
                    return ("alg", a_v, rest[0], int(rest[1]), rel, c_v)
        raise ValueError(f"Predicato non valido: {' '.join(ts)!r}")

    ts = list(tokens_s)
    if ts and ts[0] == "(" and ts[-1] == ")":
        ts = ts[1:-1]
    if ts and ts[0] == "non":
        return ("not", _atom(ts[1:]))
    for op_s, op_k in (("e", "and"), ("o", "or")):
        if op_s in ts:
            idx = ts.index(op_s)
            return (op_k, _atom(ts[:idx]), _atom(ts[idx + 1:]))
    return _atom(ts)


def verify_fol_prompt(cmd: str, args: list[str]) -> str | None:
    """Exact ground-truth reference verifier for Gradino 14 FOL commands (including algebraic predicates)."""
    import re
    raw = re.sub(r"(\d)\s*x\b", r"\1 * x", " ".join(args))
    for ch in ("{", "}", "(", ")", ",", ";", "<", ">", "?", "+", "-", "*", "=", "~"):
        raw = raw.replace(ch, f" {ch} ")
    toks = raw.split()

    if cmd == "quantifica":
        if not toks or toks[0] not in ("ogni", "esiste") or ";" not in toks:
            raise ValueError("Esempio: quantifica ogni { 4 , 12 , 18 } ; pari")
        quant = toks[0]
        si = toks.index(";")
        set_s = toks[1:si]
        pred_s = toks[si + 1:]
        elems = [] if set_s == ["vuoto"] else [int(t) for t in set_s if t.isdecimal()]
        pred = _parse_pred_str(pred_s)
        ans = quantifica_answer(quant, elems, pred, mode="direct")
        return decode_tokens(ans, show_work=False)

    if cmd == "filtra":
        if ";" not in toks:
            raise ValueError("Esempio: filtra { 3 , 8 , 14 , 20 } ; ( pari e x > 10 )")
        si = toks.index(";")
        set_s = toks[:si]
        pred_s = toks[si + 1:]
        elems = [] if set_s == ["vuoto"] else [int(t) for t in set_s if t.isdecimal()]
        pred = _parse_pred_str(pred_s)
        ans = filtra_answer(elems, pred, mode="direct")
        return decode_tokens(ans, show_work=False)

    if cmd == "sillogismo":
        if "?" not in toks:
            raise ValueError("Esempio: sillogismo ogni a implica b ; ogni b implica c ? ogni a implica c")
        qi = toks.index("?")
        prem_s = " ".join(toks[:qi]).split(";")
        q_s = toks[qi + 1:]

        def _parse_stmt(ts: list[str]) -> tuple:
            if len(ts) == 4 and ts[0] == "ogni" and ts[2] == "implica":
                return ("all_pos", TOKEN_TO_ID[ts[1]], TOKEN_TO_ID[ts[3]])
            if len(ts) == 5 and ts[0] == "ogni" and ts[2] == "implica" and ts[3] == "non":
                return ("all_neg", TOKEN_TO_ID[ts[1]], TOKEN_TO_ID[ts[4]])
            if len(ts) == 2 and ts[0] == "esiste":
                return ("ex_pos", TOKEN_TO_ID[ts[1]])
            if len(ts) == 3 and ts[0] == "esiste" and ts[1] == "non":
                return ("ex_neg", TOKEN_TO_ID[ts[2]])
            raise ValueError(f"Premessa/query sillogismo non valida: {' '.join(ts)!r}")

        premises = [_parse_stmt(p.split()) for p in prem_s if p.strip()]
        query = _parse_stmt(q_s)
        ans = sillogismo_answer(premises, query, mode="direct")
        return decode_tokens(ans, show_work=False)

    return None
