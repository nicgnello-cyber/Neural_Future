"""Il quaderno: the written format the student works in (docs/PROGRAMMA_SCUOLA.md, section 2).

A sheet is a sequence of boxes. Every box has a symbol, a role (which printed box it is), a column (place value,
or position in an expression), a row, and an address: the (row, column) it reads from. Three rules:
  1. The notebook does not prompt. The layout of the next box is computed only from what is already written: a
     sheet function sees the problem only through its header tokens and every value through what `write` returned.
     So an exam where every box is right is exactly the answer the student writes on its own.
  2. Every step is local. The finger (the hard heads) sees only the address and its left neighbour, and the box's
     own place and its left neighbour. Far things are copied close, with an address pointing at the original.
  3. Sub-calculations are CALLs: a fresh, clean sheet solves them (and may call in turn) and the notebook pastes
     the results back after RET, each on a row of its own. Sheets stay short whatever the size of the problem.

The methods are chosen for the network, not copied from school: where a human shortcut is a hard guess (the digit
of a long division), the student does more, easy, checkable work instead (repeated subtraction).

Operations (any base 2..16), with their sheet kind:
  + - * : g f   on natural numbers. - also gives the final borrow (1: a < b, so it compares too); : gives quotient
                and remainder; f = how many times d fits in r (one digit of a quotient); g = gcd (Euclid).
  p m t         signed plus, minus, times: operands and results carry a sign digit (1 = negative).
  e x a         expressions with + - x and parentheses: e splits a sum into terms, x a product into factors, a is a
                number or a parenthesised expression. The split points are found with a written depth row.
"""
from typing import NamedTuple

import torch

from experiments.school import RulerBlock

DIGITS = 16  # bases up to 16
(PLUS, MINUS, TIMES, DIV, GCD, FIT, SPLUS, SMINUS, STIMES, EXPR, TERM, ATOM, LPAR, RPAR,
 EQ, SEP, END, PAD, BOS, CALL, RET) = range(DIGITS, DIGITS + 21)
VOCAB = DIGITS + 21
OP_TOKEN = {"+": PLUS, "-": MINUS, "*": TIMES, ":": DIV, "g": GCD, "f": FIT, "p": SPLUS, "m": SMINUS,
            "t": STIMES, "e": EXPR, "x": TERM, "a": ATOM}
TOKEN_OP = {v: k for k, v in OP_TOKEN.items()}
SIGNED, EXPRESSION = set("pmt"), set("exa")
(NONE, BASE, A, B, SIGNA, SIGNB, X, Y, CIN, S, COUT, ARG, ZERO, RES, ANS, REM, SIGN, ECOPY,
 DEPTH) = range(19)
ROLES = 19
DIGIT_ROLES = {X, Y, CIN, S, COUT, ARG, ZERO, ANS, REM, SIGN}  # printed boxes that take a digit of the base
MAX_DEPTH = 160  # a student that keeps calling itself is stopped here (Euclid on 20 digits nests ~120 sheets)


class Box(NamedTuple):
    tok: int
    role: int
    col: int  # place value (units = 1) or position in an expression; 0 = no column
    row: int  # 0 = the header
    arow: int  # address: where the box reads from; -1 = nowhere
    acol: int
    learn: bool  # written by the student (False: the header, and results pasted by the notebook)


class Sheet:
    def __init__(self, write, base):
        self.boxes, self.write, self.base, self.row = [], write, base, 0

    def new_row(self):
        self.row += 1
        return self.row

    def box(self, tok, role=NONE, col=0, row=None, addr=(-1, 0), learn=True):
        """Fill one box and return what is written in it: `tok` is what the teacher would write; the writer
        (teacher or student) decides. Every later decision of the sheet uses the returned value (rule 1)."""
        nxt = Box(tok, role, col, self.row if row is None else row, *addr, learn)
        if learn:
            nxt = nxt._replace(tok=self.write(self, tok, nxt))
        self.boxes.append(nxt)
        return nxt.tok


def teacher(sheet, expected, nxt):
    return expected


def to_digits(n, base):
    """Least significant first."""
    ds = []
    while True:
        n, d = divmod(n, base)
        ds.append(d)
        if n == 0:
            return ds


def value(ds, base):
    return sum(d * base ** k for k, d in enumerate(ds))


def signed_value(results, base):
    """[magnitude, [sign]] -> int."""
    v = value(results[0], base)
    return -v if results[1][0] else v


def strip(ds):
    """Without leading zeros (the notebook pastes numbers as they are read, not as they were padded)."""
    while len(ds) > 1 and ds[-1] == 0:
        ds = ds[:-1]
    return ds


def column(op, x, y, carry, base):
    """One column of the written method: (digit written, carry or borrow out)."""
    v = x + y + carry if op == "+" else x - y - carry if op == "-" else x * y + carry
    return v % base, int(v < 0) if op == "-" else v // base


def number(s, ds, role, row=None, addr=None, shift=0):
    """Write a number most significant digit first; addr(k) is where digit k (column k) is copied from. The
    problem (A, B) and pasted results (RES) are given, not written by the student."""
    return [s.box(ds[k - 1], role, k + shift, row, addr(k) if addr else (-1, 0), learn=role not in (A, B, RES))
            for k in range(len(ds), 0, -1)][::-1]


def copy(s, ds, src_row, shift=0, src_shift=0, role=ARG):
    """Copy a number onto the current row: digit k goes to column k + shift, read from (src_row, k + src_shift)."""
    return number(s, ds, role, None, lambda k: (src_row, k + src_shift), shift)


def header(s, a, op, b):
    s.box(BOS, learn=False)
    s.box(s.base - 1, BASE, learn=False)  # the largest digit says the size of the bundle
    if op in EXPRESSION:  # the tokens of the expression, one column each from the left; "=" closes it
        s.box(OP_TOKEN[op], learn=False)
        for i, t in enumerate(a, 1):
            s.box(t, A, i, 0, learn=False)
        s.box(EQ, NONE, len(a) + 1, 0, learn=False)
        return
    for operand, sign_role, role in ((a, SIGNA, A), (b, SIGNB, B)):
        if op in SIGNED:
            s.box(operand[0], sign_role, learn=False)
            operand = operand[1]
        number(s, operand, role, 0)
        s.box(OP_TOKEN[op] if role == A else EQ, learn=False)


def solve(a, op, b, base, write, sheets, depth=0):
    """Open a sheet for a <op> b and fill it. Natural numbers are digit lists (least significant first), signed
    ones (sign, digits), expressions token lists (b None). Returns the results as the student wrote them (a list
    of digit lists; signed results are [magnitude, [sign]]), or None if the sheet could not go on."""
    if op in EXPRESSION and not a:
        return None
    if op in SIGNED:
        a, b = (int(a[0] != 0), a[1]), (int(b[0] != 0), b[1])
    s = Sheet(write, base)
    sheets.append(s)
    header(s, a, op, b)
    if op in "ex":
        return split_fold(s, a, op, sheets, depth)
    if op == "a":
        return atom(s, a, sheets, depth)
    if op in SIGNED:
        return {"p": signed_plus, "m": signed_minus, "t": signed_times}[op](s, a, b, sheets, depth)
    if op == "*" and len(b) > 1:
        return long_multiplication(s, a, b, sheets, depth)
    if op in ":f" and strip(b) == [0]:
        return None
    if op == ":":
        return division(s, a, b, sheets, depth)
    if op == "f":
        return fits(s, a, b, sheets, depth)
    if op == "g":
        return gcd(s, a, b, sheets, depth)
    return column_sheet(s, a, b, op)


def column_sheet(s, a, b, op):
    """Per column: digit of a, digit of b (the multiplier for *, read from the header in every column), carry in,
    digit written, carry out. For - the final borrow is a result of its own: 1 means a < b."""
    s.new_row()
    out, carry = [], 0
    for k in range(1, (len(a) if op == "*" else max(len(a), len(b))) + 1):
        x = s.box(a[k - 1] if k <= len(a) else 0, X, k, None, (0, k))
        y = s.box(b[0] if op == "*" else b[k - 1] if k <= len(b) else 0, Y, k, None, (0, 1 if op == "*" else k))
        cin = s.box(carry, CIN, k, None, (s.row, k - 1))
        d, c = column(op, x, y, cin, s.base)
        out.append(s.box(d, S, k, None, (s.row, k)))
        carry = s.box(c, COUT, k, None, (s.row, k))
        s.box(SEP, NONE, k)
    s.box(END)
    if op == "-":
        return [out, [carry]]
    return [out + [carry] if carry else out]


def start(s):
    s.new_row()
    s.box(CALL)


def finish(s, x, op_tok, y, sheets, depth, eq=True):
    """The student wrote CALL x <op> y: a fresh sheet solves it; each result is pasted after RET on a new row.
    Returns [(digits, row), ...] or None (also when the operands do not suit the operation written)."""
    if eq:
        s.box(EQ)
    op = TOKEN_OP.get(op_tok)
    if op is None or depth + 1 >= MAX_DEPTH or (op in SIGNED) != isinstance(x, tuple) or (op in EXPRESSION) != (
            y is None):
        return None
    results = solve(x, op, y, s.base, s.write, sheets, depth + 1)
    if results is None:
        return None
    pasted = []
    for ds in results:
        s.new_row()
        s.box(RET, learn=False)
        pasted.append((number(s, strip(ds), RES), s.row))
    return pasted


def long_multiplication(s, a, b, sheets, depth):
    """a x b = (a x b without its units) x base + a x units. Three calls, whatever the length of b: the sheet
    stays short and a longer b only means a deeper call. x base is a copy one column to the left plus a zero."""
    start(s)
    high = finish(s, copy(s, a, 0), s.box(TIMES), copy(s, b[1:], 0, src_shift=1), sheets, depth)
    if high is None:
        return None
    start(s)
    low = finish(s, copy(s, a, 0), s.box(TIMES), [s.box(b[0], ARG, 1, None, (0, 1))], sheets, depth)
    if low is None:
        return None
    start(s)
    x = copy(s, *low[0])
    op = s.box(PLUS)
    shifted = copy(s, *high[0], shift=1)
    total = finish(s, x, op, [s.box(0, ZERO, 1)] + shifted, sheets, depth)
    if total is None:
        return None
    s.new_row()
    ans = copy(s, *total[0], role=ANS)
    s.box(END)
    return [ans]


def division(s, a, d, sheets, depth):
    """a : d -> quotient, remainder. First a without its units : d (recursively) gives q', r'. Then R = r' x base
    + units of a, and the last digit of the quotient is how many times d fits in R (`fits`: one subtraction per
    sheet, each saying by its own borrow whether it went below zero). No guessing, no correction."""
    hq, qrow = [0], -1
    hr, rrow = [0], -1
    if len(a) > 1:
        start(s)
        res = finish(s, copy(s, a[1:], 0, src_shift=1), s.box(DIV), copy(s, d, 0), sheets, depth)
        if res is None:
            return None
        (hq, qrow), (hr, rrow) = res
    start(s)
    shifted = copy(s, hr, rrow, shift=1) if strip(hr) != [0] else []
    r = [s.box(a[0], ARG, 1, None, (0, 1))] + shifted
    res = finish(s, r, s.box(FIT), copy(s, d, 0), sheets, depth)
    if res is None:
        return None
    (k, krow), (r, r_row) = res
    s.new_row()
    shifted = copy(s, hq, qrow, shift=1, role=ANS) if strip(hq) != [0] else []
    q = [s.box(k[0], ANS, 1, None, (krow, 1))] + shifted
    s.new_row()
    rem = copy(s, r, r_row, role=REM)
    s.box(END)
    return [q, rem]


def fits(s, r, d, sheets, depth):
    """How many times d fits in r (r < base x d, so a single digit), and what is left: r - d; if that went below
    zero (its borrow says so), 0 and r; otherwise one more than for r - d. At most two calls per sheet."""
    start(s)
    res = finish(s, copy(s, r, 0), s.box(MINUS), copy(s, d, 0), sheets, depth)
    if res is None:
        return None
    (diff, drow), (borrow, _) = res
    s.new_row()
    if borrow != [0]:  # below zero: d does not fit
        k = [s.box(0, ANS, 1)]
        s.new_row()
        rem = copy(s, r, 0, role=REM)
    else:
        start(s)
        res = finish(s, copy(s, diff, drow), s.box(FIT), copy(s, d, 0), sheets, depth)
        if res is None:
            return None
        (more, mrow), (rest, rrow) = res
        if more[0] + 1 >= s.base:  # more than a digit's worth: the student lost the thread
            return None
        s.new_row()
        k = [s.box(more[0] + 1, ANS, 1, None, (mrow, 1))]  # one more than the sheet below found
        s.new_row()
        rem = copy(s, rest, rrow, role=REM)
    s.box(END)
    return [k, rem]


def gcd(s, a, b, sheets, depth):
    """Euclid: gcd(a, b) = gcd(b, a mod b); gcd(a, 0) = a."""
    if strip(b) == [0]:
        s.new_row()
        ans = copy(s, a, 0, role=ANS)
        s.box(END)
        return [ans]
    start(s)
    res = finish(s, copy(s, a, 0), s.box(DIV), copy(s, b, 0), sheets, depth)
    if res is None:
        return None
    start(s)
    res = finish(s, copy(s, b, 0), s.box(GCD), copy(s, *res[1]), sheets, depth)
    if res is None:
        return None
    s.new_row()
    ans = copy(s, *res[0], role=ANS)
    s.box(END)
    return [ans]


# Signed numbers: a sign digit (1 = negative) in front of the digits; the work is done by calls on natural numbers.

def signed_answer(s, mag, mrow, sign, saddr=(-1, 0)):
    """Write a signed result: the magnitude, then its sign (zero is never negative)."""
    s.new_row()
    m = copy(s, mag, mrow, role=ANS)
    s.new_row()
    sg = s.box(0 if strip(m) == [0] else sign, SIGN, 1, None, saddr)
    s.box(END)
    return [m, [sg]]


def signed_copy(s, val):
    """Copy a pasted signed result ((magnitude, row), (sign, row)) as an operand: sign first, then the digits."""
    (mag, mrow), (sg, srow) = val
    sign = s.box(sg[0], SIGN, 0, None, (srow, 1))
    return sign, copy(s, mag, mrow)


def signed_plus(s, a, b, sheets, depth):
    """Same signs: add the magnitudes. Different signs: subtract the smaller from the larger (the borrow of
    |a| - |b| says which is larger) and take the sign of the larger."""
    (na, da), (nb, db) = a, b
    start(s)
    if na == nb:
        res = finish(s, copy(s, da, 0), s.box(PLUS), copy(s, db, 0), sheets, depth)
        return None if res is None else signed_answer(s, *res[0], na)
    res = finish(s, copy(s, da, 0), s.box(MINUS), copy(s, db, 0), sheets, depth)
    if res is None:
        return None
    (diff, drow), (borrow, _) = res
    if borrow == [0]:
        return signed_answer(s, diff, drow, na)
    start(s)
    res = finish(s, copy(s, db, 0), s.box(MINUS), copy(s, da, 0), sheets, depth)
    return None if res is None else signed_answer(s, *res[0], nb)


def signed_minus(s, a, b, sheets, depth):
    """a - b = a + (-b): one call with the sign of b turned over."""
    (na, da), (nb, db) = a, b
    start(s)
    x = (s.box(na, SIGN), copy(s, da, 0))
    op = s.box(SPLUS)
    y = (s.box(1 - nb, SIGN), copy(s, db, 0))
    res = finish(s, x, op, y, sheets, depth)
    return None if res is None else signed_answer(s, *res[0], res[1][0][0], (res[1][1], 1))


def signed_times(s, a, b, sheets, depth):
    """The magnitudes multiply; the sign is negative when exactly one factor is."""
    (na, da), (nb, db) = a, b
    start(s)
    res = finish(s, copy(s, da, 0), s.box(TIMES), copy(s, db, 0), sheets, depth)
    return None if res is None else signed_answer(s, *res[0], na ^ nb)


# Expressions. Order of operations without rewriting: a sum is split into terms at its + and - outside any
# parenthesis, a term into factors at its x; each piece is a call, the values are folded left to right.

def split_fold(s, toks, op, sheets, depth):
    """First a row that copies every token with its depth (open parentheses before it): each depth is the one on
    its left, plus one after "(", minus one after ")". Then piece after piece: CALL <piece>, copying tokens until
    a separator at depth 0, where the student writes "=" instead; the separator decides the fold."""
    seps, sub, fold = ({PLUS, MINUS}, TERM, {PLUS: SPLUS, MINUS: SMINUS}) if op == "e" else (
        {TIMES}, ATOM, {TIMES: STIMES})
    n = len(toks)
    ann = s.new_row()
    ann_tok, ann_depth = [], []
    for i in range(1, n + 2):  # every token, and the closing "=" at column n + 1
        t = s.box(toks[i - 1] if i <= n else EQ, ECOPY, i, None, (0, i))
        d = 0 if i == 1 else ann_depth[-1] + (ann_tok[-1] == LPAR) - (ann_tok[-1] == RPAR)
        ann_tok.append(t)
        ann_depth.append(s.box(min(max(d, 0), DIGITS - 1), DEPTH, i, None, (ann, i)))
    acc, pos = None, 1
    while pos <= n + 1:
        start(s)
        kind = s.box(sub)
        piece, i = [], pos
        while True:
            if i > n + 1:  # never closed: the student lost the thread
                return None
            t = ann_tok[i - 1]
            end = t == EQ or (t in seps and ann_depth[i - 1] == 0)
            w = s.box(EQ if end else t, ECOPY, i - pos + 1, None, (ann, i))
            if w == EQ:
                break
            piece.append(w)
            i += 1
        val = finish(s, piece, kind, None, sheets, depth, eq=False)
        if val is None:
            return None
        if acc is None:
            acc = val
        else:
            start(s)
            x = signed_copy(s, acc)
            fop = s.box(fold.get(sep, SPLUS), NONE, 0, None, (ann, sep_at))
            acc = finish(s, x, fop, signed_copy(s, val), sheets, depth)
            if acc is None:
                return None
        sep, sep_at, pos = ann_tok[i - 1], i, i + 1
        if sep == EQ:
            break
    (mag, mrow), (sg, srow) = acc
    return signed_answer(s, mag, mrow, sg[0], (srow, 1))


def atom(s, toks, sheets, depth):
    """A number (its value, read with each digit in its place) or a parenthesised expression (a call)."""
    n = len(toks)
    if toks[0] == LPAR:
        if n < 3 or toks[-1] != RPAR:
            return None
        start(s)
        kind = s.box(EXPR)
        inner = [s.box(toks[i - 1], ECOPY, i - 1, None, (0, i)) for i in range(2, n)]
        res = finish(s, inner, kind, None, sheets, depth)
        if res is None:
            return None
        (mag, mrow), (sg, srow) = res
        return signed_answer(s, mag, mrow, sg[0], (srow, 1))
    if any(t >= s.base for t in toks):
        return None
    s.new_row()
    m = [s.box(toks[n - k], ANS, k, None, (0, n - k + 1)) for k in range(n, 0, -1)][::-1]
    s.new_row()
    sg = s.box(0, SIGN, 1)
    s.box(END)
    return [m, [sg]]


def lesson_sheets(a, op, b, base):
    """Every sheet of one exercise on natural numbers, filled by the teacher: each one is a training sequence."""
    sheets = []
    solve(to_digits(a, base), op, to_digits(b, base), base, teacher, sheets)
    return sheets


def tokens(text, base=10):
    """'2+3*(4-5)' -> expression tokens (digits 0-9 and A-F)."""
    sym = {"+": PLUS, "-": MINUS, "*": TIMES, "(": LPAR, ")": RPAR}
    return [sym[c] if c in sym else int(c, base) for c in text]


def text(toks):
    return "".join({PLUS: "+", MINUS: "-", TIMES: "*", LPAR: "(", RPAR: ")"}.get(t) or "0123456789ABCDEF"[t]
                   for t in toks)


def random_expression(rng, base, terms=3, nest=2, digits=3):
    """Random tokens of a sum of products of numbers and parenthesised expressions."""
    def factor(nest):
        if nest and rng.random() < 0.3:
            return [LPAR] + expr(nest - 1) + [RPAR]
        return to_digits(rng.randrange(base ** rng.randint(1, digits)), base)[::-1]

    def term(nest):
        out = factor(nest)
        for _ in range(rng.randint(0, 1)):
            out += [TIMES] + factor(nest)
        return out

    def expr(nest):
        out = term(nest)
        for _ in range(rng.randint(0, terms - 1)):
            out += [rng.choice((PLUS, MINUS))] + term(nest)
        return out
    return expr(nest)


def reference(toks, base):
    """The value of an expression, by Python (numbers rewritten in base 10)."""
    out, num = [], []
    for t in toks + [None]:
        if t is not None and t < DIGITS:
            num.append(t)
            continue
        if num:
            out.append(str(value(num[::-1], base)))
            num = []
        if t is not None:
            out.append(text([t]))
    return eval("".join(out))


def tensors(rows, offsets, device):
    """Box lists -> padded inputs. Position j predicts box j+1, knowing its role and column (the printed form) and
    the finger: the boxes at its address and its own place, each with the column to the left."""
    n = max(len(r) for r in rows)
    pad = Box(PAD, NONE, 0, -2, -1, 0, False)
    grid = [r + [pad] * (n - len(r)) for r in rows]
    field = lambda f: torch.tensor([[getattr(bx, f) for bx in r] for r in grid])
    tok, role, row, arow, learn = field("tok"), field("role"), field("row"), field("arow"), field("learn")
    off = torch.tensor(offsets)[:, None]
    col, acol = field("col"), field("acol")
    col, acol = torch.where(col > 0, col + off, col), torch.where(acol > 0, acol + off, acol)
    kc, kr = col[:, None, :-1], row[:, None, :-1]  # keys
    near = lambda r, c: (kr == r[:, 1:, None]) & ((kc == c[:, 1:, None]) | (kc == c[:, 1:, None] - 1))
    finger = (near(arow, acol) | near(row, col)) & (kc > 0)
    finger |= torch.eye(n - 1, dtype=torch.bool)[None]
    x = dict(tok=tok[:, :-1], role=role[:, :-1], col=col[:, :-1], next_role=role[:, 1:], next_col=col[:, 1:],
             finger=finger)
    y = tok[:, 1:].masked_fill(~learn[:, 1:], -100)
    return {k: v.to(device) for k, v in x.items()}, y.to(device)


class Student(torch.nn.Module):
    """A small transformer with the finger of the notebook: in every layer the first half of the heads may look
    only inside the finger; every head gets a learned push towards it."""

    def __init__(self, width=64, depth=2, heads=4, columns=128):
        super().__init__()
        emb = lambda n: torch.nn.Embedding(n, width)
        self.tok, self.role, self.next_role = emb(VOCAB), emb(ROLES), emb(ROLES)
        self.col, self.next_col = emb(columns), emb(columns)
        self.heads, self.hard_heads = heads, heads // 2
        self.blocks = torch.nn.ModuleList([RulerBlock(width, heads) for _ in range(depth)])
        self.reach = torch.nn.Parameter(torch.full((depth, heads), 2.0))
        self.norm = torch.nn.LayerNorm(width)
        self.head = torch.nn.Linear(width, VOCAB, bias=False)
        for e in (self.tok, self.role, self.next_role, self.col, self.next_col):
            torch.nn.init.normal_(e.weight, std=0.02)

    def forward(self, tok, role, col, next_role, next_col, finger):
        h = self.tok(tok) + self.role(role) + self.next_role(next_role) + self.col(col) + self.next_col(next_col)
        n = tok.shape[1]
        causal = torch.zeros(n, n, device=tok.device).masked_fill(
            torch.ones(n, n, dtype=torch.bool, device=tok.device).triu(1), float("-inf"))
        hard = torch.zeros(finger.shape, device=tok.device).masked_fill(~finger, float("-inf"))[:, None]
        for i, block in enumerate(self.blocks):
            bias = finger[:, None].float() * self.reach[i][None, :, None, None]
            bias = torch.cat([bias[:, :self.hard_heads] + hard, bias[:, self.hard_heads:]], 1)
            h = block(h, (causal + bias).reshape(-1, n, n))
        return self.head(self.norm(h))


def student(model, device="cpu"):
    """A writer that lets the model fill every box on its own (free generation, calls included). A box of a digit
    role takes a digit of the sheet's base (a depth any digit), as on a printed form."""
    # ponytail: re-reads the whole sheet for every box (no cache), fine for exams of a few hundred problems.
    @torch.no_grad()
    def write(sheet, expected, nxt):
        x, _ = tensors([sheet.boxes + [nxt._replace(tok=PAD)]], [0], device)
        logits = model(**x)[0, -1].float()
        if nxt.role in DIGIT_ROLES or nxt.role == DEPTH:
            logits[sheet.base if nxt.role != DEPTH else DIGITS:] = float("-inf")
        return int(logits.argmax())
    return write


def answer(model, a, op, b, base=10, device="cpu"):
    """The student's own results for a <op> b on natural numbers (a tuple of numbers), or None."""
    res = solve(to_digits(a, base), op, to_digits(b, base), base, student(model, device), [])
    return None if res is None else tuple(value(ds, base) for ds in res)


def evaluate(model, toks, base=10, device="cpu"):
    """The student's own value of an expression, or None."""
    res = solve(toks, "e", None, base, student(model, device), [])
    return None if res is None else signed_value(res, base)
