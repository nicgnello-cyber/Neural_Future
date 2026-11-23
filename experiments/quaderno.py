"""Il quaderno: the written format the student works in (docs/PROGRAMMA_SCUOLA.md, section 2).

A sheet is a sequence of boxes. Every box has a symbol, a role (which printed box it is), a column (place value),
a row, and an address: the (row, column) it reads from. Three rules:
  1. The notebook does not prompt. The layout of the next box is computed only from what is already written: a
     sheet function sees the problem only through its header tokens and every value through what `write` returned.
     So an exam where every box is right is exactly the answer the student writes on its own.
  2. Every step is local. The finger (the hard heads) sees only the address and its left neighbour, and the box's
     own place and its left neighbour. Far things are copied close, with an address pointing at the original.
  3. Sub-calculations are CALLs: a fresh, clean sheet solves them (and may call in turn) and the notebook pastes
     the results back after RET, each on a row of its own. Sheets stay short whatever the size of the numbers.

The methods are chosen for the network, not copied from school: where a human shortcut is a hard guess (the digit
of a long division), the student does more, easy, checkable work instead (repeated subtraction).

Operations (any base 2..16): + ; - (also gives the sign: the final borrow, so it compares too) ; * (one digit by
columns, more digits recursively) ; : (quotient and remainder) ; f (how many times d fits in r, for one digit of
a quotient) ; g (greatest common divisor, Euclid).
"""
from typing import NamedTuple

import torch

from experiments.school import RulerBlock

DIGITS = 16  # bases up to 16
PLUS, MINUS, TIMES, DIV, GCD, FIT, EQ, SEP, END, PAD, BOS, CALL, RET = range(DIGITS, DIGITS + 13)
VOCAB = DIGITS + 13
OP_TOKEN = {"+": PLUS, "-": MINUS, "*": TIMES, ":": DIV, "g": GCD, "f": FIT}
TOKEN_OP = {v: k for k, v in OP_TOKEN.items()}
NONE, BASE, A, B, X, Y, CIN, S, COUT, ARG, ZERO, RES, ANS, REM = range(14)
ROLES = 14
DIGIT_ROLES = {X, Y, CIN, S, COUT, ARG, ZERO, ANS, REM}  # printed boxes that take a digit
MAX_DEPTH = 160  # a student that keeps calling itself is stopped here (Euclid on 20 digits nests ~120 sheets)


class Box(NamedTuple):
    tok: int
    role: int
    col: int  # place value: units = 1; 0 = no column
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
    number(s, a, A, 0)
    s.box(OP_TOKEN[op], learn=False)
    number(s, b, B, 0)
    s.box(EQ, learn=False)


def solve(a, op, b, base, write, sheets, depth=0):
    """Open a sheet for a <op> b (digit lists, least significant first) and fill it. Returns the results as the
    student wrote them (a list of digit lists), or None if the sheet could not go on."""
    s = Sheet(write, base)
    sheets.append(s)
    header(s, a, op, b)
    if op == "*" and len(b) > 1:
        return long_multiplication(s, a, b, sheets, depth)
    if op == ":":
        return division(s, a, b, sheets, depth) if strip(b) != [0] else None
    if op == "g":
        return gcd(s, a, b, sheets, depth)
    if op == "f":
        return fits(s, a, b, sheets, depth) if strip(b) != [0] else None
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


def finish(s, x, op_tok, y, sheets, depth):
    """The student wrote CALL x <op> y: a fresh sheet solves it; each result is pasted after RET on a new row.
    Returns [(digits, row), ...] or None."""
    s.box(EQ)
    if op_tok not in TOKEN_OP or depth + 1 >= MAX_DEPTH:
        return None
    results = solve(x, TOKEN_OP[op_tok], y, s.base, s.write, sheets, depth + 1)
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


def lesson_sheets(a, op, b, base):
    """Every sheet of one exercise, filled by the teacher: each one is a training sequence of its own."""
    sheets = []
    solve(to_digits(a, base), op, to_digits(b, base), base, teacher, sheets)
    return sheets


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
    role takes a digit of the sheet's base, as on a printed form."""
    # ponytail: re-reads the whole sheet for every box (no cache), fine for exams of a few hundred problems.
    @torch.no_grad()
    def write(sheet, expected, nxt):
        x, _ = tensors([sheet.boxes + [nxt._replace(tok=PAD)]], [0], device)
        logits = model(**x)[0, -1].float()
        if nxt.role in DIGIT_ROLES:
            logits[sheet.base:] = float("-inf")
        return int(logits.argmax())
    return write


def answer(model, a, op, b, base=10, device="cpu"):
    """The student's own results for a <op> b (a tuple of numbers), or None."""
    res = solve(to_digits(a, base), op, to_digits(b, base), base, student(model, device), [])
    return None if res is None else tuple(value(ds, base) for ds in res)
