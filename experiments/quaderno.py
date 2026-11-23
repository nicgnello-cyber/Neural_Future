"""Il quaderno: the notebook shared by every step of the school (docs/PROGRAMMA_SCUOLA.md, section 2).

A sheet is a sequence of boxes. Every box has a symbol, a role (which printed box it is), a column (place value),
a row, and an address: the (row, column) it reads from. Three rules:
  1. The notebook does not prompt. The layout of the next box is computed only from what is already written: a
     sheet function sees the problem only through its header tokens and every value through what `write` returned.
     So an exam where every box is right is exactly the answer the student writes on its own.
  2. Every step is local. The finger (the hard heads) sees only the address and its left neighbour, and the box's
     own place and its left neighbour. Far things are copied close, with an address pointing at the original.
  3. The new is written with the old. A sub-calculation is a CALL: a fresh, clean sheet solves it (and may call in
     turn), and the notebook pastes the result back after RET. Sheets stay short whatever the size of the numbers.

Sheets so far: the column sheet (+, -, x one digit; any base 2..16) and long multiplication (rows of calls).
"""
from typing import NamedTuple

import torch

from experiments.school import RulerBlock

DIGITS = 16  # bases up to 16
PLUS, MINUS, TIMES, EQ, SEP, END, PAD, BOS, CALL, RET = range(DIGITS, DIGITS + 10)
VOCAB = DIGITS + 10
OP_TOKEN = {"+": PLUS, "-": MINUS, "*": TIMES}
TOKEN_OP = {v: k for k, v in OP_TOKEN.items()}
NONE, BASE, A, B, X, Y, CIN, S, COUT, ARG, ZERO, RES, ANS = range(13)
ROLES = 13
DIGIT_ROLES = {X, Y, CIN, S, COUT, ARG, ZERO, ANS}  # printed boxes that take a digit
MAX_DEPTH = 64  # a student that keeps calling itself is stopped here (a x b nests about len(b) sheets)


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
        self.boxes, self.write, self.base = [], write, base

    def box(self, tok, role=NONE, col=0, row=0, addr=(-1, 0), learn=True):
        """Fill one box and return what is written in it: `tok` is what the teacher would write; the writer
        (teacher or student) decides. Every later decision of the sheet uses the returned value (rule 1)."""
        nxt = Box(tok, role, col, row, *addr, learn)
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


def column(op, x, y, carry, base):
    """One column of the written method: (digit written, carry or borrow out)."""
    v = x + y + carry if op == "+" else x - y - carry if op == "-" else x * y + carry
    return v % base, int(v < 0) if op == "-" else v // base


def number(s, ds, role, row, addr=None, shift=0):
    """Write a number most significant digit first; addr(k) is where digit k (column k) is copied from. The
    problem (A, B) and pasted results (RES) are given, not written by the student."""
    return [s.box(ds[k - 1], role, k + shift, row, addr(k) if addr else (-1, 0), learn=role not in (A, B, RES))
            for k in range(len(ds), 0, -1)][::-1]


def header(s, a, op, b):
    s.box(BOS, learn=False)
    s.box(s.base - 1, BASE, learn=False)  # the largest digit says the size of the bundle
    number(s, a, A, 0)
    s.box(OP_TOKEN[op], learn=False)
    number(s, b, B, 0)
    s.box(EQ, learn=False)


def solve(a, op, b, base, write, sheets, depth=0):
    """Open a sheet for a <op> b (digit lists, least significant first) and fill it. Returns the answer as the
    student wrote it (digits), or None if the sheet could not go on (a call that makes no sense)."""
    s = Sheet(write, base)
    sheets.append(s)
    header(s, a, op, b)
    if op == "*" and len(b) > 1:
        return long_multiplication(s, a, b, sheets, depth)
    return column_sheet(s, a, b, op)


def column_sheet(s, a, b, op):
    """Foglio A. Per column: digit of a, digit of b (the multiplier for x), carry in, digit written, carry out.
    Subtraction needs a >= b; multiplication takes a single digit b, read from the header in every column."""
    out, carry = [], 0
    for k in range(1, (len(a) if op == "*" else max(len(a), len(b))) + 1):
        x = s.box(a[k - 1] if k <= len(a) else 0, X, k, 1, (0, k))
        y = s.box(b[0] if op == "*" else b[k - 1] if k <= len(b) else 0, Y, k, 1, (0, 1 if op == "*" else k))
        cin = s.box(carry, CIN, k, 1, (1, k - 1))
        d, c = column(op, x, y, cin, s.base)
        out.append(s.box(d, S, k, 1, (1, k)))
        carry = s.box(c, COUT, k, 1, (1, k))
        s.box(SEP, NONE, k, 1)
    s.box(END, NONE, 0, 1)
    return out + [carry] if carry else out


def call(s, row, x, op_tok, y, sheets, depth):
    """The student wrote CALL x <op> y = on this row: a fresh sheet solves it, the notebook pastes RET result."""
    s.box(EQ, NONE, 0, row)
    if op_tok not in TOKEN_OP or depth + 1 >= MAX_DEPTH:
        return None
    ans = solve(x, TOKEN_OP[op_tok], y, s.base, s.write, sheets, depth + 1)
    if ans is None:
        return None
    s.box(RET, NONE, 0, row, learn=False)
    return number(s, ans, RES, row)


def long_multiplication(s, a, b, sheets, depth):
    """Foglio B, recursive: a x b = (a x b without its units) x 10 + a x units. Three calls, whatever the length
    of b: the sheet stays short and a longer b only means a deeper call. Every copied digit carries the address
    of its original; x 10 is a copy one column to the left with a zero in the units."""
    s.box(CALL, NONE, 0, 1)
    x = number(s, a, ARG, 1, lambda k: (0, k))
    op = s.box(TIMES, NONE, 0, 1)
    y = number(s, b[1:], ARG, 1, lambda k: (0, k + 1))  # b without its units: each digit one column down
    high = call(s, 1, x, op, y, sheets, depth)
    if high is None:
        return None
    s.box(CALL, NONE, 0, 2)
    x = number(s, a, ARG, 2, lambda k: (0, k))
    op = s.box(TIMES, NONE, 0, 2)
    y = [s.box(b[0], ARG, 1, 2, (0, 1))]
    low = call(s, 2, x, op, y, sheets, depth)
    if low is None:
        return None
    s.box(CALL, NONE, 0, 3)
    x = number(s, low, ARG, 3, lambda k: (2, k))
    op = s.box(PLUS, NONE, 0, 3)
    shifted = number(s, high, ARG, 3, lambda k: (1, k), shift=1)  # most significant first, then the zero
    y = [s.box(0, ZERO, 1, 3)] + shifted
    total = call(s, 3, x, op, y, sheets, depth)
    if total is None:
        return None
    ans = number(s, total, ANS, 4, lambda k: (3, k))
    s.box(END, NONE, 0, 4)
    return ans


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
    """The school's student with the finger of the notebook: in every layer the first half of the heads may look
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
    """The student's own answer to a <op> b, or None."""
    ans = solve(to_digits(a, base), op, to_digits(b, base), base, student(model, device), [])
    return None if ans is None else value(ans, base)
